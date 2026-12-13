#!/usr/bin/env python3
"""WASD + Crouch + Rifle-Stance ZMQ Controller for GR00T GEAR-SONIC.

Drives `g1_deploy_onnx_ref --input-type zmq_manager` over ZMQ (port 5556) at
50 Hz, combining:
  - Upper-body tactical rifle hold loaded from `sim/configs/rifle_stance_pose.yaml`
    (packed in GEAR-SONIC's 17-DOF interleaved IsaacLab order)
  - FPS-style WASD locomotion (forward, backward, strafe) + Q/E or Left/Right turn
  - Crouch (`IDEL_SQUAT` / `STEALTH_WALK` crouch-walk) and one-knee kneel (`IDEL_KNEEL`)
  - Adjustable crouch height and torso-pitch aiming (preserves bimanual foregrip alignment)

Controls:
  ]                   Start policy & enable planner + rifle stance
  Mouse Move          Aim rifle yaw (left/right) & pitch (up/down) — toggle with `M`
  W / S (or Up/Down)  Walk / crouch-walk forward / backward
  A / D (or , / .)    Strafe left / right (peek around cover while aiming!)
  Q / E (or Left/Rt)  Turn aim & heading left / right (stationary or moving)
  M                   Toggle Mouse Aim ON / OFF (starts ON)
  C or Space          Toggle Crouch (IDEL_SQUAT when stopped, STEALTH_WALK when moving)
  K                   Toggle One-Knee Kneel behind cover (IDEL_KNEEL)
  - / =               Lower / raise crouch & kneel height (0.25 - 0.80 m)
  1 / 2 / 3 / 4       Standing gait: Slow Walk / Walk / Run / Gun Walk
  T                   Toggle Rifle Upper-Body Hold ON / OFF
  U / J / H           Aim rifle Up / Down / Reset level
  R                   Instant brake
  O or Ctrl-C         Emergency stop & exit
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import select
import signal
import socket
import subprocess
import sys
import termios
import time
import tty

import numpy as np
import yaml
import zmq

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
    build_command_message,
    build_planner_message,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from sim.configs.rifle_config import (  # noqa: E402
    DEFAULT_RIFLE_CONFIG,
    DEFAULT_RIFLE_CONFIG_YAML,
    load_rifle_config,
    resolve_repo_path,
)
DEPLOY_DIR = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl" / "gear_sonic_deploy"
DEFAULT_POSE_YAML = REPO_ROOT / "sim" / "configs" / "rifle_stance_pose.yaml"
DEFAULT_LOG_PATH = Path("/tmp/g1_deploy_rifle.log")

# Exact 17-DOF ordering expected by ZMQManager -> g1_deploy_onnx_ref.cpp:790
# (`upper_body_joint_isaaclab_order_in_mujoco_index` in policy_parameters.hpp:81)
UPPER_BODY_SONIC_ORDER: tuple[str, ...] = (
    "waist_yaw_joint",              # 0  (mj 12)
    "waist_roll_joint",             # 1  (mj 13)
    "waist_pitch_joint",            # 2  (mj 14)
    "left_shoulder_pitch_joint",    # 3  (mj 15)
    "right_shoulder_pitch_joint",   # 4  (mj 22)
    "left_shoulder_roll_joint",     # 5  (mj 16)
    "right_shoulder_roll_joint",    # 6  (mj 23)
    "left_shoulder_yaw_joint",      # 7  (mj 17)
    "right_shoulder_yaw_joint",     # 8  (mj 24)
    "left_elbow_joint",             # 9  (mj 18)
    "right_elbow_joint",            # 10 (mj 25)
    "left_wrist_roll_joint",        # 11 (mj 19)
    "right_wrist_roll_joint",       # 12 (mj 26)
    "left_wrist_pitch_joint",       # 13 (mj 20)
    "right_wrist_pitch_joint",      # 14 (mj 27)
    "left_wrist_yaw_joint",         # 15 (mj 21)
    "right_wrist_yaw_joint",        # 16 (mj 28)
)

# LocomotionMode enum from localmotion_kplanner.hpp
MODE_IDLE = 0
MODE_SLOW_WALK = 1
MODE_WALK = 2
MODE_RUN = 3
MODE_IDEL_SQUAT = 4
MODE_IDEL_KNEEL = 6
MODE_STEALTH_WALK = 18
MODE_GUN_WALK = 25

MODE_NAMES: dict[int, str] = {
    MODE_IDLE: "IDLE",
    MODE_SLOW_WALK: "SLOW_WALK",
    MODE_WALK: "WALK",
    MODE_RUN: "RUN",
    MODE_IDEL_SQUAT: "SQUAT",
    MODE_IDEL_KNEEL: "KNEEL",
    MODE_STEALTH_WALK: "CROUCH_WALK",
    MODE_GUN_WALK: "GUN_WALK",
}

# Escape sequences -> logical token strings
ESCAPE_TOKENS: dict[bytes, str] = {
    b"\x1b[A": "UP",
    b"\x1bOA": "UP",
    b"\x1b[B": "DOWN",
    b"\x1bOB": "DOWN",
    b"\x1b[D": "LEFT",
    b"\x1bOD": "LEFT",
    b"\x1b[C": "RIGHT",
    b"\x1bOC": "RIGHT",
    b"\x1b[1;2D": "SHIFT_LEFT",
    b"\x1b[1;2C": "SHIFT_RIGHT",
}


def load_upper_body_pose(pose_yaml_path: Path) -> np.ndarray:
    """Load the 17 upper-body joint targets in GEAR-SONIC's interleaved IsaacLab order."""
    if not pose_yaml_path.exists():
        raise FileNotFoundError(
            f"Rifle stance YAML not found at {pose_yaml_path}. "
            "Run `just pose-rifle` or check `sim/configs/rifle_stance_pose.yaml`."
        )
    cfg = yaml.safe_load(pose_yaml_path.read_text(encoding="utf-8")) or {}
    angles = cfg.get("joint_angles", {})
    missing = [name for name in UPPER_BODY_SONIC_ORDER if name not in angles]
    if missing:
        raise ValueError(f"Pose YAML {pose_yaml_path} is missing upper-body joints: {missing}")
    return np.array([float(angles[name]) for name in UPPER_BODY_SONIC_ORDER], dtype=np.float64)


SGR_MOUSE_RE = re.compile(rb"^\x1b\[<(\d+);(\d+);(\d+)([Mm])")
SGR_MOUSE_PREFIX_RE = re.compile(rb"^\x1b(\[(\<(\d+(;(\d+(;(\d+)?)?)?)?)?)?)?$")


class X11MouseTracker:
    """Non-blocking relative mouse tracker via X11 root.query_pointer().

    Works cleanly while hovering the cursor over X11 windows (such as the MuJoCo
    viewer) without grabbing or interfering with window clicks/drags.
    """

    def __init__(self) -> None:
        self._display = None
        self._root = None
        self._last_xy: tuple[int, int] | None = None
        try:
            if os.environ.get("DISPLAY"):
                from Xlib import display as xdisplay  # type: ignore[import-untyped]

                self._display = xdisplay.Display()
                self._root = self._display.screen().root
                qp = self._root.query_pointer()
                self._last_xy = (int(qp.root_x), int(qp.root_y))
        except Exception:
            self._display = None
            self._root = None

    @property
    def available(self) -> bool:
        return self._root is not None

    def reset(self) -> None:
        if self._root is None:
            return
        try:
            qp = self._root.query_pointer()
            self._last_xy = (int(qp.root_x), int(qp.root_y))
        except Exception:
            self._last_xy = None

    def poll_delta(self) -> tuple[int, int]:
        if self._root is None:
            return (0, 0)
        try:
            qp = self._root.query_pointer()
            x, y = int(qp.root_x), int(qp.root_y)
            buttons_held = bool(qp.mask & 0x1F00)  # Button1..Button5 masks
            if self._last_xy is None or buttons_held:
                self._last_xy = (x, y)
                return (0, 0)
            dx = x - self._last_xy[0]
            dy = y - self._last_xy[1]
            self._last_xy = (x, y)
            # Ignore huge cursor teleports (e.g. monitor/window switch)
            if abs(dx) > 150 or abs(dy) > 150:
                return (0, 0)
            return (dx, dy)
        except Exception:
            return (0, 0)

    def close(self) -> None:
        if self._display is not None:
            try:
                self._display.close()
            except Exception:
                pass
            self._display = None
            self._root = None


def parse_input_tokens(buf: bytes) -> tuple[list[str], bytes]:
    """Parse raw terminal bytes into logical key tokens + any incomplete escape prefix."""
    tokens: list[str] = []
    i = 0
    n = len(buf)
    while i < n:
        b = buf[i]
        if b != 0x1B:
            if b == 0x03:
                tokens.append("CTRL_C")
            elif b in (0x0A, 0x0D):
                tokens.append("ENTER")
            elif b == 0x20:
                tokens.append("SPACE")
            else:
                tokens.append(chr(b))
            i += 1
            continue

        rem = buf[i:]

        # SGR terminal mouse event: \x1b[<btn;col;rowM (hover motion has btn >= 32)
        m_sgr = SGR_MOUSE_RE.match(rem)
        if m_sgr:
            btn = int(m_sgr.group(1))
            col = int(m_sgr.group(2))
            row = int(m_sgr.group(3))
            kind = m_sgr.group(4).decode("ascii")
            tokens.append(f"MOUSE:{btn}:{col}:{row}:{kind}")
            i += m_sgr.end()
            continue

        matched = False
        possible_prefix = False
        for seq, tok in ESCAPE_TOKENS.items():
            if rem.startswith(seq):
                tokens.append(tok)
                i += len(seq)
                matched = True
                break
            if seq.startswith(rem):
                possible_prefix = True

        if matched:
            continue
        if possible_prefix or SGR_MOUSE_PREFIX_RE.match(rem):
            return tokens, rem
        # Discard unrecognized escape byte
        i += 1

    return tokens, b""


@dataclass
class ControllerState:
    base_upper_body: np.ndarray
    started: bool = False
    stopped: bool = False
    rifle_hold: bool = True
    mouse_aim: bool = True
    sprinting: bool = False
    stance: str = "stand"  # "stand" | "crouch" | "kneel"
    stand_mode: int = MODE_WALK
    crouch_height: float = 0.48
    aim_pitch_offset: float = 0.0  # radians (neg = aim up; split 28% waist_pitch + 72% L/R shoulders)
    aim_waist_yaw: float = 0.0     # radians added to waist_yaw_joint for instant crosshair snap
    recoil_pitch: float = 0.0      # transient upward muzzle-climb kick (neg = nose up)
    recoil_yaw: float = 0.0        # transient horizontal recoil bounce
    recoil_cfg: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_RIFLE_CONFIG["recoil"]))
    facing_angle: float = 0.0
    move_rel_angle: float = 0.0    # 0=fwd, pi=back, +pi/2=strafe left, -pi/2=strafe right
    momentum: float = 0.0
    momentum_decay: float = 0.90   # at 50 Hz -> ~0.40 s coasting across terminal key repeats
    momentum_threshold: float = 0.12
    smoothed_ub: np.ndarray = field(init=False)
    prev_ub: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.smoothed_ub = self.base_upper_body.copy()
        self.prev_ub = self.base_upper_body.copy()

    def target_upper_body(self) -> np.ndarray:
        pose = self.base_upper_body.copy()
        # Apply horizontal crosshair fine-aim + recoil bounce on waist_yaw (index 0)
        pose[0] = float(np.clip(pose[0] + self.aim_waist_yaw + self.recoil_yaw, -0.52, 0.52))
        # Split vertical crosshair aiming: 28% waist_pitch (clamped for balance) + 72% coordinated
        # L/R shoulder_pitch (indices 3 & 4) so torso stays balanced AND the 5-finger C-clamp
        # moves rigidly with the rifle across ±28 deg!
        wp_delta = float(np.clip(0.28 * self.aim_pitch_offset, -0.22, 0.22))
        sh_delta = 0.72 * self.aim_pitch_offset
        pose[2] = float(np.clip(pose[2] + wp_delta + self.recoil_pitch, -0.42, 0.45))
        sh_ratio = float(self.recoil_cfg.get("kinematic_shoulder_ratio", 0.35))
        sh_recoil = sh_ratio * self.recoil_pitch
        pose[3] = float(np.clip(pose[3] + sh_delta + sh_recoil, -2.2, 0.7))
        pose[4] = float(np.clip(pose[4] + sh_delta + sh_recoil, -2.2, 0.7))
        return pose

    def apply_recoil_kick(self) -> None:
        """Inject crisp muzzle-climb & horizontal bounce recoil from rifle_config.yaml."""
        kick_p = float(self.recoil_cfg.get("kinematic_pitch_kick_rad", 0.052))
        max_p = float(self.recoil_cfg.get("kinematic_max_pitch_rad", 0.24))
        kick_y = float(self.recoil_cfg.get("kinematic_yaw_jitter_rad", 0.016))
        max_y = float(self.recoil_cfg.get("kinematic_max_yaw_rad", 0.06))
        self.recoil_pitch = max(-max_p, self.recoil_pitch - kick_p)
        self.recoil_yaw = float(np.clip(self.recoil_yaw + random.uniform(-kick_y, kick_y), -max_y, max_y))

    def apply_token(self, tok: str) -> str | None:
        """Process a single key token; returns a special event ('start'|'stop') if triggered."""
        if tok in ("CTRL_C", "o", "O"):
            self.stopped = True
            return "stop"
        if tok == "]":
            self.started = True
            return "start"
        if tok in ("w", "W", "UP"):
            self.move_rel_angle = 0.0
            self.momentum = 1.0
            self.sprinting = tok == "W"
        elif tok in ("s", "S", "DOWN"):
            self.move_rel_angle = math.pi
            self.momentum = 1.0
            self.sprinting = tok == "S"
        elif tok in ("a", "A", "SHIFT_LEFT", ","):
            self.move_rel_angle = math.pi * 0.5
            self.momentum = 1.0
            self.sprinting = tok == "A"
        elif tok in ("d", "D", "SHIFT_RIGHT", "."):
            self.move_rel_angle = -math.pi * 0.5
            self.momentum = 1.0
            self.sprinting = tok == "D"
        elif tok in ("q", "Q", "LEFT"):
            self.facing_angle += 0.14
        elif tok in ("e", "E", "RIGHT"):
            self.facing_angle -= 0.14
        elif tok in ("r", "R", "`"):
            self.momentum = 0.0
            self.sprinting = False
        elif tok in ("c", "C", "SPACE"):
            self.stance = "stand" if self.stance == "crouch" else "crouch"
        elif tok in ("k", "K"):
            self.stance = "stand" if self.stance == "kneel" else "kneel"
        elif tok in ("-", "_"):
            self.crouch_height = round(max(0.25, self.crouch_height - 0.05), 2)
        elif tok in ("=", "+"):
            self.crouch_height = round(min(0.80, self.crouch_height + 0.05), 2)
        elif tok == "1":
            self.stand_mode = MODE_SLOW_WALK
            self.stance = "stand"
        elif tok == "2":
            self.stand_mode = MODE_WALK
            self.stance = "stand"
        elif tok == "3":
            self.stand_mode = MODE_RUN
            self.stance = "stand"
        elif tok == "4":
            self.stand_mode = MODE_GUN_WALK
            self.stance = "stand"
        elif tok == "fire":
            self.apply_recoil_kick()
            return "fire"
        elif tok in ("t", "T"):
            self.rifle_hold = not self.rifle_hold
        elif tok in ("m", "M"):
            self.mouse_aim = not self.mouse_aim
            return "mouse_toggle"
        elif tok in ("u", "U"):
            # Negative waist_pitch tilts torso + rifle barrel UP
            self.aim_pitch_offset = round(max(-0.35, self.aim_pitch_offset - 0.04), 3)
        elif tok in ("j", "J"):
            # Positive waist_pitch tilts torso + rifle barrel DOWN
            self.aim_pitch_offset = round(min(0.40, self.aim_pitch_offset + 0.04), 3)
        elif tok in ("h", "H"):
            self.aim_pitch_offset = 0.0
            self.aim_waist_yaw = 0.0
        return None

    def apply_mouse_delta(
        self, dx: float, dy: float, yaw_sens: float, pitch_sens: float
    ) -> None:
        """Apply relative mouse movement to aim yaw (facing) and rifle pitch."""
        if not self.mouse_aim:
            return
        if dx != 0.0:
            self.facing_angle -= dx * yaw_sens
        if dy != 0.0:
            self.aim_pitch_offset = float(
                np.clip(self.aim_pitch_offset + dy * pitch_sens, -0.35, 0.40)
            )

    def apply_continuous_move(
        self, move_x: float, move_y: float, sprint: bool
    ) -> bool:
        """Apply continuous 8-way WASD + Shift-sprint input from the GLFW gameplay window."""
        if move_x != 0.0 or move_y != 0.0:
            self.move_rel_angle = math.atan2(move_y, move_x)
            self.momentum = 1.0
            self.sprinting = bool(sprint)
            return True
        self.sprinting = False
        return False

    def step(self, dt: float, move_key_pressed: bool) -> dict[str, object]:
        """Advance state one 50 Hz tick and return planner message fields."""
        if not move_key_pressed:
            self.momentum *= self.momentum_decay
            if self.momentum < 1e-4:
                self.momentum = 0.0
            if self.momentum <= self.momentum_threshold:
                self.sprinting = False

        # Exponentially recover transient gunshot recoil back to aimed target
        pitch_rec = float(self.recoil_cfg.get("kinematic_pitch_recovery_rate", 7.5))
        yaw_rec = float(self.recoil_cfg.get("kinematic_yaw_recovery_rate", 9.0))
        if abs(self.recoil_pitch) > 1e-4:
            self.recoil_pitch *= math.exp(-pitch_rec * dt)
        else:
            self.recoil_pitch = 0.0
        if abs(self.recoil_yaw) > 1e-4:
            self.recoil_yaw *= math.exp(-yaw_rec * dt)
        else:
            self.recoil_yaw = 0.0

        # Smoothly filter upper-body targets (fast enough for crisp recoil kick)
        target_ub = self.target_upper_body()
        alpha = min(1.0, dt * 20.0)
        self.prev_ub = self.smoothed_ub.copy()
        self.smoothed_ub = (1.0 - alpha) * self.smoothed_ub + alpha * target_ub
        ub_vel = np.clip((self.smoothed_ub - self.prev_ub) / max(dt, 1e-3), -2.0, 2.0)

        facing = [math.cos(self.facing_angle), math.sin(self.facing_angle), 0.0]
        is_moving = self.momentum > self.momentum_threshold

        if is_moving:
            move_angle = self.facing_angle + self.move_rel_angle
            movement = [math.cos(move_angle), math.sin(move_angle), 0.0]
            if self.sprinting:
                # Holding Shift immediately sprints (even out of crouch/kneel!)
                mode = MODE_RUN
                height = -1.0
            elif self.stance in ("crouch", "kneel"):
                mode = MODE_STEALTH_WALK
                height = -1.0
            else:
                mode = self.stand_mode
                height = -1.0
        else:
            movement = [0.0, 0.0, 0.0]
            if self.stance == "crouch":
                mode = MODE_IDEL_SQUAT
                height = self.crouch_height
            elif self.stance == "kneel":
                mode = MODE_IDEL_KNEEL
                height = self.crouch_height
            else:
                mode = MODE_IDLE
                height = -1.0

        return {
            "mode": mode,
            "movement": movement,
            "facing": facing,
            "speed": -1.0,
            "height": height,
            "upper_body_position": self.smoothed_ub.tolist() if self.rifle_hold else None,
            "upper_body_velocity": ub_vel.tolist() if self.rifle_hold else None,
        }


def _spawn_sonic_deploy(port: int, verbose: bool, extra_args: list[str]) -> tuple[subprocess.Popen[bytes], object]:
    """Launch `g1_deploy_onnx_ref --input-type zmq_manager` with clean Unitree CycloneDDS libs."""
    binary = DEPLOY_DIR / "target" / "release" / "g1_deploy_onnx_ref"
    if not binary.exists():
        raise FileNotFoundError(
            f"{binary} not found. Run `just setup-sim` first."
        )

    env = os.environ.copy()
    env.setdefault("TensorRT_ROOT", "/opt/TensorRT")
    env.setdefault("onnxruntime_DIR", "/opt/onnxruntime/lib/cmake/onnxruntime")
    unitree_lib = DEPLOY_DIR / "thirdparty" / "unitree_sdk2" / "thirdparty" / "lib" / "x86_64"
    env["LD_LIBRARY_PATH"] = (
        f"{unitree_lib}:{env['TensorRT_ROOT']}/lib:/opt/onnxruntime/lib:"
        "/opt/ros/jazzy/lib:/usr/local/cuda/lib64"
    )
    env["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"

    cmd = [
        str(binary),
        "lo",
        "policy/release/model_decoder.onnx",
        "reference/example/",
        "--obs-config",
        "policy/release/observation_config.yaml",
        "--encoder-file",
        "policy/release/model_encoder.onnx",
        "--planner-file",
        "planner/target_vel/V2/planner_sonic.onnx",
        "--input-type",
        "zmq_manager",
        "--output-type",
        "all",
        "--zmq-host",
        "localhost",
        "--zmq-port",
        str(port),
        "--disable-crc-check",
        *extra_args,
    ]

    if verbose:
        log_fh = None
        proc = subprocess.Popen(cmd, cwd=DEPLOY_DIR, env=env, stdin=subprocess.DEVNULL)
    else:
        log_fh = DEFAULT_LOG_PATH.open("wb")
        proc = subprocess.Popen(
            ["stdbuf", "-oL", "-eL", *cmd],
            cwd=DEPLOY_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
    return proc, log_fh


def _print_banner(pose_path: Path, port: int, input_port: int) -> None:
    print("=" * 72)
    print(" GR00T GEAR-SONIC Rifle + Crouch Controller (WASD + Shift Sprint + Mouse)")
    print(f"   Pose : {pose_path.name}  |  ZMQ PUB:{port}  |  GLFW Input UDP:{input_port}")
    print("-" * 72)
    print("   1. Wait for `[READY (press ])]`, then press `]` (in window or here)")
    print("   2. Press `9` in the gameplay window to drop G1 to the ground")
    print("   3. Click window (or `M`) to lock Mouse Aim, `F11` for Fullscreen:")
    print("        W / A / S / D      -> 8-way walk / strafe")
    print("        Shift + WASD       -> SPRINT (`RUN`) while held")
    print("        Mouse / Q,E        -> aim yaw (L/R) & pitch (U/D)")
    print("        C / Ctrl / Space   -> toggle CROUCH (Squat / Crouch-Walk)")
    print("        K                  -> toggle ONE-KNEE KNEEL (behind cover)")
    print("        - / =              -> adjust crouch/kneel height (0.25-0.80m)")
    print("        1 / 2 / 3 / 4      -> Slow / Walk / Run / Gun-Walk")
    print("        T                  -> toggle Rifle Upper-Body Hold ON/OFF")
    print("        U / J / H          -> aim rifle Up / Down / Level")
    print("        R                  -> brake   |   O / Ctrl-C -> E-stop & exit")
    print("=" * 72, flush=True)


def _format_status(state: ControllerState, plan: dict[str, object], engine_ready: bool) -> str:
    mode = int(plan["mode"])  # type: ignore[arg-type]
    mode_str = "SPRINT" if (state.sprinting and mode == MODE_RUN) else MODE_NAMES.get(mode, f"MODE_{mode}")
    if state.started:
        policy_str = "ACTIVE"
    elif engine_ready:
        policy_str = "READY (press ])"
    else:
        policy_str = "LOADING TRT..."
    rifle_str = "ON" if state.rifle_hold else "OFF"
    mouse_str = "ON" if state.mouse_aim else "OFF"
    aim_deg = -math.degrees(state.aim_pitch_offset)
    yaw_deg = math.degrees(state.facing_angle) % 360.0
    h_str = f"{state.crouch_height:.2f}m" if state.stance != "stand" else "std"
    return (
        f"\r[{policy_str:15s}] {mode_str:11s} | {state.stance:6s}({h_str:5s}) "
        f"| Rifle:{rifle_str:3s} | Mouse:{mouse_str:3s} | Aim:{aim_deg:+5.1f}d | Yaw:{yaw_deg:5.1f}d  "
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Arrow-key + crouch + rifle-stance ZMQ controller for GR00T GEAR-SONIC."
    )
    parser.add_argument(
        "--rifle-config",
        type=Path,
        default=DEFAULT_RIFLE_CONFIG_YAML,
        help="Path to rifle properties YAML (default: sim/configs/rifle_config.yaml)",
    )
    parser.add_argument(
        "--pose",
        type=Path,
        default=None,
        help="Override rifle stance YAML path (defaults to `pose_yaml` in rifle_config.yaml)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5556,
        help="ZMQ PUB port for GEAR-SONIC ZMQManager (default: 5556)",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=50.0,
        help="Planner publish rate in Hz (default: 50.0)",
    )
    parser.add_argument(
        "--no-spawn",
        action="store_true",
        help="Do not spawn g1_deploy_onnx_ref (publish ZMQ messages only)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Stream g1_deploy_onnx_ref C++ logs directly to stdout",
    )
    parser.add_argument(
        "--crouch-height",
        type=float,
        default=0.48,
        help="Initial crouch/kneel pelvis height in meters (default: 0.48)",
    )
    parser.add_argument(
        "--no-mouse",
        action="store_true",
        help="Start with mouse aiming disabled (toggle anytime with 'M')",
    )
    parser.add_argument(
        "--mouse-yaw-sens",
        type=float,
        default=0.0045,
        help="Mouse horizontal yaw sensitivity in rad/pixel (default: 0.0045)",
    )
    parser.add_argument(
        "--mouse-pitch-sens",
        type=float,
        default=0.0020,
        help="Mouse vertical pitch sensitivity in rad/pixel (default: 0.0020)",
    )
    parser.add_argument(
        "--input-port",
        type=int,
        default=5557,
        help="Localhost UDP port receiving GLFW gameplay window WASD/Shift/Mouse packets (default: 5557)",
    )
    args, extra_deploy_args = parser.parse_known_args()

    rifle_cfg = load_rifle_config(args.rifle_config)
    pose_path = resolve_repo_path(args.pose if args.pose is not None else rifle_cfg["pose_yaml"])
    base_ub = load_upper_body_pose(pose_path)
    state = ControllerState(
        base_upper_body=base_ub,
        mouse_aim=not args.no_mouse,
        crouch_height=float(np.clip(args.crouch_height, 0.25, 0.80)),
        recoil_cfg=dict(rifle_cfg["recoil"]),
    )

    _print_banner(pose_path, args.port, args.input_port)
    x11_mouse = X11MouseTracker()

    # Non-blocking localhost UDP receiver for direct fullscreen GLFW gameplay window input
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp_sock.bind(("127.0.0.1", int(args.input_port)))
    udp_sock.setblocking(False)

    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 100)
    pub.bind(f"tcp://*:{args.port}")

    proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    if not args.no_spawn:
        print(
            f"[INFO] Launching g1_deploy_onnx_ref (--input-type zmq_manager, port {args.port})..."
            + ("" if args.verbose else f" (log: {DEFAULT_LOG_PATH})"),
            flush=True,
        )
        proc, log_fh = _spawn_sonic_deploy(args.port, args.verbose, extra_deploy_args)
        time.sleep(0.35)

    stdin_fd = sys.stdin.fileno()
    is_tty = os.isatty(stdin_fd)
    old_tty = None
    sgr_mouse_enabled = False

    def _set_sgr_mouse(enable: bool) -> None:
        nonlocal sgr_mouse_enabled
        if not is_tty or sgr_mouse_enabled == enable:
            return
        sys.stdout.write("\x1b[?1003h\x1b[?1006h" if enable else "\x1b[?1003l\x1b[?1006l")
        sys.stdout.flush()
        sgr_mouse_enabled = enable

    if is_tty:
        old_tty = termios.tcgetattr(stdin_fd)
        tty.setcbreak(stdin_fd)
        if state.mouse_aim:
            _set_sgr_mouse(True)

    stop_requested = False

    def _on_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    dt = 1.0 / max(args.hz, 10.0)
    pending_esc = b""
    esc_timestamp = 0.0
    last_status_t = 0.0
    last_log_check_t = 0.0
    last_sgr_xy: tuple[int, int] | None = None
    engine_ready = args.no_spawn or args.verbose
    exit_code = 0

    try:
        while not stop_requested and not state.stopped:
            loop_start = time.monotonic()

            if not engine_ready and (loop_start - last_log_check_t) >= 0.25:
                last_log_check_t = loop_start
                if DEFAULT_LOG_PATH.exists():
                    try:
                        if "ZMQManager] Initialized" in DEFAULT_LOG_PATH.read_text(
                            encoding="utf-8", errors="replace"
                        ):
                            engine_ready = True
                    except OSError:
                        pass

            # Check if child C++ deploy process died unexpectedly
            if proc is not None and proc.poll() is not None:
                exit_code = proc.returncode or 1
                if old_tty is not None:
                    termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)
                    old_tty = None
                print(f"\n[ERROR] g1_deploy_onnx_ref exited with code {exit_code}.", file=sys.stderr)
                if not args.verbose and DEFAULT_LOG_PATH.exists():
                    lines = DEFAULT_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
                    print("--- Last 25 lines of /tmp/g1_deploy_rifle.log ---", file=sys.stderr)
                    for line in lines[-25:]:
                        print(line, file=sys.stderr)
                break

            # 1. Drain all UDP input packets from the fullscreen GLFW gameplay window
            move_key_pressed = False
            glfw_mouse_dx, glfw_mouse_dy = 0.0, 0.0
            got_glfw_pkt = False
            latest_glfw_pkt: dict[str, object] | None = None
            while True:
                try:
                    raw_udp, _ = udp_sock.recvfrom(4096)
                except BlockingIOError:
                    break
                except OSError:
                    break
                try:
                    pkt = json.loads(raw_udp.decode("utf-8"))
                except Exception:
                    continue
                got_glfw_pkt = True
                latest_glfw_pkt = pkt
                glfw_mouse_dx += float(pkt.get("mouse_dx", 0.0))
                glfw_mouse_dy += float(pkt.get("mouse_dy", 0.0))
                for ev_tok in pkt.get("events", []):
                    ev = state.apply_token(str(ev_tok))
                    if ev == "start":
                        cmd_msg = build_command_message(start=True, stop=False, planner=True)
                        for _ in range(3):
                            pub.send(cmd_msg)
                            time.sleep(0.01)
                    elif ev == "stop":
                        stop_requested = True

            crosshair_driven = False
            if latest_glfw_pkt is not None:
                mx = float(latest_glfw_pkt.get("move_x", 0.0))
                my = float(latest_glfw_pkt.get("move_y", 0.0))
                sp = bool(latest_glfw_pkt.get("sprint", False))
                if state.apply_continuous_move(mx, my, sp):
                    move_key_pressed = True
                if bool(latest_glfw_pkt.get("crosshair_active", False)):
                    # Direct closed-loop crosshair-convergent aiming from gameplay_viewer!
                    crosshair_driven = True
                    state.facing_angle = float(latest_glfw_pkt.get("aim_facing_yaw", state.facing_angle))
                    state.aim_waist_yaw = float(
                        np.clip(float(latest_glfw_pkt.get("aim_waist_yaw", 0.0)), -0.52, 0.52)
                    )
                    state.aim_pitch_offset = float(
                        np.clip(float(latest_glfw_pkt.get("aim_pitch_cmd", state.aim_pitch_offset)), -0.62, 0.52)
                    )
                else:
                    turn_val = float(latest_glfw_pkt.get("turn", 0.0))
                    if turn_val != 0.0:
                        state.facing_angle += turn_val * 2.2 * dt
                    pitch_val = float(latest_glfw_pkt.get("pitch_key", 0.0))
                    if pitch_val != 0.0:
                        state.aim_pitch_offset = float(
                            np.clip(state.aim_pitch_offset + pitch_val * 0.9 * dt, -0.45, 0.45)
                        )

            # 2. Poll X11 cursor delta only when GLFW window isn't already driving crosshair / mouse-lock
            x11_dx, x11_dy = (
                (0, 0)
                if (crosshair_driven or (got_glfw_pkt and (glfw_mouse_dx != 0.0 or glfw_mouse_dy != 0.0)))
                else (x11_mouse.poll_delta() if state.mouse_aim else (0, 0))
            )
            sgr_dx, sgr_dy = 0, 0

            # 3. Non-blocking read of all available terminal input (works side-by-side!)
            if is_tty:
                while True:
                    ready, _, _ = select.select([stdin_fd], [], [], 0.0)
                    if not ready:
                        break
                    raw = os.read(stdin_fd, 256)
                    if not raw:
                        stop_requested = True
                        break
                    tokens, pending_esc = parse_input_tokens(pending_esc + raw)
                    if pending_esc:
                        esc_timestamp = time.monotonic()
                    for tok in tokens:
                        if tok.startswith("MOUSE:"):
                            _, btn_s, col_s, row_s, _kind = tok.split(":")
                            btn, col, row = int(btn_s), int(col_s), int(row_s)
                            # Motion without button held (btn == 35 in SGR 1003 mode)
                            if btn == 35 and state.mouse_aim:
                                if last_sgr_xy is not None:
                                    dc = col - last_sgr_xy[0]
                                    dr = row - last_sgr_xy[1]
                                    if abs(dc) <= 25 and abs(dr) <= 25:
                                        sgr_dx += dc
                                        sgr_dy += dr
                                last_sgr_xy = (col, row)
                            else:
                                last_sgr_xy = (col, row)
                            continue
                        if tok in ("w", "W", "s", "S", "a", "A", "d", "D", "UP", "DOWN", "SHIFT_LEFT", "SHIFT_RIGHT", ",", "."):
                            move_key_pressed = True
                        ev = state.apply_token(tok)
                        if ev == "start":
                            # Pulse start command a few times so ZMQ subscriber is guaranteed to latch it
                            cmd_msg = build_command_message(start=True, stop=False, planner=True)
                            for _ in range(3):
                                pub.send(cmd_msg)
                                time.sleep(0.01)
                        elif ev == "mouse_toggle":
                            _set_sgr_mouse(state.mouse_aim)
                            x11_mouse.reset()
                            last_sgr_xy = None
                        elif ev == "stop":
                            stop_requested = True
                            break

                # Discard stale incomplete escape byte after 35 ms
                if pending_esc and (time.monotonic() - esc_timestamp) > 0.035:
                    pending_esc = b""

            # Prefer direct crosshair aiming -> GLFW mouse deltas -> X11 deltas -> terminal SGR deltas
            if not crosshair_driven:
                if glfw_mouse_dx != 0.0 or glfw_mouse_dy != 0.0:
                    state.apply_mouse_delta(
                        glfw_mouse_dx, glfw_mouse_dy, args.mouse_yaw_sens, args.mouse_pitch_sens
                    )
                elif x11_dx != 0 or x11_dy != 0:
                    state.apply_mouse_delta(x11_dx, x11_dy, args.mouse_yaw_sens, args.mouse_pitch_sens)
                elif sgr_dx != 0 or sgr_dy != 0:
                    # Terminal cell is ~9x18 px -> scale cell deltas to match pixel sensitivity
                    state.apply_mouse_delta(
                        sgr_dx * 9.0, sgr_dy * 18.0, args.mouse_yaw_sens, args.mouse_pitch_sens
                    )

            # Advance controller state and publish 50 Hz planner packet
            plan = state.step(dt, move_key_pressed)
            planner_msg = build_planner_message(
                mode=int(plan["mode"]),  # type: ignore[arg-type]
                movement=plan["movement"],  # type: ignore[arg-type]
                facing=plan["facing"],  # type: ignore[arg-type]
                speed=float(plan["speed"]),  # type: ignore[arg-type]
                height=float(plan["height"]),  # type: ignore[arg-type]
                upper_body_position=plan["upper_body_position"],  # type: ignore[arg-type]
                upper_body_velocity=plan["upper_body_velocity"],  # type: ignore[arg-type]
            )
            pub.send(planner_msg)

            now = time.monotonic()
            if not args.verbose and (now - last_status_t) >= 0.08:
                sys.stdout.write(_format_status(state, plan, engine_ready))
                sys.stdout.flush()
                last_status_t = now

            elapsed = time.monotonic() - loop_start
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        # Always send graceful E-stop command before shutting down
        try:
            stop_msg = build_command_message(start=False, stop=True, planner=True)
            for _ in range(3):
                pub.send(stop_msg)
                time.sleep(0.01)
        except Exception:
            pass

        _set_sgr_mouse(False)
        x11_mouse.close()
        try:
            udp_sock.close()
        except Exception:
            pass
        if old_tty is not None:
            termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_tty)

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass

        pub.close(linger=50)
        if not args.verbose:
            print("\n[OK] Rifle ZMQ controller stopped.")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
