#!/usr/bin/env python3
"""Modular Policy Router blending GEAR-SONIC with a pretrained/trained G1 stair or unified policy.

Hooks cleanly into `sim_env.compute_body_torques()` inside `run_paintball_sim.py`
without modifying anything inside `thirdparty/GR00T-WholeBodyControl`:
  - `active_policy == "SONIC"` (`alpha = 0`): passes 100% of GEAR-SONIC's torques through.
  - `active_policy == "STAIR"` (`alpha -> 1` over `blend_duration_s`): runs the loaded
    `.onnx` (ONNX Runtime) or `.pt` (TorchScript) RL policy at 50 Hz using proprioception
    + live Head RGB-D / raycast `height_scan` + live tactical stance height & aim commands,
    while driving G1's upper body with crisp C-clamp M4A1 rifle aiming & recoil!
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import random
import threading
import time
from typing import Any

import mujoco
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAIR_CONFIG_YAML = REPO_ROOT / "sim" / "configs" / "stair_policy_config.yaml"

# MuJoCo 29-DOF body joint names (exact order in g1_29dof_with_hand.xml / Unitree SDK2)
BODY_29_MUJOCO_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

# IsaacLab interleaved order -> MuJoCo index for 12 leg DOFs and 29 full-body DOFs
LEG_12_ISAACLAB_IN_MUJOCO = np.array([0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11], dtype=np.int32)
BODY_29_ISAACLAB_IN_MUJOCO = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
    dtype=np.int32,
)

# IsaacLab G1_MINIMAL_CFG 37-DOF spec (used by Isaac-Velocity-Rough-G1 checkpoints):
ISAACLAB_G1_37_SPEC: tuple[tuple[int, float], ...] = (
    (0, -0.20), (6, -0.20), (12, 0.00),
    (1, 0.00), (7, 0.00), (15, 0.35), (22, 0.35),
    (2, 0.00), (8, 0.00), (16, 0.16), (23, -0.16),
    (3, 0.42), (9, 0.42), (17, 0.00), (24, 0.00),
    (4, -0.23), (10, -0.23), (18, 0.87), (25, 0.87),
    (5, 0.00), (11, 0.00), (19, 0.00), (26, 0.00),
    (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00),
    (-1, 0.00), (-1, 0.00), (-1, 1.00), (-1, 0.00), (-1, 0.00), (-1, -1.00),
    (-1, 0.52), (-1, -0.52),
)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_stair_policy_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = DEFAULT_STAIR_CONFIG_YAML if path is None else Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Stair policy config not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


class LoadedRLPolicy:
    """Thin inference wrapper supporting both `.onnx` (ONNX Runtime) and `.pt` (TorchScript)."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.path = checkpoint_path
        self.backend: str = "none"
        self._ort_session = None
        self._ort_input_name: str | None = None
        self._torch_model = None
        self.expected_obs_dim: int | None = None
        self.expected_act_dim: int | None = None

        suffix = checkpoint_path.suffix.lower()
        if suffix == ".onnx":
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(checkpoint_path), providers=["CPUExecutionProvider"]
            )
            inp = self._ort_session.get_inputs()[0]
            out = self._ort_session.get_outputs()[0]
            self._ort_input_name = inp.name
            if len(inp.shape) >= 2 and isinstance(inp.shape[-1], int):
                self.expected_obs_dim = int(inp.shape[-1])
            if len(out.shape) >= 2 and isinstance(out.shape[-1], int):
                self.expected_act_dim = int(out.shape[-1])
            self.backend = "onnxruntime"
        elif suffix in (".pt", ".pth"):
            import torch

            self._torch_model = torch.jit.load(str(checkpoint_path), map_location="cpu")
            self._torch_model.eval()
            self.backend = "torchscript"
        else:
            raise ValueError(f"Unsupported stair policy checkpoint format '{suffix}' (expected .onnx or .pt)")

    def infer(self, obs: np.ndarray) -> np.ndarray:
        obs_2d = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if self.backend == "onnxruntime":
            assert self._ort_session is not None and self._ort_input_name is not None
            out = self._ort_session.run(None, {self._ort_input_name: obs_2d})[0]
            return np.asarray(out, dtype=np.float64).reshape(-1)
        if self.backend == "torchscript":
            import torch

            with torch.no_grad():
                t_out = self._torch_model(torch.from_numpy(obs_2d))
            return t_out.cpu().numpy().astype(np.float64).reshape(-1)
        raise RuntimeError("No stair policy backend loaded.")


class StairPolicyRouter:
    """Routes between GEAR-SONIC and a drop-in G1 stair-climbing or unified RL policy."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        config_path: Path | None = None,
        rifle_pose_path: Path | None = None,
    ) -> None:
        self.mj_model = mj_model
        self.cfg = load_stair_policy_config(config_path)
        self.router_cfg = self.cfg.get("router", {})
        self.pol_cfg = self.cfg.get("policy", {})

        self.checkpoint_path = _resolve_path(
            self.cfg.get("checkpoint_path", "policies/checkpoints/g1_rough_isaaclab/policy.onnx")
        )
        self.policy: LoadedRLPolicy | None = None
        self.load_error: str | None = None
        if self.checkpoint_path.exists():
            try:
                self.policy = LoadedRLPolicy(self.checkpoint_path)
                print(
                    f"[StairRouter] Loaded {self.policy.backend} policy: {self.checkpoint_path.parent.name}/{self.checkpoint_path.name} "
                    f"(obs_dim={self.policy.expected_obs_dim}, act_dim={self.policy.expected_act_dim})",
                    flush=True,
                )
            except Exception as exc:
                self.load_error = str(exc)
                print(f"[StairRouter] WARNING: failed to load {self.checkpoint_path}: {exc}", flush=True)
        else:
            print(
                f"[StairRouter] Head RGB-D perception ready; no checkpoint at "
                f"{self.checkpoint_path.relative_to(REPO_ROOT)} (run `just fetch-stair-policy` or `just train-paintball`)",
                flush=True,
            )

        # Resolve MuJoCo qpos/qvel indices for G1's 29 body joints
        self._qpos_adr = np.array(
            [mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        self._qvel_adr = np.array(
            [mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        self._pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self._torso_id < 0:
            self._torso_id = self._pelvis_id

        # Collect all body IDs belonging to G1 + rifle so downward raycasts hit only world terrain
        self._robot_bodies: set[int] = set()
        for b in range(mj_model.nbody):
            cur = b
            while cur > 0:
                if cur == self._pelvis_id:
                    self._robot_bodies.add(b)
                    break
                cur = int(mj_model.body_parentid[cur])

        # Load upper-body C-clamp rifle targets (17 DOFs in MuJoCo order: indices 12..28)
        self.upper_target_17 = np.zeros(17, dtype=np.float64)
        if rifle_pose_path is not None and rifle_pose_path.exists():
            pose_yaml = yaml.safe_load(rifle_pose_path.read_text(encoding="utf-8")) or {}
            angles = pose_yaml.get("joint_angles", {})
            for i, jname in enumerate(BODY_29_MUJOCO_NAMES[12:]):
                self.upper_target_17[i] = float(angles.get(jname, 0.0))

        self.action_dof = int(self.pol_cfg.get("action_dof", 37))
        self.obs_dof = int(self.pol_cfg.get("obs_dof", self.action_dof))
        self.joint_order = str(self.pol_cfg.get("joint_order", "isaaclab_g1_37")).lower()
        self.control_dt = float(self.pol_cfg.get("control_dt", 0.02))

        raw_scale = self.pol_cfg.get("action_scale", 0.5)
        if isinstance(raw_scale, (list, tuple)):
            self.action_scale: float | np.ndarray = np.asarray(raw_scale, dtype=np.float64)
        else:
            self.action_scale = float(raw_scale)

        self.obs_terms = list(
            self.pol_cfg.get(
                "obs_terms",
                ["base_lin_vel", "ang_vel", "projected_gravity", "commands", "dof_pos", "dof_vel", "actions", "height_scan"],
            )
        )
        self.obs_scales = dict(self.pol_cfg.get("obs_scales", {}))
        self.history_len = max(1, int(self.pol_cfg.get("history_length", 1)))
        self.history_layout = str(self.pol_cfg.get("history_layout", "frame_major")).lower()
        self.height_scan_source = str(self.pol_cfg.get("height_scan_source", "rgbd_fused")).lower()
        self.height_scan_frame = str(self.pol_cfg.get("height_scan_frame", "torso_link")).lower()
        self.height_scan_offset = float(self.pol_cfg.get("height_scan_offset", 0.5))
        self.height_scan_clip = float(self.pol_cfg.get("height_scan_clip", 1.0))
        _hmin = self.pol_cfg.get("height_scan_min_dist", None)
        _hmax = self.pol_cfg.get("height_scan_max_dist", None)
        self.height_scan_min_dist: float | None = float(_hmin) if _hmin is not None else None
        self.height_scan_max_dist: float | None = float(_hmax) if _hmax is not None else None
        self.preserve_upper_body = bool(self.router_cfg.get("preserve_upper_body_rifle", True))
        self.allow_policy_waist_yaw = bool(self.router_cfg.get("allow_policy_waist_yaw", True))

        default_legs = np.asarray(self.pol_cfg["default_leg_angles"], dtype=np.float64)
        if "default_upper_angles" in self.pol_cfg:
            self.default_upper_17 = np.asarray(self.pol_cfg["default_upper_angles"], dtype=np.float64)
        else:
            self.default_upper_17 = self.upper_target_17.copy()
        self.default_29 = np.concatenate([default_legs, self.default_upper_17])

        self.leg_kps = np.asarray(self.pol_cfg["leg_kps"], dtype=np.float64)
        self.leg_kds = np.asarray(self.pol_cfg["leg_kds"], dtype=np.float64)
        self.upper_kps = np.asarray(self.pol_cfg["upper_kps"], dtype=np.float64)
        self.upper_kds = np.asarray(self.pol_cfg["upper_kds"], dtype=np.float64)
        self._kps_29 = np.concatenate([self.leg_kps, self.upper_kps])
        self._kds_29 = np.concatenate([self.leg_kds, self.upper_kds])

        # Precompute 17x11 height_scan grid offsets ([-0.8..+0.8] x [-0.5..+0.5], ordering='xy')
        _ix = np.round(np.arange(-0.8, 0.8 + 1e-6, 0.1), 4)
        _iy = np.round(np.arange(-0.5, 0.5 + 1e-6, 0.1), 4)
        _gx, _gy = np.meshgrid(_ix, _iy, indexing="xy")
        self._ray_grid_xy = np.stack([_gx.reshape(-1), _gy.reshape(-1)], axis=-1).astype(np.float64)
        self._dir_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._ray_geomid = np.zeros(1, dtype=np.int32)

        self._lock = threading.Lock()
        default_mode = str(
            self.router_cfg.get("default_route_mode", "AUTO" if self.router_cfg.get("auto_route", True) else "SONIC")
        ).upper()
        self.route_mode: str = default_mode if default_mode in ("AUTO", "STAIR", "SONIC") else "AUTO"
        self.active_policy: str = "STAIR" if (self.route_mode == "STAIR" and self.policy is not None) else "SONIC"
        self.blend_alpha: float = 1.0 if self.active_policy == "STAIR" else 0.0
        self._blend_rate = 1.0 / max(float(self.router_cfg.get("blend_duration_s", 0.30)), 0.05)

        self._stair_confirm_count = 0
        self._last_stair_seen_t = 0.0
        self._terrain_label = "FLAT"
        self._rgbd_sensor = None
        self._lidar_sensor = None
        self._last_sensor_coverage: float = 0.0
        self._rgbd_height_scan = np.zeros(187, dtype=np.float32)
        self._rgbd_height_valid = np.zeros(187, dtype=bool)
        self._cmd_target = np.zeros(3, dtype=np.float64)
        self._cmd_vel = np.zeros(3, dtype=np.float64)
        self._stand_h = float(self.router_cfg.get("stand_height_m", 0.74))
        self._stance_height_target: float = self._stand_h
        self._stance_height: float = self._stand_h
        self._aim_pitch_target: float = 0.0
        self._aim_pitch: float = 0.0
        self._aim_yaw_target: float = 0.0
        self._aim_yaw: float = 0.0
        self._recoil_pitch: float = 0.0
        self._recoil_yaw: float = 0.0
        self._rifle_hold_enabled: bool = True
        self._last_action = np.zeros(self.action_dof, dtype=np.float64)
        self._target_29 = np.concatenate([default_legs, self.upper_target_17])
        self._obs_history: deque[list[np.ndarray]] = deque(maxlen=self.history_len)
        self._sim_time = 0.0
        self._last_infer_time = -1.0

    @property
    def has_checkpoint(self) -> bool:
        return self.policy is not None

    @property
    def is_unified_policy(self) -> bool:
        return "stance_height_cmd" in self.obs_terms

    def attach_rgbd_sensor(self, rgbd_sensor: Any) -> None:
        """Attach live HeadRGBDSensor so 50 Hz policy ticks sample its rolling map at zero latency."""
        with self._lock:
            self._rgbd_sensor = rgbd_sensor

    def attach_lidar_sensor(self, lidar_sensor: Any) -> None:
        """Attach live 360° Lidar3DSensor so 50 Hz policy ticks sample 360° terrain elevation."""
        with self._lock:
            self._lidar_sensor = lidar_sensor

    @property
    def last_sensor_coverage(self) -> float:
        """Fraction [0..1] of the 187 height_scan cells filled directly by live LiDAR/RGB-D."""
        return self._last_sensor_coverage

    def cycle_route_mode(self) -> str:
        """Cycle manual override: AUTO -> STAIR -> SONIC -> AUTO (bound to 'G' key)."""
        with self._lock:
            order = ("AUTO", "STAIR", "SONIC")
            self.route_mode = order[(order.index(self.route_mode) + 1) % len(order)]
            print(f"[StairRouter] Route mode -> {self.route_mode}", flush=True)
            return self.route_mode

    def trigger_recoil_kick(
        self,
        *,
        pitch_kick_rad: float = 0.052,
        max_pitch_rad: float = 0.24,
        yaw_jitter_rad: float = 0.016,
        max_yaw_rad: float = 0.06,
    ) -> None:
        """Inject kinematic muzzle-climb + yaw bounce when shooting while on stairs/unified mode."""
        with self._lock:
            self._recoil_pitch = max(-abs(max_pitch_rad), self._recoil_pitch - abs(pitch_kick_rad))
            self._recoil_yaw = float(
                np.clip(self._recoil_yaw + random.uniform(-yaw_jitter_rad, yaw_jitter_rad), -max_yaw_rad, max_yaw_rad)
            )

    def _compute_upper_target_17(self, base_waist_yaw: float | None = None) -> np.ndarray:
        """Build 17-DOF upper-body targets from rifle_stance_pose + live aim_pitch/aim_yaw/recoil."""
        if not self._rifle_hold_enabled:
            return self.default_upper_17.copy()

        target = self.upper_target_17.copy()
        total_pitch = self._aim_pitch + self._recoil_pitch
        pitch_bias = float(self.router_cfg.get("aim_pitch_level_bias_rad", 0.0))
        sh_ratio = float(self.router_cfg.get("aim_shoulder_ratio", 0.72))
        wp_ratio = float(self.router_cfg.get("aim_waist_pitch_ratio", 0.28))
        wp_max = float(self.router_cfg.get("max_waist_pitch_rad", 0.22))
        max_wyaw = float(self.router_cfg.get("max_aim_yaw_rad", 0.52))

        wy_base = float(target[0]) if base_waist_yaw is None else float(base_waist_yaw)
        target[0] = float(np.clip(wy_base + self._aim_yaw + self._recoil_yaw, -max_wyaw, max_wyaw))
        target[1] = 0.0  # Keep waist_roll level for balance
        target[2] = float(np.clip(wp_ratio * total_pitch, -wp_max, wp_max))
        sh_delta = sh_ratio * total_pitch + pitch_bias
        target[3] = float(np.clip(self.upper_target_17[3] + sh_delta, -2.2, 0.7))   # left_shoulder_pitch
        target[10] = float(np.clip(self.upper_target_17[10] + sh_delta, -2.2, 0.7)) # right_shoulder_pitch
        return target

    def update_perception(
        self,
        terrain_label: str,
        height_scan: np.ndarray | None,
        *,
        height_scan_valid: np.ndarray | None = None,
        move_x: float = 0.0,
        move_y: float = 0.0,
        turn: float = 0.0,
        sprint: bool = False,
        stance_height: float | None = None,
        aim_pitch: float = 0.0,
        aim_yaw: float = 0.0,
        rifle_hold: bool = True,
    ) -> None:
        """Called by gameplay_viewer at ~15-60 Hz with live head RGB-D perception + user commands."""
        now = time.monotonic()
        with self._lock:
            self._terrain_label = terrain_label
            if height_scan is not None:
                flat = np.asarray(height_scan, dtype=np.float32).reshape(-1)
                if flat.shape[0] == 187:
                    self._rgbd_height_scan = flat
                    if height_scan_valid is not None:
                        self._rgbd_height_valid = np.asarray(height_scan_valid, dtype=bool).reshape(-1)
                    else:
                        self._rgbd_height_valid = np.ones(187, dtype=bool)

            max_vx = float(
                self.pol_cfg.get("sprint_lin_vel_x", self.pol_cfg.get("max_lin_vel_x", 0.50))
                if (sprint and move_x > 0.0)
                else self.pol_cfg.get("max_lin_vel_x", 0.50)
            )
            self._cmd_target[0] = float(np.clip(move_x, -1.0, 1.0)) * max_vx
            self._cmd_target[1] = float(np.clip(move_y, -1.0, 1.0)) * float(self.pol_cfg.get("max_lin_vel_y", 0.25))
            self._cmd_target[2] = float(np.clip(turn, -1.0, 1.0)) * float(self.pol_cfg.get("max_ang_vel_z", 0.65))

            if stance_height is not None:
                self._stance_height_target = float(np.clip(stance_height, 0.45, 0.78))

            max_p = float(self.router_cfg.get("max_aim_pitch_rad", 0.48))
            max_y = float(self.router_cfg.get("max_aim_yaw_rad", 0.52))
            self._aim_pitch_target = float(np.clip(aim_pitch, -max_p, max_p))
            self._aim_yaw_target = float(np.clip(aim_yaw, -max_y, max_y))
            self._rifle_hold_enabled = bool(rifle_hold)

            route_ramps = bool(self.router_cfg.get("route_on_ramps", True))
            is_stair_terrain = terrain_label in ("STAIRS_UP", "STAIRS_DOWN") or (
                route_ramps and terrain_label in ("RAMP_UP", "RAMP_DOWN")
            )
            if is_stair_terrain:
                self._stair_confirm_count += 1
                self._last_stair_seen_t = now
            else:
                self._stair_confirm_count = 0

            if self.policy is None:
                self.active_policy = "SONIC"
                return

            if self.route_mode == "SONIC":
                self.active_policy = "SONIC"
            elif self.route_mode == "STAIR":
                if self.active_policy != "STAIR":
                    self._obs_history.clear()
                    self._last_action[:] = 0.0
                self.active_policy = "STAIR"
            else:  # AUTO
                enter_n = int(self.router_cfg.get("enter_confirm_frames", 3))
                exit_hold = float(self.router_cfg.get("exit_flat_hold_s", 2.2))
                if self.active_policy == "SONIC" and self._stair_confirm_count >= enter_n:
                    self.active_policy = "STAIR"
                    self._obs_history.clear()
                    self._last_action[:] = 0.0
                    print(f"[StairRouter] Auto-switched SONIC -> STAIR ({terrain_label})", flush=True)
                elif self.active_policy == "STAIR" and (now - self._last_stair_seen_t) >= exit_hold:
                    self.active_policy = "SONIC"
                    print("[StairRouter] Auto-switched STAIR -> SONIC (FLAT terrain)", flush=True)

    def _compute_raycast_height_scan(self, mj_data: mujoco.MjData, mask: np.ndarray | None = None) -> np.ndarray:
        """Compute torso/pelvis-centered 17x11 height_scan via downward MuJoCo mj_ray."""
        frame_id = self._pelvis_id if self.height_scan_frame == "pelvis" else self._torso_id
        p_frame = mj_data.xpos[frame_id]
        R_pel = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        fz = float(p_frame[2])
        px = float(p_frame[0])
        py = float(p_frame[1])
        hscan = np.zeros(187, dtype=np.float32)
        clip_h = self.height_scan_clip
        hoff = self.height_scan_offset
        geomid = self._ray_geomid
        dir_down = self._dir_down
        robot_bodies = self._robot_bodies
        pnt = np.zeros(3, dtype=np.float64)

        for k in range(187):
            if mask is not None and not mask[k]:
                continue
            lx = float(self._ray_grid_xy[k, 0])
            ly = float(self._ray_grid_xy[k, 1])
            pnt[0] = px + cy * lx - sy * ly
            pnt[1] = py + sy * lx + cy * ly
            z_cur = fz + 1.5
            hit_z = fz - 0.74
            for _ in range(8):
                pnt[2] = z_cur
                dist = mujoco.mj_ray(self.mj_model, mj_data, pnt, dir_down, None, 1, -1, geomid)
                if dist < 0.0 or geomid[0] < 0:
                    break
                z_hit = z_cur - dist
                if int(self.mj_model.geom_bodyid[int(geomid[0])]) not in robot_bodies:
                    hit_z = z_hit
                    break
                z_cur = z_hit - 0.02
            hscan[k] = float(np.clip(fz - hit_z - hoff, -clip_h, clip_h))
        return hscan

    def _clamp_height_scan(self, scan: np.ndarray) -> np.ndarray:
        """Clamp terrain-relative height scan so vertical walls/handrails never inject OOD spikes."""
        lo = self.height_scan_min_dist
        hi = self.height_scan_max_dist
        if lo is not None or hi is not None:
            return np.clip(
                scan,
                lo if lo is not None else -self.height_scan_clip,
                hi if hi is not None else self.height_scan_clip,
            )
        return scan

    def _get_height_scan(self, mj_data: mujoco.MjData) -> np.ndarray:
        src = self.height_scan_source
        if src == "raycast":
            self._last_sensor_coverage = 0.0
            return self._clamp_height_scan(self._compute_raycast_height_scan(mj_data))

        use_pel = self.height_scan_frame == "pelvis"
        lidar_scan = np.zeros(187, dtype=np.float32)
        lidar_valid = np.zeros(187, dtype=bool)
        if self._lidar_sensor is not None and src in ("lidar", "lidar_only", "lidar_rgbd_fused"):
            lidar_scan, lidar_valid = self._lidar_sensor.sample_isaaclab_height_scan(
                mj_data,
                height_offset=self.height_scan_offset,
                height_clip=self.height_scan_clip,
                use_pelvis_frame=use_pel,
            )

        rgbd_scan = self._rgbd_height_scan
        rgbd_valid = self._rgbd_height_valid
        if self._rgbd_sensor is not None and src in ("rgbd_fused", "rgbd_only", "lidar_rgbd_fused"):
            rgbd_scan, rgbd_valid = self._rgbd_sensor.sample_isaaclab_height_scan(
                mj_data,
                height_offset=self.height_scan_offset,
                height_clip=self.height_scan_clip,
                use_pelvis_frame=use_pel,
            )

        if src == "lidar_rgbd_fused":
            # Fuse 360° LiDAR + Head RGB-D: average where both see terrain, otherwise take whichever sees it
            both = lidar_valid & rgbd_valid
            only_l = lidar_valid & ~rgbd_valid
            only_r = rgbd_valid & ~lidar_valid
            fused_valid = lidar_valid | rgbd_valid
            out = np.zeros(187, dtype=np.float32)
            out[both] = 0.65 * lidar_scan[both] + 0.35 * rgbd_scan[both]
            out[only_l] = lidar_scan[only_l]
            out[only_r] = rgbd_scan[only_r]
            self._last_sensor_coverage = float(np.mean(fused_valid))
            if np.all(fused_valid):
                return self._clamp_height_scan(out)
            missing = ~fused_valid
            ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
            out[missing] = ray_fill[missing]
            return self._clamp_height_scan(out)

        if src == "lidar_only":
            self._last_sensor_coverage = float(np.mean(lidar_valid))
            out = lidar_scan.copy()
            missing = ~lidar_valid
            if np.any(missing):
                out[missing] = float(np.clip(0.74 - self.height_scan_offset, -self.height_scan_clip, self.height_scan_clip))
            return self._clamp_height_scan(out)

        if src == "lidar":
            self._last_sensor_coverage = float(np.mean(lidar_valid))
            if np.all(lidar_valid):
                return self._clamp_height_scan(lidar_scan.copy())
            out = lidar_scan.copy()
            missing = ~lidar_valid
            ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
            out[missing] = ray_fill[missing]
            return self._clamp_height_scan(out)

        if src == "rgbd_only":
            self._last_sensor_coverage = float(np.mean(rgbd_valid))
            out = rgbd_scan.copy()
            missing = ~rgbd_valid
            if np.any(missing):
                out[missing] = float(np.clip(0.74 - self.height_scan_offset, -self.height_scan_clip, self.height_scan_clip))
            return self._clamp_height_scan(out)

        # Default: rgbd_fused — live Head RGB-D rolling map where observed + mj_ray fill for unseen rear cells
        self._last_sensor_coverage = float(np.mean(rgbd_valid))
        if np.all(rgbd_valid):
            return self._clamp_height_scan(rgbd_scan.copy())
        out = rgbd_scan.copy()
        missing = ~rgbd_valid
        ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
        out[missing] = ray_fill[missing]
        return self._clamp_height_scan(out)

    def _build_observation(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Assemble the configured observation vector from MuJoCo state + height_scan + commands."""
        q_29 = mj_data.qpos[self._qpos_adr]
        dq_29 = mj_data.qvel[self._qvel_adr]

        # MuJoCo freejoint: qvel[0:3] is world linear vel; qvel[3:6] is ALREADY body-frame angular vel!
        R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        lin_vel_body = R.T @ mj_data.qvel[0:3]
        ang_vel_body = mj_data.qvel[3:6]
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        if self.joint_order == "isaaclab_g1_37":
            q_sel = np.zeros(37, dtype=np.float64)
            dq_sel = np.zeros(37, dtype=np.float64)
            for i37, (m29, dpos) in enumerate(ISAACLAB_G1_37_SPEC):
                if m29 >= 0:
                    q_val = q_29[m29]
                    if m29 == 12 and self.preserve_upper_body and self._rifle_hold_enabled:
                        q_val = q_val - self._aim_yaw
                    q_sel[i37] = q_val - dpos
                    dq_sel[i37] = dq_29[m29]
        elif self.obs_dof == 12:
            idx = LEG_12_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(12)
            q_sel = q_29[idx] - self.default_29[idx]
            dq_sel = dq_29[idx]
        else:
            idx = BODY_29_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(29)
            q_sel = q_29[idx] - self.default_29[idx]
            dq_sel = dq_29[idx]

        upper_des_17 = self._compute_upper_target_17()
        clip_o = float(self.pol_cfg.get("clip_obs", 100.0))
        blocks: list[np.ndarray] = []
        for term in self.obs_terms:
            if term == "base_lin_vel":
                b = lin_vel_body * float(self.obs_scales.get("base_lin_vel", 1.0))
            elif term == "ang_vel":
                b = ang_vel_body * float(self.obs_scales.get("ang_vel", 1.0))
            elif term == "projected_gravity":
                b = proj_grav * float(self.obs_scales.get("projected_gravity", 1.0))
            elif term == "commands":
                s_lin = float(self.obs_scales.get("cmd_lin_vel", self.obs_scales.get("lin_vel", 1.0)))
                s_ang = float(self.obs_scales.get("cmd_ang_vel", self.obs_scales.get("ang_vel", 1.0)))
                b = np.array([self._cmd_vel[0] * s_lin, self._cmd_vel[1] * s_lin, self._cmd_vel[2] * s_ang])
            elif term == "dof_pos":
                b = q_sel * float(self.obs_scales.get("dof_pos", 1.0))
            elif term == "dof_vel":
                b = dq_sel * float(self.obs_scales.get("dof_vel", 1.0))
            elif term == "actions":
                b = self._last_action
            elif term == "phase":
                period = float(self.pol_cfg.get("gait_period", 0.8))
                ph = (self._sim_time % period) / period
                b = np.array([math.sin(2.0 * math.pi * ph), math.cos(2.0 * math.pi * ph)])
            elif term == "height_scan":
                b = self._get_height_scan(mj_data).astype(np.float64) * float(self.obs_scales.get("height_scan", 1.0))
            elif term == "stance_height_cmd":
                b = np.array([self._stance_height], dtype=np.float64)
            elif term == "aim_pitch_yaw_cmd":
                hold_f = 1.0 if self._rifle_hold_enabled else 0.0
                b = np.array([self._aim_pitch * hold_f, self._aim_yaw * hold_f, hold_f], dtype=np.float64)
            elif term == "upper_body_target":
                b = upper_des_17 - self.default_upper_17
            else:
                continue
            blocks.append(np.clip(b.astype(np.float32), -clip_o, clip_o))

        if self.history_len == 1:
            return np.concatenate(blocks)

        if not self._obs_history:
            for _ in range(self.history_len):
                self._obs_history.append(blocks)
        else:
            self._obs_history.append(blocks)

        if self.history_layout == "term_major":
            n_terms = len(blocks)
            ordered: list[np.ndarray] = []
            for ti in range(n_terms):
                for frame in self._obs_history:
                    ordered.append(frame[ti])
            return np.concatenate(ordered)

        return np.concatenate([np.concatenate(frame) for frame in self._obs_history])

    def blend_torques(self, mj_data: mujoco.MjData, sonic_torques_29: np.ndarray, sim_dt: float) -> np.ndarray:
        """Blend GEAR-SONIC torques with stair/unified policy torques inside 500 Hz `compute_body_torques()`."""
        with self._lock:
            self._sim_time += sim_dt
            want_stair = (self.policy is not None) and (self.active_policy == "STAIR")
            target_alpha = 1.0 if want_stair else 0.0
            if self.blend_alpha < target_alpha:
                self.blend_alpha = min(1.0, self.blend_alpha + self._blend_rate * sim_dt)
            elif self.blend_alpha > target_alpha:
                self.blend_alpha = max(0.0, self.blend_alpha - self._blend_rate * sim_dt)

            alpha = self.blend_alpha
            if alpha <= 1e-4 or self.policy is None:
                return sonic_torques_29

            # Slew-limit velocity commands + smooth stance height / aim & recover gunshot recoil
            slew = float(self.pol_cfg.get("cmd_slew_rate", 2.0)) * sim_dt
            diff = self._cmd_target - self._cmd_vel
            self._cmd_vel += np.clip(diff, -slew, slew)

            h_alpha = 1.0 - math.exp(-6.0 * sim_dt)
            self._stance_height += h_alpha * (self._stance_height_target - self._stance_height)
            aim_alpha = 1.0 - math.exp(-16.0 * sim_dt)
            self._aim_pitch += aim_alpha * (self._aim_pitch_target - self._aim_pitch)
            self._aim_yaw += aim_alpha * (self._aim_yaw_target - self._aim_yaw)
            self._recoil_pitch *= math.exp(-7.5 * sim_dt)
            self._recoil_yaw *= math.exp(-9.0 * sim_dt)

            # Run 50 Hz RL inference when due
            if (self._sim_time - self._last_infer_time) >= self.control_dt - 1e-6:
                self._last_infer_time = self._sim_time
                obs = self._build_observation(mj_data)
                if self.policy.expected_obs_dim is not None and obs.shape[0] != self.policy.expected_obs_dim:
                    print(
                        f"[StairRouter] Obs dim mismatch: built {obs.shape[0]}, "
                        f"checkpoint expects {self.policy.expected_obs_dim}. Falling back to SONIC.",
                        flush=True,
                    )
                    self.policy = None
                    self.active_policy = "SONIC"
                    self.blend_alpha = 0.0
                    return sonic_torques_29

                act = self.policy.infer(obs)
                clip_a = float(self.pol_cfg.get("clip_actions", 100.0))
                act = np.clip(act, -clip_a, clip_a)
                self._last_action = act[: self.action_dof]

                if self.joint_order == "isaaclab_g1_37":
                    for i37, (m29, dpos) in enumerate(ISAACLAB_G1_37_SPEC):
                        if m29 >= 0:
                            self._target_29[m29] = dpos + self._last_action[i37] * float(self.action_scale)
                    self._target_29[13] = 0.0
                    self._target_29[14] = 0.0
                    if self.preserve_upper_body and self._rifle_hold_enabled:
                        base_wyaw = (
                            float(np.clip(self._target_29[12], -0.15, 0.15))
                            if self.allow_policy_waist_yaw
                            else float(self.upper_target_17[0])
                        )
                        self._target_29[12:] = self._compute_upper_target_17(base_waist_yaw=base_wyaw)
                elif self.action_dof == 12:
                    idx = LEG_12_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(12)
                    self._target_29[:12] = self.default_29[:12]
                    self._target_29[idx] = self.default_29[idx] + self._last_action * self.action_scale
                    self._target_29[12:] = self._compute_upper_target_17()
                else:
                    idx = BODY_29_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(29)
                    self._target_29[idx] = self.default_29[idx] + self._last_action * self.action_scale
                    if self.preserve_upper_body and self._rifle_hold_enabled:
                        self._target_29[12:] = self._compute_upper_target_17()

            q_29 = mj_data.qpos[self._qpos_adr]
            dq_29 = mj_data.qvel[self._qvel_adr]
            stair_torques = self._kps_29 * (self._target_29 - q_29) - self._kds_29 * dq_29
            return (1.0 - alpha) * sonic_torques_29 + alpha * stair_torques

    def status_summary(self) -> str:
        with self._lock:
            if self.policy is None:
                return f"SONIC ({self.route_mode} | no .onnx)"
            tag = "UNIFIED_ONNX" if self.is_unified_policy else "STAIR_ONNX"
            if self.blend_alpha > 0.01:
                return f"{tag} ({self.route_mode} {int(self.blend_alpha * 100)}%)"
            return f"SONIC ({self.route_mode} | {tag.lower()} ready)"
