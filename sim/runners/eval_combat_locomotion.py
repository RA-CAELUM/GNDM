#!/usr/bin/env python3
"""Headless COMBAT (unified) locomotion evaluation harness: sprint / crouch / kneel / stairs / ramp / aim.

Drives `StairPolicyRouter` exactly like `gameplay_viewer.py` does (50 Hz `update_perception()` with
WASD/Shift/stance commands, router `blend_torques()` every physics step) and reports stability metrics.

Backends:
  --backend mujoco  (default) pure MuJoCo: composed G1+M4A1 arena XML, dt=0.005 s, GR00T motor effort
                    clipping, zero hand torques. No DDS / GR00T, so no sim lock needed.
  --backend groot   the real deployment runtime (`create_paintball_runtime(headless=True)` +
                    `sim_env.sim_step()`). Starts GR00T DDS -> wrap in `flock /workspace/.agents/sim.lock`.

Never writes qfrc_applied / xfrc_applied (only actuator ctrl through the router's PD torques).

Examples:
  python sim/runners/eval_combat_locomotion.py --config sim/configs/gndm_unified_v2_policy_config.yaml --suite sprint
  python sim/runners/eval_combat_locomotion.py --suite stance --render-dir /tmp/stance_imgs
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG = REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml"
# GR00T g1_29dof_sonic_model12.yaml motor_effort_limit_list (29 body DOFs)
EFFORT_LIMIT_29 = np.array(
    [88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50,
     25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5],
    dtype=np.float64,
)
SIM_DT = 0.005
CTRL_DT = 0.02

OPEN_FIELD_XML = """<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gndm_open_field">
  <compiler angle="radian" coordinate="local" />
  <option timestep="0.005" gravity="0 0 -9.81" />
  <default><geom friction="0.8 0.005 0.0001" condim="3" /></default>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1" />
    <global offwidth="1920" offheight="1080" />
    <quality shadowsize="4096" />
    <map zfar="200" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.65 0.85" rgb2="0.12 0.18 0.25" width="512" height="3072" />
    <texture type="2d" name="tex_grid" builtin="checker" mark="edge" rgb1="0.30 0.38 0.30" rgb2="0.26 0.33 0.26" markrgb="0.5 0.55 0.5" width="256" height="256" />
    <material name="mat_grid" texture="tex_grid" texuniform="true" texrepeat="1 1" reflectance="0.05" />
  </asset>
  <worldbody>
    <light name="sun" pos="0 0 30" dir="0.3 0.2 -1" directional="true" diffuse="0.7 0.7 0.7" castshadow="true" />
    <geom name="floor" type="plane" size="400 400 0.1" material="mat_grid" />
  </worldbody>
</mujoco>
"""


# --------------------------------------------------------------------------------------------------
# Stance -> pelvis-height mapping (mirrors gameplay_viewer.py; config-driven, v1 configs unchanged)
# --------------------------------------------------------------------------------------------------
def stance_target_height(router_cfg: dict, stance: str, sprint: bool, moving: bool) -> float:
    stand_h = float(router_cfg.get("stand_height_m", 0.74))
    crouch_h = float(router_cfg.get("crouch_height_m", 0.52))
    kneel_h = float(router_cfg.get("kneel_height_m", 0.38))
    crouch_run = bool(router_cfg.get("crouch_sprint_keeps_crouch", False))
    if stance == "CROUCH":
        if sprint and moving and not crouch_run:
            return stand_h
        return crouch_h
    if stance == "KNEEL":
        if sprint and moving and not crouch_run:
            return stand_h
        if moving:
            return crouch_h
        return kneel_h
    return stand_h


class Harness:
    """Minimal deployment-equivalent loop around StairPolicyRouter."""

    def __init__(
        self,
        config: Path,
        *,
        backend: str = "mujoco",
        scene: str = "open",
        spawn: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        rifle_config: Path | None = None,
        seed: int = 0,
    ) -> None:
        from policies.offhand_manipulator import OffhandManipulator
        from policies.stair_policy_router import StairPolicyRouter
        from sim.runners import run_paintball_sim as rps

        self.backend = backend
        self.rng = np.random.default_rng(seed)
        sx, sy, sz, syaw = spawn
        rcfg_path = rifle_config if rifle_config is not None else rps.DEFAULT_RIFLE_CONFIG_YAML
        rifle_cfg = rps.load_rifle_config(rcfg_path)
        pose_path = rps.resolve_repo_path(rifle_cfg["pose_yaml"])
        self._sim_env = None
        if scene == "open":
            arena = Path(tempfile.gettempdir()) / "gndm_eval_open_field.xml"
            arena.write_text(OPEN_FIELD_XML, encoding="utf-8")
        else:
            arena = rps.SCENE_FILES[scene]

        if backend == "groot":
            if scene == "open":
                rps.SCENE_FILES["flat"] = arena  # in-process override only (no file is modified)
                scene_arg = "flat"
            else:
                scene_arg = scene
            rt = rps.create_paintball_runtime(
                scene=scene_arg,
                spawn="red",
                spawn_override=(sx, sy, sz, syaw),
                no_band=True,
                with_rifle=True,
                headless=True,
                stair_config=config,
                enable_telemetry=False,
            )
            self._sim_env = rt["sim_env"]
            self.m = self._sim_env.mj_model
            self.d = self._sim_env.mj_data
            self.router = rt["stair_router"]
        else:
            out_xml = Path(tempfile.gettempdir()) / f"gndm_eval_{scene}_{seed}.xml"
            rps.compose_g1_arena_xml(
                arena, (sx, sy, sz + 0.90), syaw, out_xml, with_rifle=True, pose_yaml_path=pose_path,
                rifle_mass=float(rifle_cfg["physics"]["mass_kg"]),
                rifle_cfg=rifle_cfg,
            )
            self.m = mujoco.MjModel.from_xml_path(str(out_xml))
            self.m.opt.timestep = SIM_DT
            self.d = mujoco.MjData(self.m)
            mujoco.mj_forward(self.m, self.d)
            self.router = StairPolicyRouter(self.m, config_path=config, rifle_pose_path=pose_path)
            off = OffhandManipulator(self.m)
            self.router.attach_offhand_manipulator(off)
            body_jids = []
            for i in range(self.m.njnt):
                name = self.m.joint(i).name
                if any(p in name for p in ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist")):
                    body_jids.append(i)
            assert len(body_jids) == 29, len(body_jids)
            # actuator i drives joint i+1 (G1 XML: one motor per joint in joint order, freejoint first)
            self._body_act = np.array([j - 1 for j in body_jids], dtype=np.int32)

        self.dt = float(self.m.opt.timestep)
        self.floor_z = sz
        self.pelvis_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.rknee_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
        self.lknee_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
        self.lfoot_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rfoot_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.rifle_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        self._robot_bodies = set(self.router._robot_bodies)
        self._allowed_ground = {self.lfoot_id, self.rfoot_id, self.rknee_id, self.lknee_id,
                                mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_pitch_link"),
                                mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_pitch_link")}
        self.t = 0.0
        self._next_ctrl_t = 0.0
        self.stance = "STAND"
        self.cmd = dict(move_x=0.0, move_y=0.0, turn=0.0, sprint=False, aim_pitch=0.0, aim_yaw=0.0, lean=0.0, jump=False)
        self.fell = False
        self.fall_reason = ""
        # Crosshair heading hold (gameplay_viewer: waist snaps to crosshair, legs auto-turn beyond a deadzone)
        self.heading_hold = True
        self.target_yaw = float(syaw)
        self._renderer: mujoco.Renderer | None = None

    # ---------------------------------------------------------------------------------------------
    def _ground_z_under(self, xy: np.ndarray) -> float:
        pnt = np.array([xy[0], xy[1], self.d.xpos[self.pelvis_id][2] - 0.05])
        gid = np.zeros(1, dtype=np.int32)
        z = pnt[2]
        for _ in range(10):
            pnt[2] = z
            dist = mujoco.mj_ray(self.m, self.d, pnt, np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
            if dist < 0 or gid[0] < 0:
                return self.floor_z
            hz = z - dist
            if int(self.m.geom_bodyid[gid[0]]) not in self._robot_bodies:
                return hz
            z = hz - 0.02
        return self.floor_z

    def pelvis_height(self) -> float:
        p = self.d.xpos[self.pelvis_id]
        return float(p[2] - self._ground_z_under(p[:2]))

    def heading(self) -> float:
        R = self.d.xmat[self.pelvis_id].reshape(3, 3)
        return math.atan2(float(R[1, 0]), float(R[0, 0]))

    def fwd_speed(self) -> float:
        h = self.heading()
        v = self.d.qvel[0:2]
        return float(math.cos(h) * v[0] + math.sin(h) * v[1])

    def planar_speed(self) -> float:
        return float(np.linalg.norm(self.d.qvel[0:2]))

    def contacts(self) -> dict[str, bool]:
        """Ground contacts of right knee / left foot / right foot / forbidden bodies."""
        out = {"rknee": False, "lknee": False, "lfoot": False, "rfoot": False, "bad": False, "bad_body": ""}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1 = int(self.m.geom_bodyid[c.geom1])
            b2 = int(self.m.geom_bodyid[c.geom2])
            r1, r2 = b1 in self._robot_bodies, b2 in self._robot_bodies
            if r1 == r2:
                continue
            rb = b1 if r1 else b2
            # walk up to the leg body that owns this geom
            if rb == self.rknee_id:
                out["rknee"] = True
            elif rb == self.lknee_id:
                out["lknee"] = True
            elif rb == self.lfoot_id:
                out["lfoot"] = True
            elif rb == self.rfoot_id:
                out["rfoot"] = True
            elif rb not in self._allowed_ground:
                out["bad"] = True
                out["bad_body"] = self.m.body(rb).name
        return out

    def check_fall(self) -> bool:
        R = self.d.xmat[self.pelvis_id].reshape(3, 3)
        Rt = self.d.xmat[self.torso_id].reshape(3, 3)
        h = self.pelvis_height()
        if float(R[2, 2]) < 0.45 or float(Rt[2, 2]) < 0.35:
            self.fell, self.fall_reason = True, f"tilt (pelvis_zz={R[2, 2]:.2f}, torso_zz={Rt[2, 2]:.2f})"
        elif h < 0.24:
            self.fell, self.fall_reason = True, f"pelvis too low ({h:.2f} m)"
        else:
            c = self.contacts()
            if c["bad"] and c["bad_body"] in ("pelvis", "torso_link", "head_link", "pelvis_contour_link",
                                               "left_elbow_link", "right_elbow_link", "m4a1_rifle"):
                self.fell, self.fall_reason = True, f"{c['bad_body']} hit ground"
        return self.fell

    # ---------------------------------------------------------------------------------------------
    def _push_commands(self) -> None:
        c = self.cmd
        moving = abs(c["move_x"]) > 0.05 or abs(c["move_y"]) > 0.05
        h = stance_target_height(self.router.router_cfg, self.stance, bool(c["sprint"]), moving)
        turn, aim_yaw = float(c["turn"]), float(c["aim_yaw"])
        if self.heading_hold:
            hd = self.heading()
            yfp = math.atan2(math.sin(self.target_yaw - hd), math.cos(self.target_yaw - hd))
            deadzone = 0.35 if abs(c["move_x"]) > 0.1 else 0.17
            auto = float(np.clip(2.4 * math.copysign(abs(yfp) - deadzone, yfp), -1.0, 1.0)) if abs(yfp) > deadzone else 0.0
            turn = float(np.clip(auto if abs(auto) > abs(turn) else turn, -1.0, 1.0))
            aim_yaw = float(np.clip(yfp + aim_yaw, -0.52, 0.52))
        self.router.update_perception(
            "FLAT", None,
            move_x=c["move_x"], move_y=c["move_y"], turn=turn, sprint=bool(c["sprint"]),
            stance_height=h, aim_pitch=c["aim_pitch"], aim_yaw=aim_yaw, rifle_hold=True,
            lean=c["lean"], jump=bool(c["jump"]),
        )

    def step(self) -> None:
        if self.t >= self._next_ctrl_t - 1e-9:
            self._push_commands()
            self._next_ctrl_t += CTRL_DT
        if self._sim_env is not None:
            self._sim_env.sim_step()
        else:
            tau = self.router.blend_torques(self.d, np.zeros(29), self.dt)
            self.d.ctrl[:] = 0.0
            self.d.ctrl[self._body_act] = np.clip(tau, -EFFORT_LIMIT_29, EFFORT_LIMIT_29)
            mujoco.mj_step(self.m, self.d)
        self.t += self.dt

    def run(self, seconds: float, on_step: Callable[["Harness"], None] | None = None) -> bool:
        n = int(round(seconds / self.dt))
        for _ in range(n):
            self.step()
            if on_step is not None:
                on_step(self)
            if self.check_fall():
                return False
        return True

    # ---------------------------------------------------------------------------------------------
    def render(self, path: Path, *, azimuth: float = 90.0, elevation: float = -8.0, distance: float = 2.4,
               width: int = 640, height: int = 640) -> None:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        p = self.d.xpos[self.pelvis_id]
        cam.lookat[:] = [p[0], p[1], self.floor_z + 0.50]
        cam.azimuth = math.degrees(self.heading()) + azimuth
        cam.elevation = elevation
        cam.distance = distance
        self._renderer.update_scene(self.d, camera=cam)
        img = self._renderer.render()
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(path)

    def leg_q(self) -> np.ndarray:
        return self.d.qpos[self.router._qpos_adr[:12]].copy()


# ==================================================================================================
# Suites
# ==================================================================================================
def _settle(h: Harness, s: float = 1.5) -> bool:
    h.stance = "STAND"
    h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0, sprint=False)
    return h.run(s)


def suite_sprint(config: Path, backend: str, trials: int, seed: int) -> dict[str, Any]:
    """>=10 s sprint trials with varied start yaw and sprint->stop / sprint->turn90 / sprint->crouch transitions."""
    results = []
    transitions = ("stop", "turn90", "crouch", "decel_walk", "turn90_left")
    for k in range(trials):
        rng = np.random.default_rng(seed + k)
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, yaw0), seed=seed + k)
        tr = transitions[k % len(transitions)]
        speeds: list[float] = []
        state = {"rec": False}

        def rec(hh: Harness) -> None:
            if state["rec"]:
                speeds.append(hh.fwd_speed())

        ok = _settle(h, 1.0)
        aim_p = float(rng.uniform(-0.2, 0.2))
        aim_y = float(rng.uniform(-0.25, 0.25))
        h.cmd.update(aim_pitch=aim_p, aim_yaw=0.0)
        h.target_yaw = yaw0 + aim_y
        # accelerate + sustained sprint (6 s), record last 4 s as steady-state
        # Sprint time per trial >= 10 s: 8 s first leg (last 5 s = steady-state stats) + transition + 3-4.5 s leg
        h.cmd.update(move_x=1.0, sprint=True)
        ok = ok and h.run(3.0)
        state["rec"] = True
        ok = ok and h.run(5.0, rec)
        state["rec"] = False
        if tr == "stop":
            h.cmd.update(move_x=0.0, sprint=False)
            ok = ok and h.run(2.5)
            h.cmd.update(move_x=1.0, sprint=True)
            ok = ok and h.run(4.0)
        elif tr in ("turn90", "turn90_left"):
            sgn = -1.0 if tr == "turn90" else 1.0
            h.target_yaw += sgn * math.pi / 2  # mouse flick 90 deg -> crosshair auto-turn while sprinting
            ok = ok and h.run(4.5)
            hd = h.heading()
            turn_err = abs(math.atan2(math.sin(h.target_yaw - hd), math.cos(h.target_yaw - hd)))
            ok = ok and h.run(2.0)
        elif tr == "crouch":
            h.stance = "CROUCH"
            ok = ok and h.run(3.0)
            h.stance = "STAND"
            ok = ok and h.run(3.5)
        elif tr == "decel_walk":
            h.cmd.update(sprint=False)
            ok = ok and h.run(2.5)
            h.cmd.update(sprint=True)
            ok = ok and h.run(4.0)
        h.cmd.update(move_x=0.0, sprint=False, turn=0.0)
        ok = ok and h.run(2.0)
        if tr not in ("turn90", "turn90_left"):
            turn_err = 0.0
        sp = np.asarray(speeds) if speeds else np.zeros(1)
        # peak = best 1 s moving average
        win = int(round(1.0 / h.dt))
        peak = float(np.max(np.convolve(sp, np.ones(win) / win, mode="valid"))) if sp.size > win else float(sp.max())
        results.append({
            "trial": k, "start_yaw": round(yaw0, 3), "transition": tr, "fell": h.fell, "reason": h.fall_reason,
            "sprint_mean_mps": round(float(sp.mean()), 3), "sprint_peak_1s_mps": round(peak, 3),
            "duration_s": round(h.t, 2), "turn_err_deg": round(math.degrees(turn_err), 1),
        })
        print(f"[sprint] trial {k} yaw0={yaw0:+.2f} {tr:<11} fell={h.fell} {h.fall_reason} "
              f"mean={sp.mean():.2f} peak1s={peak:.2f} m/s t={h.t:.1f}s", flush=True)
    falls = sum(r["fell"] for r in results)
    means = [r["sprint_mean_mps"] for r in results if not r["fell"]] or [0.0]
    return {
        "suite": "sprint", "trials": results, "falls": falls,
        "sprint_mean_mps": round(float(np.mean(means)), 3),
        "sprint_peak_mps": round(float(max(r["sprint_peak_1s_mps"] for r in results)), 3),
    }


def suite_stance(config: Path, backend: str, render_dir: Path | None, seed: int) -> dict[str, Any]:
    """Static crouch vs kneel metrics + crouch-walk / crouch-run / strafe speeds + kneel->crouch->stand."""
    out: dict[str, Any] = {"suite": "stance"}
    h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, 0.0), seed=seed)
    ok = _settle(h, 1.5)
    out["stand_pelvis_m"] = round(h.pelvis_height(), 3)
    if render_dir:
        h.render(render_dir / "stand_side.png")

    def measure_static(name: str, seconds: float) -> dict[str, Any]:
        hs, kn, lf, rf = [], [], [], []

        def rec(hh: Harness) -> None:
            hs.append(hh.pelvis_height())
            c = hh.contacts()
            kn.append(c["rknee"])
            lf.append(c["lfoot"])
            rf.append(c["rfoot"])

        h.run(seconds * 0.5)
        okk = h.run(seconds * 0.5, rec)
        R = h.d.xmat[h.torso_id].reshape(3, 3)
        torso_pitch = math.degrees(math.atan2(-float(R[2, 0]), float(R[2, 2])))
        q = h.leg_q()
        res = {
            "ok": okk, "fell": h.fell,
            "pelvis_m": round(float(np.mean(hs)) if hs else -1, 3),
            "right_knee_contact_frac": round(float(np.mean(kn)) if kn else 0, 3),
            "left_foot_contact_frac": round(float(np.mean(lf)) if lf else 0, 3),
            "right_foot_contact_frac": round(float(np.mean(rf)) if rf else 0, 3),
            "torso_pitch_deg": round(torso_pitch, 1),
            "leg_q": [round(float(x), 3) for x in q],
            "right_knee_z_m": round(float(h.d.xpos[h.rknee_id][2] - h.floor_z), 3),
            "left_knee_z_m": round(float(h.d.xpos[h.lknee_id][2] - h.floor_z), 3),
        }
        print(f"[stance] {name}: {res}", flush=True)
        return res

    h.stance = "CROUCH"
    out["crouch_static"] = measure_static("crouch", 3.0)
    if render_dir:
        h.render(render_dir / "crouch_side.png")
        h.render(render_dir / "crouch_front.png", azimuth=180.0 + 35.0)

    def speed_window(cmd: dict[str, Any], seconds: float, label: str) -> dict[str, Any]:
        h.cmd.update(move_x=0.0, move_y=0.0, sprint=False, turn=0.0)
        h.cmd.update(cmd)
        h.run(1.5)
        sp, hs, lat = [], [], []

        def rec(hh: Harness) -> None:
            sp.append(hh.fwd_speed())
            hs.append(hh.pelvis_height())
            hd = hh.heading()
            lat.append(float(-math.sin(hd) * hh.d.qvel[0] + math.cos(hd) * hh.d.qvel[1]))

        okk = h.run(seconds, rec)
        res = {"ok": okk, "fell": h.fell, "fwd_mps": round(float(np.mean(sp)), 3), "lat_mps": round(float(np.mean(lat)), 3),
               "pelvis_m": round(float(np.mean(hs)), 3), "pelvis_min_m": round(float(np.min(hs)), 3)}
        print(f"[stance] {label}: {res}", flush=True)
        return res

    out["crouch_walk"] = speed_window({"move_x": 1.0}, 3.0, "crouch-walk")
    out["crouch_run"] = speed_window({"move_x": 1.0, "sprint": True}, 4.0, "crouch-run")
    if render_dir:
        h.render(render_dir / "crouch_run_side.png")
    out["crouch_strafe_left"] = speed_window({"move_y": 1.0}, 3.0, "crouch-strafe-L")
    out["crouch_strafe_right"] = speed_window({"move_y": -1.0}, 3.0, "crouch-strafe-R")
    h.cmd.update(move_x=0.0, move_y=0.0, sprint=False)
    h.run(2.0)

    h.stance = "KNEEL"
    out["kneel_static"] = measure_static("kneel", 5.0)
    if render_dir:
        h.render(render_dir / "kneel_side.png")
        h.render(render_dir / "kneel_front.png", azimuth=180.0 + 35.0)
    # aim + recoil while kneeling
    sweep_ok = True
    for ap, ay in ((-0.3, 0.3), (0.25, -0.3), (0.0, 0.0)):
        h.cmd.update(aim_pitch=ap, aim_yaw=ay)
        for _ in range(6):
            h.router.trigger_recoil_kick()
            sweep_ok = sweep_ok and h.run(0.12)
    c = h.contacts()
    out["kneel_aim_recoil"] = {"ok": sweep_ok and not h.fell, "rknee_contact_after": c["rknee"]}
    # move out of kneel -> crouch-walk -> stand
    h.cmd.update(move_x=0.6, aim_pitch=0.0, aim_yaw=0.0)
    ok2 = h.run(2.5)
    hc = h.pelvis_height()
    h.stance = "STAND"
    ok2 = ok2 and h.run(2.0)
    h.cmd.update(move_x=0.0)
    ok2 = ok2 and h.run(1.5)
    out["kneel_exit"] = {"ok": ok2 and not h.fell, "pelvis_while_moving_out_m": round(hc, 3),
                         "final_stand_pelvis_m": round(h.pelvis_height(), 3), "reason": h.fall_reason}
    print(f"[stance] kneel exit: {out['kneel_exit']}", flush=True)
    out["fell"] = h.fell
    return out


def suite_terrain(config: Path, backend: str, which: str, seed: int, trials: int = 2) -> dict[str, Any]:
    """Two-level arena NW staircase (16 x 15 cm) or the Blue incline ramp: walk up from the foot."""
    from sim.runners.run_paintball_sim import SPAWN_PRESETS

    sx, sy, sz, syaw = SPAWN_PRESETS["two-level"]["stairs" if which == "stairs" else "ramp"]
    res = []
    for k in range(trials):
        rng = np.random.default_rng(seed + k)
        dy = float(rng.uniform(-0.15, 0.15))
        dyaw = float(rng.uniform(-0.12, 0.12))
        h = Harness(config, backend=backend, scene="two-level", spawn=(sx, sy + dy, sz, syaw + dyaw), seed=seed + k)
        ok = _settle(h, 1.0)
        h.cmd.update(move_x=1.0, aim_pitch=0.0)
        z_max = [0.0]

        t_top = [None]

        def rec(hh: Harness) -> None:
            z_max[0] = max(z_max[0], float(hh.d.xpos[hh.pelvis_id][2]))
            # once on the upper floor, walk 1 s further then stop (don't march into upper-level props)
            if t_top[0] is None and z_max[0] - 0.75 > 2.2:
                t_top[0] = hh.t
            if t_top[0] is not None and hh.t - t_top[0] > 1.0:
                hh.cmd.update(move_x=0.0)

        ok = ok and h.run(14.0, rec)
        top = z_max[0] - 0.75
        r = {"trial": k, "ok": ok and not h.fell, "fell": h.fell, "reason": h.fall_reason,
             "max_floor_z_m": round(top, 2), "reached_top": bool(top > 2.2)}
        print(f"[{which}] {r}", flush=True)
        res.append(r)
    return {"suite": which, "trials": res, "falls": sum(r["fell"] for r in res),
            "reached_top": sum(r["reached_top"] for r in res)}


def suite_flat(config: Path, backend: str, seed: int) -> dict[str, Any]:
    """Flat walk with turns, strafes, aim sweeps, recoil bursts and cover lean (Z/X)."""
    h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, 0.3), seed=seed)
    ok = _settle(h, 1.0)
    seq = [
        ({"move_x": 1.0}, 3.0), ({"move_x": 1.0, "dyaw": 1.2}, 3.0), ({"move_x": 0.5, "dyaw": -1.5}, 3.0),
        ({"move_x": -1.0}, 2.0), ({"move_y": 1.0}, 2.0), ({"move_y": -1.0}, 2.0),
        ({"move_x": 0.0, "lean": 1.0}, 2.0), ({"lean": -1.0}, 2.0), ({"lean": 0.0}, 1.0),
    ]
    for cmd, s in seq:
        cmd = dict(cmd)
        h.target_yaw += cmd.pop("dyaw", 0.0)
        h.cmd.update(move_x=0.0, move_y=0.0, turn=0.0)
        h.cmd.update(cmd)
        ok = ok and h.run(s)
    # aim sweep + recoil bursts standing and walking
    for ap, ay, mx in ((-0.4, 0.4, 0.0), (0.35, -0.4, 0.0), (0.0, 0.2, 0.8), (-0.2, -0.3, 0.8)):
        h.cmd.update(aim_pitch=ap, aim_yaw=ay, move_x=mx)
        for _ in range(8):
            h.router.trigger_recoil_kick()
            ok = ok and h.run(0.1)
    h.cmd.update(aim_pitch=0.0, aim_yaw=0.0, move_x=0.0)
    ok = ok and h.run(1.5)
    r = {"suite": "flat_aim_lean", "ok": ok and not h.fell, "fell": h.fell, "reason": h.fall_reason}
    print(f"[flat] {r}", flush=True)
    return r


def suite_robust(config: Path, backend: str, seed: int, trials: int = 10) -> dict[str, Any]:
    """Reviewer-style robustness cases: saturated-aim turn-in-place / idle, fixed-crosshair kneel with recoil,
    open-loop kneel aim grid (with recoil), crouch-run with +-40 deg zig-zags (then kneel)."""
    out: dict[str, Any] = {"suite": "robust"}
    # 1. Saturated aim: idle + turn in place (pitch -0.62 up, yaw +-0.52)
    ext = []
    for ap_, ay_, tr in ((-0.62, -0.52, -0.6), (-0.62, 0.52, 0.6), (-0.62, -0.52, 0.0), (-0.62, 0.52, 0.0), (0.4, -0.52, -0.6)):
        h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, 0.0), seed=seed)
        h.heading_hold = False
        _settle(h, 1.5)
        p0 = h.d.xpos[h.pelvis_id][:2].copy()
        yaws: list[float] = []
        h.cmd.update(aim_pitch=ap_, aim_yaw=ay_, turn=tr)
        h.run(6.0, lambda hh: yaws.append(hh.heading()))
        yr = np.unwrap(np.asarray(yaws))
        r = {"aim": [ap_, ay_], "turn": tr, "fell": h.fell,
             "yaw_rate_meas": round(float((yr[-1] - yr[0]) / (len(yr) * h.dt)), 2),
             "drift_m": round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0)), 2)}
        print(f"[robust] extreme_aim {r}", flush=True)
        ext.append(r)
    out["extreme_aim"] = ext
    # 2. Fixed crosshair kneel, 50 recoil kicks over 15 s (heading hold on, like the viewer)
    kh = []
    for k in range(4):
        rng = np.random.default_rng(seed + 40 + k)
        h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, float(rng.uniform(-3, 3))), seed=seed + 40 + k)
        _settle(h, 1.0)
        h.stance = "KNEEL"
        h.run(3.0)
        p0 = h.d.xpos[h.pelvis_id][:2].copy()
        hd0 = h.heading()
        for _ in range(10):
            h.cmd.update(aim_pitch=float(rng.uniform(-0.4, 0.4)))
            for _ in range(5):
                h.router.trigger_recoil_kick()
                h.run(0.1)
            h.run(1.0)
            if h.fell:
                break
        r = {"trial": k, "fell": h.fell, "drift_m": round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0)), 3),
             "dyaw_deg": round(math.degrees(math.atan2(math.sin(h.heading() - hd0), math.cos(h.heading() - hd0))), 1),
             "rknee": bool(h.contacts()["rknee"])}
        print(f"[robust] kneel_hold {r}", flush=True)
        kh.append(r)
    out["kneel_hold"] = kh
    # 3. Open-loop kneel aim grid with recoil (5 s each)
    grid = []
    for ap_ in (-0.6, -0.3, 0.0, 0.3, 0.5):
        for ay_ in (-0.5, 0.0, 0.5):
            h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, 0.0), seed=seed + 7)
            _settle(h, 1.0)
            h.stance = "KNEEL"
            h.run(3.0)
            h.heading_hold = False
            p0 = h.d.xpos[h.pelvis_id][:2].copy()
            hd0 = h.heading()
            h.cmd.update(aim_pitch=ap_, aim_yaw=ay_)
            for i in range(50):
                if i % 2 == 0 and i < 40:
                    h.router.trigger_recoil_kick()
                if not h.run(0.1):
                    break
            r = {"aim": [ap_, ay_], "fell": h.fell, "drift_m": round(float(np.linalg.norm(h.d.xpos[h.pelvis_id][:2] - p0)), 3),
                 "dyaw_deg": round(math.degrees(math.atan2(math.sin(h.heading() - hd0), math.cos(h.heading() - hd0))), 1)}
            print(f"[robust] kneel_grid {r}", flush=True)
            grid.append(r)
    out["kneel_grid"] = grid
    # 4. Crouch-run with +-40 deg zig-zags, then kneel
    crt = []
    for k in range(trials):
        rng = np.random.default_rng(seed + 600 + k)
        h = Harness(config, backend=backend, scene="open", spawn=(0.0, 0.0, 0.0, float(rng.uniform(-math.pi, math.pi))), seed=seed + 600 + k)
        _settle(h, 1.0)
        h.stance = "CROUCH"
        ok = h.run(1.5)
        h.cmd.update(move_x=1.0, sprint=True)
        ok = ok and h.run(2.0)
        sp: list[float] = []
        for i in range(4):
            h.target_yaw += 0.7 if i % 2 == 0 else -0.7
            ok = ok and h.run(1.5, lambda hh: sp.append(hh.planar_speed()))
        h.cmd.update(move_x=0.0, sprint=False)
        h.stance = "KNEEL"
        ok = ok and h.run(3.0)
        r = {"trial": k, "fell": h.fell, "reason": h.fall_reason, "v_mps": round(float(np.mean(sp)) if sp else 0.0, 2)}
        print(f"[robust] crouch_run_turns {r}", flush=True)
        crt.append(r)
    out["crouch_run_turns"] = crt
    out["summary"] = {
        "extreme_aim_falls": sum(r["fell"] for r in ext),
        "kneel_hold_max_drift_m": max(r["drift_m"] for r in kh), "kneel_hold_max_dyaw_deg": max(abs(r["dyaw_deg"]) for r in kh),
        "kneel_grid_falls": sum(r["fell"] for r in grid), "crouch_run_turn_falls": sum(r["fell"] for r in crt),
    }
    print(f"[robust] summary {out['summary']}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--backend", choices=("mujoco", "groot"), default="mujoco")
    ap.add_argument("--suite", default="all", help="sprint|stance|stairs|ramp|flat|robust|all (comma separated; all excludes robust)")
    ap.add_argument("--trials", type=int, default=10, help="sprint trials")
    ap.add_argument("--terrain-trials", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    cfg = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    suites = [s.strip() for s in args.suite.split(",")] if args.suite != "all" else ["sprint", "stance", "stairs", "ramp", "flat"]
    t0 = time.time()
    report: dict[str, Any] = {"config": str(cfg.relative_to(REPO_ROOT) if cfg.is_relative_to(REPO_ROOT) else cfg),
                              "backend": args.backend}
    for s in suites:
        if s == "sprint":
            report["sprint"] = suite_sprint(cfg, args.backend, args.trials, args.seed)
        elif s == "stance":
            report["stance"] = suite_stance(cfg, args.backend, args.render_dir, args.seed)
        elif s in ("stairs", "ramp"):
            report[s] = suite_terrain(cfg, args.backend, s, args.seed, args.terrain_trials)
        elif s == "flat":
            report["flat"] = suite_flat(cfg, args.backend, args.seed)
        elif s == "robust":
            report["robust"] = suite_robust(cfg, args.backend, args.seed, args.trials)
    report["wall_s"] = round(time.time() - t0, 1)
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
