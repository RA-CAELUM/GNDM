#!/usr/bin/env python3
"""Cover-Density Benchmark (Low / Mid / High Cover) at 75 fps — Zero Retraining.

Evaluates the exact same tactical stack (CoverInferenceNet v2 + walk_policy <-> PAC-MAN
CQB checkpoint) across three distinct 20 m x 12 m test maps:
  - `low`:  4 sparse bunkers (~75% open exposure — stresses open-field PAC-MAN dodging)
  - `mid`:  9 balanced bunkers (~50% exposure — balanced cover-bounding + open dodging)
  - `high`: 15 dense CQB bunkers (~25% exposure — heavy cover occlusion & tight flanking)

Muzzle velocity: 75 fps (22.86 m/s) with quadratic air drag (k = 0.0451 m^-1) and
line-of-sight (LOS) opponent firing.

Outputs:
  - `.agents/density_<level>_75fps.mp4`
  - `.agents/density_<level>_75fps_sb12.png`
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[2]
CBF_ROOT = REPO_ROOT / "thirdparty" / "perceptive_cbf_rl"
for p in (str(REPO_ROOT), str(CBF_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

import src.tasks  # noqa: F401
from src.tasks.amp_loco.config.g1.dodge_env_cfgs import g1_amp_dodge_mimickit_flat_env_cfg
from src.tasks.amp_loco.rl.runner import AMPOnPolicyRunner

from sim.tactical_evasion.cover_net import (
    CoverInferenceNet,
    GRID_RES_M,
    GRID_SIZE,
    MAX_THREATS,
    MODE_TAKE_COVER,
)
from sim.tactical_evasion.mujoco_viz import _add_connector, draw_tactical_inference
from sim.tactical_evasion.run_advancing_under_fire import OnnxWalkPolicy

COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v2.pt"
WALK_ONNX = CBF_ROOT / "deploy" / "ckpts" / "walk_policy.onnx"
DRAG_K = 0.0451     # quadratic air drag for 19 mm Nerf Mega dart

# Three distinct test maps with 0.95 m (hz=0.475) duck-optimized brown boxes:
# Standing G1 head is at ~1.32 m (exposed over 0.95 m box -> triggers opponent LOS fire),
# while PAC-MAN duck drops head below 0.92 m (100% shielded behind the 0.95 m box!).
# (name, cx, cy, hx, hy, hz, rgba, is_full_cover)
DENSITY_MAPS: dict[str, list[tuple]] = {
    "low": [
        ("home_bunker", 2.60, -0.40, 0.35, 0.70, 0.92,  (0.24, 0.36, 0.44, 1.0), True),
        ("duck_L1",     6.20,  2.20, 0.42, 0.85, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R1",     6.20, -2.20, 0.42, 0.85, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_C2",    10.80,  0.00, 0.45, 0.95, 0.475, (0.55, 0.38, 0.22, 1.0), False),
    ],
    "mid": [
        ("home_bunker", 2.60, -0.35, 0.35, 0.72, 0.92,  (0.24, 0.36, 0.44, 1.0), True),
        ("duck_L1",     5.20,  1.80, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R1",     5.20, -1.80, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("dorito_L",    6.40,  3.50, 0.36, 0.65, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("dorito_R",    6.40, -3.50, 0.36, 0.65, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("duck_C",      8.60,  0.00, 0.46, 0.90, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_L2",    11.40,  2.10, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R2",    11.40, -2.10, 0.42, 0.82, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_F",     14.00,  0.00, 0.42, 0.88, 0.475, (0.55, 0.38, 0.22, 1.0), False),
    ],
    "high": [
        ("home_bunker", 2.60, -0.35, 0.35, 0.72, 0.92,  (0.24, 0.36, 0.44, 1.0), True),
        ("brick_L1",    3.40,  3.10, 0.40, 0.75, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("brick_R1",    3.40, -3.40, 0.40, 0.75, 0.92,  (0.28, 0.33, 0.40, 1.0), True),
        ("duck_L1",     5.60,  1.25, 0.40, 0.78, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R1",     5.80, -1.65, 0.40, 0.78, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("dorito_L",    6.20,  3.80, 0.38, 0.65, 0.92,  (0.26, 0.32, 0.38, 1.0), True),
        ("dorito_R",    6.20, -3.80, 0.38, 0.65, 0.92,  (0.26, 0.32, 0.38, 1.0), True),
        ("duck_C",      8.40,  0.00, 0.48, 0.90, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("temple_L",    9.00,  2.55, 0.38, 0.70, 0.92,  (0.28, 0.34, 0.42, 1.0), True),
        ("temple_R",    9.00, -2.55, 0.38, 0.70, 0.92,  (0.28, 0.34, 0.42, 1.0), True),
        ("duck_L2",    11.50,  1.25, 0.40, 0.78, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("duck_R2",    11.50, -1.45, 0.40, 0.78, 0.475, (0.55, 0.38, 0.22, 1.0), False),
        ("wing_L",     12.20,  3.65, 0.40, 0.70, 0.92,  (0.26, 0.32, 0.38, 1.0), True),
        ("wing_R",     12.20, -3.65, 0.40, 0.70, 0.92,  (0.26, 0.32, 0.38, 1.0), True),
        ("duck_F",     14.20,  0.00, 0.42, 0.90, 0.475, (0.55, 0.38, 0.22, 1.0), False),
    ],
}


def _resolve_pacman_ckpt(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    for exp in ("pacman_run_dodge_cqb180_5070", "pacman_run_dodge_5070", "nerf_mega_airsoft320_5070"):
        root = CBF_ROOT / "logs" / "rsl_rl" / exp
        if root.exists():
            pts = sorted(root.rglob("model_*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            if pts:
                return pts[0]
    raise FileNotFoundError("No trained PAC-MAN checkpoint found")


def _make_map_entity(bunkers: list[tuple]) -> EntityCfg:
    def _spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        for name, cx, cy, hx, hy, hz, rgba, _ in bunkers:
            g = spec.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.size = [hx, hy, hz]
            g.pos = [cx, cy, hz]
            g.rgba = rgba
            g.contype = 1
            g.conaffinity = 1
            g.friction = [0.8, 0.005, 0.0001]
        return spec

    return EntityCfg(spec_fn=_spec)


def _segment_hits(p0: np.ndarray, p1: np.ndarray, bunkers: list[tuple]) -> bool:
    d = p1 - p0
    for _, cx, cy, hx, hy, hz, _, _ in bunkers:
        bmin = np.array([cx - hx, cy - hy, 0.0])
        bmax = np.array([cx + hx, cy + hy, 2.0 * hz])
        tmin, tmax = 0.0, 1.0
        hit = True
        for i in range(3):
            if abs(d[i]) < 1e-8:
                if p0[i] < bmin[i] or p0[i] > bmax[i]:
                    hit = False
                    break
            else:
                t1 = (bmin[i] - p0[i]) / d[i]
                t2 = (bmax[i] - p0[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 <= tmin <= 1.0:
            return True
    return False


def _segment_hits_robot(p0: np.ndarray, p1: np.ndarray, body_xpos: np.ndarray, body_names: list[str]) -> bool:
    d = p1 - p0
    d2 = float(np.dot(d, d))
    if d2 < 1e-10:
        return False
    for idx, bp in enumerate(body_xpos):
        name = body_names[idx] if idx < len(body_names) else ""
        r_hit = 0.115 if ("torso" in name or "pelvis" in name or "waist" in name) else (0.095 if "head" in name else 0.068)
        t = float(np.clip(np.dot(bp - p0, d) / d2, 0.0, 1.0))
        if float(np.linalg.norm(bp - (p0 + t * d))) < r_hit:
            return True
    return False


def _build_heightmap(robot_xy: np.ndarray, robot_yaw: float, goal_xy: np.ndarray, bunkers: list[tuple]):
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    half = (GRID_SIZE - 1) * 0.5
    dg = goal_xy - robot_xy
    dgn = max(1e-4, float(np.linalg.norm(dg)))
    gx_e = (c * dg[0] + s * dg[1]) / dgn
    gy_e = (-s * dg[0] + c * dg[1]) / dgn
    z_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    goal_pot = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for iy in range(GRID_SIZE):
        ly = (iy - half) * GRID_RES_M
        for ix in range(GRID_SIZE):
            lx = (ix - half) * GRID_RES_M
            wx = rx + c * lx - s * ly
            wy = ry + s * lx + c * ly
            z_max = 0.0
            for _, cx, cy, hx, hy, hz, _, _ in bunkers:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)
    walkable = (z_map < 0.15)
    return np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0), walkable


def _apf_steer(robot_xy: np.ndarray, target_xy: np.ndarray, bunkers: list[tuple], step_ahead: float = 2.6) -> np.ndarray:
    diff = target_xy - robot_xy
    dist = max(1e-4, float(np.linalg.norm(diff)))
    f_att = diff / dist
    f_rep = np.zeros(2, dtype=np.float64)
    for _, cx, cy, hx, hy, _, _, _ in bunkers:
        px = float(np.clip(robot_xy[0], cx - hx, cx + hx))
        py = float(np.clip(robot_xy[1], cy - hy, cy + hy))
        v = robot_xy - np.array([px, py])
        d = float(np.linalg.norm(v))
        margin = 1.20
        if d < margin:
            n = v / max(1e-3, d)
            strength = 2.2 * ((margin - d) / margin) ** 2
            tang = np.array([-n[1], n[0]])
            if abs(float(np.dot(tang, f_att))) < 0.15:
                tang = np.array([0.0, 1.0]) if robot_xy[1] >= cy else np.array([0.0, -1.0])
            elif float(np.dot(tang, f_att)) < 0.0:
                tang = -tang
            f_rep += strength * (n + 1.10 * tang)
    dv = f_att + f_rep
    dn = max(1e-4, float(np.linalg.norm(dv)))
    return robot_xy + (dv / dn) * min(step_ahead, dist)


def _encode_threats(active_darts: list[dict], robot_xy: np.ndarray, robot_yaw: float):
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    arr = np.zeros((MAX_THREATS, 8), dtype=np.float32)
    esc_vec = None
    for k, dart in enumerate(active_darts[:MAX_THREATS]):
        dp = dart["pos"] - np.array([robot_xy[0], robot_xy[1], 0.0])
        dv = dart["vel"]
        px = c * dp[0] + s * dp[1]
        py = -s * dp[0] + c * dp[1]
        pz = dp[2]
        vx = c * dv[0] + s * dv[1]
        vy = -s * dv[0] + c * dv[1]
        vz = dv[2]
        dxy = max(0.2, float(np.linalg.norm(dp[:2])))
        spd = max(1.0, float(np.linalg.norm(dv)))
        ttc = min(1.5, max(0.05, (math.exp(DRAG_K * min(dxy, 38.0)) - 1.0) / (DRAG_K * spd)))
        arr[k] = [
            float(np.clip(px / 10.0, -4.0, 4.0)),
            float(np.clip(py / 10.0, -4.0, 4.0)),
            pz / 2.0,
            float(np.clip(vx / 15.0, -6.0, 6.0)),
            float(np.clip(vy / 15.0, -6.0, 6.0)),
            float(np.clip(vz / 15.0, -6.0, 6.0)),
            ttc / 1.5,
            1.0,
        ]
        if k == 0:
            vxy = dv[:2]
            vn = max(1e-4, float(np.linalg.norm(vxy)))
            n = np.array([-vxy[1] / vn, vxy[0] / vn])
            side = 1.0 if np.dot(-dp[:2], n) >= 0 else -1.0
            esc_vec = side * n
    return arr, esc_vec


def _draw_opponent(scene: mujoco.MjvScene, opp_pos: np.ndarray, engaged: bool) -> None:
    rgba = (0.15, 0.95, 0.45, 0.95) if engaged else (0.95, 0.25, 0.20, 0.92)
    _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.14,
                   [opp_pos[0], opp_pos[1], 0.05], [opp_pos[0], opp_pos[1], 1.45], rgba)
    r = 3.5
    for i in range(24):
        a0 = 2.0 * math.pi * i / 24
        a1 = 2.0 * math.pi * (i + 1) / 24
        _add_connector(
            scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022,
            [opp_pos[0] + r * math.cos(a0), opp_pos[1] + r * math.sin(a0), 0.025],
            [opp_pos[0] + r * math.cos(a1), opp_pos[1] + r * math.sin(a1), 0.025],
            rgba,
        )


def run_density(level: str, muzzle_fps: float = 60.0, duration_s: float = 28.0, ckpt: str | None = None) -> dict:
    muzzle_mps = muzzle_fps * 0.3048
    bunkers = DENSITY_MAPS[level]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pacman_ckpt = _resolve_pacman_ckpt(ckpt)

    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    env_cfg = g1_amp_dodge_mimickit_flat_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.sim.nconmax = 384
    env_cfg.sim.njmax = 1280
    env_cfg.scene.entities = {**env_cfg.scene.entities, f"map_{level}": _make_map_entity(bunkers)}
    env_cfg.events.pop("throw_ball_on_dwell", None)
    env_cfg.events.pop("reset_from_motion", None)
    env_cfg.events.pop("ball_air_drag", None)
    env_cfg.terminations.pop("ball_hit", None)
    env_cfg.terminations.pop("collapsed_crouch", None)
    env_cfg.terminations["bad_base_height"].params["minimum_height"] = 0.24
    env_cfg.episode_length_s = duration_s + 10.0

    twist_cfg = env_cfg.commands["twist"]
    twist_cfg.back_offset = 0.0
    twist_cfg.home_goal = False
    twist_cfg.simple_heading = True
    twist_cfg.kp = 1.5
    twist_cfg.kp_yaw = 1.4
    twist_cfg.max_lin_vel_x = 1.15
    twist_cfg.max_lin_vel_y = 0.95
    twist_cfg.max_ang_vel_z = 0.65
    twist_cfg.rel_standing_envs = 0.0
    twist_cfg.rel_inplace_throw_envs = 0.0
    twist_cfg.resampling_time_range = (1e6, 1e6)
    twist_cfg.sense_radius = 18.0

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    vec_env = RslRlVecEnvWrapper(raw_env)

    agent_cfg = load_rl_cfg("Unitree-G1-AMP-Dodge-MimicKit-Flat")
    runner = AMPOnPolicyRunner(vec_env, asdict(agent_cfg), log_dir=None, device=str(device))
    runner.load(str(pacman_ckpt), map_location=str(device))
    dodge_policy = runner.get_inference_policy(device=str(device))
    walk_policy = OnnxWalkPolicy(WALK_ONNX, device=device)

    robot = raw_env.scene["robot"]
    ball = raw_env.scene["ball"]
    cmd_term = raw_env.command_manager.get_term("twist")
    cmd_term.is_standing_env[:] = False
    cmd_term.is_inplace_env[:] = False
    foot_ids = [i for i, n in enumerate(robot.body_names) if "ankle_roll" in n]

    mj_model = raw_env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_model.vis.global_.offwidth = 960
    mj_model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(mj_model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 6.2
    cam.elevation = -24.0

    fps_tag = int(round(muzzle_fps))
    out_mp4 = REPO_ROOT / ".agents" / f"density_{level}_{fps_tag}fps.mp4"
    out_sb = REPO_ROOT / ".agents" / f"density_{level}_{fps_tag}fps_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    obs = vec_env.get_observations()
    park_pose = torch.tensor([[50.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]], device=device)
    park_vel = torch.zeros((1, 6), device=device)
    ball.write_root_link_pose_to_sim(park_pose)
    ball.write_root_link_velocity_to_sim(park_vel)

    dt = float(raw_env.step_dt)
    max_steps = int(duration_s / dt)
    active_darts: list[dict] = []
    rng = np.random.default_rng(42)

    stats = {
        "level": level, "bunkers": len(bunkers), "fired": 0, "blocked": 0, "dodged": 0, "hits": 0,
        "falls": 0, "max_spd": 0.0, "min_duck_z": 1.0, "max_foot_z": 0.0,
        "closed_t": None, "max_x": 0.0, "cheat": 0.0,
    }
    cover_hold = 0
    latched_cover = None
    prev_mode = 1          # 1 = WALK, 0 = DODGE (exact Caltech deploy/policy/dodge_policy.py switch)
    blend_from = None
    blend_i = 20
    blend_len = 20
    last_action = None
    dodge_cooldown = 0
    next_shot_step = 35
    burst_rem = 0
    post_close = 0

    def fire_dart(origin: np.ndarray, target: np.ndarray, tag: str = "single"):
        dxy = max(0.5, float(np.linalg.norm(target[:2] - origin[:2])))
        T = (math.exp(DRAG_K * min(dxy, 24.0)) - 1.0) / (DRAG_K * muzzle_mps)
        ux = (target[0] - origin[0]) / dxy
        uy = (target[1] - origin[1]) / dxy
        vz = (target[2] - origin[2] + 0.42 * 9.81 * T * T) / max(0.08, T)
        vh = math.sqrt(max(1.0, muzzle_mps ** 2 - vz ** 2))
        active_darts.append({
            "pos": origin.copy(),
            "vel": np.array([ux * vh, uy * vh, vz], dtype=np.float64),
            "scored": False,
            "tag": tag,
        })
        stats["fired"] += 1

    rendered_frames = 0
    for step in range(max_steps):
        t = step * dt
        root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
        root_quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
        root_vel = robot.data.root_link_lin_vel_w[0].detach().cpu().numpy()
        body_xpos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
        robot_xy = root_pos[:2]
        horiz_spd = float(np.linalg.norm(root_vel[:2]))
        w, x, y, z = root_quat
        robot_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        opp_x = 16.0 - 1.2 * math.sin(0.22 * t)
        opp_y = 3.0 * math.sin(0.45 * t)
        opp_pos = np.array([opp_x, opp_y, 1.15], dtype=np.float64)

        stats["max_x"] = max(stats["max_x"], float(robot_xy[0]))
        stats["max_spd"] = max(stats["max_spd"], horiz_spd)
        if foot_ids:
            stats["max_foot_z"] = max(stats["max_foot_z"], float(max(body_xpos[i, 2] for i in foot_ids)))
        if active_darts:
            stats["min_duck_z"] = min(stats["min_duck_z"], float(root_pos[2]))

        dist_to_opp = float(np.linalg.norm(opp_pos[:2] - robot_xy))
        if stats["closed_t"] is None and dist_to_opp <= 3.5:
            stats["closed_t"] = round(t, 2)

        # Check LOS at upper-chest/head height (1.15 m) so opponent fires over 0.95 m duck boxes!
        rob_head = np.array([robot_xy[0], robot_xy[1], 1.15], dtype=np.float64)
        rob_chest = np.array([robot_xy[0], robot_xy[1], 0.85], dtype=np.float64)
        has_head_los = not _segment_hits(opp_pos, rob_head, bunkers)
        has_chest_los = not _segment_hits(opp_pos, rob_chest, bunkers)
        if stats["closed_t"] is None and step >= next_shot_step and (has_head_los or burst_rem > 0):
            if burst_rem > 0:
                lead = robot_xy + 0.16 * root_vel[:2]
                z_tgt = float(rng.choice([1.12, 1.02])) if not has_chest_los else float(rng.choice([1.08, 0.85, 0.24]))
                fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]), tag="burst")
                burst_rem -= 1
                next_shot_step = step + 10
            else:
                if rng.random() < 0.35:
                    burst_rem = 3
                    next_shot_step = step + 1
                else:
                    lead = robot_xy + 0.18 * root_vel[:2]
                    z_tgt = float(rng.choice([1.12, 1.04])) if not has_chest_los else float(rng.choice([1.08, 0.82, 0.22]))
                    fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]), tag="single")
                    next_shot_step = step + int(rng.integers(36, 62))

        next_darts = []
        sub_n = 4
        sub_dt = dt / sub_n
        for dart in active_darts:
            p0 = dart["pos"].copy()
            pos = p0.copy()
            vel = dart["vel"].copy()
            for _ in range(sub_n):
                spd = float(np.linalg.norm(vel))
                acc = -DRAG_K * spd * vel
                acc[2] -= 9.81
                vel = vel + acc * sub_dt
                pos = pos + vel * sub_dt
            dart["vel"] = vel
            p1 = pos
            if _segment_hits(p0, p1, bunkers):
                if not dart["scored"]:
                    stats["blocked"] += 1
                    dart["scored"] = True
                continue
            if not dart["scored"] and _segment_hits_robot(p0, p1, body_xpos, robot.body_names):
                stats["hits"] += 1
                dart["scored"] = True
                continue
            dart["pos"] = p1
            to_rob = robot_xy - p1[:2]
            if not dart["scored"] and float(np.dot(to_rob, vel[:2])) < -0.5:
                stats["dodged"] += 1
                dart["scored"] = True
            if float(np.linalg.norm(p1[:2] - robot_xy)) < 26.0 and p1[2] > 0.05:
                next_darts.append(dart)
        active_darts = next_darts

        hmap, walkable = _build_heightmap(robot_xy, robot_yaw, opp_pos[:2], bunkers)
        th_arr, esc_vec = _encode_threats(active_darts, robot_xy, robot_yaw)
        dg = opp_pos[:2] - robot_xy
        dgn = max(1e-4, float(np.linalg.norm(dg)))
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        vx_b = c * root_vel[0] + s * root_vel[1]
        vy_b = -s * root_vel[0] + c * root_vel[1]
        gx_b = (c * dg[0] + s * dg[1]) / dgn
        gy_b = (-s * dg[0] + c * dg[1]) / dgn
        rstate = np.array([vx_b / 2.0, vy_b / 2.0, gx_b, gy_b, len(active_darts) / MAX_THREATS], dtype=np.float32)

        out = cover_net.infer_single(
            torch.from_numpy(hmap).to(device),
            torch.from_numpy(th_arr).to(device),
            torch.from_numpy(rstate).to(device),
        )

        if stats["closed_t"] is None and robot_xy[0] > 2.5 and out.mode == MODE_TAKE_COVER and out.cover_score > 0.22 and len(active_darts) >= 2:
            cmap = out.cover_map.detach().cpu().numpy().copy()
            half = (GRID_SIZE - 1) * 0.5
            xs_ego = (np.arange(GRID_SIZE) - half) * GRID_RES_M
            cmap[:, xs_ego < -0.15] *= 0.10
            iy, ix = np.unravel_index(int(np.argmax(cmap)), cmap.shape)
            lx = (ix - half) * GRID_RES_M
            ly = (iy - half) * GRID_RES_M
            latched_cover = np.array([robot_xy[0] + c * lx - s * ly, robot_xy[1] + s * lx + c * ly])
            cover_hold = 35
        elif cover_hold > 0:
            cover_hold -= 1

        target_xy = latched_cover if (cover_hold > 0 and latched_cover is not None) else (
            np.array([3.2, 2.0], dtype=np.float64) if (robot_xy[0] < 3.0 and robot_xy[1] < 1.25) else opp_pos[:2]
        )
        nav_wp = _apf_steer(robot_xy, target_xy, bunkers, step_ahead=2.6)
        # Full 2.20 m/s sprint in open lanes; smoothly brake only when a real dart is inbound!
        any_inbound = any(
            (not d["scored"]) and (not _segment_hits(d["pos"], rob_head, bunkers))
            and float(np.linalg.norm(d["pos"][:2] - robot_xy)) < 11.0
            for d in active_darts
        )
        v_cap = 1.25 if any_inbound else 2.20
        cmd_term.cfg.max_lin_vel_x = float(min(v_cap, max(1.15, horiz_spd + 0.75)))
        cmd_term.goal_pos_w[0, 0] = float(nav_wp[0])
        cmd_term.goal_pos_w[0, 1] = float(nav_wp[1])
        cmd_term.dwell_counter[:] = 0
        cmd_term.is_standing_env[:] = False
        cmd_term.is_inplace_env[:] = False

        # Only trigger PAC-MAN for unblocked darts genuinely on a collision course (miss_xy < 0.65 m, TTC < 0.58 s)!
        real_threats = []
        for d in active_darts:
            if d["scored"] or _segment_hits(d["pos"], rob_head, bunkers):
                continue
            rel = robot_xy - d["pos"][:2]
            vxy = d["vel"][:2]
            v2 = float(np.dot(vxy, vxy))
            if v2 < 1.0:
                continue
            t_cpa = float(np.dot(rel, vxy)) / v2
            if 0.02 < t_cpa < 0.58:
                miss_xy = float(np.linalg.norm(rel - vxy * t_cpa))
                if miss_xy < 0.65:
                    real_threats.append((t_cpa, d))

        in_threat = False
        if real_threats:
            _, nearest = min(real_threats, key=lambda x: x[0])
            if cover_hold == 0:
                in_threat = True
                dodge_cooldown = 6
            bp = torch.tensor([[nearest["pos"][0], nearest["pos"][1], max(0.10, nearest["pos"][2]), 1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            bv = torch.tensor([[nearest["vel"][0], nearest["vel"][1], nearest["vel"][2], 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            ball.write_root_link_pose_to_sim(bp)
            ball.write_root_link_velocity_to_sim(bv)
        else:
            ball.write_root_link_pose_to_sim(park_pose)
            ball.write_root_link_velocity_to_sim(park_vel)

        if not in_threat and dodge_cooldown > 0:
            dodge_cooldown -= 1
        mode = 0 if (in_threat or dodge_cooldown > 0) else 1

        # Exact Caltech mode-edge blend from frozen `last_action` snapshot (never average two live policies!)
        if mode != prev_mode:
            blend_from = last_action.clone() if last_action is not None else None
            blend_i = 0
            blend_len = 6 if mode == 0 else 18  # fast entry into dodge (0.12 s), smooth return to walk (0.36 s)
            prev_mode = mode

        with torch.no_grad():
            if mode == 1:
                raw_act = walk_policy(obs["actor"][:, :384])
            else:
                obs_d = obs.clone()
                obs_d["actor"][:, 24:36] = 0.0
                raw_act = dodge_policy(obs_d)

            if blend_from is not None and blend_i < blend_len:
                blend_i += 1
                alpha = blend_i / float(blend_len)
                actions = (1.0 - alpha) * blend_from + alpha * raw_act
            else:
                actions = raw_act
            last_action = actions.clone()

        obs, _, dones, _ = vec_env.step(actions)
        if bool(dones[0].item()):
            stats["falls"] += 1
            prev_mode = 1
            blend_from = None
            last_action = None

        stats["cheat"] = max(stats["cheat"], float(raw_env.sim.data.qfrc_applied[0].abs().max().item()))

        mj_data.qpos[:] = raw_env.sim.data.qpos[0].detach().cpu().numpy()
        mujoco.mj_forward(mj_model, mj_data)
        cam.lookat[:] = [robot_xy[0] + 1.8, robot_xy[1] * 0.5, 0.90]
        cam.azimuth = -138.0 + 10.0 * math.sin(0.25 * t)
        renderer.update_scene(mj_data, camera=cam)

        _draw_opponent(renderer.scene, opp_pos, engaged=(stats["closed_t"] is not None))
        draw_tactical_inference(
            renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec, obstacle_boxes=bunkers
        )
        ffmpeg.stdin.write(renderer.render().tobytes())
        rendered_frames += 1

        if stats["closed_t"] is not None:
            post_close += 1
            if post_close >= 50:
                break

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    idxs = np.linspace(0, max(1, rendered_frames - 1), 12, dtype=int)
    sel = "+".join(f"eq(n,{int(i)})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(
        f"[DENSITY {level.upper():4s} | {len(bunkers):2d} bunkers | {fps_tag}fps] "
        f"closed_t={stats['closed_t']} max_x={stats['max_x']:.1f}m | "
        f"fired={stats['fired']} blocked={stats['blocked']} dodged={stats['dodged']} hits={stats['hits']} | "
        f"max_spd={stats['max_spd']:.2f}m/s min_duck={stats['min_duck_z']:.2f}m max_foot={stats['max_foot_z']:.2f}m | "
        f"falls={stats['falls']} cheat={stats['cheat']:.6f}",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", choices=["low", "mid", "high", "all"], default="all")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=28.0)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    levels = ["low", "mid", "high"] if args.density == "all" else [args.density]
    for lv in levels:
        run_density(lv, muzzle_fps=args.fps, duration_s=args.duration, ckpt=args.ckpt)
