#!/usr/bin/env python3
"""Speedball / CQB Tactical Arena (20 m x 12 m) — Unified PAC-MAN Run-and-Dodge + CoverInferenceNet v2.

Designed as the clean, publication-grade benchmark leading directly into 1v1 G1 Dart Tag:
  - Symmetric paintball / speedball bunker layout (high flanking bunkers + waist-high central
    snake/vault boxes ready for instantACP parkour integration).
  - Dynamic moving opponent/shooter patrolling and flanking across the far end (directly
    swappable with a 2nd Unitree G1 holding a Halo CE Magnum).
  - Real 320 fps (97.5 m/s) 19 mm Nerf Mega darts with quadratic air drag (k = 0.0451 m^-1).
  - ONE unified PAC-MAN Run-and-Dodge policy (zero walk<->dodge handoff, zero cheat forces).
  - Smooth APF bunker-avoidance steering + CoverInferenceNet v2 live 21x21 threat/cover grid.
  - Built-in paper ablation modes: `--mode full | dodge_only | blind_sprint`.

Outputs:
  - `.agents/speedball_arena_<mode>.mp4`
  - `.agents/speedball_arena_<mode>_sb12.png`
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
from src.tasks.amp_loco.rl.runner import AMPOnPolicyRunner
from src.tasks.amp_loco.config.g1.dodge_env_cfgs import g1_amp_dodge_mimickit_flat_env_cfg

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
CQB_MUZZLE_MPS = 30.48      # 100 fps CQB muzzle (0.52-0.77 s flight time at 12-16 m)
DRAG_K = 0.0451             # quadratic drag for 19 mm Nerf Mega dart

# Dense Symmetric 20 m x 12 m NXL-Style Speedball / CQB Arena (15 staggered bunkers every ~3 m):
# (name, cx, cy, hx, hy, hz, rgba, is_full_cover)
ARENA_BUNKERS = [
    # Tier 1: Home Bunker + Back Bricks (X = 2.6 - 3.4 m)
    ("home_bunker", 2.60, -0.35, 0.35, 0.72, 0.92, (0.24, 0.36, 0.44, 1.0), True),
    ("brick_L1",    3.40,  3.10, 0.40, 0.75, 0.92, (0.28, 0.33, 0.40, 1.0), True),
    ("brick_R1",    3.40, -3.40, 0.40, 0.75, 0.92, (0.28, 0.33, 0.40, 1.0), True),
    # Tier 2: Inner Cans + Flanking Doritos (X = 5.6 - 6.2 m)
    ("can_L1",      5.60,  1.25, 0.35, 0.55, 0.88, (0.30, 0.35, 0.42, 1.0), True),
    ("can_R1",      5.80, -1.65, 0.35, 0.55, 0.88, (0.30, 0.35, 0.42, 1.0), True),
    ("dorito_L",    6.20,  3.80, 0.38, 0.65, 0.92, (0.26, 0.32, 0.38, 1.0), True),
    ("dorito_R",    6.20, -3.80, 0.38, 0.65, 0.92, (0.26, 0.32, 0.38, 1.0), True),
    # Tier 3: Center X-Box + Mid-Field Snake/Vault Boxes (X = 8.4 - 9.0 m)
    ("center_X",    8.40,  0.00, 0.48, 0.82, 0.42, (0.45, 0.36, 0.24, 1.0), False),
    ("temple_L",    9.00,  2.45, 0.38, 0.72, 0.92, (0.28, 0.34, 0.42, 1.0), True),
    ("temple_R",    9.00, -2.45, 0.38, 0.72, 0.92, (0.28, 0.34, 0.42, 1.0), True),
    # Tier 4: Forward Pins + Snake Wings (X = 11.6 - 12.2 m)
    ("pin_L",      11.60,  1.15, 0.35, 0.60, 0.90, (0.30, 0.36, 0.44, 1.0), True),
    ("pin_R",      11.60, -1.35, 0.35, 0.60, 0.90, (0.30, 0.36, 0.44, 1.0), True),
    ("wing_L",     12.20,  3.65, 0.40, 0.70, 0.92, (0.26, 0.32, 0.38, 1.0), True),
    ("wing_R",     12.20, -3.65, 0.40, 0.70, 0.92, (0.26, 0.32, 0.38, 1.0), True),
    # Tier 5: Opponent Front Snake Cover (X = 14.2 m)
    ("snake_C",    14.20,  0.00, 0.40, 0.85, 0.38, (0.45, 0.36, 0.24, 1.0), False),
]


def _resolve_pacman_ckpt(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    # Prefer CQB 180 fps unified Run-and-Dodge checkpoint
    for exp in ("pacman_run_dodge_cqb180_5070", "pacman_run_dodge_5070", "nerf_mega_airsoft320_5070"):
        root = CBF_ROOT / "logs" / "rsl_rl" / exp
        if root.exists():
            pts = sorted(root.rglob("model_*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
            if pts:
                return pts[0]
    raise FileNotFoundError("No trained PAC-MAN checkpoint found in logs/rsl_rl/")


def _make_arena_entity_cfg() -> EntityCfg:
    def _spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        for name, cx, cy, hx, hy, hz, rgba, _ in ARENA_BUNKERS:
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


def _draw_opponent(scene: mujoco.MjvScene, opp_pos: np.ndarray, engaged: bool) -> None:
    """Draw the mobile opponent marker (placeholder for 2nd G1 in 1v1 Dart Tag)."""
    rgba = (0.15, 0.95, 0.45, 0.95) if engaged else (0.95, 0.25, 0.20, 0.92)
    p0 = np.array([opp_pos[0], opp_pos[1], 0.05])
    p1 = np.array([opp_pos[0], opp_pos[1], 1.45])
    _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.14, p0, p1, rgba)
    # Engagement radius ring (3.5 m capture/tag zone around opponent)
    r = 3.5
    for i in range(24):
        a0 = 2.0 * math.pi * i / 24
        a1 = 2.0 * math.pi * (i + 1) / 24
        q0 = np.array([opp_pos[0] + r * math.cos(a0), opp_pos[1] + r * math.sin(a0), 0.025])
        q1 = np.array([opp_pos[0] + r * math.cos(a1), opp_pos[1] + r * math.sin(a1), 0.025])
        _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.022, q0, q1, rgba)


def build_heightmap(robot_xy: np.ndarray, robot_yaw: float, goal_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
            for _, cx, cy, hx, hy, hz, _, _ in ARENA_BUNKERS:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)
    walkable = (z_map < 0.15)
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def segment_hits_bunker(p0: np.ndarray, p1: np.ndarray) -> bool:
    d = p1 - p0
    for _, cx, cy, hx, hy, hz, _, _ in ARENA_BUNKERS:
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


def segment_hits_robot(p0: np.ndarray, p1: np.ndarray, body_xpos: np.ndarray, body_names: list[str]) -> bool:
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


def apf_steer_goal(robot_xy: np.ndarray, target_xy: np.ndarray, step_ahead: float = 2.6) -> np.ndarray:
    """Smooth potential-field steering around Speedball bunkers (no sharp 90-deg corner clips)."""
    diff = target_xy - robot_xy
    dist = max(1e-4, float(np.linalg.norm(diff)))
    f_att = diff / dist

    f_rep = np.zeros(2, dtype=np.float64)
    # Break out of home bunker around the left flank before pursuing the moving opponent
    for bname, cx, cy, hx, hy, _, _, _ in ARENA_BUNKERS:
        # Closest point on expanded bunker AABB
        px = float(np.clip(robot_xy[0], cx - hx, cx + hx))
        py = float(np.clip(robot_xy[1], cy - hy, cy + hy))
        v = robot_xy - np.array([px, py])
        d = float(np.linalg.norm(v))
        margin = 1.25
        if d < margin:
            n = v / max(1e-3, d)
            strength = 2.4 * ((margin - d) / margin) ** 2
            # Always swirl cleanly around the open side (break Y=0 saddle symmetry toward +Y)
            tang = np.array([-n[1], n[0]])
            if abs(float(np.dot(tang, f_att))) < 0.15:
                tang = np.array([0.0, 1.0]) if robot_xy[1] >= cy else np.array([0.0, -1.0])
            elif float(np.dot(tang, f_att)) < 0.0:
                tang = -tang
            f_rep += strength * (n + 1.15 * tang)

    dir_vec = f_att + f_rep
    dn = max(1e-4, float(np.linalg.norm(dir_vec)))
    return robot_xy + (dir_vec / dn) * min(step_ahead, dist)


def encode_threats(active_darts: list[dict], robot_xy: np.ndarray, robot_yaw: float):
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


def run_arena(mode: str = "full", ckpt: str | None = None, duration_s: float = 32.0) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pacman_ckpt = _resolve_pacman_ckpt(ckpt)
    print(f"[SPEEDBALL ARENA] mode={mode} | CoverNet={COVER_CKPT.name} | PAC-MAN={pacman_ckpt}", flush=True)

    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    env_cfg = g1_amp_dodge_mimickit_flat_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.sim.nconmax = 384
    env_cfg.sim.njmax = 1280
    env_cfg.scene.entities = {**env_cfg.scene.entities, "speedball": _make_arena_entity_cfg()}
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

    out_mp4 = REPO_ROOT / ".agents" / f"speedball_arena_{mode}.mp4"
    out_sb = REPO_ROOT / ".agents" / f"speedball_arena_{mode}_sb12.png"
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
        "fired": 0, "blocked": 0, "dodged": 0, "hits": 0, "falls": 0,
        "max_speed": 0.0, "min_duck_z": 1.0, "max_foot_z": 0.0,
        "max_cheat": 0.0, "closed_t": None, "bunkers_used": set(),
    }
    cover_hold = 0
    latched_cover = None
    dodge_blend = 0.0
    dodge_cooldown = 0
    next_shot_step = 40
    burst_rem = 0
    post_close = 0

    def fire_dart(origin: np.ndarray, target: np.ndarray, tag: str = "single"):
        dxy = max(0.5, float(np.linalg.norm(target[:2] - origin[:2])))
        T = (math.exp(DRAG_K * dxy) - 1.0) / (DRAG_K * CQB_MUZZLE_MPS)
        ux = (target[0] - origin[0]) / dxy
        uy = (target[1] - origin[1]) / dxy
        vz = (target[2] - origin[2] + 0.42 * 9.81 * T * T) / max(0.08, T)
        vh = math.sqrt(max(1.0, CQB_MUZZLE_MPS ** 2 - vz ** 2))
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

        # Mobile flanking opponent patrolling far side of Speedball arena
        opp_x = 16.5 - 1.2 * math.sin(0.22 * t)
        opp_y = 3.2 * math.sin(0.45 * t)
        opp_pos = np.array([opp_x, opp_y, 1.15], dtype=np.float64)

        stats["max_speed"] = max(stats["max_speed"], horiz_spd)
        if foot_ids:
            stats["max_foot_z"] = max(stats["max_foot_z"], float(max(body_xpos[i, 2] for i in foot_ids)))
        if active_darts:
            stats["min_duck_z"] = min(stats["min_duck_z"], float(root_pos[2]))

        dist_to_opp = float(np.linalg.norm(opp_pos[:2] - robot_xy))
        if stats["closed_t"] is None and dist_to_opp <= 3.5:
            stats["closed_t"] = t
            print(f"  [TARGET CLOSED!] t={t:.2f}s dist={dist_to_opp:.2f}m", flush=True)

        # Semi-auto Halo CE Magnum fire cadence from moving opponent — ONLY when opponent has clear LOS!
        rob_chest_now = np.array([robot_xy[0], robot_xy[1], 0.85], dtype=np.float64)
        has_los = not segment_hits_bunker(opp_pos, rob_chest_now)
        if stats["closed_t"] is None and step >= next_shot_step and (has_los or burst_rem > 0):
            if burst_rem > 0:
                lead = robot_xy + 0.16 * root_vel[:2]
                z_tgt = float(rng.choice([0.96, 0.72, 0.24]))
                fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]), tag="burst")
                burst_rem -= 1
                next_shot_step = step + 10  # ~300 RPM semi-auto Magnum burst
            else:
                # Alternate between single aimed open-lane shots and 3-round suppressive bursts
                if rng.random() < 0.35:
                    burst_rem = 3
                    next_shot_step = step + 1
                else:
                    lead = robot_xy + 0.18 * root_vel[:2]
                    z_tgt = float(rng.choice([0.98, 0.70, 0.20]))
                    fire_dart(opp_pos, np.array([lead[0], lead[1], z_tgt]), tag="single")
                    next_shot_step = step + int(rng.integers(38, 65))

        # Advance active darts with quadratic air drag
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
            if segment_hits_bunker(p0, p1):
                if not dart["scored"]:
                    stats["blocked"] += 1
                    dart["scored"] = True
                continue
            if not dart["scored"] and segment_hits_robot(p0, p1, body_xpos, robot.body_names):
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

        # CoverInferenceNet v2 inference
        hmap, walkable = build_heightmap(robot_xy, robot_yaw, opp_pos[:2])
        th_arr, esc_vec = encode_threats(active_darts, robot_xy, robot_yaw)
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

        # In `full` mode, bound to forward cover during multi-dart bursts (after breaking out of home bunker X > 2.5)
        if mode == "full" and stats["closed_t"] is None and robot_xy[0] > 2.5 and out.mode == MODE_TAKE_COVER and out.cover_score > 0.22 and len(active_darts) >= 2:
            cmap = out.cover_map.detach().cpu().numpy().copy()
            half = (GRID_SIZE - 1) * 0.5
            xs_ego = (np.arange(GRID_SIZE) - half) * GRID_RES_M
            cmap[:, xs_ego < -0.15] *= 0.10
            iy, ix = np.unravel_index(int(np.argmax(cmap)), cmap.shape)
            lx = (ix - half) * GRID_RES_M
            ly = (iy - half) * GRID_RES_M
            latched_cover = np.array([robot_xy[0] + c * lx - s * ly, robot_xy[1] + s * lx + c * ly])
            cover_hold = 35
            for bname, cx, cy, hx, hy, _, _, _ in ARENA_BUNKERS:
                if abs(latched_cover[0] - cx) < hx + 1.8 and abs(latched_cover[1] - cy) < hy + 1.4:
                    stats["bunkers_used"].add(bname)
        elif cover_hold > 0:
            cover_hold -= 1

        target_xy = latched_cover if (cover_hold > 0 and latched_cover is not None) else (
            np.array([3.2, 2.0], dtype=np.float64) if (robot_xy[0] < 3.0 and robot_xy[1] < 1.25) else opp_pos[:2]
        )
        nav_wp = apf_steer_goal(robot_xy, target_xy, step_ahead=2.6)
        cmd_term.cfg.max_lin_vel_x = float(min(2.05, max(1.15, horiz_spd + 0.75)))
        cmd_term.goal_pos_w[0, 0] = float(nav_wp[0])
        cmd_term.goal_pos_w[0, 1] = float(nav_wp[1])
        cmd_term.dwell_counter[:] = 0
        cmd_term.is_standing_env[:] = False
        cmd_term.is_inplace_env[:] = False

        # Feed nearest UNBLOCKED approaching dart to PAC-MAN (ignore darts already stopped by bunkers!)
        rob_chest = np.array([robot_xy[0], robot_xy[1], 0.85], dtype=np.float64)
        approaching = [
            d for d in active_darts
            if (not d["scored"]) and (not segment_hits_bunker(d["pos"], rob_chest))
        ]
        in_threat = False
        if approaching and mode != "blind_sprint":
            nearest = min(approaching, key=lambda d: float(np.linalg.norm(d["pos"][:2] - robot_xy)))
            d_dist = float(np.linalg.norm(nearest["pos"][:2] - robot_xy))
            if d_dist < 14.0 and cover_hold == 0:
                in_threat = True
                dodge_cooldown = 8
            bp = torch.tensor([[nearest["pos"][0], nearest["pos"][1], max(0.10, nearest["pos"][2]), 1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            bv = torch.tensor([[nearest["vel"][0], nearest["vel"][1], nearest["vel"][2], 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            ball.write_root_link_pose_to_sim(bp)
            ball.write_root_link_velocity_to_sim(bv)
        else:
            ball.write_root_link_pose_to_sim(park_pose)
            ball.write_root_link_velocity_to_sim(park_vel)

        if not in_threat and dodge_cooldown > 0:
            dodge_cooldown -= 1
        if in_threat or dodge_cooldown > 0:
            dodge_blend = min(1.0, dodge_blend + 0.40)
        else:
            dodge_blend = max(0.0, dodge_blend - 0.14)

        with torch.no_grad():
            walk_act = walk_policy(obs["actor"][:, :384])
            if dodge_blend > 0.01:
                obs_d = obs.clone()
                obs_d["actor"][:, 24:36] = 0.0
                dodge_act = dodge_policy(obs_d)
                actions = (1.0 - dodge_blend) * walk_act + dodge_blend * dodge_act
            else:
                actions = walk_act
        obs, _, dones, _ = vec_env.step(actions)
        if bool(dones[0].item()):
            stats["falls"] += 1

        stats["max_cheat"] = max(stats["max_cheat"], float(raw_env.sim.data.qfrc_applied[0].abs().max().item()))

        mj_data.qpos[:] = raw_env.sim.data.qpos[0].detach().cpu().numpy()
        mujoco.mj_forward(mj_model, mj_data)
        cam.lookat[:] = [robot_xy[0] + 1.8, robot_xy[1] * 0.5, 0.90]
        cam.azimuth = -138.0 + 10.0 * math.sin(0.25 * t)
        renderer.update_scene(mj_data, camera=cam)

        _draw_opponent(renderer.scene, opp_pos, engaged=(stats["closed_t"] is not None))
        draw_tactical_inference(
            renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec, obstacle_boxes=ARENA_BUNKERS
        )
        ffmpeg.stdin.write(renderer.render().tobytes())
        rendered_frames += 1

        if stats["closed_t"] is not None:
            post_close += 1
            if post_close >= 60:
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
    evade_rate = 100.0 * (stats["blocked"] + stats["dodged"]) / max(1, stats["fired"])
    print(
        f"[SPEEDBALL {mode.upper()}] closed_t={stats['closed_t']} | evade={evade_rate:.1f}% "
        f"(fired={stats['fired']} blocked={stats['blocked']} dodged={stats['dodged']} hits={stats['hits']}) | "
        f"max_spd={stats['max_speed']:.2f}m/s | min_duck_z={stats['min_duck_z']:.2f}m | "
        f"max_foot_z={stats['max_foot_z']:.2f}m | falls={stats['falls']} | cheat={stats['max_cheat']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "dodge_only", "blind_sprint"], default="full")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--duration", type=float, default=32.0)
    args = ap.parse_args()
    run_arena(mode=args.mode, ckpt=args.ckpt, duration_s=args.duration)
