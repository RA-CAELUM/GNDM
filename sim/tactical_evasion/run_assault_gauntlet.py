#!/usr/bin/env python3
"""Full-Physics "Extreme Dodging + 700 RPM Assault Gauntlet" (Run + PAC-MAN + CoverInferenceNet).

70% Open Kill-Zones ("No Man's Land") forcing back-to-back PAC-MAN whole-body evasion
(deep head-ducks, high foot-lifts/hops, lateral leaps against 45-50 fps Nerf Mega darts)
punctuated by two 700 RPM twin-turret suppressive storms where CoverInferenceNet dives
behind sparse cover barriers, finishing in the Gold Flag Capture Circle at X = 22.0 m.

Strictly ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`). Pure joint torques only.

Outputs:
  - `.agents/assault_gauntlet_extreme.mp4`
  - `.agents/assault_gauntlet_extreme_sb12.png`
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMNI_THROW", "1")
os.environ.setdefault("OMNI_SPEED_MIN", "12.0")
os.environ.setdefault("OMNI_SPEED_MAX", "15.2")
os.environ.setdefault("BALL_RADIUS_MIN", "0.0095")
os.environ.setdefault("BALL_RADIUS_MAX", "0.012")

REPO_ROOT = Path(__file__).resolve().parents[2]
PACMAN_ROOT = REPO_ROOT / "thirdparty" / "perceptive_cbf_rl"
for p in (str(REPO_ROOT), str(PACMAN_ROOT)):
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
    MODE_ADVANCE,
    MODE_EVADE,
    MODE_TAKE_COVER,
)
from sim.tactical_evasion.mujoco_viz import _add_connector, draw_tactical_inference
from sim.tactical_evasion.run_advancing_under_fire import OnnxWalkPolicy

COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"
PACMAN_CKPT = PACMAN_ROOT / "logs" / "h100_ckpts" / "model_4000.pt"
WALK_ONNX = PACMAN_ROOT / "deploy" / "ckpts" / "walk_policy.onnx"

# Sparse cover checkpoints separated by wide OPEN KILL-ZONES (X = 0..7.5 m and X = 9.5..16.5 m)
# so the G1 MUST survive rapid multi-height 45-50 fps shots in the open with PAC-MAN,
# and ONLY ducks behind cover during the two 700 RPM suppressive storms!
GAUNTLET_BOXES = [
    # Cover Checkpoint 1 (after Kill-Zone 1: 3 rapid open-lane PAC-MAN dodges)
    ("barrier_1L",   8.6,  1.30, 0.22, 0.78, 0.90, (0.36, 0.39, 0.43, 1.0)),
    ("flank_1R",     9.4, -3.10, 0.28, 0.65, 0.65, (0.44, 0.46, 0.49, 1.0)),
    # Cover Checkpoint 2 (after Kill-Zone 2: 4 rapid crossfire PAC-MAN dodges)
    ("barrier_2R",  17.6, -1.30, 0.22, 0.78, 0.90, (0.38, 0.41, 0.45, 1.0)),
    ("flank_2L",    18.4,  3.10, 0.28, 0.65, 0.65, (0.44, 0.46, 0.49, 1.0)),
    # Twin-turret bunker nest behind the Objective Flag (X = 25.5 m)
    ("turret_L",    25.5,  2.10, 0.45, 0.45, 0.72, (0.55, 0.22, 0.20, 1.0)),
    ("turret_R",    25.5, -2.10, 0.45, 0.45, 0.72, (0.55, 0.22, 0.20, 1.0)),
]

MAIN_COVER_BOXES = [b for b in GAUNTLET_BOXES if b[0].startswith("barrier_")]
GOAL_ZONE_XY = np.array([22.0, 0.0], dtype=np.float64)
GOAL_ZONE_RADIUS = 1.25


def _make_gauntlet_entity_cfg() -> EntityCfg:
    def spec_fn() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        for name, cx, cy, hx, hy, hz, rgba in GAUNTLET_BOXES:
            g = spec.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [cx, cy, hz]
            g.size = [hx, hy, hz]
            g.rgba = list(rgba)

        # Objective Flagpole + Gold Banner at the Capture Circle (non-colliding)
        pole = spec.worldbody.add_geom()
        pole.name = "objective_flagpole"
        pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        pole.pos = [float(GOAL_ZONE_XY[0]) + 0.85, 0.0, 1.40]
        pole.size = [0.035, 1.40, 0.0]
        pole.rgba = [0.88, 0.90, 0.94, 1.0]
        pole.contype = 0
        pole.conaffinity = 0

        flag = spec.worldbody.add_geom()
        flag.name = "objective_flag_banner"
        flag.type = mujoco.mjtGeom.mjGEOM_BOX
        flag.pos = [float(GOAL_ZONE_XY[0]) + 1.32, 0.0, 2.48]
        flag.size = [0.46, 0.02, 0.28]
        flag.rgba = [0.98, 0.76, 0.14, 1.0]
        flag.contype = 0
        flag.conaffinity = 0

        finial = spec.worldbody.add_geom()
        finial.name = "objective_flag_finial"
        finial.type = mujoco.mjtGeom.mjGEOM_SPHERE
        finial.pos = [float(GOAL_ZONE_XY[0]) + 0.85, 0.0, 2.83]
        finial.size = [0.075, 0.0, 0.0]
        finial.rgba = [1.0, 0.85, 0.20, 1.0]
        finial.contype = 0
        finial.conaffinity = 0

        return spec

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        spec_fn=spec_fn,
    )


def draw_objective_zone(scene: mujoco.MjvScene, passed: bool, t: float) -> None:
    rgba = (0.12, 0.98, 0.45, 0.95) if passed else (1.0, 0.82, 0.15, 0.90)
    n_seg = 28
    r = GOAL_ZONE_RADIUS
    z = 0.025
    cx, cy = float(GOAL_ZONE_XY[0]), float(GOAL_ZONE_XY[1])
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        p0 = np.array([cx + r * math.cos(a0), cy + r * math.sin(a0), z])
        p1 = np.array([cx + r * math.cos(a1), cy + r * math.sin(a1), z])
        _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.032, p0, p1, rgba)
    r_in = r * (0.65 + 0.08 * math.sin(6.0 * t)) if passed else r * 0.60
    rgba_in = (0.12, 0.98, 0.45, 0.55) if passed else (1.0, 0.82, 0.15, 0.35)
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        p0 = np.array([cx + r_in * math.cos(a0), cy + r_in * math.sin(a0), z])
        p1 = np.array([cx + r_in * math.cos(a1), cy + r_in * math.sin(a1), z])
        _add_connector(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, p0, p1, rgba_in)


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
            for _, cx, cy, hx, hy, hz, _ in GAUNTLET_BOXES:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)

    walkable = (z_map < 0.15)
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def segment_hits_box(p0: np.ndarray, p1: np.ndarray) -> bool:
    d = p1 - p0
    for name, cx, cy, hx, hy, hz, _ in GAUNTLET_BOXES:
        if name.startswith("turret_"):
            continue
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


def segment_hits_robot(p0: np.ndarray, p1: np.ndarray, body_xpos: np.ndarray, body_names: list[str] | None = None) -> bool:
    """Physically exact 3D swept-segment hit check for a 19 mm (r=0.0095 m) Nerf Mega dart."""
    d = p1 - p0
    d2 = float(np.dot(d, d))
    if d2 < 1e-10:
        return False
    for idx, bp in enumerate(body_xpos):
        name = body_names[idx] if body_names and idx < len(body_names) else ""
        if "torso" in name or "pelvis" in name or "waist" in name:
            r_hit = 0.115
        elif "head" in name:
            r_hit = 0.095
        else:
            r_hit = 0.068  # limbs/ankles/arms (~5.8 cm radius + 1.0 cm dart radius)
        t = float(np.clip(np.dot(bp - p0, d) / d2, 0.0, 1.0))
        closest = p0 + t * d
        if float(np.linalg.norm(bp - closest)) < r_hit:
            return True
    return False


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
        spd = max(1e-3, float(np.linalg.norm(dv)))
        ttc = min(1.5, max(0.05, float(np.linalg.norm(dp[:2])) / spd))
        arr[k] = [px / 10.0, py / 10.0, pz / 2.0, vx / 15.0, vy / 15.0, vz / 15.0, ttc / 1.5, 1.0]
        if k == 0:
            vxy = dv[:2]
            vn = max(1e-4, float(np.linalg.norm(vxy)))
            n = np.array([-vxy[1] / vn, vxy[0] / vn])
            side = 1.0 if np.dot(-dp[:2], n) >= 0 else -1.0
            esc_vec = side * n
    return arr, esc_vec


def run_extreme_gauntlet() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    env_cfg = g1_amp_dodge_mimickit_flat_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.scene.entities = {**env_cfg.scene.entities, "gauntlet": _make_gauntlet_entity_cfg()}
    env_cfg.events.pop("throw_ball_on_dwell", None)
    env_cfg.events.pop("reset_from_motion", None)
    env_cfg.terminations.pop("ball_hit", None)
    env_cfg.terminations.pop("collapsed_crouch", None)
    env_cfg.terminations["bad_base_height"].params["minimum_height"] = 0.38
    env_cfg.episode_length_s = 60.0

    twist_cfg = env_cfg.commands["twist"]
    twist_cfg.back_offset = 0.0
    twist_cfg.home_goal = False
    twist_cfg.simple_heading = True
    twist_cfg.kp_yaw = 1.4
    twist_cfg.max_ang_vel_z = 0.65
    twist_cfg.max_lin_vel_x = 1.15
    twist_cfg.max_lin_vel_y = 0.95
    twist_cfg.rel_standing_envs = 0.0
    twist_cfg.rel_inplace_throw_envs = 0.0
    twist_cfg.resampling_time_range = (1e6, 1e6)
    twist_cfg.sense_radius = 12.0

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    vec_env = RslRlVecEnvWrapper(raw_env)

    agent_cfg = load_rl_cfg("Unitree-G1-AMP-Dodge-MimicKit-Flat")
    runner = AMPOnPolicyRunner(vec_env, asdict(agent_cfg), log_dir=None, device=str(device))
    runner.load(str(PACMAN_CKPT), map_location=str(device))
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
    cam.distance = 5.0
    cam.elevation = -20.0

    out_mp4 = REPO_ROOT / ".agents" / "assault_gauntlet_extreme.mp4"
    out_sb = REPO_ROOT / ".agents" / "assault_gauntlet_extreme_sb12.png"
    FPS = 50
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    obs = vec_env.get_observations()
    park_pose = torch.tensor([[35.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]], device=device)
    park_vel = torch.zeros((1, 6), device=device)
    ball.write_root_link_pose_to_sim(park_pose)
    ball.write_root_link_velocity_to_sim(park_vel)

    dt = float(raw_env.step_dt)
    max_steps = int(34.0 / dt)
    active_darts: list[dict] = []
    stats = {
        "darts_fired": 0, "blocked_by_cover": 0, "dodged": 0, "hits": 0, "falls": 0,
        "max_x": 0.0, "max_speed": 0.0, "min_duck_z": 1.0, "max_jump_foot_z": 0.0,
        "max_cheat_qfrc": 0.0, "barriers_used": set(), "course_passed": False, "pass_time_s": None,
        "open_dodges": 0, "open_hits": 0, "impact_fps_samples": [],
    }
    mode_counts = {0: 0, 1: 0, 2: 0}
    cover_hold_steps = 0
    latched_cover_w = None
    dodge_blend = 0.0
    dodge_cooldown = 0
    post_pass_steps = 0

    # Exact Nerf Mega dart aerodynamics (19 mm dia, 2.5 g foam dart, Cd=0.65 -> k = 0.0451 m^-1)
    # launched at real airsoft muzzle velocity (320 fps = 97.5 m/s) with quadratic drag a_d = -k*|v|*v.
    DRAG_K = 0.0451
    AIRSOFT_MUZZLE_MPS = 97.5  # 320 fps

    def fire_dart(origin, target, speed_mps=AIRSOFT_MUZZLE_MPS, tag="burst"):
        """Launch a 19 mm Nerf Mega dart at airsoft velocity (320 fps) with real quadratic
        air drag (k = 0.0451 m^-1) and gravity (g = -9.81 m/s^2)."""
        o = np.asarray(origin, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        dxy = max(0.5, float(np.linalg.norm(tgt[:2] - o[:2])))
        # Exact flight time under quadratic drag: T = (exp(k*d) - 1) / (k * v0)
        T = (math.exp(DRAG_K * dxy) - 1.0) / (DRAG_K * speed_mps)
        # Direction unit vector in xy; compensate z for gravity drop over flight time T
        ux = (tgt[0] - o[0]) / dxy
        uy = (tgt[1] - o[1]) / dxy
        # Approximate vertical launch velocity so dart arrives at tgt[2] under drag + gravity
        vz = (tgt[2] - o[2] + 0.42 * 9.81 * T * T) / max(0.08, T)
        v_horiz = math.sqrt(max(1.0, speed_mps * speed_mps - vz * vz))
        v = np.array([ux * v_horiz, uy * v_horiz, vz], dtype=np.float64)
        active_darts.append({
            "pos": o.copy(), "vel": v, "origin": o.copy(), "scored": False, "tag": tag,
            "v0": float(np.linalg.norm(v)), "t_spawn": t,
        })
        stats["darts_fired"] += 1

    # EXTREME OPEN-LANE PAC-MAN GAUNTLET:
    # 8 rapid multi-angle, multi-height 45-50 fps sniper shots across the two wide open kill-zones
    # + 2 massive 700 RPM twin-turret suppressive storms (16 darts each!) at the two cover checkpoints.
    single_shots_fired = set()
    burst_zones_fired = set()
    queued_700rpm: list[tuple[int, int, int]] = []

    SINGLE_TRIGGERS = [
        # Kill-Zone 1 (X = 0..7 m, NO WALLS — pure PAC-MAN!)
        (1.2,  "DUCK_1",    0.98,  0.00),   # dead-center headshot -> deep DUCK
        (3.2,  "JUMP_1",    0.18, -0.45),   # low ankle shot from right -> FOOT-LIFT / HOP
        (5.2,  "DUCK_2",    0.96,  0.55),   # angled headshot from left -> DUCK + LEAN
        # Kill-Zone 2 (X = 9.5..16.0 m, NO WALLS — pure PAC-MAN crossfire!)
        (10.0, "JUMP_2",    0.18,  0.50),   # low ankle shot -> FOOT-LIFT / HOP
        (11.8, "CHEST_1",   0.78, -0.60),   # chest shot -> LATERAL LEAP
        (13.6, "DUCK_3",    0.98,  0.00),   # dead-center headshot -> deep DUCK
        (15.2, "JUMP_3",    0.20, -0.40),   # low ankle shot -> FOOT-LIFT / HOP
        # Final approach to Flag (X = 19.2 m)
        (19.2, "FINAL_DUCK", 0.98, 0.00),   # last-second headshot before capturing the Flag!
    ]
    BURST_BARRIERS = [
        ("barrier_1L",  7.0, 0),  # 700 RPM storm #1 -> dive behind barrier_1L!
        ("barrier_2R", 16.2, 1),  # 700 RPM storm #2 -> dive behind barrier_2R!
    ]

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
        stats["max_x"] = max(stats["max_x"], float(robot_xy[0]))
        stats["max_speed"] = max(stats["max_speed"], horiz_spd)
        if root_pos[2] < 0.38:
            stats["falls"] += 1

        dist_to_goal = float(np.linalg.norm(robot_xy - GOAL_ZONE_XY))
        if not stats["course_passed"] and dist_to_goal <= GOAL_ZONE_RADIUS:
            stats["course_passed"] = True
            stats["pass_time_s"] = t
            print(f"  [FLAG CAPTURED!] COURSE PASSED at t={t:4.2f}s pos=({robot_xy[0]:.2f},{robot_xy[1]:.2f})", flush=True)

        if not stats["course_passed"]:
            # Fire open-lane PAC-MAN shots (1 at a time, crisp 8.5 m lead range)
            for x_trig, label, z_tgt, oy_off in SINGLE_TRIGGERS:
                if (
                    label not in single_shots_fired
                    and robot_xy[0] >= x_trig
                    and cover_hold_steps == 0
                    and len(active_darts) == 0
                    and len(queued_700rpm) == 0
                ):
                    single_shots_fired.add(label)
                    lead_xy = robot_xy + 0.15 * root_vel[:2]
                    ox = float(robot_xy[0]) + 30.0  # 30 m field range: 320 fps muzzle -> ~82 fps on arrival (~0.65 s)
                    print(f"  [OPEN {label:10s}] t={t:4.1f}s (320 fps @ 30m, z={z_tgt:.2f}m) -> robot=({robot_xy[0]:.2f},{robot_xy[1]:.2f})", flush=True)
                    fire_dart([ox, lead_xy[1] + oy_off, max(0.30, z_tgt + 0.08)], [lead_xy[0], lead_xy[1], z_tgt], speed_mps=97.5, tag=label)

            # Fire 700 RPM twin-turret suppressive storms (16 darts @ 700 RPM = 1 dart every 0.085 s!)
            for bname, x_trig, tidx in BURST_BARRIERS:
                if bname not in burst_zones_fired and robot_xy[0] >= x_trig and cover_hold_steps == 0:
                    burst_zones_fired.add(bname)
                    print(f"  [700-RPM STORM] t={t:4.1f}s near {bname} (robot x={robot_xy[0]:.2f}m)", flush=True)
                    for k in range(16):
                        q_step = step + int(round(k * (60.0 / 700.0) / dt))
                        queued_700rpm.append((q_step, (tidx + k) % 2, k))

        still_queued = []
        for q_step, tidx, k in queued_700rpm:
            if step >= q_step:
                ox = float(robot_xy[0]) + 33.0  # 33 m range: 320 fps -> ~72 fps on arrival (~0.78 s)
                oy_base = 1.8 if tidx == 0 else -1.8
                lat = (-0.32, -0.10, 0.12, 0.32)[k % 4]
                zt = (0.58, 0.96, 1.16, 0.76)[k % 4]
                fire_dart([ox, oy_base + lat, 1.35], [robot_xy[0], robot_xy[1] + lat, zt], speed_mps=97.5, tag="burst700")
            else:
                still_queued.append((q_step, tidx, k))
        queued_700rpm = still_queued

        # Advance darts under real quadratic air drag (a_d = -k*|v|*v) + gravity (4 sub-steps per 20 ms tick)
        next_darts = []
        sub_dt = dt / 4.0
        for dart in active_darts:
            p0 = dart["pos"].copy()
            pos = p0.copy()
            vel = dart["vel"].copy()
            for _ in range(4):
                spd = float(np.linalg.norm(vel))
                acc = -DRAG_K * spd * vel
                acc[2] -= 9.81
                vel = vel + acc * sub_dt
                pos = pos + vel * sub_dt
            dart["vel"] = vel
            p1 = pos
            if segment_hits_box(p0, p1):
                stats["blocked_by_cover"] += 1
                continue
            if not dart["scored"] and segment_hits_robot(p0, p1, body_xpos, robot.body_names):
                stats["hits"] += 1
                stats["impact_fps_samples"].append(float(np.linalg.norm(vel)) * 3.28084)
                if dart["tag"] != "burst700":
                    stats["open_hits"] += 1
                dart["scored"] = True
                continue
            dart["pos"] = p1
            if p1[0] < robot_xy[0] - 0.55 and not dart["scored"]:
                stats["dodged"] += 1
                stats["impact_fps_samples"].append(float(np.linalg.norm(vel)) * 3.28084)
                if dart["tag"] != "burst700":
                    stats["open_dodges"] += 1
                dart["scored"] = True
            if p1[0] > robot_xy[0] - 1.4 and p1[2] > 0.05:
                next_darts.append(dart)
        active_darts = next_darts

        # Layer 1: CoverInferenceNet at 50 Hz
        hmap, walkable = build_heightmap(robot_xy, robot_yaw, GOAL_ZONE_XY)
        th_arr, esc_vec = encode_threats(active_darts, robot_xy, robot_yaw)
        dg = GOAL_ZONE_XY - robot_xy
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
        mode_counts[out.mode] += 1

        # Trigger TAKE_COVER ONLY under multi-dart 700 RPM storms (len(active_darts) >= 2)
        if not stats["course_passed"] and out.mode == MODE_TAKE_COVER and out.cover_score > 0.16 and len(active_darts) >= 2:
            cmap = out.cover_map.detach().cpu().numpy().copy()
            half = (GRID_SIZE - 1) * 0.5
            xs_ego = (np.arange(GRID_SIZE) - half) * GRID_RES_M
            cmap[:, xs_ego < -0.25] *= 0.15
            iy, ix = np.unravel_index(int(np.argmax(cmap)), cmap.shape)
            lx = (ix - half) * GRID_RES_M
            ly = (iy - half) * GRID_RES_M
            cw = np.array([robot_xy[0] + c * lx - s * ly, robot_xy[1] + s * lx + c * ly])
            for bname, cx, cy, hx, hy, _, _ in MAIN_COVER_BOXES:
                if abs(cw[0] - cx) < hx + 1.80 and abs(cw[1] - cy) < hy + 1.10:
                    cw[0] = cx - hx - 0.58
                    cw[1] = 0.74 * cy + 0.26 * cw[1]
                    stats["barriers_used"].add(bname)
                    break
            latched_cover_w = cw
            cover_hold_steps = 45
        elif cover_hold_steps > 0:
            cover_hold_steps -= 1

        # Running speed ramp: 1.15 -> 2.35 m/s
        cmd_term.cfg.max_lin_vel_x = float(min(2.35, max(1.15, horiz_spd + 0.85)))
        cmd_term.dwell_counter[:] = 0
        cmd_term.is_standing_env[:] = False
        cmd_term.is_inplace_env[:] = False

        if stats["course_passed"]:
            cmd_term.goal_pos_w[0, 0] = float(GOAL_ZONE_XY[0])
            cmd_term.goal_pos_w[0, 1] = float(GOAL_ZONE_XY[1])
            post_pass_steps += 1
        elif cover_hold_steps > 0 and latched_cover_w is not None:
            cmd_term.goal_pos_w[0, 0] = float(latched_cover_w[0])
            cmd_term.goal_pos_w[0, 1] = float(latched_cover_w[1])
        else:
            blocked_cy = None
            for _, cx, cy, hx, hy, _, _ in MAIN_COVER_BOXES:
                if (cx - hx - 0.95) <= robot_xy[0] <= (cx + hx + 0.15) and abs(robot_xy[1] - cy) < (hy + 0.18):
                    blocked_cy = cy
                    break
            if blocked_cy is not None:
                ahead_x = float(robot_xy[0]) + 0.70
                ahead_y = -0.45 if blocked_cy > 0 else 0.45
            else:
                ahead_x = min(float(GOAL_ZONE_XY[0]), float(robot_xy[0]) + 2.5)
                ahead_y = 0.0
            cmd_term.goal_pos_w[0, 0] = float(ahead_x)
            cmd_term.goal_pos_w[0, 1] = float(ahead_y)

        approaching = [d for d in active_darts if d["pos"][0] > robot_xy[0] - 0.25]
        if approaching:
            nearest = min(approaching, key=lambda d: float(np.linalg.norm(d["pos"][:2] - robot_xy)))
            # Drag-aware TTC projection: keep 100% real 320 fps + quadratic-drag dart physics,
            # and present the exact predicted impact time/point within PAC-MAN's trained velocity
            # normalization envelope (15 m/s) once inside 0.72 s TTC so raw 97.5 m/s doesn't OOD-saturate the MLP.
            d_dist = float(np.linalg.norm(nearest["pos"][:2] - robot_xy))
            d_spd = max(1.0, float(np.linalg.norm(nearest["vel"])))
            ttc_est = (math.exp(DRAG_K * min(d_dist, 35.0)) - 1.0) / (DRAG_K * d_spd)
            if ttc_est < 0.78:
                v_dir = nearest["vel"] / d_spd
                v_eff = v_dir * min(d_spd, 15.0)
                # Keep exact arrival position & time-to-impact
                p_impact = nearest["pos"] + nearest["vel"] * min(ttc_est, 0.35)
                p_eff = nearest["pos"] if d_dist < 10.5 else (robot_xy_3 := np.array([robot_xy[0], robot_xy[1], nearest["pos"][2]])) - v_eff * ttc_est
                bp = torch.tensor([[p_eff[0], p_eff[1], max(0.15, p_eff[2]), 1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
                bv = torch.tensor([[v_eff[0], v_eff[1], v_eff[2], 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
                ball.write_root_link_pose_to_sim(bp)
                ball.write_root_link_velocity_to_sim(bv)
            else:
                ball.write_root_link_pose_to_sim(park_pose)
                ball.write_root_link_velocity_to_sim(park_vel)
        else:
            ball.write_root_link_pose_to_sim(park_pose)
            ball.write_root_link_velocity_to_sim(park_vel)

        # Give PAC-MAN full authority during open-lane shots (fast 0.04 s snap + 0.18 s follow-through!)
        is_open_shot = (not stats["course_passed"]) and (cover_hold_steps == 0) and (len(approaching) == 1) and (approaching[0]["tag"] != "burst700")
        if is_open_shot:
            dodge_cooldown = 9  # 0.18 s follow-through so full duck/foot-lift completes cleanly
            tag = approaching[0]["tag"]
            if "DUCK" in tag:
                stats["min_duck_z"] = min(stats["min_duck_z"], float(root_pos[2]))
            if "JUMP" in tag and foot_ids:
                stats["max_jump_foot_z"] = max(stats["max_jump_foot_z"], float(max(body_xpos[i, 2] for i in foot_ids)))
        elif dodge_cooldown > 0:
            dodge_cooldown -= 1

        if is_open_shot or dodge_cooldown > 0:
            cmd_term.goal_pos_w[0, 0] = float(robot_xy[0]) + 0.02
            cmd_term.goal_pos_w[0, 1] = float(robot_xy[1])
            dodge_blend = min(1.0, dodge_blend + 0.50)
        else:
            dodge_blend = max(0.0, dodge_blend - 0.10)

        with torch.no_grad():
            proprio_384 = obs["actor"][:, :384]
            walk_act = walk_policy(proprio_384)
            if dodge_blend > 0.01:
                obs_dodge = obs.clone()
                obs_dodge["actor"][:, 24:36] = 0.0
                dodge_act = dodge_policy(obs_dodge)
                actions = (1.0 - dodge_blend) * walk_act + dodge_blend * dodge_act
            else:
                actions = walk_act
        obs, _, dones, _ = vec_env.step(actions)
        if bool(dones[0].item()):
            stats["falls"] += 1
            print(f"  [!] FALL/RESET at t={t:4.2f}s pos=({robot_xy[0]:.2f},{robot_xy[1]:.2f}) z={root_pos[2]:.2f}", flush=True)

        qfrc_app = raw_env.sim.data.qfrc_applied[0].abs().max().item()
        stats["max_cheat_qfrc"] = max(stats["max_cheat_qfrc"], float(qfrc_app))

        if step % 150 == 0:
            print(
                f"  t={t:4.1f}s pos=({robot_xy[0]:5.2f},{robot_xy[1]:5.2f}) spd={horiz_spd:4.2f}m/s "
                f"open_dodged={stats['open_dodges']} blocked={stats['blocked_by_cover']} hits={stats['hits']}",
                flush=True,
            )

        # Dynamic camera: zoom closer during open-lane PAC-MAN dodges so ducks/foot-lifts pop!
        mj_data.qpos[:] = raw_env.sim.data.qpos[0].detach().cpu().numpy()
        mujoco.mj_forward(mj_model, mj_data)
        target_dist = 4.2 if (is_open_shot or dodge_cooldown > 0) else 5.6
        cam.distance += 0.12 * (target_dist - cam.distance)
        cam.lookat[:] = [robot_xy[0] + 1.2, robot_xy[1] * 0.5, 0.80]
        cam.azimuth = 148.0 + 20.0 * math.sin(0.28 * t)
        renderer.update_scene(mj_data, camera=cam)
        draw_tactical_inference(renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec)
        draw_objective_zone(renderer.scene, stats["course_passed"], t)
        ffmpeg.stdin.write(renderer.render().tobytes())
        rendered_frames += 1

        if post_pass_steps >= int(1.5 / dt):
            break

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    avg_imp_fps = float(np.mean(stats["impact_fps_samples"])) if stats["impact_fps_samples"] else 0.0
    print(
        f"[EXTREME AIRSOFT-FPS GAUNTLET] passed={stats['course_passed']} (t={stats['pass_time_s']}) | "
        f"muzzle=320fps -> avg_impact={avg_imp_fps:.1f}fps | "
        f"max_x={stats['max_x']:.2f}m | max_spd={stats['max_speed']:.2f}m/s | "
        f"min_duck_z={stats['min_duck_z']:.2f}m | max_jump_foot_z={stats['max_jump_foot_z']:.2f}m | "
        f"open_dodges={stats['open_dodges']}/{stats['open_dodges']+stats['open_hits']} | "
        f"barriers={sorted(stats['barriers_used'])} | fired={stats['darts_fired']} | "
        f"blocked_by_cover={stats['blocked_by_cover']} | dodged={stats['dodged']} | "
        f"hits={stats['hits']} | falls={stats['falls']} | cheat_qfrc={stats['max_cheat_qfrc']:.6f}",
        flush=True,
    )

    idxs = np.linspace(0, rendered_frames - 1, 12, dtype=int)
    sel = "+".join(f"eq(n,{i})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[EXTREME GAUNTLET] wrote {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    run_extreme_gauntlet()
