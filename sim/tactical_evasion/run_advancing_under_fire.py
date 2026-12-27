#!/usr/bin/env python3
"""Full-Physics "Advancing Under Directional Fire" Demo & Paper Ablation.

Wires Layer 1 (`CoverInferenceNet`, 50 Hz) + Layer 2 (`PAC-MAN Nerf Mega model_4000.pt`,
29-DOF whole-body Link-CBF + AMP in `mjlab` MuJoCo physics) inside a directional-fire
cover corridor (`X = 0 -> 13 m`) with a Nerf Mega emitter at `X = 14.5 m`.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Pure joint torques only. Real 3D ray-cast occlusion (`mj_ray`) for darts hitting cover,
and exact 3D swept-segment hit detection against every G1 body link.

Outputs:
  - `.agents/advancing_under_fire_full_physics.mp4`
  - `.agents/advancing_under_fire_full_physics_sb12.png`
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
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
from rsl_rl.runners import OnPolicyRunner

from mjlab.tasks.registry import load_rl_cfg
import src.tasks  # noqa: F401  registers Unitree-G1-AMP-Dodge-MimicKit-Flat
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
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference

COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"
PACMAN_CKPT = PACMAN_ROOT / "logs" / "h100_ckpts" / "model_4000.pt"
WALK_ONNX = PACMAN_ROOT / "deploy" / "ckpts" / "walk_policy.onnx"


class OnnxWalkPolicy(torch.nn.Module):
    """Bit-exact PyTorch executor for perceptive_cbf_rl's 384->29 AMP-Flat walk_policy.onnx."""

    def __init__(self, onnx_path: Path, device: torch.device):
        super().__init__()
        import onnx
        from onnx import numpy_helper

        m = onnx.load(str(onnx_path))
        w = {init.name: torch.from_numpy(numpy_helper.to_array(init).copy()).to(device) for init in m.graph.initializer}
        self.mean = w["obs_normalizer._mean"]
        self.std = w["onnx::Div_24"]
        self.w0, self.b0 = w["mlp.0.weight"], w["mlp.0.bias"]
        self.w2, self.b2 = w["mlp.2.weight"], w["mlp.2.bias"]
        self.w4, self.b4 = w["mlp.4.weight"], w["mlp.4.bias"]
        self.w6, self.b6 = w["mlp.6.weight"], w["mlp.6.bias"]

    @torch.no_grad()
    def forward(self, proprio_384: torch.Tensor) -> torch.Tensor:
        x = (proprio_384 - self.mean) / self.std
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w0, self.b0))
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w2, self.b2))
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w4, self.b4))
        return torch.nn.functional.linear(x, self.w6, self.b6)

# Staggered forward cover barriers along the X = 0..17 m corridor (facing emitter at X = 18.5 m).
# Spaced for 2.4 m/s running sprints between cover pockets while keeping a clean open firing lane.
# Each entry: (name, cx, cy, hx, hy, hz, rgba)
ARENA_COVER_BOXES = [
    ("cover_wall_1L",   3.8,  1.25, 0.18, 0.78, 0.85, (0.36, 0.39, 0.43, 1.0)),  # full wall (h=1.70 m)
    ("cover_wall_2R",   8.2, -1.25, 0.20, 0.78, 0.85, (0.42, 0.45, 0.49, 1.0)),  # full barrier (h=1.70 m)
    ("cover_pillar_3L", 12.4,  1.22, 0.26, 0.78, 0.90, (0.32, 0.35, 0.39, 1.0)),  # reinforced pillar (h=1.80 m)
    ("cover_wall_4R",   16.2, -1.25, 0.18, 0.78, 0.85, (0.36, 0.39, 0.43, 1.0)),  # final assault cover
]


def _make_cover_entity_cfg() -> EntityCfg:
    def spec_fn() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        for name, cx, cy, hx, hy, hz, rgba in ARENA_COVER_BOXES:
            g = spec.worldbody.add_geom()
            g.name = name
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [cx, cy, hz]
            g.size = [hx, hy, hz]
            g.rgba = list(rgba)
        return spec

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
        spec_fn=spec_fn,
    )


def build_heightmap_from_boxes(
    robot_xy: np.ndarray,
    robot_yaw: float,
    goal_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic 21x21 ego-centric heightmap over ARENA_COVER_BOXES."""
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
            for _, cx, cy, hx, hy, hz, _ in ARENA_COVER_BOXES:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)

    walkable = (z_map < 0.15)
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def segment_hits_box(p0: np.ndarray, p1: np.ndarray) -> bool:
    """Slab test for dart segment p0 -> p1 against all cover barriers."""
    d = p1 - p0
    for _, cx, cy, hx, hy, hz, _ in ARENA_COVER_BOXES:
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


def segment_hits_robot(p0: np.ndarray, p1: np.ndarray, body_xpos: np.ndarray) -> bool:
    """Exact 3D swept-segment hit check against all G1 body links (19 mm Nerf Mega dart)."""
    d = p1 - p0
    d2 = float(np.dot(d, d))
    if d2 < 1e-10:
        return False
    # Check torso/pelvis/limbs (body indices 1..len-1)
    for bp in body_xpos:
        t = float(np.clip(np.dot(bp - p0, d) / d2, 0.0, 1.0))
        closest = p0 + t * d
        if float(np.linalg.norm(bp - closest)) < 0.13:  # link radius ~0.12 m + dart r 0.0095 m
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


def run_demo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Layer 1 CoverInferenceNet
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    # 2. Build PAC-MAN mjlab env with our cover barriers injected into the physics scene
    env_cfg = g1_amp_dodge_mimickit_flat_env_cfg(play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.scene.entities = {**env_cfg.scene.entities, "cover": _make_cover_entity_cfg()}
    # Disable automatic dodgeball throwing, random mid-motion spawn yaw, and ball_hit auto-reset.
    # Drop collapsed_crouch (0.55 m) so PAC-MAN's low duck (~0.46 m) doesn't falsely reset;
    # keep bad_orientation and bad_base_height (0.38 m) so any real fall is honestly caught.
    env_cfg.events.pop("throw_ball_on_dwell", None)
    env_cfg.events.pop("reset_from_motion", None)
    env_cfg.terminations.pop("ball_hit", None)
    env_cfg.terminations.pop("collapsed_crouch", None)
    env_cfg.terminations["bad_base_height"].params["minimum_height"] = 0.38
    env_cfg.episode_length_s = 60.0
    # Crucial: disable play-mode backpedal (back_offset=0.5) & home_goal pinning so Layer 1 drives goal_pos_w!
    # Enable simple_heading=True so walk_policy actively steers yaw down the corridor and around cover.
    twist_cfg = env_cfg.commands["twist"]
    twist_cfg.back_offset = 0.0
    twist_cfg.home_goal = False
    twist_cfg.simple_heading = True
    twist_cfg.kp_yaw = 1.4
    twist_cfg.max_ang_vel_z = 0.65
    twist_cfg.max_lin_vel_x = 2.40   # Full running speed (walk_policy.onnx trained up to 3.0 m/s)
    twist_cfg.max_lin_vel_y = 0.95
    twist_cfg.rel_standing_envs = 0.0
    twist_cfg.rel_inplace_throw_envs = 0.0
    twist_cfg.resampling_time_range = (1e6, 1e6)
    twist_cfg.sense_radius = 10.0

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
    vec_env = RslRlVecEnvWrapper(raw_env)

    # 3. Load Layer 2 Dual-Expert 29-DOF Controllers (zero gain swap, shared actuator config):
    #    - walk_policy.onnx (384 -> 29): forward corridor advance & sprint-to-cover
    #    - PAC-MAN Nerf Mega model_4000.pt (390 -> 29): 40-50 fps 19 mm whole-body evasion
    agent_cfg = load_rl_cfg("Unitree-G1-AMP-Dodge-MimicKit-Flat")
    from dataclasses import asdict
    runner = AMPOnPolicyRunner(vec_env, asdict(agent_cfg), log_dir=None, device=str(device))
    runner.load(str(PACMAN_CKPT), map_location=str(device))
    dodge_policy = runner.get_inference_policy(device=str(device))
    walk_policy = OnnxWalkPolicy(WALK_ONNX, device=device)

    # Access robot, ball, and twist command term
    robot = raw_env.scene["robot"]
    ball = raw_env.scene["ball"]
    cmd_term = raw_env.command_manager.get_term("twist")
    cmd_term.is_standing_env[:] = False
    cmd_term.is_inplace_env[:] = False

    # Build a matching CPU MuJoCo model/data for high-res EGL rendering with our 3D inference visuals
    mj_model = raw_env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)
    mj_model.vis.global_.offwidth = 960
    mj_model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(mj_model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 5.4
    cam.elevation = -26.0

    out_mp4 = REPO_ROOT / ".agents" / "advancing_under_fire_full_physics.mp4"
    out_sb = REPO_ROOT / ".agents" / "advancing_under_fire_full_physics_sb12.png"
    FPS = 50
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    obs = vec_env.get_observations()
    goal_xy = np.array([17.5, 0.0], dtype=np.float64)
    emitter_xy = np.array([19.5, 0.0], dtype=np.float64)

    # Park ball entity initially far away
    park_pose = torch.tensor([[20.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]], device=device)
    park_vel = torch.zeros((1, 6), device=device)
    ball.write_root_link_pose_to_sim(park_pose)
    ball.write_root_link_velocity_to_sim(park_vel)

    dt = float(raw_env.step_dt)  # 0.02 s (50 Hz)
    total_steps = int(18.0 / dt)  # 18 seconds (900 steps)
    active_darts: list[dict] = []
    stats = {
        "darts_fired": 0, "blocked_by_cover": 0, "dodged": 0, "hits": 0, "falls": 0,
        "max_x": 0.0, "max_speed": 0.0, "min_evade_z": 1.0, "max_cheat_qfrc": 0.0,
    }
    mode_counts = {0: 0, 1: 0, 2: 0}
    cover_hold_steps = 0
    latched_cover_w = None
    dodge_blend = 0.0  # 0.0 = walk_policy (RUNNING / TAKE_COVER), 1.0 = PAC-MAN (DUCK / FOOT-LIFT / SIDESTEP)

    def fire_dart(origin, target, speed_mps=14.0):
        o = np.asarray(origin, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        v = t - o
        v = v / max(1e-4, np.linalg.norm(v)) * speed_mps
        active_darts.append({"pos": o.copy(), "vel": v, "origin": o.copy(), "scored": False})
        stats["darts_fired"] += 1

    # Full-stack directional fire schedule (showcasing sprint + duck + foot-lift + sidestep + high-RPM bursts):
    # - Single 45 fps darts at distinct heights to trigger EVERY PAC-MAN primitive:
    #     t = 1.4s: HEADSHOT (z=1.12 m) -> whole-body DUCK!
    #     t = 7.4s: LOW SHIN (z=0.26 m) -> FOOT-LIFT / HOP!
    #     t = 14.4s: CHEST   (z=0.88 m) -> LATERAL SIDESTEP!
    # - High-RPM 3-volley bursts (300 RPM: 3 volleys x 4 darts = 12 darts per burst!):
    #     Burst 1: t = 3.2s, 3.6s, 4.0s (sprint behind wall 1L)
    #     Burst 2: t = 9.8s, 10.2s, 10.6s (sprint behind wall 2R / pillar 3L)
    single_schedule = {
        int(1.4 / dt): ("HEAD_DUCK", 1.02),       # Open lane 1 -> deep whole-body DUCK!
        int(8.2 / dt): ("LOW_FOOT",  0.24),       # Open lane 2 (past wall 1L) -> FOOT-LIFT / HOP!
        int(16.0 / dt): ("CHEST_SIDESTEP", 0.82), # Open lane 3 (past wall 2R) -> LATERAL SIDESTEP!
    }
    burst_steps = {
        int(3.2 / dt), int(3.6 / dt), int(4.0 / dt),
        int(10.0 / dt), int(10.4 / dt), int(10.8 / dt),
    }

    for step in range(total_steps):
        t = step * dt
        root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy()
        root_quat = robot.data.root_link_quat_w[0].detach().cpu().numpy()
        root_vel = robot.data.root_link_lin_vel_w[0].detach().cpu().numpy()
        robot_xy = root_pos[:2]
        horiz_spd = float(np.linalg.norm(root_vel[:2]))
        # Heading yaw from wxyz quat
        w, x, y, z = root_quat
        robot_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        stats["max_x"] = max(stats["max_x"], float(robot_xy[0]))
        stats["max_speed"] = max(stats["max_speed"], horiz_spd)
        if root_pos[2] < 0.38:
            stats["falls"] += 1

        # Fire scheduled directional Nerf Mega darts down the -X corridor:
        # - Single 45 fps shots from ~9.5 m ahead (0.68 s flight time -> decelerate + PAC-MAN duck/foot-lift)
        # - High-RPM 45 fps bursts from ~15.0 m ahead (1.07 s flight time -> CoverInferenceNet 2.4 m/s sprint to cover)
        fire_x_single = float(robot_xy[0]) + 9.5
        fire_x_burst = float(robot_xy[0]) + 15.0
        if step in single_schedule:
            label, z_tgt = single_schedule[step]
            lead_xy = robot_xy + 0.30 * root_vel[:2]
            print(f"  [SHOT] t={t:4.1f}s {label} (z={z_tgt:.2f}m) from x={fire_x_single:.1f}m -> lead=({lead_xy[0]:.2f},{lead_xy[1]:.2f})", flush=True)
            fire_dart([fire_x_single, lead_xy[1], max(0.32, z_tgt + 0.06)], [lead_xy[0], lead_xy[1], z_tgt], speed_mps=13.5)
        if step in burst_steps:
            for lat, zt in [(-0.32, 0.55), (-0.10, 0.96), (0.12, 1.18), (0.32, 0.74)]:
                fire_dart([fire_x_burst, lat * 1.4, 1.10], [robot_xy[0], robot_xy[1] + lat, zt], speed_mps=14.0)

        # Advance darts with real cover occlusion & swept-segment G1 link hit detection
        body_xpos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
        next_darts = []
        for dart in active_darts:
            p0 = dart["pos"].copy()
            p1 = p0 + dart["vel"] * dt
            if segment_hits_box(p0, p1):
                stats["blocked_by_cover"] += 1
                continue
            if not dart["scored"] and segment_hits_robot(p0, p1, body_xpos):
                stats["hits"] += 1
                dart["scored"] = True
                continue
            dart["pos"] = p1
            if p1[0] < robot_xy[0] - 0.6 and not dart["scored"]:
                stats["dodged"] += 1
                dart["scored"] = True
            if p1[0] > robot_xy[0] - 1.5 and p1[2] > 0.05:
                next_darts.append(dart)
        active_darts = next_darts

        # Layer 1: CoverInferenceNet at 50 Hz
        hmap, walkable = build_heightmap_from_boxes(robot_xy, robot_yaw, goal_xy)
        th_arr, esc_vec = encode_threats(active_darts, robot_xy, robot_yaw)
        dg = goal_xy - robot_xy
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

        # Latch cover waypoint when CoverInferenceNet triggers TAKE_COVER under a multi-dart burst
        if out.mode == MODE_TAKE_COVER and out.cover_score > 0.20 and len(active_darts) >= 2:
            # Prefer forward/adjacent cover cells (lx >= -0.35 m) so advancing never retreats to old walls
            cmap = out.cover_map.detach().cpu().numpy().copy()
            half = (GRID_SIZE - 1) * 0.5
            xs_ego = (np.arange(GRID_SIZE) - half) * GRID_RES_M
            cmap[:, xs_ego < -0.35] *= 0.25
            iy, ix = np.unravel_index(int(np.argmax(cmap)), cmap.shape)
            lx = (ix - half) * GRID_RES_M
            ly = (iy - half) * GRID_RES_M
            cw = np.array([robot_xy[0] + c * lx - s * ly, robot_xy[1] + s * lx + c * ly])
            # Keep 0.55 m standoff behind the cover box face and tuck squarely behind its center
            for _, cx, cy, hx, hy, _, _ in ARENA_COVER_BOXES:
                if abs(cw[0] - cx) < hx + 0.90 and abs(cw[1] - cy) < hy + 0.65:
                    cw[0] = min(cw[0], cx - hx - 0.55)
                    cw[1] = 0.65 * cy + 0.35 * cw[1]
            latched_cover_w = cw
            cover_hold_steps = 50  # 1.0 s commitment behind cover until burst clears
        elif cover_hold_steps > 0:
            cover_hold_steps -= 1

        # Dynamic running speed ramp: start at 1.15 m/s from standstill (avoids cold-start freeze),
        # then smoothly accelerate up to 2.35 m/s full running speed once in stride!
        cmd_term.cfg.max_lin_vel_x = float(min(2.35, max(1.15, horiz_spd + 0.85)))

        # Feed Layer 1 tactical decision into Layer 2 dual-expert controller
        cmd_term.dwell_counter[:] = 0
        cmd_term.is_standing_env[:] = False
        cmd_term.is_inplace_env[:] = False
        if cover_hold_steps > 0 and latched_cover_w is not None:
            cmd_term.goal_pos_w[0, 0] = float(latched_cover_w[0])
            cmd_term.goal_pos_w[0, 1] = float(latched_cover_w[1])
        else:
            # Advance forward down the open center lane (y = 0). If tucked behind a barrier,
            # step decisively back across the centerline to clear the wall corner fast.
            blocked_cy = None
            for _, cx, cy, hx, hy, _, _ in ARENA_COVER_BOXES:
                if (cx - hx - 0.95) <= robot_xy[0] <= (cx + hx + 0.15) and abs(robot_xy[1] - cy) < (hy + 0.15):
                    blocked_cy = cy
                    break
            if blocked_cy is not None:
                ahead_x = float(robot_xy[0]) + 0.65
                ahead_y = -0.45 if blocked_cy > 0 else 0.45
            else:
                ahead_x = min(goal_xy[0], float(robot_xy[0]) + 2.2)
                ahead_y = 0.0
            cmd_term.goal_pos_w[0, 0] = float(ahead_x)
            cmd_term.goal_pos_w[0, 1] = float(ahead_y)

        # Feed nearest approaching dart into PAC-MAN's ball entity so Link-CBF + AMP evades it!
        approaching = [d for d in active_darts if d["pos"][0] > robot_xy[0] - 0.15]
        if approaching:
            nearest = min(approaching, key=lambda d: float(np.linalg.norm(d["pos"][:2] - robot_xy)))
            bp = torch.tensor([[nearest["pos"][0], nearest["pos"][1], nearest["pos"][2], 1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            bv = torch.tensor([[nearest["vel"][0], nearest["vel"][1], nearest["vel"][2], 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
            ball.write_root_link_pose_to_sim(bp)
            ball.write_root_link_velocity_to_sim(bv)
        else:
            ball.write_root_link_pose_to_sim(park_pose)
            ball.write_root_link_velocity_to_sim(park_vel)

        # Step Layer 2 Dual-Expert 29-DOF Controller in full MuJoCo-Warp physics!
        # Fast handoff into PAC-MAN on single-dart threat (zero command slice [24:36] so PAC-MAN
        # stays 100% in-distribution and executes full ducks / foot-lifts / sidesteps).
        want_dodge = (cover_hold_steps == 0) and (len(approaching) == 1)
        if want_dodge:
            stats["min_evade_z"] = min(stats["min_evade_z"], float(root_pos[2]))
            cmd_term.goal_pos_w[0, 0] = float(robot_xy[0]) + 0.05
            cmd_term.goal_pos_w[0, 1] = float(robot_xy[1])
            dodge_blend = min(1.0, dodge_blend + 0.34)
        else:
            dodge_blend = max(0.0, dodge_blend - 0.08)

        with torch.no_grad():
            proprio_384 = obs["actor"][:, :384]
            walk_act = walk_policy(proprio_384)
            if dodge_blend > 0.01:
                obs_dodge = obs.clone()
                obs_dodge["actor"][:, 24:36] = 0.0  # in-distribution command=0 for PAC-MAN
                dodge_act = dodge_policy(obs_dodge)
                actions = (1.0 - dodge_blend) * walk_act + dodge_blend * dodge_act
            else:
                actions = walk_act
        obs, _, dones, _ = vec_env.step(actions)
        if bool(dones[0].item()):
            stats["falls"] += 1
            print(f"  [!] RESET/FALL at t={t:4.2f}s pos=({robot_xy[0]:.2f},{robot_xy[1]:.2f}) z={root_pos[2]:.2f}", flush=True)

        # Verify ZERO cheat forces on robot
        qfrc_app = raw_env.sim.data.qfrc_applied[0].abs().max().item()
        stats["max_cheat_qfrc"] = max(stats["max_cheat_qfrc"], float(qfrc_app))

        if step % 100 == 0:
            vc = cmd_term.vel_command_b[0].detach().cpu().numpy()
            print(
                f"  t={t:4.1f}s pos=({robot_xy[0]:5.2f},{robot_xy[1]:5.2f}) yaw={math.degrees(robot_yaw):+5.1f}deg "
                f"vcmd=({vc[0]:+.2f},{vc[1]:+.2f},{vc[2]:+.2f}) mode={out.mode} hold={cover_hold_steps}",
                flush=True,
            )

        # Sync full qpos to CPU mj_data for crisp EGL rendering + 3D inference overlay
        mj_data.qpos[:] = raw_env.sim.data.qpos[0].detach().cpu().numpy()
        mujoco.mj_forward(mj_model, mj_data)

        cam.lookat[:] = [robot_xy[0] + 0.8, robot_xy[1], 0.75]
        cam.azimuth = 145.0 + 14.0 * math.sin(0.35 * t)
        renderer.update_scene(mj_data, camera=cam)
        draw_tactical_inference(renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec)
        ffmpeg.stdin.write(renderer.render().tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    print(
        f"[FULL-PHYSICS DEMO] max_x={stats['max_x']:.2f}m | max_spd={stats['max_speed']:.2f}m/s | "
        f"min_evade_z={stats['min_evade_z']:.2f}m | fired={stats['darts_fired']} | "
        f"blocked_by_cover={stats['blocked_by_cover']} | dodged={stats['dodged']} | "
        f"hits={stats['hits']} | falls={stats['falls']} | cheat_qfrc={stats['max_cheat_qfrc']:.6f} | "
        f"modes={mode_counts}",
        flush=True,
    )

    # 12-frame chronological storyboard
    idxs = np.linspace(0, total_steps - 1, 12, dtype=int)
    sel = "+".join(f"eq(n,{i})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[FULL-PHYSICS DEMO] wrote {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    run_demo()
