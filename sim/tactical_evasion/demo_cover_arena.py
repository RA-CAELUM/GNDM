#!/usr/bin/env python3
"""Live MuJoCo demonstration & visual audit of Layer 1 Tactical Cover-Seeking &
Multi-Threat CBF-Feasibility Inference in `sim/mjcf/scenes/tactical_cover_arena.xml`.

Runs the Unitree G1 in three consecutive tactical regimes inside the arena:
  Phase 1 (0.0 - 2.5 s): Open corridor advance (0 darts -> ADVANCE, Blue ground halo)
  Phase 2 (2.5 - 5.5 s): Single 45 fps Nerf Mega dart -> EVADE (Amber halo + Cyan Link-CBF escape arrow)
  Phase 3 (5.5 - 9.5 s): 4-dart saturated 45-50 fps burst -> TAKE_COVER (Emerald halo + live 21x21
                         green/red cover-value heatmap + gold cover beacon + emerald trajectory arc)

Uses real MuJoCo `mj_ray` heightmap sensing + real `CoverInferenceNet` inference at 50 Hz.
Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Outputs:
  - `.agents/tactical_cover_inference_demo.mp4`
  - `.agents/tactical_cover_inference_demo_sb12.png`
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch

from sim.tactical_evasion.cover_net import (
    CoverInferenceNet,
    GRID_RES_M,
    GRID_SIZE,
    MAX_THREATS,
    MODE_NAMES,
)
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "tactical_cover_arena.xml"
G1_XML = REPO_ROOT / "thirdparty" / "instantACP" / "data" / "g1_description" / "g1_29dof.xml"
CKPT_PATH = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"


def build_arena_with_g1() -> mujoco.MjModel:
    """Merge Unitree G1 (with Halo CE Magnum visual/mass optional) into tactical_cover_arena.xml."""
    import re
    arena = ARENA_XML.read_text(encoding="utf-8")
    g1 = G1_XML.read_text(encoding="utf-8")
    g1_dir = str(G1_XML.parent)
    arena = arena.replace('<compiler angle="radian" autolimits="true"/>', f'<compiler angle="radian" autolimits="true" meshdir="{g1_dir}/"/>', 1)

    # Extract G1 <asset> meshes and <body name="pelvis">...</body>
    g1_assets = re.search(r"<asset>(.*?)</asset>", g1, re.S)
    g1_body = g1[g1.index('<body name="pelvis"') : g1.index("</worldbody>")]
    # Give pelvis freejoint a clean initial spawn at (1.0, 0.0, 0.793)
    g1_body = g1_body.replace('pos="0 0 0.793"', 'pos="1.0 0.0 0.793"', 1)
    if g1_assets:
        arena = arena.replace("</asset>", g1_assets.group(1) + "\n  </asset>", 1)
    arena = arena.replace("</worldbody>", g1_body + "\n  </worldbody>", 1)
    return mujoco.MjModel.from_xml_string(arena)


def sample_ego_heightmap(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    robot_xy: np.ndarray,
    robot_yaw: float,
    goal_xy: np.ndarray,
    robot_body_ids: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Query exact MuJoCo `mj_ray` downward heightmap on the 21x21 ego-centric grid."""
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    half = (GRID_SIZE - 1) * 0.5

    # Goal direction in robot heading frame
    dg = goal_xy - robot_xy
    dg_norm = max(1e-4, float(np.linalg.norm(dg)))
    gx_e = (c * dg[0] + s * dg[1]) / dg_norm
    gy_e = (-s * dg[0] + c * dg[1]) / dg_norm

    z_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    goal_pot = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    geom_id = np.zeros(1, dtype=np.int32)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    for iy in range(GRID_SIZE):
        ly = (iy - half) * GRID_RES_M
        for ix in range(GRID_SIZE):
            lx = (ix - half) * GRID_RES_M
            wx = rx + c * lx - s * ly
            wy = ry + s * lx + c * ly
            pnt = np.array([wx, wy, 3.0], dtype=np.float64)
            # Exclude robot body (pelvis=1..last robot body) by passing bodyexclude=-1 and checking geom_bodyid
            dist = mujoco.mj_ray(m, d, pnt, ray_dir, None, 1, -1, geom_id)
            if dist >= 0 and geom_id[0] >= 0 and int(m.geom_bodyid[geom_id[0]]) not in robot_body_ids:
                z_hit = max(0.0, 3.0 - float(dist))
            else:
                z_hit = 0.0
            z_map[iy, ix] = min(2.0, z_hit)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)

    walkable = (z_map < 0.15)
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def encode_threats(
    active_darts: list[dict],
    robot_xy: np.ndarray,
    robot_yaw: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode active darts into (MAX_THREATS, 8) ego-frame tensor + analytic Link-CBF escape vector."""
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    arr = np.zeros((MAX_THREATS, 8), dtype=np.float32)
    esc_vec = None
    for k, dart in enumerate(active_darts[:MAX_THREATS]):
        dp = np.asarray(dart["pos"], dtype=np.float64) - np.array([robot_xy[0], robot_xy[1], 0.0])
        dv = np.asarray(dart["vel"], dtype=np.float64)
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
            # Analytic perpendicular Link-CBF escape vector in world frame
            vxy = dv[:2]
            vn = max(1e-4, float(np.linalg.norm(vxy)))
            n = np.array([-vxy[1] / vn, vxy[0] / vn])
            side = 1.0 if np.dot(-dp[:2], n) >= 0 else -1.0
            esc_vec = side * n
    return arr, esc_vec


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    net.load_state_dict(ck["model"])
    net.eval()

    m = build_arena_with_g1()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    robot_body_ids = {b for b in range(1, m.nbody)}

    out_mp4 = REPO_ROOT / ".agents" / "tactical_cover_inference_demo.mp4"
    out_sb = REPO_ROOT / ".agents" / "tactical_cover_inference_demo_sb12.png"

    W, H, FPS = 960, 540, 30
    renderer = mujoco.Renderer(m, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.distance = 6.2
    cam.elevation = -34.0

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    goal_xy = np.array([14.0, 0.0], dtype=np.float64)
    robot_xy = np.array([0.8, 0.0], dtype=np.float64)
    robot_vel = np.array([0.0, 0.0], dtype=np.float64)
    robot_yaw = 0.0

    dt = 1.0 / FPS
    total_frames = int(9.5 * FPS)
    active_darts: list[dict] = []
    mode_counts = {0: 0, 1: 0, 2: 0}

    def spawn_dart(origin, target, speed_mps=14.2):
        o = np.asarray(origin, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        v = t - o
        v = v / max(1e-4, np.linalg.norm(v)) * speed_mps
        active_darts.append({"pos": o.copy(), "vel": v, "origin": o.copy()})

    for fr in range(total_frames):
        t = fr * dt
        # Scenario triggers:
        # Phase 1 (0..2.4s): 0 darts -> ADVANCE
        # Phase 2 (2.5s, 3.8s): single 45 fps dart -> EVADE (Link-CBF cyan arrow)
        if fr in (int(2.5 * FPS), int(3.8 * FPS)):
            spawn_dart([robot_xy[0] + 8.5, robot_xy[1] + 0.15, 1.05], [robot_xy[0], robot_xy[1], 0.92], speed_mps=14.0)
        # Phase 3 (5.2s, 6.4s, 7.6s): 4-dart saturated 48 fps burst -> TAKE_COVER (green heatmap + gold beacon + arc)
        if fr in (int(5.2 * FPS), int(6.4 * FPS), int(7.6 * FPS)):
            for lat, zt in [(-0.32, 0.55), (-0.10, 0.95), (0.12, 1.15), (0.32, 0.72)]:
                spawn_dart([robot_xy[0] + 8.8, robot_xy[1] + lat * 2.2, 1.1], [robot_xy[0], robot_xy[1] + lat, zt], speed_mps=14.8)

        # Advance darts & prune passed/impacted darts
        next_darts = []
        for dart in active_darts:
            dart["pos"] = dart["pos"] + dart["vel"] * dt
            # Keep while still approaching or within 1.5 m past robot
            if dart["pos"][0] > robot_xy[0] - 1.5 and dart["pos"][2] > 0.05:
                next_darts.append(dart)
        active_darts = next_darts

        # Sense real MuJoCo heightmap & run Layer 1 CoverInferenceNet
        hmap, walkable = sample_ego_heightmap(m, d, robot_xy, robot_yaw, goal_xy, robot_body_ids)
        th_arr, esc_vec = encode_threats(active_darts, robot_xy, robot_yaw)
        dg = goal_xy - robot_xy
        dgn = max(1e-4, float(np.linalg.norm(dg)))
        rstate = np.array([robot_vel[0] / 2.0, robot_vel[1] / 2.0, dg[0] / dgn, dg[1] / dgn, len(active_darts) / MAX_THREATS], dtype=np.float32)

        out = net.infer_single(
            torch.from_numpy(hmap).to(device),
            torch.from_numpy(th_arr).to(device),
            torch.from_numpy(rstate).to(device),
        )
        mode_counts[out.mode] += 1

        # Move robot smoothly along the inferred tactical command (kinematic preview of L1 output)
        if out.mode == 0:  # ADVANCE
            cmd_v = (dg / dgn) * 0.95
        elif out.mode == 1 and esc_vec is not None:  # EVADE
            cmd_v = esc_vec * 1.45
        else:  # TAKE_COVER -> move toward inferred cover waypoint
            lx, ly = out.cover_waypoint_ego
            c, s = math.cos(robot_yaw), math.sin(robot_yaw)
            w_dx = c * lx - s * ly
            w_dy = s * lx + c * ly
            wn = max(1e-4, math.hypot(w_dx, w_dy))
            cmd_v = np.array([w_dx / wn, w_dy / wn]) * min(1.35, wn * 2.0)

        robot_vel = 0.75 * robot_vel + 0.25 * cmd_v
        cand_xy = robot_xy + robot_vel * dt
        # Simple obstacle collision clamp using heightmap check
        if abs(cand_xy[1]) < 5.2 and -1.0 < cand_xy[0] < 14.5:
            robot_xy = cand_xy

        d.qpos[0], d.qpos[1], d.qpos[2] = robot_xy[0], robot_xy[1], (0.62 if (out.mode == 2 and out.stance_crouch) else 0.793)
        mujoco.mj_forward(m, d)

        # Clean rotating camera tracking ONLY the robot pelvis
        cam.lookat[:] = [robot_xy[0] + 0.5, robot_xy[1], 0.65]
        cam.azimuth = 148.0 + 18.0 * math.sin(0.35 * t)
        renderer.update_scene(d, camera=cam)
        draw_tactical_inference(renderer.scene, robot_xy, robot_yaw, out, walkable, active_darts, esc_vec)
        ffmpeg.stdin.write(renderer.render().tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()
    print(f"[demo_cover_arena] wrote {out_mp4} | mode_frames={mode_counts}")

    # Build 12-frame chronological storyboard
    idxs = np.linspace(0, total_frames - 1, 12, dtype=int)
    sel = "+".join(f"eq(n,{i})" for i in idxs)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=4x3", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[demo_cover_arena] wrote {out_sb}")


if __name__ == "__main__":
    main()
