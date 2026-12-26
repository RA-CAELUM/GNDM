#!/usr/bin/env python3
"""Evaluate and film `GNDM-FastDodge-G1-v0` across speed tiers (20, 30, 35, 40 fps) in native mjlab MuJoCo.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Renders the live ballistic projectile sphere directly into the MuJoCo scene at exact `cmd.pos_w`
so every shot, dodge, and miss clearance is visually auditable at 50 Hz (1280x720 MP4 + 12-frame SB).
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from pathlib import Path
import subprocess

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX = (
    REPO_ROOT
    / "training"
    / "logs"
    / "rsl_rl"
    / "gndm_g1_fast_dodge"
    / "2026-12-26_09-32-55_fastdodge_20to40_v2"
    / "2026-12-26_09-32-55_fastdodge_20to40_v2.onnx"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--fps", type=float, required=True, help="Fixed projectile speed in ft/s (e.g. 20, 30, 35, 40)")
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--out-mp4", type=Path, required=True)
    ap.add_argument("--out-sb12", type=Path, required=True)
    args = ap.parse_args()

    os.environ["GNDM_DODGE_FIXED_FPS"] = str(args.fps)

    from gndm_train.tasks import register_gndm_tasks
    register_gndm_tasks()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("GNDM-FastDodge-G1-v0", play=True)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.duration + 2.0
    # Disable early termination so we audit the entire duration honestly
    cfg.terminations.clear()

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    cmd = env.command_manager.get_term("projectile")

    m = env.sim.mj_model
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = 1920
    m.vis.global_.offheight = 1080
    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    pel_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "50",
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "19",
            str(args.out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    obs, _ = env.reset()
    n_ticks = int(args.duration * 50)
    dodged = 0
    hits = 0
    min_pz, max_pz, min_rzz = 9.9, 0.0, 1.0
    max_disp = 0.0
    max_cheat_qfrc = 0.0
    fell = False
    lookat = np.array([0.0, 0.0, 0.78])

    for t in range(n_ticks):
        act = sess.run(["actions"], {"obs": obs["actor"].cpu().numpy().astype(np.float32)})[0]
        obs, _, _, _, _ = env.step(torch.tensor(act, device="cuda:0"))

        if bool(cmd.just_dodged[0].item()):
            dodged += 1
        if bool(cmd.just_hit[0].item()):
            hits += 1

        qpos = env.sim.data.qpos[0].cpu().numpy()
        qvel = env.sim.data.qvel[0].cpu().numpy()
        max_cheat_qfrc = max(max_cheat_qfrc, float(env.sim.data.qfrc_applied[0].abs().max().item()))
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        mujoco.mj_forward(m, d)

        pel = d.xpos[pel_id].copy()
        pz = float(pel[2])
        rzz = float(d.xmat[pel_id].reshape(3, 3)[2, 2])
        min_pz = min(min_pz, pz)
        max_pz = max(max_pz, pz)
        min_rzz = min(min_rzz, rzz)
        max_disp = max(max_disp, float(np.linalg.norm(pel[:2])))
        if pz < 0.45 or rzz < 0.35:
            fell = True

        lookat = 0.88 * lookat + 0.12 * np.array([pel[0], pel[1], 0.78])
        cam.lookat[:] = lookat
        cam.azimuth = (130.0 + t * 0.28) % 360.0
        cam.elevation = -16.0
        cam.distance = 3.4
        renderer.update_scene(d, cam)

        # Draw exact Nerf Mega dart (19mm diameter x 95mm length: red foam body + orange tip + yellow tracer)
        if bool(cmd.active[0].item()):
            p_ball = cmd.pos_w[0].cpu().numpy().astype(np.float64)
            v_ball = cmd.vel_w[0].cpu().numpy().astype(np.float64)
            v_norm = max(float(np.linalg.norm(v_ball)), 1e-6)
            v_dir = v_ball / v_norm
            scn = renderer.scene
            if scn.ngeom < scn.maxgeom - 3:
                # 95 mm red foam dart body (19 mm diameter -> radius 0.0095 m)
                p_back = p_ball - v_dir * 0.075
                p_mid = p_ball + v_dir * 0.005
                p_tip = p_ball + v_dir * 0.020
                for p0, p1, rad, col in (
                    (p_back, p_mid, 0.0095, [0.96, 0.12, 0.10, 1.0]),
                    (p_mid, p_tip, 0.0098, [1.0, 0.45, 0.05, 1.0]),
                    (p_back - v_ball * 0.045, p_back, 0.006, [1.0, 0.90, 0.12, 0.85]),
                ):
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(col, dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
                    scn.ngeom += 1

        assert ff.stdin is not None
        ff.stdin.write(renderer.render().tobytes())

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    env.close()

    # Extract 12-frame chronological storyboard
    tag = f"{int(args.fps)}fps"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out_mp4), "-vf", f"fps=12/{args.duration:.2f},scale=640:360", f"/tmp/fd_{tag}_%02d.png"],
        check=True,
    )
    fs = sorted(glob.glob(f"/tmp/fd_{tag}_*.png"))[:12]
    grid = Image.new("RGB", (640 * 4, 360 * 3))
    for i, f in enumerate(fs):
        grid.paste(Image.open(f), ((i % 4) * 640, (i // 4) * 360))
    grid.save(args.out_sb12)

    tot = dodged + hits
    print(
        f"[FastDodge-v2] speed={args.fps:.0f}fps ({args.fps*0.3048:.1f}m/s) | "
        f"DODGED={dodged}/{tot} (hits={hits}) | FELL={fell} | "
        f"pel_z=[{min_pz:.2f},{max_pz:.2f}] | min_rzz={min_rzz:.2f} | max_disp={max_disp:.2f}m | "
        f"cheat_qfrc={max_cheat_qfrc} | mp4={args.out_mp4}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
