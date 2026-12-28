#!/usr/bin/env python3
"""Film Unitree G1+ (31-DOF) gimbaling head directly behind cover (NO aiming, NO laser)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import torch
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.unified_wbc.eval_g1_plus_camera_wbc import (
    CKPT_PATH,
    detect_target_in_head_rgbd,
    scan_lidar_and_hmap,
)
from sim.unified_wbc.train_g1_plus_camera_wbc import (
    N_DOF,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_LEN,
    G1PlusCameraAMPActorCritic,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    policy = G1PlusCameraAMPActorCritic().to(device).eval()
    policy.load_state_dict(ck["model"])
    jnames = list(ck["joint_names"])
    def_q = np.asarray(ck["default_q"], dtype=np.float32)

    bunkers = [
        ("tall_cover", 1.55, 0.25, 0.14, 0.70, 0.925, (0.28, 0.34, 0.42, 1.0), True),
        ("red_tgt_R", 3.80, -0.85, 0.16, 0.16, 0.65, (0.94, 0.14, 0.12, 1.0), False),
    ]
    walls = [(1.55, 0.25, 0.14, 0.70, 1.85)]
    xml_p, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True, use_g1_plus=True)
    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)

    consts = json.loads(SONIC_CONSTS.read_text())
    kp = np.concatenate([np.asarray(consts["kp"], dtype=np.float32), [45.0, 28.0]])
    kd = np.concatenate([np.asarray(consts["kd"], dtype=np.float32), [2.5, 1.8]])
    asc = np.concatenate([np.asarray(consts["action_scale"], dtype=np.float32), [0.35, 0.85]])
    qadr = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in jnames])
    vadr = np.array([int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in jnames])
    aids = np.array([next(k for k in range(m.nu) if m.actuator_trnid[k, 0] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)) for j in jnames])
    tlim = np.array([float(m.actuator_ctrlrange[a, 1]) for a in aids], dtype=np.float32)
    head_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head_link")
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    faids = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS}
    fqadr = {j: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS}
    fvadr = {j: int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS}
    eq_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

    m.vis.global_.offwidth = 480
    m.vis.global_.offheight = 480
    r_rgb = mujoco.Renderer(m, height=480, width=480)
    r_dep = mujoco.Renderer(m, height=480, width=480)
    r_dep.enable_depth_rendering()
    cam_behind_head = mujoco.MjvCamera(); cam_behind_head.distance, cam_behind_head.elevation, cam_behind_head.azimuth = 1.25, -10.0, -32.0
    cam_front_head = mujoco.MjvCamera();  cam_front_head.distance, cam_front_head.elevation, cam_front_head.azimuth = 1.35, -8.0, 145.0

    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.75, 0.10, 0.79]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[qadr] = def_q
    for j in ALL_24_FINGER_JOINTS:
        d.qpos[fqadr[j]] = float(dex_lib["tuck_canted_2h"][j])
    if eq_id >= 0:
        d.eq_active[eq_id] = 1
    mujoco.mj_forward(m, d)

    actor_ph = np.zeros((PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), dtype=np.float32)
    actor_ph[:, 3:6] = [0, 0, -1]
    prev_act = np.zeros(N_DOF, dtype=np.float32)
    out_mp4 = REPO_ROOT / ".agents" / "g1_plus_head_behind_cover.mp4"
    out_sb = REPO_ROOT / ".agents" / "g1_plus_head_behind_cover_sb12.png"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1440x480", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    sb = []
    ymin, ymax, pmin, pmax = 999.0, -999.0, 999.0, -999.0

    for step in range(300):
        t = step * 0.02
        pos = d.qpos[0:3].copy()
        quat = d.qpos[3:7].copy()
        Rb = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        yaw = math.atan2(float(Rb[1, 0]), float(Rb[0, 0]))
        r_rgb.update_scene(d, camera="head_rgbd"); rgb_h = r_rgb.render().copy()
        r_dep.update_scene(d, camera="head_rgbd"); dep_h = r_dep.render().copy()
        cvis, uc, vc, dc = detect_target_in_head_rgbd(rgb_h, dep_h)
        lh, _ = scan_lidar_and_hmap(pos, yaw, walls)
        percep = np.concatenate([lh, [cvis, uc, vc, dc]]).astype(np.float32)

        qc = d.qpos[qadr].astype(np.float32)
        dqc = d.qvel[vadr].astype(np.float32)
        grav = (Rb.T @ np.array([0, 0, -1], dtype=np.float32)).astype(np.float32)
        actor_ph = np.roll(actor_ph, -1, axis=0)
        actor_ph[-1] = np.concatenate([d.qvel[3:6] * 0.25, grav, qc - def_q, dqc * 0.05])
        dx, dy = 0.78 - float(pos[0]), 0.10 - float(pos[1])
        ang = math.atan2(dy, dx) - yaw
        mission = np.concatenate([[math.cos(ang), math.sin(ang), min(math.hypot(dx, dy) / 4.0, 1.0), 1.0], prev_act]).astype(np.float32)

        with torch.no_grad():
            mean, _, _ = policy.forward_actor(
                torch.tensor(actor_ph.reshape(1, -1), device=device),
                torch.tensor(percep[None, :], device=device),
                torch.tensor(mission[None, :], device=device),
            )
            act = np.clip(mean[0].cpu().numpy(), -2.5, 2.5)
        prev_act = act.copy()
        tq = def_q + act * asc
        np_deg, ny_deg = math.degrees(float(qc[29])), math.degrees(float(qc[30]))
        ymin, ymax = min(ymin, ny_deg), max(ymax, ny_deg)
        pmin, pmax = min(pmin, np_deg), max(pmax, np_deg)

        for _ in range(10):
            d.ctrl[aids] = np.clip(kp * (tq - d.qpos[qadr]) - kd * d.qvel[vadr], -tlim, tlim)
            for j in ALL_24_FINGER_JOINTS:
                d.ctrl[faids[j]] = float(np.clip(2.4 * (float(dex_lib["tuck_canted_2h"][j]) - d.qpos[fqadr[j]]) - 0.14 * d.qvel[fvadr[j]], -1.6, 1.6))
            mujoco.mj_step(m, d)

        ph = d.xpos[head_bid]
        cam_behind_head.lookat[:] = [float(ph[0]) + 0.15, float(ph[1]), float(ph[2]) - 0.08]
        r_rgb.update_scene(d, camera=cam_behind_head); im_l = Image.fromarray(r_rgb.render().copy())
        cam_front_head.lookat[:] = [float(ph[0]) + 0.10, float(ph[1]), float(ph[2]) - 0.08]
        r_rgb.update_scene(d, camera=cam_front_head); im_c = Image.fromarray(r_rgb.render().copy())
        im_r = Image.fromarray(rgb_h)
        ImageDraw.Draw(im_l).text((10, 8), f"BEHIND COVER | yaw={ny_deg:+5.1f}deg pitch={np_deg:+5.1f}deg", fill=(255, 225, 120))
        ImageDraw.Draw(im_c).text((10, 8), f"HEAD CLOSE-UP | t={t:.1f}s z={pos[2]:.2f}m", fill=(245, 248, 250))
        ImageDraw.Draw(im_r).text((10, 8), f"FIRST-PERSON head_rgbd | vis={int(cvis)} u={uc:+.2f}", fill=(80, 255, 130) if cvis > 0.5 else (255, 175, 110))

        fr = Image.new("RGB", (1440, 480))
        fr.paste(im_l, (0, 0)); fr.paste(im_c, (480, 0)); fr.paste(im_r, (960, 0))
        arr = np.asarray(fr, dtype=np.uint8)
        ff.stdin.write(arr.tobytes())
        if step % 25 == 0 and len(sb) < 12:
            sb.append(arr)

    ff.stdin.close()
    ff.wait()
    grid = Image.new("RGB", (1440, 1440), (16, 18, 22))
    for i, fr in enumerate(sb[:12]):
        grid.paste(Image.fromarray(fr).resize((720, 240), Image.Resampling.LANCZOS), ((i % 2) * 720, (i // 2) * 240))
    grid.save(out_sb)
    print(f"SAVED {out_mp4} | neck_yaw=[{ymin:+.1f},{ymax:+.1f}]deg neck_pitch=[{pmin:+.1f},{pmax:+.1f}]deg")


if __name__ == "__main__":
    main()
