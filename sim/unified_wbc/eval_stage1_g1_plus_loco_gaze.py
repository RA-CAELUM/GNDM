#!/usr/bin/env python3
"""Evaluate & Film Stage 1 (31-DOF Unitree G1+ Zero-Weld Omnidirectional Walking + Active Head-Gaze).

Runs in full 500 Hz zero-weld (`neq == 0`), zero-rubber-hand, 20-hull/palm CoACD + 24-DOF Inspire DFQ
DexGraspNet + 12 `<touch>` tactile force sensor MuJoCo (zero cheat forces: `qfrc_applied == 0`).

Tests a 12-second omnidirectional command schedule while commanding an independent moving 2-DOF head gaze:
  - 0.0–2.0s: Stand + wide head scan (-60° -> +60° yaw)
  - 2.0–4.5s: Forward walk (vx=0.85 m/s) + off-axis head gaze (+45° yaw, +10° pitch)
  - 4.5–7.0s: Brisk jog (vx=1.20 m/s) + left head scan (-50° yaw, -8° pitch)
  - 7.0–9.5s: Lateral strafe + yaw turn (vx=0.25, vy=-0.50, yr=0.45) + counter-gaze (+55° yaw)
  - 9.5–12.0s: Tactical crouch-walk (vx=0.65, vy=0.25, z=0.58 m) + head sweep

Renders a permanent 3-panel MP4 (`1536x512`, 30 fps) + 12-frame storyboard PNG:
  - Left:   3/4 Chase Profile (full 31-DOF G1+ walking, crouching, turning)
  - Center: Front Close-Up (2-DOF gimbaling head + zero-weld CoACD Inspire hands holding Magnum)
  - Right:  First-Person `head_rgbd` Camera Feed with Crosshairs + Live Telemetry
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import torch
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.unified_wbc.train_g1_plus_camera_wbc import (
    CKPT_DIR,
    N_DOF,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_LEN,
)
from sim.unified_wbc.train_stage1_g1_plus_loco_gaze import Stage1LocoGazeActorCritic
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = CKPT_DIR / "stage1_g1_plus_loco_gaze_best.pt"


def get_command_at_time(t: float) -> tuple[str, np.ndarray]:
    """Return (phase_label, [vx, vy, yaw_rate, base_z, gaze_yaw, gaze_pitch])."""
    if t < 2.0:
        gy = math.radians(-55.0 + 110.0 * (t / 2.0))
        gp = math.radians(8.0 * math.sin(math.pi * t))
        return "STAND + SCAN", np.array([0.0, 0.0, 0.0, 0.77, gy, gp], dtype=np.float32)
    if t < 4.5:
        gy = math.radians(45.0)
        gp = math.radians(10.0)
        return "WALK FWD + LOOK R", np.array([0.85, 0.0, 0.0, 0.76, gy, gp], dtype=np.float32)
    if t < 7.0:
        gy = math.radians(-50.0)
        gp = math.radians(-8.0)
        return "JOG 1.2m/s + LOOK L", np.array([1.20, 0.0, 0.0, 0.74, gy, gp], dtype=np.float32)
    if t < 9.5:
        gy = math.radians(55.0)
        gp = math.radians(5.0)
        return "STRAFE+TURN + GAZE", np.array([0.25, -0.50, 0.45, 0.75, gy, gp], dtype=np.float32)
    u = (t - 9.5) / 2.5
    gy = math.radians(-40.0 + 80.0 * u)
    gp = math.radians(14.0)
    return "CROUCH-WALK + SCAN", np.array([0.65, 0.25, 0.0, 0.58, gy, gp], dtype=np.float32)


def add_visual_landmarks(xml_path: Path) -> Path:
    """Add distant non-colliding colorful calibration posts so head_rgbd panning is visually obvious."""
    root = ET.parse(xml_path).getroot()
    wb = root.find("worldbody")
    landmarks = [
        ("lm_red_1", "4.0 0.0 0.9", "0.14 0.9", "0.92 0.20 0.18 1"),
        ("lm_cyan_1", "3.5 2.2 0.9", "0.14 0.9", "0.15 0.78 0.92 1"),
        ("lm_gold_1", "3.5 -2.2 0.9", "0.14 0.9", "0.95 0.76 0.16 1"),
        ("lm_green_2", "7.5 1.8 1.0", "0.16 1.0", "0.22 0.85 0.38 1"),
        ("lm_purple_2", "7.5 -1.8 1.0", "0.16 1.0", "0.72 0.30 0.92 1"),
        ("lm_orange_3", "11.0 0.0 1.1", "0.18 1.1", "0.96 0.48 0.12 1"),
    ]
    for name, pos, size, rgba in landmarks:
        ET.SubElement(
            wb,
            "geom",
            name=name,
            type="cylinder",
            pos=pos,
            size=size,
            rgba=rgba,
            contype="0",
            conaffinity="0",
        )
    out_xml = REPO_ROOT / ".agents" / "stage1_g1_plus_eval_scene.xml"
    out_xml.write_text(ET.tostring(root, encoding="unicode"))
    return out_xml


def draw_crosshairs(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy = w // 2, h // 2
    col = (0, 255, 110)
    d.line([(cx - 18, cy), (cx - 5, cy)], fill=col, width=2)
    d.line([(cx + 5, cy), (cx + 18, cy)], fill=col, width=2)
    d.line([(cx, cy - 18), (cx, cy - 5)], fill=col, width=2)
    d.line([(cx, cy + 5), (cx, cy + 18)], fill=col, width=2)
    d.ellipse([(cx - 22, cy - 22), (cx + 22, cy + 22)], outline=col, width=1)


def run_eval(ckpt_path: Path, out_mp4: Path, out_sb: Path, duration_s: float) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy = Stage1LocoGazeActorCritic().to(device).eval()
    policy.load_state_dict(ckpt["model"])
    joint_names = list(ckpt["joint_names"])
    default_q = np.asarray(ckpt["default_q"], dtype=np.float32)
    print(f"Loaded Stage 1 checkpoint: {ckpt_path} (it={ckpt['iter']}, rew={ckpt['mean_rew']:.3f})")

    landmarks = [
        ("lm_red_1", 4.0, 0.0, 0.14, 0.14, 0.90, (0.92, 0.20, 0.18, 1.0), False),
        ("lm_cyan_1", 3.5, 2.2, 0.14, 0.14, 0.90, (0.15, 0.78, 0.92, 1.0), False),
        ("lm_gold_1", 3.5, -2.2, 0.14, 0.14, 0.90, (0.95, 0.76, 0.16, 1.0), False),
        ("lm_green_2", 7.5, 1.8, 0.16, 0.16, 1.00, (0.22, 0.85, 0.38, 1.0), False),
        ("lm_purple_2", 7.5, -1.8, 0.16, 0.16, 1.00, (0.72, 0.30, 0.92, 1.0), False),
        ("lm_orange_3", 11.0, 0.0, 0.18, 0.18, 1.10, (0.96, 0.48, 0.12, 1.0), False),
    ]
    scene_xml, _ = build_sonic_inspire_magnum_xml(landmarks, use_coacd=True, use_g1_plus=True)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    assert model.neq == 0, f"VIOLATION: expected ZERO welds (neq=0), got neq={model.neq}"
    print(f"Physics verified: neq={model.neq} (ZERO welds), nq={model.nq}, nv={model.nv}, dt={model.opt.timestep}s")

    consts = json.loads(SONIC_CONSTS.read_text())
    kp = np.concatenate([np.asarray(consts["kp"], dtype=np.float32), [45.0, 28.0]])
    kd = np.concatenate([np.asarray(consts["kd"], dtype=np.float32), [2.5, 1.8]])
    act_scale = np.concatenate([np.asarray(consts["action_scale"], dtype=np.float32), [0.35, 0.85]])

    qadr, vadr, act_ids, torque_lim = [], [], [], []
    for jn in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qadr.append(int(model.jnt_qposadr[jid]))
        vadr.append(int(model.jnt_dofadr[jid]))
        aid = next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == jid)
        act_ids.append(aid)
        torque_lim.append(float(model.actuator_ctrlrange[aid, 1]))
    qadr = np.array(qadr, dtype=np.int64)
    vadr = np.array(vadr, dtype=np.int64)
    act_ids = np.array(act_ids, dtype=np.int64)
    torque_lim = np.array(torque_lim, dtype=np.float32)

    # 24-DOF Inspire DFQ finger joints + DexGraspNet force-closure controller
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    grasp_ctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8)
    f_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    f_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    f_act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS])
    q_finger_nom = np.array([float(dex_lib["aim_2h"][j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_link")

    # Initialize upright G1+ (Magnum is attached to right Inspire palm via CoACD physics contact!)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.79
    data.qpos[3] = 1.0
    data.qpos[qadr] = default_q
    data.qpos[f_qadr] = q_finger_nom
    mujoco.mj_forward(model, data)

    model.vis.global_.offwidth = 512
    model.vis.global_.offheight = 512

    # Renderers (512x512 each -> 1536x512 3-panel)
    W, H = 512, 512
    rend = mujoco.Renderer(model, height=H, width=W)
    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.65
    cam_chase.elevation = -14.0
    cam_chase.azimuth = 132.0

    cam_front = mujoco.MjvCamera()
    cam_front.distance = 1.15
    cam_front.elevation = -4.0
    cam_front.azimuth = 18.0

    proprio_hist = np.zeros((PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), dtype=np.float32)
    proprio_hist[:, 3:6] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    prev_action = np.zeros(N_DOF, dtype=np.float32)

    dt_sim = float(model.opt.timestep)
    substeps = max(1, int(round(0.02 / dt_sim)))  # 50 Hz policy -> 10 substeps @ 500 Hz
    total_steps = int(round(duration_s * 50.0))

    frames: list[np.ndarray] = []
    v_errs, gaze_errs_deg, d2h_cms, touch_rs, touch_ls = [], [], [], [], []
    min_pz = 9.9
    max_x = 0.0
    fell = False

    for step_i in range(total_steps):
        t = step_i * 0.02
        phase_lbl, cmd_vec = get_command_at_time(t)

        # Zero-privilege proprioception (exact match to training)
        R_b = data.xmat[1].reshape(3, 3)
        linvel_b = R_b.T @ data.qvel[0:3]
        angvel_b = data.qvel[3:6]
        grav_b = R_b.T @ np.array([0.0, 0.0, -1.0])
        q_rel = data.qpos[qadr] - default_q
        dq = data.qvel[vadr]

        pf = np.concatenate([angvel_b * 0.25, grav_b, q_rel, dq * 0.05]).astype(np.float32)
        proprio_hist = np.roll(proprio_hist, -1, axis=0)
        proprio_hist[-1] = pf

        cmd_in = np.concatenate([cmd_vec, prev_action]).astype(np.float32)
        with torch.no_grad():
            p_t = torch.from_numpy(proprio_hist.reshape(1, -1)).to(device)
            c_t = torch.from_numpy(cmd_in.reshape(1, -1)).to(device)
            mean_act, _, _ = policy.forward_actor(p_t, c_t)
            action = np.clip(mean_act[0].cpu().numpy(), -2.5, 2.5)
        prev_action = action.copy()
        target_q = default_q + action * act_scale

        # Closed-loop DexGraspNet <touch> tactile force servo for 24 Inspire fingers
        q_f_dict, ftelem = grasp_ctrl.compute_targets(
            data, state="aim_2h", dt=0.02, left_engaged=True, index_on_trigger=False
        )
        t_r = float(ftelem.get("right_total_n", 0.0))
        t_l = float(ftelem.get("left_total_n", 0.0))
        q_f_tgt = np.array([float(q_f_dict[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

        for _ in range(substeps):
            # Pure joint torques ONLY — zero cheat forces!
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau = np.clip(kp * (target_q - data.qpos[qadr]) - kd * data.qvel[vadr], -torque_lim, torque_lim)
            data.ctrl[act_ids] = tau
            data.ctrl[f_act] = q_f_tgt
            mujoco.mj_step(model, data)

        # Telemetry
        pz = float(data.qpos[2])
        min_pz = min(min_pz, pz)
        max_x = max(max_x, float(data.qpos[0]))
        if pz < 0.36:
            fell = True
        v_err = float(math.hypot(linvel_b[0] - cmd_vec[0], linvel_b[1] - cmd_vec[1]))
        ny_err = abs(float(data.qpos[qadr[30]]) - float(cmd_vec[4]))
        np_err = abs(float(data.qpos[qadr[29]]) - float(cmd_vec[5]))
        gaze_deg = math.degrees(math.hypot(ny_err, np_err))
        d2h_cm = float(np.linalg.norm(data.xpos[rw_bid] - data.xpos[lw_bid]) * 100.0)
        v_errs.append(v_err)
        gaze_errs_deg.append(gaze_deg)
        d2h_cms.append(d2h_cm)
        touch_rs.append(float(t_r))
        touch_ls.append(float(t_l))

        # Render @ 25 fps (every 2nd 50 Hz step)
        if step_i % 2 == 0:
            pelvis = data.qpos[0:3].copy()
            head_p = data.xpos[head_bid].copy()

            cam_chase.lookat[:] = [pelvis[0], pelvis[1], 0.78]
            rend.update_scene(data, camera=cam_chase)
            img_chase = Image.fromarray(rend.render())

            cam_front.lookat[:] = [head_p[0], head_p[1], head_p[2] - 0.14]
            rend.update_scene(data, camera=cam_front)
            img_front = Image.fromarray(rend.render())

            rend.update_scene(data, camera="head_rgbd")
            img_pov = Image.fromarray(rend.render())
            draw_crosshairs(img_pov)

            # Panel headers & HUD
            for im, title in [
                (img_chase, f"3/4 CHASE | {phase_lbl} | t={t:4.1f}s"),
                (img_front, f"HEAD+HANDS (neq=0 CoACD) | d2h={d2h_cm:4.1f}cm"),
                (img_pov, f"head_rgbd POV | gaze_err={gaze_deg:4.1f}deg"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 26)], fill=(12, 16, 22))
                d.text((8, 7), title, fill=(235, 245, 255))

            d3 = ImageDraw.Draw(img_pov)
            d3.rectangle([(0, H - 46), (W, H)], fill=(12, 16, 22))
            d3.text(
                (8, H - 40),
                f"v_cmd=({cmd_vec[0]:+.2f},{cmd_vec[1]:+.2f}) v_act=({linvel_b[0]:+.2f},{linvel_b[1]:+.2f}) z={pz:.2f}m",
                fill=(130, 255, 170),
            )
            d3.text(
                (8, H - 20),
                f"neck=({math.degrees(data.qpos[qadr[30]]):+5.1f}y,{math.degrees(data.qpos[qadr[29]]):+4.1f}p) | touch R={t_r:4.1f}N L={t_l:4.1f}N",
                fill=(255, 225, 120),
            )

            panel = np.concatenate([np.asarray(img_chase), np.asarray(img_front), np.asarray(img_pov)], axis=1)
            frames.append(panel)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*3}x{H}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    # 12-frame storyboard (4x3 grid)
    idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
    tw, th = 540, 180
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        tile = Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        sb.paste(tile, ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)

    print(
        f"STAGE 1 EVAL SUMMARY: fell={fell} | min_z={min_pz:.3f}m | max_x={max_x:.2f}m | "
        f"v_err={np.mean(v_errs):.3f}m/s | gaze_err={np.mean(gaze_errs_deg):.1f}deg | "
        f"d2h={np.mean(d2h_cms):.1f}cm | touch_R={np.mean(touch_rs):.1f}N touch_L={np.mean(touch_ls):.1f}N"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out_mp4", type=Path, default=REPO_ROOT / ".agents" / "stage1_g1_plus_loco_gaze.mp4")
    p.add_argument("--out_sb", type=Path, default=REPO_ROOT / ".agents" / "stage1_g1_plus_loco_gaze_sb12.png")
    p.add_argument("--duration", type=float, default=12.0)
    args = p.parse_args()
    run_eval(args.ckpt, args.out_mp4, args.out_sb, args.duration)
