#!/usr/bin/env python3
"""Stage B: Isolated Single-Obstacle CQB Drills in 500 Hz MuJoCo Physics (GR00T SONIC + Fixed 6-DOF 2H Grasp).

Verifies each maneuver category cleanly in isolation BEFORE training any RL policy on top:
  - Drill B1 (`tall_wall`):  Single 1.85 m tall wall — approach -> brake -> chest-tuck -> lean-peek 2H -> bound out
  - Drill B2 (`waist_wall`): Single 0.95 m brown waist wall — crouch-run -> pop-up 2H aim over wall -> duck back down
  - Drill B3 (`tuck_sweep`): Close-up wall edge — 2H chest-tuck -> unfold -> wide -60..+60 deg 2H aim sweep -> tuck

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`), 24-DOF Inspire DFQ fingers + 6-DOF 2H grasp lock.
Outputs:
  - `.agents/drill_B1_tall_wall.mp4`  + `_sb12.png`
  - `.agents/drill_B2_waist_wall.mp4` + `_sb12.png`
  - `.agents/drill_B3_tuck_sweep.mp4` + `_sb12.png`
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
    SONIC_DIR,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.build_latent_bank import _resample_to_50hz
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
COMP_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb"


def _run_single_drill(
    tag: str,
    bunkers: list[tuple],
    clip_csv: Path | None,
    opp_fn,
    cam_cfg: tuple[float, float, float],
    duration_s: float = 6.0,
) -> dict:
    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * kp_mj * scale_mj

    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(SONIC_DIR / "model_decoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name
    dec_in = dec_sess.get_inputs()[0].name

    xml_path, _ = build_sonic_inspire_magnum_xml(bunkers)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)

    act_ids = np.array([-1] * 29, dtype=np.int64)
    for idx, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        for aid in range(model.nu):
            if model.actuator_trnid[aid, 0] == jid:
                act_ids[idx] = aid
                break

    pose_2h_angles = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    finger_qadr, finger_vadr, finger_aids, finger_q_close = [], [], [], []
    for aid in range(model.nu):
        an = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
        if an.startswith("act_L_") or an.startswith("act_R_"):
            jid = int(model.actuator_trnid[aid, 0])
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            finger_aids.append(aid)
            finger_qadr.append(int(model.jnt_qposadr[jid]))
            finger_vadr.append(int(model.jnt_dofadr[jid]))
            finger_q_close.append(float(pose_2h_angles.get(jn, 0.8)))
    finger_qadr = np.array(finger_qadr, dtype=np.int64)
    finger_vadr = np.array(finger_vadr, dtype=np.int64)
    finger_aids = np.array(finger_aids, dtype=np.int64)
    finger_q_close = np.array(finger_q_close, dtype=np.float64)
    model.dof_armature[finger_vadr] = 0.0035
    model.dof_damping[finger_vadr] = 0.15

    arm_kp = np.array([115, 90, 85, 100, 48, 48, 48, 115, 90, 85, 100, 48, 48, 48], dtype=np.float32)
    arm_kd = np.array([6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8, 6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8], dtype=np.float32)

    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    bctrl = KimodoConstrainedBlasterController()

    # Load clean continuous Kimodo-G1 reference trajectory (or standing ready for Drill B3)
    n_steps = int(round(duration_s * 50))
    if clip_csv is not None:
        arr = np.loadtxt(clip_csv, delimiter=",", dtype=np.float32)
        pos_50, q_xyzw_50, q_mj_50, dq_mj_50 = _resample_to_50hz(arr, True)
        n_steps = min(n_steps, len(pos_50))
        ref_q_il = q_mj_50[:, MUJOCO_TO_ISAACLAB]
        ref_dq_il = dq_mj_50[:, MUJOCO_TO_ISAACLAB]
        ref_Rmats = R.from_quat(q_xyzw_50).as_matrix().astype(np.float32)
    else:
        ref_q_il = np.tile(default_q_mj[MUJOCO_TO_ISAACLAB], (n_steps, 1))
        ref_dq_il = np.zeros_like(ref_q_il)
        ref_Rmats = np.tile(np.eye(3, dtype=np.float32), (n_steps, 1, 1))

    # Clean spawn with exact 2H grasp
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    data.qpos[qadr[12:29]] = bctrl.q_cur
    data.qpos[finger_qadr] = finger_q_close
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    hist_angvel, hist_q, hist_dq, hist_act, hist_grav = [deque(maxlen=10) for _ in range(5)]
    last_act_il = np.zeros(29, dtype=np.float32)

    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = cam_cfg

    out_mp4 = REPO_ROOT / ".agents" / f"{tag}.mp4"
    out_sb = REPO_ROOT / ".agents" / f"{tag}_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    sb_frames: list[np.ndarray] = []
    min_z, max_spd, max_cheat = 2.0, 0.0, 0.0
    fell = False
    wall_clips = 0

    for step in range(n_steps):
        t = step * 0.02
        robot_pos = data.qpos[0:3].copy()
        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        robot_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
        horiz_spd = float(np.linalg.norm(data.qvel[0:2]))
        min_z = min(min_z, float(robot_pos[2]))
        max_spd = max(max_spd, horiz_spd)
        if robot_pos[2] < 0.30:
            fell = True

        opp_pos, has_los, sim_bunkers = opp_fn(t, robot_pos, bunkers)
        q_mj = data.qpos[qadr].astype(np.float32)
        dq_mj = data.qvel[vadr].astype(np.float32)

        bstate = bctrl.step(
            robot_pos=robot_pos,
            robot_quat_wxyz=quat_wxyz,
            robot_yaw=robot_yaw,
            horiz_spd=horiz_spd,
            opp_pos=opp_pos,
            has_los=has_los,
            mb_ref_q_mj=q_mj,
            bunkers=sim_bunkers,
            dt=0.02,
        )

        # Check muzzle clipping
        mp = data.site_xpos[s_muz]
        for _, cx, cy, hx, hy, hz, _, _ in bunkers:
            if abs(mp[0] - cx) < hx and abs(mp[1] - cy) < hy and 0.0 <= mp[2] <= 2.0 * hz:
                wall_clips += 1

        # SONIC encoder + decoder tracking the continuous Kimodo-G1 drill clip
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (q_mj - default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = dq_mj[MUJOCO_TO_ISAACLAB]
        for buf, val in ((hist_angvel, angvel_b), (hist_q, q_il_rel), (hist_dq, dq_il_cur), (hist_act, last_act_il), (hist_grav, grav_b)):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        R_ref0 = ref_Rmats[step]
        for k in range(10):
            fi = min(len(ref_q_il) - 1, step + k * 5)
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = ref_q_il[fi]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = ref_dq_il[fi]
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_ref0.T @ ref_Rmats[fi])[:, :2].reshape(6)
        tok = enc_sess.run(None, {enc_in: enc_obs})[0][0]

        dec_obs = np.concatenate([
            tok,
            np.stack(hist_angvel).reshape(-1),
            np.stack(hist_q).reshape(-1),
            np.stack(hist_dq).reshape(-1),
            np.stack(hist_act).reshape(-1),
            np.stack(hist_grav).reshape(-1),
        ]).astype(np.float32)[None]
        act_il = dec_sess.run(None, {dec_in: dec_obs})[0][0].astype(np.float32)
        last_act_il = act_il.copy()
        target_q_mj = act_il[ISAACLAB_TO_MUJOCO] * scale_mj + default_q_mj

        arm_q_tgt = bstate.upper_q[3:17].astype(np.float32)
        blow = (step % 45 == 20) and bstate.can_fire
        if blow:
            bctrl.on_shot_fired(bstate.brace_weight)

        for _ in range(10):
            qc = data.qpos[qadr]
            dqc = data.qvel[vadr]
            tau = np.clip(kp_mj * (target_q_mj - qc) - kd_mj * dqc, -eff_lim_mj, eff_lim_mj)
            tau[15:29] = np.clip(arm_kp * (arm_q_tgt - qc[15:29]) - arm_kd * dqc[15:29], -eff_lim_mj[15:29], eff_lim_mj[15:29])
            data.ctrl[act_ids] = tau
            data.ctrl[finger_aids] = np.clip(2.2 * (finger_q_close - data.qpos[finger_qadr]) - 0.14 * data.qvel[finger_vadr], -1.6, 1.6)
            if slide_aid >= 0:
                data.ctrl[slide_aid] = -0.025 if blow else 0.0
            mujoco.mj_step(model, data)
            max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))

        cam.lookat[:] = [float(robot_pos[0]) + 0.35, float(robot_pos[1]), 0.92]
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
        img = Image.fromarray(rgb)
        ImageDraw.Draw(img).text((12, 10), f"{tag}  t={t:.1f}s  z={robot_pos[2]:.2f}m  spd={horiz_spd:.1f}m/s  {bstate.label}", fill=(245, 248, 250))
        arr_rgb = np.asarray(img, dtype=np.uint8)
        ffmpeg.stdin.write(arr_rgb.tobytes())
        if step % max(1, n_steps // 12) == 0 and len(sb_frames) < 12:
            sb_frames.append(arr_rgb)

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    if sb_frames:
        while len(sb_frames) < 12:
            sb_frames.append(sb_frames[-1])
        tw, th = 320, 180
        grid = Image.new("RGB", (tw * 4, th * 3))
        for i, fr in enumerate(sb_frames[:12]):
            grid.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), ((i % 4) * tw, (i // 4) * th))
        grid.save(out_sb)

    res = {"tag": tag, "min_z": round(min_z, 2), "max_spd": round(max_spd, 2), "fell": fell, "wall_clips": wall_clips, "cheat": round(max_cheat, 6)}
    print(f"[DRILL DONE] {res} -> {out_mp4}", flush=True)
    return res


def main() -> None:
    # Drill B1: Single Tall Wall (1.85 m) — approach, brake & tuck, lean-peek L, bound out
    b1_bunkers = [("tall_wall", 1.75, -0.55, 0.25, 0.85, 0.925, (0.28, 0.34, 0.42, 1.0), True)]
    _run_single_drill(
        "drill_B1_tall_wall",
        b1_bunkers,
        COMP_DIR / "tall_wall_seq" / "tall_sprint_brake_peek_L_bound_s0.csv",
        lambda t, p, b: (np.array([8.0, 0.6, 1.15]), True, b),
        cam_cfg=(3.2, -18.0, -118.0),
        duration_s=5.8,
    )

    # Drill B2: Single Waist-High Wall (0.95 m) — crouch-run behind cover, pop-up 2H aim, duck back down
    b2_bunkers = [("waist_wall", 2.35, 0.0, 0.30, 1.25, 0.475, (0.55, 0.38, 0.22, 1.0), False)]
    _run_single_drill(
        "drill_B2_waist_wall",
        b2_bunkers,
        COMP_DIR / "waist_wall_seq" / "waist_crouch_run_popup_duck_bound_s0.csv",
        lambda t, p, b: (np.array([8.0, 0.0, 1.10]), True, b),
        cam_cfg=(3.2, -18.0, -115.0),
        duration_s=5.8,
    )

    # Drill B3: Close-Up Tuck -> Unfold -> Wide -55..+55 deg 2H Aim Sweep -> Tuck (proving 6-DOF 2H grasp!)
    b3_bunkers = [("close_wall", 1.15, -0.55, 0.18, 0.65, 0.925, (0.28, 0.34, 0.42, 1.0), True)]
    def _b3_opp(t, p, b):
        # First 1.4 s and last 1.4 s: virtual close wall triggers clean sternum chest-tuck; middle 3.0 s: sweep -55..+55 deg!
        if t < 1.4 or t > 4.4:
            close_b = [("tuck_trigger", float(p[0]) + 0.42, float(p[1]), 0.10, 0.60, 0.925, (0.28, 0.34, 0.42, 1.0), True)]
            return np.array([6.0, 0.0, 1.15]), False, close_b
        az = math.radians(52.0) * math.sin(1.8 * (t - 1.4))
        el = math.radians(14.0) * math.sin(2.6 * (t - 1.4))
        return np.array([6.0 * math.cos(az), 6.0 * math.sin(az), 1.15 + 1.8 * math.sin(el)]), True, []
    _run_single_drill(
        "drill_B3_tuck_sweep",
        b3_bunkers,
        None,
        _b3_opp,
        cam_cfg=(1.85, -12.0, -58.0),
        duration_s=5.8,
    )


if __name__ == "__main__":
    main()
