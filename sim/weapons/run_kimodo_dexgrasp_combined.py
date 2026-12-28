#!/usr/bin/env python3
"""Combined Kimodo-G1 + DexGraspNet + 62-Hull CoACD + Onboard Inspire Touch-Force Servo in 500 Hz MuJoCo.

Runs the full stack together with ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`):
  - 62 exact CoACD CAD collision hulls (24 Magnum frame + 6 blowback slide + 32 Inspire DFQ hands)
  - Strict collision bitmask isolation (ZERO internal Magnum frame <-> slide collisions!)
  - 12 onboard Inspire DFQ `<touch>` tactile force sensors (palm + 5 fingertips per hand)
  - Closed-loop `InspireForceGraspController` driving the 24-DOF DexGraspNet force-closed grasps
    bound to our regenerated `Kimodo-G1` clips (`tuck_canted_2h` -> `aim_2h` -> `trigger_pull_2h`)
  - GR00T SONIC 50 Hz whole-body balance + `KimodoConstrainedBlasterController` (6-DOF 2H grasp + canted tuck)

Outputs:
  - `.agents/kimodo_dexgrasp_coacd_combined.mp4` (split-screen: full-body left + close-up hand-cam right)
  - `.agents/kimodo_dexgrasp_coacd_combined_sb12.png` (12-frame storyboard)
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
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS, STATE_NAMES
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIP_SWEEP = REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases" / "aim_sweeps" / "aim_sweep_L_to_R_standing_s0.csv"
CLIP_WAIST = sorted((REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb" / "waist_wall_seq").glob("*.csv"))[0]


def run_combined() -> None:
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

    # Build full 62-hull CoACD + 12-pad Inspire touch-sensor XML (ZERO internal Magnum collisions!)
    bunkers = [
        ("cqb_waist_cover", 2.35, -0.55, 0.14, 0.90, 0.48, (0.48, 0.36, 0.24, 1.0), True),
    ]
    xml_path, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True)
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

    # Wire all 24 Inspire DFQ finger actuators + DexGraspNet closed-loop touch-force servo
    dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
    fctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8)
    finger_aids = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jn}") for jn in ALL_24_FINGER_JOINTS}
    finger_qadr = {jn: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    finger_vadr = {jn: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in ALL_24_FINGER_JOINTS}
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    eq_brace_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")

    arm_kp = np.array([115, 90, 85, 100, 48, 48, 48, 115, 90, 85, 100, 48, 48, 48], dtype=np.float32)
    arm_kd = np.array([6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8, 6.5, 5.5, 5.0, 5.8, 2.8, 2.8, 2.8], dtype=np.float32)

    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=640)
    cam_body = mujoco.MjvCamera()
    cam_body.distance, cam_body.elevation, cam_body.azimuth = 2.45, -14.0, 145.0
    cam_hand = mujoco.MjvCamera()
    cam_hand.distance, cam_hand.elevation, cam_hand.azimuth = 0.44, -8.0, 128.0

    out_mp4 = REPO_ROOT / ".agents" / "kimodo_dexgrasp_coacd_combined.mp4"
    out_sb = REPO_ROOT / ".agents" / "kimodo_dexgrasp_coacd_combined_sb12.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1280x540", "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    segments = [
        ("Seg 1: Kimodo Aim Sweep + Canted Chest-Tuck + Blowback", CLIP_SWEEP, 5.0, True),
        ("Seg 2: Kimodo Waist-Cover Crouch + Pop-Up 2H Aim", CLIP_WAIST, 5.0, False),
    ]

    sb_frames: list[np.ndarray] = []
    max_cheat = 0.0
    mag_internal_contacts = 0
    total_shots = 0
    fell_any = False
    r_forces_log, l_forces_log = [], []

    for seg_title, clip_csv, dur_s, do_tuck_cycle in segments:
        arr = np.loadtxt(clip_csv, delimiter=",", dtype=np.float32)
        pos_50, q_xyzw_50, q_mj_50, dq_mj_50 = _resample_to_50hz(arr, True)
        n_steps = min(int(round(dur_s * 50)), len(pos_50))
        ref_q_il = q_mj_50[:, MUJOCO_TO_ISAACLAB]
        ref_dq_il = dq_mj_50[:, MUJOCO_TO_ISAACLAB]
        ref_Rmats = R.from_quat(q_xyzw_50).as_matrix().astype(np.float32)

        # Load companion DexGraspNet 24-DOF clip states
        dex_npz = np.load(clip_csv.with_name(f"{clip_csv.stem}_dexgrasp.npz"))
        clip_states_30 = dex_npz["grasp_state"]

        bctrl = KimodoConstrainedBlasterController()
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, 0.0, 0.79]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qadr] = default_q_mj
        data.qpos[qadr[12:29]] = bctrl.q_cur
        for jn in ALL_24_FINGER_JOINTS:
            data.qpos[finger_qadr[jn]] = float(dex_lib["aim_2h"][jn])
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        hist_angvel, hist_q, hist_dq, hist_act, hist_grav = [deque(maxlen=10) for _ in range(5)]
        last_act_il = np.zeros(29, dtype=np.float32)

        for step in range(n_steps):
            t = step * 0.02
            robot_pos = data.qpos[0:3].copy()
            quat_wxyz = data.qpos[3:7].copy()
            R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
            robot_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
            horiz_spd = float(np.linalg.norm(data.qvel[0:2]))
            if robot_pos[2] < 0.30:
                fell_any = True

            # Dynamic target & synthetic wall-proximity tuck cycle in Seg 1 so we showcase ALL grasp states!
            if do_tuck_cycle:
                az = 0.75 * math.sin(1.4 * t)
                opp_pos = np.array([robot_pos[0] + 4.0 * math.cos(az), robot_pos[1] + 4.0 * math.sin(az), 1.12], dtype=np.float32)
                in_tuck = (0.4 <= t <= 1.7) or (3.6 <= t <= 4.7)
                sim_bunkers = [("near_wall", float(robot_pos[0]) + 0.42, float(robot_pos[1]), 0.10, 1.0, 1.0, (0, 0, 0, 0), True)] if in_tuck else []
                has_los = not in_tuck
            else:
                opp_pos = np.array([5.5, -0.3, 1.10], dtype=np.float32)
                sim_bunkers = bunkers
                has_los = True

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

            # Determine active DexGraspNet state: combine controller tuck/fire with clip's bound state
            blow = (step % 42 in (18, 19, 20, 21)) and bstate.can_fire
            if step % 42 == 18 and bstate.can_fire:
                bctrl.on_shot_fired(bstate.brace_weight)
                total_shots += 1
            c_idx = min(len(clip_states_30) - 1, int(step * 30 / 50))
            clip_st = STATE_NAMES[int(clip_states_30[c_idx])]
            if bstate.is_tucked or bstate.unfold_frac < 0.65:
                grasp_st = "tuck_canted_2h"
            elif blow:
                grasp_st = "trigger_pull_2h"
            else:
                grasp_st = clip_st if clip_st in ("aim_2h", "retain_1h") else "aim_2h"

            # Activate left_hand_brace weld ONLY when 2H braced (zero cheat forces — pure kinematic loop closure)
            if eq_brace_id >= 0:
                data.eq_active[eq_brace_id] = 1 if (bstate.brace_weight > 0.65 and grasp_st != "retain_1h") else 0

            # Closed-loop onboard tactile force servo (uses ONLY 12 Inspire `<touch>` sensors!)
            q_fingers_tgt, ftelem = fctrl.compute_targets(
                data,
                state=grasp_st,
                dt=0.02,
                left_engaged=(grasp_st != "retain_1h"),
                index_on_trigger=(grasp_st in ("aim_2h", "trigger_pull_2h")),
            )
            r_forces_log.append(ftelem["R_force_N"])
            l_forces_log.append(ftelem["L_force_N"])

            # GR00T SONIC encoder + decoder tracking the Kimodo-G1 clip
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

            for _ in range(10):
                qc = data.qpos[qadr]
                dqc = data.qvel[vadr]
                tau = np.clip(kp_mj * (target_q_mj - qc) - kd_mj * dqc, -eff_lim_mj, eff_lim_mj)
                tau[15:29] = np.clip(arm_kp * (arm_q_tgt - qc[15:29]) - arm_kd * dqc[15:29], -eff_lim_mj[15:29], eff_lim_mj[15:29])
                data.ctrl[act_ids] = tau
                for jn in ALL_24_FINGER_JOINTS:
                    aid = finger_aids[jn]
                    err = q_fingers_tgt[jn] - data.qpos[finger_qadr[jn]]
                    data.ctrl[aid] = float(np.clip(2.4 * err - 0.14 * data.qvel[finger_vadr[jn]], -1.6, 1.6))
                if slide_aid >= 0:
                    data.ctrl[slide_aid] = -0.028 if blow else 0.0
                mujoco.mj_step(model, data)
                max_cheat = max(max_cheat, float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max()))
                for ci in range(data.ncon):
                    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[ci].geom1) or ""
                    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, data.contact[ci].geom2) or ""
                    if "magnum" in g1 and "magnum" in g2:
                        mag_internal_contacts += 1

            # Render split-screen: Full-body left + Close-up Magnum/Inspire Hand-Cam right
            cam_body.lookat[:] = [float(robot_pos[0]) + 0.30, float(robot_pos[1]), 0.90]
            renderer.update_scene(data, camera=cam_body)
            rgb_l = renderer.render().copy()

            p_mag = data.xpos[mag_bid]
            cam_hand.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
            renderer.update_scene(data, camera=cam_hand)
            rgb_r = renderer.render().copy()

            frame = np.concatenate([rgb_l, rgb_r], axis=1)
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            draw.text(
                (12, 10),
                f"{seg_title}  |  t={t:.1f}s  z={robot_pos[2]:.2f}m  spd={horiz_spd:.1f}m/s",
                fill=(245, 248, 250),
            )
            draw.text(
                (652, 10),
                f"HAND CAM (62-Hull CoACD) | state={grasp_st} | R={ftelem['R_force_N']:.1f}N ({int(ftelem['R_pads'])}/5) L={ftelem['L_force_N']:.1f}N | cheat={max_cheat:.1f}",
                fill=(140, 250, 175) if ftelem["grip_ok"] else (255, 190, 120),
            )
            arr_rgb = np.asarray(img, dtype=np.uint8)
            ffmpeg.stdin.write(arr_rgb.tobytes())
            if step % max(1, n_steps // 6) == 0 and len(sb_frames) < 12:
                sb_frames.append(arr_rgb)

    ffmpeg.stdin.close()
    ffmpeg.wait()

    # Build 12-frame storyboard (4 rows x 3 cols)
    if sb_frames:
        tw, th = 640, 270
        grid = Image.new("RGB", (tw * 3, th * 4), (16, 18, 22))
        for idx, fr in enumerate(sb_frames[:12]):
            tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
            grid.paste(tile, ((idx % 3) * tw, (idx // 3) * th))
        grid.save(out_sb)

    print(
        f"DONE: {out_mp4}\n"
        f"  fell={fell_any}, shots={total_shots}, max_cheat={max_cheat:.1f}, mag_internal_contacts={mag_internal_contacts}\n"
        f"  mean R_touch={np.mean(r_forces_log):.1f}N, mean L_touch={np.mean(l_forces_log):.1f}N"
    )


if __name__ == "__main__":
    run_combined()
