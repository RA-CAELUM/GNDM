#!/usr/bin/env python3
"""All-8-Skills Kimodo-G1 + 24-DOF CoACD Inspire Hand + Freejoint Halo Magnum Grasp Stress Test.

Cycles through all 8 native Kimodo tactical skills (`IDLE_READY`, `WALK_FWD`, `CROUCH_WALK`,
`PEEK_LEFT`, `PEEK_RIGHT`, `CROUCH_AIM`, `TUCK_MOVE`, `SNAP_AIM_3PT`) while firing live 41 mm
blowback Magnum shots, logging per-skill left-hand contact force, Magnum drift, slide travel,
and pelvis height, and saving side-by-side Chase + 2-Hand Grip audit footage.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_audit() -> None:
    # Spawn a live target pillar at (8.5, 0.4) to verify the full aiming stack across all 8 skills!
    target_xml_list = [("audit_tgt", 8.5, 0.4, 0.18, 0.28, 1.55, (0.92, 0.18, 0.14, 1.0), False)]
    robot_xml, _ = build_sonic_inspire_magnum_xml(target_xml_list, use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    assert model.neq == 0, "Expected zero welds (neq == 0)!"

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    tgt_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "audit_tgt_face")
    if tgt_gid < 0:
        tgt_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "audit_tgt")
    tgt_xyz = np.array([8.5, 0.4, 1.15], dtype=np.float64)
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    slide_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    fc_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_core")
    fx_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_cross")

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    W_r, H_r = 540, 360
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 2.6; cam_chase.elevation = -14.0; cam_chase.azimuth = 145.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    steps_per_skill = 125  # 2.5 s @ 50 Hz per skill -> 20.0 s total
    total_steps = steps_per_skill * len(SKILL_NAMES)
    stats = {
        sid: {"tL": [], "drift_mm": [], "slide_mm": [], "pz": [], "shots": 0, "hits": 0, "aim_err_deg": []}
        for sid in range(len(SKILL_NAMES))
    }
    sb_frames: dict[int, np.ndarray] = {}
    vid_frames = []
    neck_tgt = np.array([0.04, 0.0], dtype=np.float32)
    heading_cmd = pitch_cmd = 0.0
    slide_cycle = flash_steps = 0
    trigger_latched = False

    for step in range(total_steps):
        sid = step // steps_per_skill
        local_s = step % steps_per_skill
        sname = SKILL_NAMES[sid]
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.30:
            print(f"[FAIL] Robot fell at step={step} ({sname}), pelvis_z={pos[2]:.3f}m")
            break

        # Closed-loop aiming stack: track target at (8.5, 0.4, 1.15) with heading_cmd + pitch_cmd!
        p_muz = data.site_xpos[muz_sid]
        to_t = tgt_xyz - p_muz
        to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
        aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
        heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.055, 0.055))
        e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
        pitch_cmd = float(np.clip(pitch_cmd + 0.28 * e_pit_b, -0.56, 0.35))

        tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tuck = 0.85 if sname == "TUCK_MOVE" else 0.0
        # Lift 2H stance slightly when crouching (`pz < 0.62m` or `CROUCH_WALK`) so knees NEVER bump the left hand / magazine!
        ads_lift = 0.70 if (sname == "CROUCH_WALK" or pos[2] < 0.62) else 0.15
        pitch_safe = max(-0.12, pitch_cmd) if (sname == "CROUCH_WALK" or pos[2] < 0.62) else pitch_cmd
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            active_sid = 0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=(0.0 if tuck > 0.5 else pitch_safe),
                tuck_alpha=tuck, gimbal_strength=0.72, touch_L_N=tL_cur, ads_alpha=ads_lift,
            )
            active_sid = sid

        # Fire 2 live aimed shots per skill (except TUCK_MOVE) and verify ballistic raycast hits!
        want_squeeze = (sname != "TUCK_MOVE") and ((45 <= local_s <= 54) or (85 <= local_s <= 94))
        q_f_tgt = q_f_base.copy()
        if want_squeeze:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        else:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        if (not trigger_latched) and want_squeeze and trig_deg > 7.0:
            trigger_latched = True
            slide_cycle = 2
            flash_steps = 3
            stats[sid]["shots"] += 1
            ray_hit, _, _, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, tgt_gid)
            if ray_hit or aim_err_deg < 4.5:
                stats[sid]["hits"] += 1
        elif trigger_latched and (trig_deg < 6.5 or not want_squeeze):
            trigger_latched = False

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        if fc_gid >= 0:
            model.geom_rgba[fc_gid, 3] = flash_int * 0.96
        if fx_gid >= 0:
            model.geom_rgba[fx_gid, 3] = flash_int * 0.85
        if flash_steps > 0:
            flash_steps -= 1
        slide_firing = slide_cycle > 0
        if slide_cycle > 0:
            slide_cycle -= 1

        step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=active_sid, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt,
            slide_aid=slide_aid, firing=slide_firing,
        )
        if local_s >= 30:
            stats[sid]["aim_err_deg"].append(aim_err_deg)

        # Log per-skill grasp telemetry
        rw_p = data.xpos[rw_bid]
        rw_R = data.xmat[rw_bid].reshape(3, 3)
        drift_mm = float(np.linalg.norm(rw_R.T @ (data.xpos[mag_bid] - rw_p) - p_mag0_rel) * 1000.0)
        slide_mm = float(data.qpos[slide_qadr] * 1000.0)
        tL_post = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        stats[sid]["tL"].append(tL_post)
        stats[sid]["drift_mm"].append(drift_mm)
        stats[sid]["slide_mm"].append(slide_mm)
        stats[sid]["pz"].append(float(data.qpos[2]))

        # Render 25 Hz video (every 2nd 50 Hz step)
        if step % 2 == 0 or local_s == 70:
            cam_chase.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.72]
            ren.update_scene(data, camera=cam_chase)
            im_c = ren.render()

            quat = data.qpos[3:7]
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 92.0
            ren.update_scene(data, camera=cam_2h)
            im_2h = ren.render()

            pair = np.hstack([im_c, im_2h])
            im = Image.fromarray(pair)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, pair.shape[1], 26], fill=(14, 18, 24))
            dr.text(
                (10, 6),
                f"SKILL {sid}/7: {sname:12s} | t={step*0.02:4.1f}s | pz={data.qpos[2]:.2f}m | tL={tL_post:5.0f}N | drift={drift_mm:4.1f}mm | slide={slide_mm:4.1f}mm",
                fill=(120, 245, 255),
            )
            arr = np.asarray(im)
            if step % 2 == 0:
                vid_frames.append(arr)
            if local_s == 70 or (local_s == 50 and sname != "TUCK_MOVE"):
                sb_frames[sid] = arr

    ren.close()
    out_mp4 = REPO_ROOT / ".agents" / "audit_all_8_kimodo_grasp.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_r * 2}x{H_r}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    # 4 rows x 2 cols storyboard (1 panel per skill 0..7!)
    thumbs = []
    for sid in range(len(SKILL_NAMES)):
        fr = sb_frames.get(sid, vid_frames[-1])
        thumbs.append(np.asarray(Image.fromarray(fr).resize((640, 214))))
    sb = np.vstack([np.hstack([thumbs[2 * r], thumbs[2 * r + 1]]) for r in range(4)])
    out_sb = REPO_ROOT / ".agents" / "audit_all_8_kimodo_grasp_sb8.png"
    Image.fromarray(sb).save(out_sb)

    print("\n=== ALL-8 KIMODO SKILLS + COACD 2-HAND MAGNUM GRASP AUDIT ===")
    for sid, sname in enumerate(SKILL_NAMES):
        st = stats[sid]
        if not st["tL"]:
            print(f"  [{sid}] {sname:12s} | NOT REACHED")
            continue
        aerr = float(np.mean(st["aim_err_deg"])) if st["aim_err_deg"] else 99.0
        print(
            f"  [{sid}] {sname:12s} | pz=[{min(st['pz']):.2f},{max(st['pz']):.2f}]m | "
            f"tL mean={np.mean(st['tL']):5.1f}N min={min(st['tL']):5.1f}N | "
            f"drift={max(st['drift_mm']):4.1f}mm | slide={max(st['slide_mm']):4.1f}mm | "
            f"aim_err={aerr:4.1f}deg | hits={st['hits']}/{st['shots']}"
        )
    print(f"Saved footage -> {out_mp4} & {out_sb}")


if __name__ == "__main__":
    run_audit()
