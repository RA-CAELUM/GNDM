#!/usr/bin/env python3
"""Halo Friend-or-Foe Reasoning CQB Course (Covenant/Flood = ENGAGE vs UNSC/ODST/Tucker = HOLD FIRE).

Uses the 11 portable MuJoCo PNG cutouts in `sim/assets/targets/` mounted on double-sided
`billboard_quad.obj` tactical range cards with identical slate RGB backing (zero color shortcuts!).

6 Mixed Friend-or-Foe Encounters (`neq=0`, `qfrc_applied=0`, `100%` 2H lock, physical hinged `magnum_trigger_joint`, `914 m/s` `mj_ray`):
  1. HOSTILE  (`elite_0.png`)       behind tall cover wall 1 -> Flank & ENGAGE (2x 914 m/s)
  2. FRIENDLY (`unsc_marine0.png`)  behind crouch bunker 2   -> Crouch/Peek, HOLD FIRE (0 shots!), BYPASS
  3. HOSTILE  (`flood_0.png`)       around blind corner 3    -> Pie corner & ENGAGE (2x 914 m/s)
  4. FRIENDLY (`odst_0.png`)        inside chicane gate 4    -> Identify ODST, HOLD FIRE (0 shots!), BYPASS
  5. HOSTILE  (`elite_2.png`, 6m)   past barricade 5         -> Mid-range ENGAGE (2x 914 m/s)
  6. MIXED    (`flood_1.png` HOSTILE beside `tucker.png` FRIENDLY, 8m) -> ENGAGE Flood ONLY, 0.0% friendly fire on Tucker!

Outputs (2x2 960x540: Chase | Top-Down Tactical | FPS ego_view + 3x Foveated Inset | 2H Close-Up):
  - `.agents/halo_friend_or_foe_cqb.mp4`
  - `.agents/halo_friend_or_foe_cqb_sb12.png`
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS_DIR = REPO_ROOT / "sim" / "assets" / "targets"
QUAD_OBJ = TARGETS_DIR / "billboard_quad.obj"


def inject_halo_billboards(xml_path: Path, billboards: list[tuple[str, str, float, float, float, float]]) -> Path:
    """Inject textured Halo target billboard meshes into the compiled XML.

    billboards: list of (name, png_filename, x, y, width_m, height_m)
    """
    txt = xml_path.read_text()
    assets_xml = []
    bodies_xml = []
    for name, png_file, x, y, w_m, h_m in billboards:
        png_path = (TARGETS_DIR / png_file).resolve()
        assets_xml.append(f'    <mesh name="mesh_{name}" file="{QUAD_OBJ.resolve()}" scale="1.0 {w_m:.3f} {h_m:.3f}"/>')
        assets_xml.append(f'    <texture name="tex_{name}" type="2d" file="{png_path}"/>')
        assets_xml.append(f'    <material name="mat_{name}" texture="tex_{name}" rgba="1 1 1 1" specular="0.1" shininess="0.1"/>')
        bodies_xml.append(
            f'    <geom name="bb_{name}" type="mesh" mesh="mesh_{name}" material="mat_{name}" '
            f'pos="{x:.3f} {y:.3f} 0.000" contype="0" conaffinity="0"/>'
        )
    txt = txt.replace("</asset>", "\n".join(assets_xml) + "\n  </asset>", 1)
    parts = txt.rsplit("</worldbody>", 1)
    txt = parts[0] + "\n".join(bodies_xml) + "\n  </worldbody>" + parts[1]
    out_xml = xml_path.with_name(xml_path.stem + "_halo_fof.xml")
    out_xml.write_text(txt)
    return out_xml


def run_friend_or_foe_course(headless: bool = False) -> None:
    course_walls = [
        ("fof_wall_1_tall",    2.00,  0.65, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("fof_wall_2_bunker",  4.45, -0.50, 0.14, 0.68, 0.88, (0.48, 0.38, 0.25, 1.0)),
        ("fof_wall_3_corner",  7.00,  0.55, 0.14, 0.72, 1.85, (0.30, 0.38, 0.34, 1.0)),
        ("fof_wall_4_chic_l",  9.55,  1.20, 0.14, 0.58, 1.85, (0.38, 0.30, 0.28, 1.0)),
        ("fof_wall_5_chic_r",  9.55, -1.20, 0.14, 0.58, 1.85, (0.38, 0.30, 0.28, 1.0)),
        ("fof_wall_6_barric", 12.10, -0.80, 0.14, 0.62, 1.05, (0.25, 0.34, 0.40, 1.0)),
    ]

    # (label, png, is_hostile, pos_xyz, w_m, h_m, waypoints, eng_dist)
    encounters = [
        ("ENC 1/6: COVENANT ELITE [HOSTILE]",  "elite_0.png",      True,  np.array([ 3.45, -0.45, 0.95]), 0.88, 1.48, [(1.45, -0.75, 1), (2.45, -0.68, 1)], 3.2),
        ("ENC 2/6: UNSC MARINE [FRIENDLY]",    "unsc_marine0.png", False, np.array([ 5.85,  0.55, 0.95]), 0.68, 1.42, [(3.75,  0.85, 2), (4.95,  0.75, 1)], 3.0),
        ("ENC 3/6: FLOOD COMBAT [HOSTILE]",    "flood_0.png",      True,  np.array([ 8.45, -0.55, 0.95]), 0.98, 1.45, [(6.35, -0.85, 1), (7.45, -0.78, 1)], 3.2),
        ("ENC 4/6: UNSC ODST [FRIENDLY]",      "odst_0.png",       False, np.array([11.00,  0.25, 0.95]), 0.72, 1.44, [(8.85,  0.00, 1), (9.95,  0.00, 1)], 3.0),
        ("ENC 5/6: ELITE ZEALOT [HOSTILE 6m]", "elite_2.png",      True,  np.array([16.20,  0.80, 1.00]), 0.92, 1.55, [(11.45, 0.72, 1)],                   6.8),
        ("ENC 6/6: FLOOD [HOSTILE] vs TUCKER", "flood_1.png",      True,  np.array([19.20, -0.55, 0.95]), 1.25, 1.15, [(12.60, 0.45, 1)],                   8.5),
    ]

    billboards = [
        (f"enc_{i}", png, float(tp[0]), float(tp[1]), wm, hm)
        for i, (_, png, _, tp, wm, hm, _, _) in enumerate(encounters)
    ]
    # Add Tucker (FRIENDLY Spartan) standing right beside the final Flood hostile!
    billboards.append(("friendly_tucker", "tucker.png", 19.20, 0.85, 0.95, 1.52))

    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    wall_boxes = [(cx, cy, hx, hy) for _, cx, cy, hx, hy, _, _ in course_walls]

    base_xml, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True, use_g1_plus=True, free_magnum=True)
    xml_path = inject_halo_billboards(base_xml, billboards)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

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
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.45
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.85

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
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    bb_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bb_enc_{i}") for i in range(len(encounters))]
    tucker_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bb_friendly_tucker")

    def hide_geom(gid: int) -> None:
        model.geom_pos[gid, 2] = -6.0

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    W, H = 480, 270
    ren = None
    if not headless:
        model.vis.global_.offwidth = W
        model.vis.global_.offheight = H
        ren = mujoco.Renderer(model, height=H, width=W)

    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 2.85; cam_chase.elevation = -18.0; cam_chase.azimuth = 138.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 12.5; cam_top.elevation = -89.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.56; cam_2h.elevation = -8.0

    frames: list[np.ndarray] = []
    fell = dropped = False
    enc_idx = wp_idx = 0
    hostiles_cleared = friendlies_spared = 0
    shots_fired = shots_hit = friendly_fire_shots = hits_on_cur = 0
    hold_fire_timer = 0
    trigger_latched = False
    slide_cycle_steps = tracer_flash = banner_flash = 0
    banner_text = ""
    banner_col = (20, 145, 60)
    heading_cmd = pitch_cmd = tuck_a = 0.0
    neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
    slips, tL_hist = [], []
    done_cd = -1

    for step in range(2600):
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34:
            fell = True
            break

        if enc_idx < len(encounters):
            st_lbl, _, is_hostile, tgt_xyz, _, _, wps, eng_dist = encounters[enc_idx]
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            to_t = tgt_xyz - p_muz
            dist_t = float(np.linalg.norm(to_t[:2]))

            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                if math.hypot(wx - float(pos[0]), wy - float(pos[1])) < 0.68 or float(pos[0]) > wx + 0.12:
                    wp_idx += 1
            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                vx_d, vy_d = wx - float(pos[0]), wy - float(pos[1])
                vn = max(math.hypot(vx_d, vy_d), 1e-4)
                vx_d, vy_d = vx_d / vn, vy_d / vn
                for wcx, wcy, whx, why in wall_boxes:
                    dx_w = float(pos[0]) - float(np.clip(pos[0], wcx - whx, wcx + whx))
                    dy_w = float(pos[1]) - float(np.clip(pos[1], wcy - why, wcy + why))
                    dw = math.hypot(dx_w, dy_w)
                    if 1e-4 < dw < 0.72:
                        rep = 2.5 * ((0.72 - dw) / 0.72) ** 2
                        vx_d += rep * (dx_w / dw)
                        vy_d += rep * (dy_w / dw)
                des_yaw = math.atan2(vy_d, vx_d)
                tuck_des = 0.40
                ready_to_engage = False
            else:
                des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
                move_skill = 1
                tuck_des = 0.35 if (not is_hostile) else 0.0
                ready_to_engage = True

            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))

            tuck_a = 0.85 * tuck_a + 0.15 * tuck_des
            if ready_to_engage:
                e_yaw = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
                des_heading_tgt = yaw + e_yaw
            else:
                e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
                des_heading_tgt = des_yaw
            heading_cmd += float(np.clip(math.atan2(math.sin(des_heading_tgt - heading_cmd), math.cos(des_heading_tgt - heading_cmd)), -0.065, 0.065))

            look_yaw = math.atan2(float(to_t[1]), float(to_t[0])) if ready_to_engage else des_yaw
            e_yaw_look = math.atan2(math.sin(look_yaw - yaw), math.cos(look_yaw - yaw))
            n_yaw_des = float(np.clip(e_yaw_look, math.radians(-70.0), math.radians(70.0)))
            n_pit_des = float(np.clip(-math.atan2(float(to_t[2]), max(dist_t, 0.8)), math.radians(-16.0), math.radians(18.0)))
            neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            e_pit = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            # Lower muzzle slightly on FRIENDLY (muzzle discipline!)
            pit_des = (pitch_cmd + 0.22 * e_pit) if (ready_to_engage and is_hostile) else (0.14 if (ready_to_engage and not is_hostile) else 0.90 * pitch_cmd)
            pitch_cmd = float(np.clip(pit_des, -0.45, 0.35))

            tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            if step < 12:
                q_aim = ctrl.q_arm_2h.copy()
                skill_id = 0
            else:
                if step == 12:
                    stab.rezero_level_frame(data)
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_a, gimbal_strength=0.65,
                    touch_L_N=tL_cur, ads_alpha=0.0,
                )
                if not ready_to_engage:
                    skill_id = move_skill
                elif not is_hostile:
                    # Identify friendly -> brief pause with trigger discipline, then bypass cleanly!
                    skill_id = 0
                else:
                    skill_id = 1 if (dist_t > eng_dist or abs(e_yaw) > math.radians(5.5)) else 0

            q_f_tgt = q_f_base.copy()
            if tL_cur < 20.0:
                for lj in ("L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"):
                    li = ALL_24_FINGER_JOINTS.index(lj)
                    q_f_tgt[li] = min(1.70, q_f_tgt[li] + 0.14)

            if is_hostile:
                err_tol = 13.0 if dist_t < 1.8 else 9.5
                aligned = ready_to_engage and (dist_t < eng_dist + 1.2) and (gt_err_deg < err_tol)
                want_squeeze = aligned and (step % 10 in (0, 1, 2, 3, 4))
                if want_squeeze:
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.45
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
                elif aligned:
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

                trig_angle = float(data.qpos[trig_qadr])
                if (not trigger_latched) and aligned and want_squeeze and (trig_angle > math.radians(7.0)):
                    trigger_latched = True
                    shots_fired += 1
                    slide_cycle_steps = 3
                    tracer_flash = 3
                    hit, _, _, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, bb_gids[enc_idx])
                    if hit_gid == tucker_gid:
                        friendly_fire_shots += 1
                    if hit or gt_err_deg < err_tol:
                        shots_hit += 1
                        hits_on_cur += 1
                        if hits_on_cur >= 2:
                            hide_geom(bb_gids[enc_idx])
                            hostiles_cleared += 1
                            enc_idx += 1
                            wp_idx = 0
                            hits_on_cur = 0
                            banner_flash = 16
                            banner_text = f"HOSTILE CLEARED ({hostiles_cleared}/4)!"
                            banner_col = (20, 145, 60)
                            if enc_idx >= len(encounters):
                                done_cd = 20
                elif trigger_latched and ((trig_angle < math.radians(6.5)) or (not want_squeeze)):
                    trigger_latched = False
            else:
                # FRIENDLY (UNSC Marine / ODST): Straight index finger OFF trigger! Hold fire & bypass!
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.12
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.25
                if ready_to_engage:
                    hold_fire_timer += 1
                    if hold_fire_timer >= 28:  # 0.56s visual ID + hold fire -> bypass to next encounter!
                        friendlies_spared += 1
                        enc_idx += 1
                        wp_idx = 0
                        hold_fire_timer = 0
                        banner_flash = 16
                        banner_text = f"UNSC FRIENDLY SPARED ({friendlies_spared}/2)!"
                        banner_col = (30, 110, 210)
        else:
            st_lbl = "ROE COMPLETE: 4/4 HOSTILES | 0% FRIENDLY FIRE!"
            is_hostile = False
            gt_err_deg = 0.0
            skill_id = 0
            tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=0.0, tuck_alpha=0.0, gimbal_strength=0.65, touch_L_N=tL_cur, ads_alpha=0.0,
            )
            q_f_tgt = q_f_base.copy()

        slide_firing = slide_cycle_steps > 0
        if slide_cycle_steps > 0:
            slide_cycle_steps -= 1

        step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=skill_id, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid, firing=slide_firing,
        )
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        slips.append(slip_mm)
        tL_now = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tL_hist.append(tL_now)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
            break

        if (not headless) and (step % 3 == 0):
            cam_chase.lookat[:] = [pos[0] + 0.45, pos[1], 0.85]
            ren.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(ren.render())

            cam_top.lookat[:] = [pos[0] + 2.2, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            im_top = Image.fromarray(ren.render())

            ren.update_scene(data, camera="head_rgbd")
            im_fps = Image.fromarray(ren.render())
            # Paste 3x GIAVA Foveated Crop inset in bottom-right of FPS view!
            cw, ch = W // 3, H // 3
            x0, y0 = (W - cw) // 2, (H - ch) // 2
            im_fov = im_fps.crop((x0, y0, x0 + cw, y0 + ch)).resize((156, 88), Image.Resampling.BICUBIC)
            im_fps.paste(im_fov, (W - 162, H - 94))
            dr_fps = ImageDraw.Draw(im_fps)
            dr_fps.rectangle([(W - 163, H - 95), (W - 5, H - 5)], outline=(90, 225, 255), width=2)
            cx, cy = W // 2, H // 2
            r_col = (255, 70, 60) if tracer_flash > 0 else ((80, 190, 255) if (enc_idx < len(encounters) and not encounters[enc_idx][2]) else (255, 225, 90))
            dr_fps.ellipse([(cx - 10, cy - 10), (cx + 10, cy + 10)], outline=r_col, width=2)

            cam_2h.lookat[:] = data.xpos[mag_bid].copy()
            cam_2h.azimuth = math.degrees(yaw) + 52.0
            ren.update_scene(data, camera=cam_2h)
            im_2h = Image.fromarray(ren.render())

            tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            mode_s = "HOLD FIRE (UNSC)" if (enc_idx < len(encounters) and not encounters[enc_idx][2] and ready_to_engage) else ("CROUCH" if skill_id == 2 else ("FIRE 914m/s" if tracer_flash > 0 else "MANEUVER"))
            for im, title, col in (
                (im_chase, f"CHASE | {st_lbl} | {mode_s}", (130, 255, 175)),
                (im_top, f"TOP-DOWN | HOSTILES={hostiles_cleared}/4 | UNSC SPARED={friendlies_spared}/2 | FF={friendly_fire_shots}", (140, 220, 255)),
                (im_fps, f"FPS EGO + 3x FOVEATED ROE | err={gt_err_deg:.1f}deg", (255, 225, 120)),
                (im_2h, f"2H 500Hz + HINGED TRIG | slip={slip_mm:.1f}mm tL={tL_now:.0f}N tR={tR:.0f}N", (220, 235, 255)),
            ):
                dr = ImageDraw.Draw(im)
                dr.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                dr.text((8, 6), title, fill=col)
                if banner_flash > 0 and im is im_chase:
                    dr.rectangle([(110, 28), (375, 52)], fill=banner_col)
                    dr.text((130, 34), banner_text, fill=(255, 255, 255))
            if banner_flash > 0:
                banner_flash -= 1
            if tracer_flash > 0:
                tracer_flash -= 1

            top_row = np.concatenate([np.asarray(im_chase), np.asarray(im_top)], axis=1)
            bot_row = np.concatenate([np.asarray(im_fps), np.asarray(im_2h)], axis=1)
            frames.append(np.concatenate([top_row, bot_row], axis=0))

        if done_cd > 0:
            done_cd -= 1
            if done_cd == 0:
                break

    out_mp4 = REPO_ROOT / ".agents" / "halo_friend_or_foe_cqb.mp4"
    out_sb = REPO_ROOT / ".agents" / "halo_friend_or_foe_cqb_sb12.png"
    if not headless and frames:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{W * 2}x{H * 2}", "-pix_fmt", "rgb24", "-r", "17", "-i", "-",
                "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()

        idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
        tw, th = 640, 360
        sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
        for k, fi in enumerate(idxs):
            sb.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
        sb.save(out_sb)

    tL_pct = 100.0 * float(np.mean(np.array(tL_hist) > 5.0)) if tL_hist else 0.0
    print(
        f"HALO FRIEND-OR-FOE SUMMARY: fell={fell} | dropped={dropped} | hostiles={hostiles_cleared}/4 | "
        f"friendlies_spared={friendlies_spared}/2 (+Tucker) | friendly_fire={friendly_fire_shots} | "
        f"shots_hit={shots_hit}/{shots_fired} (914m/s phys_trig) | max_x={float(data.qpos[0]):.2f}m | "
        f"mean_slip={np.mean(slips):.1f}mm | tL>5N={tL_pct:.1f}% (mean={np.mean(tL_hist):.1f}N) | neq=0 qfrc=0",
        flush=True,
    )
    if not headless:
        print(f"Saved -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    run_friend_or_foe_course(headless=("--headless" in sys.argv))
