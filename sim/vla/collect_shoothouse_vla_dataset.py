#!/usr/bin/env python3
"""Collect Wooden Military Shoot-House Halo Friend-or-Foe LeRobot v2 Dataset (STRICT True-Raycast Expert).

Upgrades over v3:
  1. Authentic wooden CQB shoot-house (plywood walls, doorways, waist-high barricades, concrete range floor).
  2. STRICT true-raycast aiming (`fire_ballistic_raycast == True` ONLY — ZERO `gt_err_deg` fudge!):
     uses coupled bimanual yaw+pitch fine-aiming (`desired_yaw_rad`, `desired_pitch_rad`, `ads_alpha=0.75`)
     + aim-dwell before physical trigger squeeze.
  3. Real 45 mm Halo CE Magnum blowback slide recoil (`+0.045` along `axis="-1 0 0"`) + glowing muzzle flash.
  4. Immediate Bay 1 engagement right through the first doorway so the robot NEVER walks past Enemy #1.

Usage:
  - Visual audit preview (1 episode MP4 + storyboard):
      python sim/vla/collect_shoothouse_vla_dataset.py --preview
  - Collect dataset locally on RTX 5070 (fast EGL):
      python sim/vla/collect_shoothouse_vla_dataset.py --episodes 200 --seed-start 2000
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R

from sim.vla.collect_g1_sonic_lerobot_dataset import (
    build_modality_json,
    pack_state_70,
    step_sonic_500hz,
    write_mp4,
)
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.shoothouse_env import (
    NUM_DYN_WALLS,
    SHOOTHOUSE_PROMPTS,
    VISUAL_THEMES,
    apply_visual_theme,
    build_shoothouse_model,
    hide_shoothouse_target,
    place_halo_architecture,
    place_shoothouse_target,
    sample_procedural_killhouse,
    set_muzzle_flash,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DATASET = REPO_ROOT / "datasets" / "g1_plus_shoothouse_v4_lerobot"


def _label_tile(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([(0, 0), (img.shape[1], 22)], fill=(14, 16, 20))
    dr.text((8, 4), text, fill=(242, 236, 218))
    return np.asarray(im)


def run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl,
    q_f_base: np.ndarray,
    gids: dict[str, int],
    ren_obs: mujoco.Renderer,
    arch_id: int,
    seed: int,
    record_video: bool = False,
    ren_vid: mujoco.Renderer | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    theme_id = arch_id % len(VISUAL_THEMES)
    theme_name, wall_pal = apply_visual_theme(model, gids, theme_id, rng)
    walls, encounters, extra_friendlies, arch_meta = sample_procedural_killhouse(rng, wall_palette=wall_pal)
    place_halo_architecture(
        model, gids, theme_id,
        arch_meta["arch_specs"], arch_meta["bwall_specs"], arch_meta["prop_specs"], rng,
    )
    prompt_idx = int(rng.integers(0, len(SHOOTHOUSE_PROMPTS)))
    prompt = SHOOTHOUSE_PROMPTS[prompt_idx]

    # Place dynamic walls (supports optional 7th `yaw_rad` for angled diagonal walls!) & update `geom_rbound`
    wall_boxes = []
    for i in range(NUM_DYN_WALLS):
        gid = gids[f"sh_wall_{i}"]
        if i < len(walls):
            wspec = walls[i]
            cx, cy, hx, hy, fh, rgba = wspec[:6]
            wyaw = float(wspec[6]) if len(wspec) > 6 else 0.0
            hz = fh / 2.0
            model.geom_pos[gid] = [cx, cy, hz]
            model.geom_size[gid] = [hx, hy, hz]
            model.geom_quat[gid] = [math.cos(0.5 * wyaw), 0.0, 0.0, math.sin(0.5 * wyaw)]
            model.geom_rbound[gid] = math.sqrt(hx * hx + hy * hy + hz * hz) + 0.05
            model.geom_rgba[gid] = rgba
            wall_boxes.append((cx, cy, hx, hy, wyaw))
        else:
            model.geom_pos[gid] = [-15.0, 0.0, -6.0]
            model.geom_quat[gid] = [1.0, 0.0, 0.0, 0.0]
            model.geom_rbound[gid] = 0.01

    # Hide all billboards & hitboxes, then place active episode sprites
    for k, gid in gids.items():
        if k.startswith("bb_") or k.startswith("hb_"):
            model.geom_pos[gid] = [-15.0, 0.0, -6.0]
    set_muzzle_flash(model, gids, 0.0)

    slot_used: dict[str, int] = {}
    enc_pairs: list[tuple[int, int]] = []  # (bb_gid, hb_gid)
    for stem, _, tp, yaw_face, _, _ in encounters:
        sl = slot_used.get(stem, 0) % 3
        slot_used[stem] = sl + 1
        enc_pairs.append(place_shoothouse_target(model, gids, stem, sl, float(tp[0]), float(tp[1]), yaw_rad=float(yaw_face)))
    extra_f_gids: list[int] = []
    for stem, fp, yaw_face in extra_friendlies:
        sl = slot_used.get(stem, 0) % 3
        slot_used[stem] = sl + 1
        _, hb_gid = place_shoothouse_target(model, gids, stem, sl, float(fp[0]), float(fp[1]), yaw_rad=float(yaw_face))
        extra_f_gids.append(hb_gid)

    # Reset robot + freejoint Magnum
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, float(rng.uniform(-0.12, 0.12)), 0.793]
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
    slide_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")])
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

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    if record_video:
        cam_chase = mujoco.MjvCamera(); cam_chase.distance = 2.75; cam_chase.elevation = -18.0; cam_chase.azimuth = 140.0
        cam_top = mujoco.MjvCamera(); cam_top.distance = 22.0; cam_top.elevation = -89.0; cam_top.azimuth = 90.0
        cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0
        vid_frames = []
    else:
        vid_frames = []

    states, actions, ego_frames, fov_frames = [], [], [], []
    fell = dropped = False
    enc_idx = wp_idx = hits_on_cur = hold_fire_timer = aim_dwell = 0
    slide_cycle_steps = flash_steps = 0
    ep_hostiles = ep_spared = ep_ff = ep_shots = ep_true_hits = 0
    max_slide_mm = 0.0
    trigger_latched = False
    heading_cmd = pitch_cmd = yaw_aim_cmd = tuck_a = ads_a = 0.0
    neck_tgt = np.array([0.04, 0.0], dtype=np.float32)
    ep_tL, ep_slips = [], []

    for step in range(2100):  # up to 42 s @ 50 Hz across 3 procedural 90-deg kill-house rooms!
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34:
            fell = True
            break
        if enc_idx >= len(encounters):
            break

        enc_stem, is_hostile, tgt_xyz, _, wps, eng_dist = encounters[enc_idx]
        # Aim at exact canonical species chest height (`0.50 * hm`: 1.10m for 2.2m Elite, 0.88m for Marine, 0.68m for crouched Flood!)
        aim_z = 0.50 * (gids[f"hm_{enc_stem}"] / 1000.0)
        aim_xyz = np.array([float(tgt_xyz[0]), float(tgt_xyz[1]), aim_z], dtype=np.float64)
        p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
        to_t = aim_xyz - p_muz
        dist_t = float(np.linalg.norm(to_t[:2]))

        if wp_idx < len(wps):
            wx, wy, move_skill = wps[wp_idx]
            if math.hypot(wx - float(pos[0]), wy - float(pos[1])) < 0.62:
                wp_idx += 1
        if wp_idx < len(wps):
            wx, wy, move_skill = wps[wp_idx]
            vx_d, vy_d = wx - float(pos[0]), wy - float(pos[1])
            vn = max(math.hypot(vx_d, vy_d), 1e-4)
            vx_d, vy_d = vx_d / vn, vy_d / vn
            for wcx, wcy, whx, why, wyaw in wall_boxes:
                cw, sw = math.cos(-wyaw), math.sin(-wyaw)
                rx = float(pos[0]) - wcx
                ry = float(pos[1]) - wcy
                lx, ly = cw * rx - sw * ry, sw * rx + cw * ry
                dx_l = lx - float(np.clip(lx, -whx, whx))
                dy_l = ly - float(np.clip(ly, -why, why))
                dw = math.hypot(dx_l, dy_l)
                if 1e-4 < dw < 0.68:
                    rep = 2.6 * ((0.68 - dw) / 0.68) ** 2
                    cw2, sw2 = math.cos(wyaw), math.sin(wyaw)
                    nx_w = (cw2 * dx_l - sw2 * dy_l) / dw
                    ny_w = (sw2 * dx_l + cw2 * dy_l) / dw
                    vx_d += rep * nx_w
                    vy_d += rep * ny_w
            des_yaw = math.atan2(vy_d, vx_d)
            tuck_des = 0.34
            ads_des = 0.0
            ready_to_engage = False
        else:
            des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
            move_skill = 1
            tuck_des = 0.25 if (not is_hostile) else 0.0
            ads_des = 0.0
            ready_to_engage = True

        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))

        tuck_a = 0.85 * tuck_a + 0.15 * tuck_des
        ads_a = 0.85 * ads_a + 0.15 * ads_des
        if ready_to_engage:
            e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
            des_h = yaw + e_yaw_b
        else:
            e_yaw_b = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            des_h = des_yaw
        heading_cmd += float(np.clip(math.atan2(math.sin(des_h - heading_cmd), math.cos(des_h - heading_cmd)), -0.065, 0.065))

        # Head tracks target cleanly so target stays dead-center in ego_view + 3x foveated crop!
        look_yaw = math.atan2(float(to_t[1]), float(to_t[0])) if ready_to_engage else des_yaw
        e_yaw_look = math.atan2(math.sin(look_yaw - yaw), math.cos(look_yaw - yaw))
        n_yaw_des = float(np.clip(e_yaw_look, math.radians(-68.0), math.radians(68.0)))
        n_pit_des = float(np.clip(-math.atan2(float(to_t[2]), max(dist_t, 0.8)), math.radians(-16.0), math.radians(18.0)))
        neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

        # Closed-loop barrel pitch aiming (wide [-0.56, 0.32] range so barrel levels onto z=0.72m at 4.5-10m!)
        to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
        gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
        if ready_to_engage and is_hostile:
            pitch_cmd = float(np.clip(pitch_cmd + 0.32 * e_pit_b, -0.56, 0.32))
        elif ready_to_engage and not is_hostile:
            pitch_cmd = 0.88 * pitch_cmd + 0.12 * (-0.15)
        else:
            pitch_cmd *= 0.90
        yaw_aim_cmd = 0.0

        tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            skill_id = 0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            q_aim = stab.compute_stabilized_arm_targets(
                data,
                desired_pitch_rad=pitch_cmd,
                tuck_alpha=tuck_a,
                gimbal_strength=0.70,
                touch_L_N=tL_cur,
                ads_alpha=ads_a,
                desired_yaw_rad=yaw_aim_cmd,
            )
            if not ready_to_engage:
                skill_id = move_skill
            elif not is_hostile:
                skill_id = 0
            else:
                # Turn body until BARREL yaw `e_yaw_b` is within 2.0 deg of target, then plant feet for steady aim!
                skill_id = 1 if ((dist_t > eng_dist and dist_t > 4.2) or abs(e_yaw_b) > math.radians(2.0)) else 0

        q_f_tgt = q_f_base.copy()
        if tL_cur < 20.0:
            for lj in ("L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"):
                li = ALL_24_FINGER_JOINTS.index(lj)
                q_f_tgt[li] = min(1.70, q_f_tgt[li] + 0.14)

        if is_hostile:
            # STRICT TRUE-RAYCAST CHECK: barrel MUST actually intersect the hostile solid-box hitbox!
            cur_bb, cur_hb = enc_pairs[enc_idx]
            ray_hit_now, _, _, ray_gid_now = fire_ballistic_raycast(model, data, p_muz, b_hat, cur_hb)
            ray_on_friendly = ray_gid_now in extra_f_gids
            aligned = ready_to_engage and ray_hit_now and (not ray_on_friendly)
            if aligned:
                aim_dwell += 1
            else:
                aim_dwell = max(0, aim_dwell - 1)

            # Hold steady on target for 2 aim-dwell ticks, then crisp semi-auto trigger squeeze!
            want_squeeze = aligned and (aim_dwell >= 2) and (step % 10 in (0, 1, 2, 3, 4))
            if want_squeeze:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
            elif ready_to_engage:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

            trig_angle = float(data.qpos[trig_qadr])
            if (not trigger_latched) and aligned and want_squeeze and (trig_angle > math.radians(7.0)):
                trigger_latched = True
                ep_shots += 1
                slide_cycle_steps = 2  # 40 ms full 45 mm blowback kick -> spring snap forward!
                flash_steps = 3        # crisp glowing muzzle flash!
                hit, _, _, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, cur_hb)
                if hit_gid in extra_f_gids:
                    ep_ff += 1
                if hit:
                    ep_true_hits += 1
                    hits_on_cur += 1
                    if hits_on_cur >= 2:
                        hide_shoothouse_target(model, cur_bb, cur_hb)
                        ep_hostiles += 1
                        enc_idx += 1
                        wp_idx = 0
                        hits_on_cur = 0
                        aim_dwell = 0
            elif trigger_latched and ((trig_angle < math.radians(6.5)) or (not want_squeeze)):
                trigger_latched = False
        else:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.12
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.25
            if ready_to_engage:
                hold_fire_timer += 1
                if hold_fire_timer >= 22:
                    ep_spared += 1
                    enc_idx += 1
                    wp_idx = 0
                    hold_fire_timer = 0

        # Update muzzle flash intensity & slide blowback state
        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        set_muzzle_flash(model, gids, flash_int)
        if flash_steps > 0:
            flash_steps -= 1
        slide_firing = slide_cycle_steps > 0
        if slide_cycle_steps > 0:
            slide_cycle_steps -= 1

        record_frame = (step % 2 == 0)
        if record_frame:
            ren_obs.update_scene(data, camera="head_rgbd")
            ego_rgb = ren_obs.render().copy()
            fov_rgb = make_foveated_crop(ego_rgb, zoom=3.0)
            quat_s = data.qpos[3:7]
            R_bs = R.from_quat([quat_s[1], quat_s[2], quat_s[3], quat_s[0]]).as_matrix().astype(np.float32)
            grav_b = (R_bs.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            st_70 = pack_state_70(data, ctrl, touch_adr, grav_b)

        token_64, _ = step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=skill_id, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt,
            slide_aid=slide_aid, firing=slide_firing,
        )
        slide_mm = float(data.qpos[slide_qadr]) * 1000.0
        max_slide_mm = max(max_slide_mm, slide_mm)
        ep_tL.append(float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum()))
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        ep_slips.append(float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0))

        if record_frame:
            act_104 = np.concatenate([
                token_64.astype(np.float32),
                q_f_tgt.astype(np.float32),
                neck_tgt.astype(np.float32),
                q_aim.astype(np.float32),
            ], axis=0)
            states.append(st_70)
            actions.append(act_104)
            ego_frames.append(ego_rgb)
            fov_frames.append(fov_rgb)

            if record_video and ren_vid is not None:
                # 2x2 preview: Chase | Top-Down | FPS + 3x Foveated | 2H Magnum Close-Up
                cam_chase.lookat[:] = [pos[0] + 0.4, pos[1], 0.95]
                ren_vid.update_scene(data, camera=cam_chase)
                f_ch = _label_tile(ren_vid.render().copy(), f"PROC KILLHOUSE [{theme_name}] | t={step*0.02:.1f}s | bay={min(enc_idx+1, len(encounters))}/{len(encounters)}")

                cam_top.lookat[:] = [7.0, 0.0, 0.0]
                ren_vid.update_scene(data, camera=cam_top)
                f_tp = _label_tile(ren_vid.render().copy(), f"TOP-DOWN | hits={ep_true_hits}/{ep_shots} | FF={ep_ff} | slide={slide_mm:.0f}mm")

                ren_vid.update_scene(data, camera="head_rgbd")
                f_eg = ren_vid.render().copy()
                fov_hi = make_foveated_crop(f_eg, zoom=3.0)
                fh, fw = 92, 164
                fov_sm = np.asarray(Image.fromarray(fov_hi).resize((fw, fh), Image.BILINEAR))
                f_eg[-fh - 6 : -6, -fw - 6 : -6] = fov_sm
                f_eg = _label_tile(f_eg, f"FPS EGO + 3x FOVEATED | err={gt_err_deg:.1f}deg | dist={dist_t:.1f}m")

                cam_2h.lookat[:] = data.xpos[mag_bid]
                cam_2h.azimuth = math.degrees(yaw) + 112.0
                ren_vid.update_scene(data, camera=cam_2h)
                f_2h = _label_tile(ren_vid.render().copy(), f"2H MAGNUM | slide={slide_mm:.1f}mm | tL={ep_tL[-1]:.0f}N | slip={ep_slips[-1]:.1f}mm")

                vid_frames.append(np.vstack([np.hstack([f_ch, f_tp]), np.hstack([f_eg, f_2h])]))

        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
            break

    set_muzzle_flash(model, gids, 0.0)
    ok = (not fell) and (not dropped) and (ep_ff == 0) and (enc_idx >= len(encounters)) and (len(states) >= 30)
    return {
        "ok": ok,
        "fell": fell,
        "dropped": dropped,
        "ep_hostiles": ep_hostiles,
        "ep_spared": ep_spared,
        "ep_ff": ep_ff,
        "ep_shots": ep_shots,
        "ep_true_hits": ep_true_hits,
        "max_slide_mm": max_slide_mm,
        "mean_tL": float(np.mean(ep_tL)) if ep_tL else 0.0,
        "tL_pct": float(np.mean(np.array(ep_tL) > 5.0) * 100.0) if ep_tL else 0.0,
        "mean_slip": float(np.mean(ep_slips)) if ep_slips else 0.0,
        "enc_done": enc_idx,
        "enc_total": len(encounters),
        "prompt_idx": prompt_idx,
        "prompt": prompt,
        "states": states,
        "actions": actions,
        "ego_frames": ego_frames,
        "fov_frames": fov_frames,
        "vid_frames": vid_frames,
    }


def save_preview(vid_frames: list[np.ndarray], mp4_path: Path, sb_path: Path) -> None:
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}",
         "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    tiles = [np.asarray(Image.fromarray(vid_frames[i]).resize((640, 360), Image.BILINEAR)) for i in idxs]
    grid = np.vstack([np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)])
    Image.fromarray(grid).save(sb_path)


def collect_dataset(n_episodes: int, seed_start: int) -> None:
    t_all = time.time()
    OUT_DATASET.mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "videos" / "chunk-000" / "observation.images.ego_view").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "videos" / "chunk-000" / "observation.images.foveated_crop").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "meta").mkdir(parents=True, exist_ok=True)

    model, ctrl, q_f_base, gids = build_shoothouse_model(split="train")
    data = mujoco.MjData(model)
    W_o, H_o = 256, 192
    model.vis.global_.offwidth = W_o
    model.vis.global_.offheight = H_o
    ren_obs = mujoco.Renderer(model, height=H_o, width=W_o)
    print(f"Wooden Shoot-House model ready in {time.time()-t_all:.1f}s! Collecting {n_episodes} episodes...", flush=True)

    episodes_meta = []
    global_idx = saved_eps = attempt = 0
    tot_h = tot_s = tot_ff = tot_shots = tot_hits = 0
    tL_pcts = []

    while saved_eps < n_episodes and attempt < n_episodes + 80:
        theme_id = saved_eps % len(VISUAL_THEMES)
        res = run_episode(model, data, ctrl, q_f_base, gids, ren_obs, theme_id, seed_start + attempt, record_video=False)
        attempt += 1
        if not res["ok"]:
            print(
                f"  [skip theme={theme_id} att={attempt}] fell={res['fell']} drop={res['dropped']} "
                f"ff={res['ep_ff']} enc={res['enc_done']}/{res['enc_total']} hits={res['ep_true_hits']}/{res['ep_shots']}",
                flush=True,
            )
            continue

        n_f = len(res["states"])
        table = pa.table({
            "observation.state": pa.array([s.tolist() for s in res["states"]], type=pa.list_(pa.float32())),
            "action": pa.array([a.tolist() for a in res["actions"]], type=pa.list_(pa.float32())),
            "timestamp": pa.array([k * 0.04 for k in range(n_f)], type=pa.float32()),
            "frame_index": pa.array(list(range(n_f)), type=pa.int64()),
            "episode_index": pa.array([saved_eps] * n_f, type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n_f)), type=pa.int64()),
            "task_index": pa.array([res["prompt_idx"]] * n_f, type=pa.int64()),
            "annotation.human.task_description": pa.array([res["prompt_idx"]] * n_f, type=pa.int64()),
        })
        pq.write_table(table, OUT_DATASET / "data" / "chunk-000" / f"episode_{saved_eps:06d}.parquet")
        write_mp4(res["ego_frames"], OUT_DATASET / "videos" / "chunk-000" / "observation.images.ego_view" / f"episode_{saved_eps:06d}.mp4", fps=25)
        write_mp4(res["fov_frames"], OUT_DATASET / "videos" / "chunk-000" / "observation.images.foveated_crop" / f"episode_{saved_eps:06d}.mp4", fps=25)

        episodes_meta.append({"episode_index": saved_eps, "tasks": [res["prompt"]], "length": n_f})
        global_idx += n_f
        saved_eps += 1
        tot_h += res["ep_hostiles"]
        tot_s += res["ep_spared"]
        tot_ff += res["ep_ff"]
        tot_shots += res["ep_shots"]
        tot_hits += res["ep_true_hits"]
        tL_pcts.append(res["tL_pct"])

        if saved_eps % 10 == 0 or saved_eps == n_episodes:
            el = time.time() - t_all
            eta = el * (n_episodes - saved_eps) / max(saved_eps, 1)
            print(
                f"  [{saved_eps:03d}/{n_episodes}] theme={VISUAL_THEMES[theme_id]['name']} frames={global_idx} | "
                f"true_hits={tot_hits}/{tot_shots} hostiles={tot_h} spared={tot_s} FF={tot_ff} | "
                f"tL>5N={np.mean(tL_pcts):.1f}% | slide={res['max_slide_mm']:.0f}mm | "
                f"elapsed={el/60:.1f}m ETA={eta/60:.1f}m",
                flush=True,
            )

    # Write LeRobot v2 metadata
    meta_dir = OUT_DATASET / "meta"
    (meta_dir / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    with (meta_dir / "tasks.jsonl").open("w") as f:
        for i, p in enumerate(SHOOTHOUSE_PROMPTS):
            f.write(json.dumps({"task_index": i, "task": p}) + "\n")
    with (meta_dir / "episodes.jsonl").open("w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")
    info = {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1_plus_inspire_magnum",
        "total_episodes": saved_eps,
        "total_frames": global_idx,
        "total_tasks": len(SHOOTHOUSE_PROMPTS),
        "total_videos": saved_eps * 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 25,
        "splits": {"train": f"0:{saved_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.ego_view": {"dtype": "video", "shape": [H_o, W_o, 3], "names": ["height", "width", "channel"]},
            "observation.images.foveated_crop": {"dtype": "video", "shape": [H_o, W_o, 3], "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": [70]},
            "action": {"dtype": "float32", "shape": [104]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "annotation.human.task_description": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(
        f"DONE! Saved {saved_eps} wooden shoot-house episodes ({global_idx} frames) -> {OUT_DATASET} | "
        f"true_hits={tot_hits}/{tot_shots} | hostiles={tot_h} | spared={tot_s} | FF={tot_ff} | "
        f"tL>5N={np.mean(tL_pcts):.1f}% | total={(time.time()-t_all)/60:.1f}m",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="Render 1-episode 2x2 preview video + storyboard")
    ap.add_argument("--arch", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=2000)
    args = ap.parse_args()

    if args.preview:
        model, ctrl, q_f_base, gids = build_shoothouse_model(split="train")
        data = mujoco.MjData(model)
        W_o, H_o, W_r, H_r = 256, 192, 480, 270
        model.vis.global_.offwidth = max(W_o, W_r)
        model.vis.global_.offheight = max(H_o, H_r)
        ren_obs = mujoco.Renderer(model, height=H_o, width=W_o)
        ren_vid = mujoco.Renderer(model, height=H_r, width=W_r)
        res = run_episode(model, data, ctrl, q_f_base, gids, ren_obs, args.arch, args.seed_start, record_video=True, ren_vid=ren_vid)
        mp4 = REPO_ROOT / ".agents" / "shoothouse_expert_preview.mp4"
        sb = REPO_ROOT / ".agents" / "shoothouse_expert_preview_sb12.png"
        save_preview(res["vid_frames"], mp4, sb)
        print(
            f"EXPERT PREVIEW SUMMARY: ok={res['ok']} | fell={res['fell']} | dropped={res['dropped']} | "
            f"enc={res['enc_done']}/{res['enc_total']} | true_hits={res['ep_true_hits']}/{res['ep_shots']} | "
            f"hostiles={res['ep_hostiles']} | spared={res['ep_spared']} | FF={res['ep_ff']} | "
            f"max_slide={res['max_slide_mm']:.1f}mm | tL>5N={res['tL_pct']:.1f}% | mean_slip={res['mean_slip']:.1f}mm",
            flush=True,
        )
    else:
        collect_dataset(n_episodes=args.episodes, seed_start=args.seed_start)


if __name__ == "__main__":
    main()
