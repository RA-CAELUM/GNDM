#!/usr/bin/env python3
"""Render 2x2 HD Showcase of All 4 Visually-Randomized Multi-Archetype CQB Courses on Full G1+ SONIC Stack.

Films 1 full episode of each of our 4 course archetypes side-by-side in 2x2 HD (1280x720)
with a live `ego_view` PiP inset in each panel (full free-floating G1+ SONIC + 500 Hz
critically-damped `0.52 kg` payload-compensated arms, `neq=0`, `qfrc_applied=0`, zero GRU):
  - Top-Left:     SLALOM_3WALL (4 targets, tall -> waist -> corner -> far 15m)
  - Top-Right:    L_CORRIDOR (3 targets, hallway -> 90 deg blind corner flank -> far)
  - Bottom-Left:  CROUCH_BUNKER (3 targets, low bunker CROUCH_WALK -> flank -> tall cover)
  - Bottom-Right: LONG_RGB_LANE (3 staggered mid/far pure-RGB targets up to 13.2m)

Outputs:
  - `.agents/multi_archetype_4courses_showcase.mp4`
  - `.agents/multi_archetype_4courses_showcase_sb12.png`
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R

from sim.vla.collect_full_course_vla_dataset import build_course_model
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.vla.collect_multi_archetype_courses import WALL_PALETTES, sample_archetype
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def film_archetype(arch_id: int, model, ctrl, q_f_base, seed: int = 700) -> tuple[list[np.ndarray], dict]:
    rng = np.random.default_rng(seed + arch_id)
    mirror = 1.0 if arch_id % 2 == 0 else -1.0
    arch_name, wall_specs, targets_xyz, stage_wps, engage_dists = sample_archetype(arch_id, mirror, rng)
    n_tgts = len(targets_xyz)

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren_chase = mujoco.Renderer(model, height=H, width=W)
    ren_ego = mujoco.Renderer(model, height=120, width=160)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    wall_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("wall_1_tall", "wall_2_waist", "wall_3_corner")]
    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(4)]

    wall_boxes = []
    for wi_g, (wx, wy, whx, why, whz) in enumerate(wall_specs):
        model.geom_pos[wall_gids[wi_g]] = [wx, wy, whz]
        model.geom_size[wall_gids[wi_g]] = [whx, why, whz]
        model.geom_rgba[wall_gids[wi_g]] = WALL_PALETTES[(arch_id + wi_g) % len(WALL_PALETTES)]
        if wx < 10.0:
            wall_boxes.append((wx, wy, whx, why))

    for i in range(4):
        if i < n_tgts:
            model.geom_pos[tgt_gids[i], 0] = targets_xyz[i][0]
            model.geom_pos[tgt_gids[i], 1] = targets_xyz[i][1]
            model.geom_size[tgt_gids[i]] = [0.22, 0.22, 0.70]
        else:
            model.geom_pos[tgt_gids[i]] = [0.0, 0.0, -5.0]
            model.geom_rgba[tgt_gids[i], 3] = 0.0

    def set_active_target(active_idx: int) -> None:
        for i in range(n_tgts):
            gid = tgt_gids[i]
            if i == active_idx:
                model.geom_pos[gid, 2] = 0.72 if i < n_tgts - 1 else 0.85
                model.geom_rgba[gid, 3] = 1.0
            else:
                model.geom_pos[gid, 2] = -5.0
                model.geom_rgba[gid, 3] = 0.0

    set_active_target(0)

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

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.85
    cam_chase.elevation = -18.0
    cam_chase.azimuth = 142.0 if mirror > 0 else 218.0

    frames: list[np.ndarray] = []
    fell, dropped = False, False
    tgt_idx = 0
    wp_idx = 0
    lock_cnt = 0
    clear_flash = 0
    heading_cmd = 0.0
    neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
    pitch_cmd = 0.0
    tuck_a = 0.0
    slips = []

    for step in range(1100):
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34:
            fell = True
            break

        tgt_xyz = targets_xyz[tgt_idx]
        wps = stage_wps[tgt_idx]
        p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
        to_t = tgt_xyz - p_muz
        dist_t = float(np.linalg.norm(to_t[:2]))

        if wp_idx < len(wps):
            wx, wy, move_skill = wps[wp_idx]
            d_wp = math.hypot(wx - float(pos[0]), wy - float(pos[1]))
            if d_wp < 0.68 or float(pos[0]) > wx + 0.12:
                wp_idx += 1
        if wp_idx < len(wps):
            wx, wy, move_skill = wps[wp_idx]
            vx_d, vy_d = wx - float(pos[0]), wy - float(pos[1])
            vnorm = max(math.hypot(vx_d, vy_d), 1e-4)
            vx_d, vy_d = vx_d / vnorm, vy_d / vnorm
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
            tuck_des = 0.0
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
        pitch_cmd = float(np.clip(pitch_cmd + (0.20 * e_pit if ready_to_engage else -0.10 * pitch_cmd), -0.35, 0.30))

        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            skill_id = 0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            q_aim = stab.compute_stabilized_arm_targets(data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_a, gimbal_strength=0.65)
            if not ready_to_engage:
                skill_id = move_skill
            else:
                skill_id = 1 if (dist_t > engage_dists[tgt_idx] or abs(e_yaw) > math.radians(6.5)) else 0

        is_far = (tgt_idx == n_tgts - 1)
        firing = ready_to_engage and (dist_t < engage_dists[tgt_idx] + 0.9) and (gt_err_deg < (8.5 if is_far else 7.5))
        if firing:
            lock_cnt += 1
        q_f_tgt = q_f_base.copy()
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

        step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=skill_id, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid, firing=firing,
        )
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        slips.append(slip_mm)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
            break

        if step % 2 == 0:
            cam_chase.lookat[:] = [pos[0] + 0.45, pos[1], 0.85]
            ren_chase.update_scene(data, camera=cam_chase)
            im = Image.fromarray(ren_chase.render())
            ren_ego.update_scene(data, camera="head_rgbd")
            im_ego = Image.fromarray(ren_ego.render())
            im.paste(im_ego, (W - 168, H - 128))
            dr = ImageDraw.Draw(im)
            dr.rectangle([(W - 169, H - 129), (W - 8, H - 8)], outline=(255, 220, 120), width=2)
            dr.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
            tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
            mode_s = "CROUCH" if skill_id == 2 else ("FIRE" if firing else "ADVANCE")
            dr.text(
                (6, 6),
                f"{arch_name} | {tgt_idx}/{n_tgts} | {mode_s} | x={pos[0]:.1f}m | slip={slip_mm:.1f}mm | tL={tL:.0f}N",
                fill=(130, 255, 175),
            )
            if clear_flash > 0:
                dr.rectangle([(210, 30), (430, 54)], fill=(20, 145, 60))
                dr.text((235, 36), f"TARGET {tgt_idx}/{n_tgts} CLEARED!", fill=(255, 255, 255))
                clear_flash -= 1
            frames.append(np.asarray(im))

        if lock_cnt >= 4 or (ready_to_engage and (not is_far) and dist_t < 1.55 and gt_err_deg < 12.0):
            tgt_idx += 1
            wp_idx = 0
            lock_cnt = 0
            clear_flash = 12
            if tgt_idx >= n_tgts:
                # Hold 15 extra frames on final cleared banner
                for _ in range(15):
                    frames.append(frames[-1].copy())
                break
            set_active_target(tgt_idx)

    metrics = {
        "arch": arch_name,
        "cleared": f"{tgt_idx}/{n_tgts}",
        "fell": fell,
        "dropped": dropped,
        "max_x_m": round(float(data.qpos[0]), 2),
        "max_slip_mm": round(float(np.max(slips)), 1),
        "frames": len(frames),
    }
    print(f"[SHOWCASE {arch_name:13s}] {metrics}", flush=True)
    return frames, metrics


def main() -> None:
    model, ctrl, q_f_base = build_course_model()
    panels = []
    for aid in range(4):
        frs, _ = film_archetype(aid, model, ctrl, q_f_base, seed=700)
        panels.append(frs)

    max_len = max(len(p) for p in panels)
    for i in range(4):
        while len(panels[i]) < max_len:
            panels[i].append(panels[i][-1].copy())

    combined = []
    for t in range(max_len):
        top = np.concatenate([panels[0][t], panels[1][t]], axis=1)
        bot = np.concatenate([panels[2][t], panels[3][t]], axis=1)
        combined.append(np.concatenate([top, bot], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "multi_archetype_4courses_showcase.mp4"
    out_sb = REPO_ROOT / ".agents" / "multi_archetype_4courses_showcase_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in combined:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(combined) - 1, 12, dtype=int)
    tw, th = 640, 360
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved 4-archetype 2x2 HD showcase -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    main()
