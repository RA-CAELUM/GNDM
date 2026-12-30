#!/usr/bin/env python3
"""Option 2 (Local $0): Research-Level 4-Archetype Visually-Randomized CQB Course Generator.

Generates diverse multi-wall, multi-target sequential LeRobot v2 episodes across 4 distinct
course archetypes (mirrored + geometry-jittered + wall-color/lighting randomized + paraphrased
unified mission prompts):
  0. SLALOM_3WALL:        Staggered tall -> waist -> corner -> far 9-12m target (4 targets)
  1. L_CORRIDOR:          Long corridor wall -> 90 deg blind corner flank -> 2 targets + far target (3 targets)
  2. CROUCH_BUNKER_LANE:  Low waist-height bunker crouch-walk -> peek/flank -> tall cover -> far target (3 targets)
  3. BARRICADE_LONG_RGB:  Angled dual barricades -> 3 staggered mid/far pure-RGB targets (6-12m, 3 targets)

All episodes run on the full free-floating G1+ SONIC + 500 Hz critically-damped `0.52 kg`
payload-compensated stack (`neq=0`, `qfrc_applied=0`, zero cheats).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.vla.collect_full_course_vla_dataset import build_course_model
from sim.vla.collect_g1_sonic_lerobot_dataset import (
    build_modality_json,
    pack_action_104,
    pack_state_70,
    save_lerobot_episode,
    step_sonic_500hz,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "datasets" / "g1_plus_multi_archetype_lerobot"

PARAPHRASES = [
    "maneuver through the obstacle course, clear all cover walls, engage every red target in two-handed stance, and maintain firm two-handed grip",
    "advance around all cover barriers, track and engage each red target with both hands on the handgun while keeping balance",
    "navigate the indoor course, flank around obstacles, aim steadily at every red target in a two-handed stance",
    "move through the multi-wall lane, clear each red target sequentially with two-handed grip retention",
]

WALL_PALETTES = [
    (0.28, 0.34, 0.42, 1.0),  # steel slate
    (0.50, 0.37, 0.24, 1.0),  # tan sandbag
    (0.32, 0.36, 0.30, 1.0),  # olive concrete
    (0.42, 0.44, 0.46, 1.0),  # light concrete
    (0.36, 0.26, 0.24, 1.0),  # dark brick
    (0.24, 0.32, 0.38, 1.0),  # tactical blue-gray
]


def sample_archetype(arch_id: int, mirror: float, rng: np.random.Generator):
    """Return (arch_name, wall_specs[(x,y,hx,hy,hz)], targets_xyz, stage_wps, engage_dists)."""
    if arch_id == 0:  # SLALOM_3WALL (4 targets)
        w1x = 2.00 + float(rng.uniform(-0.20, 0.20))
        w1y = mirror * (0.60 + float(rng.uniform(-0.15, 0.15)))
        w2x = 4.35 + float(rng.uniform(-0.25, 0.25))
        w2y = mirror * (-0.55 + float(rng.uniform(-0.15, 0.15)))
        w3x = 6.75 + float(rng.uniform(-0.25, 0.25))
        w3y = mirror * (-0.55 + float(rng.uniform(-0.15, 0.15)))
        walls = [(w1x, w1y, 0.14, 0.65, 0.925), (w2x, w2y, 0.14, 0.68, 0.45), (w3x, w3y, 0.14, 0.68, 0.925)]
        targets = [
            np.array([3.35 + float(rng.uniform(-0.2, 0.2)), mirror * (-0.35 + float(rng.uniform(-0.2, 0.2))), 1.05]),
            np.array([5.80 + float(rng.uniform(-0.2, 0.2)), mirror * (-0.40 + float(rng.uniform(-0.2, 0.2))), 1.05]),
            np.array([8.15 + float(rng.uniform(-0.2, 0.2)), mirror * ( 0.45 + float(rng.uniform(-0.2, 0.2))), 1.05]),
            np.array([15.0 + float(rng.uniform(-0.8, 0.8)), mirror * ( 0.25 + float(rng.uniform(-0.4, 0.4))), 1.15]),
        ]
        wps = [
            [(w1x - 0.55, -mirror * 0.72, 1), (w1x + 0.45, -mirror * 0.65, 1)],
            [(w2x - 0.85,  mirror * 0.88, 1), (w2x + 0.55,  mirror * 0.70, 1)],
            [(w3x - 0.75,  mirror * 0.88, 1), (w3x + 0.35,  mirror * 0.75, 1)],
            [(w3x + 0.85,  mirror * 0.55, 1)],
        ]
        return "SLALOM_3WALL", walls, targets, wps, [3.2, 3.2, 3.2, 10.5]

    if arch_id == 1:  # L_CORRIDOR (3 targets: straight hallway -> wide lateral swing -> corner -> far)
        w1x = 2.40 + float(rng.uniform(-0.20, 0.20))
        w1y = mirror * (0.20 + float(rng.uniform(-0.15, 0.15)))
        w2x = 4.90 + float(rng.uniform(-0.20, 0.20))
        w2y = mirror * (1.25 + float(rng.uniform(-0.15, 0.15)))
        w3x = 4.90 + float(rng.uniform(-0.20, 0.20))
        w3y = mirror * (-1.35 + float(rng.uniform(-0.15, 0.15)))
        walls = [(w1x, w1y, 0.14, 0.75, 0.95), (w2x, w2y, 0.14, 0.60, 0.95), (w3x, w3y, 0.14, 0.60, 0.95)]
        targets = [
            np.array([4.00 + float(rng.uniform(-0.2, 0.2)), -mirror * (1.05 + float(rng.uniform(-0.15, 0.15))), 1.05]),
            np.array([6.60 + float(rng.uniform(-0.2, 0.2)),  mirror * (0.15 + float(rng.uniform(-0.25, 0.25))), 1.10]),
            np.array([13.2 + float(rng.uniform(-0.8, 0.8)), -mirror * (0.25 + float(rng.uniform(-0.35, 0.35))), 1.20]),
        ]
        wps = [
            [(w1x - 0.60, -mirror * 1.15, 1), (w1x + 0.55, -mirror * 1.05, 1)],
            [(w2x - 0.65,  0.0, 1),           (w2x + 0.35,  0.0, 1)],
            [(w2x + 1.00,  0.0, 1)],
        ]
        return "L_CORRIDOR", walls, targets, wps, [3.2, 3.4, 9.5]

    if arch_id == 2:  # CROUCH_BUNKER_LANE (3 targets: low bunker crouch-walk -> flank -> tall cover)
        w1x = 2.10 + float(rng.uniform(-0.20, 0.20))
        w1y = mirror * (-0.35 + float(rng.uniform(-0.15, 0.15)))
        w2x = 4.60 + float(rng.uniform(-0.20, 0.20))
        w2y = mirror * (0.55 + float(rng.uniform(-0.15, 0.15)))
        w3x = 12.0  # tucked away out of lane
        w3y = 5.0
        walls = [(w1x, w1y, 0.14, 0.70, 0.44), (w2x, w2y, 0.14, 0.68, 0.92), (w3x, w3y, 0.14, 0.50, 0.90)]
        targets = [
            np.array([3.65 + float(rng.uniform(-0.2, 0.2)), mirror * (0.50 + float(rng.uniform(-0.2, 0.2))), 1.05]),
            np.array([6.25 + float(rng.uniform(-0.2, 0.2)), -mirror * (0.55 + float(rng.uniform(-0.2, 0.2))), 1.10]),
            np.array([12.8 + float(rng.uniform(-0.8, 0.8)), mirror * (0.15 + float(rng.uniform(-0.3, 0.3))), 1.20]),
        ]
        wps = [
            [(w1x - 0.55,  mirror * 0.75, 2), (w1x + 0.45,  mirror * 0.70, 1)],  # skill 2 = CROUCH_WALK behind low bunker!
            [(w2x - 0.70, -mirror * 0.78, 1), (w2x + 0.45, -mirror * 0.70, 1)],
            [(w2x + 1.10, -mirror * 0.30, 1)],
        ]
        return "CROUCH_BUNKER", walls, targets, wps, [3.2, 3.4, 9.5]

    # arch_id == 3: BARRICADE_LONG_RGB (3 staggered mid/far pure-RGB targets up to 13m)
    w1x = 2.60 + float(rng.uniform(-0.25, 0.25))
    w1y = mirror * (1.15 + float(rng.uniform(-0.15, 0.15)))
    w2x = 5.20 + float(rng.uniform(-0.25, 0.25))
    w2y = -mirror * (1.15 + float(rng.uniform(-0.15, 0.15)))
    walls = [(w1x, w1y, 0.14, 0.55, 0.55), (w2x, w2y, 0.14, 0.55, 0.90), (14.0, 5.0, 0.14, 0.50, 0.90)]
    targets = [
        np.array([5.80 + float(rng.uniform(-0.4, 0.4)), -mirror * (0.75 + float(rng.uniform(-0.20, 0.20))), float(rng.uniform(0.95, 1.30))]),
        np.array([9.20 + float(rng.uniform(-0.5, 0.5)),  mirror * (0.85 + float(rng.uniform(-0.20, 0.20))), float(rng.uniform(1.00, 1.35))]),
        np.array([13.2 + float(rng.uniform(-0.6, 0.6)), -mirror * (0.35 + float(rng.uniform(-0.30, 0.30))), float(rng.uniform(1.05, 1.35))]),
    ]
    wps = [
        [(1.50, -mirror * 0.25, 1)],
        [(3.60,  mirror * 0.25, 1)],
        [(5.50,  0.0, 1)],
    ]
    return "LONG_RGB_LANE", walls, targets, wps, [6.5, 7.5, 9.8]


def collect_multi_archetype(out_dir: Path, n_episodes: int = 32, seed: int = 501) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    model, ctrl, q_f_base = build_course_model()
    W, H = 320, 240
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])

    wall_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("wall_1_tall", "wall_2_waist", "wall_3_corner")]
    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(4)]

    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()

    episodes_meta: list[dict] = []
    ep_idx = 0
    global_idx = 0
    attempts = 0
    max_attempts = int(n_episodes * 1.6) + 4

    while ep_idx < n_episodes and attempts < max_attempts:
        arch_id = attempts % 4
        mirror = 1.0 if ((attempts // 4) % 2 == 0) else -1.0
        attempts += 1

        arch_name, wall_specs, targets_xyz, stage_wps, engage_dists = sample_archetype(arch_id, mirror, rng)
        n_tgts = len(targets_xyz)
        prompt_idx = int(rng.integers(0, len(PARAPHRASES)))

        # Apply wall positions, sizes, AND randomized wall colors (visual domain randomization!)
        wall_boxes = []
        for wi_g, (wx, wy, whx, why, whz) in enumerate(wall_specs):
            model.geom_pos[wall_gids[wi_g]] = [wx, wy, whz]
            model.geom_size[wall_gids[wi_g]] = [whx, why, whz]
            col = list(WALL_PALETTES[int(rng.integers(0, len(WALL_PALETTES)))])
            col[0] = float(np.clip(col[0] + rng.uniform(-0.06, 0.06), 0.12, 0.75))
            col[1] = float(np.clip(col[1] + rng.uniform(-0.06, 0.06), 0.12, 0.75))
            col[2] = float(np.clip(col[2] + rng.uniform(-0.06, 0.06), 0.12, 0.75))
            model.geom_rgba[wall_gids[wi_g]] = col
            if wx < 10.0:
                wall_boxes.append((wx, wy, whx, why))

        # Randomize target width slightly (0.19-0.26m)
        for i in range(4):
            if i < n_tgts:
                model.geom_pos[tgt_gids[i], 0] = targets_xyz[i][0]
                model.geom_pos[tgt_gids[i], 1] = targets_xyz[i][1]
                tw = float(rng.uniform(0.19, 0.26))
                model.geom_size[tgt_gids[i]] = [tw, tw, 0.70]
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
        data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
        qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
        data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
        mujoco.mj_forward(model, data)

        stab = Mink2HWeaponStabilizer(
            model=model, data=data,
            arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
            rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
        )

        states, actions, timestamps, ego_frs, fov_frs = [], [], [], [], []
        fell, dropped = False, False
        tgt_idx = 0
        wp_idx = 0
        lock_cnt = 0
        heading_cmd = 0.0
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        pitch_cmd = 0.0
        tuck_a = 0.0

        for step in range(1350):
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

            token, grav_b = step_sonic_500hz(
                model, data, ctrl, stab, touch_adr,
                skill_id=skill_id, heading_cmd=heading_cmd,
                q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid, firing=firing,
            )
            if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
                dropped = True
                break

            if step >= 12 and step % 2 == 0:
                ren.update_scene(data, camera="head_rgbd")
                rgb = ren.render().copy()
                fov = make_foveated_crop(rgb, 0.0, 0.0, zoom=3.0)
                states.append(pack_state_70(data, ctrl, touch_adr, grav_b))
                actions.append(pack_action_104(token, q_f_tgt, neck_tgt, q_aim))
                timestamps.append(float((step - 12) * 0.02))
                ego_frs.append(rgb)
                fov_frs.append(fov)

            if lock_cnt >= 4 or (ready_to_engage and (not is_far) and dist_t < 1.55 and gt_err_deg < 12.0):
                tgt_idx += 1
                wp_idx = 0
                lock_cnt = 0
                if tgt_idx >= n_tgts:
                    break
                set_active_target(tgt_idx)

        if (not fell) and (not dropped) and tgt_idx == n_tgts:
            global_idx = save_lerobot_episode(out_dir, ep_idx, prompt_idx, global_idx, states, actions, timestamps, ego_frs, fov_frs, fps=25)
            episodes_meta.append({"episode_index": ep_idx, "tasks": [PARAPHRASES[prompt_idx]], "length": len(states)})
            ep_idx += 1
            print(
                f"  [{arch_name:13s} {ep_idx:02d}/{n_episodes}] mirror={mirror:+.0f} | "
                f"cleared={tgt_idx}/{n_tgts} | max_x={float(data.qpos[0]):.2f}m | frames={len(states)}",
                flush=True,
            )
        else:
            print(
                f"  [SKIP {arch_name:13s}] fell={fell} drop={dropped} cleared={tgt_idx}/{n_tgts} x={float(data.qpos[0]):.2f}m",
                flush=True,
            )

    (out_dir / "meta" / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    with (out_dir / "meta" / "tasks.jsonl").open("w") as f:
        for pid, pstr in enumerate(PARAPHRASES):
            f.write(json.dumps({"task_index": pid, "task": pstr}) + "\n")
    with (out_dir / "meta" / "episodes.jsonl").open("w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1_plus_sonic",
        "total_episodes": ep_idx,
        "total_frames": global_idx,
        "total_tasks": len(PARAPHRASES),
        "total_videos": ep_idx * 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 25,
        "splits": {"train": f"0:{ep_idx}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [70]},
            "action": {"dtype": "float32", "shape": [104]},
            "observation.images.ego_view": {"dtype": "video", "shape": [H, W, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
            "observation.images.foveated_crop": {"dtype": "video", "shape": [H, W, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
        },
    }
    (out_dir / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(f"\nMULTI-ARCHETYPE COMPLETE -> {out_dir} | episodes={ep_idx}/{n_episodes} | frames={global_idx} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-episodes", type=int, default=32)
    ap.add_argument("--seed", type=int, default=501)
    args = ap.parse_args()
    collect_multi_archetype(args.out_dir, n_episodes=args.n_episodes, seed=args.seed)
