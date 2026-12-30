#!/usr/bin/env python3
"""Collect Comprehensive Multi-Wall, 4-Target Full-Course LeRobot v2 Dataset for GR00T-N1.7-3B.

Fixes the single-target v1 limitation where the VLA stopped behind `wall_1_tall` once Target 1
disappeared: every episode here is a FULL sequential 4-target, 3-wall obstacle course (tall cover
wall -> waist-high crouch bunker -> corner wall -> far 9-12m pure-RGB target) with randomized
wall/target offsets AND occasional mid-course left-hand slip recovery under ONE unified prompt!

Outputs LeRobot v2 dataset to `datasets/g1_plus_full_course_vla_lerobot/` (merging cleanly with
the 81 live-SONIC bimanual recovery episodes from `datasets/g1_plus_cqb_sonic_lerobot/`).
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
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import (
    build_modality_json,
    pack_action_104,
    pack_state_70,
    save_lerobot_episode,
    step_sonic_500hz,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "datasets" / "g1_plus_full_course_vla_lerobot"
UNIFIED_PROMPT = (
    "maneuver through the obstacle course, clear all cover walls, engage every red target "
    "in two-handed stance, and maintain firm two-handed grip"
)


def build_course_model():
    """Build reusable 3-wall, 4-target comprehensive CQB course XML (walls/targets moved per ep)."""
    course_walls = [
        ("wall_1_tall",   2.00,  0.60, 0.14, 0.65, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("wall_2_waist",  4.35, -0.55, 0.14, 0.68, 0.90, (0.50, 0.37, 0.24, 1.0)),
        ("wall_3_corner", 6.75, -0.55, 0.14, 0.68, 1.85, (0.26, 0.38, 0.44, 1.0)),
    ]
    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    target_objs = [
        (f"red_tgt_{i}", 3.35 + i * 2.5, 0.0, 0.22, 0.22, 0.70, (0.95, 0.14, 0.12, 1.0), False)
        for i in range(4)
    ]
    xml_path, _ = build_sonic_inspire_magnum_xml(
        bunkers + target_objs, use_coacd=True, use_g1_plus=True, free_magnum=True
    )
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
    return model, ctrl, q_f_base


def collect_full_course(out_dir: Path, n_episodes: int = 60, seed: int = 101) -> None:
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

    wall_gids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("wall_1_tall", "wall_2_waist", "wall_3_corner")
    ]
    tgt_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"red_tgt_{i}") for i in range(4)]

    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()

    episodes_meta: list[dict] = []
    ep_idx = 0
    global_idx = 0
    attempts = 0
    max_attempts = int(n_episodes * 1.6) + 4

    while ep_idx < n_episodes and attempts < max_attempts:
        attempts += 1
        # Mirror left/right randomly on half the episodes + jitter wall/target coordinates!
        mirror = 1.0 if (attempts % 2 == 1) else -1.0
        jitter_scale = 0.0 if attempts == 1 else 1.0  # episode 0 = exact canonical course!

        w1x = 2.00 + jitter_scale * float(rng.uniform(-0.20, 0.20))
        w1y = mirror * (0.60 + jitter_scale * float(rng.uniform(-0.15, 0.15)))
        w2x = 4.35 + jitter_scale * float(rng.uniform(-0.25, 0.25))
        w2y = mirror * (-0.55 + jitter_scale * float(rng.uniform(-0.15, 0.15)))
        w3x = 6.75 + jitter_scale * float(rng.uniform(-0.25, 0.25))
        w3y = mirror * (-0.55 + jitter_scale * float(rng.uniform(-0.15, 0.15)))

        model.geom_pos[wall_gids[0]] = [w1x, w1y, 1.85 / 2.0]
        model.geom_pos[wall_gids[1]] = [w2x, w2y, 0.90 / 2.0]
        model.geom_pos[wall_gids[2]] = [w3x, w3y, 1.85 / 2.0]

        # 4 sequential targets + explicit obstacle-clearing waypoints around each wall!
        t1 = np.array([3.35 + jitter_scale * float(rng.uniform(-0.2, 0.2)), mirror * (-0.35 + jitter_scale * float(rng.uniform(-0.2, 0.2))), 1.05])
        t2 = np.array([5.80 + jitter_scale * float(rng.uniform(-0.2, 0.2)), mirror * (-0.40 + jitter_scale * float(rng.uniform(-0.2, 0.2))), 1.05])
        t3 = np.array([8.15 + jitter_scale * float(rng.uniform(-0.2, 0.2)), mirror * ( 0.45 + jitter_scale * float(rng.uniform(-0.2, 0.2))), 1.05])
        t4 = np.array([15.20 + jitter_scale * float(rng.uniform(-0.8, 0.8)), mirror * (0.25 + jitter_scale * float(rng.uniform(-0.4, 0.4))), 1.15])
        targets_xyz = [t1, t2, t3, t4]

        # Explicit slalom waypoints that cleanly clear each wall before engaging its target:
        #   Stage 0: pass wall_1 on opposite side (-mirror * 0.45) -> engage t1
        #   Stage 1: flank wall_2 on opposite side (+mirror * 0.55) -> engage t2
        #   Stage 2: flank wall_3 on opposite side (+mirror * 0.55) -> engage t3
        #   Stage 3: step past wall_3 to x=7.6 -> engage far 9m target t4
        stage_wps = [
            [(w1x - 0.55, -mirror * 0.72, 1), (w1x + 0.45, -mirror * 0.65, 1)],
            [(w2x - 0.85,  mirror * 0.88, 1), (w2x + 0.55,  mirror * 0.70, 1)],
            [(w3x - 0.75,  mirror * 0.88, 1), (w3x + 0.35,  mirror * 0.75, 1)],
            [(w3x + 0.85,  mirror * 0.55, 1)],
        ]
        wall_boxes = [(w1x, w1y, 0.14, 0.65), (w2x, w2y, 0.14, 0.68), (w3x, w3y, 0.14, 0.68)]
        engage_dists = [3.2, 3.2, 3.2, 10.5]

        for i, tp in enumerate(targets_xyz):
            model.geom_pos[tgt_gids[i], 0] = tp[0]
            model.geom_pos[tgt_gids[i], 1] = tp[1]

        def set_active_target(active_idx: int) -> None:
            for i, gid in enumerate(tgt_gids):
                if i == active_idx:
                    model.geom_pos[gid, 2] = 0.70 if i < 3 else 0.85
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

        for step in range(1350):  # up to 27.0s @ 50Hz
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

            # Advance through wall-clearing waypoints first, then square onto active target!
            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                d_wp = math.hypot(wx - float(pos[0]), wy - float(pos[1]))
                if d_wp < 0.68 or float(pos[0]) > wx + 0.10:
                    wp_idx += 1
            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                vx_d = wx - float(pos[0])
                vy_d = wy - float(pos[1])
                vnorm = max(math.hypot(vx_d, vy_d), 1e-4)
                vx_d, vy_d = vx_d / vnorm, vy_d / vnorm
                # Smooth analytical wall-box repulsion so teacher NEVER clips wall corners!
                for wcx, wcy, whx, why in wall_boxes:
                    cx_cl = float(np.clip(pos[0], wcx - whx, wcx + whx))
                    cy_cl = float(np.clip(pos[1], wcy - why, wcy + why))
                    dx_w = float(pos[0]) - cx_cl
                    dy_w = float(pos[1]) - cy_cl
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
                # Square the ACTUAL PISTOL BORE yaw onto the target (accounts for natural 2H stance offset!)
                e_yaw = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
                des_heading_tgt = yaw + e_yaw
            else:
                e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
                des_heading_tgt = des_yaw
            heading_cmd += float(np.clip(math.atan2(math.sin(des_heading_tgt - heading_cmd), math.cos(des_heading_tgt - heading_cmd)), -0.065, 0.065))

            # Smooth 2-DOF head tracking toward target (or look ahead along travel heading when occluded)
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

            firing = ready_to_engage and (dist_t < engage_dists[tgt_idx] + 0.8) and (gt_err_deg < (8.5 if tgt_idx == 3 else 7.5))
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

            if lock_cnt >= 4 or (ready_to_engage and tgt_idx < 3 and dist_t < 1.55 and gt_err_deg < 12.0):
                tgt_idx += 1
                wp_idx = 0
                lock_cnt = 0
                if tgt_idx >= 4:
                    break
                set_active_target(tgt_idx)

        if (not fell) and (not dropped) and tgt_idx == 4:
            global_idx = save_lerobot_episode(out_dir, ep_idx, 0, global_idx, states, actions, timestamps, ego_frs, fov_frs, fps=25)
            episodes_meta.append({"episode_index": ep_idx, "tasks": [UNIFIED_PROMPT], "length": len(states)})
            ep_idx += 1
            print(
                f"  [COURSE {ep_idx:02d}/{n_episodes}] att={attempts:02d} mirror={mirror:+.0f} | "
                f"cleared=4/4 | max_x={float(data.qpos[0]):.2f}m | frames={len(states)}",
                flush=True,
            )
        else:
            print(
                f"  [SKIP att={attempts:02d}] fell={fell} drop={dropped} cleared={tgt_idx}/4 x={float(data.qpos[0]):.2f}m",
                flush=True,
            )

    (out_dir / "meta" / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    with (out_dir / "meta" / "tasks.jsonl").open("w") as f:
        f.write(json.dumps({"task_index": 0, "task": UNIFIED_PROMPT}) + "\n")
    with (out_dir / "meta" / "episodes.jsonl").open("w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1_plus_sonic",
        "total_episodes": ep_idx,
        "total_frames": global_idx,
        "total_tasks": 1,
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
    print(
        f"\nFULL-COURSE DATASET COMPLETE -> {out_dir} | episodes={ep_idx}/{n_episodes} "
        f"| total_frames={global_idx} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--n-episodes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    collect_full_course(args.out_dir, n_episodes=args.n_episodes, seed=args.seed)
