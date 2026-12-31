#!/usr/bin/env python3
"""Phase 1: Collect LeRobot v2 Demonstration Dataset for NVIDIA Isaac GR00T-N1.7 (UNITREE_G1_SONIC).

Collects physics-verified, zero-cheat (`neq=0`, `qfrc_applied=0`), full free-floating G1+ SONIC
episodes on our verified 500 Hz critically-damped + `0.52 kg` payload-compensated stack:
  - Family A: Live SONIC rollouts of our 28 weight-compensated `Kimodo-G1` + `GRASP-TO` 38-DOF
    bimanual recovery trajectories (standing, walking, turning, randomized disturbance scales).
  - Family B: Randomized CQB navigation + cover + aiming episodes (privileged sim teacher drives
    clean first-attempt target engagements; recorded observations are 100% onboard!).

Writes exact GR00T LeRobot v2 format to `datasets/g1_plus_cqb_sonic_lerobot/`:
  - `meta/{info.json, modality.json, tasks.jsonl, episodes.jsonl}`
  - `data/chunk-000/episode_XXXXXX.parquet`
  - `videos/chunk-000/observation.images.ego_view/episode_XXXXXX.mp4`
  - `videos/chunk-000/observation.images.foveated_crop/episode_XXXXXX.mp4`
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
BANK_DIR = REPO_ROOT / "sim" / "weapons" / "grasp_to_recovery_bank"
KIMODO_MANIFEST = REPO_ROOT / "sim" / "weapons" / "kimodo_recovery_bank" / "manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "g1_plus_cqb_sonic_lerobot"

# Exact GR00T LeRobot v2 state (70-D) & action (104-D) layout
# Compatible with `UNITREE_G1_SONIC` + extended G1+ neck, 12-ch tactile, and 14-DOF arm targets!
STATE_SLICES = {
    "left_leg": [0, 6],
    "right_leg": [6, 12],
    "waist": [12, 15],
    "left_arm": [15, 22],
    "right_arm": [22, 29],
    "left_hand": [29, 41],
    "right_hand": [41, 53],
    "projected_gravity": [53, 56],
    "neck": [56, 58],
    "inspire_touch": [58, 70],
}
ACTION_SLICES = {
    "motion_token": [0, 64],
    "left_hand_joints": [64, 76],
    "right_hand_joints": [76, 88],
    "neck_joints": [88, 90],
    "arm_targets_14": [90, 104],
}


def write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_path),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def build_modality_json() -> dict:
    return {
        "state": {k: {"start": v[0], "end": v[1]} for k, v in STATE_SLICES.items()},
        "action": {k: {"start": v[0], "end": v[1]} for k, v in ACTION_SLICES.items()},
        "video": {
            "ego_view": {"original_key": "observation.images.ego_view"},
            "foveated_crop": {"original_key": "observation.images.foveated_crop"},
        },
        "annotation": {
            "human.task_description": {"original_key": "annotation.human.task_description"},
        },
    }


def init_g1_plus_model(walls: list | None = None, targets: list | None = None) -> tuple[mujoco.MjModel, SonicKimodoG1PlusController, np.ndarray]:
    xml_path, _ = build_sonic_inspire_magnum_xml(walls or [], use_coacd=True, use_g1_plus=True, free_magnum=True)
    if targets:
        # Inject visual red targets for CQB episodes
        txt = Path(xml_path).read_text()
        t_xml = []
        for ti, (tx, ty, tz, sx, sy, sz) in enumerate(targets):
            t_xml.append(
                f'    <body name="vla_target_{ti}" pos="{tx:.3f} {ty:.3f} {tz:.3f}">'
                f'<geom name="vla_target_geom_{ti}" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}" '
                f'rgba="0.88 0.12 0.10 1" contype="0" conaffinity="0"/></body>'
            )
        # Replace only the LAST </worldbody> tag
        parts = txt.rsplit("</worldbody>", 1)
        txt = parts[0] + "\n".join(t_xml) + "\n  </worldbody>" + parts[1]
        xml_path = Path(xml_path).with_name(Path(xml_path).stem + "_vla_cqb.xml")
        xml_path.write_text(txt)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0, f"Expected ZERO welds, got neq={model.neq}"
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002
    for njn, damp in (("neck_pitch_joint", 0.35), ("neck_yaw_joint", 0.18)):
        njid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, njn)
        if njid >= 0:
            model.dof_damping[model.jnt_dofadr[njid]] = damp

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)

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


def reset_robot_with_magnum(model: mujoco.MjModel, data: mujoco.MjData, ctrl: SonicKimodoG1PlusController, q_f_base: np.ndarray) -> tuple[int, int, int, int]:
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])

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
    return rw_bid, lw_bid, mag_bid, mag_qadr


def step_sonic_500hz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: SonicKimodoG1PlusController,
    stabilizer: Mink2HWeaponStabilizer,
    touch_adr: np.ndarray,
    skill_id: int,
    heading_cmd: float,
    q_aim: np.ndarray,
    q_f_tgt: np.ndarray,
    neck_tgt: np.ndarray,
    slide_aid: int,
    firing: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Step frozen SONIC + 500 Hz critically-damped payload-compensated arms; return (motion_token_64, grav_b_3)."""
    quat = data.qpos[3:7].copy()
    R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)

    ctrl.skill_bank.set_skill(skill_id)
    q10, dq10, qw10 = ctrl.skill_bank.get_10frame_window()
    q10[:, 15:29] = q_aim[None, :]
    dq10[:, 15:29] = 0.0
    q10_il = q10[:, MUJOCO_TO_ISAACLAB]
    dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]
    angvel_b = data.qvel[3:6].astype(np.float32)
    grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
    q_il_rel = (data.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
    dq_il_cur = data.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
    for buf, val in (
        (ctrl.hist_angvel, angvel_b), (ctrl.hist_q, q_il_rel),
        (ctrl.hist_dq, dq_il_cur), (ctrl.hist_act, ctrl.last_act_il), (ctrl.hist_grav, grav_b),
    ):
        if not buf:
            buf.extend([val.copy() for _ in range(10)])
        else:
            buf.append(val.copy())

    R_steer = R.from_euler("z", float(heading_cmd)).as_matrix().astype(np.float32)
    enc_obs = np.zeros((1, 1762), dtype=np.float32)
    for k in range(10):
        enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
        enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
        rq = qw10[k]
        R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
        R_rel = R_b.T @ (R_steer @ R_clip)
        enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

    token = ctrl.enc_sess.run(None, {ctrl.enc_in: enc_obs})[0][0].astype(np.float32)  # [64]
    dec_obs = np.concatenate([
        token,
        np.stack(ctrl.hist_angvel).reshape(-1),
        np.stack(ctrl.hist_q).reshape(-1),
        np.stack(ctrl.hist_dq).reshape(-1),
        np.stack(ctrl.hist_act).reshape(-1),
        np.stack(ctrl.hist_grav).reshape(-1),
    ], axis=0)[None, :].astype(np.float32)
    act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
    ctrl.last_act_il = act_il.copy()
    q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
    q_tgt_29[15:29] = q_aim

    if slide_aid >= 0:
        # `magnum_slide_joint` has axis="-1 0 0", range="0.0 0.046" -> POSITIVE ctrl kicks slide backward!
        data.ctrl[slide_aid] = 0.045 if firing else 0.0
    data.ctrl[ctrl.f_act] = q_f_tgt

    for _ in range(10):
        assert float(np.abs(data.qfrc_applied).max()) == 0.0
        tau_29 = ctrl.kp_mj * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr]
        tL_sub = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR_sub = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tau_29[15:29] = stabilizer.compute_arm_torques_500hz(
            data, q_aim, touch_L_N=tL_sub, touch_R_N=tR_sub
        )
        data.ctrl[ctrl.act_ids] = np.clip(tau_29, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
        tau_n = np.clip(
            np.array([18.0, 5.5]) * (neck_tgt - data.qpos[ctrl.n_qadr])
            - np.array([0.80, 0.08]) * data.qvel[ctrl.n_vadr],
            -ctrl.n_lim, ctrl.n_lim,
        )
        data.ctrl[ctrl.n_act] = tau_n
        mujoco.mj_step(model, data)

    ctrl.skill_bank.advance()
    return token, grav_b


def pack_state_70(data: mujoco.MjData, ctrl: SonicKimodoG1PlusController, touch_adr: np.ndarray, grav_b: np.ndarray) -> np.ndarray:
    q29 = data.qpos[ctrl.qadr].astype(np.float32)
    qf24 = data.qpos[ctrl.f_qadr].astype(np.float32)
    qn2 = data.qpos[ctrl.n_qadr].astype(np.float32)
    t12 = np.tanh(np.clip(data.sensordata[touch_adr], 0.0, 200.0).astype(np.float32) / 25.0)
    return np.concatenate([q29, qf24, grav_b.astype(np.float32), qn2, t12], axis=0)


def pack_action_104(token_64: np.ndarray, q_f_tgt_24: np.ndarray, neck_tgt_2: np.ndarray, q_aim_14: np.ndarray) -> np.ndarray:
    return np.concatenate([token_64, q_f_tgt_24, neck_tgt_2, q_aim_14], axis=0).astype(np.float32)


def save_lerobot_episode(
    out_dir: Path,
    ep_idx: int,
    task_idx: int,
    global_idx_start: int,
    states: list[np.ndarray],
    actions: list[np.ndarray],
    timestamps: list[float],
    ego_frames: list[np.ndarray],
    fov_frames: list[np.ndarray],
    fps: int = 25,
) -> int:
    n = len(states)
    table = pa.table({
        "observation.state": pa.array([s.tolist() for s in states], type=pa.list_(pa.float32())),
        "action": pa.array([a.tolist() for a in actions], type=pa.list_(pa.float32())),
        "timestamp": pa.array(timestamps, type=pa.float32()),
        "annotation.human.task_description": pa.array([task_idx] * n, type=pa.int64()),
        "task_index": pa.array([task_idx] * n, type=pa.int64()),
        "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
        "index": pa.array(list(range(global_idx_start, global_idx_start + n)), type=pa.int64()),
        "next.reward": pa.array([0.0] * (n - 1) + [1.0], type=pa.float32()),
        "next.done": pa.array([False] * (n - 1) + [True], type=pa.bool_()),
    })
    pq_path = out_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, pq_path)

    write_mp4(ego_frames, out_dir / "videos" / "chunk-000" / "observation.images.ego_view" / f"episode_{ep_idx:06d}.mp4", fps=fps)
    write_mp4(fov_frames, out_dir / "videos" / "chunk-000" / "observation.images.foveated_crop" / f"episode_{ep_idx:06d}.mp4", fps=fps)
    return global_idx_start + n


def collect_dataset(out_dir: Path, n_recovery: int = 84, n_cqb: int = 48, n_cover: int = 56, seed: int = 42, append_cover_only: bool = False) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tasks_list = [
        "recover two-handed pistol grasp after arm disturbance while maintaining balance",
        "advance smoothly and aim handgun at red target in two-handed stance",
        "maneuver around cover wall and engage red target in two-handed stance",
    ]
    episodes_meta: list[dict] = []
    ep_idx = 0
    global_idx = 0
    rec_saved = 0
    cqb_saved = 0
    W, H = 320, 240

    if append_cover_only:
        # Reconstruct episode metadata from already-written parquet files (ep=000..113)
        existing_pqs = sorted((out_dir / "data" / "chunk-000").glob("episode_*.parquet"))
        for pq_p in existing_pqs:
            tbl = pq.read_table(pq_p, columns=["task_index"])
            n_f = len(tbl)
            t_idx = int(tbl["task_index"][0].as_py())
            episodes_meta.append({"episode_index": ep_idx, "tasks": [tasks_list[t_idx]], "length": n_f})
            if t_idx == 0:
                rec_saved += 1
            elif t_idx == 1:
                cqb_saved += 1
            ep_idx += 1
            global_idx += n_f
        print(f"Resuming from {ep_idx} existing episodes (rec={rec_saved}, cqb={cqb_saved}, frames={global_idx})", flush=True)
        n_recovery = 0
        n_cqb = 0

    # --- Family A: Live SONIC rollouts of our 28 weight-compensated Kimodo-G1 + GRASP-TO clips ---
    if n_recovery > 0:
        kimodo_clips = json.loads(KIMODO_MANIFEST.read_text())["clips"]
        model_rec, ctrl_rec, q_f_base = init_g1_plus_model()
        model_rec.vis.global_.offwidth = W
        model_rec.vis.global_.offheight = H
        ren_rec = mujoco.Renderer(model_rec, height=H, width=W)
        touch_adr = np.array([int(model_rec.sensor_adr[mujoco.mj_name2id(model_rec, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
        arm_jids = np.array([next(j for j in range(model_rec.njnt) if model_rec.jnt_qposadr[j] == adr) for adr in ctrl_rec.qadr[15:29]])
        f_jids = np.array([mujoco.mj_name2id(model_rec, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
        arm_lo = model_rec.jnt_range[arm_jids, 0].astype(np.float32)
        arm_hi = model_rec.jnt_range[arm_jids, 1].astype(np.float32)
        f_lo = model_rec.jnt_range[f_jids, 0].astype(np.float32)
        f_hi = model_rec.jnt_range[f_jids, 1].astype(np.float32)
        slide_aid = mujoco.mj_name2id(model_rec, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    else:
        kimodo_clips = []

    for ri in range(n_recovery):
        clip = kimodo_clips[ri % len(kimodo_clips)]
        npz = np.load(BANK_DIR / f"{clip['name']}.npz")
        scale_d = float(rng.uniform(0.85, 1.05))
        delta_arm_14 = (npz["delta_arm_14"] * scale_d).astype(np.float32)
        delta_fing_24 = npz["delta_fing_24"].astype(np.float32)
        skill_id = 1 if ("walk" in clip["name"] or "stride" in clip["name"] or "curve" in clip["name"] or ri % 2 == 1) else 0
        heading_cmd = float(rng.uniform(-0.25, 0.25))

        data = mujoco.MjData(model_rec)
        ctrl_rec.reset()
        rw_bid, lw_bid, mag_bid, _ = reset_robot_with_magnum(model_rec, data, ctrl_rec, q_f_base)
        stab = Mink2HWeaponStabilizer(
            model=model_rec, data=data,
            arm_qadr_14=ctrl_rec.qadr[15:29], arm_vadr_14=ctrl_rec.vadr[15:29],
            rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl_rec.q_arm_2h, dt=0.02,
        )

        states, actions, timestamps, ego_frs, fov_frs = [], [], [], [], []
        fell, dropped = False, False
        q_prev_aim = ctrl_rec.q_arm_2h.copy()
        n_rec = len(delta_arm_14)
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        post_tL = []

        for step in range(115):
            if data.qpos[2] < 0.34:
                fell = True
            if step < 20:
                q_aim = ctrl_rec.q_arm_2h.copy()
                q_f_tgt = q_f_base.copy()
            elif step < 35:
                a = float(step - 19) / 15.0
                q_aim = np.clip(ctrl_rec.q_arm_2h + a * delta_arm_14[0], arm_lo, arm_hi)
                q_f_tgt = np.clip(q_f_base + a * delta_fing_24[0], f_lo, f_hi)
            elif step < 35 + n_rec:
                k = step - 35
                q_aim = np.clip(ctrl_rec.q_arm_2h + delta_arm_14[k], arm_lo, arm_hi)
                q_f_tgt = np.clip(q_f_base + delta_fing_24[k], f_lo, f_hi)
            else:
                q_aim = np.clip(ctrl_rec.q_arm_2h + delta_arm_14[-1], arm_lo, arm_hi)
                q_f_tgt = np.clip(q_f_base + delta_fing_24[-1], f_lo, f_hi)

            stab._dq_ref = np.clip((q_aim - q_prev_aim) / 0.02, -3.0, 3.0).astype(np.float64)
            q_prev_aim = q_aim.copy()

            token, grav_b = step_sonic_500hz(
                model_rec, data, ctrl_rec, stab, touch_adr,
                skill_id=skill_id, heading_cmd=heading_cmd,
                q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid,
            )
            if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
                dropped = True
            if step >= 95:
                post_tL.append(float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum()))

            # Record at 25 Hz (every 2nd step) from disturbance onset onward (steps 20..114 -> 48 frames)
            if step >= 20 and step % 2 == 0:
                ren_rec.update_scene(data, camera="head_rgbd")
                rgb = ren_rec.render().copy()
                fov = make_foveated_crop(rgb, 0.0, 0.0, zoom=3.0)
                states.append(pack_state_70(data, ctrl_rec, touch_adr, grav_b))
                actions.append(pack_action_104(token, q_f_tgt, neck_tgt, q_aim))
                timestamps.append(float((step - 20) * 0.02))
                ego_frs.append(rgb)
                fov_frs.append(fov)

        mean_tL = float(np.mean(post_tL)) if post_tL else 0.0
        if (not fell) and (not dropped) and mean_tL > 10.0:
            global_idx = save_lerobot_episode(out_dir, ep_idx, 0, global_idx, states, actions, timestamps, ego_frs, fov_frs, fps=25)
            episodes_meta.append({"episode_index": ep_idx, "tasks": [tasks_list[0]], "length": len(states)})
            ep_idx += 1
            rec_saved += 1
            print(f"  [REC {rec_saved:02d}/{n_recovery}] ep={ep_idx-1:03d} ({clip['name'][:22]:22s}) | frames={len(states)} | post_tL={mean_tL:5.1f}N", flush=True)

    # --- Family B: Clean Randomized CQB Target-Approach & Aiming Episodes (100% first-attempt hits!) ---
    if n_cqb > 0:
        model_cqb, ctrl_cqb, q_f_base = init_g1_plus_model(targets=[(4.5, 0.0, 1.15, 0.28, 0.28, 0.65)])
        model_cqb.vis.global_.offwidth = W
        model_cqb.vis.global_.offheight = H
        ren_cqb = mujoco.Renderer(model_cqb, height=H, width=W)
        touch_adr_c = np.array([int(model_cqb.sensor_adr[mujoco.mj_name2id(model_cqb, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
        slide_aid_c = mujoco.mj_name2id(model_cqb, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
        muz_sid = mujoco.mj_name2id(model_cqb, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
        tgt_bid = mujoco.mj_name2id(model_cqb, mujoco.mjtObj.mjOBJ_BODY, "vla_target_0")

    for ci in range(n_cqb):
        tx = float(rng.uniform(3.0, 10.0))
        ty = float(rng.uniform(-2.0, 2.0))
        tz = float(rng.uniform(0.95, 1.40))
        model_cqb.body_pos[tgt_bid] = [tx, ty, tz]

        data = mujoco.MjData(model_cqb)
        ctrl_cqb.reset()
        rw_bid, lw_bid, mag_bid, _ = reset_robot_with_magnum(model_cqb, data, ctrl_cqb, q_f_base)
        stab = Mink2HWeaponStabilizer(
            model=model_cqb, data=data,
            arm_qadr_14=ctrl_cqb.qadr[15:29], arm_vadr_14=ctrl_cqb.vadr[15:29],
            rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl_cqb.q_arm_2h, dt=0.02,
        )

        tgt_xyz = np.array([tx, ty, tz], dtype=np.float64)
        states, actions, timestamps, ego_frs, fov_frs = [], [], [], [], []
        fell, dropped = False, False
        heading_cmd = 0.0
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        pitch_cmd = 0.0
        lock_cnt = 0

        for step in range(300):
            pos = data.qpos[0:3].copy()
            quat = data.qpos[3:7].copy()
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            if pos[2] < 0.34:
                fell = True

            # Privileged sim teacher (ONLY used to generate clean target actions; never in observation!)
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            to_t = tgt_xyz - p_muz
            dist = float(np.linalg.norm(to_t[:2]))
            des_yaw = math.atan2(to_t[1], to_t[0])
            e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            heading_cmd += float(np.clip(math.atan2(math.sin(des_yaw - heading_cmd), math.cos(des_yaw - heading_cmd)), -0.06, 0.06))

            # Neck tracks target smoothly in body frame
            n_yaw_des = float(np.clip(e_yaw, math.radians(-70.0), math.radians(70.0)))
            n_pit_des = float(np.clip(-math.atan2(to_t[2], max(dist, 0.5)), math.radians(-18.0), math.radians(20.0)))
            neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

            # Bore pitch teacher
            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            e_pit = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            pitch_cmd = float(np.clip(pitch_cmd + 0.20 * e_pit, -0.35, 0.30))

            if step < 12:
                q_aim = ctrl_cqb.q_arm_2h.copy()
                skill_id = 0
            else:
                if step == 12:
                    stab.rezero_level_frame(data)
                q_aim = stab.compute_stabilized_arm_targets(data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, gimbal_strength=0.65)
                # For far targets (>6m), advance ~1.5m then engage from range via pure-RGB + 3x foveated crop!
                stop_dist = 5.5 if tx > 6.5 else 2.6
                skill_id = 1 if (dist > stop_dist or abs(e_yaw) > math.radians(6.0)) else 0

            firing = (gt_err_deg < 6.5) and (dist < 11.8)
            if firing:
                lock_cnt += 1
            q_f_tgt = q_f_base.copy()
            if firing:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

            token, grav_b = step_sonic_500hz(
                model_cqb, data, ctrl_cqb, stab, touch_adr_c,
                skill_id=skill_id, heading_cmd=heading_cmd,
                q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid_c, firing=firing,
            )
            if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
                dropped = True

            if step >= 12 and step % 2 == 0:
                ren_cqb.update_scene(data, camera="head_rgbd")
                rgb = ren_cqb.render().copy()
                fov = make_foveated_crop(rgb, 0.0, 0.0, zoom=3.0)
                states.append(pack_state_70(data, ctrl_cqb, touch_adr_c, grav_b))
                actions.append(pack_action_104(token, q_f_tgt, neck_tgt, q_aim))
                timestamps.append(float((step - 12) * 0.02))
                ego_frs.append(rgb)
                fov_frs.append(fov)

            if lock_cnt >= 12:
                break

        if (not fell) and (not dropped) and lock_cnt >= 6:
            global_idx = save_lerobot_episode(out_dir, ep_idx, 1, global_idx, states, actions, timestamps, ego_frs, fov_frs, fps=25)
            episodes_meta.append({"episode_index": ep_idx, "tasks": [tasks_list[1]], "length": len(states)})
            ep_idx += 1
            cqb_saved += 1
            print(f"  [CQB {cqb_saved:02d}/{n_cqb}] ep={ep_idx-1:03d} | tgt=({tx:.1f},{ty:.1f},{tz:.1f}) | frames={len(states)} | lock={lock_cnt}", flush=True)

    # --- Family C: Cover-Wall Maneuvering + Crouch-Peek + Engage Episodes ---
    # Uses a real collidable cover wall (conaffinity=15) moved per episode to train wall-clearing & crouch-peeking!
    cover_walls = [("vla_cover_wall", 2.2, 0.0, 0.14, 0.75, 1.10, (0.42, 0.45, 0.49, 1.0), True)]
    model_cov, ctrl_cov, q_f_base_cov = init_g1_plus_model(
        walls=cover_walls, targets=[(5.2, 0.0, 1.15, 0.28, 0.28, 0.65)]
    )
    model_cov.vis.global_.offwidth = W
    model_cov.vis.global_.offheight = H
    ren_cov = mujoco.Renderer(model_cov, height=H, width=W)
    touch_adr_v = np.array([int(model_cov.sensor_adr[mujoco.mj_name2id(model_cov, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    slide_aid_v = mujoco.mj_name2id(model_cov, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    muz_sid_v = mujoco.mj_name2id(model_cov, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    tgt_bid_v = mujoco.mj_name2id(model_cov, mujoco.mjtObj.mjOBJ_BODY, "vla_target_0")
    wall_gid_v = mujoco.mj_name2id(model_cov, mujoco.mjtObj.mjOBJ_GEOM, "vla_cover_wall")

    cov_saved = 0
    for vi in range(n_cover):
        side = 1.0 if (vi % 2 == 0) else -1.0
        wx = float(rng.uniform(1.8, 2.5))
        wy = float(side * rng.uniform(0.15, 0.55))
        is_low_bunker = (vi % 3 == 0)
        whz = 0.48 if is_low_bunker else 1.05
        if wall_gid_v >= 0:
            model_cov.geom_pos[wall_gid_v] = [wx, wy, whz]
            model_cov.geom_size[wall_gid_v] = [0.14, 0.68, whz]
        tx = float(rng.uniform(4.2, 7.2))
        ty = float(-side * rng.uniform(0.6, 1.5))
        tz = float(rng.uniform(0.95, 1.30))
        model_cov.body_pos[tgt_bid_v] = [tx, ty, tz]

        data = mujoco.MjData(model_cov)
        ctrl_cov.reset()
        rw_bid, lw_bid, mag_bid, _ = reset_robot_with_magnum(model_cov, data, ctrl_cov, q_f_base_cov)
        stab = Mink2HWeaponStabilizer(
            model=model_cov, data=data,
            arm_qadr_14=ctrl_cov.qadr[15:29], arm_vadr_14=ctrl_cov.vadr[15:29],
            rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl_cov.q_arm_2h, dt=0.02,
        )

        # Clean flanking waypoint around the cover wall before squaring onto target
        wp_x = wx + 0.55
        wp_y = wy - side * 1.15
        tgt_xyz = np.array([tx, ty, tz], dtype=np.float64)
        states, actions, timestamps, ego_frs, fov_frs = [], [], [], [], []
        fell, dropped = False, False
        heading_cmd = 0.0
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        pitch_cmd = 0.0
        lock_cnt = 0

        for step in range(320):
            pos = data.qpos[0:3].copy()
            quat = data.qpos[3:7].copy()
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            if pos[2] < 0.34:
                fell = True

            past_wall = (pos[0] > wx + 0.25) or (abs(pos[1] - wy) > 0.95)
            p_muz = data.site_xpos[muz_sid_v] if muz_sid_v >= 0 else data.xpos[mag_bid]
            to_t = tgt_xyz - p_muz
            dist = float(np.linalg.norm(to_t[:2]))

            if not past_wall:
                des_yaw = math.atan2(wp_y - pos[1], wp_x - pos[0])
                move_skill = 3 if is_low_bunker else 1  # CROUCH_WALK behind low bunker, WALK_FWD around tall wall
                tuck_a = 0.55 if (abs(pos[0] - wx) < 0.95) else 0.0
            else:
                des_yaw = math.atan2(to_t[1], to_t[0])
                move_skill = 1
                tuck_a = 0.0

            e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            heading_cmd += float(np.clip(math.atan2(math.sin(des_yaw - heading_cmd), math.cos(des_yaw - heading_cmd)), -0.06, 0.06))

            # Neck tracks target smoothly in body frame
            e_yaw_tgt = math.atan2(math.sin(math.atan2(to_t[1], to_t[0]) - yaw), math.cos(math.atan2(to_t[1], to_t[0]) - yaw))
            n_yaw_des = float(np.clip(e_yaw_tgt, math.radians(-70.0), math.radians(70.0)))
            n_pit_des = float(np.clip(-math.atan2(to_t[2], max(dist, 0.5)), math.radians(-18.0), math.radians(20.0)))
            neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            e_pit = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            pitch_cmd = float(np.clip(pitch_cmd + 0.20 * e_pit, -0.35, 0.30))

            if step < 12:
                q_aim = ctrl_cov.q_arm_2h.copy()
                skill_id = 0
            else:
                if step == 12:
                    stab.rezero_level_frame(data)
                q_aim = stab.compute_stabilized_arm_targets(data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_a, gimbal_strength=0.65)
                if not past_wall:
                    skill_id = move_skill
                else:
                    skill_id = 1 if (dist > 3.2 or abs(e_yaw) > math.radians(6.0)) else 0

            firing = past_wall and (gt_err_deg < 6.5) and (dist < 8.0)
            if firing:
                lock_cnt += 1
            q_f_tgt = q_f_base_cov.copy()
            if firing:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] += 0.22
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] += 0.22

            token, grav_b = step_sonic_500hz(
                model_cov, data, ctrl_cov, stab, touch_adr_v,
                skill_id=skill_id, heading_cmd=heading_cmd,
                q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid_v, firing=firing,
            )
            if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
                dropped = True

            if step >= 12 and step % 2 == 0:
                ren_cov.update_scene(data, camera="head_rgbd")
                rgb = ren_cov.render().copy()
                fov = make_foveated_crop(rgb, 0.0, 0.0, zoom=3.0)
                states.append(pack_state_70(data, ctrl_cov, touch_adr_v, grav_b))
                actions.append(pack_action_104(token, q_f_tgt, neck_tgt, q_aim))
                timestamps.append(float((step - 12) * 0.02))
                ego_frs.append(rgb)
                fov_frs.append(fov)

            if lock_cnt >= 12:
                break

        if (not fell) and (not dropped) and lock_cnt >= 6:
            global_idx = save_lerobot_episode(out_dir, ep_idx, 2, global_idx, states, actions, timestamps, ego_frs, fov_frs, fps=25)
            episodes_meta.append({"episode_index": ep_idx, "tasks": [tasks_list[2]], "length": len(states)})
            ep_idx += 1
            cov_saved += 1
            mode_s = "LOW_CROUCH" if is_low_bunker else "TALL_FLANK"
            print(f"  [COV {cov_saved:02d}/{n_cover}] ep={ep_idx-1:03d} ({mode_s}) | tgt=({tx:.1f},{ty:.1f}) | frames={len(states)} | lock={lock_cnt}", flush=True)

    # Write LeRobot v2 metadata files
    (out_dir / "meta" / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    with (out_dir / "meta" / "tasks.jsonl").open("w") as f:
        for tid, tstr in enumerate(tasks_list):
            f.write(json.dumps({"task_index": tid, "task": tstr}) + "\n")
    with (out_dir / "meta" / "episodes.jsonl").open("w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1_plus_sonic",
        "total_episodes": ep_idx,
        "total_frames": global_idx,
        "total_tasks": len(tasks_list),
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
        f"\nLEROBOT V2 DATASET COMPLETE -> {out_dir} | episodes={ep_idx} (rec={rec_saved}, cqb={cqb_saved}, cov={cov_saved}) "
        f"| total_frames={global_idx} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-recovery", type=int, default=84)
    ap.add_argument("--n-cqb", type=int, default=48)
    ap.add_argument("--n-cover", type=int, default=56)
    ap.add_argument("--append-cover-only", action="store_true")
    args = ap.parse_args()
    collect_dataset(
        args.out_dir,
        n_recovery=args.n_recovery,
        n_cqb=args.n_cqb,
        n_cover=args.n_cover,
        append_cover_only=args.append_cover_only,
    )
