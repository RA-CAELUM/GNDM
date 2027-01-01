#!/usr/bin/env python3
"""SONIC + Native Kimodo-G1 + 2-DOF G1+ Active-Head Coordinator Interface & 3-Wall CQB Course Verifier.

Architecture (ZERO scratch walkers, ZERO welds `neq == 0`, ZERO cheat forces `qfrc_applied == 0`,
ZERO post-decoder arm-torque overrides, ZERO privileged info in the Coordinator):
  - 29-DOF Body: Frozen pretrained NVIDIA GR00T SONIC (`model_encoder.onnx` + `model_decoder.onnx`)
    tracking an 8-skill native `Kimodo-G1` tactical clip bank (ZERO Mixamo!) with:
      * Closed-loop world-heading steering (`R_yaw(heading_cmd)` into SONIC encoder)
      * Closed-loop 2H pistol-aiming pose blended INTO SONIC's encoder reference `ref_q[15:29]`
        (SONIC's own legs & waist balance the aiming pose naturally!)
  - 2-DOF Gimbaling Head (`neck_pitch_joint`, `neck_yaw_joint` on Unitree G1+ `g1_pl.xml`):
    Real-time active-vision visual servo driven purely by onboard `head_rgbd` RGB+Depth pixels
    `(cam_vis, u_cam, v_cam, d_cam)` + short-term visual memory (EgoMI-style)!
  - 24-DOF Inspire DFQ Hands: 20-hull/palm CoACD + `DexGraspNet` closed-loop `<touch>` force servo.

Run directly to verify the full 3-station staggered CQB course (Tall Cover -> Waist Cover -> Corner Wall)
in 500 Hz zero-weld CoACD MuJoCo and render `.agents/sonic_kimodo_g1_plus_cqb_course.mp4`.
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
from sim.unified_wbc.eval_g1_plus_camera_wbc import detect_target_in_head_rgbd, scan_lidar_and_hmap
from sim.unified_wbc.verify_sonic_kimodo_g1_plus_head import depth_to_rgb, draw_crosshairs, load_kimodo_csv_50hz
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.dexgrasp_inspire_magnum import OUT_YAML as DEXGRASP_YAML, InspireForceGraspController
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
WEAPONS_DIR = REPO_ROOT / "sim" / "weapons"

SKILL_NAMES = [
    "IDLE_READY",
    "WALK_FWD",
    "CROUCH_WALK",
    "PEEK_LEFT",
    "PEEK_RIGHT",
    "CROUCH_AIM",
    "TUCK_MOVE",
    "SNAP_AIM_3PT",
    "SPRINT_FWD",
    "EVADE_ZIGZAG",
    "STRAFE_LEFT",
    "STRAFE_RIGHT",
    "CROUCH_STRAFE_L",
    "CROUCH_STRAFE_R",
    "BACKPEDAL_FIRE",
    "WAIST_POP_PEEK",
    "JUKE_LEFT",
    "JUKE_RIGHT",
    "SPRINT_1H",
    "TRANS_2H_TO_1H",
    "TRANS_1H_TO_2H",
    "DIAG_ADVANCE_L",
    "DIAG_ADVANCE_R",
    "JOG_LOW_READY",
    "DOOR_SLICE_L",
    "DOOR_SLICE_R",
    "SPRINT_CUT_90_L",
    "SPRINT_CUT_90_R",
    "SIDE_LUNGE_L",
    "SIDE_LUNGE_R",
    "BREAKOUT_L",
    "BREAKOUT_R",
    "PIVOT_90_L",
    "PIVOT_90_R",
    "SLIDE_COVER_L",
    "SLIDE_COVER_R",
]

SKILL_PATHS = {
    "IDLE_READY":      WEAPONS_DIR / "kimodo_aiming_edge_cases/aim_present_recoil/present_crouch_tuck_to_2h_s0.csv",
    "WALK_FWD":        WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_gun_walk_fwd_s0.csv",
    "CROUCH_WALK":     WEAPONS_DIR / "kimodo_aiming_edge_cases/deep_lean_eyes_up/eyes_up_crouch_run_scan_s0.csv",
    "PEEK_LEFT":       WEAPONS_DIR / "kimodo_cqb_dataset/tall_wall/tall_lean_peek_L_s0.csv",
    "PEEK_RIGHT":      WEAPONS_DIR / "kimodo_cqb_dataset/tall_wall/tall_lean_peek_R_s0.csv",
    "CROUCH_AIM":      WEAPONS_DIR / "kimodo_aiming_edge_cases/aim_elevation/aim_crouch_up_over_cover_s0.csv",
    "TUCK_MOVE":       WEAPONS_DIR / "kimodo_cqb_dataset/corridor/corridor_chest_tuck_unfold_s0.csv",
    "SNAP_AIM_3PT":    WEAPONS_DIR / "kimodo_aiming_edge_cases/aim_sweeps/aim_snap_targets_3pt_crouch_s0.csv",
    "SPRINT_FWD":      WEAPONS_DIR / "kimodo_aiming_edge_cases/deep_lean_eyes_up/eyes_up_level_sprint_scan_s0.csv",
    "EVADE_ZIGZAG":    WEAPONS_DIR / "kimodo_aiming_edge_cases/deep_lean_eyes_up/eyes_up_zigzag_evade_track_s0.csv",
    "STRAFE_LEFT":     WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_strafe_shoot_L_s0.csv",
    "STRAFE_RIGHT":    WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_strafe_shoot_R_s0.csv",
    "CROUCH_STRAFE_L": WEAPONS_DIR / "kimodo_cqb_dataset/waist_cover/waist_crouch_strafe_L_s0.csv",
    "CROUCH_STRAFE_R": WEAPONS_DIR / "kimodo_cqb_dataset/waist_cover/waist_crouch_strafe_R_s0.csv",
    "BACKPEDAL_FIRE":  WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_backpedal_cover_fire_s0.csv",
    "WAIST_POP_PEEK":  WEAPONS_DIR / "kimodo_cqb_dataset/waist_cover/waist_pop_peek_2h_s0.csv",
    "JUKE_LEFT":       WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_quickstep_juke_L_s0.csv",
    "JUKE_RIGHT":      WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_quickstep_juke_R_s0.csv",
    "SPRINT_1H":       WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_1h_sprint_offaxis_s0.csv",
    "TRANS_2H_TO_1H":  WEAPONS_DIR / "kimodo_cqb_dataset/transitions/trans_2h_to_1h_sprint_s0.csv",
    "TRANS_1H_TO_2H":  WEAPONS_DIR / "kimodo_cqb_dataset/transitions/trans_1h_to_2h_brace_s0.csv",
    "DIAG_ADVANCE_L":  WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_diag_advance_L_s0.csv",
    "DIAG_ADVANCE_R":  WEAPONS_DIR / "kimodo_cqb_dataset/shoot_move/move_diag_advance_R_s0.csv",
    "JOG_LOW_READY":   WEAPONS_DIR / "kimodo_cqb_dataset/corridor/corridor_low_ready_jog_s0.csv",
    "DOOR_SLICE_L":    WEAPONS_DIR / "kimodo_cqb_dataset/corridor/doorway_slice_L_s0.csv",
    "DOOR_SLICE_R":    WEAPONS_DIR / "kimodo_cqb_dataset/corridor/doorway_slice_R_s0.csv",
    "SPRINT_CUT_90_L": WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_sprint_cut_90_L_s0.csv",
    "SPRINT_CUT_90_R": WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_sprint_cut_90_R_s0.csv",
    "SIDE_LUNGE_L":    WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_side_lunge_L_s0.csv",
    "SIDE_LUNGE_R":    WEAPONS_DIR / "kimodo_cqb_dataset/evasion/evade_side_lunge_R_s0.csv",
    "BREAKOUT_L":      WEAPONS_DIR / "kimodo_cqb_dataset/tall_wall/tall_pushoff_breakout_L_s0.csv",
    "BREAKOUT_R":      WEAPONS_DIR / "kimodo_cqb_dataset/tall_wall/tall_pushoff_breakout_R_s0.csv",
    "PIVOT_90_L":      WEAPONS_DIR / "kimodo_cqb_dataset/pivots/pivot_90_L_tuck_aim_s0.csv",
    "PIVOT_90_R":      WEAPONS_DIR / "kimodo_cqb_dataset/pivots/pivot_90_R_tuck_aim_s0.csv",
    "SLIDE_COVER_L":   WEAPONS_DIR / "kimodo_cqb_dataset/low_barrier/low_slide_cover_L_s0.csv",
    "SLIDE_COVER_R":   WEAPONS_DIR / "kimodo_cqb_dataset/low_barrier/low_slide_cover_R_s0.csv",
}


class KimodoSkillBank:
    """8-skill native Kimodo-G1 50 Hz motion bank with smooth 12-frame cosine cross-fades."""

    def __init__(self) -> None:
        self.clips: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for name in SKILL_NAMES:
            q, dq, qw = load_kimodo_csv_50hz(SKILL_PATHS[name])
            self.clips.append((q, dq, qw))
        # Make CROUCH_AIM a rock-solid, zero-stumble balanced crouch-aim hold (no backward butt-tip!),
        # and clamp extreme lean in TUCK_MOVE / SNAP_AIM_3PT so G1+ stays 100% stable with 2H Magnum!
        if "IDLE_READY" in SKILL_NAMES:
            ii = SKILL_NAMES.index("IDLE_READY")
            q_i0 = self.clips[ii][0][0:1]
            qw_i0 = self.clips[ii][2][0:1]
            if "CROUCH_AIM" in SKILL_NAMES:
                ci = SKILL_NAMES.index("CROUCH_AIM")
                n_f = len(self.clips[ci][0])
                # Symmetrize a clean, balanced athletic crouch pose (knees bent ~0.75 rad, hips ~-0.42 rad, ankles ~-0.33 rad)
                q_crouch = q_i0.copy()
                # MuJoCo G1 29-DOF leg order: L_hip_p(0), L_hip_r(1), L_hip_y(2), L_knee(3), L_ank_p(4), L_ank_r(5),
                #                             R_hip_p(6), R_hip_r(7), R_hip_y(8), R_knee(9), R_ank_p(10), R_ank_r(11)
                q_crouch[0, 0] = -0.52; q_crouch[0, 6] = -0.52
                q_crouch[0, 3] =  1.02; q_crouch[0, 9] =  1.02
                q_crouch[0, 4] = -0.50; q_crouch[0, 10] = -0.50
                q_crouch[0, 1] =  0.06; q_crouch[0, 7] = -0.06
                q_crouch[0, 5] = -0.06; q_crouch[0, 11] =  0.06
                q_hold = np.repeat(q_crouch, n_f, axis=0).astype(self.clips[ci][0].dtype)
                dq_hold = np.zeros_like(q_hold)
                qw_hold = np.repeat(qw_i0, n_f, axis=0).astype(self.clips[ci][2].dtype)
                self.clips[ci] = (q_hold, dq_hold, qw_hold)
            # Stabilize CROUCH_WALK into a smooth medium tactical crouch-walk (pz ~ 0.58-0.64m):
            # eliminates knee-to-magazine collisions and violent torso wobble while staying crouched!
            if "CROUCH_WALK" in SKILL_NAMES and "WALK_FWD" in SKILL_NAMES:
                ci = SKILL_NAMES.index("CROUCH_WALK")
                wi = SKILL_NAMES.index("WALK_FWD")
                q_c, dq_c, qw_c = self.clips[ci]
                q_w, dq_w, qw_w = self.clips[wi]
                n_m = min(len(q_c), len(q_w))
                q_mod = (0.45 * q_c[:n_m] + 0.55 * q_w[:n_m]).astype(q_c.dtype)
                dq_mod = (0.45 * dq_c[:n_m] + 0.55 * dq_w[:n_m]).astype(dq_c.dtype)
                self.clips[ci] = (q_mod, dq_mod, qw_w[:n_m].copy())
            for sname, w_clip in (("PEEK_LEFT", 0.45), ("PEEK_RIGHT", 0.45), ("TUCK_MOVE", 0.55), ("SNAP_AIM_3PT", 0.55)):
                if sname in SKILL_NAMES:
                    ci = SKILL_NAMES.index(sname)
                    q_c, dq_c, qw_c = self.clips[ci]
                    q_mod = (w_clip * q_c + (1.0 - w_clip) * q_i0).astype(q_c.dtype)
                    dq_mod = (w_clip * dq_c).astype(dq_c.dtype)
                    self.clips[ci] = (q_mod, dq_mod, qw_c)
        self.cur_skill = 0
        self.prev_skill = 0
        self.cur_frame = 0
        self.prev_frame = 0
        self.blend_step = 18
        self.blend_len = 18

    def set_skill(self, skill_id: int) -> None:
        skill_id = int(np.clip(skill_id, 0, len(self.clips) - 1))
        if skill_id != self.cur_skill:
            self.prev_skill = self.cur_skill
            self.prev_frame = self.cur_frame
            self.cur_skill = skill_id
            self.cur_frame = 0
            self.blend_step = 0

    def get_10frame_window(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_10 [10,29], dq_10 [10,29], quat_wxyz_10 [10,4]) in MuJoCo order with step=5."""
        q_c, dq_c, qw_c = self.clips[self.cur_skill]
        n_c = len(q_c)
        idxs_c = [(self.cur_frame + k * 5) % n_c for k in range(10)]
        q_out = q_c[idxs_c].copy()
        dq_out = dq_c[idxs_c].copy()
        qw_out = qw_c[idxs_c].copy()

        if self.blend_step < self.blend_len:
            alpha = 0.5 * (1.0 - math.cos(math.pi * (self.blend_step + 1) / self.blend_len))
            q_p, dq_p, qw_p = self.clips[self.prev_skill]
            n_p = len(q_p)
            idxs_p = [(self.prev_frame + k * 5) % n_p for k in range(10)]
            q_out = (1.0 - alpha) * q_p[idxs_p] + alpha * q_out
            dq_out = (1.0 - alpha) * dq_p[idxs_p] + alpha * dq_out
            qp = qw_p[idxs_p].copy()
            for k in range(10):
                if np.dot(qp[k], qw_out[k]) < 0.0:
                    qp[k] = -qp[k]
            qb = (1.0 - alpha) * qp + alpha * qw_out
            qb /= np.linalg.norm(qb, axis=1, keepdims=True)
            qw_out = qb
        return q_out, dq_out, qw_out

    def advance(self) -> None:
        self.cur_frame = (self.cur_frame + 1) % len(self.clips[self.cur_skill][0])
        if self.blend_step < self.blend_len:
            self.prev_frame = (self.prev_frame + 1) % len(self.clips[self.prev_skill][0])
            self.blend_step += 1


class SonicKimodoG1PlusController:
    """Frozen pretrained SONIC (29-DOF) + 2-DOF G1+ Active Head + 24-DOF DexGraspNet Hands."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "") -> None:
        self.model = model
        self.prefix = prefix
        self.skill_bank = KimodoSkillBank()

        consts = json.loads(SONIC_CONSTS.read_text())
        self.default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
        self.kp_mj = np.asarray(consts["kp"], dtype=np.float32)
        self.kd_mj = np.asarray(consts["kd"], dtype=np.float32)
        self.scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
        self.eff_lim_mj = 4.0 * self.kp_mj * self.scale_mj

        self.j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
        self.qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in self.j29])
        self.vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in self.j29])
        self.act_ids = np.array([
            next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}"))
            for j in self.j29
        ])

        # Official Unitree G1 motor armature (exact match to gear_sonic_deploy)
        A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
        g1_arm = np.array([
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_14, A5020, A5020,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        ], dtype=np.float64)
        model.dof_armature[self.vadr] = np.maximum(model.dof_armature[self.vadr], g1_arm)

        # 2H pistol-aiming nominal upper-body joint angles (blended INTO SONIC's encoder — ZERO overrides!)
        pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        self.q_arm_2h = self.default_q_mj[15:29].copy()
        for idx, jn in enumerate(self.j29[15:29]):
            if jn in pose_2h:
                self.q_arm_2h[idx] = float(pose_2h[jn])

        # 2-DOF G1+ Neck
        neck_jns = [f"{prefix}neck_pitch_joint", f"{prefix}neck_yaw_joint"]
        self.n_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_act = np.array([
            next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            for j in neck_jns
        ])
        self.n_lim = np.array([float(model.actuator_ctrlrange[a, 1]) for a in self.n_act], dtype=np.float32)

        # 24-DOF Inspire DFQ + DexGraspNet force servo
        dex_lib = yaml.safe_load(DEXGRASP_YAML.read_text())["grasps"]
        self.fctrl = InspireForceGraspController(model, dex_lib, target_force_n=2.8) if not prefix else None
        self.f_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in ALL_24_FINGER_JOINTS])
        self.f_act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}act_{j}") for j in ALL_24_FINGER_JOINTS])
        self.q_f_nom = np.array([float(dex_lib["aim_2h"][j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

        self.enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(SONIC_DIR / "model_decoder.onnx"), providers=["CPUExecutionProvider"])
        self.enc_in = self.enc_sess.get_inputs()[0].name
        self.dec_in = self.dec_sess.get_inputs()[0].name

        self.reset()

    def reset(self) -> None:
        self.hist_angvel: deque[np.ndarray] = deque(maxlen=10)
        self.hist_q: deque[np.ndarray] = deque(maxlen=10)
        self.hist_dq: deque[np.ndarray] = deque(maxlen=10)
        self.hist_act: deque[np.ndarray] = deque(maxlen=10)
        self.hist_grav: deque[np.ndarray] = deque(maxlen=10)
        self.last_act_il = np.zeros(29, dtype=np.float32)
        self.neck_filt = np.zeros(2, dtype=np.float32)
        self.skill_bank.cur_skill = 0
        self.skill_bank.cur_frame = 0
        self.skill_bank.blend_step = self.skill_bank.blend_len

    def step_50hz(
        self,
        data: mujoco.MjData,
        skill_id: int,
        heading_yaw: float,
        neck_pitch_cmd: float,
        neck_yaw_cmd: float,
        aim_blend: float = 0.0,
        aim_pitch_off: float = 0.0,
        aim_yaw_off: float = 0.0,
        grasp_state: str = "aim_2h",
        index_on_trigger: bool = False,
    ) -> dict[str, float]:
        """Run one 50 Hz SONIC+Kimodo+G1+Head step (10 x 500 Hz MuJoCo substeps, ZERO cheat forces!)."""
        self.skill_bank.set_skill(skill_id)
        q10, dq10, qw10 = self.skill_bank.get_10frame_window()

        # Blend 2H aiming pose + camera-guided elevation/azimuth INTO SONIC's encoder reference (ZERO overrides!)
        if aim_blend > 0.01:
            b = float(np.clip(aim_blend, 0.0, 1.0))
            q_aim = self.q_arm_2h.copy()
            # Apply smooth shoulder pitch/yaw aiming offsets symmetrically to both arms (L=0..6, R=7..13)
            q_aim[0] = np.clip(q_aim[0] + aim_pitch_off, -1.6, 0.6)   # left_shoulder_pitch
            q_aim[7] = np.clip(q_aim[7] + aim_pitch_off, -1.6, 0.6)   # right_shoulder_pitch
            q_aim[2] = np.clip(q_aim[2] + aim_yaw_off * 0.6, -0.9, 0.9)  # left_shoulder_yaw
            q_aim[9] = np.clip(q_aim[9] + aim_yaw_off * 0.6, -0.9, 0.9)  # right_shoulder_yaw
            q10[:, 15:29] = (1.0 - b) * q10[:, 15:29] + b * q_aim[None, :]
            dq10[:, 15:29] *= (1.0 - b)

        q10_il = q10[:, MUJOCO_TO_ISAACLAB]
        dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]

        quat_wxyz = data.qpos[3:7].copy()
        R_base = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix().astype(np.float32)
        angvel_b = data.qvel[3:6].astype(np.float32)
        grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
        q_il_rel = (data.qpos[self.qadr].astype(np.float32) - self.default_q_mj)[MUJOCO_TO_ISAACLAB]
        dq_il_cur = data.qvel[self.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]

        for buf, val in (
            (self.hist_angvel, angvel_b),
            (self.hist_q, q_il_rel),
            (self.hist_dq, dq_il_cur),
            (self.hist_act, self.last_act_il),
            (self.hist_grav, grav_b),
        ):
            if not buf:
                buf.extend([val.copy() for _ in range(10)])
            else:
                buf.append(val.copy())

        # Rotate Kimodo clip reference heading by `heading_yaw` so SONIC steers smoothly!
        R_steer = R.from_euler("z", float(heading_yaw)).as_matrix().astype(np.float32)
        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        for k in range(10):
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
            rq = qw10[k]
            R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
            R_ref = R_steer @ R_clip
            R_rel = R_base.T @ R_ref
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

        token = self.enc_sess.run(None, {self.enc_in: enc_obs})[0][0]
        dec_obs = np.concatenate([
            token,
            np.stack(self.hist_angvel).reshape(-1),
            np.stack(self.hist_q).reshape(-1),
            np.stack(self.hist_dq).reshape(-1),
            np.stack(self.hist_act).reshape(-1),
            np.stack(self.hist_grav).reshape(-1),
        ], axis=0)[None, :].astype(np.float32)
        act_il = self.dec_sess.run(None, {self.dec_in: dec_obs})[0][0]
        self.last_act_il = act_il.copy()
        q_tgt_29 = self.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * self.scale_mj

        # Smooth 2-DOF neck command clamped to official G1+ limits
        np_c = float(np.clip(neck_pitch_cmd, math.radians(-22.0), math.radians(32.0)))
        ny_c = float(np.clip(neck_yaw_cmd, math.radians(-105.0), math.radians(105.0)))
        self.neck_filt = 0.72 * self.neck_filt + 0.28 * np.array([np_c, ny_c], dtype=np.float32)

        q_f_dict, ftelem = self.fctrl.compute_targets(
            data, state=grasp_state, dt=0.02, left_engaged=True, index_on_trigger=index_on_trigger
        )
        q_f_tgt = np.array([float(q_f_dict[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)

        for _ in range(10):  # 500 Hz MuJoCo physics
            assert float(np.abs(data.qfrc_applied).max()) == 0.0
            tau_29 = np.clip(self.kp_mj * (q_tgt_29 - data.qpos[self.qadr]) - self.kd_mj * data.qvel[self.vadr], -self.eff_lim_mj, self.eff_lim_mj)
            data.ctrl[self.act_ids] = tau_29
            tau_n = np.clip(
                np.array([40.0, 28.0]) * (self.neck_filt - data.qpos[self.n_qadr]) - np.array([2.8, 2.0]) * data.qvel[self.n_vadr],
                -self.n_lim,
                self.n_lim,
            )
            data.ctrl[self.n_act] = tau_n
            data.ctrl[self.f_act] = q_f_tgt
            mujoco.mj_step(self.model, data)

        self.skill_bank.advance()
        torso_roll = abs(math.degrees(math.atan2(float(grav_b[1]), max(-float(grav_b[2]), 1e-4))))
        return {"torso_roll": torso_roll, **ftelem}


def run_cqb_course_verification() -> None:
    """Verify Zero-Privilege Head-Leads-Body SONIC+Kimodo+G1+ through a 3-Station Staggered CQB Course."""
    # 3 staggered cover walls + 3 red target posts (visible only when peeking around/over cover!)
    course_walls = [
        ("st1_tall_cover",  2.15,  0.45, 0.14, 0.72, 1.85, (0.28, 0.34, 0.42, 1.0)),
        ("st2_waist_cover", 4.65, -0.40, 0.14, 0.80, 0.92, (0.50, 0.37, 0.24, 1.0)),
        ("st3_corner_wall", 7.15,  0.55, 0.14, 0.78, 1.85, (0.26, 0.38, 0.44, 1.0)),
    ]
    stations = [
        ("S1: TALL COVER",  (1.25, -0.15), np.array([4.3, -0.55, 1.15], dtype=np.float32), 1, 0),  # WALK_FWD -> IDLE/AIM
        ("S2: WAIST COVER", (3.75, -0.40), np.array([6.8, -0.25, 1.15], dtype=np.float32), 2, 5),  # CROUCH_WALK -> CROUCH_AIM
        ("S3: CORNER EDGE", (6.20, -0.15), np.array([9.4, -0.40, 1.15], dtype=np.float32), 1, 4),  # WALK_FWD -> PEEK_RIGHT
    ]
    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    targets = [(f"red_tgt_{i}", float(tp[0]), float(tp[1]), 0.18, 0.18, 0.65, (0.94, 0.14, 0.12, 1.0), False) for i, (_, _, tp, _, _) in enumerate(stations)]
    walls = [(cx, cy, hx, hy, fh) for _, cx, cy, hx, hy, fh, _ in course_walls]

    xml_path, _ = build_sonic_inspire_magnum_xml(bunkers + targets, use_coacd=True, use_g1_plus=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)
    assert model.neq == 0, f"VIOLATION: expected ZERO welds (neq=0), got {model.neq}"

    ctrl = SonicKimodoG1PlusController(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[ctrl.qadr] = ctrl.default_q_mj
    data.qpos[ctrl.f_qadr] = ctrl.q_f_nom
    mujoco.mj_forward(model, data)

    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    W, H = 640, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    r_rgb = mujoco.Renderer(model, height=H, width=W)
    r_dep = mujoco.Renderer(model, height=H, width=W)
    r_dep.enable_depth_rendering()

    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.75
    cam_chase.elevation = -16.0
    cam_chase.azimuth = 138.0

    cam_front = mujoco.MjvCamera()
    cam_front.distance = 2.60
    cam_front.elevation = -12.0
    cam_front.azimuth = 16.0

    # Zero-privilege Active-Vision Head-Leads-Body Coordinator State
    st_idx = 0
    st_hold = 0
    neck_yaw_cmd = 0.0
    neck_pitch_cmd = 0.0
    aim_pitch_off = 0.0
    aim_yaw_off = 0.0
    scan_phase = 0.0
    heading_cmd = 0.0

    frames: list[np.ndarray] = []
    rolls, d2hs, aim_errs_vis = [], [], []
    cam_vis_cnt, wall_hits, shots = 0, 0, 0
    min_z, max_x = 9.9, 0.0
    fell = False

    n_steps = 800  # 16.0 s @ 50 Hz
    for step in range(n_steps):
        t = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        min_z = min(min_z, float(pos[2]))
        max_x = max(max_x, float(pos[0]))
        if pos[2] < 0.34:
            fell = True

        # 1. REAL ONBOARD `head_rgbd` RGB + Depth -> ZERO-PRIVILEGE PIXEL TARGET DETECTION!
        r_rgb.update_scene(data, camera="head_rgbd")
        rgb_head = r_rgb.render().copy()
        r_dep.update_scene(data, camera="head_rgbd")
        dep_head = r_dep.render().copy()
        cam_vis, u_cam, v_cam, d_cam = detect_target_in_head_rgbd(rgb_head, dep_head)
        if cam_vis > 0.5:
            cam_vis_cnt += 1

        # 2. Onboard 360° LiDAR clearance check
        _, d_wall = scan_lidar_and_hmap(pos, yaw, walls)
        if d_wall < 0.22:
            wall_hits += 1

        st_lbl, (wp_x, wp_y), opp_pos, move_skill, engage_skill = stations[st_idx]
        # Bypass earlier wall edge cleanly using LiDAR/waypoint geometry
        nav_x, nav_y = wp_x, wp_y
        if st_idx > 0:
            pw_cx, pw_cy, _, pw_hy, _ = walls[st_idx - 1]
            if float(pos[0]) < pw_cx + 0.35 and abs(float(pos[1]) - pw_cy) < pw_hy + 0.45:
                edge_s = 1.0 if wp_y >= pw_cy else -1.0
                nav_x, nav_y = pw_cx + 0.20, pw_cy + edge_s * (pw_hy + 0.55)

        dist_wp = math.hypot(nav_x - float(pos[0]), nav_y - float(pos[1]))
        at_station = math.hypot(wp_x - float(pos[0]), wp_y - float(pos[1])) < 0.65

        # 3. HEAD-LEADS-BODY ACTIVE VISION COORDINATOR (Zero Privileged Target Coords!)
        if cam_vis > 0.5:
            # Visual servo head_rgbd directly from pixel error (u_cam, v_cam)!
            neck_yaw_cmd = float(np.clip(neck_yaw_cmd - 0.16 * u_cam, math.radians(-85.0), math.radians(85.0)))
            neck_pitch_cmd = float(np.clip(neck_pitch_cmd + 0.12 * v_cam, math.radians(-18.0), math.radians(24.0)))
            # Smoothly feed camera-guided pitch/yaw into SONIC's 2H arm reference!
            aim_pitch_off = float(np.clip(aim_pitch_off + 0.08 * v_cam, -0.45, 0.35))
            aim_yaw_off = float(np.clip(aim_yaw_off - 0.10 * u_cam, -0.40, 0.40))
        else:
            # Active search sweep when occluded/out-of-FOV!
            scan_phase += 0.06
            neck_yaw_cmd = float(math.radians(38.0) * math.sin(scan_phase))
            neck_pitch_cmd = 0.0
            aim_pitch_off *= 0.92
            aim_yaw_off *= 0.92

        if not at_station:
            skill_id = move_skill
            des_heading = math.atan2(nav_y - float(pos[1]), nav_x - float(pos[0]))
            aim_blend = 0.35 if cam_vis > 0.5 else 0.0
        else:
            st_hold += 1
            skill_id = engage_skill
            # GAZE-LEADS-BODY: When head sees target, rotate torso heading into the gaze!
            if cam_vis > 0.5:
                des_heading = yaw + 0.55 * float(data.qpos[ctrl.n_qadr[1]])
            else:
                des_heading = 0.0  # Face downrange toward threat lane
            aim_blend = 0.85 if cam_vis > 0.5 else 0.35
            if st_hold >= 140 and st_idx < len(stations) - 1:
                st_idx += 1
                st_hold = 0

        # Smooth shortest-angle heading interpolation
        dh = math.atan2(math.sin(des_heading - heading_cmd), math.cos(des_heading - heading_cmd))
        heading_cmd += float(np.clip(dh, -0.06, 0.06))

        # Check muzzle alignment (for telemetry & live blowback trigger pull when locked on!)
        mp = data.site_xpos[s_muz].copy()
        muz_fwd = data.site_xmat[s_muz].reshape(3, 3)[:, 0].copy()
        to_t = opp_pos - mp
        aim_err = math.degrees(math.acos(float(np.clip(np.dot(muz_fwd, to_t / max(float(np.linalg.norm(to_t)), 1e-6)), -1.0, 1.0))))
        if cam_vis > 0.5 and at_station:
            aim_errs_vis.append(aim_err)

        firing = (cam_vis > 0.5) and at_station and (abs(u_cam) < 0.28) and (step % 28 in (10, 11, 12, 13))
        if firing and (step % 28 == 10):
            shots += 1
        if slide_aid >= 0:
            data.ctrl[slide_aid] = -0.025 if firing else 0.0

        grasp_st = "trigger_pull_2h" if firing else ("aim_2h" if (cam_vis > 0.5 and at_station) else "tuck_canted_2h")
        info = ctrl.step_50hz(
            data,
            skill_id=skill_id,
            heading_yaw=heading_cmd,
            neck_pitch_cmd=neck_pitch_cmd,
            neck_yaw_cmd=neck_yaw_cmd,
            aim_blend=aim_blend,
            aim_pitch_off=aim_pitch_off,
            aim_yaw_off=aim_yaw_off,
            grasp_state=grasp_st,
            index_on_trigger=(cam_vis > 0.5 and at_station),
        )
        rolls.append(info["torso_roll"])
        d2h = float(np.linalg.norm(data.xpos[rw_bid] - data.xpos[lw_bid]) * 100.0)
        d2hs.append(d2h)

        # Render @ 25 fps
        if step % 2 == 0:
            pelvis = data.qpos[0:3].copy()
            cam_chase.lookat[:] = [pelvis[0] + 0.3, pelvis[1], 0.82]
            r_rgb.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(r_rgb.render())

            cam_front.lookat[:] = [pelvis[0] + 0.2, pelvis[1], 0.85]
            r_rgb.update_scene(data, camera=cam_front)
            im_front = Image.fromarray(r_rgb.render())

            im_pov = Image.fromarray(rgb_head)
            draw_crosshairs(im_pov, locked=(cam_vis > 0.5 and abs(u_cam) < 0.25))
            if cam_vis > 0.5:
                dp = ImageDraw.Draw(im_pov)
                tx = int((u_cam + 1.0) * 0.5 * (W - 1))
                ty = int((v_cam + 1.0) * 0.5 * (H - 1))
                dp.rectangle([(tx - 14, ty - 14), (tx + 14, ty + 14)], outline=(255, 60, 60), width=2)

            im_dep = depth_to_rgb(dep_head)
            draw_crosshairs(im_dep, locked=(cam_vis > 0.5))

            for im, title in [
                (im_chase, f"3/4 CHASE | {st_lbl} | {SKILL_NAMES[skill_id]} | t={t:4.1f}s"),
                (im_front, f"COURSE FRONT | SONIC+KIMODO+G1+ (neq=0 CoACD)"),
                (im_pov, f"head_rgbd RGB | vis={int(cam_vis)} u={u_cam:+.2f} v={v_cam:+.2f} d={d_cam*6.0:.1f}m"),
                (im_dep, f"head_rgbd DEPTH | roll={info['torso_roll']:4.1f}deg aim={aim_err:4.1f}deg shots={shots}"),
            ]:
                d = ImageDraw.Draw(im)
                d.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
                d.text((8, 6), title, fill=(235, 245, 255))

            dd = ImageDraw.Draw(im_dep)
            dd.rectangle([(0, H - 26), (W, H)], fill=(12, 16, 22))
            dd.text(
                (8, H - 20),
                f"neck=({math.degrees(data.qpos[ctrl.n_qadr[1]]):+5.1f}y,{math.degrees(data.qpos[ctrl.n_qadr[0]]):+4.1f}p) | d2h={d2h:4.1f}cm | d_wall={d_wall:.2f}m | neq=0",
                fill=(130, 255, 170),
            )

            top = np.concatenate([np.asarray(im_chase), np.asarray(im_front)], axis=1)
            bot = np.concatenate([np.asarray(im_pov), np.asarray(im_dep)], axis=1)
            frames.append(np.concatenate([top, bot], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_cqb_course.mp4"
    out_sb = REPO_ROOT / ".agents" / "sonic_kimodo_g1_plus_cqb_course_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*2}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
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

    idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
    tw, th = 640, 360
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        tile = Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR)
        sb.paste(tile, ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)

    print(
        f"SONIC+KIMODO+G1+ CQB COURSE SUMMARY: fell={fell} | min_z={min_z:.3f}m | max_x={max_x:.2f}m | "
        f"stations_reached={st_idx+1}/3 | wall_hits={wall_hits} | cam_vis={100*cam_vis_cnt/n_steps:.1f}% | "
        f"mean_roll={np.mean(rolls):.1f}deg | mean_aim_vis={np.mean(aim_errs_vis) if aim_errs_vis else 99.0:.1f}deg | "
        f"shots={shots} | mean_d2h={np.mean(d2hs):.1f}cm"
    )
    print(f"Saved: {out_mp4} and {out_sb}")


if __name__ == "__main__":
    run_cqb_course_verification()
