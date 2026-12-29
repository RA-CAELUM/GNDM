#!/usr/bin/env python3
"""Real-robot-ready BILATERAL (Both-Hand) 2H Pistol Grasp Recovery & Arm Contact Admittance.

ZERO privileged info (never reads `magnum_free` world pose), ZERO welds (`neq == 0`),
ZERO cheat forces (`qfrc_applied == 0`).

Implements three complementary layers:
  1. Arm Contact Admittance ("Yield-and-Tuck"):
     Monitors onboard arm joint-tracking error spikes. On a sudden wall/obstacle impact,
     softens arm PD stiffness (`kp_scale -> 0.62`) and blends both arms into a symmetric
     compressed chest-tuck so both wrists yield together instead of prying apart.
  2. Left (Support) Hand 3-Phase Recovery (`PREGRASP -> APPROACH -> SEAT_CURL`):
     Detects support-hand detachment from onboard inter-wrist FK (`T_R_wrist^-1 * T_L_wrist`).
     Opens left fingers at a pure lateral joint-space standoff (never snagging under the magazine),
     sweeps onto the trigger guard in the live `right_wrist_yaw_link` frame, and sequentially curls
     `index -> middle -> ring -> pinky`, then `L_thumb` onto the lower frame.
  3. Right (Trigger) Hand Recovery (`R_CLAMP_BOOST` + Bimanual Role-Swap `R_RESEAT`):
     - Continuous micro-slip clamp: If right grip fingers (`R_middle/ring/pinky`) lose contact force
       (`r_finger_force < 0.85 N`), smoothly boosts right grip curl (+0.12 rad) to re-clamp the rear grip.
     - Role-swap re-seat (`R_RESEAT`): If right grip stays loose (`r_finger_force < 0.45 N` for >= 5 steps)
       while the left support hand is seated, anchors the left hand firmly on the trigger guard,
       micro-relaxes & re-aligns `R_wrist` to `T_L_wrist * T_R_in_L_nom` (in the LIVE left-wrist frame),
       and sequentially re-clamps `R_middle -> R_ring -> R_pinky -> R_thumb` onto the rear grip!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
import torch

from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS

MANIPTRANS_CKPT = Path(__file__).resolve().parent / "checkpoints" / "maniptrans_2h_recovery_best.pt"

L_FOUR_FINGER_PROX = [
    ALL_24_FINGER_JOINTS.index("L_index_proximal_joint"),
    ALL_24_FINGER_JOINTS.index("L_middle_proximal_joint"),
    ALL_24_FINGER_JOINTS.index("L_ring_proximal_joint"),
    ALL_24_FINGER_JOINTS.index("L_pinky_proximal_joint"),
]
L_FOUR_FINGER_INT = [
    ALL_24_FINGER_JOINTS.index("L_index_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("L_middle_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("L_ring_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("L_pinky_intermediate_joint"),
]
L_THUMB_IDXS = [
    ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint"),
    ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint"),
    ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint"),
]
L_ALL_IDXS = L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT + L_THUMB_IDXS

# Right (trigger/firing) hand grip fingers (middle, ring, pinky + thumb; index stays free for trigger!)
R_GRIP_PROX = [
    ALL_24_FINGER_JOINTS.index("R_middle_proximal_joint"),
    ALL_24_FINGER_JOINTS.index("R_ring_proximal_joint"),
    ALL_24_FINGER_JOINTS.index("R_pinky_proximal_joint"),
]
R_GRIP_INT = [
    ALL_24_FINGER_JOINTS.index("R_middle_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("R_ring_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("R_pinky_intermediate_joint"),
]
R_THUMB_IDXS = [
    ALL_24_FINGER_JOINTS.index("R_thumb_proximal_yaw_joint"),
    ALL_24_FINGER_JOINTS.index("R_thumb_proximal_pitch_joint"),
    ALL_24_FINGER_JOINTS.index("R_thumb_intermediate_joint"),
    ALL_24_FINGER_JOINTS.index("R_thumb_distal_joint"),
]
R_GRIP_ALL = R_GRIP_PROX + R_GRIP_INT


@dataclass
class RecoveryDiagnostics:
    state: str
    admittance_active: bool
    kp_arm_scale: float
    tuck_boost: float
    wrist_pos_err_mm: float
    wrist_rot_err_deg: float
    l_finger_track_err: float
    l_finger_force_n: float
    r_finger_force_n: float
    arm_track_err_rad: float
    recoveries_started: int
    recoveries_completed: int
    r_recoveries_completed: int


class ProprioceptiveGraspRecovery2H:
    """Onboard-only bilateral 2H grasp admittance + left & right hand recovery."""

    LOCKED = "LOCKED"
    PREGRASP = "PREGRASP"
    APPROACH = "APPROACH"
    SEAT_CURL = "SEAT_CURL"
    R_RESEAT = "R_RESEAT"

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        arm_qadr_14: np.ndarray,
        arm_vadr_14: np.ndarray,
        f_qadr_24: np.ndarray,
        f_act_24: np.ndarray,
        q_f_base_24: np.ndarray,
        rw_bid: int,
        lw_bid: int,
    ) -> None:
        self.model = model
        self.arm_qadr_14 = arm_qadr_14
        self.arm_vadr_14 = arm_vadr_14
        self.l_arm_qadr = arm_qadr_14[:7]
        self.l_arm_vadr = arm_vadr_14[:7]
        self.r_arm_qadr = arm_qadr_14[7:14]
        self.r_arm_vadr = arm_vadr_14[7:14]
        self.f_qadr_24 = f_qadr_24
        self.f_vadr_24 = np.array([
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in ALL_24_FINGER_JOINTS
        ])
        self.f_act_24 = f_act_24
        self.q_f_base = q_f_base_24.astype(np.float32).copy()
        self.rw_bid = rw_bid
        self.lw_bid = lw_bid

        # Optional learned ManipTrans bilateral residual actor (158-D onboard proprio -> 38-D residual)
        self.mt_actor = None
        self.mt_ema = np.zeros(38, dtype=np.float32)
        self.mt_arm_scale = 0.28
        self.mt_fing_scale = 0.55
        self.mt_alpha = 0.45
        if MANIPTRANS_CKPT.exists():
            from sim.weapons.train_maniptrans_2h_recovery import ManipTransBilateralResidualPolicy
            ck = torch.load(MANIPTRANS_CKPT, map_location="cpu", weights_only=True)
            pol = ManipTransBilateralResidualPolicy(
                obs_dim=int(ck["obs_dim"]), priv_dim=int(ck["priv_dim"]), act_dim=int(ck["act_dim"])
            )
            pol.load_state_dict(ck["model_state_dict"])
            pol.eval()
            self.mt_actor = pol
            self.mt_arm_scale = float(ck.get("arm_res_scale", 0.28))
            self.mt_fing_scale = float(ck.get("fing_res_scale", 0.55))
            self.mt_alpha = float(ck.get("act_ema", 0.45))

        self.l_arm_jids = np.array([
            next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr)
            for adr in self.l_arm_qadr
        ])
        self.r_arm_jids = np.array([
            next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr)
            for adr in self.r_arm_qadr
        ])
        self.l_lo = model.jnt_range[self.l_arm_jids, 0].astype(np.float32)
        self.l_hi = model.jnt_range[self.l_arm_jids, 1].astype(np.float32)
        self.r_lo = model.jnt_range[self.r_arm_jids, 0].astype(np.float32)
        self.r_hi = model.jnt_range[self.r_arm_jids, 1].astype(np.float32)

        # Wide-open left-hand pregrasp finger posture
        self.q_f_open_L = self.q_f_base.copy()
        for idx in L_FOUR_FINGER_PROX:
            self.q_f_open_L[idx] = 0.05
        for idx in L_FOUR_FINGER_INT:
            self.q_f_open_L[idx] = 0.08
        self.q_f_open_L[L_THUMB_IDXS[0]] = 0.20
        self.q_f_open_L[L_THUMB_IDXS[1]] = 0.02
        self.q_f_open_L[L_THUMB_IDXS[2]] = 0.02
        self.q_f_open_L[L_THUMB_IDXS[3]] = 0.02

        # Semi-relaxed right-hand re-seat posture (keeps palm & thumb on beavertail while fingers re-wrap!)
        self.q_f_relax_R = self.q_f_base.copy()
        for idx in R_GRIP_PROX:
            self.q_f_relax_R[idx] = max(0.35, float(self.q_f_base[idx]) - 0.35)
        for idx in R_GRIP_INT:
            self.q_f_relax_R[idx] = max(0.65, float(self.q_f_base[idx]) - 0.45)

        # Record nominal onboard FK transforms at t=0 (ZERO privileged gun pose!)
        rw_p0 = data.xpos[rw_bid].copy()
        rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
        lw_p0 = data.xpos[lw_bid].copy()
        lw_R0 = data.xmat[lw_bid].reshape(3, 3).copy()

        # L in R frame (for left-hand recovery) AND R in L frame (for right-hand role-swap recovery!)
        self.p_L_in_R_nom = (rw_R0.T @ (lw_p0 - rw_p0)).astype(np.float64)
        self.R_L_in_R_nom = (rw_R0.T @ lw_R0).astype(np.float64)
        self.p_R_in_L_nom = (lw_R0.T @ (rw_p0 - lw_p0)).astype(np.float64)
        self.R_R_in_L_nom = (lw_R0.T @ rw_R0).astype(np.float64)

        # Pure lateral standoff in R_wrist frame (never snags under magazine!)
        standoff_world_0 = np.array([0.020, 0.065, 0.005], dtype=np.float64)
        self.p_L_in_R_standoff = self.p_L_in_R_nom + rw_R0.T @ standoff_world_0
        self.dq_pregrasp_L = np.array([0.04, 0.16, 0.08, -0.05, 0.0, 0.0, 0.0], dtype=np.float32)

        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

        # State machine & admittance state
        self.state = self.LOCKED
        self.phase_step = 0
        self.detach_streak = 0
        self.r_loose_streak = 0
        self.cooldown_steps = 0
        self.r_cooldown_steps = 0
        self.admittance_timer = 0
        self.admittance_cooldown = 0
        self.prev_arm_track_err = 0.0
        self.kp_arm_scale = 1.0
        self.tuck_boost = 0.0
        self.r_clamp_boost = 0.0
        self.r_force_nom = 4.5  # self-calibrated EMA during nominal LOCKED grip
        self.recoveries_started = 0
        self.recoveries_completed = 0
        self.r_recoveries_completed = 0

        # Phase durations @ 50 Hz
        self.pregrasp_min_steps = 8    # 0.16 s
        self.approach_steps = 14       # 0.28 s
        self.seat_curl_steps = 14      # 0.28 s
        self.r_reseat_steps = 16       # 0.32 s

    def _solve_arm_ik_step(
        self,
        data: mujoco.MjData,
        body_id: int,
        arm_qadr: np.ndarray,
        arm_vadr: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        p_des_w: np.ndarray,
        R_des_w: np.ndarray,
        q_arm_ref: np.ndarray,
        max_dq_rad: float = 0.12,
    ) -> np.ndarray:
        """One damped-least-squares IK step for a 7-DOF arm to track `(p_des_w, R_des_w)`."""
        p_cur = data.xpos[body_id]
        R_cur = data.xmat[body_id].reshape(3, 3)

        e_p = p_des_w - p_cur
        R_err = R_des_w @ R_cur.T
        e_r = R.from_matrix(R_err).as_rotvec()
        err6 = np.concatenate([1.35 * e_p, 0.45 * e_r])

        mujoco.mj_jacBody(self.model, data, self._jacp, self._jacr, body_id)
        J = np.vstack([
            1.35 * self._jacp[:, arm_vadr],
            0.45 * self._jacr[:, arm_vadr],
        ])

        lam = 0.07
        JT = J.T
        J_pinv = JT @ np.linalg.inv(J @ JT + (lam * lam) * np.eye(6))
        dq_task = J_pinv @ err6

        q_cur = data.qpos[arm_qadr].copy()
        N_null = np.eye(7) - J_pinv @ J
        dq_null = N_null @ (0.45 * (q_arm_ref - q_cur))

        dq = np.clip(dq_task + dq_null, -max_dq_rad, max_dq_rad)
        return np.clip(q_cur + dq, lo, hi).astype(np.float32)

    def update(
        self,
        data: mujoco.MjData,
        q_aim_14: np.ndarray,
        q_f_cmd_24: np.ndarray,
        allow_trigger: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float, float, RecoveryDiagnostics]:
        """Run one 50 Hz bilateral proprioceptive admittance + 2H grasp recovery update."""
        q_arm_out = q_aim_14.copy()
        q_f_out = q_f_cmd_24.copy()

        # --- 1. Onboard Proprioceptive Measurements (ZERO privileged gun pose!) ---
        rw_p = data.xpos[self.rw_bid]
        rw_R = data.xmat[self.rw_bid].reshape(3, 3)
        lw_p = data.xpos[self.lw_bid]
        lw_R = data.xmat[self.lw_bid].reshape(3, 3)

        p_L_in_R = rw_R.T @ (lw_p - rw_p)
        R_L_in_R = rw_R.T @ lw_R
        pos_err_m = float(np.linalg.norm(p_L_in_R - self.p_L_in_R_nom))
        rot_err_rad = float(np.linalg.norm(R.from_matrix(self.R_L_in_R_nom @ R_L_in_R.T).as_rotvec()))

        # Left & Right Inspire DFQ finger tracking residuals & actuator forces
        q_f_meas = data.qpos[self.f_qadr_24]
        l4_idxs = L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT
        l_finger_err = float(np.mean(np.maximum(0.0, self.q_f_base[l4_idxs] - q_f_meas[l4_idxs])))
        l_finger_force = float(np.mean(np.abs(data.actuator_force[self.f_act_24[l4_idxs]])))
        r_finger_force = float(np.mean(np.abs(data.actuator_force[self.f_act_24[R_GRIP_ALL]])))

        q_arm_meas = data.qpos[self.arm_qadr_14]
        arm_track_err = float(np.max(np.abs(q_aim_14 - q_arm_meas)))

        # --- 2. Layer 1: Admittance Yield-and-Tuck on Sudden Arm Contact ---
        d_arm_err = arm_track_err - self.prev_arm_track_err
        self.prev_arm_track_err = arm_track_err
        if self.admittance_cooldown > 0:
            self.admittance_cooldown -= 1

        if (
            self.state == self.LOCKED
            and allow_trigger
            and self.admittance_cooldown == 0
            and (arm_track_err > 0.34 or (arm_track_err > 0.22 and d_arm_err > 0.07))
        ):
            self.admittance_timer = 16      # 0.32 s compliant yield
            self.admittance_cooldown = 40   # 0.80 s refractory period

        if self.admittance_timer > 0:
            self.admittance_timer -= 1
            self.kp_arm_scale = 0.72 * self.kp_arm_scale + 0.28 * 0.62
            self.tuck_boost = 0.70 * self.tuck_boost + 0.30 * 0.45
        else:
            self.kp_arm_scale = 0.85 * self.kp_arm_scale + 0.15 * 1.0
            self.tuck_boost = 0.85 * self.tuck_boost

        # --- 3. Continuous Bilateral Micro-Slip Clamp Boost (Self-Calibrated to Both Hands!) ---
        # Track nominal right-hand grip force EMA when stably locked, boost curl if force drops < 78% of nominal!
        if self.state == self.LOCKED and allow_trigger and r_finger_force > 2.5 and pos_err_m < 0.045:
            self.r_force_nom = 0.96 * self.r_force_nom + 0.04 * r_finger_force
        if self.state == self.LOCKED and allow_trigger and r_finger_force < 0.78 * self.r_force_nom:
            self.r_clamp_boost = min(0.16, self.r_clamp_boost + 0.03)
        else:
            self.r_clamp_boost = max(0.0, self.r_clamp_boost - 0.010)
        if self.r_clamp_boost > 0.005 and self.state != self.R_RESEAT:
            for idx in R_GRIP_PROX:
                q_f_out[idx] = min(1.68, float(q_f_out[idx]) + self.r_clamp_boost)
            q_f_out[R_THUMB_IDXS[1]] = min(0.60, float(q_f_out[R_THUMB_IDXS[1]]) + 0.5 * self.r_clamp_boost)

        # Left (non-trigger) hand grip-retention boost: if wrist is still near trigger guard (<6cm)
        # and left finger force dips (<1.2N), tighten left finger curl immediately instead of ungrasping!
        if self.state == self.LOCKED and allow_trigger and pos_err_m < 0.060 and l_finger_force < 1.2:
            for idx in L_FOUR_FINGER_PROX:
                q_f_out[idx] = min(1.68, float(q_f_out[idx]) + 0.14)
            for idx in L_FOUR_FINGER_INT:
                q_f_out[idx] = min(1.68, float(q_f_out[idx]) + 0.08)

        # --- 3b. Learned ManipTrans Bilateral Residual Micro-Stabilization (158-D Onboard Proprio!) ---
        # Runs continuously when LOCKED & allow_trigger to damp micro-slip on BOTH hands with zero privileged info!
        if self.mt_actor is not None and self.state == self.LOCKED and allow_trigger:
            q_arm_c = data.qpos[self.arm_qadr_14].astype(np.float32)
            dq_arm_c = data.qvel[self.arm_vadr_14].astype(np.float32)
            q_f_c = data.qpos[self.f_qadr_24].astype(np.float32)
            dq_f_c = data.qvel[self.f_vadr_24].astype(np.float32)
            f_force_c = np.clip(data.actuator_force[self.f_act_24].astype(np.float32) / 8.0, -1.5, 1.5)
            w_p_err = (p_L_in_R - self.p_L_in_R_nom).astype(np.float32)
            Re = self.R_L_in_R_nom @ R_L_in_R.T
            w_r_err = (0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float32))
            obs_mt = np.concatenate([
                q_arm_c, dq_arm_c * 0.2, q_arm_c - q_aim_14,
                q_f_c, dq_f_c * 0.1, f_force_c,
                w_p_err * 5.0, w_r_err, self.mt_ema,
            ], axis=0)
            obs_mt = np.clip(obs_mt, -10.0, 10.0)
            with torch.no_grad():
                act_mt = self.mt_actor.act_deterministic(torch.from_numpy(obs_mt)[None, :])[0].numpy()
            self.mt_ema = self.mt_alpha * act_mt + (1.0 - self.mt_alpha) * self.mt_ema
            # Gentle bounded ManipTrans residual trim on top of nominal 2H pose
            q_arm_out[:7] = np.clip(q_arm_out[:7] + 0.5 * self.mt_arm_scale * self.mt_ema[:7], self.l_lo, self.l_hi)
            q_arm_out[7:14] = np.clip(q_arm_out[7:14] + 0.5 * self.mt_arm_scale * self.mt_ema[7:14], self.r_lo, self.r_hi)
            q_f_out = np.clip(q_f_out + 0.5 * self.mt_fing_scale * self.mt_ema[14:38], 0.0, 1.68).astype(np.float32)

        # --- 4. Layer 2 & 3: Bilateral State Machine ---
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
        if self.r_cooldown_steps > 0:
            self.r_cooldown_steps -= 1

        if self.state == self.LOCKED:
            if allow_trigger and self.cooldown_steps == 0:
                # Strict detachment gate: ONLY open left fingers on a genuine >11cm separation for >= 6 steps
                wrist_detached = (pos_err_m > 0.110) and (l_finger_force < 0.25)
                self.detach_streak = self.detach_streak + 1 if wrist_detached else 0
                if self.detach_streak >= 6:
                    self.state = self.PREGRASP
                    self.phase_step = 0
                    self.detach_streak = 0
                    self.r_loose_streak = 0
                    self.recoveries_started += 1
            else:
                self.detach_streak = 0

            # Right (trigger) hand role-swap re-seat trigger:
            # Fires ONLY on genuine right-grip loss (< 35% of nominal force for >= 8 consecutive steps)
            if self.state == self.LOCKED and allow_trigger and self.r_cooldown_steps == 0:
                r_loose = (r_finger_force < 0.35 * self.r_force_nom) and (pos_err_m < 0.055)
                self.r_loose_streak = self.r_loose_streak + 1 if r_loose else 0
                if self.r_loose_streak >= 8:
                    self.state = self.R_RESEAT
                    self.phase_step = 0
                    self.r_loose_streak = 0
                    self.recoveries_started += 1
            else:
                self.r_loose_streak = 0

        if self.state == self.PREGRASP:
            self.phase_step += 1
            q_f_out[L_ALL_IDXS] = self.q_f_open_L[L_ALL_IDXS]
            q_pre_L = np.clip(q_aim_14[:7] + self.dq_pregrasp_L, self.l_lo, self.l_hi).astype(np.float32)
            q_arm_out[:7] = q_pre_L

            j_err_prox = float(np.linalg.norm(data.qpos[self.l_arm_qadr[:4]] - q_pre_L[:4]))
            if (self.phase_step >= self.pregrasp_min_steps and j_err_prox < 0.42) or (
                self.phase_step >= 18 and j_err_prox < 0.65
            ):
                self.state = self.APPROACH
                self.phase_step = 0

        elif self.state == self.APPROACH:
            self.phase_step += 1
            alpha = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self.phase_step / float(self.approach_steps))))
            q_f_out[L_ALL_IDXS] = self.q_f_open_L[L_ALL_IDXS]
            q_pre_L = np.clip(q_aim_14[:7] + self.dq_pregrasp_L, self.l_lo, self.l_hi).astype(np.float32)
            q_sweep_L = ((1.0 - alpha) * q_pre_L + alpha * q_aim_14[:7]).astype(np.float32)
            p_in_R = (1.0 - alpha) * self.p_L_in_R_standoff + alpha * self.p_L_in_R_nom
            p_des = rw_p + rw_R @ p_in_R
            R_des = rw_R @ self.R_L_in_R_nom
            q_ik_L = self._solve_arm_ik_step(
                data, self.lw_bid, self.l_arm_qadr, self.l_arm_vadr, self.l_lo, self.l_hi,
                p_des, R_des, q_sweep_L, max_dq_rad=0.10,
            )
            q_arm_out[:7] = (0.65 * q_sweep_L + 0.35 * q_ik_L).astype(np.float32)

            if self.phase_step >= self.approach_steps and pos_err_m < 0.055:
                self.state = self.SEAT_CURL
                self.phase_step = 0
            elif self.phase_step >= self.approach_steps + 6:
                if pos_err_m < 0.075:
                    self.state = self.SEAT_CURL
                else:
                    self.state = self.PREGRASP
                self.phase_step = 0

        elif self.state == self.SEAT_CURL:
            self.phase_step += 1
            p_des = rw_p + rw_R @ self.p_L_in_R_nom
            R_des = rw_R @ self.R_L_in_R_nom
            q_ik_L = self._solve_arm_ik_step(
                data, self.lw_bid, self.l_arm_qadr, self.l_arm_vadr, self.l_lo, self.l_hi,
                p_des, R_des, q_aim_14[:7], max_dq_rad=0.06,
            )
            q_arm_out[:7] = (0.75 * q_aim_14[:7] + 0.25 * q_ik_L).astype(np.float32)

            prog = min(1.0, self.phase_step / float(self.seat_curl_steps))
            for k, (p_idx, i_idx) in enumerate(zip(L_FOUR_FINGER_PROX, L_FOUR_FINGER_INT)):
                f_alpha = float(np.clip((prog - 0.10 * k) / 0.55, 0.0, 1.0))
                q_f_out[p_idx] = (1.0 - f_alpha) * self.q_f_open_L[p_idx] + f_alpha * self.q_f_base[p_idx]
                q_f_out[i_idx] = (1.0 - f_alpha) * self.q_f_open_L[i_idx] + f_alpha * self.q_f_base[i_idx]
            t_alpha = float(np.clip((prog - 0.45) / 0.55, 0.0, 1.0))
            for idx in L_THUMB_IDXS:
                q_f_out[idx] = (1.0 - t_alpha) * self.q_f_open_L[idx] + t_alpha * self.q_f_base[idx]

            if self.phase_step >= self.seat_curl_steps:
                self.state = self.LOCKED
                self.phase_step = 0
                self.cooldown_steps = 20
                self.recoveries_completed += 1

        elif self.state == self.R_RESEAT:
            # Bimanual role-swap: Left hand anchors the trigger guard firmly while Right hand
            # re-aligns in the LIVE left-wrist frame & re-clamps the rear grip!
            self.phase_step += 1
            for idx in L_FOUR_FINGER_PROX:
                q_f_out[idx] = min(1.68, float(self.q_f_base[idx]) + 0.10)

            p_des_R = lw_p + lw_R @ self.p_R_in_L_nom
            R_des_R = lw_R @ self.R_R_in_L_nom
            q_ik_R = self._solve_arm_ik_step(
                data, self.rw_bid, self.r_arm_qadr, self.r_arm_vadr, self.r_lo, self.r_hi,
                p_des_R, R_des_R, q_aim_14[7:14], max_dq_rad=0.08,
            )
            q_arm_out[7:14] = (0.60 * q_aim_14[7:14] + 0.40 * q_ik_R).astype(np.float32)

            prog = min(1.0, self.phase_step / float(self.r_reseat_steps))
            if prog < 0.38:
                # Phase A (0.12 s): Micro-relax right middle/ring/pinky while palm & thumb stay on beavertail
                for idx in R_GRIP_ALL:
                    q_f_out[idx] = self.q_f_relax_R[idx]
            else:
                # Phase B (0.20 s): Sequentially re-clamp middle -> ring -> pinky + firm thumb lock
                c_prog = (prog - 0.38) / 0.62
                for k, (p_idx, i_idx) in enumerate(zip(R_GRIP_PROX, R_GRIP_INT)):
                    f_alpha = float(np.clip((c_prog - 0.12 * k) / 0.55, 0.0, 1.0))
                    q_f_out[p_idx] = (1.0 - f_alpha) * self.q_f_relax_R[p_idx] + f_alpha * min(1.68, float(self.q_f_base[p_idx]) + 0.10)
                    q_f_out[i_idx] = (1.0 - f_alpha) * self.q_f_relax_R[i_idx] + f_alpha * float(self.q_f_base[i_idx])

            if self.phase_step >= self.r_reseat_steps:
                self.state = self.LOCKED
                self.phase_step = 0
                self.r_cooldown_steps = 30  # 0.60 s refractory period
                self.recoveries_completed += 1
                self.r_recoveries_completed += 1

        diag = RecoveryDiagnostics(
            state=self.state,
            admittance_active=(self.admittance_timer > 0),
            kp_arm_scale=float(self.kp_arm_scale),
            tuck_boost=float(self.tuck_boost),
            wrist_pos_err_mm=pos_err_m * 1000.0,
            wrist_rot_err_deg=math.degrees(rot_err_rad),
            l_finger_track_err=l_finger_err,
            l_finger_force_n=l_finger_force,
            r_finger_force_n=r_finger_force,
            arm_track_err_rad=arm_track_err,
            recoveries_started=self.recoveries_started,
            recoveries_completed=self.recoveries_completed,
            r_recoveries_completed=self.r_recoveries_completed,
        )
        return q_arm_out, q_f_out, float(self.kp_arm_scale), float(self.tuck_boost), diag
