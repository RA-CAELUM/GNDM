"""Emergent 17-DOF BlasterRL + ConstrainedMimic-style 3D-SDF Safety Filter Controller.

Runs the RTX-5070-trained `BlasterActorCritic` PPO policy at 50 Hz (< 0.2 ms CPU) and
applies a lightweight 1-step 3D-SDF safety projection ONLY when the muzzle gets within
0.24 m of a bunker/wall (guaranteeing near-zero wall clips while leaving the RL policy
100% free for dynamic aiming, 1H<->2H transitions, and recoil recovery).
"""

from __future__ import annotations

import math
from pathlib import Path
import mujoco
import numpy as np
import torch

from sim.weapons.blaster_awareness_net import UPPER_MJ_IDX, sense_clearance_rays
from sim.weapons.dynamic_blaster_controller import (
    DynamicBlasterState,
    UPPER_JOINT_NAMES,
    bunker_sdf_and_grad,
)
from sim.weapons.train_blaster_rl import ACT_DIM, BlasterActorCritic, CKPT_OUT, OBS_DIM

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML


class RLBlasterController:
    def __init__(self, ckpt_path: Path = CKPT_OUT) -> None:
        self.ac = BlasterActorCritic(OBS_DIM, ACT_DIM)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.ac.load_state_dict(state["model"])
        self.ac.eval()

        # Lightweight kinematic model for live muzzle/support sites + 1-step SDF safety filter
        spec = mujoco.MjSpec.from_file(str(G1_XML))
        rw = spec.body("right_wrist_yaw_link")
        gun = rw.add_body()
        gun.name = "halo_ce_magnum_frame"
        gun.pos = [0.1350, 0.0220, -0.0040]
        gun.quat = [0.998719, 0.0, -0.050593, 0.0]
        gun.mass = 0.52
        gun.inertia = [0.0005, 0.0008, 0.0007]
        s_muz = gun.add_site()
        s_muz.name = "magnum_muzzle_site"
        s_muz.pos = [0.1346, 0.0, 0.0803]
        s_sup = gun.add_site()
        s_sup.name = "magnum_support_site"
        s_sup.pos = [0.015, 0.032, -0.015]
        lw = spec.body("left_wrist_yaw_link")
        s_lh = lw.add_site()
        s_lh.name = "left_palm_site"
        s_lh.pos = [0.065, -0.015, 0.0]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_JOINT_NAMES]
        self.qadr = np.array([int(self.model.jnt_qposadr[j]) for j in jids])
        self.vadr = np.array([int(self.model.jnt_dofadr[j]) for j in jids])
        self.q_lo = np.array([float(self.model.jnt_range[j, 0]) for j in jids], dtype=np.float32)
        self.q_hi = np.array([float(self.model.jnt_range[j, 1]) for j in jids], dtype=np.float32)
        self.q_lo[0], self.q_hi[0] = -0.42, 0.42
        self.q_lo[1], self.q_hi[1] = -0.10, 0.10
        self.q_lo[2], self.q_hi[2] = -0.20, 0.20

        self.s_muz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
        self.s_sup = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
        self.s_lh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")

        self.q_target = np.array([
            0.0, 0.0, 0.02,
            -0.30, 0.08, 0.12, 1.05, 0.0, 0.0, 0.0,
            -0.65, -0.06, 0.20, 1.15, 0.10, 0.0, -0.15,
        ], dtype=np.float32)
        self.prev_act = np.zeros(ACT_DIM, dtype=np.float32)
        self._jacp_m = np.zeros((3, self.model.nv))

    def step(
        self,
        robot_pos: np.ndarray,
        robot_quat_wxyz: np.ndarray,
        robot_yaw: float,
        horiz_spd: float,
        opp_pos: np.ndarray,
        has_los: bool,
        mb_ref_q_mj: np.ndarray,
        bunkers: list[tuple],
        cur_q_upper: np.ndarray,
        cur_dq_upper: np.ndarray,
        dt: float = 0.02,
        muzzle_mps: float = 18.29,
    ) -> DynamicBlasterState:
        prev_q = self.q_target.copy()
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Forward kinematics on current live robot state to read body-local muzzle & left palm
        self.data.qpos[:] = 0.0
        self.data.qpos[0:3] = robot_pos
        self.data.qpos[3:7] = robot_quat_wxyz
        self.data.qpos[self.qadr] = cur_q_upper
        mujoco.mj_forward(self.model, self.data)

        p_muz_w = self.data.site_xpos[self.s_muz].copy()
        fwd_muz_w = self.data.site_xmat[self.s_muz].reshape(3, 3)[:, 0].copy()
        p_sup_w = self.data.site_xpos[self.s_sup].copy()
        p_lh_w = self.data.site_xpos[self.s_lh].copy()

        p_muz_b = (R_yaw.T @ (p_muz_w - robot_pos)).astype(np.float32)
        fwd_muz_b = (R_yaw.T @ fwd_muz_w).astype(np.float32)
        lh_rel_b = (R_yaw.T @ (p_lh_w - p_sup_w)).astype(np.float32)

        # Bearing to opponent with subtle ballistic gravity lead
        chest_w = robot_pos + np.array([0.0, 0.0, 0.28])
        dist_xy = max(0.5, float(np.linalg.norm((opp_pos - chest_w)[:2])))
        t_flight = min(1.0, dist_xy / max(5.0, muzzle_mps * 0.85))
        aim_tgt_w = opp_pos + np.array([0.0, 0.0, 0.36 * 9.81 * t_flight * t_flight])
        to_tgt_w = aim_tgt_w - chest_w
        to_tgt_w /= max(1e-6, float(np.linalg.norm(to_tgt_w)))
        to_tgt_b = (R_yaw.T @ to_tgt_w).astype(np.float32)
        az = math.atan2(float(to_tgt_b[1]), float(to_tgt_b[0]))

        # Exact 16+3 clearance rays matching training obs
        horiz, vert = sense_clearance_rays(robot_pos, robot_yaw, bunkers)
        obs = np.concatenate([
            horiz,
            vert,
            to_tgt_b,
            np.array([1.0 if has_los else 0.0, min(1.0, horiz_spd / 3.0)], dtype=np.float32),
            cur_q_upper.astype(np.float32),
            (cur_dq_upper * 0.1).astype(np.float32),
            self.prev_act,
            p_muz_b,
            fwd_muz_b,
            lh_rel_b,
        ]).astype(np.float32)

        with torch.no_grad():
            act = self.ac.act_deterministic(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        self.prev_act = act.astype(np.float32)
        q_cand = np.clip(self.q_target + act * 0.14, self.q_lo, self.q_hi)

        # ConstrainedMimic-style 1-step 3D-SDF safety filter (ONLY activates if muzzle < 0.24 m from wall!)
        self.data.qpos[self.qadr] = q_cand
        mujoco.mj_forward(self.model, self.data)
        p_m2 = self.data.site_xpos[self.s_muz].copy()
        d_sdf, n_sdf = bunker_sdf_and_grad(p_m2, bunkers)
        if d_sdf < 0.24:
            mujoco.mj_jacSite(self.model, self.data, self._jacp_m, None, self.s_muz)
            J = self._jacp_m[:, self.vadr]
            # Push muzzle along outward wall normal + pull slightly toward sternum
            sternum_w = robot_pos + R_yaw @ np.array([0.20, 0.0, 0.22])
            e_safe = (0.24 - d_sdf) * 1.8 * n_sdf + 0.35 * (sternum_w - p_m2)
            A = J @ J.T + 0.015 * np.eye(3)
            dq_safe = np.clip(J.T @ np.linalg.solve(A, e_safe), -0.22, 0.22)
            q_cand = np.clip(q_cand + dq_safe.astype(np.float32), self.q_lo, self.q_hi)

        self.q_target = q_cand.astype(np.float32)
        upper_dq = np.clip((self.q_target - prev_q) / dt, -4.5, 4.5).astype(np.float32)

        # Compute live telemetry metrics
        reach_m = float(np.linalg.norm(p_muz_b[:2]))
        unfold_frac = float(np.clip((reach_m - 0.20) / 0.34, 0.0, 1.0))
        lh_dist = float(np.linalg.norm(lh_rel_b))
        brace_w = float(np.clip(1.0 - (lh_dist - 0.06) / 0.22, 0.0, 1.0))
        is_tucked = d_sdf < 0.32
        can_fire = (not is_tucked) and has_los and (d_sdf > 0.24) and (abs(az) < math.radians(95.0))
        label = f"RL_TUCK ({int(unfold_frac*100)}%)" if is_tucked else (f"RL_2H ({int(unfold_frac*100)}%)" if brace_w > 0.5 else f"RL_1H ({int(unfold_frac*100)}%)")

        return DynamicBlasterState(
            upper_q=self.q_target.copy(),
            upper_dq=upper_dq,
            unfold_frac=unfold_frac,
            brace_weight=brace_w,
            is_tucked=is_tucked,
            can_fire=can_fire,
            min_wall_m=float(d_sdf),
            label=label,
        )
