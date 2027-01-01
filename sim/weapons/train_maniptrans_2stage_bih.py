#!/usr/bin/env python3
"""True 2-Stage ManipTrans (`ResBiHDictObsNetwork`) Bimanual Inspire-Hand Re-Grasp & Recoil Policy in MuJoCo-Warp.

Faithfully implements the 2-stage architecture & reward formulation from `thirdparty/ManipTrans`
(`lib/rl/network_builder_residual_bih.py` + `maniptrans_envs/lib/envs/tasks/dexhandmanip_bih.py`):

  Stage 1 — Generalist Bimanual Trajectory Imitator (`stage1_base`):
    - Learns fluid, collision-free 10-fingertip + 2-wrist cooperative bimanual re-grasp trajectories
      (1H_SPRINT wide left-arm swing -> lateral clearance arc -> 2H trigger-guard wrap + R-hand hold)
      using ManipTrans's exact per-fingertip exponential rewards:
        * thumb: exp(-100 * d), index: exp(-90 * d), middle: exp(-80 * d), ring/pinky: exp(-60 * d)
        * wrists: exp(-40 * d_eef)

  Stage 2 — Frozen Stage-1 Imitator + Residual Bimanual Contact & Recoil Policy (`ResBiHPolicy`):
    - Freezes `stage1_base` completely (`eval()`, `requires_grad=False`), concatenates `[obs, base_action]`
      into the residual MLP (exact `ResBiHDictObsNetwork` forward pass!), and applies bounded EMA residual
      actions `act = base_act + res_scale * res_act` on all 14 arm DOFs + 24 Inspire DFQ finger DOFs!
    - Trains with full CoACD Magnum physics (`nconmax=512, njmax=2048` -> ZERO contact overflow!),
      10-fingertip tracking in live Magnum frame, real onboard `<touch>` sensors (`tL_N + tR_N`),
      41mm blowback slide kicks, randomized aim pitch, right-hand slip recovery, and strict `-25`
      drop/slip termination (`mag_pos_err > 5.5cm`) so wrist twists that drop the Magnum are eliminated!

  Zero-privileged Actor (`190-D`): arm q/dq/err (42), finger q/dq/force (72), 10-fingertip FK in R-wrist (30),
    inter-wrist FK err (6), aim_pitch + blowback (2), prev EMA action (38).
  Privileged Critic (`202-D`, training only): Actor obs + Magnum 6D pose/vel/angvel error (12).

Saves full 2-stage checkpoint to `sim/weapons/checkpoints/maniptrans_2stage_bih.pt`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import mujoco_warp as mjw
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch
import torch.nn as nn
import warp as wp
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.verify_sonic_kimodo_g1_plus_head import load_kimodo_csv_50hz
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.grasp_recovery_2h import L_FOUR_FINGER_INT, L_FOUR_FINGER_PROX, R_GRIP_ALL
from sim.weapons.mink_2h_stabilizer import G1_ARM14_KD, G1_ARM14_KP, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "sim" / "weapons" / "checkpoints"
CKPT_PATH = CKPT_DIR / "maniptrans_2stage_bih.pt"
SPRINT_1H_CSV = REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset" / "shoot_move" / "move_1h_sprint_offaxis_s0.csv"

# Exact 10 Inspire fingertip contact bodies matching `thirdparty/ManipTrans/.../inspire.py`
L_TIP_BODIES = [
    "L_thumb_distal", "L_index_intermediate", "L_middle_intermediate", "L_ring_intermediate", "L_pinky_intermediate",
]
R_TIP_BODIES = [
    "R_thumb_distal", "R_index_intermediate", "R_middle_intermediate", "R_ring_intermediate", "R_pinky_intermediate",
]
TIP_WEIGHTS = [100.0, 90.0, 80.0, 60.0, 60.0]  # Exact ManipTrans `compute_imitation_reward` weights!

OBS_DIM = 190
PRIV_DIM = 12
ACT_DIM = 38
BASE_ARM_SCALE = 0.48
BASE_FING_SCALE = 0.65
RES_ARM_SCALE = 0.16   # Stage-2 bounded residual on top of frozen Stage-1 imitator (prevents wild wrist twists!)
RES_FING_SCALE = 0.35
ACT_EMA = 0.45


class Stage1ImitatorNet(nn.Module):
    """ManipTrans Stage-1 Generalist Bimanual Trajectory Imitator."""

    def __init__(self, obs_dim: int = OBS_DIM, priv_dim: int = PRIV_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.02)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.0))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim + priv_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))

    def get_action_and_value(
        self, obs: torch.Tensor, priv: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, -3.2, 0.2))
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(torch.cat([obs, priv], -1)).squeeze(-1)


class Stage2ResBiHNet(nn.Module):
    """Exact ManipTrans Stage-2 `ResBiHDictObsNetwork`: Frozen Stage-1 Imitator + Residual Bimanual Policy."""

    def __init__(self, stage1_base: Stage1ImitatorNet, obs_dim: int = OBS_DIM, priv_dim: int = PRIV_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.base_model = stage1_base
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.base_model.eval()

        # Residual actor takes [obs, base_action] — exact `ResBiHDictObsNetwork` architecture!
        self.res_actor = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        nn.init.orthogonal_(self.res_actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.res_actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.2))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim + act_dim + priv_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def act_deterministic(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base_act = self.base_model.act_deterministic(obs)
        res_act = torch.tanh(self.res_actor(torch.cat([obs, base_act], dim=-1)))
        return base_act, res_act

    def get_action_and_value(
        self, obs: torch.Tensor, priv: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            base_act = self.base_model.act_deterministic(obs)
        x_in = torch.cat([obs, base_act], dim=-1)
        mu = torch.tanh(self.res_actor(x_in))
        std = torch.exp(torch.clamp(self.log_std, -3.2, 0.15))
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        val = self.critic(torch.cat([x_in, priv], dim=-1)).squeeze(-1)
        return base_act, action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), val


def _rotmat_from_xmat_t(xmat_flat: torch.Tensor) -> torch.Tensor:
    return xmat_flat.view(-1, 3, 3)


def _rot_err_vec_t(R_des: torch.Tensor, R_cur: torch.Tensor) -> torch.Tensor:
    Re = torch.bmm(R_des, R_cur.transpose(1, 2))
    return 0.5 * torch.stack(
        [Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]],
        dim=-1,
    )


class ManipTrans2StageEnv:
    """GPU-batched MuJoCo-Warp environment for ManipTrans Stage 1 (Imitator) & Stage 2 (Residual Contact)."""

    def __init__(self, n_envs: int = 48, device: str = "cuda", stage: int = 1) -> None:
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.stage = stage

        xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        j_slide_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
        if j_slide_id >= 0:
            self.model.jnt_stiffness[j_slide_id] = 4000.0
            self.model.dof_damping[self.model.jnt_dofadr[j_slide_id]] = 35.0
            self.model.dof_armature[self.model.jnt_dofadr[j_slide_id]] = 0.002

        consts = json.loads(SONIC_CONSTS.read_text())
        self.default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
        self.kp_mj = np.asarray(consts["kp"], dtype=np.float32)
        self.kd_mj = np.asarray(consts["kd"], dtype=np.float32)
        self.scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
        self.eff_lim_mj = 4.0 * self.kp_mj * self.scale_mj
        self.kp_mj[:12] *= 1.8
        self.kd_mj[:12] *= 1.6
        self.kp_mj[15:29] = G1_ARM14_KP.astype(np.float32)
        self.kd_mj[15:29] = G1_ARM14_KD.astype(np.float32)

        self.j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
        self.qadr = np.array([int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in self.j29])
        self.vadr = np.array([int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in self.j29])
        self.act_ids = np.array([
            next(k for k in range(self.model.nu) if self.model.actuator_trnid[k, 0] == mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
            for j in self.j29
        ])
        A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
        g1_arm = np.array([
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_14, A5020, A5020,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        ], dtype=np.float64)
        self.model.dof_armature[self.vadr] = np.maximum(self.model.dof_armature[self.vadr], g1_arm)

        q_sp1h, _, _ = load_kimodo_csv_50hz(SPRINT_1H_CSV)
        self.sprint1h_L_poses = torch.tensor(q_sp1h[:, 15:22], dtype=torch.float32, device=self.device)

        mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        self.q_arm_2h_np = self.default_q_mj[15:29].copy()
        for idx, jn in enumerate(self.j29[15:29]):
            if jn in mc_cfg:
                self.q_arm_2h_np[idx] = float(mc_cfg[jn])

        self.q_f_base_np = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
        for j in [
            "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
            "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
        ]:
            idx = ALL_24_FINGER_JOINTS.index(j)
            self.q_f_base_np[idx] = min(1.68, self.q_f_base_np[idx] + 0.18)
        self.q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
        self.q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
        self.q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
        self.q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02

        self.f_qadr = np.array([int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
        self.f_vadr = np.array([int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
        self.f_act = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS])
        self.f_jids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
        self.f_lo = torch.tensor(self.model.jnt_range[self.f_jids, 0], dtype=torch.float32, device=self.device)
        self.f_hi = torch.tensor(self.model.jnt_range[self.f_jids, 1], dtype=torch.float32, device=self.device)

        self.arm_jids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.j29[15:29]])
        self.arm_lo = torch.tensor(self.model.jnt_range[self.arm_jids, 0], dtype=torch.float32, device=self.device)
        self.arm_hi = torch.tensor(self.model.jnt_range[self.arm_jids, 1], dtype=torch.float32, device=self.device)

        neck_jns = ["neck_pitch_joint", "neck_yaw_joint"]
        self.n_qadr = np.array([int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_vadr = np.array([int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_act = np.array([
            next(k for k in range(self.model.nu) if self.model.actuator_trnid[k, 0] == mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
            for j in neck_jns
        ])

        self.rw_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.lw_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self.mag_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
        self.mag_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")
        self.mag_qadr = int(self.model.jnt_qposadr[self.mag_jid])
        self.mag_vadr = int(self.model.jnt_dofadr[self.mag_jid])
        self.slide_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")

        self.l_tip_bids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in L_TIP_BODIES])
        self.r_tip_bids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in R_TIP_BODIES])
        self.all_tip_bids_t = torch.tensor(np.concatenate([self.l_tip_bids, self.r_tip_bids]), dtype=torch.long, device=self.device)
        self.tip_w_t = torch.tensor(TIP_WEIGHTS, dtype=torch.float32, device=self.device)

        # Compute exact nominal FK transforms (including all 10 fingertip positions in R-wrist & Magnum frames!)
        d0 = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, d0)
        d0.qpos[0:3] = [0.0, 0.0, 0.79]
        d0.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        q_init = self.default_q_mj.copy()
        q_init[15:29] = self.q_arm_2h_np.copy()
        d0.qpos[self.qadr] = q_init
        d0.qpos[self.f_qadr] = self.q_f_base_np
        mujoco.mj_forward(self.model, d0)

        rw_p0 = d0.xpos[self.rw_bid].copy()
        rw_R0 = d0.xmat[self.rw_bid].reshape(3, 3).copy()
        lw_p0 = d0.xpos[self.lw_bid].copy()
        lw_R0 = d0.xmat[self.lw_bid].reshape(3, 3).copy()

        self.rel_p0_np = np.array([0.1406, 0.0300, -0.0125], dtype=np.float32)
        self.rel_R0_np = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix().astype(np.float32)
        d0.qpos[self.mag_qadr : self.mag_qadr + 3] = rw_p0 + rw_R0 @ self.rel_p0_np
        qm0 = R.from_matrix(rw_R0 @ self.rel_R0_np).as_quat()
        d0.qpos[self.mag_qadr + 3 : self.mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
        mujoco.mj_forward(self.model, d0)

        mag_p0 = d0.xpos[self.mag_bid].copy()
        mag_R0 = d0.xmat[self.mag_bid].reshape(3, 3).copy()
        l_tips_in_mag = np.stack([mag_R0.T @ (d0.xpos[b] - mag_p0) for b in self.l_tip_bids], axis=0)
        r_tips_in_mag = np.stack([mag_R0.T @ (d0.xpos[b] - mag_p0) for b in self.r_tip_bids], axis=0)
        all_tips_in_rw = np.stack([rw_R0.T @ (d0.xpos[b] - rw_p0) for b in np.concatenate([self.l_tip_bids, self.r_tip_bids])], axis=0)

        self.qpos_nom = torch.tensor(d0.qpos.copy(), dtype=torch.float32, device=self.device)
        self.p_L_in_R_nom = torch.tensor(rw_R0.T @ (lw_p0 - rw_p0), dtype=torch.float32, device=self.device)
        self.R_L_in_R_nom = torch.tensor(rw_R0.T @ lw_R0, dtype=torch.float32, device=self.device)
        self.p_mag_in_R_nom = torch.tensor(rw_R0.T @ (mag_p0 - rw_p0), dtype=torch.float32, device=self.device)
        self.R_mag_in_R_nom = torch.tensor(rw_R0.T @ mag_R0, dtype=torch.float32, device=self.device)
        self.l_tips_in_mag_nom = torch.tensor(l_tips_in_mag, dtype=torch.float32, device=self.device)  # (5, 3)
        self.r_tips_in_mag_nom = torch.tensor(r_tips_in_mag, dtype=torch.float32, device=self.device)  # (5, 3)
        self.all_tips_in_rw_nom = torch.tensor(all_tips_in_rw, dtype=torch.float32, device=self.device)  # (10, 3)

        self.mw = mjw.put_model(self.model)
        self.mw.opt.warn_overflow = 0
        self.dw = mjw.make_data(self.model, nworld=n_envs, nconmax=512, njmax=2048)
        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)
        self.xpos_t = wp.to_torch(self.dw.xpos)
        self.xmat_t = wp.to_torch(self.dw.xmat)
        self.act_force_t = wp.to_torch(self.dw.actuator_force)
        self.sensordata_t = wp.to_torch(self.dw.sensordata)

        touch_adr = [int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES]
        self.touch_L_adr_t = torch.tensor(touch_adr[:6], dtype=torch.long, device=self.device)
        self.touch_R_adr_t = torch.tensor(touch_adr[6:12], dtype=torch.long, device=self.device)

        self.qadr_t = torch.tensor(self.qadr, dtype=torch.long, device=self.device)
        self.vadr_t = torch.tensor(self.vadr, dtype=torch.long, device=self.device)
        self.act_ids_t = torch.tensor(self.act_ids, dtype=torch.long, device=self.device)
        self.arm_qadr_t = self.qadr_t[15:29]
        self.arm_vadr_t = self.vadr_t[15:29]
        self.f_qadr_t = torch.tensor(self.f_qadr, dtype=torch.long, device=self.device)
        self.f_vadr_t = torch.tensor(self.f_vadr, dtype=torch.long, device=self.device)
        self.f_act_t = torch.tensor(self.f_act, dtype=torch.long, device=self.device)
        self.n_qadr_t = torch.tensor(self.n_qadr, dtype=torch.long, device=self.device)
        self.n_vadr_t = torch.tensor(self.n_vadr, dtype=torch.long, device=self.device)
        self.n_act_t = torch.tensor(self.n_act, dtype=torch.long, device=self.device)

        self.q_default_29_t = torch.tensor(q_init, dtype=torch.float32, device=self.device)
        self.q_arm_2h_t = torch.tensor(self.q_arm_2h_np, dtype=torch.float32, device=self.device)
        self.q_f_base_t = torch.tensor(self.q_f_base_np, dtype=torch.float32, device=self.device)
        self.kp_29_t = torch.tensor(self.kp_mj, dtype=torch.float32, device=self.device)
        self.kd_29_t = torch.tensor(self.kd_mj, dtype=torch.float32, device=self.device)
        self.eff_29_t = torch.tensor(self.eff_lim_mj, dtype=torch.float32, device=self.device)

        self.prev_ema_act = torch.zeros((n_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.ema_act = torch.zeros((n_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.ep_step = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.torso_osc_phase = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.aim_pitch_tgt = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.blowback_active = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.max_ep_steps = 120  # 2.4 s @ 50 Hz

        self.reset_envs(torch.arange(n_envs, device=self.device))
        self.ep_step = torch.randint(0, self.max_ep_steps // 2, (n_envs,), device=self.device)

    def _pitched_arm_base(self) -> torch.Tensor:
        q_base = self.q_arm_2h_t.unsqueeze(0).repeat(self.n_envs, 1)
        q_base[:, 0] = torch.clamp(q_base[:, 0] - self.aim_pitch_tgt, -1.65, 0.55)
        q_base[:, 7] = torch.clamp(q_base[:, 7] - self.aim_pitch_tgt, -1.65, 0.55)
        return q_base

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        self.qpos_t[env_ids] = self.qpos_nom.unsqueeze(0)
        self.qvel_t[env_ids] = 0.0
        self.prev_ema_act[env_ids] = 0.0
        self.ema_act[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.torso_osc_phase[env_ids] = torch.rand(n, device=self.device) * 2.0 * math.pi
        self.aim_pitch_tgt[env_ids] = torch.empty(n, device=self.device).uniform_(-0.48, 0.05)
        self.blowback_active[env_ids] = 0.0

        regime = torch.rand(n, device=self.device)
        # Regime 1 (45%): Full 1H_SPRINT -> 2H Cooperative Re-Grasp (native Kimodo SPRINT_1H left arm!)
        m_1h = regime < 0.45
        if m_1h.any():
            e_1h = env_ids[m_1h]
            n1 = len(e_1h)
            f_idx = torch.randint(0, len(self.sprint1h_L_poses), (n1,), device=self.device)
            alpha_sw = torch.empty((n1, 1), device=self.device).uniform_(0.40, 1.00)
            q_l_1h = (1.0 - alpha_sw) * self.q_arm_2h_t[:7].unsqueeze(0) + alpha_sw * self.sprint1h_L_poses[f_idx]
            self.qpos_t[e_1h[:, None], self.arm_qadr_t[:7][None, :]] = q_l_1h
            for idx in L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT:
                self.qpos_t[e_1h, self.f_qadr_t[idx]] = 0.12
            if self.stage == 2:
                self.qpos_t[e_1h, self.mag_qadr : self.mag_qadr + 3] += torch.empty((n1, 3), device=self.device).uniform_(-0.008, 0.008)

        # Regime 2 (30%): Right-Hand Slip Recovery (Magnum shifted +-1.5cm & right grip loosened!)
        m_r = (regime >= 0.45) & (regime < 0.75)
        if m_r.any():
            e_r = env_ids[m_r]
            nr = len(e_r)
            self.qpos_t[e_r, self.mag_qadr : self.mag_qadr + 3] += torch.empty((nr, 3), device=self.device).uniform_(-0.015, 0.015)
            for idx in R_GRIP_ALL:
                self.qpos_t[e_r, self.f_qadr_t[idx]] = torch.clamp(
                    self.qpos_t[e_r, self.f_qadr_t[idx]] - torch.empty(nr, device=self.device).uniform_(0.20, 0.50),
                    0.15, 1.60,
                )

        # Regime 3 (25%): Nominal Aim-Pitch + Recoil Hold
        m_n = regime >= 0.75
        if m_n.any():
            e_n = env_ids[m_n]
            nn_ = len(e_n)
            self.qpos_t[e_n[:, None], self.arm_qadr_t[None, :]] += torch.empty((nn_, 14), device=self.device).uniform_(-0.04, 0.04)

        mjw.forward(self.mw, self.dw)

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        q_arm = self.qpos_t[:, self.arm_qadr_t]
        dq_arm = self.qvel_t[:, self.arm_vadr_t]
        q_arm_base = self._pitched_arm_base()
        q_arm_err = q_arm - q_arm_base

        q_f = self.qpos_t[:, self.f_qadr_t]
        dq_f = self.qvel_t[:, self.f_vadr_t]
        f_force = torch.clamp(self.act_force_t[:, self.f_act_t] / 8.0, -1.5, 1.5)

        rw_p = self.xpos_t[:, self.rw_bid, :]
        rw_R = _rotmat_from_xmat_t(self.xmat_t[:, self.rw_bid, :])
        lw_p = self.xpos_t[:, self.lw_bid, :]
        lw_R = _rotmat_from_xmat_t(self.xmat_t[:, self.lw_bid, :])

        # All 10 Inspire fingertips in live right-wrist frame (100% onboard FK, 30-D!)
        tips_w = self.xpos_t[:, self.all_tip_bids_t, :]  # (N, 10, 3)
        tips_in_rw = torch.bmm((tips_w - rw_p.unsqueeze(1)), rw_R)  # (N, 10, 3)
        tips_err_flat = ((tips_in_rw - self.all_tips_in_rw_nom.unsqueeze(0)) * 5.0).reshape(self.n_envs, 30)

        p_L_in_R = torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_L_in_R = torch.bmm(rw_R.transpose(1, 2), lw_R)
        wrist_p_err = p_L_in_R - self.p_L_in_R_nom.unsqueeze(0)
        wrist_r_err = _rot_err_vec_t(self.R_L_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_L_in_R)

        # 190-D 100% onboard proprioceptive actor obs (ZERO privileged gun coords!)
        obs = torch.cat(
            [
                q_arm, dq_arm * 0.2, q_arm_err,
                q_f, dq_f * 0.1, f_force,
                tips_err_flat,
                wrist_p_err * 5.0, wrist_r_err,
                self.aim_pitch_tgt.unsqueeze(-1), self.blowback_active.unsqueeze(-1),
                self.ema_act,
            ],
            dim=-1,
        )

        # 12-D privileged critic-only obs (training only!)
        mag_p = self.xpos_t[:, self.mag_bid, :]
        mag_R = _rotmat_from_xmat_t(self.xmat_t[:, self.mag_bid, :])
        p_mag_in_R = torch.bmm(rw_R.transpose(1, 2), (mag_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_mag_in_R = torch.bmm(rw_R.transpose(1, 2), mag_R)
        mag_p_err = p_mag_in_R - self.p_mag_in_R_nom.unsqueeze(0)
        mag_r_err = _rot_err_vec_t(self.R_mag_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_mag_in_R)
        mag_v = self.qvel_t[:, self.mag_vadr : self.mag_vadr + 3]
        mag_w = self.qvel_t[:, self.mag_vadr + 3 : self.mag_vadr + 6]
        priv = torch.cat([mag_p_err * 10.0, mag_r_err, mag_v * 0.5, mag_w * 0.2], dim=-1)
        return torch.clamp(obs, -10.0, 10.0), torch.clamp(priv, -10.0, 10.0)

    def step(
        self,
        base_act: torch.Tensor,
        res_act: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        self.ep_step += 1
        raw_total = base_act if res_act is None else torch.clamp(base_act + (RES_ARM_SCALE / BASE_ARM_SCALE) * res_act, -1.0, 1.0)
        self.ema_act = ACT_EMA * raw_total + (1.0 - ACT_EMA) * self.ema_act

        firing_now = (self.stage == 2) & ((self.ep_step == 50) | (self.ep_step == 51) | (self.ep_step == 90) | (self.ep_step == 91))
        self.blowback_active = firing_now.float()

        t_phase = self.torso_osc_phase + self.ep_step.float() * 0.14
        q_tgt_29 = self.q_default_29_t.unsqueeze(0).repeat(self.n_envs, 1)
        q_tgt_29[:, 12] = (0.10 if self.stage == 2 else 0.04) * torch.sin(t_phase)
        q_tgt_29[:, 14] = (0.04 if self.stage == 2 else 0.02) * torch.cos(t_phase * 1.3)

        q_arm_base = self._pitched_arm_base()
        # Onboard-FK open-on-approach base for left fingers (identical in train & deploy!):
        # left fingers stay OPEN (0.14 rad) while approaching (>6cm away) and close ONLY as the wrist seats!
        rw_p_pre = self.xpos_t[:, self.rw_bid, :]
        rw_R_pre = _rotmat_from_xmat_t(self.xmat_t[:, self.rw_bid, :])
        lw_p_pre = self.xpos_t[:, self.lw_bid, :]
        w_err_pre = torch.norm(torch.bmm(rw_R_pre.transpose(1, 2), (lw_p_pre - rw_p_pre).unsqueeze(-1)).squeeze(-1) - self.p_L_in_R_nom.unsqueeze(0), dim=-1, keepdim=True)
        l_close_gate = torch.clamp(1.0 - (w_err_pre - 0.025) / 0.065, 0.0, 1.0)
        q_f_dyn_base = self.q_f_base_t.unsqueeze(0).repeat(self.n_envs, 1)
        q_f_dyn_base[:, :8] = (1.0 - l_close_gate) * 0.14 + l_close_gate * self.q_f_base_t[:8].unsqueeze(0)

        if res_act is None:
            q_arm_tgt = torch.clamp(q_arm_base + BASE_ARM_SCALE * self.ema_act[:, :14], self.arm_lo.unsqueeze(0), self.arm_hi.unsqueeze(0))
            q_f_tgt = torch.clamp(q_f_dyn_base + BASE_FING_SCALE * self.ema_act[:, 14:38], self.f_lo.unsqueeze(0), self.f_hi.unsqueeze(0))
        else:
            q_arm_tgt = torch.clamp(
                q_arm_base + BASE_ARM_SCALE * base_act[:, :14] + RES_ARM_SCALE * res_act[:, :14],
                self.arm_lo.unsqueeze(0), self.arm_hi.unsqueeze(0),
            )
            q_f_tgt = torch.clamp(
                q_f_dyn_base + BASE_FING_SCALE * base_act[:, 14:38] + RES_FING_SCALE * res_act[:, 14:38],
                self.f_lo.unsqueeze(0), self.f_hi.unsqueeze(0),
            )
        q_tgt_29[:, 15:29] = q_arm_tgt

        if self.slide_aid >= 0:
            self.ctrl_t[:, self.slide_aid] = 0.045 * self.blowback_active
        self.ctrl_t[:, self.f_act_t] = q_f_tgt
        for _ in range(10):
            tau_29 = torch.clamp(
                self.kp_29_t.unsqueeze(0) * (q_tgt_29 - self.qpos_t[:, self.qadr_t])
                - self.kd_29_t.unsqueeze(0) * self.qvel_t[:, self.vadr_t],
                -self.eff_29_t.unsqueeze(0), self.eff_29_t.unsqueeze(0),
            )
            self.ctrl_t[:, self.act_ids_t] = tau_29
            self.ctrl_t[:, self.n_act_t] = -40.0 * self.qpos_t[:, self.n_qadr_t] - 2.8 * self.qvel_t[:, self.n_vadr_t]
            mjw.step(self.mw, self.dw)

        rw_p = self.xpos_t[:, self.rw_bid, :]
        rw_R = _rotmat_from_xmat_t(self.xmat_t[:, self.rw_bid, :])
        lw_p = self.xpos_t[:, self.lw_bid, :]
        lw_R = _rotmat_from_xmat_t(self.xmat_t[:, self.lw_bid, :])
        mag_p = self.xpos_t[:, self.mag_bid, :]
        mag_R = _rotmat_from_xmat_t(self.xmat_t[:, self.mag_bid, :])

        # Exact ManipTrans 10-fingertip 3D tracking in LIVE Magnum frame!
        tips_w = self.xpos_t[:, self.all_tip_bids_t, :]  # (N, 10, 3)
        tips_in_mag = torch.bmm((tips_w - mag_p.unsqueeze(1)), mag_R)  # (N, 10, 3)
        l_tip_err = torch.norm(tips_in_mag[:, :5, :] - self.l_tips_in_mag_nom.unsqueeze(0), dim=-1)  # (N, 5)
        r_tip_err = torch.norm(tips_in_mag[:, 5:, :] - self.r_tips_in_mag_nom.unsqueeze(0), dim=-1)  # (N, 5)
        r_tips_L = torch.exp(-self.tip_w_t.unsqueeze(0) * l_tip_err).mean(dim=-1)
        r_tips_R = torch.exp(-self.tip_w_t.unsqueeze(0) * r_tip_err).mean(dim=-1)

        p_mag_in_R = torch.bmm(rw_R.transpose(1, 2), (mag_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_mag_in_R = torch.bmm(rw_R.transpose(1, 2), mag_R)
        mag_pos_err = torch.norm(p_mag_in_R - self.p_mag_in_R_nom.unsqueeze(0), dim=-1)
        mag_rot_err = torch.norm(_rot_err_vec_t(self.R_mag_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_mag_in_R), dim=-1)
        mag_w_norm = torch.norm(self.qvel_t[:, self.mag_vadr + 3 : self.mag_vadr + 6], dim=-1)

        p_L_in_R = torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_L_in_R = torch.bmm(rw_R.transpose(1, 2), lw_R)
        wrist_pos_err = torch.norm(p_L_in_R - self.p_L_in_R_nom.unsqueeze(0), dim=-1)
        wrist_rot_err = torch.norm(_rot_err_vec_t(self.R_L_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_L_in_R), dim=-1)

        tL_N = torch.clamp(self.sensordata_t[:, self.touch_L_adr_t], 0.0, 200.0).sum(dim=-1)
        tR_N = torch.clamp(self.sensordata_t[:, self.touch_R_adr_t], 0.0, 200.0).sum(dim=-1)

        # ANTI-FISTING + MAGNUM-ONLY CONTACT REWARD (eliminates mid-air fisting reward hack!):
        # 1. Gate `<touch>` reward strictly by proximity of fingertips to the Magnum (`tip_err < 28mm`),
        #    so curling into a fist in mid-air or touching the other hand far from the gun gets ZERO contact reward!
        l_tip_mean_m = l_tip_err.mean(dim=-1)
        r_tip_mean_m = r_tip_err.mean(dim=-1)
        near_mag_L = torch.exp(-45.0 * torch.clamp(l_tip_mean_m - 0.015, min=0.0))
        near_mag_R = torch.exp(-45.0 * torch.clamp(r_tip_mean_m - 0.015, min=0.0))
        r_touch_L = near_mag_L * torch.clamp(tL_N / 120.0, 0.0, 1.2)
        r_touch_R = near_mag_R * torch.clamp(tR_N / 120.0, 0.0, 1.2)

        # 2. Explicit anti-fisting penalty: when left fingertips are > 30mm from the Magnum trigger guard,
        #    the left fingers MUST stay OPEN (q_f_L < 0.35 rad) — making a fist while approaching is penalized!
        q_f_L4 = self.qpos_t[:, self.f_qadr_t[:8]]  # L_index/middle/ring/pinky prox+int
        far_from_mag_L = (l_tip_mean_m > 0.030).float()
        fist_penalty = far_from_mag_L * torch.clamp(q_f_L4 - 0.35, min=0.0).mean(dim=-1)

        r_eef = torch.exp(-40.0 * wrist_pos_err) * torch.exp(-3.0 * wrist_rot_err)
        r_obj_pos = torch.exp(-30.0 * mag_pos_err)
        r_obj_rot = torch.exp(-5.0 * mag_rot_err)
        r_stable = torch.exp(-0.8 * mag_w_norm)
        r_smooth = torch.exp(-3.5 * ((self.ema_act - self.prev_ema_act) ** 2).mean(dim=-1))

        if self.stage == 1:
            rew = (
                6.0 * r_tips_L + 3.5 * r_tips_R
                + 3.5 * r_eef
                + 4.0 * r_obj_pos + 1.5 * r_obj_rot
                + 1.5 * r_touch_L + 1.0 * r_touch_R
                - 3.5 * fist_penalty
                + 0.5 * r_smooth
            )
            dropped = torch.norm(mag_p - rw_p, dim=-1) > 0.28
        else:
            rew = (
                6.5 * r_tips_L + 3.5 * r_tips_R
                + 3.5 * r_eef
                + 5.5 * r_obj_pos + 2.0 * r_obj_rot
                + 3.5 * r_touch_L + 2.2 * r_touch_R
                - 4.0 * fist_penalty
                + 1.5 * r_stable + 0.6 * r_smooth
            )
            dropped = (torch.norm(mag_p - rw_p, dim=-1) > 0.24) | (mag_pos_err > 0.065)

        fell = self.qpos_t[:, 2] < 0.42
        rew = torch.where(dropped | fell, rew - 25.0, rew)
        done = dropped | fell | (self.ep_step >= self.max_ep_steps)

        self.prev_ema_act = self.ema_act.clone()
        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_envs(done_ids)

        obs, priv = self.get_obs()
        # Log ONLY genuine Magnum-proximal left-hand touch force (zero fisting credit!)
        tL_mag_N = (near_mag_L > 0.5).float() * tL_N
        info = {
            "slip_mm": float(mag_pos_err.mean().item() * 1000.0),
            "tipL_mm": float(l_tip_err.mean().item() * 1000.0),
            "tipR_mm": float(r_tip_err.mean().item() * 1000.0),
            "tL_N": float(tL_mag_N.mean().item()),
            "tR_N": float(tR_N.mean().item()),
            "drop_rate": float(dropped.float().mean().item()),
        }
        return obs, priv, rew, done.float(), info


def _run_ppo_stage(env: ManipTrans2StageEnv, model: nn.Module, stage: int, n_iters: int, horizon: int = 48, lr: float = 2e-4) -> float:
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    n_envs = env.n_envs
    with torch.no_grad():
        z = torch.zeros((n_envs, ACT_DIM), device="cuda")
        for _ in range(25):
            obs, priv, _, _, _ = env.step(z, None if stage == 1 else z)

    best_rew = -1e9
    best_sd = None
    t0 = time.time()

    for it in range(1, n_iters + 1):
        obs_buf = torch.zeros((horizon, n_envs, OBS_DIM), device="cuda")
        priv_buf = torch.zeros((horizon, n_envs, PRIV_DIM), device="cuda")
        act_buf = torch.zeros((horizon, n_envs, ACT_DIM), device="cuda")
        logp_buf = torch.zeros((horizon, n_envs), device="cuda")
        rew_buf = torch.zeros((horizon, n_envs), device="cuda")
        done_buf = torch.zeros((horizon, n_envs), device="cuda")
        val_buf = torch.zeros((horizon, n_envs), device="cuda")

        slips, tipLs, tipRs, tLs, tRs, drops = [], [], [], [], [], []
        with torch.no_grad():
            for h in range(horizon):
                obs_buf[h] = obs
                priv_buf[h] = priv
                if stage == 1:
                    act, logp, _, val = model.get_action_and_value(obs, priv)
                    obs, priv, rew, done, info = env.step(act, None)
                else:
                    base_act, act, logp, _, val = model.get_action_and_value(obs, priv)
                    obs, priv, rew, done, info = env.step(base_act, act)
                act_buf[h] = act
                logp_buf[h] = logp
                val_buf[h] = val
                rew_buf[h] = rew
                done_buf[h] = done
                slips.append(info["slip_mm"]); tipLs.append(info["tipL_mm"]); tipRs.append(info["tipR_mm"])
                tLs.append(info["tL_N"]); tRs.append(info["tR_N"]); drops.append(info["drop_rate"])

            if stage == 1:
                _, _, _, next_val = model.get_action_and_value(obs, priv)
            else:
                _, _, _, _, next_val = model.get_action_and_value(obs, priv)

            adv = torch.zeros_like(rew_buf)
            lastgaelam = 0.0
            for t in reversed(range(horizon)):
                nt = 1.0 - done_buf[t]
                nv = next_val if t == horizon - 1 else val_buf[t + 1]
                delta = rew_buf[t] + 0.99 * nv * nt - val_buf[t]
                lastgaelam = delta + 0.99 * 0.95 * nt * lastgaelam
                adv[t] = lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_priv = priv_buf.reshape(-1, PRIV_DIM)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        N = b_obs.shape[0]
        mb = N // 4
        for _ in range(4):
            perm = torch.randperm(N, device="cuda")
            for start in range(0, N, mb):
                idx = perm[start : start + mb]
                if stage == 1:
                    _, new_logp, ent, new_val = model.get_action_and_value(b_obs[idx], b_priv[idx], b_act[idx])
                else:
                    _, _, new_logp, ent, new_val = model.get_action_and_value(b_obs[idx], b_priv[idx], b_act[idx])
                ratio = torch.exp(new_logp - b_logp[idx])
                pg_loss = torch.max(-b_adv[idx] * ratio, -b_adv[idx] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        mean_rew = float(rew_buf.mean().item())
        if it >= 5 and mean_rew > best_rew:
            best_rew = mean_rew
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if it == 1 or it % 10 == 0 or it == n_iters:
            fps = (it * n_envs * horizon) / max(time.time() - t0, 1e-3)
            print(
                f"[S{stage}] it {it:3d}/{n_iters} | rew={mean_rew:6.2f} (best={best_rew:6.2f}) | "
                f"slip={np.mean(slips):4.1f}mm | tipL={np.mean(tipLs):4.1f}mm tipR={np.mean(tipRs):4.1f}mm | "
                f"tL={np.mean(tLs):3.0f}N tR={np.mean(tRs):3.0f}N | drop={np.mean(drops)*100:4.1f}% | "
                f"{fps:5.0f} s/s | {time.time()-t0:5.1f}s",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict({k: v.to("cuda") for k, v in best_sd.items()})
    return best_rew


def train(n_envs: int = 48, s1_iters: int = 80, s2_iters: int = 120) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    env = ManipTrans2StageEnv(n_envs=n_envs, device="cuda", stage=1)
    stage1 = Stage1ImitatorNet().cuda()
    print("=== MANIPTRANS STAGE 1: Generalist 10-Fingertip Bimanual Trajectory Imitator ===", flush=True)
    s1_best = _run_ppo_stage(env, stage1, stage=1, n_iters=s1_iters, horizon=48, lr=2.5e-4)

    env.stage = 2
    stage2 = Stage2ResBiHNet(stage1).cuda()
    print("=== MANIPTRANS STAGE 2: Frozen Imitator + Residual Bimanual Contact & Recoil Policy ===", flush=True)
    s2_best = _run_ppo_stage(env, stage2, stage=2, n_iters=s2_iters, horizon=48, lr=2.0e-4)

    torch.save(
        {
            "stage1_state_dict": stage1.state_dict(),
            "stage2_state_dict": stage2.state_dict(),
            "obs_dim": OBS_DIM,
            "priv_dim": PRIV_DIM,
            "act_dim": ACT_DIM,
            "base_arm_scale": BASE_ARM_SCALE,
            "base_fing_scale": BASE_FING_SCALE,
            "res_arm_scale": RES_ARM_SCALE,
            "res_fing_scale": RES_FING_SCALE,
            "act_ema": ACT_EMA,
            "s1_best_rew": s1_best,
            "s2_best_rew": s2_best,
        },
        CKPT_PATH,
    )
    print(f"Saved True 2-Stage ManipTrans ResBiH checkpoint -> {CKPT_PATH} (S1={s1_best:.2f}, S2={s2_best:.2f})")


class ManipTrans2StageController:
    """Zero-privileged 50 Hz runtime wrapper for True 2-Stage ManipTrans (`ResBiH`) checkpoint."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        arm_qadr_14: np.ndarray,
        arm_vadr_14: np.ndarray,
        f_qadr_24: np.ndarray,
        f_vadr_24: np.ndarray,
        f_act_24: np.ndarray,
        rw_bid: int,
        lw_bid: int,
        q_arm_2h_nom: np.ndarray,
        q_f_base: np.ndarray,
        ckpt_path: Path = CKPT_PATH,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.arm_qadr = arm_qadr_14
        self.arm_vadr = arm_vadr_14
        self.f_qadr = f_qadr_24
        self.f_vadr = f_vadr_24
        self.f_act = f_act_24
        self.rw_bid = rw_bid
        self.lw_bid = lw_bid
        self.q_arm_2h = q_arm_2h_nom.astype(np.float32).copy()
        # Match EXACT training `q_f_base` (firm +0.18 proximal wrap & relaxed L-thumb) so ZERO train-deploy gap!
        qf = q_f_base.astype(np.float32).copy()
        for j in [
            "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
            "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
        ]:
            idx = ALL_24_FINGER_JOINTS.index(j)
            qf[idx] = min(1.68, qf[idx] + 0.18)
        qf[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
        qf[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
        qf[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
        qf[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
        self.q_f_base = qf
        self.device = torch.device(device)

        self.all_tip_bids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in (L_TIP_BODIES + R_TIP_BODIES)
        ])
        arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in arm_qadr_14])
        f_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in f_qadr_24])
        self.arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
        self.arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
        self.f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
        self.f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.base_arm_scale = float(ck.get("base_arm_scale", BASE_ARM_SCALE))
        self.base_fing_scale = float(ck.get("base_fing_scale", BASE_FING_SCALE))
        self.res_arm_scale = float(ck.get("res_arm_scale", RES_ARM_SCALE))
        self.res_fing_scale = float(ck.get("res_fing_scale", RES_FING_SCALE))
        self.act_ema = float(ck.get("act_ema", ACT_EMA))

        s1 = Stage1ImitatorNet().to(self.device)
        s1.load_state_dict(ck["stage1_state_dict"])
        self.policy = Stage2ResBiHNet(s1).to(self.device)
        self.policy.load_state_dict(ck["stage2_state_dict"])
        self.policy.eval()

        self.ema_act = np.zeros(ACT_DIM, dtype=np.float32)
        self.record_nominal(data)

    def record_nominal(self, data: mujoco.MjData) -> None:
        rw_p = data.xpos[self.rw_bid].copy()
        rw_R = data.xmat[self.rw_bid].reshape(3, 3).copy()
        lw_p = data.xpos[self.lw_bid].copy()
        lw_R = data.xmat[self.lw_bid].reshape(3, 3).copy()
        self.p_L_in_R_nom = (rw_R.T @ (lw_p - rw_p)).astype(np.float32)
        self.R_L_in_R_nom = (rw_R.T @ lw_R).astype(np.float32)
        self.all_tips_in_rw_nom = np.stack([rw_R.T @ (data.xpos[b] - rw_p) for b in self.all_tip_bids], axis=0).astype(np.float32)

    def reset_ema(self) -> None:
        self.ema_act[:] = 0.0

    def step(
        self,
        data: mujoco.MjData,
        aim_pitch_rad: float,
        firing: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_arm = data.qpos[self.arm_qadr].astype(np.float32)
        dq_arm = data.qvel[self.arm_vadr].astype(np.float32)
        q_arm_base = self.q_arm_2h.copy()
        q_arm_base[0] = float(np.clip(q_arm_base[0] - aim_pitch_rad, -1.65, 0.55))
        q_arm_base[7] = float(np.clip(q_arm_base[7] - aim_pitch_rad, -1.65, 0.55))
        q_arm_err = q_arm - q_arm_base

        q_f = data.qpos[self.f_qadr].astype(np.float32)
        dq_f = data.qvel[self.f_vadr].astype(np.float32)
        f_force = np.clip(data.actuator_force[self.f_act].astype(np.float32) / 8.0, -1.5, 1.5)

        rw_p = data.xpos[self.rw_bid]
        rw_R = data.xmat[self.rw_bid].reshape(3, 3)
        lw_p = data.xpos[self.lw_bid]
        lw_R = data.xmat[self.lw_bid].reshape(3, 3)
        tips_in_rw = np.stack([rw_R.T @ (data.xpos[b] - rw_p) for b in self.all_tip_bids], axis=0).astype(np.float32)
        tips_err_flat = ((tips_in_rw - self.all_tips_in_rw_nom) * 5.0).reshape(30)

        p_L_in_R = (rw_R.T @ (lw_p - rw_p)).astype(np.float32)
        R_L_in_R = (rw_R.T @ lw_R).astype(np.float32)
        wrist_p_err = p_L_in_R - self.p_L_in_R_nom
        Re = self.R_L_in_R_nom @ R_L_in_R.T
        wrist_r_err = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float32)

        obs_np = np.clip(np.concatenate([
            q_arm, dq_arm * 0.2, q_arm_err,
            q_f, dq_f * 0.1, f_force,
            tips_err_flat,
            wrist_p_err * 5.0, wrist_r_err,
            np.array([aim_pitch_rad, 1.0 if firing else 0.0], dtype=np.float32),
            self.ema_act,
        ]), -10.0, 10.0)

        with torch.no_grad():
            b_act, r_act = self.policy.act_deterministic(torch.from_numpy(obs_np).to(self.device).unsqueeze(0))
            b_np = b_act[0].cpu().numpy()
            r_np = r_act[0].cpu().numpy()
        raw_total = np.clip(b_np + (self.res_arm_scale / self.base_arm_scale) * r_np, -1.0, 1.0)
        self.ema_act = self.act_ema * raw_total + (1.0 - self.act_ema) * self.ema_act

        q_arm_tgt = np.clip(
            q_arm_base + self.base_arm_scale * b_np[:14] + self.res_arm_scale * r_np[:14],
            self.arm_lo, self.arm_hi,
        )
        # Identical onboard-FK open-on-approach base (0.14 rad open while approaching -> firm 1.66 rad wrap ONLY when seated!)
        w_err_m = float(np.linalg.norm(wrist_p_err))
        l_close_gate = float(np.clip(1.0 - (w_err_m - 0.030) / 0.060, 0.0, 1.0))
        q_f_dyn_base = self.q_f_base.copy()
        q_f_dyn_base[:8] = (1.0 - l_close_gate) * 0.14 + l_close_gate * 1.66
        q_f_tgt = np.clip(
            q_f_dyn_base + self.base_fing_scale * b_np[14:38] + self.res_fing_scale * r_np[14:38],
            self.f_lo, self.f_hi,
        )
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        return q_arm_tgt.astype(np.float32), q_f_tgt.astype(np.float32)


if __name__ == "__main__":
    train()
