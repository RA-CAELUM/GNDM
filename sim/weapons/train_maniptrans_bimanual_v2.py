#!/usr/bin/env python3
"""Train ManipTrans + SimDuoReal Cooperative Bimanual 1H<->2H Re-Grasp, Aiming & Recoil-Recovery Policy (V2).

GPU-batched MuJoCo-Warp Asymmetric Actor-Critic (`160-D` zero-privileged actor, `172-D` critic, `38-D` residual):
  - Actor (100% onboard proprioception + tactile, ZERO privileged gun pose):
      * 14 arm q, 14 arm dq, 14 arm err vs pitched 2H base (42)
      * 24 Inspire finger q, 24 finger dq, 24 finger actuator force (72)
      * 6 inter-wrist FK pose error (p_L_in_R, R_L_in_R) (6)
      * 2 aiming pitch target & blowback phase (2)
      * 38 previous EMA residual action (38)  -> total 160-D
  - Critic (training only): Actor obs + 12-D privileged Magnum pose/vel/angvel error -> 172-D
  - Action (38-D): Bounded EMA residual on 14 arm joints (`±0.45 rad`) + 24 Inspire finger joints (`±0.65 rad`)
    using the EXACT deployment critically-damped `G1_ARM14_KP / KD` gains so there is ZERO train-deploy gap!
  - 3 Cooperative Bimanual Regimes:
      1. 1H_SPRINT -> 2H Cooperative Re-Grasp (40%): Left arm initialized from native Kimodo `SPRINT_1H`
         wide swing poses (fingers open), Magnum held 1H in right hand with ±1.2cm slip -> both hands
         cooperate to meet, seat, and clamp!
      2. Right-Hand Slip Recovery (30%): Magnum shifted ±1.8cm & right fingers loosened while left hand
         is near/on trigger guard -> left hand stabilizes while right hand cooperatively re-seats & clamps!
      3. Aim-Snap & 41mm Blowback Recoil Recovery (30%): Randomized target pitch + real 41mm slide
         blowback kicks + torso oscillation -> teaches snappy aim recovery & ironclad bilateral grip!

Saves checkpoint to `sim/weapons/checkpoints/maniptrans_bimanual_v2.pt`.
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
from sim.weapons.grasp_recovery_2h import L_ALL_IDXS, L_FOUR_FINGER_INT, L_FOUR_FINGER_PROX, R_GRIP_ALL
from sim.weapons.mink_2h_stabilizer import G1_ARM14_KD, G1_ARM14_KP
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "sim" / "weapons" / "checkpoints"
CKPT_PATH = CKPT_DIR / "maniptrans_bimanual_v2.pt"
SPRINT_1H_CSV = REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset" / "shoot_move" / "move_1h_sprint_offaxis_s0.csv"

ARM_RES_SCALE = 0.45   # rad for 14 arm joints (L 7 + R 7) — wide enough for full 1H->2H cooperative meet!
FING_RES_SCALE = 0.65  # rad for 24 Inspire DFQ finger joints (L 12 + R 12)
ACT_EMA = 0.45


class ManipTransBimanualV2Policy(nn.Module):
    """Asymmetric Actor-Critic for Cooperative Bimanual Re-Grasp, Aiming & Recoil Recovery."""

    def __init__(self, obs_dim: int = 160, priv_dim: int = 12, act_dim: int = 38) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.priv_dim = priv_dim
        self.act_dim = act_dim

        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.0))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim + priv_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))

    def get_action_and_value(
        self, obs: torch.Tensor, priv: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.25))
        dist = torch.distributions.Normal(mu, std)
        if action is None:
            action = torch.clamp(dist.sample(), -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        val = self.critic(torch.cat([obs, priv], dim=-1)).squeeze(-1)
        return action, log_prob, entropy, val


def _rotmat_from_xmat_t(xmat_flat: torch.Tensor) -> torch.Tensor:
    return xmat_flat.view(-1, 3, 3)


def _rot_err_vec_t(R_des: torch.Tensor, R_cur: torch.Tensor) -> torch.Tensor:
    Re = torch.bmm(R_des, R_cur.transpose(1, 2))
    return 0.5 * torch.stack(
        [Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]],
        dim=-1,
    )


class ManipTransBimanualV2Env:
    """GPU-batched MuJoCo-Warp environment for cooperative 1H<->2H re-grasp + recoil/aim recovery."""

    def __init__(self, n_envs: int = 64, device: str = "cuda") -> None:
        self.n_envs = n_envs
        self.device = torch.device(device)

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
        # Keep legs rock-steady during upper-body bimanual manipulation training (deployment legs are driven by SONIC!)
        self.kp_mj[:12] *= 1.8
        self.kd_mj[:12] *= 1.5
        # Match EXACT deployment critically-damped arm impedance gains!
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

        # Load native Kimodo SPRINT_1H left-arm poses for realistic 1H->2H re-grasp initializations!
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

        self.qpos_nom = torch.tensor(d0.qpos.copy(), dtype=torch.float32, device=self.device)
        self.p_L_in_R_nom = torch.tensor(rw_R0.T @ (lw_p0 - rw_p0), dtype=torch.float32, device=self.device)
        self.R_L_in_R_nom = torch.tensor(rw_R0.T @ lw_R0, dtype=torch.float32, device=self.device)
        self.p_mag_in_R_nom = torch.tensor(rw_R0.T @ (d0.xpos[self.mag_bid] - rw_p0), dtype=torch.float32, device=self.device)
        self.R_mag_in_R_nom = torch.tensor(rw_R0.T @ d0.xmat[self.mag_bid].reshape(3, 3), dtype=torch.float32, device=self.device)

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

        from sim.weapons.mink_2h_stabilizer import TOUCH_SENSOR_NAMES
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

        self.l4_idxs_t = torch.tensor(L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT, dtype=torch.long, device=self.device)
        self.r_grip_t = torch.tensor(R_GRIP_ALL, dtype=torch.long, device=self.device)
        self.l_all_t = torch.tensor(L_ALL_IDXS, dtype=torch.long, device=self.device)

        self.prev_res_act = torch.zeros((n_envs, 38), dtype=torch.float32, device=self.device)
        self.ema_res_act = torch.zeros((n_envs, 38), dtype=torch.float32, device=self.device)
        self.ep_step = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.torso_osc_phase = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.aim_pitch_tgt = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.blowback_active = torch.zeros(n_envs, dtype=torch.float32, device=self.device)
        self.max_ep_steps = 120  # 2.4 s @ 50 Hz

        self.reset_envs(torch.arange(n_envs, device=self.device))
        # Stagger episode timers so it 1 matches steady-state distribution (no artificial reset-only it 1 spike!)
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
        self.prev_res_act[env_ids] = 0.0
        self.ema_res_act[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.torso_osc_phase[env_ids] = torch.rand(n, device=self.device) * 2.0 * math.pi
        # Randomized aiming pitch (-0.50 = level horizontal aim, 0.0 = nominal high ready)
        self.aim_pitch_tgt[env_ids] = torch.empty(n, device=self.device).uniform_(-0.50, 0.08)
        self.blowback_active[env_ids] = 0.0

        regime = torch.rand(n, device=self.device)
        # Regime 1 (40%): FULL 1H_SPRINT -> 2H Cooperative Re-Grasp (native Kimodo SPRINT_1H left arm!)
        m_1h = regime < 0.40
        if m_1h.any():
            e_1h = env_ids[m_1h]
            n1 = len(e_1h)
            f_idx = torch.randint(0, len(self.sprint1h_L_poses), (n1,), device=self.device)
            # Blend 50-100% into real SPRINT_1H left-arm swing pose + open left fingers!
            alpha_sw = torch.empty((n1, 1), device=self.device).uniform_(0.50, 1.00)
            q_l_1h = (1.0 - alpha_sw) * self.q_arm_2h_t[:7].unsqueeze(0) + alpha_sw * self.sprint1h_L_poses[f_idx]
            self.qpos_t[e_1h[:, None], self.arm_qadr_t[:7][None, :]] = q_l_1h
            for idx in L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT:
                self.qpos_t[e_1h, self.f_qadr_t[idx]] = 0.12
            # Small realistic 1H carry slip in right hand (±1.0cm)
            self.qpos_t[e_1h, self.mag_qadr : self.mag_qadr + 3] += torch.empty((n1, 3), device=self.device).uniform_(-0.010, 0.010)

        # Regime 2 (30%): Right-Hand Slip Recovery (Magnum shifted ±1.8cm & right fingers loosened!)
        m_r = (regime >= 0.40) & (regime < 0.70)
        if m_r.any():
            e_r = env_ids[m_r]
            nr = len(e_r)
            self.qpos_t[e_r, self.mag_qadr : self.mag_qadr + 3] += torch.empty((nr, 3), device=self.device).uniform_(-0.018, 0.018)
            for idx in R_GRIP_ALL:
                self.qpos_t[e_r, self.f_qadr_t[idx]] = torch.clamp(
                    self.qpos_t[e_r, self.f_qadr_t[idx]] - torch.empty(nr, device=self.device).uniform_(0.25, 0.60),
                    0.10, 1.60,
                )

        # Regime 3 (30%): Snappy Aim-Pitch & Blowback Recoil Recovery
        m_n = regime >= 0.70
        if m_n.any():
            e_n = env_ids[m_n]
            nn_ = len(e_n)
            self.qpos_t[e_n[:, None], self.arm_qadr_t[None, :]] += torch.empty((nn_, 14), device=self.device).uniform_(-0.06, 0.06)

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

        p_L_in_R = torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_L_in_R = torch.bmm(rw_R.transpose(1, 2), lw_R)
        wrist_p_err = p_L_in_R - self.p_L_in_R_nom.unsqueeze(0)
        wrist_r_err = _rot_err_vec_t(self.R_L_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_L_in_R)

        # 160-D 100% onboard proprioceptive actor obs (ZERO privileged gun coords!)
        obs = torch.cat(
            [
                q_arm, dq_arm * 0.2, q_arm_err,
                q_f, dq_f * 0.1, f_force,
                wrist_p_err * 5.0, wrist_r_err,
                self.aim_pitch_tgt.unsqueeze(-1), self.blowback_active.unsqueeze(-1),
                self.ema_res_act,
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

    def step(self, res_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        self.ep_step += 1
        self.ema_res_act = ACT_EMA * res_act + (1.0 - ACT_EMA) * self.ema_res_act

        # Periodic 41mm blowback slide kicks at t=1.0s and t=1.8s (teaches snappy recoil aim recovery!)
        firing_now = (self.ep_step == 50) | (self.ep_step == 51) | (self.ep_step == 90) | (self.ep_step == 91)
        self.blowback_active = firing_now.float()

        # Torso/waist oscillation simulating dynamic walking/strafing inertia
        t_phase = self.torso_osc_phase + self.ep_step.float() * 0.16
        q_tgt_29 = self.q_default_29_t.unsqueeze(0).repeat(self.n_envs, 1)
        q_tgt_29[:, 12] = 0.10 * torch.sin(t_phase)
        q_tgt_29[:, 14] = 0.05 * torch.cos(t_phase * 1.3)

        q_arm_base = self._pitched_arm_base()
        q_arm_tgt = torch.clamp(
            q_arm_base + ARM_RES_SCALE * self.ema_res_act[:, :14],
            self.arm_lo.unsqueeze(0),
            self.arm_hi.unsqueeze(0),
        )
        q_tgt_29[:, 15:29] = q_arm_tgt
        q_f_tgt = torch.clamp(
            self.q_f_base_t.unsqueeze(0) + FING_RES_SCALE * self.ema_res_act[:, 14:38],
            self.f_lo.unsqueeze(0),
            self.f_hi.unsqueeze(0),
        )

        if self.slide_aid >= 0:
            self.ctrl_t[:, self.slide_aid] = 0.045 * self.blowback_active
        self.ctrl_t[:, self.f_act_t] = q_f_tgt
        for _ in range(10):
            tau_29 = torch.clamp(
                self.kp_29_t.unsqueeze(0) * (q_tgt_29 - self.qpos_t[:, self.qadr_t])
                - self.kd_29_t.unsqueeze(0) * self.qvel_t[:, self.vadr_t],
                -self.eff_29_t.unsqueeze(0),
                self.eff_29_t.unsqueeze(0),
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

        p_mag_in_R = torch.bmm(rw_R.transpose(1, 2), (mag_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_mag_in_R = torch.bmm(rw_R.transpose(1, 2), mag_R)
        mag_pos_err = torch.norm(p_mag_in_R - self.p_mag_in_R_nom.unsqueeze(0), dim=-1)
        mag_rot_err = torch.norm(_rot_err_vec_t(self.R_mag_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_mag_in_R), dim=-1)

        p_L_in_R = torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1)
        R_L_in_R = torch.bmm(rw_R.transpose(1, 2), lw_R)
        wrist_pos_err = torch.norm(p_L_in_R - self.p_L_in_R_nom.unsqueeze(0), dim=-1)
        wrist_rot_err = torch.norm(_rot_err_vec_t(self.R_L_in_R_nom.unsqueeze(0).expand(self.n_envs, -1, -1), R_L_in_R), dim=-1)

        # Muzzle angular velocity stability reward (snappy recoil recovery!)
        mag_w_norm = torch.norm(self.qvel_t[:, self.mag_vadr + 3 : self.mag_vadr + 6], dim=-1)

        # Real onboard Inspire <touch> sensor sums (exact same sensors used at deployment!)
        tL_N = torch.clamp(self.sensordata_t[:, self.touch_L_adr_t], 0.0, 200.0).sum(dim=-1)
        tR_N = torch.clamp(self.sensordata_t[:, self.touch_R_adr_t], 0.0, 200.0).sum(dim=-1)

        r_obj_pos = torch.exp(-28.0 * mag_pos_err)
        r_obj_rot = torch.exp(-4.5 * mag_rot_err)
        r_wrist_2h = torch.exp(-16.0 * wrist_pos_err) * torch.exp(-2.0 * wrist_rot_err) - 2.5 * wrist_pos_err
        r_touch_L = torch.clamp(tL_N / 120.0, 0.0, 1.2)
        r_touch_R = torch.clamp(tR_N / 120.0, 0.0, 1.2)
        r_muzzle_stable = torch.exp(-0.6 * mag_w_norm)
        r_res_norm = torch.exp(-1.0 * (self.ema_res_act ** 2).mean(dim=-1))
        r_act_rate = torch.exp(-3.0 * ((self.ema_res_act - self.prev_res_act) ** 2).mean(dim=-1))

        rew = (
            5.0 * r_obj_pos
            + 1.8 * r_obj_rot
            + 3.5 * r_wrist_2h
            + 2.8 * r_touch_L
            + 2.0 * r_touch_R
            + 1.2 * r_muzzle_stable
            + 0.3 * r_res_norm
            + 0.4 * r_act_rate
        )

        dropped = torch.norm(mag_p - rw_p, dim=-1) > 0.30
        fell = self.qpos_t[:, 2] < 0.40
        rew = torch.where(dropped | fell, rew - 18.0, rew)
        done = dropped | fell | (self.ep_step >= self.max_ep_steps)

        self.prev_res_act = self.ema_res_act.clone()
        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if len(done_ids) > 0:
            self.reset_envs(done_ids)

        obs, priv = self.get_obs()
        info = {
            "slip_mm": float(mag_pos_err.mean().item() * 1000.0),
            "wrist_err_mm": float(wrist_pos_err.mean().item() * 1000.0),
            "drop_rate": float(dropped.float().mean().item()),
            "tL_N": float(tL_N.mean().item()),
            "tR_N": float(tR_N.mean().item()),
        }
        return obs, priv, rew, done.float(), info


def train(n_envs: int = 48, n_iters: int = 100, horizon: int = 48) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    env = ManipTransBimanualV2Env(n_envs=n_envs, device="cuda")
    policy = ManipTransBimanualV2Policy(obs_dim=160, priv_dim=12, act_dim=38).cuda()
    opt = torch.optim.Adam(policy.parameters(), lr=2e-4)

    # 30-step zero-action warmup to reach steady state before it 1
    with torch.no_grad():
        z_act = torch.zeros((n_envs, 38), device="cuda")
        for _ in range(30):
            obs, priv, _, _, _ = env.step(z_act)
    best_rew = -1e9
    t0 = time.time()

    for it in range(1, n_iters + 1):
        obs_buf = torch.zeros((horizon, n_envs, 160), device="cuda")
        priv_buf = torch.zeros((horizon, n_envs, 12), device="cuda")
        act_buf = torch.zeros((horizon, n_envs, 38), device="cuda")
        logp_buf = torch.zeros((horizon, n_envs), device="cuda")
        rew_buf = torch.zeros((horizon, n_envs), device="cuda")
        done_buf = torch.zeros((horizon, n_envs), device="cuda")
        val_buf = torch.zeros((horizon, n_envs), device="cuda")

        slips, werrs, drops, tLs, tRs = [], [], [], [], []
        with torch.no_grad():
            for h in range(horizon):
                obs_buf[h] = obs
                priv_buf[h] = priv
                act, logp, _, val = policy.get_action_and_value(obs, priv)
                act_buf[h] = act
                logp_buf[h] = logp
                val_buf[h] = val
                obs, priv, rew, done, info = env.step(act)
                rew_buf[h] = rew
                done_buf[h] = done
                slips.append(info["slip_mm"])
                werrs.append(info["wrist_err_mm"])
                drops.append(info["drop_rate"])
                tLs.append(info["tL_N"])
                tRs.append(info["tR_N"])

            _, _, _, next_val = policy.get_action_and_value(obs, priv)
            adv = torch.zeros_like(rew_buf)
            lastgaelam = 0.0
            for t in reversed(range(horizon)):
                next_nonterm = 1.0 - done_buf[t]
                next_v = next_val if t == horizon - 1 else val_buf[t + 1]
                delta = rew_buf[t] + 0.99 * next_v * next_nonterm - val_buf[t]
                lastgaelam = delta + 0.99 * 0.95 * next_nonterm * lastgaelam
                adv[t] = lastgaelam
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, 160)
        b_priv = priv_buf.reshape(-1, 12)
        b_act = act_buf.reshape(-1, 38)
        b_logp = logp_buf.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        N = b_obs.shape[0]
        mb = N // 4
        for _ in range(4):
            perm = torch.randperm(N, device="cuda")
            for start in range(0, N, mb):
                idx = perm[start : start + mb]
                _, new_logp, ent, new_val = policy.get_action_and_value(b_obs[idx], b_priv[idx], b_act[idx])
                ratio = torch.exp(new_logp - b_logp[idx])
                pg1 = -b_adv[idx] * ratio
                pg2 = -b_adv[idx] * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

        mean_rew = float(rew_buf.mean().item())
        if it >= 5 and mean_rew > best_rew:
            best_rew = mean_rew
            torch.save(
                {
                    "model_state_dict": policy.state_dict(),
                    "obs_dim": 160,
                    "priv_dim": 12,
                    "act_dim": 38,
                    "arm_res_scale": ARM_RES_SCALE,
                    "fing_res_scale": FING_RES_SCALE,
                    "act_ema": ACT_EMA,
                    "iter": it,
                    "best_rew": best_rew,
                },
                CKPT_PATH,
            )

        if it == 1 or it % 10 == 0 or it == n_iters:
            fps = (it * n_envs * horizon) / max(time.time() - t0, 1e-3)
            print(
                f"it {it:3d}/{n_iters} | rew={mean_rew:6.3f} (best={best_rew:6.3f}) | "
                f"slip={np.mean(slips):4.1f}mm | w_err={np.mean(werrs):4.1f}mm | "
                f"tL={np.mean(tLs):4.0f}N tR={np.mean(tRs):4.0f}N | drop={np.mean(drops)*100:4.1f}% | "
                f"{fps:6.0f} steps/s | {time.time()-t0:5.1f}s",
                flush=True,
            )

    print(f"Saved ManipTrans Bimanual V2 checkpoint -> {CKPT_PATH}")


class BimanualResidualController:
    """Zero-privileged 50 Hz runtime wrapper for `maniptrans_bimanual_v2.pt` (14-DOF arms + 24-DOF Inspire hands)."""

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
        self.q_f_base = q_f_base.astype(np.float32).copy()
        self.device = torch.device(device)

        arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in arm_qadr_14])
        f_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in f_qadr_24])
        self.arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
        self.arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
        self.f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
        self.f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.arm_scale = float(ck.get("arm_res_scale", ARM_RES_SCALE))
        self.fing_scale = float(ck.get("fing_res_scale", FING_RES_SCALE))
        self.act_ema = float(ck.get("act_ema", ACT_EMA))
        self.policy = ManipTransBimanualV2Policy(
            obs_dim=int(ck.get("obs_dim", 160)),
            priv_dim=int(ck.get("priv_dim", 12)),
            act_dim=int(ck.get("act_dim", 38)),
        ).to(self.device)
        self.policy.load_state_dict(ck["model_state_dict"])
        self.policy.eval()

        self.ema_res = np.zeros(38, dtype=np.float32)
        self.rezero(data)

    def rezero(self, data: mujoco.MjData) -> None:
        rw_p = data.xpos[self.rw_bid].copy()
        rw_R = data.xmat[self.rw_bid].reshape(3, 3).copy()
        lw_p = data.xpos[self.lw_bid].copy()
        lw_R = data.xmat[self.lw_bid].reshape(3, 3).copy()
        self.p_L_in_R_nom = (rw_R.T @ (lw_p - rw_p)).astype(np.float32)
        self.R_L_in_R_nom = (rw_R.T @ lw_R).astype(np.float32)

    def reset_ema(self) -> None:
        self.ema_res[:] = 0.0

    def step(
        self,
        data: mujoco.MjData,
        aim_pitch_rad: float,
        firing: bool = False,
        res_gain: float = 1.0,
        q_arm_base_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute cooperative bimanual 14-DOF arm + 24-DOF Inspire finger targets from onboard sensors ONLY."""
        q_arm = data.qpos[self.arm_qadr].astype(np.float32)
        dq_arm = data.qvel[self.arm_vadr].astype(np.float32)
        if q_arm_base_override is not None:
            q_arm_base = q_arm_base_override.astype(np.float32).copy()
        else:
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
        p_L_in_R = (rw_R.T @ (lw_p - rw_p)).astype(np.float32)
        R_L_in_R = (rw_R.T @ lw_R).astype(np.float32)
        wrist_p_err = p_L_in_R - self.p_L_in_R_nom
        Re = self.R_L_in_R_nom @ R_L_in_R.T
        wrist_r_err = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float32)

        obs_np = np.concatenate([
            q_arm, dq_arm * 0.2, q_arm_err,
            q_f, dq_f * 0.1, f_force,
            wrist_p_err * 5.0, wrist_r_err,
            np.array([aim_pitch_rad, 1.0 if firing else 0.0], dtype=np.float32),
            self.ema_res,
        ])
        obs_np = np.clip(obs_np, -10.0, 10.0)
        with torch.no_grad():
            res = self.policy.act_deterministic(torch.from_numpy(obs_np).to(self.device).unsqueeze(0))[0].cpu().numpy()
        self.ema_res = self.act_ema * res + (1.0 - self.act_ema) * self.ema_res

        q_arm_tgt = np.clip(q_arm_base + (res_gain * self.arm_scale) * self.ema_res[:14], self.arm_lo, self.arm_hi)
        q_f_tgt = np.clip(self.q_f_base + (res_gain * self.fing_scale) * self.ema_res[14:38], self.f_lo, self.f_hi)
        if firing:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        return q_arm_tgt.astype(np.float32), q_f_tgt.astype(np.float32)


if __name__ == "__main__":
    train()
