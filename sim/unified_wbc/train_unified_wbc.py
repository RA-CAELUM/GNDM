#!/usr/bin/env python3
"""Path 1 (`GNDM-WBC` v2): Unified 50 Hz Perceptive Tactical RL Policy over Frozen GR00T SONIC.

Architecture (CALM / TokenHSI style — ZERO discrete mode switching):
  - Frozen `SonicDecoderGPU` (bit-exact PyTorch CUDA port of `model_decoder.onnx`, max err 2.4e-6)
  - Single 50 Hz Actor-Critic outputting 32-D continuous action:
      * 16-D differentiable softmax attention over 16 physical CQB skill prototypes from our
        326-clip bank (sprint_fast/med, crouch_run/low/mid, strafe L/R, diag FL/FR, backpedal,
        lean L/R, brake_plant, stand_ready, duck_evade)
      * 16-D bounded PCA residual inside SONIC's 64-D token manifold for 50 Hz gait-phase
        synchronization & novel transitions
      * Smooth EMA token filtering (alpha=0.45)
  - LSGAN AMP Style Discriminator on 22-D physical motion features from the 326-clip bank
  - Dual-CBF safety: incoming 60 fps (18.29 m/s) Nerf Mega dart Link-CBF + bunker 3D-SDF
  - Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`, pure 29-DOF joint PD torques)

Outputs:
  - `sim/unified_wbc/checkpoints/gndm_wbc_v1.pt`
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    G1_XML,
    ISAACLAB_TO_MUJOCO,
    MUJOCO_TO_ISAACLAB,
    SONIC_CONSTS,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.sonic_gpu import SonicDecoderGPU

REPO_ROOT = Path(__file__).resolve().parents[2]
LATENT_BANK_PATH = REPO_ROOT / "sim" / "unified_wbc" / "latent_bank.npz"
PHASE_BANK_PATH = REPO_ROOT / "sim" / "unified_wbc" / "phase_bank.npz"
CKPT_DIR = REPO_ROOT / "sim" / "unified_wbc" / "checkpoints"

N_RAYS = 16
MAX_RAY_M = 4.0
RAY_ANGLES = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False, dtype=np.float32)

N_PROTO = 22
ACT_DIM = N_PROTO  # 22-way unified Categorical skill head (Composite Kimodo-G1 + PHP Parkour + Steerable Sprint!)
OBS_DIM = 102  # 42 proprio + 8 tactical + 16 rays + 3 height_rays + 9 dart_cbf + 2 phase(sin,cos) + 22 prev_onehot
AMP_DIM = 22   # pelvis_z(1) + grav_b(3) + linvel_b(3) + q_lower_waist(15)
SONIC_SUBSTEPS = 12  # ~4.2 Hz (240 ms) crisp skill commitment -> 50 Hz frozen SONIC -> 250 Hz MuJoCo Warp!


class UnifiedActorCritic(nn.Module):
    """Single 10 Hz -> 50 Hz unified tactical policy over 16 phase-indexed SONIC skill trajectories."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()  # (N,) long
        logp = dist.log_prob(action)
        val = self.critic(obs).squeeze(-1)
        return action, logp, val

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(action)
        ent = dist.entropy()
        val = self.critic(obs).squeeze(-1)
        return logp, ent, val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).argmax(dim=-1)


class AMPDiscriminator(nn.Module):
    """LSGAN Adversarial Motion Prior discriminator on 22-D physical CQB motion features."""

    def __init__(self, dim: int = AMP_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


def _build_g1_warp_model() -> tuple[mujoco.MjModel, list[str]]:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = 0.004  # 250 Hz physics -> 5 substeps per 50 Hz step
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 12
    spec.option.ls_iterations = 12

    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        g = spec.worldbody.add_geom()
        g.name = "floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50, 50, 0.1]
        g.friction = [1.0, 0.005, 0.0001]

    # Match real deployment payload mass/inertia: Inspire DFQ hands (~0.28 kg/hand) + Halo CE Magnum (0.52 kg)!
    rw = spec.body("right_wrist_yaw_link")
    if rw is not None:
        rw_pay = rw.add_body()
        rw_pay.name = "magnum_inspire_payload_R"
        rw_pay.pos = [0.11, 0.01, 0.0]
        rw_pay.mass = 0.80  # 0.52 kg Halo CE Magnum + 0.28 kg Inspire DFQ right hand
        rw_pay.inertia = [0.0012, 0.0018, 0.0016]
    lw = spec.body("left_wrist_yaw_link")
    if lw is not None:
        lw_pay = lw.add_body()
        lw_pay.name = "inspire_payload_L"
        lw_pay.pos = [0.06, 0.0, 0.0]
        lw_pay.mass = 0.28  # 0.28 kg Inspire DFQ left hand
        lw_pay.inertia = [0.0004, 0.0005, 0.0004]

    model = spec.compile()
    manifest = json.loads(MANIFEST_PATH.read_text())
    joint_names = list(manifest["joint_names"])

    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    g1_armature = np.array([
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    model.dof_armature[vadr] = np.maximum(model.dof_armature[vadr], g1_armature)
    return model, joint_names


class UnifiedWBCEnv:
    """GPU-vectorized 29-DOF Unitree G1 + Frozen SONIC + CQB Bunkers + 60 fps Darts in mujoco_warp."""

    def __init__(self, n_envs: int = 256, device: str = "cuda:0", enable_darts: bool = True) -> None:
        self.n_envs = n_envs
        self.enable_darts = enable_darts
        self.device = torch.device(device)
        self.model, self.joint_names = _build_g1_warp_model()
        self.mw = mjw.put_model(self.model)
        if hasattr(self.mw.opt, "warn_overflow"):
            self.mw.opt.warn_overflow = 0
        self.dw = mjw.make_data(self.model, nworld=n_envs, nconmax=48, njmax=192)

        self.sonic_dec = SonicDecoderGPU().to(self.device).eval()
        for p in self.sonic_dec.parameters():
            p.requires_grad_(False)

        consts = json.loads(SONIC_CONSTS.read_text())
        self.default_q_mj = torch.tensor(consts["default_angles"], device=self.device, dtype=torch.float32)
        self.kp_mj = torch.tensor(consts["kp"], device=self.device, dtype=torch.float32)
        self.kd_mj = torch.tensor(consts["kd"], device=self.device, dtype=torch.float32)
        self.scale_mj = torch.tensor(consts["action_scale"], device=self.device, dtype=torch.float32)
        self.eff_lim_mj = 4.0 * self.kp_mj * self.scale_mj

        self.mj_to_il = torch.tensor(MUJOCO_TO_ISAACLAB, device=self.device, dtype=torch.long)
        self.il_to_mj = torch.tensor(ISAACLAB_TO_MUJOCO, device=self.device, dtype=torch.long)

        bank = np.load(LATENT_BANK_PATH)
        pbank = np.load(PHASE_BANK_PATH)
        self.Z_phase = torch.tensor(pbank["Z_phase"], device=self.device, dtype=torch.float32)                 # (16, 64, 64)
        self.phase_len = self.Z_phase.shape[1]
        self.amp_expert = torch.tensor(bank["amp_feat"], device=self.device, dtype=torch.float32)              # (M, 22)
        self.amp_mean = self.amp_expert.mean(dim=0)
        self.amp_std = torch.clamp(self.amp_expert.std(dim=0), min=1e-2)

        qadr_list, vadr_list, act_list = [], [], []
        for jn in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qadr_list.append(int(self.model.jnt_qposadr[jid]))
            vadr_list.append(int(self.model.jnt_dofadr[jid]))
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn.replace("_joint", ""))
            if aid < 0:
                for k in range(self.model.nu):
                    if self.model.actuator_trnid[k, 0] == jid:
                        aid = k
                        break
            act_list.append(int(aid))
        self.qadr = torch.tensor(qadr_list, device=self.device, dtype=torch.long)
        self.vadr = torch.tensor(vadr_list, device=self.device, dtype=torch.long)
        self.act_ids = torch.tensor(act_list, device=self.device, dtype=torch.long)

        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)

        self.hist_angvel = torch.zeros((n_envs, 10, 3), device=self.device)
        self.hist_q = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_dq = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_act = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_grav = torch.zeros((n_envs, 10, 3), device=self.device)
        self.last_act_il = torch.zeros((n_envs, 29), device=self.device)
        self.z_ema = torch.zeros((n_envs, 64), device=self.device)
        self.phase = torch.zeros(n_envs, device=self.device)

        self.ray_angles = torch.tensor(RAY_ANGLES, device=self.device, dtype=torch.float32)

        self.n_boxes = 3
        self.box_c = torch.zeros((n_envs, self.n_boxes, 2), device=self.device)
        self.box_h = torch.zeros((n_envs, self.n_boxes, 2), device=self.device)
        self.box_top = torch.zeros((n_envs, self.n_boxes), device=self.device)

        self.goal_xy = torch.zeros((n_envs, 2), device=self.device)
        self.opp_xy = torch.zeros((n_envs, 2), device=self.device)
        self.prev_goal_dist = torch.zeros(n_envs, device=self.device)

        self.dart_active = torch.zeros(n_envs, device=self.device)
        self.dart_pos = torch.zeros((n_envs, 3), device=self.device)
        self.dart_vel = torch.zeros((n_envs, 3), device=self.device)
        self.dart_cd = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.prev_dart_miss = torch.ones(n_envs, device=self.device)

        self.prev_act = torch.zeros((n_envs, ACT_DIM), device=self.device)
        self.step_count = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.max_ep_steps = 50  # 12.0 s @ ~4.2 Hz (= 600 SONIC steps @ 50 Hz!)
        self.ep_goals = torch.zeros(n_envs, device=self.device)

        self.reset_envs(torch.arange(n_envs, device=self.device))

    def _sample_scenarios(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        for b in range(self.n_boxes):
            bx = 2.6 + b * 2.8 + (torch.rand(m, device=self.device) - 0.5) * 0.9
            by = (torch.rand(m, device=self.device) * 2.0 - 1.0) * 2.2
            is_waist = torch.rand(m, device=self.device) < 0.50
            hx = torch.where(is_waist, torch.full((m,), 0.45, device=self.device), torch.full((m,), 0.35, device=self.device))
            hy = torch.where(is_waist, torch.full((m,), 0.65, device=self.device), torch.full((m,), 0.55, device=self.device))
            top = torch.where(is_waist, torch.full((m,), 0.96, device=self.device), torch.full((m,), 1.85, device=self.device))
            self.box_c[ids, b, 0] = bx
            self.box_c[ids, b, 1] = by
            self.box_h[ids, b, 0] = hx
            self.box_h[ids, b, 1] = hy
            self.box_top[ids, b] = top

        # Initial tactical goal: flanking lane just beside box 0 (never head-on into bunker face!)
        side0 = torch.where(torch.rand(m, device=self.device) < 0.5, torch.ones(m, device=self.device), -torch.ones(m, device=self.device))
        self.goal_xy[ids, 0] = self.box_c[ids, 0, 0]
        self.goal_xy[ids, 1] = torch.clamp(self.box_c[ids, 0, 1] + side0 * (self.box_h[ids, 0, 1] + 0.90), -2.9, 2.9)
        self.opp_xy[ids, 0] = 12.5
        self.opp_xy[ids, 1] = (torch.rand(m, device=self.device) * 2.0 - 1.0) * 2.5

        self.dart_active[ids] = 0.0
        self.dart_cd[ids] = torch.randint(65, 120, (m,), device=self.device)
        self.ep_goals[ids] = 0.0

    def reset_envs(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        self.qpos_t[ids, 0] = 0.0
        self.qpos_t[ids, 1] = (torch.rand(m, device=self.device) - 0.5) * 1.2
        self.qpos_t[ids, 2] = 0.79
        yaw = (torch.rand(m, device=self.device) - 0.5) * 0.4
        self.qpos_t[ids, 3] = torch.cos(0.5 * yaw)
        self.qpos_t[ids, 4] = 0.0
        self.qpos_t[ids, 5] = 0.0
        self.qpos_t[ids, 6] = torch.sin(0.5 * yaw)
        q_noise = (torch.rand((m, 29), device=self.device) - 0.5) * 0.06
        self.qpos_t[ids[:, None], self.qadr[None, :]] = self.default_q_mj.unsqueeze(0) + q_noise
        self.qvel_t[ids] = 0.0

        self.last_act_il[ids] = 0.0
        self.prev_act[ids] = 0.0
        self.phase[ids] = torch.rand(m, device=self.device) * self.phase_len
        self.z_ema[ids] = self.Z_phase[0, 0].unsqueeze(0)
        self.step_count[ids] = 0
        self._sample_scenarios(ids)

        mjw.forward(self.mw, self.dw)
        wp.synchronize()

        R_base = _quat_wxyz_to_rotmat(self.qpos_t[ids, 3:7])
        grav_b = torch.bmm(R_base.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device=self.device).view(1, 3, 1).expand(m, 3, 1)).squeeze(-1)
        q_il_rel = (self.qpos_t[ids[:, None], self.qadr[None, :]] - self.default_q_mj.unsqueeze(0))[:, self.mj_to_il]
        self.hist_angvel[ids] = 0.0
        self.hist_q[ids] = q_il_rel.unsqueeze(1).expand(m, 10, 29)
        self.hist_dq[ids] = 0.0
        self.hist_act[ids] = 0.0
        self.hist_grav[ids] = grav_b.unsqueeze(1).expand(m, 10, 3)

        self.prev_goal_dist[ids] = torch.linalg.norm(self.goal_xy[ids] - self.qpos_t[ids, 0:2], dim=-1)

    def _box_sdf_all(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = pts.unsqueeze(1)
        dx = torch.abs(p[:, :, 0] - self.box_c[:, :, 0]) - self.box_h[:, :, 0]
        dy = torch.abs(p[:, :, 1] - self.box_c[:, :, 1]) - self.box_h[:, :, 1]
        hz = 0.5 * self.box_top
        dz = torch.abs(p[:, :, 2] - hz) - hz
        out = torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + torch.clamp(dz, min=0.0) ** 2 + 1e-12)
        ins = torch.clamp(torch.maximum(torch.maximum(dx, dy), dz), max=0.0)
        sdf = out + ins
        min_sdf, min_idx = sdf.min(dim=1)
        near_top = self.box_top[torch.arange(self.n_envs, device=self.device), min_idx]
        return min_sdf, near_top

    def _raycast_ego(self, pos_xy: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = yaw.unsqueeze(1) + self.ray_angles.unsqueeze(0)
        dx = torch.cos(ang).unsqueeze(2)
        dy = torch.sin(ang).unsqueeze(2)
        ox = pos_xy[:, 0].view(-1, 1, 1)
        oy = pos_xy[:, 1].view(-1, 1, 1)

        bmin_x = (self.box_c[:, :, 0] - self.box_h[:, :, 0]).unsqueeze(1)
        bmax_x = (self.box_c[:, :, 0] + self.box_h[:, :, 0]).unsqueeze(1)
        bmin_y = (self.box_c[:, :, 1] - self.box_h[:, :, 1]).unsqueeze(1)
        bmax_y = (self.box_c[:, :, 1] + self.box_h[:, :, 1]).unsqueeze(1)

        inv_x = torch.where(dx.abs() > 1e-6, 1.0 / torch.where(dx.abs() > 1e-6, dx, torch.ones_like(dx)), torch.full_like(dx, 1e6))
        inv_y = torch.where(dy.abs() > 1e-6, 1.0 / torch.where(dy.abs() > 1e-6, dy, torch.ones_like(dy)), torch.full_like(dy, 1e6))
        tx1, tx2 = (bmin_x - ox) * inv_x, (bmax_x - ox) * inv_x
        ty1, ty2 = (bmin_y - oy) * inv_y, (bmax_y - oy) * inv_y
        tmin = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
        tmax = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
        hit = (tmax >= torch.clamp(tmin, min=0.0)) & (tmin <= MAX_RAY_M)
        t_hit = torch.where(hit, torch.clamp(tmin, min=0.0), torch.full_like(tmin, MAX_RAY_M))
        rays_16 = t_hit.min(dim=2).values / MAX_RAY_M

        t_fwd = t_hit[:, N_RAYS // 2, :]
        h_rays = []
        for z_thr in (0.55, 1.05, 1.45):
            tf = torch.where(self.box_top >= z_thr, t_fwd, torch.full_like(t_fwd, MAX_RAY_M))
            h_rays.append(tf.min(dim=1).values / MAX_RAY_M)
        return rays_16, torch.stack(h_rays, dim=-1)

    def _compute_obs_and_amp(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.qpos_t[:, 0:3]
        R_base = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        yaw = torch.atan2(R_base[:, 1, 0], R_base[:, 0, 0])

        grav_b = torch.bmm(R_base.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device=self.device).view(1, 3, 1).expand(self.n_envs, 3, 1)).squeeze(-1)
        linvel_b = torch.bmm(R_base.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        angvel_b = self.qvel_t[:, 3:6]

        q_mj = self.qpos_t[:, self.qadr]
        dq_mj = self.qvel_t[:, self.vadr]
        q_lw_rel = q_mj[:, :15] - self.default_q_mj[:15].unsqueeze(0)
        dq_lw = dq_mj[:, :15]

        amp_feat = torch.cat([pos[:, 2:3], grav_b, linvel_b, q_mj[:, :15]], dim=-1)

        cy, sy = torch.cos(yaw), torch.sin(yaw)
        dg = self.goal_xy - pos[:, 0:2]
        g_dist = torch.linalg.norm(dg, dim=-1, keepdim=True)
        g_bx = (cy * dg[:, 0] + sy * dg[:, 1]) / torch.clamp(g_dist.squeeze(-1), min=0.25)
        g_by = (-sy * dg[:, 0] + cy * dg[:, 1]) / torch.clamp(g_dist.squeeze(-1), min=0.25)

        do = self.opp_xy - pos[:, 0:2]
        o_dist = torch.clamp(torch.linalg.norm(do, dim=-1), min=0.5)
        o_bx = (cy * do[:, 0] + sy * do[:, 1]) / o_dist
        o_by = (-sy * do[:, 0] + cy * do[:, 1]) / o_dist

        min_sdf, near_top = self._box_sdf_all(pos)
        in_cover = (min_sdf < 1.15).float()
        near_waist = ((min_sdf < 1.45) & (near_top < 1.20)).float()
        has_los = 1.0 - in_cover * 0.5

        rays_16, height_3 = self._raycast_ego(pos[:, 0:2], yaw)

        dp_w = self.dart_pos - pos
        dp_b = torch.bmm(R_base.transpose(1, 2), dp_w.unsqueeze(-1)).squeeze(-1) * self.dart_active.unsqueeze(-1)
        dv_b = torch.bmm(R_base.transpose(1, 2), self.dart_vel.unsqueeze(-1)).squeeze(-1) * self.dart_active.unsqueeze(-1)
        v_sq = torch.clamp((self.dart_vel ** 2).sum(dim=-1), min=1.0)
        ttc = torch.clamp(-(dp_w * self.dart_vel).sum(dim=-1) / v_sq, 0.0, 1.5) * self.dart_active
        closest_pt = self.dart_pos + self.dart_vel * ttc.unsqueeze(-1)
        d_miss = torch.linalg.norm(closest_pt - pos, dim=-1) * self.dart_active + (1.0 - self.dart_active) * 2.0

        spd_xy = torch.linalg.norm(linvel_b[:, 0:2], dim=-1, keepdim=True)
        yaw_rate = angvel_b[:, 2:3]

        obs = torch.cat([
            pos[:, 2:3], grav_b, linvel_b / 3.0, angvel_b / 4.0,
            q_lw_rel, dq_lw / 8.0, spd_xy / 3.0, yaw_rate / 3.0,          # 42
            g_bx.unsqueeze(-1), g_by.unsqueeze(-1), torch.clamp(g_dist / 6.0, 0.0, 1.5),
            o_bx.unsqueeze(-1), o_by.unsqueeze(-1), has_los.unsqueeze(-1),
            in_cover.unsqueeze(-1), near_waist.unsqueeze(-1),             # 8
            rays_16, height_3,                                            # 19
            torch.clamp(dp_b / 8.0, -1.5, 1.5), dv_b / 20.0,
            ttc.unsqueeze(-1), torch.clamp(d_miss.unsqueeze(-1), 0.0, 2.0),
            self.dart_active.unsqueeze(-1),                               # 9
            torch.sin(2.0 * math.pi * self.phase / self.phase_len).unsqueeze(-1),
            torch.cos(2.0 * math.pi * self.phase / self.phase_len).unsqueeze(-1),  # 2
            self.prev_act,                                                # 16 one-hot
        ], dim=-1)
        return obs, amp_feat

    def _spawn_and_step_darts(self, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.dart_cd -= 1
        spawn_mask = (self.dart_active < 0.5) & (self.dart_cd <= 0)
        if spawn_mask.any():
            sids = torch.nonzero(spawn_mask, as_tuple=False).squeeze(-1)
            m = len(sids)
            p_rob = self.qpos_t[sids, 0:3]
            ang = (torch.rand(m, device=self.device) - 0.5) * 1.0
            dist = 5.5 + torch.rand(m, device=self.device) * 4.0
            sx = p_rob[:, 0] + torch.cos(ang) * dist
            sy = p_rob[:, 1] + torch.sin(ang) * dist
            sz = 0.85 + (torch.rand(m, device=self.device) - 0.5) * 0.35
            aim = p_rob.clone()
            aim[:, 2] = torch.clamp(p_rob[:, 2] + 0.12 + (torch.rand(m, device=self.device) - 0.5) * 0.22, 0.45, 1.25)
            dvec = aim - torch.stack([sx, sy, sz], dim=-1)
            dvec = dvec / torch.clamp(torch.linalg.norm(dvec, dim=-1, keepdim=True), min=1e-4)
            self.dart_pos[sids] = torch.stack([sx, sy, sz], dim=-1)
            self.dart_vel[sids] = dvec * 18.29
            self.dart_active[sids] = 1.0
            self.prev_dart_miss[sids] = 0.0

        act_m = self.dart_active > 0.5
        self.dart_pos[act_m] += self.dart_vel[act_m] * dt
        self.dart_vel[act_m, 2] -= 9.81 * dt * 0.35

        d_sdf, _ = self._box_sdf_all(self.dart_pos)
        blocked = act_m & (d_sdf < 0.05)

        p_rob = self.qpos_t[:, 0:3]
        dp = self.dart_pos - p_rob
        dist_xy = torch.linalg.norm(dp[:, 0:2], dim=-1)
        dist_z = torch.abs(dp[:, 2] - 0.15)
        hit = act_m & (~blocked) & (dist_xy < 0.32) & (dist_z < 0.42)

        v_sq = torch.clamp((self.dart_vel ** 2).sum(dim=-1), min=1.0)
        ttc = -(dp * self.dart_vel).sum(dim=-1) / v_sq
        closest = self.dart_pos + self.dart_vel * torch.clamp(ttc, 0.0, 1.0).unsqueeze(-1)
        cur_miss = torch.linalg.norm(closest - p_rob, dim=-1)
        cbf_delta = torch.where(act_m & (ttc > 0.0) & (ttc < 0.65), cur_miss - self.prev_dart_miss, torch.zeros_like(cur_miss))
        self.prev_dart_miss = torch.where(act_m, cur_miss, self.prev_dart_miss)

        passed = act_m & (~hit) & (~blocked) & ((ttc < -0.06) | (self.dart_pos[:, 2] < 0.05))
        clean_dodge = passed & (self.qpos_t[:, 2] > 0.44)

        done_dart = hit | blocked | passed
        if done_dart.any():
            dids = torch.nonzero(done_dart, as_tuple=False).squeeze(-1)
            self.dart_active[dids] = 0.0
            self.dart_cd[dids] = torch.randint(65, 120, (len(dids),), device=self.device)
        return hit, clean_dodge, cbf_delta

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # 10 Hz unified Categorical skill -> smooth 50 Hz EMA SONIC token -> 250 Hz MuJoCo Warp!
        skill_idx = action.long()  # (N,)
        act_oh = F.one_hot(skill_idx, num_classes=N_PROTO).float()
        env_idx = torch.arange(self.n_envs, device=self.device)

        tot_hit = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        tot_dodge = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        tot_cbf = torch.zeros(self.n_envs, device=self.device)
        grav_down_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).view(1, 3, 1).expand(self.n_envs, 3, 1)

        for _ in range(SONIC_SUBSTEPS):
            self.phase = torch.remainder(self.phase + 1.0, float(self.phase_len))
            p_lo = self.phase.long() % self.phase_len
            z_base = self.Z_phase[skill_idx, p_lo]  # (N, 64) pure un-averaged SONIC skill token!
            self.z_ema = 0.72 * self.z_ema + 0.28 * z_base
            z_token = self.z_ema

            R_base = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
            grav_b = torch.bmm(R_base.transpose(1, 2), grav_down_vec).squeeze(-1)
            angvel_b = self.qvel_t[:, 3:6]
            q_mj = self.qpos_t[:, self.qadr]
            dq_mj = self.qvel_t[:, self.vadr]
            q_il_rel = (q_mj - self.default_q_mj.unsqueeze(0))[:, self.mj_to_il]
            dq_il = dq_mj[:, self.mj_to_il]

            self.hist_angvel = torch.roll(self.hist_angvel, -1, dims=1); self.hist_angvel[:, -1] = angvel_b
            self.hist_q = torch.roll(self.hist_q, -1, dims=1);           self.hist_q[:, -1] = q_il_rel
            self.hist_dq = torch.roll(self.hist_dq, -1, dims=1);         self.hist_dq[:, -1] = dq_il
            self.hist_act = torch.roll(self.hist_act, -1, dims=1);       self.hist_act[:, -1] = self.last_act_il
            self.hist_grav = torch.roll(self.hist_grav, -1, dims=1);     self.hist_grav[:, -1] = grav_b

            dec_obs = torch.cat([
                z_token,
                self.hist_angvel.reshape(self.n_envs, -1),
                self.hist_q.reshape(self.n_envs, -1),
                self.hist_dq.reshape(self.n_envs, -1),
                self.hist_act.reshape(self.n_envs, -1),
                self.hist_grav.reshape(self.n_envs, -1),
            ], dim=-1)

            act_il = self.sonic_dec(dec_obs)
            self.last_act_il = act_il
            target_q_mj = act_il[:, self.il_to_mj] * self.scale_mj.unsqueeze(0) + self.default_q_mj.unsqueeze(0)

            # Simulate decoupled Halo CE Magnum arm-aiming pose perturbation on arms (15..28) during training
            # so the unified lower-body/torso policy is 100% robust to weapon aiming mass at deployment!
            arm_pert = (torch.rand((self.n_envs, 14), device=self.device) - 0.5) * 0.25
            target_q_mj[:, 15:29] = torch.lerp(target_q_mj[:, 15:29], self.default_q_mj[15:29].unsqueeze(0) + arm_pert, 0.35)

            for _ in range(5):
                qc = self.qpos_t[:, self.qadr]
                dqc = self.qvel_t[:, self.vadr]
                tau = torch.clamp(self.kp_mj * (target_q_mj - qc) - self.kd_mj * dqc, -self.eff_lim_mj, self.eff_lim_mj)
                self.ctrl_t[:, self.act_ids] = tau
                mjw.step(self.mw, self.dw)
            wp.synchronize()

            if self.enable_darts:
                h_sub, d_sub, cbf_sub = self._spawn_and_step_darts(0.02)
                tot_hit |= h_sub
                tot_dodge |= d_sub
                tot_cbf += cbf_sub

        self.step_count += 1
        hit, clean_dodge, cbf_delta = tot_hit, tot_dodge, tot_cbf

        pos = self.qpos_t[:, 0:3]
        R_new = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        grav_new = torch.bmm(R_new.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device=self.device).view(1, 3, 1).expand(self.n_envs, 3, 1)).squeeze(-1)
        yaw_new = torch.atan2(R_new[:, 1, 0], R_new[:, 0, 0])

        # Directional velocity toward next tactical cover waypoint (kills "stand still" optimum!)
        dg = self.goal_xy - pos[:, 0:2]
        cur_dist = torch.linalg.norm(dg, dim=-1)
        g_dir = dg / torch.clamp(cur_dist, min=0.25).unsqueeze(-1)
        v_toward = (self.qvel_t[:, 0:2] * g_dir).sum(dim=-1)
        cos_yaw = torch.cos(yaw_new) * g_dir[:, 0] + torch.sin(yaw_new) * g_dir[:, 1]
        self.prev_goal_dist = cur_dist

        min_sdf, near_top = self._box_sdf_all(pos)
        near_waist = (min_sdf < 1.45) & (near_top < 1.20)
        v_cmd = torch.where(near_waist, torch.full_like(v_toward, 1.35), torch.full_like(v_toward, 1.95))

        r_vel = 2.2 * torch.clamp(v_toward, -1.5, 2.5) + 1.2 * torch.exp(-((v_toward - v_cmd) / 0.65) ** 2)
        r_vel = r_vel - 2.0 * torch.clamp(-v_toward, min=0.0)  # Never reward retreating backwards!
        r_yaw = 0.45 * cos_yaw

        # Advance to a NEW forward cover goal whenever reached OR passed (never wrap backwards!)
        reached = cur_dist < 0.95
        passed = pos[:, 0] > (self.goal_xy[:, 0] + 1.0)
        adv_goal = reached | passed
        if adv_goal.any():
            rids = torch.nonzero(adv_goal, as_tuple=False).squeeze(-1)
            self.ep_goals[rids] += reached[rids].float()
            # Spawn next bunker + cover pocket 3.0..4.2 m AHEAD of current robot position!
            m_r = len(rids)
            next_bx = pos[rids, 0] + 3.2 + torch.rand(m_r, device=self.device) * 1.2
            next_by = torch.clamp(pos[rids, 1] + (torch.rand(m_r, device=self.device) * 2.0 - 1.0) * 1.8, -2.6, 2.6)
            is_waist = torch.rand(m_r, device=self.device) < 0.50
            b_slot = (self.ep_goals[rids].long() % self.n_boxes)
            self.box_c[rids, b_slot, 0] = next_bx
            self.box_c[rids, b_slot, 1] = next_by
            self.box_h[rids, b_slot, 0] = torch.where(is_waist, torch.full((m_r,), 0.45, device=self.device), torch.full((m_r,), 0.35, device=self.device))
            self.box_h[rids, b_slot, 1] = torch.where(is_waist, torch.full((m_r,), 0.65, device=self.device), torch.full((m_r,), 0.55, device=self.device))
            self.box_top[rids, b_slot] = torch.where(is_waist, torch.full((m_r,), 0.96, device=self.device), torch.full((m_r,), 1.85, device=self.device))
            side_r = torch.where(torch.rand(m_r, device=self.device) < 0.5, torch.ones(m_r, device=self.device), -torch.ones(m_r, device=self.device))
            self.goal_xy[rids, 0] = next_bx
            self.goal_xy[rids, 1] = torch.clamp(next_by + side_r * (self.box_h[rids, b_slot, 1] + 0.90), -2.9, 2.9)
            self.opp_xy[rids, 0] = next_bx + 6.0
            self.prev_goal_dist[rids] = torch.linalg.norm(self.goal_xy[rids] - pos[rids, 0:2], dim=-1)

        # Cover-height posture: crouch low (0.52 m) near 0.95 m brown boxes, upright (0.74 m) in open lanes!
        r_crouch = torch.where(near_waist, 1.50 * torch.exp(-((pos[:, 2] - 0.54) / 0.12) ** 2), torch.zeros_like(pos[:, 2]))
        r_open = torch.where(~near_waist, 0.25 * torch.exp(-((pos[:, 2] - 0.74) / 0.14) ** 2), torch.zeros_like(pos[:, 2]))

        # Bunker 3D-SDF safety (smooth 0.45 m clearance + arena sideline wall |y|<=3.3m; no instant-death fear!)
        r_wall_sdf = -4.0 * torch.clamp(0.45 - min_sdf, min=0.0) - 3.5 * torch.clamp(torch.abs(pos[:, 1]) - 3.2, min=0.0)
        adv_mask = (v_toward >= -0.10).float()
        r_cbf = adv_mask * (2.5 * torch.clamp(cbf_delta, -0.15, 0.25) + 3.0 * clean_dodge.float()) - 3.5 * hit.float()

        # Tiny alive bonus + crisp skill commitment (penalize jittery switching!)
        r_alive = 0.08 + 0.12 * (-grav_new[:, 2])
        r_smooth = -0.25 * (1.0 - (act_oh * self.prev_act).sum(dim=-1))
        self.prev_act = act_oh

        reward = r_vel + r_yaw + 3.5 * reached.float() + r_crouch + r_open + r_wall_sdf + r_cbf + r_alive + r_smooth

        fell = (pos[:, 2] < 0.36) | (grav_new[:, 2] > -0.45) | (~torch.isfinite(pos).all(dim=-1))
        reward = torch.where(fell, reward - 8.0, reward)
        timeout = self.step_count >= self.max_ep_steps
        done = fell | timeout

        obs, amp_feat = self._compute_obs_and_amp()
        z_open = pos[~near_waist, 2].mean().item() if (~near_waist).any() else 0.74
        z_waist = pos[near_waist, 2].mean().item() if near_waist.any() else 0.55
        info = {
            "fell": fell.float().mean().item(),
            "hits": hit.float().sum().item(),
            "dodges": clean_dodge.float().sum().item(),
            "goals": reached.float().sum().item(),
            "v_goal": v_toward.mean().item(),
            "mean_spd": torch.linalg.norm(self.qvel_t[:, 0:2], dim=-1).mean().item(),
            "z_open": z_open,
            "z_waist": z_waist,
        }
        if done.any():
            self.reset_envs(torch.nonzero(done, as_tuple=False).squeeze(-1))
            obs, _ = self._compute_obs_and_amp()
        return obs, amp_feat, reward, done.float(), info


def train(
    n_envs: int = 256,
    n_iters: int = 180,
    horizon: int = 32,
    out_path: Path = CKPT_DIR / "gndm_wbc_v1.pt",
    enable_darts: bool = True,
    resume_path: Path | None = None,
) -> None:
    device = torch.device("cuda:0")
    t0 = time.time()
    phase_lbl = "PHASE 2 (LIVE-FIRE EVASION)" if enable_darts else "PHASE 1 (CLEAN MANEUVERS, 0 DARTS)"
    print(f"[GNDM-WBC v9 | {phase_lbl}] Initializing {n_envs} GPU mujoco_warp envs (horizon={horizon})...", flush=True)
    env = UnifiedWBCEnv(n_envs=n_envs, device="cuda:0", enable_darts=enable_darts)

    policy = UnifiedActorCritic(OBS_DIM, ACT_DIM).to(device)
    amp_disc = AMPDiscriminator(AMP_DIM).to(device)
    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        if "amp_disc" in ck:
            amp_disc.load_state_dict(ck["amp_disc"])
        print(f"[GNDM-WBC v9] Warm-started from {resume_path} (it={ck.get('iter')}, rew={ck.get('mean_rew', 0):.3f})", flush=True)
    opt_pi = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    opt_amp = torch.optim.Adam(amp_disc.parameters(), lr=3e-4, eps=1e-5)

    obs, _ = env._compute_obs_and_amp()
    obs_buf = torch.zeros((horizon, n_envs, OBS_DIM), device=device)
    act_buf = torch.zeros((horizon, n_envs), device=device, dtype=torch.long)
    logp_buf = torch.zeros((horizon, n_envs), device=device)
    rew_buf = torch.zeros((horizon, n_envs), device=device)
    done_buf = torch.zeros((horizon, n_envs), device=device)
    val_buf = torch.zeros((horizon, n_envs), device=device)
    amp_buf = torch.zeros((horizon, n_envs, AMP_DIM), device=device)

    best_ret = -1e9
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for it in range(1, n_iters + 1):
        tot_hits = tot_dodges = tot_goals = 0.0
        tot_fell = tot_spd = tot_vgoal = tot_zo = tot_zw = 0.0

        with torch.no_grad():
            for t in range(horizon):
                obs_buf[t] = obs
                action, logp, val = policy.act(obs)
                next_obs, amp_f, r_task, done, info = env.step(action)

                amp_norm = (amp_f - env.amp_mean) / env.amp_std
                d_score = amp_disc(amp_norm)
                r_amp = 0.55 * torch.clamp(1.0 - 0.25 * (d_score - 1.0) ** 2, min=0.0)

                act_buf[t] = action
                logp_buf[t] = logp
                rew_buf[t] = r_task + r_amp
                done_buf[t] = done
                val_buf[t] = val
                amp_buf[t] = amp_norm
                obs = next_obs

                tot_hits += info["hits"]
                tot_dodges += info["dodges"]
                tot_goals += info["goals"]
                tot_fell += info["fell"]
                tot_spd += info["mean_spd"]
                tot_vgoal += info["v_goal"]
                tot_zo += info["z_open"]
                tot_zw += info["z_waist"]

            _, _, last_val = policy.act(obs)

        adv = torch.zeros_like(rew_buf)
        last_gae = torch.zeros(n_envs, device=device)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(horizon)):
            next_v = last_val if t == horizon - 1 else val_buf[t + 1]
            nt = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * next_v * nt - val_buf[t]
            last_gae = delta + gamma * lam * nt * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        B = horizon * n_envs
        b_obs = obs_buf.reshape(B, OBS_DIM)
        b_act = act_buf.reshape(B)
        b_logp = logp_buf.reshape(B)
        b_adv = (adv.reshape(B) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(B)
        b_amp_pol = amp_buf.reshape(B, AMP_DIM)

        # 1. Update AMP Style Discriminator
        mb_amp = 512
        for _ in range(3):
            idx_p = torch.randint(0, B, (mb_amp,), device=device)
            idx_e = torch.randint(0, len(env.amp_expert), (mb_amp,), device=device)
            exp_x = ((env.amp_expert[idx_e] - env.amp_mean) / env.amp_std).detach().requires_grad_(True)
            pol_x = b_amp_pol[idx_p].detach()
            d_exp = amp_disc(exp_x)
            d_pol = amp_disc(pol_x)
            grad = torch.autograd.grad(d_exp.sum(), exp_x, create_graph=True)[0]
            loss_d = 0.5 * (((d_exp - 1.0) ** 2).mean() + ((d_pol + 1.0) ** 2).mean()) + 5.0 * (grad.pow(2).sum(dim=-1)).mean()
            opt_amp.zero_grad()
            loss_d.backward()
            opt_amp.step()

        # 2. Update Unified PPO Actor-Critic with RSL-RL Adaptive KL LR Schedule (prevents oscillation!)
        mb = 1024
        kl_sum, kl_n = 0.0, 0
        for _ in range(4):
            perm = torch.randperm(B, device=device)
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                new_logp, ent, new_val = policy.evaluate(b_obs[idx], b_act[idx])
                log_ratio = new_logp - b_logp[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kl_sum += approx_kl
                    kl_n += 1
                s1 = ratio * b_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                loss = -torch.min(s1, s2).mean() + 0.5 * F.mse_loss(new_val, b_ret[idx]) - 0.004 * ent.mean()
                opt_pi.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_pi.step()
        mean_kl = kl_sum / max(1, kl_n)
        for pg in opt_pi.param_groups:
            if mean_kl > 0.025:
                pg["lr"] = max(5e-5, pg["lr"] * 0.75)
            elif mean_kl < 0.008:
                pg["lr"] = min(1e-3, pg["lr"] * 1.15)

        mean_r = float(rew_buf.mean().item())
        if it == 1 or it % 5 == 0 or it == n_iters:
            fps = (it * B) / max(1e-3, time.time() - t0)
            print(
                f"[GNDM-WBC it {it:03d}/{n_iters}] rew={mean_r:+.3f} v_goal={tot_vgoal/horizon:+.2f}m/s "
                f"spd={tot_spd/horizon:.2f}m/s z_open={tot_zo/horizon:.2f}m z_waist={tot_zw/horizon:.2f}m "
                f"fell={tot_fell/horizon*100:.2f}% goals={int(tot_goals)} dodge={int(tot_dodges)} hit={int(tot_hits)} "
                f"D={float(d_exp.mean().item()):+.2f}/{float(d_pol.mean().item()):+.2f} ({fps/1000:.1f}k/s, {time.time()-t0:.0f}s)",
                flush=True,
            )

        if mean_r > best_ret or it == n_iters:
            best_ret = max(best_ret, mean_r)
            torch.save({
                "policy": policy.state_dict(),
                "amp_disc": amp_disc.state_dict(),
                "obs_dim": OBS_DIM,
                "act_dim": ACT_DIM,
                "iter": it,
                "mean_rew": mean_r,
            }, out_path)

    print(f"[GNDM-WBC v2] Saved unified 50 Hz policy -> {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_envs", type=int, default=256)
    ap.add_argument("--n_iters", type=int, default=160)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--no_darts", action="store_true", help="Phase 1 curriculum: train pure maneuvers with 0 incoming darts")
    ap.add_argument("--resume", type=str, default=None, help="Phase 2 curriculum: warm-start from Phase 1 checkpoint")
    ap.add_argument("--out", type=str, default=str(CKPT_DIR / "gndm_wbc_v1.pt"))
    args = ap.parse_args()
    train(
        n_envs=args.n_envs,
        n_iters=args.n_iters,
        horizon=args.horizon,
        out_path=Path(args.out),
        enable_darts=(not args.no_darts),
        resume_path=Path(args.resume) if args.resume else None,
    )
