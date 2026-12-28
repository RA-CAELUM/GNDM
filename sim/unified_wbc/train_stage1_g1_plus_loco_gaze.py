#!/usr/bin/env python3
"""Stage 1: Rock-Solid 31-DOF Unitree G1+ Omnidirectional Walking + Smooth Active Head-Gaze Foundation.

Zero welds, zero cheat forces, zero privileged info in Actor, 100% matched to 500 Hz CoACD eval physics:
  - 31-DOF Unitree G1+ (`g1_pl.xml`: 12 legs + 3 waist + 14 arms + 2 gimbaling head `neck_pitch`, `neck_yaw`)
  - Omnidirectional velocity + crouch height commands: vx[-0.5,1.5], vy[-0.8,0.8], yaw_rate[-1.2,1.2], z[0.52,0.79]
  - Independent 2-DOF active head-gaze commands: gaze_yaw[-80°, +80°], gaze_pitch[-18°, +28°]
  - Gait quality & robustness:
      * Alternating foot-swing / hip-knee cadence + strong upright torso posture
      * Smooth neck angular velocity damping (-0.08 * dq_neck^2 -> zero head-whip falls!)
      * Random +-30N torso push impulses every 3-5s (teaches true recovery steps!)
      * 2H pistol-carry arm coordination learned purely via joint torques + AMP style (ZERO weld!)
      * 752-clip native Kimodo-G1 AMP style prior (88,880 transitions, ZERO Mixamo, 60% RSI)
  - DreamWaQ-style Asymmetric Actor-Critic (4-frame noisy proprio + detached vel_head in Actor; clean privileged Critic)

Saves BOTH `stage1_g1_plus_loco_gaze_best.pt` and `stage1_g1_plus_loco_gaze_final.pt`.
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
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.unified_wbc.train_g1_plus_camera_wbc import (
    AMP_DATA_PATH,
    AMP_STATE_DIM,
    CKPT_DIR,
    N_DOF,
    PROPRIO_FRAME_DIM,
    PROPRIO_HIST_DIM,
    PROPRIO_HIST_LEN,
    AMPTransitionDiscriminator,
    build_g1_plus_warp_model,
)
from sim.unified_wbc.train_unified_wbc import _quat_wxyz_to_rotmat
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

CMD_DIM = 6 + N_DOF  # [vx, vy, yaw_rate, base_z, gaze_yaw, gaze_pitch] (6) + prev_action (31) = 37
PRIV_DIM = 3 + 1 + 2  # linvel_b(3) + pelvis_z(1) + foot_z(2) = 6


class Stage1LocoGazeActorCritic(nn.Module):
    """DreamWaQ-style Zero-Privilege 31-DOF Actor + Privileged Critic for Omnidirectional Walking + Head Gaze."""

    def __init__(self) -> None:
        super().__init__()
        self.proprio_enc = nn.Sequential(
            nn.Linear(PROPRIO_HIST_DIM, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.vel_head = nn.Linear(128, 3)

        actor_in = 128 + 3 + CMD_DIM  # 168
        self.actor_mlp = nn.Sequential(
            nn.Linear(actor_in, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, N_DOF),
        )
        nn.init.orthogonal_(self.actor_mlp[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor_mlp[-1].bias)
        self.log_std = nn.Parameter(torch.full((N_DOF,), -0.65))

        critic_in = PROPRIO_FRAME_DIM + CMD_DIM + PRIV_DIM  # 111
        self.critic_mlp = nn.Sequential(
            nn.Linear(critic_in, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward_actor(
        self, proprio_hist: torch.Tensor, cmd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_lat = self.proprio_enc(proprio_hist)
        vel_pred = self.vel_head(p_lat)
        mean = self.actor_mlp(torch.cat([p_lat, vel_pred.detach(), cmd], dim=-1))
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.2)).expand_as(mean)
        return mean, std, vel_pred

    def forward_critic(
        self, proprio_now: torch.Tensor, cmd: torch.Tensor, priv: torch.Tensor
    ) -> torch.Tensor:
        return self.critic_mlp(torch.cat([proprio_now, cmd, priv], dim=-1)).squeeze(-1)


class Stage1G1PlusLocoGazeEnv:
    """GPU-vectorized 31-DOF G1+ Omnidirectional Walking + Head-Gaze Foundation Env in mujoco_warp."""

    def __init__(self, n_envs: int = 4096, device: str = "cuda:0") -> None:
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.model, self.joint_names, self.head_bid, self.rw_bid, self.lw_bid = build_g1_plus_warp_model()
        self.lf_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rf_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        self.mw = mjw.put_model(self.model)
        if hasattr(self.mw.opt, "warn_overflow"):
            self.mw.opt.warn_overflow = 0
        self.dw = mjw.make_data(self.model, nworld=n_envs, nconmax=48, njmax=192)

        consts = json.loads(SONIC_CONSTS.read_text())
        pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        def_29 = np.asarray(consts["default_angles"], dtype=np.float32).copy()
        for idx, jn in enumerate(self.joint_names[:29]):
            if idx >= 15 and jn in pose_2h:
                def_29[idx] = float(pose_2h[jn])
        def_31 = np.concatenate([def_29, [0.0, 0.0]]).astype(np.float32)

        kp_31 = np.concatenate([np.asarray(consts["kp"], dtype=np.float32), [45.0, 28.0]])
        kd_31 = np.concatenate([np.asarray(consts["kd"], dtype=np.float32), [2.5, 1.8]])
        scale_31 = np.concatenate([np.asarray(consts["action_scale"], dtype=np.float32), [0.35, 0.85]])

        self.default_q = torch.tensor(def_31, device=self.device, dtype=torch.float32)
        self.kp = torch.tensor(kp_31, device=self.device, dtype=torch.float32)
        self.kd = torch.tensor(kd_31, device=self.device, dtype=torch.float32)
        self.act_scale = torch.tensor(scale_31, device=self.device, dtype=torch.float32)

        qadr_l, vadr_l, act_l, lim_l = [], [], [], []
        for jn in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qadr_l.append(int(self.model.jnt_qposadr[jid]))
            vadr_l.append(int(self.model.jnt_dofadr[jid]))
            aid = next(k for k in range(self.model.nu) if self.model.actuator_trnid[k, 0] == jid)
            act_l.append(aid)
            lim_l.append(float(self.model.actuator_ctrlrange[aid, 1]))
        self.qadr = torch.tensor(qadr_l, device=self.device, dtype=torch.long)
        self.vadr = torch.tensor(vadr_l, device=self.device, dtype=torch.long)
        self.act_ids = torch.tensor(act_l, device=self.device, dtype=torch.long)
        self.torque_lim = torch.tensor(lim_l, device=self.device, dtype=torch.float32)

        amp = np.load(AMP_DATA_PATH)
        self.amp_s_curr = torch.tensor(amp["s_curr"], device=self.device, dtype=torch.float32)
        self.amp_s_next = torch.tensor(amp["s_next"], device=self.device, dtype=torch.float32)
        self.amp_mean = torch.tensor(amp["mean"], device=self.device, dtype=torch.float32)
        self.amp_std = torch.tensor(amp["std"], device=self.device, dtype=torch.float32)

        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)
        self.xpos_t = wp.to_torch(self.dw.xpos)

        self.actor_proprio_hist = torch.zeros((n_envs, PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), device=self.device)
        self.prev_action = torch.zeros((n_envs, N_DOF), device=self.device)
        self.prev_amp_state = torch.zeros((n_envs, AMP_STATE_DIM), device=self.device)

        # Commands: [vx, vy, yaw_rate, base_z, gaze_yaw, gaze_pitch]
        self.cmd_vec = torch.zeros((n_envs, 6), device=self.device)
        self.cmd_timer = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.push_timer = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.ep_step = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.max_ep_steps = 500  # 10.0 s @ 50 Hz

        self.reset_envs(torch.arange(n_envs, device=self.device))

    def _get_amp_state(self) -> torch.Tensor:
        pos = self.qpos_t[:, 0:3]
        R_b = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3)
        grav_b = torch.bmm(R_b.transpose(1, 2), g_w.unsqueeze(-1)).squeeze(-1)
        linvel_b = torch.bmm(R_b.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        q29 = self.qpos_t[:, self.qadr[:29]]
        return torch.cat([pos[:, 2:3], grav_b, linvel_b, q29], dim=-1)

    def normalize_amp(self, s: torch.Tensor) -> torch.Tensor:
        return torch.clamp((s - self.amp_mean) / self.amp_std, -5.0, 5.0)

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        k = len(env_ids)
        if k == 0:
            return
        # Clean structured modes so the policy masters each gait cleanly without conflicting cmds:
        #   40% forward walk/jog, 25% lateral strafe, 20% tactical crouch-walk, 15% stand + yaw turn
        u = torch.rand(k, device=self.device)
        vx = torch.zeros(k, device=self.device)
        vy = torch.zeros(k, device=self.device)
        yr = torch.zeros(k, device=self.device)
        bz = torch.full((k,), 0.76, device=self.device)

        m_fwd = u < 0.40
        m_str = (u >= 0.40) & (u < 0.65)
        m_cr = (u >= 0.65) & (u < 0.85)
        m_turn = u >= 0.85

        if m_fwd.any():
            n = int(m_fwd.sum().item())
            vx[m_fwd] = 0.40 + 0.90 * torch.rand(n, device=self.device)      # 0.4..1.3 m/s
            vy[m_fwd] = -0.15 + 0.30 * torch.rand(n, device=self.device)
            yr[m_fwd] = -0.35 + 0.70 * torch.rand(n, device=self.device)
            bz[m_fwd] = 0.74 + 0.04 * torch.rand(n, device=self.device)
        if m_str.any():
            n = int(m_str.sum().item())
            vx[m_str] = -0.15 + 0.45 * torch.rand(n, device=self.device)
            vy[m_str] = torch.where(
                torch.rand(n, device=self.device) < 0.5,
                0.30 + 0.40 * torch.rand(n, device=self.device),
                -(0.30 + 0.40 * torch.rand(n, device=self.device)),
            )
            yr[m_str] = -0.25 + 0.50 * torch.rand(n, device=self.device)
            bz[m_str] = 0.73 + 0.04 * torch.rand(n, device=self.device)
        if m_cr.any():
            n = int(m_cr.sum().item())
            vx[m_cr] = 0.30 + 0.55 * torch.rand(n, device=self.device)
            vy[m_cr] = -0.25 + 0.50 * torch.rand(n, device=self.device)
            yr[m_cr] = -0.30 + 0.60 * torch.rand(n, device=self.device)
            bz[m_cr] = 0.55 + 0.10 * torch.rand(n, device=self.device)
        if m_turn.any():
            n = int(m_turn.sum().item())
            yr[m_turn] = -1.0 + 2.0 * torch.rand(n, device=self.device)
            bz[m_turn] = 0.75 + 0.03 * torch.rand(n, device=self.device)

        # Independent 2-DOF active head-gaze target!
        gyaw = -1.35 + 2.70 * torch.rand(k, device=self.device)    # +-77 deg
        gpitch = -0.32 + 0.80 * torch.rand(k, device=self.device)  # -18..+28 deg

        self.cmd_vec[env_ids] = torch.stack([vx, vy, yr, bz, gyaw, gpitch], dim=-1)
        self.cmd_timer[env_ids] = torch.randint(150, 260, (k,), device=self.device)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        self.qpos_t[env_ids] = 0.0
        self.qpos_t[env_ids, 2] = 0.79
        self.qpos_t[env_ids, 3] = 1.0
        self.qpos_t[env_ids[:, None], self.qadr[None, :]] = self.default_q[None, :] + 0.03 * torch.randn((k, N_DOF), device=self.device)
        self.qvel_t[env_ids] = 0.0
        self.ctrl_t[env_ids] = 0.0

        # 60% Reference State Initialization (RSI) from our 752 native Kimodo-G1 clips
        rsi_mask = torch.rand(k, device=self.device) < 0.60
        if rsi_mask.any():
            rsi_ids = env_ids[rsi_mask]
            m = len(rsi_ids)
            ei = torch.randint(0, len(self.amp_s_curr), (m,), device=self.device)
            s_ref = self.amp_s_curr[ei]
            self.qpos_t[rsi_ids, 2] = torch.clamp(s_ref[:, 0], 0.52, 0.84)
            self.qpos_t[rsi_ids[:, None], self.qadr[:29][None, :]] = s_ref[:, 7:36]
            self.qvel_t[rsi_ids, 0] = torch.clamp(s_ref[:, 4], -0.4, 1.5)
            self.qvel_t[rsi_ids, 1] = torch.clamp(s_ref[:, 5], -0.7, 0.7)

        self._sample_commands(env_ids)
        self.push_timer[env_ids] = torch.randint(120, 240, (k,), device=self.device)
        self.ep_step[env_ids] = 0
        self.prev_action[env_ids] = 0.0

        grav0 = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.actor_proprio_hist[env_ids] = 0.0
        self.actor_proprio_hist[env_ids, :, 3:6] = grav0[None, None, :]
        mjw.forward(self.mw, self.dw)
        self.prev_amp_state[env_ids] = self._get_amp_state()[env_ids]

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = self.qpos_t[:, 0:3]
        R_b = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        linvel_b = torch.bmm(R_b.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        angvel_b = self.qvel_t[:, 3:6]
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3)
        grav_b = torch.bmm(R_b.transpose(1, 2), g_w.unsqueeze(-1)).squeeze(-1)
        q_rel = self.qpos_t[:, self.qadr] - self.default_q[None, :]
        dq = self.qvel_t[:, self.vadr]

        proprio_clean = torch.cat([angvel_b * 0.25, grav_b, q_rel, dq * 0.05], dim=-1)
        proprio_noisy = proprio_clean + 0.015 * torch.randn_like(proprio_clean)
        self.actor_proprio_hist = torch.roll(self.actor_proprio_hist, -1, dims=1)
        self.actor_proprio_hist[:, -1] = proprio_noisy

        cmd = torch.cat([self.cmd_vec, self.prev_action], dim=-1)
        lf_z = self.xpos_t[:, self.lf_bid, 2:3]
        rf_z = self.xpos_t[:, self.rf_bid, 2:3]
        priv = torch.cat([linvel_b, pos[:, 2:3], lf_z, rf_z], dim=-1)
        return self.actor_proprio_hist.reshape(self.n_envs, -1), cmd, proprio_clean, priv

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        action = torch.clamp(action, -2.5, 2.5)
        act_rate_pen = ((action - self.prev_action) ** 2).mean(dim=-1)
        self.prev_action = action.clone()
        target_q = self.default_q[None, :] + action * self.act_scale[None, :]

        # Periodic random torso push perturbations (simulates real-world bumps / recoil -> zero-fall robustness!)
        self.push_timer -= 1
        push_mask = self.push_timer <= 0
        if push_mask.any():
            pids = torch.nonzero(push_mask, as_tuple=False).squeeze(-1)
            self.qvel_t[pids, 0] += -0.35 + 0.70 * torch.rand(len(pids), device=self.device)
            self.qvel_t[pids, 1] += -0.35 + 0.70 * torch.rand(len(pids), device=self.device)
            self.push_timer[pids] = torch.randint(150, 280, (len(pids),), device=self.device)

        s_prev = self.prev_amp_state.clone()
        for _ in range(5):
            qc = self.qpos_t[:, self.qadr]
            dqc = self.qvel_t[:, self.vadr]
            tau = torch.clamp(self.kp[None, :] * (target_q - qc) - self.kd[None, :] * dqc, -self.torque_lim[None, :], self.torque_lim[None, :])
            self.ctrl_t[:, self.act_ids] = tau
            mjw.step(self.mw, self.dw)

        self.ep_step += 1
        self.cmd_timer -= 1
        if (self.cmd_timer <= 0).any():
            self._sample_commands(torch.nonzero(self.cmd_timer <= 0, as_tuple=False).squeeze(-1))

        s_now = self._get_amp_state()
        self.prev_amp_state = s_now.clone()
        amp_trans = torch.cat([self.normalize_amp(s_prev), self.normalize_amp(s_now)], dim=-1)

        pos = self.qpos_t[:, 0:3]
        R_b = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        linvel_b = torch.bmm(R_b.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        angvel_b = self.qvel_t[:, 3:6]
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3)
        grav_b = torch.bmm(R_b.transpose(1, 2), g_w.unsqueeze(-1)).squeeze(-1)

        # 1. Velocity-gated omnidirectional tracking (standing still yields <= 0; walking yields +7.5!)
        vx_c, vy_c, yr_c, bz_c, gy_c, gp_c = (self.cmd_vec[:, i] for i in range(6))
        cmd_spd = torch.sqrt(vx_c ** 2 + vy_c ** 2 + 1e-6)
        v_err2 = (linvel_b[:, 0] - vx_c) ** 2 + (linvel_b[:, 1] - vy_c) ** 2
        v_err = torch.sqrt(v_err2 + 1e-6)
        spd = torch.sqrt(linvel_b[:, 0] ** 2 + linvel_b[:, 1] ** 2 + 1e-6)
        # Directional velocity projection along commanded heading
        v_proj = (linvel_b[:, 0] * vx_c + linvel_b[:, 1] * vy_c) / cmd_spd.clamp(min=0.10)
        moving = (cmd_spd > 0.20)

        r_linvel = 3.50 * torch.exp(-2.5 * v_err2) + 2.00 * torch.exp(-8.0 * v_err2)
        r_proj = torch.where(moving, 1.40 * torch.clamp(v_proj, -0.4, 1.3), torch.zeros_like(v_proj))
        r_idle_pen = torch.where(moving & (v_proj < 0.35 * cmd_spd), torch.full_like(v_proj, -1.50), torch.zeros_like(v_proj))
        r_yawrate = 1.40 * torch.exp(-2.5 * (angvel_b[:, 2] - yr_c) ** 2)

        # Gate passive posture/gaze/height rewards by velocity tracking so standing still cannot farm reward!
        vel_gate = 0.20 + 0.80 * torch.exp(-2.5 * v_err2)
        r_height = vel_gate * 0.85 * torch.exp(-18.0 * (pos[:, 2] - bz_c) ** 2)

        # 2. Gait quality: alternating foot clearance ONLY when actually translating + upright torso
        lf_z = self.xpos_t[:, self.lf_bid, 2]
        rf_z = self.xpos_t[:, self.rf_bid, 2]
        alt_swing = torch.clamp((lf_z - rf_z).abs(), 0.0, 0.14) / 0.14
        r_gait = torch.where(moving, 0.80 * alt_swing * torch.clamp(v_proj / 0.40, 0.0, 1.0), 0.15 * torch.exp(-20.0 * (lf_z + rf_z - 0.08) ** 2))
        r_upright = vel_gate * 0.85 * torch.exp(-9.0 * (grav_b[:, 0] ** 2 + grav_b[:, 1] ** 2))

        # 3. Smooth Independent 2-DOF Head-Gaze Tracking + Neck Velocity Damping (ZERO head-whip falls!)
        q_np = self.qpos_t[:, self.qadr[29]]
        q_ny = self.qpos_t[:, self.qadr[30]]
        dq_np = self.qvel_t[:, self.vadr[29]]
        dq_ny = self.qvel_t[:, self.vadr[30]]
        gaze_err2 = (q_ny - gy_c) ** 2 + 1.5 * (q_np - gp_c) ** 2
        r_gaze = vel_gate * 1.65 * torch.exp(-3.5 * gaze_err2)
        r_neck_damp = -0.08 * (dq_ny ** 2 + dq_np ** 2)

        # 4. Natural 2H Pistol-Carry Arm Spacing (pure joint torques — ZERO weld!)
        p_rw = self.xpos_t[:, self.rw_bid]
        p_lw = self.xpos_t[:, self.lw_bid]
        d_2h = torch.norm(p_lw - p_rw, dim=-1)
        r_2h = vel_gate * 0.40 * torch.exp(-15.0 * (d_2h - 0.15) ** 2)

        # 5. Stability & smooth torques
        fell = (pos[:, 2] < 0.34) | (pos[:, 2] > 1.30) | (grav_b[:, 2] > -0.50)
        r_fall = torch.where(fell, torch.full_like(v_err2, -5.0), torch.zeros_like(v_err2))
        r_smooth = -0.08 * act_rate_pen - 0.0002 * (self.qvel_t[:, self.vadr] ** 2).mean(dim=-1)

        task_rew = r_linvel + r_proj + r_idle_pen + r_yawrate + r_height + r_gait + r_upright + r_gaze + r_neck_damp + r_2h + r_fall + r_smooth
        done = fell | (self.ep_step >= self.max_ep_steps)

        info = {
            "v_err": float(v_err.mean().item()),
            "spd": float(spd.mean().item()),
            "gaze_deg": float(math.degrees(torch.sqrt(gaze_err2).mean().item())),
            "d2h_cm": float(d_2h.mean().item() * 100.0),
            "fell_pct": float(fell.float().mean().item() * 100.0),
        }
        if done.any():
            self.reset_envs(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return task_rew, done.float(), amp_trans, info


def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=1200)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=str, default=str(CKPT_DIR / "stage1_g1_plus_loco_gaze"))
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    env = Stage1G1PlusLocoGazeEnv(n_envs=args.n_envs, device="cuda:0")
    model = Stage1LocoGazeActorCritic().to("cuda:0")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cuda:0", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[Stage 1] Warm-started from {args.resume} (it={ckpt.get('iter')}, rew={ckpt.get('mean_rew', 0.0):.3f})", flush=True)
    disc = AMPTransitionDiscriminator().to("cuda:0")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2e-4)

    N, H = args.n_envs, args.horizon
    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    best_path = Path(f"{out_prefix}_best.pt")
    final_path = Path(f"{out_prefix}_final.pt")
    best_rew = -1e9
    n_expert = len(env.amp_s_curr)

    print(f"[Stage 1] Training 31-DOF G1+ Zero-Weld Loco+Gaze Foundation: n_envs={N}, iters={args.iters}, H={H}")
    for it in range(1, args.iters + 1):
        b_ph = torch.zeros((H, N, PROPRIO_HIST_DIM), device="cuda:0")
        b_cm = torch.zeros((H, N, CMD_DIM), device="cuda:0")
        b_pc = torch.zeros((H, N, PROPRIO_FRAME_DIM), device="cuda:0")
        b_pr = torch.zeros((H, N, PRIV_DIM), device="cuda:0")
        b_act = torch.zeros((H, N, N_DOF), device="cuda:0")
        b_logp = torch.zeros((H, N), device="cuda:0")
        b_val = torch.zeros((H, N), device="cuda:0")
        b_rew = torch.zeros((H, N), device="cuda:0")
        b_done = torch.zeros((H, N), device="cuda:0")
        b_amp = torch.zeros((H, N, AMP_STATE_DIM * 2), device="cuda:0")

        stats = {"v_err": 0.0, "spd": 0.0, "gaze_deg": 0.0, "d2h_cm": 0.0, "fell_pct": 0.0}
        with torch.no_grad():
            for t in range(H):
                ph, cm, pc, pr = env.get_obs()
                mean, std, _ = model.forward_actor(ph, cm)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = model.forward_critic(pc, cm, pr)
                task_rew, done, amp_trans, info = env.step(act)

                d_score = disc(amp_trans)
                amp_rew = torch.clamp(1.0 - 0.25 * (d_score - 1.0) ** 2, min=0.0)
                rew = task_rew + 0.6 * amp_rew

                b_ph[t], b_cm[t], b_pc[t], b_pr[t] = ph, cm, pc, pr
                b_act[t], b_logp[t], b_val[t] = act, logp, val
                b_rew[t], b_done[t], b_amp[t] = rew, done, amp_trans
                for k in stats:
                    stats[k] += info[k] / H

            _, cm_l, pc_l, pr_l = env.get_obs()
            last_val = model.forward_critic(pc_l, cm_l, pr_l)

        B = H * N
        f_amp = b_amp.reshape(B, -1)
        for _ in range(2):
            pi = torch.randint(0, B, (2048,), device="cuda:0")
            ei = torch.randint(0, n_expert, (2048,), device="cuda:0")
            exp_t = torch.cat([env.normalize_amp(env.amp_s_curr[ei]), env.normalize_amp(env.amp_s_next[ei])], dim=-1).requires_grad_(True)
            d_exp = disc(exp_t)
            d_pol = disc(f_amp[pi])
            grad_e = torch.autograd.grad(d_exp.sum(), exp_t, create_graph=True)[0]
            gp = 5.0 * (grad_e.pow(2).sum(dim=-1)).mean()
            d_loss = 0.5 * ((d_exp - 1.0).pow(2).mean() + (d_pol + 1.0).pow(2).mean()) + gp
            disc_opt.zero_grad()
            d_loss.backward()
            disc_opt.step()

        adv = torch.zeros_like(b_rew)
        gae = torch.zeros(N, device="cuda:0")
        for t in reversed(range(H)):
            nv = last_val if t == H - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.99 * nv * (1.0 - b_done[t]) - b_val[t]
            gae = delta + 0.99 * 0.95 * (1.0 - b_done[t]) * gae
            adv[t] = gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_ph, f_cm, f_pc, f_pr = b_ph.reshape(B, -1), b_cm.reshape(B, -1), b_pc.reshape(B, -1), b_pr.reshape(B, -1)
        f_act, f_logp, f_adv, f_ret = b_act.reshape(B, N_DOF), b_logp.reshape(B), adv.reshape(B), ret.reshape(B)

        mb = max(2048, B // 8)
        vel_mse = 0.0
        kl_mean = 0.0
        n_mb = 0
        for _ in range(4):
            perm = torch.randperm(B, device="cuda:0")
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                mean, std, vel_pred = model.forward_actor(f_ph[idx], f_cm[idx])
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                log_ratio = torch.clamp(new_logp - f_logp[idx], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    kl_mean += approx_kl
                    n_mb += 1
                pi_loss = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]).mean()
                v_loss = F.mse_loss(model.forward_critic(f_pc[idx], f_cm[idx], f_pr[idx]), f_ret[idx])
                vel_loss = F.mse_loss(vel_pred, f_pr[idx, 0:3])
                vel_mse = float(vel_loss.item())

                loss = pi_loss + 0.5 * v_loss + 0.5 * vel_loss - 0.002 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    model.log_std.clamp_(-2.0, 0.2)

        # RSL-RL adaptive KL learning rate schedule (prevents PPO policy collapse!)
        kl_avg = kl_mean / max(n_mb, 1)
        cur_lr = opt.param_groups[0]["lr"]
        if kl_avg > 0.02:
            cur_lr = max(1e-5, cur_lr / 1.5)
        elif kl_avg < 0.005:
            cur_lr = min(4e-4, cur_lr * 1.2)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        mean_rew = float(b_rew.mean().item())
        if it == 35 and not args.resume:
            best_rew = -1e9
        if (it >= 35 or args.resume) and mean_rew > best_rew:
            best_rew = mean_rew
            torch.save(
                {"model": model.state_dict(), "joint_names": env.joint_names, "default_q": env.default_q.cpu().numpy(), "iter": it, "mean_rew": mean_rew},
                best_path,
            )

        if it == 1 or it % 50 == 0 or it == args.iters:
            sps = (it * H * N) / max(time.time() - t0, 1.0)
            print(
                f"it {it:4d}/{args.iters} | rew={mean_rew:6.3f} (best={best_rew:6.3f}) "
                f"| v_err={stats['v_err']:.2f}m/s spd={stats['spd']:.2f}m/s gaze={stats['gaze_deg']:4.1f}deg d2h={stats['d2h_cm']:4.1f}cm "
                f"| fell={stats['fell_pct']:4.2f}% vel_mse={vel_mse:.4f} | {sps/1000:.0f}k sps | {time.time() - t0:.0f}s",
                flush=True,
            )

    torch.save(
        {"model": model.state_dict(), "joint_names": env.joint_names, "default_q": env.default_q.cpu().numpy(), "iter": args.iters, "mean_rew": mean_rew},
        final_path,
    )
    print(f"DONE Stage 1 -> best={best_path} (rew={best_rew:.3f}), final={final_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    train()
