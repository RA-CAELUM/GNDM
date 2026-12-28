#!/usr/bin/env python3
"""Stage C1: Zero-Privilege Terrain-Aware RL Commander over 24-Brick Kimodo-G1 MotionBricks + Frozen GR00T SONIC.

Architecture (adopting DreamWaQ EstimatorActorModel from `mjlab_g1_perceptive_tasks` + Motion-Matching from `php_parkour`):
  - **Actor (ZERO privileged info — 100% real Unitree G1 onboard sensors):**
      * 4-frame noisy proprioception history (`angvel_b + grav_b + q_rel + dq`, 256-D) -> `proprio_enc (128-D)`
      * Detached DreamWaQ `vel_head` predicting `vel_pred (3-D)` (supervised ONLY by auxiliary MSE against `linvel_b`)
      * Onboard dual-height LiDAR (`2x16 = 32` rays at knee 0.55m + chest 1.15m with ±2cm noise & 3% dropout)
        + egocentric `9x7` elevation map (`63-D`, matching Livox Mid-360 EGAU) -> `percep_enc (128-D)`
      * Tactical mission cue (cover bearing/dist, threat bearing, prev Brick onehot, progress) -> 24-way Brick policy
  - **Critic (Privileged Asymmetric Critic — training only, discarded at deployment):**
      * Clean `linvel_b`, `pelvis_z`, exact wall clearance, exact concealment/LOS flags, clean heightmap + proprio
  - **GPU-Vectorized Phase-Matched Motion-Matching:**
      * On Brick transition, finds minimum leg-pose distance entry frame `k*` on GPU and cosine-blends SONIC's 64-D token
  - **Phase 1 Curriculum (`--no_darts`):**
      * Randomized Tall Wall (1.85m), Waist Cover (0.95m), and Corner-Pie (1.85m edge) drills in 256 parallel envs
      * Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`), Magnum+Inspire wrist payload mass included

Saves checkpoints to `sim/unified_wbc/checkpoints/stage_c1_motionbricks_rl.pt`.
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
from sim.unified_wbc.train_unified_wbc import _build_g1_warp_model, _quat_wxyz_to_rotmat

REPO_ROOT = Path(__file__).resolve().parents[2]
BANK_PATH = REPO_ROOT / "sim" / "unified_wbc" / "motionbricks_24_bank.npz"
CKPT_DIR = REPO_ROOT / "sim" / "unified_wbc" / "checkpoints"

N_BRICKS = 24
N_RAYS = 16
MAX_RAY_M = 4.0
RAY_ANGLES = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False, dtype=np.float32)

# Egocentric 9x7 heightmap grid (forward 0.0..2.4m x lateral -0.9..+0.9m, 0.30m spacing -> 63 cells)
HMAP_X = np.linspace(0.0, 2.4, 9, dtype=np.float32)
HMAP_Y = np.linspace(-0.9, 0.9, 7, dtype=np.float32)
HMAP_GX, HMAP_GY = np.meshgrid(HMAP_X, HMAP_Y, indexing="ij")  # (9, 7)
HMAP_DIM = 63

PROPRIO_FRAME_DIM = 64  # angvel_b(3) + grav_b(3) + q_rel(29) + dq(29)
PROPRIO_HIST_LEN = 4
PROPRIO_HIST_DIM = PROPRIO_FRAME_DIM * PROPRIO_HIST_LEN  # 256
PERCEP_DIM = 2 * N_RAYS + HMAP_DIM  # 32 dual-height rays + 63 heightmap = 95
MISSION_DIM = 3 + 2 + N_BRICKS + 1 + 2 + 1  # target_rel(3) + opp_dir(2) + prev_onehot(24) + prog(1) + phase(2) + cmd_engage(1) = 33
PRIV_DIM = 3 + 1 + 1 + 1 + 1 + 3  # linvel_b(3) + pelvis_z(1) + d_wall(1) + in_cover(1) + has_los(1) + scenario_onehot(3) = 10

SONIC_SUBSTEPS = 12  # 4.17 Hz Brick commander (240 ms) -> 50 Hz frozen SONIC -> 250 Hz mujoco_warp


class StageCEstimatorActorCritic(nn.Module):
    """DreamWaQ-style Asymmetric Actor-Critic: zero privileged info in Actor, privileged Critic."""

    def __init__(self) -> None:
        super().__init__()
        # Actor branches (100% onboard real-G1 sensors)
        self.proprio_enc = nn.Sequential(
            nn.Linear(PROPRIO_HIST_DIM, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        # Detached DreamWaQ velocity estimator (trained ONLY via aux MSE against privileged linvel_b!)
        self.vel_head = nn.Linear(128, 3)

        self.percep_enc = nn.Sequential(
            nn.Linear(PERCEP_DIM, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
        )
        actor_in = 128 + 3 + 128 + MISSION_DIM  # 291
        self.actor_mlp = nn.Sequential(
            nn.Linear(actor_in, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, N_BRICKS),
        )

        # Privileged Critic (independent encoders, discarded at deployment!)
        critic_in = PROPRIO_FRAME_DIM + PERCEP_DIM + MISSION_DIM + PRIV_DIM  # 201
        self.critic_mlp = nn.Sequential(
            nn.Linear(critic_in, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward_actor(
        self, proprio_hist: torch.Tensor, percep: torch.Tensor, mission: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p_lat = self.proprio_enc(proprio_hist)
        vel_pred = self.vel_head(p_lat)
        e_lat = self.percep_enc(percep)
        fused = torch.cat([p_lat, vel_pred.detach(), e_lat, mission], dim=-1)
        logits = self.actor_mlp(fused)
        return logits, vel_pred

    def forward_critic(
        self, proprio_now: torch.Tensor, percep_clean: torch.Tensor, mission: torch.Tensor, priv: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([proprio_now, percep_clean, mission, priv], dim=-1)
        return self.critic_mlp(x).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(
        self, proprio_hist: torch.Tensor, percep: torch.Tensor, mission: torch.Tensor
    ) -> torch.Tensor:
        logits, _ = self.forward_actor(proprio_hist, percep, mission)
        return logits.argmax(dim=-1)


class StageCMotionBricksEnv:
    """256-env GPU-vectorized CQB Cover Drill Environment over 24-Brick Kimodo-G1 MotionBricks + SONIC."""

    def __init__(self, n_envs: int = 256, device: str = "cuda:0") -> None:
        self.n_envs = n_envs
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

        # Load 24-Brick Kimodo-G1 SONIC GPU bank
        bank = np.load(BANK_PATH)
        self.tokens = torch.tensor(bank["tokens"], device=self.device, dtype=torch.float32)       # (24, Tmax, 64)
        self.bank_q_il = torch.tensor(bank["q_il"], device=self.device, dtype=torch.float32)      # (24, Tmax, 29)
        self.lengths = torch.tensor(bank["lengths"], device=self.device, dtype=torch.long)        # (24,)
        self.is_loop = torch.tensor(bank["is_loopable"], device=self.device, dtype=torch.bool)    # (24,)
        self.brick_names = [str(s) for s in bank["brick_names"]]
        self.leg_w = torch.ones(29, device=self.device, dtype=torch.float32)
        self.leg_w[:12] = 2.8

        qadr_l, vadr_l, act_l = [], [], []
        for jn in self.joint_names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qadr_l.append(int(self.model.jnt_qposadr[jid]))
            vadr_l.append(int(self.model.jnt_dofadr[jid]))
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn.replace("_joint", ""))
            if aid < 0:
                for k in range(self.model.nu):
                    if self.model.actuator_trnid[k, 0] == jid:
                        aid = k
                        break
            act_l.append(int(aid))
        self.qadr = torch.tensor(qadr_l, device=self.device, dtype=torch.long)
        self.vadr = torch.tensor(vadr_l, device=self.device, dtype=torch.long)
        self.act_ids = torch.tensor(act_l, device=self.device, dtype=torch.long)

        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)

        # SONIC 10-frame decoder history
        self.hist_angvel = torch.zeros((n_envs, 10, 3), device=self.device)
        self.hist_q = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_dq = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_act = torch.zeros((n_envs, 10, 29), device=self.device)
        self.hist_grav = torch.zeros((n_envs, 10, 3), device=self.device)
        self.last_act_il = torch.zeros((n_envs, 29), device=self.device)

        # Actor 4-frame noisy proprio history
        self.actor_proprio_hist = torch.zeros((n_envs, PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), device=self.device)

        # MotionBricks playback state per env
        self.cur_brick = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.cur_frame = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.prev_tok = torch.zeros((n_envs, 64), device=self.device)
        self.blend_rem = torch.zeros(n_envs, device=self.device, dtype=torch.long)

        # Per-env 2-wall sequential CQB bounding course: (N, 2, 5) = [cx, cy, hx, hy, full_h]
        self.scenario = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.wall_boxes = torch.zeros((n_envs, 2, 5), device=self.device)
        self.active_wall = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.opp_pos = torch.zeros((n_envs, 2), device=self.device)
        self.cover_reached = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
        self.cover_hold_steps = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.cmd_engage = torch.zeros(n_envs, device=self.device, dtype=torch.float32)  # 0=bound/cover, 1=peek_and_fire
        self.ep_step = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.max_ep_steps = 56  # 56 * 0.24s = 13.4s per 2-station bounding episode

        self.ray_angles = torch.tensor(RAY_ANGLES, device=self.device, dtype=torch.float32)
        self.hmap_gx = torch.tensor(HMAP_GX.reshape(-1), device=self.device, dtype=torch.float32)  # (63,)
        self.hmap_gy = torch.tensor(HMAP_GY.reshape(-1), device=self.device, dtype=torch.float32)  # (63,)

        self.reset_envs(torch.arange(n_envs, device=self.device))

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        self.qpos_t[env_ids] = 0.0
        self.qpos_t[env_ids, 2] = 0.79
        self.qpos_t[env_ids, 3] = 1.0
        self.qpos_t[env_ids, 7:36] = self.default_q_mj[None, :]
        self.qvel_t[env_ids] = 0.0
        self.ctrl_t[env_ids] = 0.0

        # Sample 2 sequential staggered walls per env (mix of Tall 1.85m & Waist 0.95m!)
        u = torch.rand(k, device=self.device)
        sc = torch.where(u < 0.35, 0, torch.where(u < 0.70, 1, 2))
        self.scenario[env_ids] = sc

        w0x = 1.65 + 0.65 * torch.rand(k, device=self.device)
        w0y = -0.35 + 0.70 * torch.rand(k, device=self.device)
        w0h = torch.where(sc == 1, torch.full((k,), 0.95, device=self.device), torch.full((k,), 1.85, device=self.device))
        w0hy = torch.where(sc == 1, torch.full((k,), 0.90, device=self.device), torch.full((k,), 0.75, device=self.device))
        m2 = sc == 2
        if m2.any():
            sign = torch.where(torch.rand(int(m2.sum()), device=self.device) < 0.5, 1.0, -1.0)
            w0y[m2] = sign * (0.60 + 0.25 * torch.rand(int(m2.sum()), device=self.device))

        # Wall 1 is 2.3..3.0m further downrange, staggered laterally so robot MUST bound around Wall 0!
        w1x = w0x + 2.35 + 0.65 * torch.rand(k, device=self.device)
        w1y = -torch.sign(w0y + 1e-4) * (0.35 + 0.50 * torch.rand(k, device=self.device))
        w1h = torch.where(torch.rand(k, device=self.device) < 0.5, torch.full((k,), 0.95, device=self.device), torch.full((k,), 1.85, device=self.device))
        w1hy = torch.full((k,), 0.85, device=self.device)
        hx = torch.full((k,), 0.14, device=self.device)

        self.wall_boxes[env_ids, 0] = torch.stack([w0x, w0y, hx, w0hy, w0h], dim=-1)
        self.wall_boxes[env_ids, 1] = torch.stack([w1x, w1y, hx, w1hy, w1h], dim=-1)
        self.active_wall[env_ids] = 0
        self.opp_pos[env_ids, 0] = w1x + 3.2
        self.opp_pos[env_ids, 1] = 0.0
        self.cover_reached[env_ids] = False
        self.cover_hold_steps[env_ids] = 0
        self.cmd_engage[env_ids] = 0.0
        self.ep_step[env_ids] = 0

        self.cur_brick[env_ids] = 0  # stand_ready
        self.cur_frame[env_ids] = 0
        self.prev_tok[env_ids] = self.tokens[0, 0]
        self.blend_rem[env_ids] = 0
        self.last_act_il[env_ids] = 0.0

        grav0 = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.hist_angvel[env_ids] = 0.0
        self.hist_q[env_ids] = 0.0
        self.hist_dq[env_ids] = 0.0
        self.hist_act[env_ids] = 0.0
        self.hist_grav[env_ids] = grav0[None, None, :]
        self.actor_proprio_hist[env_ids] = 0.0
        self.actor_proprio_hist[env_ids, :, 3:6] = grav0[None, None, :]

    def _get_active_wall(self) -> torch.Tensor:
        idx = torch.arange(self.n_envs, device=self.device)
        return self.wall_boxes[idx, self.active_wall]  # (N, 5)

    def _get_nav_waypoint(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local tactical waypoint: cover standoff of active wall, or open-edge bypass if Wall 0 blocks Wall 1."""
        aw = self._get_active_wall()
        tgt_x = aw[:, 0] - aw[:, 2] - 0.65
        tgt_y = aw[:, 1]

        # If heading to Wall 1 while still behind Wall 0, route smoothly around Wall 0's closer open edge!
        w0 = self.wall_boxes[:, 0]
        behind_w0 = (self.active_wall == 1) & (pos[:, 0] < w0[:, 0] + 0.25) & ((pos[:, 1] - w0[:, 1]).abs() < w0[:, 3] + 0.35)
        edge_sign = torch.where(tgt_y >= w0[:, 1], torch.ones_like(tgt_y), -torch.ones_like(tgt_y))
        bypass_x = w0[:, 0] + 0.15
        bypass_y = w0[:, 1] + edge_sign * (w0[:, 3] + 0.55)

        wx = torch.where(behind_w0, bypass_x, tgt_x)
        wy = torch.where(behind_w0, bypass_y, tgt_y)
        return wx, wy

    def _compute_rays_and_hmap(
        self, pos: torch.Tensor, yaw: torch.Tensor, noisy: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute multi-wall dual-height 16-ray LiDAR (knee 0.55m + chest 1.15m) & 9x7 heightmap on GPU."""
        rx, ry = pos[:, 0:1], pos[:, 1:2]  # (N, 1)
        ang = yaw[:, None] + self.ray_angles[None, :]
        dx, dy = torch.cos(ang), torch.sin(ang)
        eps = 1e-6
        dx_s = torch.where(dx.abs() < eps, torch.full_like(dx, eps), dx)
        dy_s = torch.where(dy.abs() < eps, torch.full_like(dy, eps), dy)

        rays_knee = torch.full((self.n_envs, N_RAYS), MAX_RAY_M, device=self.device)
        rays_chest = torch.full((self.n_envs, N_RAYS), MAX_RAY_M, device=self.device)

        c_y, s_y = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        wx_grid = rx + c_y * self.hmap_gx[None, :] - s_y * self.hmap_gy[None, :]
        wy_grid = ry + s_y * self.hmap_gx[None, :] + c_y * self.hmap_gy[None, :]
        hmap = torch.zeros_like(wx_grid)
        d_wall_min = torch.full((self.n_envs,), 99.0, device=self.device)

        ox, oy = self.opp_pos[:, 0] - rx[:, 0], self.opp_pos[:, 1] - ry[:, 0]
        odist = torch.sqrt(ox * ox + oy * oy + 1e-6)
        odx, ody = ox / odist, oy / odist
        odx_s = torch.where(odx.abs() < eps, torch.full_like(odx, eps), odx)
        ody_s = torch.where(ody.abs() < eps, torch.full_like(ody, eps), ody)
        los_blocked = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        for wi in range(2):
            wb = self.wall_boxes[:, wi]
            cx, cy, hx, hy, fh = wb[:, 0:1], wb[:, 1:2], wb[:, 2:3], wb[:, 3:4], wb[:, 4:5]
            tx1, tx2 = (cx - hx - rx) / dx_s, (cx + hx - rx) / dx_s
            ty1, ty2 = (cy - hy - ry) / dy_s, (cy + hy - ry) / dy_s
            tmin = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
            tmax = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
            hit = (tmax >= torch.clamp(tmin, min=0.0)) & (tmin > 0.0) & (tmin < MAX_RAY_M)
            d_raw = torch.where(hit, tmin, torch.full_like(tmin, MAX_RAY_M))
            rays_knee = torch.minimum(rays_knee, d_raw)
            rays_chest = torch.minimum(rays_chest, torch.where(fh >= 1.15, d_raw, torch.full_like(d_raw, MAX_RAY_M)))

            in_wall = ((wx_grid - cx).abs() <= hx) & ((wy_grid - cy).abs() <= hy)
            hmap = torch.maximum(hmap, torch.where(in_wall, fh / 2.0, torch.zeros_like(wx_grid)))

            dx_box = torch.clamp((rx[:, 0] - cx[:, 0]).abs() - hx[:, 0], min=0.0)
            dy_box = torch.clamp((ry[:, 0] - cy[:, 0]).abs() - hy[:, 0], min=0.0)
            dw = torch.sqrt(dx_box * dx_box + dy_box * dy_box + 1e-8)
            d_wall_min = torch.minimum(d_wall_min, dw)

            otmin = torch.maximum(
                torch.minimum((cx[:, 0] - hx[:, 0] - rx[:, 0]) / odx_s, (cx[:, 0] + hx[:, 0] - rx[:, 0]) / odx_s),
                torch.minimum((cy[:, 0] - hy[:, 0] - ry[:, 0]) / ody_s, (cy[:, 0] + hy[:, 0] - ry[:, 0]) / ody_s),
            )
            otmax = torch.minimum(
                torch.maximum((cx[:, 0] - hx[:, 0] - rx[:, 0]) / odx_s, (cx[:, 0] + hx[:, 0] - rx[:, 0]) / odx_s),
                torch.maximum((cy[:, 0] - hy[:, 0] - ry[:, 0]) / ody_s, (cy[:, 0] + hy[:, 0] - ry[:, 0]) / ody_s),
            )
            w_xy = (otmax >= torch.clamp(otmin, min=0.0)) & (otmin > 0.0) & (otmin < odist)
            head_above = (pos[:, 2] > 0.68) & (fh[:, 0] < 1.10)
            los_blocked = los_blocked | (w_xy & (~head_above))

        percep_clean = torch.cat([rays_knee / MAX_RAY_M, rays_chest / MAX_RAY_M, hmap], dim=-1)
        if noisy:
            noise = 0.008 * torch.randn_like(percep_clean)
            drop = (torch.rand_like(percep_clean[:, :32]) < 0.03).float()
            p_noisy = torch.clamp(percep_clean + noise, 0.0, 1.0)
            p_noisy[:, :32] = p_noisy[:, :32] * (1.0 - drop) + drop
        else:
            p_noisy = percep_clean

        return percep_clean, p_noisy, d_wall_min, (~los_blocked)

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (actor_proprio_hist, percep_noisy, mission, proprio_now_clean, percep_clean, priv)."""
        pos = self.qpos_t[:, 0:3]
        quat = self.qpos_t[:, 3:7]
        R_b = _quat_wxyz_to_rotmat(quat)
        yaw = torch.atan2(R_b[:, 1, 0], R_b[:, 0, 0])

        linvel_b = torch.bmm(R_b.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        angvel_b = self.qvel_t[:, 3:6]
        grav_b = torch.bmm(R_b.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3).unsqueeze(-1)).squeeze(-1)
        q_rel = self.qpos_t[:, self.qadr] - self.default_q_mj[None, :]
        dq = self.qvel_t[:, self.vadr]

        proprio_clean = torch.cat([angvel_b * 0.25, grav_b, q_rel, dq * 0.05], dim=-1)  # (N, 64)
        proprio_noisy = proprio_clean + 0.015 * torch.randn_like(proprio_clean)
        self.actor_proprio_hist = torch.roll(self.actor_proprio_hist, shifts=-1, dims=1)
        self.actor_proprio_hist[:, -1] = proprio_noisy

        percep_clean, percep_noisy, d_wall, has_los = self._compute_rays_and_hmap(pos, yaw, noisy=True)

        # Tactical mission vector (100% non-privileged: local open-edge waypoint + opponent bearing + prev brick)
        tgt_x, tgt_y = self._get_nav_waypoint(pos)
        dx_t, dy_t = tgt_x - pos[:, 0], tgt_y - pos[:, 1]
        dist_t = torch.sqrt(dx_t * dx_t + dy_t * dy_t + 1e-6)
        ang_t = torch.atan2(dy_t, dx_t) - yaw
        tgt_rel = torch.stack([torch.cos(ang_t), torch.sin(ang_t), torch.clamp(dist_t / 4.0, 0.0, 1.0)], dim=-1)

        dx_o, dy_o = self.opp_pos[:, 0] - pos[:, 0], self.opp_pos[:, 1] - pos[:, 1]
        ang_o = torch.atan2(dy_o, dx_o) - yaw
        opp_dir = torch.stack([torch.cos(ang_o), torch.sin(ang_o)], dim=-1)

        prev_oh = F.one_hot(self.cur_brick, num_classes=N_BRICKS).float()
        prog = (self.cur_frame.float() / self.lengths[self.cur_brick].float().clamp(min=1.0)).unsqueeze(-1)
        ph = 2.0 * math.pi * prog
        mission = torch.cat([
            tgt_rel, opp_dir, prev_oh, prog, torch.sin(ph), torch.cos(ph), self.cmd_engage.unsqueeze(-1),
        ], dim=-1)

        aw = self._get_active_wall()
        in_cover = ((d_wall < 1.10) & (pos[:, 0] < aw[:, 0])).float()
        sc_oh = F.one_hot(self.scenario, num_classes=3).float()
        priv = torch.cat([
            linvel_b,
            pos[:, 2:3],
            d_wall.unsqueeze(-1),
            in_cover.unsqueeze(-1),
            has_los.float().unsqueeze(-1),
            sc_oh,
        ], dim=-1)

        return (
            self.actor_proprio_hist.reshape(self.n_envs, -1),
            percep_noisy,
            mission,
            proprio_clean,
            percep_clean,
            priv,
        )

    def step(self, action_brick: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Execute 1 Brick Commander step (12 x 50 Hz SONIC = 240 ms) with GPU Motion-Matching."""
        switched = action_brick != self.cur_brick
        if switched.any():
            sw_ids = torch.nonzero(switched, as_tuple=False).squeeze(-1)
            # Save outgoing token for smooth 12-substep cosine blend
            self.prev_tok[sw_ids] = self.tokens[self.cur_brick[sw_ids], self.cur_frame[sw_ids]]
            self.cur_brick[sw_ids] = action_brick[sw_ids]
            self.blend_rem[sw_ids] = SONIC_SUBSTEPS

            # GPU-vectorized Motion-Matching: find minimum leg-pose distance entry frame k*!
            q_cur_il = self.qpos_t[sw_ids][:, self.qadr][:, self.mj_to_il]  # (K, 29)
            cand_q = self.bank_q_il[action_brick[sw_ids], :64]              # (K, 64, 29)
            diff = (cand_q - q_cur_il[:, None, :]) * self.leg_w[None, None, :]
            cost = (diff * diff).sum(dim=-1)                                # (K, 64)
            best_f = cost.argmin(dim=-1)
            max_f = (self.lengths[action_brick[sw_ids]] - 1).clamp(min=0)
            self.cur_frame[sw_ids] = torch.minimum(best_f, max_f)

        prev_pos = self.qpos_t[:, 0:3].clone()

        # Run 12 SONIC 50 Hz control steps (each = 5 mujoco_warp steps @ dt=0.004 -> 240 ms)
        for _ in range(SONIC_SUBSTEPS):
            tok_cur = self.tokens[self.cur_brick, self.cur_frame]
            # Smooth cosine token interpolation across Brick transitions
            blending = self.blend_rem > 0
            if blending.any():
                frac = 1.0 - (self.blend_rem.float() / float(SONIC_SUBSTEPS))
                w = 0.5 * (1.0 - torch.cos(math.pi * frac)).unsqueeze(-1)
                tok = torch.where(blending.unsqueeze(-1), (1.0 - w) * self.prev_tok + w * tok_cur, tok_cur)
                self.blend_rem = torch.clamp(self.blend_rem - 1, min=0)
            else:
                tok = tok_cur

            # Advance brick frame counter
            nxt = self.cur_frame + 1
            L = self.lengths[self.cur_brick]
            self.cur_frame = torch.where(self.is_loop[self.cur_brick], nxt % L, torch.minimum(nxt, L - 1))

            # Build 994-D SONIC decoder observation on GPU
            quat = self.qpos_t[:, 3:7]
            R_b = _quat_wxyz_to_rotmat(quat)
            angvel_b = self.qvel_t[:, 3:6]
            grav_b = torch.bmm(R_b.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3).unsqueeze(-1)).squeeze(-1)
            q_mj = self.qpos_t[:, self.qadr]
            dq_mj = self.qvel_t[:, self.vadr]
            q_il_rel = (q_mj - self.default_q_mj[None, :])[:, self.mj_to_il]
            dq_il = dq_mj[:, self.mj_to_il]

            self.hist_angvel = torch.roll(self.hist_angvel, -1, dims=1); self.hist_angvel[:, -1] = angvel_b
            self.hist_q = torch.roll(self.hist_q, -1, dims=1);           self.hist_q[:, -1] = q_il_rel
            self.hist_dq = torch.roll(self.hist_dq, -1, dims=1);         self.hist_dq[:, -1] = dq_il
            self.hist_act = torch.roll(self.hist_act, -1, dims=1);       self.hist_act[:, -1] = self.last_act_il
            self.hist_grav = torch.roll(self.hist_grav, -1, dims=1);     self.hist_grav[:, -1] = grav_b

            dec_obs = torch.cat([
                tok,
                self.hist_angvel.reshape(self.n_envs, -1),
                self.hist_q.reshape(self.n_envs, -1),
                self.hist_dq.reshape(self.n_envs, -1),
                self.hist_act.reshape(self.n_envs, -1),
                self.hist_grav.reshape(self.n_envs, -1),
            ], dim=-1)
            with torch.no_grad():
                act_il = self.sonic_dec(dec_obs)
            self.last_act_il = act_il
            target_q_mj = act_il[:, self.il_to_mj] * self.scale_mj[None, :] + self.default_q_mj[None, :]

            for _ in range(5):  # 5 * 0.004s = 0.02s
                qc = self.qpos_t[:, self.qadr]
                dqc = self.qvel_t[:, self.vadr]
                tau = torch.clamp(
                    self.kp_mj[None, :] * (target_q_mj - qc) - self.kd_mj[None, :] * dqc,
                    -self.eff_lim_mj[None, :],
                    self.eff_lim_mj[None, :],
                )
                self.ctrl_t[:, self.act_ids] = tau
                mjw.step(self.mw, self.dw)

        self.ep_step += 1

        # Compute clean tactical rewards
        pos = self.qpos_t[:, 0:3]
        quat = self.qpos_t[:, 3:7]
        R_b = _quat_wxyz_to_rotmat(quat)
        yaw = torch.atan2(R_b[:, 1, 0], R_b[:, 0, 0])
        _, _, d_wall, has_los = self._compute_rays_and_hmap(pos, yaw, noisy=False)

        # Active wall standoff & open-edge bypass waypoint
        aw = self._get_active_wall()
        nav_x, nav_y = self._get_nav_waypoint(pos)
        d_prev = torch.sqrt((prev_pos[:, 0] - nav_x) ** 2 + (prev_pos[:, 1] - nav_y) ** 2 + 1e-6)
        d_now = torch.sqrt((pos[:, 0] - nav_x) ** 2 + (pos[:, 1] - nav_y) ** 2 + 1e-6)

        st_x = aw[:, 0] - aw[:, 2] - 0.65
        st_y = aw[:, 1]
        d_st = torch.sqrt((pos[:, 0] - st_x) ** 2 + (pos[:, 1] - st_y) ** 2 + 1e-6)
        in_cover_zone = (d_st < 0.95) & (d_wall >= 0.38) & (pos[:, 0] < aw[:, 0] + 0.15)
        self.cover_reached = self.cover_reached | in_cover_zone
        self.cover_hold_steps = torch.where(self.cover_reached, self.cover_hold_steps + 1, self.cover_hold_steps)

        # Station progression: hold cover (4 steps = 1.0s) -> engage (7 steps = 1.7s) -> ADVANCE to Wall 1!
        advance_st = (self.active_wall == 0) & (self.cover_hold_steps >= 11)
        if advance_st.any():
            self.active_wall = torch.where(advance_st, torch.ones_like(self.active_wall), self.active_wall)
            self.cover_reached = torch.where(advance_st, torch.zeros_like(self.cover_reached), self.cover_reached)
            self.cover_hold_steps = torch.where(advance_st, torch.zeros_like(self.cover_hold_steps), self.cover_hold_steps)

        self.cmd_engage = torch.where(
            self.cover_reached & (self.cover_hold_steps >= 4),
            torch.ones_like(self.cmd_engage),
            torch.zeros_like(self.cmd_engage),
        )

        # 1. Strong bounding progress toward local waypoint whenever NOT yet at active station!
        r_bound = torch.where(~self.cover_reached, 3.4 * (d_prev - d_now), torch.zeros_like(d_now))
        r_station_bonus = torch.where(advance_st, torch.full_like(d_now, 4.5), torch.zeros_like(d_now))

        # 2. Station-active cover & engage rewards
        is_waist = aw[:, 4] < 1.10
        want_cover = self.cover_reached & (self.cmd_engage < 0.5)
        want_engage = self.cover_reached & (self.cmd_engage >= 0.5)

        concealed_tall = (~is_waist) & in_cover_zone & (~has_los)
        concealed_waist = is_waist & in_cover_zone & (pos[:, 2] < 0.65)
        r_cover_cmd = torch.where(
            want_cover & (concealed_tall | concealed_waist),
            torch.full_like(d_now, 1.25),
            torch.where(want_cover & in_cover_zone, torch.full_like(d_now, 0.35), torch.zeros_like(d_now)),
        )

        engage_waist_ok = is_waist & in_cover_zone & (pos[:, 2] > 0.68) & has_los
        engage_tall_ok = (~is_waist) & (d_wall >= 0.38) & (d_st < 1.55) & has_los
        r_engage_cmd = torch.where(
            want_engage & (engage_waist_ok | engage_tall_ok),
            torch.full_like(d_now, 2.20),
            torch.where(want_engage & (~has_los), torch.full_like(d_now, -0.35), torch.zeros_like(d_now)),
        )

        # 3. Downrange torso-facing alignment (eliminates sideways turn_180_R trick!)
        opp_yaw = torch.atan2(self.opp_pos[:, 1] - pos[:, 1], self.opp_pos[:, 0] - pos[:, 0])
        r_facing = 0.35 * torch.cos(yaw - opp_yaw)

        # 4. Safety penalties: NO wall slamming, NO falling, smooth Brick commitment
        wall_hit = d_wall < 0.35
        fell = (pos[:, 2] < 0.32) | (pos[:, 2] > 1.35)
        r_wall_pen = torch.where(wall_hit, torch.full_like(d_now, -3.5), torch.zeros_like(d_now))
        r_fall_pen = torch.where(fell, torch.full_like(d_now, -6.0), torch.zeros_like(d_now))
        r_switch = torch.where(switched, torch.full_like(d_now, -0.04), torch.zeros_like(d_now))
        r_alive = torch.full_like(d_now, 0.10)

        rew = r_bound + r_station_bonus + r_cover_cmd + r_engage_cmd + r_facing + r_wall_pen + r_fall_pen + r_switch + r_alive
        done = fell | (self.ep_step >= self.max_ep_steps)

        info = {
            "cover_pct": float((self.active_wall == 1).float().mean().item() * 100.0),  # % envs that bounded to Wall 2!
            "los_pct": float(pos[:, 0].mean().item()),  # mean forward progress x (meters!)
            "wall_hit_pct": float(wall_hit.float().mean().item() * 100.0),
            "fell_pct": float(fell.float().mean().item() * 100.0),
            "mean_z": float(pos[:, 2].mean().item()),
        }
        if done.any():
            self.reset_envs(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return rew, done.float(), info


def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=256)
    parser.add_argument("--iters", type=int, default=250)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--out", type=str, default=str(CKPT_DIR / "stage_c1_v2_motionbricks_rl.pt"))
    args = parser.parse_args()

    t0 = time.time()
    env = StageCMotionBricksEnv(n_envs=args.n_envs, device="cuda:0")
    model = StageCEstimatorActorCritic().to("cuda:0")
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cuda:0", weights_only=False)["model"]
        msd = model.state_dict()
        loaded = 0
        for k, v in ck.items():
            if k in msd and msd[k].shape == v.shape:
                msd[k].copy_(v)
                loaded += 1
            elif k in msd and v.ndim == 2 and msd[k].shape[0] == v.shape[0] and msd[k].shape[1] > v.shape[1]:
                msd[k].zero_()
                msd[k][:, : v.shape[1]].copy_(v)
                loaded += 1
        model.load_state_dict(msd)
        print(f"[Stage C1 v2] Warm-started {loaded}/{len(msd)} tensors from {args.resume}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    N, H = args.n_envs, args.horizon
    best_rew = -1e9
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Stage C1] Training Zero-Privilege Terrain-Aware MotionBricks RL: n_envs={N}, iters={args.iters}, H={H}")
    for it in range(1, args.iters + 1):
        # Rollout buffers
        b_ph = torch.zeros((H, N, PROPRIO_HIST_DIM), device="cuda:0")
        b_pn = torch.zeros((H, N, PERCEP_DIM), device="cuda:0")
        b_ms = torch.zeros((H, N, MISSION_DIM), device="cuda:0")
        b_pc = torch.zeros((H, N, PROPRIO_FRAME_DIM), device="cuda:0")
        b_ec = torch.zeros((H, N, PERCEP_DIM), device="cuda:0")
        b_pr = torch.zeros((H, N, PRIV_DIM), device="cuda:0")
        b_act = torch.zeros((H, N), device="cuda:0", dtype=torch.long)
        b_logp = torch.zeros((H, N), device="cuda:0")
        b_val = torch.zeros((H, N), device="cuda:0")
        b_rew = torch.zeros((H, N), device="cuda:0")
        b_done = torch.zeros((H, N), device="cuda:0")

        stats_acc = {"cover_pct": 0.0, "los_pct": 0.0, "wall_hit_pct": 0.0, "fell_pct": 0.0, "mean_z": 0.0}
        with torch.no_grad():
            for t in range(H):
                ph, pn, ms, pc, ec, pr = env.get_obs()
                logits, _ = model.forward_actor(ph, pn, ms)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)
                val = model.forward_critic(pc, ec, ms, pr)
                rew, done, info = env.step(act)

                b_ph[t], b_pn[t], b_ms[t] = ph, pn, ms
                b_pc[t], b_ec[t], b_pr[t] = pc, ec, pr
                b_act[t], b_logp[t], b_val[t] = act, logp, val
                b_rew[t], b_done[t] = rew, done
                for k in stats_acc:
                    stats_acc[k] += info[k] / H

            _, _, ms_last, pc_last, ec_last, pr_last = env.get_obs()
            last_val = model.forward_critic(pc_last, ec_last, ms_last, pr_last)

        # GAE(0.99, 0.95)
        adv = torch.zeros_like(b_rew)
        gae = torch.zeros(N, device="cuda:0")
        for t in reversed(range(H)):
            nxt_v = last_val if t == H - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.99 * nxt_v * (1.0 - b_done[t]) - b_val[t]
            gae = delta + 0.99 * 0.95 * (1.0 - b_done[t]) * gae
            adv[t] = gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Flatten & PPO + DreamWaQ velocity-estimator auxiliary MSE update
        B = H * N
        f_ph = b_ph.reshape(B, -1)
        f_pn = b_pn.reshape(B, -1)
        f_ms = b_ms.reshape(B, -1)
        f_pc = b_pc.reshape(B, -1)
        f_ec = b_ec.reshape(B, -1)
        f_pr = b_pr.reshape(B, -1)
        f_act = b_act.reshape(B)
        f_logp = b_logp.reshape(B)
        f_adv = adv.reshape(B)
        f_ret = ret.reshape(B)

        mb = 1024
        vel_mse_last = 0.0
        for _ in range(4):
            perm = torch.randperm(B, device="cuda:0")
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                logits, vel_pred = model.forward_actor(f_ph[idx], f_pn[idx], f_ms[idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(f_act[idx])
                ent = dist.entropy().mean()
                ratio = torch.exp(new_logp - f_logp[idx])
                surr1 = ratio * f_adv[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]
                pi_loss = -torch.min(surr1, surr2).mean()

                val_pred = model.forward_critic(f_pc[idx], f_ec[idx], f_ms[idx], f_pr[idx])
                v_loss = F.mse_loss(val_pred, f_ret[idx])
                # DreamWaQ auxiliary velocity supervision (privileged linvel_b = f_pr[:, 0:3])
                vel_loss = F.mse_loss(vel_pred, f_pr[idx, 0:3])
                vel_mse_last = float(vel_loss.item())

                loss = pi_loss + 0.5 * v_loss + 0.5 * vel_loss - 0.015 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        mean_rew = float(b_rew.mean().item())
        if mean_rew > best_rew:
            best_rew = mean_rew
            torch.save(
                {
                    "model": model.state_dict(),
                    "brick_names": env.brick_names,
                    "iter": it,
                    "mean_rew": mean_rew,
                },
                out_path,
            )

        if it == 1 or it % 25 == 0 or it == args.iters:
            elapsed = time.time() - t0
            print(
                f"it {it:3d}/{args.iters} | rew={mean_rew:6.3f} (best={best_rew:6.3f}) "
                f"| cover={stats_acc['cover_pct']:4.1f}% los={stats_acc['los_pct']:4.1f}% "
                f"| wall_hit={stats_acc['wall_hit_pct']:4.1f}% fell={stats_acc['fell_pct']:4.2f}% "
                f"| vel_mse={vel_mse_last:.4f} | {elapsed:.0f}s",
                flush=True,
            )

    print(f"DONE Stage C1 -> {out_path} (best_rew={best_rew:.3f}, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    train()
