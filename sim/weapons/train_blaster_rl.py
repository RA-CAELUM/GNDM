#!/usr/bin/env python3
"""GPU-Vectorized 17-DOF Dynamic Upper-Body Blaster RL Trainer (mujoco_warp + PPO on RTX 5070).

Trains an emergent, non-scripted 17-DOF upper-body policy (waist 3 + L-arm 7 + R-arm 7) with
ZERO preset grasp poses:
  - Free-ranging shoulder/elbow/wrist aiming across +-105 deg azimuth, +-28 deg elevation
  - Emergent wall-avoidance chest-tuck via exact 3D bunker SDF on muzzle & right wrist
  - Emergent 1H <-> 2H dynamic bracing (left palm tracks live `magnum_support_site` when steady,
    detaches naturally during high-speed sprints or wide off-axis shots)
  - Active recoil recovery from simulated physical wrist/elbow kicks on shot discharge

Outputs:
  - `sim/weapons/checkpoints/blaster_rl_v1.pt` (plug-and-play into GR00T SONIC 17-DOF override!)
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.weapons.blaster_awareness_net import HORIZ_ANGLES, MAX_RAY_M, N_HORIZ_RAYS

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_OUT = REPO_ROOT / "sim" / "weapons" / "checkpoints" / "blaster_rl_v1.pt"

UPPER_JOINT_NAMES = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

OBS_DIM = 84
ACT_DIM = 17


class BlasterActorCritic(nn.Module):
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
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.2))
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        val = self.critic(obs).squeeze(-1)
        return action, logp, val

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.2))
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(action).sum(-1)
        ent = dist.entropy().sum(-1)
        val = self.critic(obs).squeeze(-1)
        return logp, ent, val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))


def _build_upper_g1_magnum_model() -> mujoco.MjModel:
    """Compile G1 + Halo CE Magnum with fixed torso base (zero legs overhead) for fast GPU RL."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.option.timestep = 0.004  # 250 Hz physics -> 5 substeps per 50 Hz RL step!
    spec.option.iterations = 8
    spec.option.ls_iterations = 8

    # Remove freejoint so pelvis sits fixed at z=0.78 (SONIC balances legs at deployment!)
    pelvis = spec.body("pelvis")
    pelvis.pos = [0.0, 0.0, 0.78]
    for j in list(pelvis.joints):
        spec.delete(j)
    # Remove leg subtrees to make GPU Warp physics 3x faster!
    for leg in ("left_hip_pitch_link", "right_hip_pitch_link"):
        b = spec.body(leg)
        if b is not None:
            spec.delete(b)

    # Enable onboard gravity compensation on upper body (standard G1 motor controller)
    for b in spec.bodies:
        b.gravcomp = 1.0

    # Attach Halo CE Magnum (frame + muzzle site + support site) to right_wrist_yaw_link
    rw = spec.body("right_wrist_yaw_link")
    gun = rw.add_body()
    gun.name = "halo_ce_magnum_frame"
    gun.pos = [0.1350, 0.0220, -0.0040]
    gun.quat = [0.998719, 0.0, -0.050593, 0.0]
    gun.mass = 0.52
    gun.ipos = [0.02, 0.0, 0.02]
    gun.inertia = [0.0005, 0.0008, 0.0007]
    gun.gravcomp = 1.0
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

    # Disable all mesh collisions in this upper-body training model (walls handled by exact 3D GPU SDF!)
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0

    # Rebuild clean 17-DOF torque actuators for upper body only
    for a in list(spec.actuators):
        spec.delete(a)
    for jn in UPPER_JOINT_NAMES:
        a = spec.add_actuator()
        a.name = f"act_{jn}"
        a.target = jn
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gear[0] = 1.0

    model = spec.compile()
    # Exact Unitree G1 upper-body motor armature
    A5020, A7520_14, A4010 = 0.003609725, 0.010177520, 0.00425
    arm = np.array([
        A7520_14, A5020, A5020,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        A5020, A5020, A5020, A5020, A5020, A4010, A4010,
    ], dtype=np.float64)
    for i, jn in enumerate(UPPER_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        model.dof_armature[model.jnt_dofadr[jid]] = arm[i]
    return model


class BlasterWarpEnv:
    """512-world GPU-vectorized upper-body blaster environment in mujoco_warp."""

    def __init__(self, n_envs: int = 512, device: str = "cuda:0") -> None:
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.model = _build_upper_g1_magnum_model()
        self.mw = mjw.put_model(self.model)
        self.dw = mjw.make_data(self.model, nworld=n_envs, nconmax=4, njmax=32)

        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_JOINT_NAMES]
        self.qadr = torch.tensor([int(self.model.jnt_qposadr[j]) for j in jids], device=self.device, dtype=torch.long)
        self.vadr = torch.tensor([int(self.model.jnt_dofadr[j]) for j in jids], device=self.device, dtype=torch.long)
        self.q_lo = torch.tensor([float(self.model.jnt_range[j, 0]) for j in jids], device=self.device, dtype=torch.float32)
        self.q_hi = torch.tensor([float(self.model.jnt_range[j, 1]) for j in jids], device=self.device, dtype=torch.float32)
        self.q_lo[0], self.q_hi[0] = -0.42, 0.42  # waist_yaw bounded so arms/wrists carry aiming!
        self.q_lo[1], self.q_hi[1] = -0.10, 0.10
        self.q_lo[2], self.q_hi[2] = -0.20, 0.20

        self.s_muz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
        self.s_sup = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
        self.s_lh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        self.b_rw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        # PD gains matching SONIC upper body
        self.kp = torch.tensor([
            120, 120, 120,
            60, 60, 45, 50, 22, 22, 22,
            60, 60, 45, 50, 22, 22, 22,
        ], device=self.device, dtype=torch.float32)
        self.kd = torch.tensor([
            6.0, 6.0, 6.0,
            3.5, 3.5, 2.8, 3.0, 1.4, 1.4, 1.4,
            3.5, 3.5, 2.8, 3.0, 1.4, 1.4, 1.4,
        ], device=self.device, dtype=torch.float32)
        self.tau_lim = torch.tensor([
            88, 50, 50,
            25, 25, 25, 25, 18, 18, 18,
            25, 25, 25, 25, 18, 18, 18,
        ], device=self.device, dtype=torch.float32)

        self.q_init = torch.tensor([
            0.0, 0.0, 0.02,
            -0.30, 0.08, 0.12, 1.05, 0.0, 0.0, 0.0,
            -0.65, -0.06, 0.20, 1.15, 0.10, 0.0, -0.15,
        ], device=self.device, dtype=torch.float32)

        self.horiz_angles = torch.tensor(HORIZ_ANGLES, device=self.device, dtype=torch.float32)
        self.ray_cos = torch.cos(self.horiz_angles)
        self.ray_sin = torch.sin(self.horiz_angles)

        # Per-env scenario buffers
        self.target_az = torch.zeros(n_envs, device=self.device)
        self.target_el = torch.zeros(n_envs, device=self.device)
        self.target_dir = torch.zeros((n_envs, 3), device=self.device)
        self.has_los = torch.ones(n_envs, device=self.device)
        self.sprint_spd = torch.zeros(n_envs, device=self.device)
        # Randomized bunker box per env (cx, cy, hx, hy, top_z); if has_wall==0, box is far away
        self.box_c = torch.zeros((n_envs, 2), device=self.device)
        self.box_h = torch.zeros((n_envs, 2), device=self.device)
        self.box_top = torch.zeros(n_envs, device=self.device)
        self.has_wall = torch.zeros(n_envs, device=self.device)

        self.q_target = self.q_init.unsqueeze(0).repeat(n_envs, 1)
        self.prev_act = torch.zeros((n_envs, ACT_DIM), device=self.device)
        self.step_count = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.recoil_cd = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.max_ep_steps = 200  # 4.0 s per episode

        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)
        self.site_xpos_t = wp.to_torch(self.dw.site_xpos)
        self.site_xmat_t = wp.to_torch(self.dw.site_xmat)
        self.xpos_t = wp.to_torch(self.dw.xpos)

        self._sample_scenarios(torch.arange(n_envs, device=self.device))
        self.reset_envs(torch.arange(n_envs, device=self.device))

    def _sample_scenarios(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        az = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.radians(105.0)
        el = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.radians(28.0)
        self.target_az[ids] = az
        self.target_el[ids] = el
        self.target_dir[ids, 0] = torch.cos(el) * torch.cos(az)
        self.target_dir[ids, 1] = torch.cos(el) * torch.sin(az)
        self.target_dir[ids, 2] = torch.sin(el)
        self.has_los[ids] = (torch.rand(m, device=self.device) < 0.85).float()
        self.sprint_spd[ids] = torch.rand(m, device=self.device) * 2.8

        # 60% of scenarios place a bunker/wall right in CQB proximity (0.24..1.25 m from chest!)
        hw = (torch.rand(m, device=self.device) < 0.60).float()
        self.has_wall[ids] = hw
        ang = (torch.rand(m, device=self.device) * 2.0 - 1.0) * math.radians(65.0)
        dist = 0.24 + torch.rand(m, device=self.device) * 1.05
        hx = 0.35 + torch.rand(m, device=self.device) * 0.15
        hy = 0.65 + torch.rand(m, device=self.device) * 0.35
        # Place box front face at distance `dist` along `ang`
        cx = torch.cos(ang) * (dist + hx)
        cy = torch.sin(ang) * (dist + hy * 0.5)
        cx = torch.where(hw > 0.5, cx, torch.full_like(cx, 10.0))
        cy = torch.where(hw > 0.5, cy, torch.full_like(cy, 10.0))
        self.box_c[ids, 0] = cx
        self.box_c[ids, 1] = cy
        self.box_h[ids, 0] = hx
        self.box_h[ids, 1] = hy
        self.box_top[ids] = torch.where(torch.rand(m, device=self.device) < 0.65,
                                        torch.full((m,), 1.85, device=self.device),
                                        torch.full((m,), 0.96, device=self.device))

    def reset_envs(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        noise = (torch.rand((m, ACT_DIM), device=self.device) - 0.5) * 0.20
        q0 = torch.clamp(self.q_init.unsqueeze(0) + noise, self.q_lo, self.q_hi)
        self.qpos_t[ids[:, None], self.qadr[None, :]] = q0
        self.qvel_t[ids[:, None], self.vadr[None, :]] = 0.0
        self.q_target[ids] = q0
        self.prev_act[ids] = 0.0
        self.step_count[ids] = 0
        self.recoil_cd[ids] = 0
        self._sample_scenarios(ids)
        mjw.forward(self.mw, self.dw)
        wp.synchronize()

    def _box_sdf(self, pts: torch.Tensor) -> torch.Tensor:
        """Vectorized 3D box SDF for (N, 3) points against per-env bunker boxes."""
        dx = torch.abs(pts[:, 0] - self.box_c[:, 0]) - self.box_h[:, 0]
        dy = torch.abs(pts[:, 1] - self.box_c[:, 1]) - self.box_h[:, 1]
        hz = 0.5 * self.box_top
        dz = torch.abs(pts[:, 2] - hz) - hz
        qx = torch.clamp(dx, min=0.0)
        qy = torch.clamp(dy, min=0.0)
        qz = torch.clamp(dz, min=0.0)
        outside = torch.sqrt(qx * qx + qy * qy + qz * qz + 1e-12)
        inside = torch.clamp(torch.maximum(torch.maximum(dx, dy), dz), max=0.0)
        return outside + inside

    def _raycast_16_3(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact GPU-vectorized 16 horizontal + 3 vertical rays matching `sense_clearance_rays`."""
        # Slab intersection from origin (0, 0) against per-env AABB [c-h, c+h]
        bmin_x = (self.box_c[:, 0] - self.box_h[:, 0]).unsqueeze(1)
        bmax_x = (self.box_c[:, 0] + self.box_h[:, 0]).unsqueeze(1)
        bmin_y = (self.box_c[:, 1] - self.box_h[:, 1]).unsqueeze(1)
        bmax_y = (self.box_c[:, 1] + self.box_h[:, 1]).unsqueeze(1)

        dx = self.ray_cos.unsqueeze(0)  # (1, 16)
        dy = self.ray_sin.unsqueeze(0)
        inv_x = torch.where(dx.abs() > 1e-6, 1.0 / torch.where(dx.abs() > 1e-6, dx, torch.ones_like(dx)), torch.full_like(dx, 1e6))
        inv_y = torch.where(dy.abs() > 1e-6, 1.0 / torch.where(dy.abs() > 1e-6, dy, torch.ones_like(dy)), torch.full_like(dy, 1e6))

        tx1, tx2 = bmin_x * inv_x, bmax_x * inv_x
        ty1, ty2 = bmin_y * inv_y, bmax_y * inv_y
        tmin = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
        tmax = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
        hit = (tmax >= torch.clamp(tmin, min=0.0)) & (tmin > 0.0) & (self.box_top.unsqueeze(1) >= 1.02)
        d_h = torch.where(hit, torch.clamp(tmin, max=MAX_RAY_M), torch.full_like(tmin, MAX_RAY_M))
        horiz = d_h / MAX_RAY_M

        # 3 forward vertical rays (z = 0.68, 1.05, 1.38)
        fwd_hit = (bmax_y[:, 0] >= 0.0) & (bmin_y[:, 0] <= 0.0) & (bmin_x[:, 0] > 0.0)
        d_fwd = torch.where(fwd_hit, torch.clamp(bmin_x[:, 0], max=MAX_RAY_M), torch.full((self.n_envs,), MAX_RAY_M, device=self.device))
        v0 = torch.where(self.box_top >= 0.68, d_fwd, torch.full_like(d_fwd, MAX_RAY_M)) / MAX_RAY_M
        v1 = torch.where(self.box_top >= 1.05, d_fwd, torch.full_like(d_fwd, MAX_RAY_M)) / MAX_RAY_M
        v2 = torch.where(self.box_top >= 1.38, d_fwd, torch.full_like(d_fwd, MAX_RAY_M)) / MAX_RAY_M
        vert = torch.stack([v0, v1, v2], dim=-1)
        return horiz, vert

    def get_obs(self) -> torch.Tensor:
        horiz, vert = self._raycast_16_3()
        q = self.qpos_t[:, self.qadr]
        dq = self.qvel_t[:, self.vadr]
        p_muz = self.site_xpos_t[:, self.s_muz] - torch.tensor([0.0, 0.0, 0.78], device=self.device)
        fwd_muz = self.site_xmat_t[:, self.s_muz, :, 0]
        p_sup = self.site_xpos_t[:, self.s_sup]
        p_lh = self.site_xpos_t[:, self.s_lh]
        lh_rel = p_lh - p_sup

        return torch.cat([
            horiz,                                # 16
            vert,                                 # 3
            self.target_dir,                      # 3
            self.has_los.unsqueeze(-1),           # 1
            (self.sprint_spd / 3.0).unsqueeze(-1),# 1
            q,                                    # 17
            dq * 0.1,                             # 17
            self.prev_act,                        # 17
            p_muz,                                # 3
            fwd_muz,                              # 3
            lh_rel,                               # 3
        ], dim=-1)                                # Total = 84

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        action = torch.clamp(action, -1.0, 1.0)
        # Smooth incremental joint targets (max 4.5 rad/s -> 0.09 rad per 20 ms step)
        self.q_target = torch.clamp(self.q_target + action * 0.14, self.q_lo, self.q_hi)

        # 5 physics substeps at 250 Hz (total 20 ms = 50 Hz RL step)
        for _ in range(5):
            q = self.qpos_t[:, self.qadr]
            dq = self.qvel_t[:, self.vadr]
            tau = torch.clamp(self.kp * (self.q_target - q) - self.kd * dq, -self.tau_lim, self.tau_lim)
            self.ctrl_t[:, :] = tau
            mjw.step(self.mw, self.dw)
        wp.synchronize()

        self.step_count += 1
        self.recoil_cd = torch.clamp(self.recoil_cd - 1, min=0)

        # Compute emergent task-level rewards (ZERO preset grasp pose!)
        p_muz = self.site_xpos_t[:, self.s_muz]
        R_muz = self.site_xmat_t[:, self.s_muz]
        fwd_muz = R_muz[:, :, 0]
        up_muz = R_muz[:, :, 2]
        p_rw = self.xpos_t[:, self.b_rw]
        p_sup = self.site_xpos_t[:, self.s_sup]
        p_lh = self.site_xpos_t[:, self.s_lh]

        d_muz = self._box_sdf(p_muz)
        d_rw = self._box_sdf(p_rw)
        wall_clear = (d_muz > 0.20).float()

        # 1. Dynamic aiming reward + natural chest-level shooting envelope (prevents overhead arm shortcut!)
        cos_aim = (fwd_muz * self.target_dir).sum(-1)
        az_c = torch.clamp(self.target_az, -math.radians(105.0), math.radians(105.0))
        p_zone = torch.stack([
            0.48 * torch.cos(az_c),
            0.48 * torch.sin(az_c),
            1.05 + 0.16 * torch.sin(self.target_el),
        ], dim=-1)
        r_env = torch.exp(-4.5 * ((p_muz - p_zone) ** 2).sum(-1))
        r_aim = self.has_los * wall_clear * (
            3.5 * torch.exp(-3.5 * (1.0 - cos_aim))
            + 1.6 * r_env
            + 0.6 * torch.clamp(up_muz[:, 2], min=0.0)
        )

        # 2. Simulated physical recoil impulse when aligned & firing -> RL learns active recoil recovery!
        fire_now = (self.has_los > 0.5) & (d_muz > 0.24) & (cos_aim > 0.94) & (self.recoil_cd == 0)
        if fire_now.any():
            # Kick right wrist pitch + right elbow back slightly (physical recoil perturbation)
            self.qvel_t[fire_now, self.vadr[15]] -= 2.2   # right_wrist_pitch kick up
            self.qvel_t[fire_now, self.vadr[13]] += 1.4   # right_elbow kick back
            self.recoil_cd[fire_now] = 22                 # 0.44 s semi-auto cadence

        # 3. Emergent wall avoidance & sternum chest-tuck (NO side-flapping!)
        wall_pen = -8.0 * torch.clamp(0.24 - d_muz, min=0.0) - 4.0 * torch.clamp(0.20 - d_rw, min=0.0)
        # When a wall is close (< 0.85 m from origin), reward pulling muzzle cleanly to sternum [0.20, 0, 1.00]
        p_sternum = torch.tensor([0.20, 0.0, 1.00], device=self.device).unsqueeze(0)
        box_dist0 = self._box_sdf(torch.tensor([[0.25, 0.0, 1.00]], device=self.device).expand(self.n_envs, -1))
        near_wall = (box_dist0 < 0.72).float()
        r_tuck = near_wall * 2.2 * torch.exp(-6.0 * ((p_muz - p_sternum) ** 2).sum(-1))

        # 4. Emergent 1H <-> 2H dynamic bracing (left palm meets live `magnum_support_site` when steady!)
        want_2h = ((self.sprint_spd < 1.75) & (self.target_az.abs() < math.radians(65.0)) & (self.has_los > 0.5) & (near_wall < 0.5)).float()
        d_lh = torch.norm(p_lh - p_sup, dim=-1)
        r_2h = want_2h * 1.8 * torch.exp(-9.0 * d_lh)

        # 5. Athletic smoothness & anti-side-flap / anti-overhead regularization
        q = self.qpos_t[:, self.qadr]
        dq = self.qvel_t[:, self.vadr]
        r_reg = (
            -0.8 * (q[:, 0] ** 2)                                     # arms/wrists aim, not whole-body spin
            -0.5 * (torch.clamp(-q[:, 11] - 0.30, min=0.0) ** 2)      # prevent right arm outward chicken-wing
            -0.5 * (torch.clamp(q[:, 4] - 0.30, min=0.0) ** 2)        # prevent left arm outward chicken-wing
            -1.5 * (torch.clamp(p_muz[:, 2] - 1.24, min=0.0) ** 2)    # prevent raising blaster above head
            -0.08 * ((action - self.prev_act) ** 2).sum(-1)
            -0.004 * (dq ** 2).sum(-1)
        )

        rew = r_aim + wall_pen + r_tuck + r_2h + r_reg
        self.prev_act = action.clone()

        # Mid-episode scenario switch at step 100 so policy learns dynamic transitions!
        switch_ids = torch.where(self.step_count == 100)[0]
        if len(switch_ids) > 0:
            self._sample_scenarios(switch_ids)

        done = self.step_count >= self.max_ep_steps
        done_ids = torch.where(done)[0]
        if len(done_ids) > 0:
            self.reset_envs(done_ids)

        metrics = {
            "aim_deg": float(torch.rad2deg(torch.acos(torch.clamp(cos_aim, -1.0, 1.0))).mean().item()),
            "wall_clip_pct": float((d_muz < 0.0).float().mean().item() * 100.0),
            "lh_dist_cm": float(d_lh[want_2h > 0.5].mean().item() * 100.0) if (want_2h > 0.5).any() else 0.0,
        }
        return self.get_obs(), rew, done.float(), metrics


def main() -> None:
    t0 = time.time()
    wp.init()
    n_envs = 512
    rollout_steps = 32
    total_iters = 450  # 450 * 512 * 32 = 7.37M env steps (~4.5 min on RTX 5070!)
    device = torch.device("cuda:0")

    print(f"[BlasterRL] Initializing {n_envs} GPU mujoco_warp envs on RTX 5070...", flush=True)
    env = BlasterWarpEnv(n_envs=n_envs, device="cuda:0")
    ac = BlasterActorCritic(OBS_DIM, ACT_DIM).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=3e-4)

    obs = env.get_obs()
    obs_buf = torch.zeros((rollout_steps, n_envs, OBS_DIM), device=device)
    act_buf = torch.zeros((rollout_steps, n_envs, ACT_DIM), device=device)
    logp_buf = torch.zeros((rollout_steps, n_envs), device=device)
    rew_buf = torch.zeros((rollout_steps, n_envs), device=device)
    done_buf = torch.zeros((rollout_steps, n_envs), device=device)
    val_buf = torch.zeros((rollout_steps, n_envs), device=device)

    for it in range(1, total_iters + 1):
        with torch.no_grad():
            for t in range(rollout_steps):
                action, logp, val = ac.act(obs)
                obs_buf[t] = obs
                act_buf[t] = action
                logp_buf[t] = logp
                val_buf[t] = val
                obs, rew, done, metrics = env.step(action)
                rew_buf[t] = rew
                done_buf[t] = done

            last_val = ac.critic(obs).squeeze(-1)
            adv = torch.zeros_like(rew_buf)
            gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(rollout_steps)):
                nxt_v = last_val if t == rollout_steps - 1 else val_buf[t + 1]
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.98 * nxt_v * mask - val_buf[t]
                gae = delta + 0.98 * 0.95 * mask * gae
                adv[t] = gae
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, OBS_DIM)
        b_act = act_buf.reshape(-1, ACT_DIM)
        b_logp = logp_buf.reshape(-1)
        b_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(-1)

        batch_sz = b_obs.shape[0]
        mb_sz = 2048
        for _ in range(4):
            perm = torch.randperm(batch_sz, device=device)
            for start in range(0, batch_sz, mb_sz):
                idx = perm[start : start + mb_sz]
                logp, ent, val = ac.evaluate(b_obs[idx], b_act[idx])
                ratio = torch.exp(logp - b_logp[idx])
                s1 = ratio * b_adv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * b_adv[idx]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * ((val - b_ret[idx]) ** 2).mean()
                loss = pi_loss + 0.5 * v_loss - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        if it == 1 or it % 20 == 0 or it == total_iters:
            sps = (it * rollout_steps * n_envs) / max(1e-3, time.time() - t0)
            print(
                f"  it {it:3d}/{total_iters} | rew={rew_buf.mean().item():+6.3f} | "
                f"aim={metrics['aim_deg']:4.1f}deg | wall_clip={metrics['wall_clip_pct']:4.1f}% | "
                f"2H_dist={metrics['lh_dist_cm']:4.1f}cm | {sps/1000:.1f}k steps/s | {time.time()-t0:.1f}s",
                flush=True,
            )

    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": ac.state_dict(), "obs_dim": OBS_DIM, "act_dim": ACT_DIM}, CKPT_OUT)
    print(f"[BlasterRL] Saved emergent 17-DOF RL policy -> {CKPT_OUT} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
