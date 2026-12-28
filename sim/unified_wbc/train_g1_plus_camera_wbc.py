#!/usr/bin/env python3
"""Option A: Unified 50 Hz 31-DOF Camera-Aware AMP-WBC on Unitree G1+ (`g1_pl.xml`, 2-DOF Gimbaling Head).

ONE single continuous policy controls ALL 31 DOFs jointly (12 legs + 3 waist + 14 arms + 2 gimbaling head):
  - ZERO separate arm override fighting leg balance!
  - ZERO rigid discrete Brick drift!
  - 100% onboard camera-aware perception in Actor (ZERO privileged info!):
      * `head_rgbd` D435i camera (`87°H x 58°V`) bolted to gimbaling `head_link`:
        projects target into `head_link` camera pixels `(u_cam, v_cam, depth_cam)` with exact wall occlusion!
        If occluded or out-of-FOV, Actor sees `cam_visible = 0` -> must gimbal head & peek/bound around cover!
      * 360° Livox Mid-360 dual-height LiDAR (`32` rays) + `9x7` ego heightmap (`63` cells) with realistic noise
      * 4-frame noisy proprioception history (`31` DOFs) + detached DreamWaQ `vel_head`
  - Asymmetric Privileged Critic (training only, discarded at deployment)
  - LSGAN AMP Style Discriminator trained on `88,880` transitions from all `752` native `Kimodo-G1` clips (ZERO Mixamo!)
  - Multi-wall sequential cover-to-cover bounding + camera-aware 2H aiming + zero cheat forces (`qfrc_applied == 0`)

Saves checkpoints to `sim/unified_wbc/checkpoints/g1_plus_camera_amp_wbc.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.unified_wbc.train_unified_wbc import _quat_wxyz_to_rotmat
from sim.weapons.build_g1_inspire_magnum_xml import G1_PLUS_MESH_DIR, G1_PLUS_XML
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
AMP_DATA_PATH = REPO_ROOT / "sim" / "unified_wbc" / "kimodo_amp_dataset.npz"
CKPT_DIR = REPO_ROOT / "sim" / "unified_wbc" / "checkpoints"

N_DOF = 31  # 29 G1 body DOFs + neck_pitch_joint (29) + neck_yaw_joint (30)
N_RAYS = 16
MAX_RAY_M = 4.0
RAY_ANGLES = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False, dtype=np.float32)

HMAP_X = np.linspace(0.0, 2.4, 9, dtype=np.float32)
HMAP_Y = np.linspace(-0.9, 0.9, 7, dtype=np.float32)
HMAP_GX, HMAP_GY = np.meshgrid(HMAP_X, HMAP_Y, indexing="ij")
HMAP_DIM = 63

PROPRIO_FRAME_DIM = 3 + 3 + N_DOF + N_DOF  # angvel(3) + grav(3) + q_rel(31) + dq(31) = 68
PROPRIO_HIST_LEN = 4
PROPRIO_HIST_DIM = PROPRIO_FRAME_DIM * PROPRIO_HIST_LEN  # 272
HEAD_CAM_DIM = 4  # cam_visible(1) + u_cam(1) + v_cam(1) + depth_cam(1)
PERCEP_DIM = 2 * N_RAYS + HMAP_DIM + HEAD_CAM_DIM  # 32 + 63 + 4 = 99
MISSION_DIM = 3 + 1 + N_DOF  # nav_rel(cos,sin,dist)(3) + cmd_engage(1) + prev_action(31) = 35
PRIV_DIM = 3 + 1 + 1 + 3 + 1  # linvel_b(3) + pelvis_z(1) + d_wall(1) + tgt_rel_body(3) + aim_err(1) = 9
AMP_STATE_DIM = 36  # pelvis_z(1) + grav_b(3) + linvel_b(3) + q_body(29)


def build_g1_plus_warp_model() -> tuple[mujoco.MjModel, list[str], int, int, int]:
    """Compile clean 31-DOF Unitree G1+ (`g1_pl.xml`) for fast GPU `mujoco_warp` training."""
    root = ET.parse(G1_PLUS_XML).getroot()
    comp = root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]
    asset = root.find("asset")
    for m in asset.findall("mesh"):
        f = m.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            m.attrib["file"] = str((G1_PLUS_MESH_DIR / f).resolve())

    # Strip rubber hand geoms & add realistic Magnum+Inspire wrist payload inertia
    for b in root.iter("body"):
        bn = b.attrib.get("name", "")
        if bn in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            for g in list(b.findall("geom")):
                if "rubber_hand" in g.attrib.get("mesh", "").lower():
                    b.remove(g)
            pay = ET.SubElement(b, "body", name=f"payload_{bn}", pos="0.11 0.01 0.0" if "right" in bn else "0.06 0.0 0.0")
            ET.SubElement(
                pay, "inertial", pos="0 0 0",
                mass="0.80" if "right" in bn else "0.28",
                diaginertia="0.0012 0.0018 0.0016" if "right" in bn else "0.0004 0.0005 0.0004",
            )

    # Ensure flat floor plane exists
    wb = root.find("worldbody")
    if not any(g.attrib.get("type") == "plane" for g in root.iter("geom")):
        ET.SubElement(wb, "geom", name="arena_floor_plane", type="plane", size="30 30 0.05", contype="1", conaffinity="1")

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.attrib["timestep"] = "0.004"
    opt.attrib["integrator"] = "implicitfast"

    tmp_xml = REPO_ROOT / ".agents" / "g1_plus_31dof_warp.xml"
    tmp_xml.parent.mkdir(parents=True, exist_ok=True)
    tmp_xml.write_text(ET.tostring(root, encoding="unicode"))
    model = mujoco.MjModel.from_xml_path(str(tmp_xml))

    j29 = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    joint_names = j29 + ["neck_pitch_joint", "neck_yaw_joint"]
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_link")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    return model, joint_names, head_bid, rw_bid, lw_bid


class G1PlusCameraAMPActorCritic(nn.Module):
    """Zero-Privilege 31-DOF Continuous Gaussian Actor + DreamWaQ vel_head + Privileged Critic."""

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

        self.percep_enc = nn.Sequential(
            nn.Linear(PERCEP_DIM, 128),
            nn.LayerNorm(128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
        )
        actor_in = 128 + 3 + 128 + MISSION_DIM  # 294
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
        # Initialize output layer small so initial policy starts cleanly near 2H standing pose!
        nn.init.orthogonal_(self.actor_mlp[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor_mlp[-1].bias)
        self.log_std = nn.Parameter(torch.full((N_DOF,), -1.1))

        critic_in = PROPRIO_FRAME_DIM + PERCEP_DIM + MISSION_DIM + PRIV_DIM  # 211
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
        self, proprio_hist: torch.Tensor, percep: torch.Tensor, mission: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_lat = self.proprio_enc(proprio_hist)
        vel_pred = self.vel_head(p_lat)
        e_lat = self.percep_enc(percep)
        mean = self.actor_mlp(torch.cat([p_lat, vel_pred.detach(), e_lat, mission], dim=-1))
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.2)).expand_as(mean)
        return mean, std, vel_pred

    def forward_critic(
        self, proprio_now: torch.Tensor, percep_clean: torch.Tensor, mission: torch.Tensor, priv: torch.Tensor
    ) -> torch.Tensor:
        return self.critic_mlp(torch.cat([proprio_now, percep_clean, mission, priv], dim=-1)).squeeze(-1)


class AMPTransitionDiscriminator(nn.Module):
    """LSGAN AMP Discriminator on 72-D `(s_t, s_{t+1})` transitions from our 752 native Kimodo-G1 clips."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(AMP_STATE_DIM * 2, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, trans: torch.Tensor) -> torch.Tensor:
        return self.net(trans).squeeze(-1)


class G1PlusCameraWBCEnv:
    """512-env GPU-vectorized 31-DOF Unitree G1+ Camera-Aware Cover-Bounding & Aiming Env in mujoco_warp."""

    def __init__(self, n_envs: int = 512, device: str = "cuda:0") -> None:
        self.n_envs = n_envs
        self.device = torch.device(device)
        self.model, self.joint_names, self.head_bid, self.rw_bid, self.lw_bid = build_g1_plus_warp_model()
        self.mw = mjw.put_model(self.model)
        if hasattr(self.mw.opt, "warn_overflow"):
            self.mw.opt.warn_overflow = 0
        self.dw = mjw.make_data(self.model, nworld=n_envs, nconmax=48, njmax=192)

        consts = json.loads(SONIC_CONSTS.read_text())
        pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        def_29 = np.asarray(consts["default_angles"], dtype=np.float32).copy()
        # Warm nominal arms to 2H Magnum ready stance so initial exploration is already holding the pistol in 2H!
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
            aid = -1
            for k in range(self.model.nu):
                if self.model.actuator_trnid[k, 0] == jid:
                    aid = k
                    break
            act_l.append(aid)
            lim_l.append(float(self.model.actuator_ctrlrange[aid, 1]) if aid >= 0 else 40.0)
        self.qadr = torch.tensor(qadr_l, device=self.device, dtype=torch.long)
        self.vadr = torch.tensor(vadr_l, device=self.device, dtype=torch.long)
        self.act_ids = torch.tensor(act_l, device=self.device, dtype=torch.long)
        self.torque_lim = torch.tensor(lim_l, device=self.device, dtype=torch.float32)

        # Load 752-clip Kimodo-G1 AMP dataset
        amp = np.load(AMP_DATA_PATH)
        self.amp_s_curr = torch.tensor(amp["s_curr"], device=self.device, dtype=torch.float32)
        self.amp_s_next = torch.tensor(amp["s_next"], device=self.device, dtype=torch.float32)
        self.amp_mean = torch.tensor(amp["mean"], device=self.device, dtype=torch.float32)
        self.amp_std = torch.tensor(amp["std"], device=self.device, dtype=torch.float32)

        self.qpos_t = wp.to_torch(self.dw.qpos)
        self.qvel_t = wp.to_torch(self.dw.qvel)
        self.ctrl_t = wp.to_torch(self.dw.ctrl)
        self.xpos_t = wp.to_torch(self.dw.xpos)  # (N, nbody, 3)
        self.xmat_t = wp.to_torch(self.dw.xmat)  # (N, nbody, 3, 3) or (N, nbody, 9)

        self.actor_proprio_hist = torch.zeros((n_envs, PROPRIO_HIST_LEN, PROPRIO_FRAME_DIM), device=self.device)
        self.prev_action = torch.zeros((n_envs, N_DOF), device=self.device)
        self.prev_amp_state = torch.zeros((n_envs, AMP_STATE_DIM), device=self.device)

        # 2 staggered cover walls + target post per env
        self.wall_boxes = torch.zeros((n_envs, 2, 5), device=self.device)
        self.active_wall = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.tgt_pos = torch.zeros((n_envs, 3), device=self.device)
        self.cover_reached = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
        self.cover_hold = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.cmd_engage = torch.zeros(n_envs, device=self.device, dtype=torch.float32)
        self.ep_step = torch.zeros(n_envs, device=self.device, dtype=torch.long)
        self.max_ep_steps = 400  # 8.0 s @ 50 Hz

        self.ray_angles = torch.tensor(RAY_ANGLES, device=self.device, dtype=torch.float32)
        self.hmap_gx = torch.tensor(HMAP_GX.reshape(-1), device=self.device, dtype=torch.float32)
        self.hmap_gy = torch.tensor(HMAP_GY.reshape(-1), device=self.device, dtype=torch.float32)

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

        # Reference State Initialization (RSI): spawn 60% of envs in mid-stride Kimodo-G1 moving poses
        # so the policy immediately experiences dynamic bipedal walking/jogging instead of standing still!
        rsi_mask = torch.rand(k, device=self.device) < 0.60
        if rsi_mask.any():
            rsi_ids = env_ids[rsi_mask]
            m = len(rsi_ids)
            ei = torch.randint(0, len(self.amp_s_curr), (m,), device=self.device)
            s_ref = self.amp_s_curr[ei]  # [pz(1), grav_b(3), linvel_b(3), q29(29)]
            self.qpos_t[rsi_ids, 2] = torch.clamp(s_ref[:, 0], 0.52, 0.84)
            self.qpos_t[rsi_ids[:, None], self.qadr[:29][None, :]] = s_ref[:, 7:36]
            self.qvel_t[rsi_ids, 0] = torch.clamp(s_ref[:, 4], 0.2, 1.6)
            self.qvel_t[rsi_ids, 1] = torch.clamp(s_ref[:, 5], -0.6, 0.6)

        # 2 staggered walls (mix of Tall 1.85m and Waist 0.95m)
        w0x = 1.75 + 0.65 * torch.rand(k, device=self.device)
        w0y = -0.55 + 1.10 * torch.rand(k, device=self.device)
        w0h = torch.where(torch.rand(k, device=self.device) < 0.45, torch.full((k,), 0.95, device=self.device), torch.full((k,), 1.85, device=self.device))
        w0hy = torch.full((k,), 0.75, device=self.device)

        w1x = w0x + 2.40 + 0.60 * torch.rand(k, device=self.device)
        w1y = -torch.sign(w0y + 1e-4) * (0.35 + 0.45 * torch.rand(k, device=self.device))
        w1h = torch.where(torch.rand(k, device=self.device) < 0.5, torch.full((k,), 0.95, device=self.device), torch.full((k,), 1.85, device=self.device))
        w1hy = torch.full((k,), 0.80, device=self.device)
        hx = torch.full((k,), 0.14, device=self.device)

        self.wall_boxes[env_ids, 0] = torch.stack([w0x, w0y, hx, w0hy, w0h], dim=-1)
        self.wall_boxes[env_ids, 1] = torch.stack([w1x, w1y, hx, w1hy, w1h], dim=-1)
        self.active_wall[env_ids] = 0

        # Downrange red target post (randomized lateral offset & height 0.95..1.35m so gimbaling head tracks both yaw & pitch!)
        self.tgt_pos[env_ids, 0] = w0x + 2.4 + 1.2 * torch.rand(k, device=self.device)
        self.tgt_pos[env_ids, 1] = -1.2 + 2.4 * torch.rand(k, device=self.device)
        self.tgt_pos[env_ids, 2] = 0.95 + 0.40 * torch.rand(k, device=self.device)

        self.cover_reached[env_ids] = False
        self.cover_hold[env_ids] = 0
        self.cmd_engage[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.prev_action[env_ids] = 0.0

        grav0 = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.actor_proprio_hist[env_ids] = 0.0
        self.actor_proprio_hist[env_ids, :, 3:6] = grav0[None, None, :]
        mjw.forward(self.mw, self.dw)
        self.prev_amp_state[env_ids] = self._get_amp_state()[env_ids]

    def _get_active_wall(self) -> torch.Tensor:
        return self.wall_boxes[torch.arange(self.n_envs, device=self.device), self.active_wall]

    def _get_nav_waypoint(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aw = self._get_active_wall()
        tgt_x = aw[:, 0] - aw[:, 2] - 0.65
        tgt_y = aw[:, 1]
        w0 = self.wall_boxes[:, 0]
        behind_w0 = (self.active_wall == 1) & (pos[:, 0] < w0[:, 0] + 0.30) & ((pos[:, 1] - w0[:, 1]).abs() < w0[:, 3] + 0.45)
        edge_s = torch.where(tgt_y >= w0[:, 1], torch.ones_like(tgt_y), -torch.ones_like(tgt_y))
        bx = w0[:, 0] + 0.10
        by = w0[:, 1] + edge_s * (w0[:, 3] + 0.60)
        return torch.where(behind_w0, bx, tgt_x), torch.where(behind_w0, by, tgt_y)

    def _compute_onboard_perception(
        self, pos: torch.Tensor, yaw: torch.Tensor, noisy: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 360° Livox Mid-360 LiDAR + 9x7 heightmap + Gimbaling `head_rgbd` Camera Target Visibility."""
        rx, ry = pos[:, 0:1], pos[:, 1:2]
        ang = yaw[:, None] + self.ray_angles[None, :]
        dx, dy = torch.cos(ang), torch.sin(ang)
        eps = 1e-6
        dx_s = torch.where(dx.abs() < eps, torch.full_like(dx, eps), dx)
        dy_s = torch.where(dy.abs() < eps, torch.full_like(dy, eps), dy)

        rays_knee = torch.full((self.n_envs, N_RAYS), MAX_RAY_M, device=self.device)
        rays_chest = torch.full((self.n_envs, N_RAYS), MAX_RAY_M, device=self.device)
        c_y, s_y = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        wx_g = rx + c_y * self.hmap_gx[None, :] - s_y * self.hmap_gy[None, :]
        wy_g = ry + s_y * self.hmap_gx[None, :] + c_y * self.hmap_gy[None, :]
        hmap = torch.zeros_like(wx_g)
        d_wall_min = torch.full((self.n_envs,), 99.0, device=self.device)

        # Gimbaling head_link pose in world frame -> exact D435i `head_rgbd` camera frame!
        p_head = self.xpos_t[:, self.head_bid]  # (N, 3)
        R_head = self.xmat_t[:, self.head_bid].reshape(self.n_envs, 3, 3)
        to_tgt_w = self.tgt_pos - p_head  # (N, 3)
        t_dist = torch.norm(to_tgt_w, dim=-1).clamp(min=1e-4)
        tdx, tdy, tdz = to_tgt_w[:, 0] / t_dist, to_tgt_w[:, 1] / t_dist, to_tgt_w[:, 2] / t_dist
        tdx_s = torch.where(tdx.abs() < eps, torch.full_like(tdx, eps), tdx)
        tdy_s = torch.where(tdy.abs() < eps, torch.full_like(tdy, eps), tdy)
        cam_occluded = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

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

            in_w = ((wx_g - cx).abs() <= hx) & ((wy_g - cy).abs() <= hy)
            hmap = torch.maximum(hmap, torch.where(in_w, fh / 2.0, torch.zeros_like(wx_g)))

            dx_b = torch.clamp((rx[:, 0] - cx[:, 0]).abs() - hx[:, 0], min=0.0)
            dy_b = torch.clamp((ry[:, 0] - cy[:, 0]).abs() - hy[:, 0], min=0.0)
            d_wall_min = torch.minimum(d_wall_min, torch.sqrt(dx_b * dx_b + dy_b * dy_b + 1e-8))

            # Exact 3D wall occlusion check along head_link -> target ray!
            htmin = torch.maximum(
                torch.minimum((cx[:, 0] - hx[:, 0] - p_head[:, 0]) / tdx_s, (cx[:, 0] + hx[:, 0] - p_head[:, 0]) / tdx_s),
                torch.minimum((cy[:, 0] - hy[:, 0] - p_head[:, 1]) / tdy_s, (cy[:, 0] + hy[:, 0] - p_head[:, 1]) / tdy_s),
            )
            htmax = torch.minimum(
                torch.maximum((cx[:, 0] - hx[:, 0] - p_head[:, 0]) / tdx_s, (cx[:, 0] + hx[:, 0] - p_head[:, 0]) / tdx_s),
                torch.maximum((cy[:, 0] - hy[:, 0] - p_head[:, 1]) / tdy_s, (cy[:, 0] + hy[:, 0] - p_head[:, 1]) / tdy_s),
            )
            ray_hits_xy = (htmax >= torch.clamp(htmin, min=0.0)) & (htmin > 0.0) & (htmin < t_dist)
            z_at_wall = p_head[:, 2] + tdz * torch.clamp(htmin, min=0.0)
            cam_occluded = cam_occluded | (ray_hits_xy & (z_at_wall < fh[:, 0]))

        # Project target into G1+ `head_link` camera frame (+X forward, +Y left, +Z up)
        p_cam = torch.bmm(R_head.transpose(1, 2), to_tgt_w.unsqueeze(-1)).squeeze(-1)  # (N, 3)
        az_cam = torch.atan2(-p_cam[:, 1], p_cam[:, 0].clamp(min=1e-4))  # +right, -left
        el_cam = torch.atan2(p_cam[:, 2], p_cam[:, 0].clamp(min=1e-4))   # +up, -down
        u_cam = az_cam / math.radians(43.5)   # [-1, +1] inside 87° horizontal FOV
        v_cam = -el_cam / math.radians(29.0)  # [-1, +1] inside 58° vertical FOV
        in_fov = (p_cam[:, 0] > 0.25) & (u_cam.abs() <= 1.0) & (v_cam.abs() <= 1.0)
        cam_vis = (in_fov & (~cam_occluded)).float()

        cam_feat = torch.stack([
            cam_vis,
            torch.where(cam_vis > 0.5, u_cam, torch.zeros_like(u_cam)),
            torch.where(cam_vis > 0.5, v_cam, torch.zeros_like(v_cam)),
            torch.where(cam_vis > 0.5, torch.clamp(t_dist / 6.0, 0.0, 1.0), torch.ones_like(t_dist)),
        ], dim=-1)

        percep_clean = torch.cat([rays_knee / MAX_RAY_M, rays_chest / MAX_RAY_M, hmap, cam_feat], dim=-1)
        if noisy:
            p_noisy = percep_clean.clone()
            p_noisy[:, :95] = torch.clamp(p_noisy[:, :95] + 0.008 * torch.randn_like(p_noisy[:, :95]), 0.0, 1.0)
            p_noisy[:, 96:99] = p_noisy[:, 96:99] + 0.015 * torch.randn_like(p_noisy[:, 96:99]) * cam_vis.unsqueeze(-1)
        else:
            p_noisy = percep_clean

        return percep_clean, p_noisy, d_wall_min, cam_vis, u_cam, v_cam

    def get_obs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = self.qpos_t[:, 0:3]
        R_b = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        yaw = torch.atan2(R_b[:, 1, 0], R_b[:, 0, 0])

        linvel_b = torch.bmm(R_b.transpose(1, 2), self.qvel_t[:, 0:3].unsqueeze(-1)).squeeze(-1)
        angvel_b = self.qvel_t[:, 3:6]
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3)
        grav_b = torch.bmm(R_b.transpose(1, 2), g_w.unsqueeze(-1)).squeeze(-1)
        q_rel = self.qpos_t[:, self.qadr] - self.default_q[None, :]
        dq = self.qvel_t[:, self.vadr]

        proprio_clean = torch.cat([angvel_b * 0.25, grav_b, q_rel, dq * 0.05], dim=-1)
        proprio_noisy = proprio_clean + 0.012 * torch.randn_like(proprio_clean)
        self.actor_proprio_hist = torch.roll(self.actor_proprio_hist, -1, dims=1)
        self.actor_proprio_hist[:, -1] = proprio_noisy

        percep_clean, percep_noisy, d_wall, cam_vis, _, _ = self._compute_onboard_perception(pos, yaw, noisy=True)

        nav_x, nav_y = self._get_nav_waypoint(pos)
        dx_t, dy_t = nav_x - pos[:, 0], nav_y - pos[:, 1]
        dist_t = torch.sqrt(dx_t * dx_t + dy_t * dy_t + 1e-6)
        ang_t = torch.atan2(dy_t, dx_t) - yaw
        nav_rel = torch.stack([torch.cos(ang_t), torch.sin(ang_t), torch.clamp(dist_t / 4.0, 0.0, 1.0)], dim=-1)
        mission = torch.cat([nav_rel, self.cmd_engage.unsqueeze(-1), self.prev_action], dim=-1)

        # Privileged Critic info (training only!)
        tgt_rel_b = torch.bmm(R_b.transpose(1, 2), (self.tgt_pos - pos).unsqueeze(-1)).squeeze(-1) / 5.0
        p_rw = self.xpos_t[:, self.rw_bid]
        R_rw = self.xmat_t[:, self.rw_bid].reshape(self.n_envs, 3, 3)
        muz_fwd = R_rw[:, :, 0]
        to_t = self.tgt_pos - p_rw
        to_t_n = to_t / torch.norm(to_t, dim=-1, keepdim=True).clamp(min=1e-5)
        aim_err = torch.acos(torch.clamp((muz_fwd * to_t_n).sum(dim=-1), -1.0, 1.0))

        priv = torch.cat([linvel_b, pos[:, 2:3], d_wall.unsqueeze(-1), tgt_rel_b, aim_err.unsqueeze(-1)], dim=-1)
        return (
            self.actor_proprio_hist.reshape(self.n_envs, -1),
            percep_noisy,
            mission,
            proprio_clean,
            percep_clean,
            priv,
        )

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Execute 1 unified 50 Hz 31-DOF control step (5 x 0.004s mujoco_warp substeps)."""
        action = torch.clamp(action, -2.5, 2.5)
        act_rate_pen = ((action - self.prev_action) ** 2).mean(dim=-1)
        self.prev_action = action.clone()
        target_q = self.default_q[None, :] + action * self.act_scale[None, :]

        prev_pos = self.qpos_t[:, 0:3].clone()
        s_prev = self.prev_amp_state.clone()

        for _ in range(5):
            qc = self.qpos_t[:, self.qadr]
            dqc = self.qvel_t[:, self.vadr]
            tau = torch.clamp(self.kp[None, :] * (target_q - qc) - self.kd[None, :] * dqc, -self.torque_lim[None, :], self.torque_lim[None, :])
            self.ctrl_t[:, self.act_ids] = tau
            mjw.step(self.mw, self.dw)

        self.ep_step += 1
        s_now = self._get_amp_state()
        self.prev_amp_state = s_now.clone()
        amp_trans = torch.cat([self.normalize_amp(s_prev), self.normalize_amp(s_now)], dim=-1)  # (N, 72)

        pos = self.qpos_t[:, 0:3]
        R_b = _quat_wxyz_to_rotmat(self.qpos_t[:, 3:7])
        yaw = torch.atan2(R_b[:, 1, 0], R_b[:, 0, 0])
        _, _, d_wall, cam_vis, u_cam, v_cam = self._compute_onboard_perception(pos, yaw, noisy=False)

        # 1. Cover-to-cover velocity-tracked bounding (matches mjlab_g1_perceptive_tasks!)
        aw = self._get_active_wall()
        nav_x, nav_y = self._get_nav_waypoint(pos)
        dx_w, dy_w = nav_x - pos[:, 0], nav_y - pos[:, 1]
        d_now = torch.sqrt(dx_w * dx_w + dy_w * dy_w + 1e-6)
        st_x, st_y = aw[:, 0] - aw[:, 2] - 0.65, aw[:, 1]
        d_st = torch.sqrt((pos[:, 0] - st_x) ** 2 + (pos[:, 1] - st_y) ** 2 + 1e-6)
        in_cover = (d_st < 0.85) & (d_wall >= 0.36)
        self.cover_reached = self.cover_reached | in_cover
        self.cover_hold = torch.where(self.cover_reached, self.cover_hold + 1, self.cover_hold)

        advance = (self.active_wall == 0) & (self.cover_hold >= 110)  # 2.2 s at Station 1 -> bound to Station 2!
        if advance.any():
            self.active_wall = torch.where(advance, torch.ones_like(self.active_wall), self.active_wall)
            self.cover_reached = torch.where(advance, torch.zeros_like(self.cover_reached), self.cover_reached)
            self.cover_hold = torch.where(advance, torch.zeros_like(self.cover_hold), self.cover_hold)
            self.tgt_pos[advance, 0] = self.wall_boxes[advance, 1, 0] + 2.5

        self.cmd_engage = torch.where(self.cover_reached & (self.cover_hold >= 40), torch.ones_like(self.cmd_engage), torch.zeros_like(self.cmd_engage))

        # Desired world XY velocity: 1.15 m/s toward local bypass/cover waypoint until cover reached, then 0 m/s
        des_spd = torch.where(~self.cover_reached, torch.clamp(d_now * 1.2, 0.55, 1.35), torch.zeros_like(d_now))
        v_des_x = (dx_w / d_now) * des_spd
        v_des_y = (dy_w / d_now) * des_spd
        v_err2 = (self.qvel_t[:, 0] - v_des_x) ** 2 + (self.qvel_t[:, 1] - v_des_y) ** 2
        r_vel_track = 3.50 * torch.exp(-1.8 * v_err2)
        # Strong forward progress + explicit anti-standing-still penalty when not yet in cover!
        v_proj = (self.qvel_t[:, 0] * dx_w + self.qvel_t[:, 1] * dy_w) / d_now
        r_prog = torch.where(~self.cover_reached, 2.20 * torch.clamp(v_proj, -0.5, 1.5), 0.60 * torch.exp(-2.0 * d_st))
        r_idle_pen = torch.where((~self.cover_reached) & (v_proj < 0.25), torch.full_like(d_now, -1.60), torch.zeros_like(d_now))
        r_adv = torch.where(advance, torch.full_like(d_now, 8.0), torch.zeros_like(d_now))

        # Keep torso/pelvis yaw smoothly facing downrange toward target while bounding
        tgt_yaw = torch.atan2(self.tgt_pos[:, 1] - pos[:, 1], self.tgt_pos[:, 0] - pos[:, 0])
        r_yaw = 0.45 * torch.cos(yaw - tgt_yaw)

        # 2. Active-Vision 2-DOF Gimbaling Head Reward (trains neck_yaw & neck_pitch directly!)
        #   - When target visible in head_rgbd: strong dead-center lock (u_cam -> 0, v_cam -> 0)
        #   - When target occluded/out-of-FOV: reward active head scanning (|dq_neck_yaw|) + pointing head toward open sightline!
        dq_neck_yaw = self.qvel_t[:, self.vadr[30]].abs()
        r_gaze_lock = cam_vis * (0.85 + 1.35 * torch.exp(-3.5 * (u_cam * u_cam + v_cam * v_cam)))
        r_gaze_scan = (1.0 - cam_vis) * (0.45 * torch.clamp(dq_neck_yaw, 0.0, 1.5))
        r_gaze = r_gaze_lock + r_gaze_scan

        # 3. Camera-Aware 2H Aiming (ONLY rewarded when target is actually visible in head_rgbd!)
        p_rw = self.xpos_t[:, self.rw_bid]
        p_lw = self.xpos_t[:, self.lw_bid]
        R_rw = self.xmat_t[:, self.rw_bid].reshape(self.n_envs, 3, 3)
        muz_fwd = R_rw[:, :, 0]
        to_t = self.tgt_pos - p_rw
        to_t_n = to_t / torch.norm(to_t, dim=-1, keepdim=True).clamp(min=1e-5)
        aim_err = torch.acos(torch.clamp((muz_fwd * to_t_n).sum(dim=-1), -1.0, 1.0))
        d_2h = torch.norm(p_lw - p_rw, dim=-1)
        r_2h = 0.45 * torch.exp(-12.0 * torch.clamp(d_2h - 0.16, min=0.0) ** 2)
        r_aim = cam_vis * (2.00 * torch.exp(-4.5 * aim_err * aim_err)) + r_2h

        # 4. Stronger upright torso posture (eliminates backward lean while striding!) + wall safety
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.n_envs, 3)
        grav_b = torch.bmm(R_b.transpose(1, 2), g_w.unsqueeze(-1)).squeeze(-1)
        r_upright = 1.15 * torch.exp(-8.0 * (grav_b[:, 0] ** 2 + grav_b[:, 1] ** 2))
        wall_hit = d_wall < 0.35
        fell = (pos[:, 2] < 0.34) | (pos[:, 2] > 1.35) | (grav_b[:, 2] > -0.45)
        r_wall = torch.where(wall_hit, torch.full_like(d_now, -3.5), torch.zeros_like(d_now))
        r_fall = torch.where(fell, torch.full_like(d_now, -8.0), torch.zeros_like(d_now))
        r_smooth = -0.10 * act_rate_pen

        task_rew = r_vel_track + r_prog + r_idle_pen + r_adv + r_yaw + r_gaze + r_aim + r_upright + r_wall + r_fall + r_smooth + 0.15
        done = fell | (self.ep_step >= self.max_ep_steps)

        ny_std_deg = float(math.degrees(self.qpos_t[:, self.qadr[30]].std().item()))
        info = {
            "cam_vis_pct": float(cam_vis.mean().item() * 100.0),
            "aim_err_deg": float(math.degrees(aim_err.mean().item())),
            "mean_x": float(pos[:, 0].mean().item()),
            "wall_hit_pct": float(wall_hit.float().mean().item() * 100.0),
            "fell_pct": float(fell.float().mean().item() * 100.0),
            "ny_std_deg": ny_std_deg,
        }
        if done.any():
            self.reset_envs(torch.nonzero(done, as_tuple=False).squeeze(-1))
        return task_rew, done.float(), amp_trans, info


def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_envs", type=int, default=512)
    parser.add_argument("--iters", type=int, default=350)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--out", type=str, default=str(CKPT_DIR / "g1_plus_camera_amp_wbc.pt"))
    args = parser.parse_args()

    t0 = time.time()
    env = G1PlusCameraWBCEnv(n_envs=args.n_envs, device="cuda:0")
    model = G1PlusCameraAMPActorCritic().to("cuda:0")
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cuda:0", weights_only=False)
        model.load_state_dict(ck["model"])
        with torch.no_grad():
            model.log_std[:15].clamp_(min=-0.95)
            model.log_std[29:31].clamp_(min=-0.65)  # encourage active 2-DOF neck exploration!
        print(f"[Option A] Resumed from {args.resume} (it={ck.get('iter')}, rew={ck.get('mean_rew'):.3f})")
    disc = AMPTransitionDiscriminator().to("cuda:0")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2e-4)

    N, H = args.n_envs, args.horizon
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_rew = -1e9
    n_expert = len(env.amp_s_curr)

    print(f"[Option A] Training Unified 31-DOF G1+ Camera-Aware AMP-WBC: n_envs={N}, iters={args.iters}, H={H}")
    for it in range(1, args.iters + 1):
        b_ph = torch.zeros((H, N, PROPRIO_HIST_DIM), device="cuda:0")
        b_pn = torch.zeros((H, N, PERCEP_DIM), device="cuda:0")
        b_ms = torch.zeros((H, N, MISSION_DIM), device="cuda:0")
        b_pc = torch.zeros((H, N, PROPRIO_FRAME_DIM), device="cuda:0")
        b_ec = torch.zeros((H, N, PERCEP_DIM), device="cuda:0")
        b_pr = torch.zeros((H, N, PRIV_DIM), device="cuda:0")
        b_act = torch.zeros((H, N, N_DOF), device="cuda:0")
        b_logp = torch.zeros((H, N), device="cuda:0")
        b_val = torch.zeros((H, N), device="cuda:0")
        b_rew = torch.zeros((H, N), device="cuda:0")
        b_done = torch.zeros((H, N), device="cuda:0")
        b_amp = torch.zeros((H, N, AMP_STATE_DIM * 2), device="cuda:0")

        stats = {"cam_vis_pct": 0.0, "aim_err_deg": 0.0, "mean_x": 0.0, "wall_hit_pct": 0.0, "fell_pct": 0.0, "ny_std_deg": 0.0}
        with torch.no_grad():
            for t in range(H):
                ph, pn, ms, pc, ec, pr = env.get_obs()
                mean, std, _ = model.forward_actor(ph, pn, ms)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = model.forward_critic(pc, ec, ms, pr)
                task_rew, done, amp_trans, info = env.step(act)

                # LSGAN AMP style reward from our 752 native Kimodo-G1 clips
                d_score = disc(amp_trans)
                amp_rew = torch.clamp(1.0 - 0.25 * (d_score - 1.0) ** 2, min=0.0)
                rew = task_rew + 1.1 * amp_rew

                b_ph[t], b_pn[t], b_ms[t] = ph, pn, ms
                b_pc[t], b_ec[t], b_pr[t] = pc, ec, pr
                b_act[t], b_logp[t], b_val[t] = act, logp, val
                b_rew[t], b_done[t], b_amp[t] = rew, done, amp_trans
                for k in stats:
                    stats[k] += info[k] / H

            _, _, ms_l, pc_l, ec_l, pr_l = env.get_obs()
            last_val = model.forward_critic(pc_l, ec_l, ms_l, pr_l)

        # Update LSGAN AMP Discriminator (with gradient penalty for stability)
        B = H * N
        f_amp = b_amp.reshape(B, -1)
        for _ in range(2):
            pi = torch.randint(0, B, (1024,), device="cuda:0")
            ei = torch.randint(0, n_expert, (1024,), device="cuda:0")
            exp_t = torch.cat([env.normalize_amp(env.amp_s_curr[ei]), env.normalize_amp(env.amp_s_next[ei])], dim=-1).requires_grad_(True)
            d_exp = disc(exp_t)
            d_pol = disc(f_amp[pi])
            grad_e = torch.autograd.grad(d_exp.sum(), exp_t, create_graph=True)[0]
            gp = 5.0 * (grad_e.pow(2).sum(dim=-1)).mean()
            d_loss = 0.5 * ((d_exp - 1.0).pow(2).mean() + (d_pol + 1.0).pow(2).mean()) + gp
            disc_opt.zero_grad()
            d_loss.backward()
            disc_opt.step()

        # GAE(0.99, 0.95)
        adv = torch.zeros_like(b_rew)
        gae = torch.zeros(N, device="cuda:0")
        for t in reversed(range(H)):
            nv = last_val if t == H - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.99 * nv * (1.0 - b_done[t]) - b_val[t]
            gae = delta + 0.99 * 0.95 * (1.0 - b_done[t]) * gae
            adv[t] = gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        f_ph, f_pn, f_ms = b_ph.reshape(B, -1), b_pn.reshape(B, -1), b_ms.reshape(B, -1)
        f_pc, f_ec, f_pr = b_pc.reshape(B, -1), b_ec.reshape(B, -1), b_pr.reshape(B, -1)
        f_act, f_logp, f_adv, f_ret = b_act.reshape(B, N_DOF), b_logp.reshape(B), adv.reshape(B), ret.reshape(B)

        vel_mse = 0.0
        for _ in range(4):
            perm = torch.randperm(B, device="cuda:0")
            for s in range(0, B, 2048):
                idx = perm[s : s + 2048]
                mean, std, vel_pred = model.forward_actor(f_ph[idx], f_pn[idx], f_ms[idx])
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(f_act[idx]).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()
                ratio = torch.exp(torch.clamp(new_logp - f_logp[idx], -10.0, 10.0))
                pi_loss = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]).mean()
                v_loss = F.mse_loss(model.forward_critic(f_pc[idx], f_ec[idx], f_ms[idx], f_pr[idx]), f_ret[idx])
                vel_loss = F.mse_loss(vel_pred, f_pr[idx, 0:3])
                vel_mse = float(vel_loss.item())

                loss = pi_loss + 0.5 * v_loss + 0.5 * vel_loss - 0.002 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        mean_rew = float(b_rew.mean().item())
        if it == 35:
            best_rew = -1e9  # ignore early untrained-discriminator AMP reward spike
        if (it >= 35 and mean_rew > best_rew) or it == args.iters:
            best_rew = max(best_rew, mean_rew)
            torch.save(
                {"model": model.state_dict(), "joint_names": env.joint_names, "default_q": env.default_q.cpu().numpy(), "iter": it, "mean_rew": mean_rew},
                out_path,
            )

        if it == 1 or it % 50 == 0 or it == args.iters:
            print(
                f"it {it:4d}/{args.iters} | rew={mean_rew:6.3f} (best={best_rew:6.3f}) "
                f"| cam_vis={stats['cam_vis_pct']:4.1f}% ny_std={stats['ny_std_deg']:4.1f}deg aim={stats['aim_err_deg']:4.1f}deg "
                f"| x={stats['mean_x']:4.2f}m wall={stats['wall_hit_pct']:4.1f}% fell={stats['fell_pct']:4.2f}% "
                f"| vel_mse={vel_mse:.4f} | {time.time() - t0:.0f}s",
                flush=True,
            )

    print(f"DONE Option A -> {out_path} (best_rew={best_rew:.3f}, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    train()
