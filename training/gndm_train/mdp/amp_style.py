"""AMP-style motion prior as a self-contained mjlab reward term (no change to RSL-RL).

A small discriminator D(s, s') is trained online, inside this reward term, to tell consecutive policy states from
consecutive states of retargeted human motion capture (LAFAN1 -> G1, datasets/lafan1_g1). The policy is rewarded
with the LSGAN-AMP style reward  r = max(0, 1 - 0.25 (D(s, s') - 1)^2).

State features (body frame, so they are heading-invariant):
  selected joint positions, selected joint velocities, projected gravity (3), root linear velocity (3),
  root angular velocity (3).
Arms are excluded by default (the slung-rifle / manipulation-ready arm behaviour is shaped by other terms) and pelvis
height is excluded (crouch / stance commands would fight an upright-only prior).

Rollouts run under torch.inference_mode(); the discriminator update re-enables autograd on cloned tensors.
"""

from __future__ import annotations

import glob
import math
import os
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

# Column order of the LAFAN1 G1 CSVs after the 7 root columns (xyz, quat xyzw)
CSV_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
LEG_WAIST = CSV_JOINTS[:15]
DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets", "lafan1_g1")
VEL_SCALE = 0.1


# ---------------------------------------------------------------------------------------------------------------------
# Expert data
# ---------------------------------------------------------------------------------------------------------------------
def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation vectors of a batch of rotation matrices."""
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    ang = np.arccos(cos)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = np.sin(ang)
    k = np.where(s > 1e-6, ang / (2.0 * np.maximum(s, 1e-9)), 0.5)
    return v * k[:, None]


def load_expert_pairs(clip_globs: tuple[str, ...], joint_names: tuple[str, ...], dt: float,
                      dataset_dir: str = DEFAULT_DATASET, src_fps: float = 30.0) -> np.ndarray:
    """(N, 2F) array of consecutive expert feature pairs, resampled to the env step `dt`."""
    cols = [CSV_JOINTS.index(j) for j in joint_names]
    files = sorted({f for g in clip_globs for f in glob.glob(os.path.join(dataset_dir, g))})
    if not files:
        raise FileNotFoundError(f"no motion clips for {clip_globs} in {dataset_dir}")
    pairs = []
    for f in files:
        a = np.loadtxt(f, delimiter=",", dtype=np.float64)
        t_src = np.arange(a.shape[0]) / src_fps
        t = np.arange(0.0, t_src[-1], dt)
        if len(t) < 3:
            continue
        lin = np.stack([np.interp(t, t_src, a[:, c]) for c in range(a.shape[1])], axis=1)  # quats nlerp'd below
        R = _quat_xyzw_to_mat(lin[:, 3:7])
        q = lin[:, 7:][:, cols]
        qd = np.gradient(q, dt, axis=0)
        grav = np.einsum("nji,j->ni", R, np.array([0.0, 0.0, -1.0]))
        v_w = np.gradient(lin[:, 0:3], dt, axis=0)
        v_b = np.einsum("nji,nj->ni", R, v_w)
        dR = np.einsum("nji,njk->nik", R[:-1], R[1:])          # R_t^T R_{t+1}
        w_b = np.concatenate([_log_so3(dR) / dt, np.zeros((1, 3))], axis=0)
        w_b[-1] = w_b[-2]
        feat = np.concatenate([q, qd * VEL_SCALE, grav, v_b, w_b * VEL_SCALE * 2.5], axis=1)
        pairs.append(np.concatenate([feat[:-1], feat[1:]], axis=1))
    return np.concatenate(pairs, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Reward term
# ---------------------------------------------------------------------------------------------------------------------
class amp_style:  # noqa: N801  (mjlab class-term naming)
    """Class-based reward term. params: clips (globs), joints, buffer_size, batch, update_every, lr, gp_weight."""

    def __init__(self, cfg: "RewardTermCfg", env: "ManagerBasedRlEnv"):
        p = cfg.params
        self.env = env
        self.device = env.device
        self.robot = env.scene[p.get("asset_cfg", SceneEntityCfg("robot")).name]
        joints = tuple(p.get("joints", LEG_WAIST))
        names = list(self.robot.joint_names)
        self.jidx = torch.tensor([names.index(j) for j in joints], device=self.device, dtype=torch.long)
        expert = load_expert_pairs(tuple(p.get("clips", ("walk*.csv", "run*.csv", "sprint*.csv"))), joints,
                                   env.step_dt, p.get("dataset_dir", DEFAULT_DATASET))
        self.expert = torch.from_numpy(expert).to(self.device)
        self.mean = self.expert.mean(dim=0)
        self.std = self.expert.std(dim=0).clamp_min(1e-2)
        d_in = self.expert.shape[1]
        h = int(p.get("hidden", 256))
        with torch.inference_mode(False):
            self.disc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1)).to(self.device)
            self.opt = torch.optim.Adam(self.disc.parameters(), lr=float(p.get("lr", 1e-4)))
        n = env.num_envs
        self.buf = torch.zeros(int(p.get("buffer_size", 200_000)), d_in, device=self.device)
        self.buf_n = 0
        self.buf_i = 0
        self.batch = int(p.get("batch", 4096))
        self.update_every = int(p.get("update_every", 2))
        self.gp_w = float(p.get("gp_weight", 5.0))
        self.calls = 0
        self.prev = torch.zeros(n, d_in // 2, device=self.device)
        self.valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        print(f"[amp_style] {len(self.expert)} expert pairs, feature dim {d_in // 2}, joints {len(joints)}")

    # -- features -------------------------------------------------------------------------------------------------
    def _features(self) -> torch.Tensor:
        d = self.robot.data
        q = d.joint_pos[:, self.jidx]
        qd = d.joint_vel[:, self.jidx] * VEL_SCALE
        return torch.cat([q, qd, d.projected_gravity_b, d.root_link_lin_vel_b,
                          d.root_link_ang_vel_b * VEL_SCALE * 2.5], dim=1)

    def _d(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.disc((pairs - self.mean) / self.std).squeeze(-1)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.valid[env_ids] = False

    # -- discriminator update -------------------------------------------------------------------------------------
    def _update(self) -> None:
        if self.buf_n < self.batch:
            return
        with torch.inference_mode(False), torch.enable_grad():
            pi = self.buf[torch.randint(0, self.buf_n, (self.batch,), device=self.device)].clone()
            ex = self.expert[torch.randint(0, len(self.expert), (self.batch,), device=self.device)].clone()
            ex.requires_grad_(True)
            d_ex = self._d(ex)
            d_pi = self._d(pi)
            loss = 0.5 * ((d_ex - 1.0) ** 2).mean() + 0.5 * ((d_pi + 1.0) ** 2).mean()
            g = torch.autograd.grad(d_ex.sum(), ex, create_graph=True)[0]
            loss = loss + self.gp_w * (g.pow(2).sum(dim=1)).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()

    def __call__(self, env: "ManagerBasedRlEnv", **kwargs) -> torch.Tensor:
        cur = self._features().detach().clone()
        pair = torch.cat([self.prev, cur], dim=1)
        ok = self.valid.clone()
        # store valid policy pairs
        if ok.any():
            new = pair[ok]
            k = min(len(new), len(self.buf))
            new = new[:k]
            idx = (torch.arange(k, device=self.device) + self.buf_i) % len(self.buf)
            self.buf[idx] = new
            self.buf_i = int((self.buf_i + k) % len(self.buf))
            self.buf_n = min(self.buf_n + k, len(self.buf))
        self.calls += 1
        if self.calls % self.update_every == 0:
            self._update()
        with torch.no_grad():
            d = self._d(pair)
            r = torch.clamp(1.0 - 0.25 * (d - 1.0) ** 2, min=0.0)
        r = torch.where(ok, r, torch.zeros_like(r))
        self.prev = cur
        self.valid[:] = True
        return r
