"""BlasterAwarenessNet: Ego-Centric Whole-Body Blaster Awareness & Wall-Compression Policy.

Predicts at 50 Hz (zero FCS, pure natural whole-body coordination):
  - 4-way weapon retention / stance mode:
      0 = EXTENDED_2H     (clear LOS & open space -> braced 2H thumbs-forward grip, tight recoil)
      1 = COMPRESSED_CQB  (wall/bunker < 0.78 m ahead -> pulls Magnum tight to chest so barrel clears wall)
      2 = ONE_HAND_SPRINT (sprinting / duck-jogging / wide turn -> 1H retention, free left arm for balance)
      3 = PEEK_OVER_COVER (behind 0.95 m waist-high box -> raises muzzle cleanly over cover lip)
  - 17-DOF upper-body joint targets (MuJoCo order: waist 3 + left arm 7 + right arm 7)
    for direct injection into GR00T SONIC's native 17-DOF upper-body encoder override.
  - `want_2h_brace` probability (gates proximity-checked `data.eq_active[left_hand_brace]`).
  - `fire_prob` probability (natural sight-picture & muzzle-clearance trigger gate).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn as nn

N_HORIZ_RAYS = 16
HORIZ_ANGLES = np.linspace(-math.radians(110.0), math.radians(110.0), N_HORIZ_RAYS, dtype=np.float32)
MAX_RAY_M = 2.5

MODE_EXTENDED_2H = 0
MODE_COMPRESSED_CQB = 1
MODE_ONE_HAND_SPRINT = 2
MODE_PEEK_OVER_COVER = 3
WEAPON_MODE_NAMES = ("EXTENDED_2H", "COMPRESSED_CQB", "ONE_HAND_SPRINT", "PEEK_OVER_COVER")

# Exact 17 upper-body joint indices in MuJoCo order (waist 3 + L-arm 7 + R-arm 7)
# and their corresponding slots in GR00T SONIC's 29-DOF IsaacLab encoder vector.
UPPER_MJ_IDX = np.array([12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)
UPPER_MJ_IN_IL = np.array([2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28], dtype=np.int64)

# Verified 2H thumbs-forward isosceles pose from halo_ce_magnum_2h_pose.yaml (MuJoCo 17-DOF order)
POSE_2H_BASE = np.array([
    0.00, 0.00, 0.03,                                     # waist yaw, roll, pitch
    -1.2628, -0.1982, 0.0204, 1.4242, -0.3073, -0.4771, 0.3796,  # left arm (support grip)
    -1.1200, -0.1400, 0.2800, 0.9600,  0.1400,  0.0200, -0.2400, # right arm (Magnum primary)
], dtype=np.float32)

# High-compressed CQB chest-tuck retention pose (muzzle tucked ~35 cm tight to sternum to clear bunker walls!)
POSE_COMPRESSED_BASE = np.array([
    0.00, 0.00, 0.05,
    -0.18,  0.22,  0.48, 2.05, -0.20, -0.15, 0.25,
    -0.12, -0.26,  0.82, 2.02,  0.28, -0.15, -0.45,
], dtype=np.float32)

# 1-Handed sprint / duck-jog retention (right hand keeps Magnum forward-ready, left arm free for balance)
POSE_1H_SPRINT_BASE = np.array([
    0.00, 0.00, 0.05,
    0.25,  0.22, -0.08, 0.82,  0.00,  0.00,  0.00,
    -0.88, -0.16, 0.20, 1.12,  0.10,  0.02, -0.18,
], dtype=np.float32)

# Peek-over-cover pose (shoulders raised to clear 0.95 m brown box lip while torso stays crouched)
POSE_PEEK_BASE = np.array([
    0.00, 0.00, -0.08,
    -1.52, -0.16, 0.05, 1.18, -0.26, -0.38, 0.32,
    -1.42, -0.12, 0.26, 0.78,  0.14,  0.06, -0.22,
], dtype=np.float32)


def raycast_box_2d(origin: np.ndarray, direction: np.ndarray, z_ray: float, bunkers: list[tuple],
                   max_dist: float = MAX_RAY_M) -> float:
    """Fast analytic ray-AABB distance at height z_ray against arena bunkers and sidelines."""
    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = float(direction[0]), float(direction[1])
    best = max_dist

    # Arena sidelines at y = +-4.45 m, x = -1.6 m, x = 18.6 m
    if z_ray <= 0.72:
        if abs(dy) > 1e-6:
            for wy in (-4.33, 4.33):
                t = (wy - oy) / dy
                if 0.0 < t < best:
                    best = t
        if abs(dx) > 1e-6:
            for wx in (-1.48, 18.48):
                t = (wx - ox) / dx
                if 0.0 < t < best:
                    best = t

    for _, cx, cy, hx, hy, hz, _, _ in bunkers:
        if z_ray > 2.0 * hz:
            continue
        tmin, tmax = 0.0, best
        hit = True
        for o, d, bmin, bmax in ((ox, dx, cx - hx, cx + hx), (oy, dy, cy - hy, cy + hy)):
            if abs(d) < 1e-8:
                if o < bmin or o > bmax:
                    hit = False
                    break
            else:
                t1 = (bmin - o) / d
                t2 = (bmax - o) / d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 < tmin < best:
            best = tmin
    return float(best)


def sense_clearance_rays(robot_pos: np.ndarray, robot_yaw: float, bunkers: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Cast 16 horizontal rays at chest height + 3 vertical clearance rays directly ahead."""
    z_chest = max(0.55, float(robot_pos[2]) + 0.28)
    horiz = np.empty(N_HORIZ_RAYS, dtype=np.float32)
    for i, a in enumerate(HORIZ_ANGLES):
        ang = robot_yaw + float(a)
        d = raycast_box_2d(robot_pos[:2], np.array([math.cos(ang), math.sin(ang)]), z_chest, bunkers)
        horiz[i] = d / MAX_RAY_M

    fwd = np.array([math.cos(robot_yaw), math.sin(robot_yaw)], dtype=np.float64)
    vert = np.array([
        raycast_box_2d(robot_pos[:2], fwd, 0.68, bunkers) / MAX_RAY_M,
        raycast_box_2d(robot_pos[:2], fwd, 1.05, bunkers) / MAX_RAY_M,
        raycast_box_2d(robot_pos[:2], fwd, 1.38, bunkers) / MAX_RAY_M,
    ], dtype=np.float32)
    return horiz, vert


@dataclass
class BlasterAwarenessOutput:
    mode: int
    mode_name: str
    upper_q: np.ndarray       # (17,) MuJoCo upper-body joint targets
    want_2h_brace: float      # [0, 1]
    fire_prob: float          # [0, 1]


class BlasterAwarenessNet(nn.Module):
    """Compact 50 Hz neural network for wall-aware bimanual blaster handling (no FCS)."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.ray_conv = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),  # 32 * 8 = 256
            nn.Linear(256, 64),
            nn.SiLU(),
        )
        # 64 (rays) + 3 (vert) + 5 (target bearing + LOS) + 4 (robot state) = 76
        self.trunk = nn.Sequential(
            nn.Linear(76, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.mode_head = nn.Linear(d_model, 4)
        self.q_head = nn.Linear(d_model, 17)
        self.brace_head = nn.Linear(d_model, 1)
        self.fire_head = nn.Linear(d_model, 1)

    def forward(
        self,
        horiz_rays: torch.Tensor,   # (B, 16)
        vert_rays: torch.Tensor,    # (B, 3)
        target_feat: torch.Tensor,  # (B, 5): [sin_az, cos_az, el, dist_norm, has_los]
        robot_feat: torch.Tensor,   # (B, 4): [vx_n, vy_n, pelvis_z, is_ducking]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rf = self.ray_conv(horiz_rays.unsqueeze(1))
        h = self.trunk(torch.cat([rf, vert_rays, target_feat, robot_feat], dim=-1))
        return (
            self.mode_head(h),
            self.q_head(h),
            self.brace_head(h).squeeze(-1),
            self.fire_head(h).squeeze(-1),
        )

    @torch.no_grad()
    def infer_single(
        self,
        horiz_rays: np.ndarray,
        vert_rays: np.ndarray,
        target_feat: np.ndarray,
        robot_feat: np.ndarray,
    ) -> BlasterAwarenessOutput:
        dev = next(self.parameters()).device
        m_log, q_pred, b_log, f_log = self.forward(
            torch.from_numpy(horiz_rays).float().unsqueeze(0).to(dev),
            torch.from_numpy(vert_rays).float().unsqueeze(0).to(dev),
            torch.from_numpy(target_feat).float().unsqueeze(0).to(dev),
            torch.from_numpy(robot_feat).float().unsqueeze(0).to(dev),
        )
        mode = int(m_log.argmax(dim=-1).item())
        return BlasterAwarenessOutput(
            mode=mode,
            mode_name=WEAPON_MODE_NAMES[mode],
            upper_q=q_pred[0].cpu().numpy().astype(np.float32),
            want_2h_brace=float(torch.sigmoid(b_log[0]).item()),
            fire_prob=float(torch.sigmoid(f_log[0]).item()),
        )
