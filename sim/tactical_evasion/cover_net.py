"""Cross-Attention Spatial Cover-Value & Multi-Threat CBF-Feasibility Network.

Given:
  - heightmap: (B, 3, H, W) ego-centric terrain grid (H=W=21, 0.25 m/cell -> 5 m x 5 m):
      ch0 = terrain height z(u, v) in meters (clipped [0, 2.0])
      ch1 = walkable mask (1 where z < 0.15 m, 0 on obstacles)
      ch2 = goal-alignment potential (cos similarity / distance reduction toward goal)
  - threats: (B, K, 8) up to K=8 incoming/recent Nerf Mega darts in robot heading frame:
      [px, py, pz, vx, vy, vz, ttc_norm, active_flag]
  - robot_state: (B, 5):
      [vx_b, vy_b, goal_dir_x, goal_dir_y, threat_count_norm]

Predicts (at 50 Hz, < 0.5 ms):
  - cover_map: (B, H, W) in [0, 1] -- spatial cover utility (ray-occlusion x reachability x goal progress)
  - stance_map: (B, H, W) in [0, 1] -- probability that CROUCHING (0.70 m) is required vs STANDING (1.25 m)
  - cbf_feasibility: (B,) in [0, 1] -- multi-threat Link-CBF feasibility margin mu
  - mode_logits: (B, 3) -- [ADVANCE, EVADE, TAKE_COVER]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID_SIZE = 21
GRID_RES_M = 0.25  # 21 cells * 0.25 m = 5.0 m span (-2.5 m .. +2.5 m)
MAX_THREATS = 8

MODE_ADVANCE = 0
MODE_EVADE = 1
MODE_TAKE_COVER = 2
MODE_NAMES = ("ADVANCE", "EVADE", "TAKE_COVER")


@dataclass
class CoverInferenceOutput:
    mode: int
    mode_probs: tuple[float, float, float]
    cbf_feasibility: float
    cover_map: torch.Tensor        # (21, 21) in [0, 1]
    stance_crouch: bool            # True -> crouch behind half-cover, False -> stand behind full cover
    cover_waypoint_ego: tuple[float, float]  # (dx, dy) in robot heading frame (m)
    cover_score: float


class CoverInferenceNet(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model

        # Ego-centric heightmap spatial encoder (preserves 21x21 spatial resolution)
        self.map_enc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )

        # Learned 2D spatial positional encoding for 21x21 grid
        self.pos_emb = nn.Parameter(torch.randn(1, GRID_SIZE * GRID_SIZE, d_model) * 0.02)

        # Threat-set encoder (permutation-invariant per-projectile tokens + global robot token)
        self.threat_enc = nn.Sequential(
            nn.Linear(8, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.robot_enc = nn.Sequential(
            nn.Linear(5, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Cross-attention: spatial grid cells attend to incoming threat set + robot context
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        # Spatial decoder for cover utility map + crouch-stance map
        self.spatial_dec = nn.Sequential(
            nn.Conv2d(d_model, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 2, kernel_size=1),
        )

        # Global head for CBF feasibility margin mu and tactical mode logits
        self.global_head = nn.Sequential(
            nn.Linear(d_model * 3, 64),
            nn.SiLU(),
            nn.Linear(64, 4),  # [cbf_feas_logit, mode_advance, mode_evade, mode_take_cover]
        )

    def forward(
        self,
        heightmap: torch.Tensor,   # (B, 3, 21, 21)
        threats: torch.Tensor,     # (B, K, 8)
        robot_state: torch.Tensor, # (B, 5)
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = heightmap.shape
        feat_map = self.map_enc(heightmap)  # (B, D, H, W)
        grid_tok = feat_map.flatten(2).transpose(1, 2) + self.pos_emb  # (B, H*W, D)

        t_tok = self.threat_enc(threats)  # (B, K, D)
        r_tok = self.robot_enc(robot_state).unsqueeze(1)  # (B, 1, D)
        kv = torch.cat([r_tok, t_tok], dim=1)  # (B, 1+K, D)

        # Mask inactive threat slots (ch 7 < 0.5); robot token (index 0) is always active
        inactive = threats[..., 7] < 0.5  # (B, K)
        key_pad_mask = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=threats.device), inactive], dim=1)

        attn_out, _ = self.cross_attn(grid_tok, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        grid_tok = self.norm1(grid_tok + attn_out)
        grid_tok = self.norm2(grid_tok + self.ffn(grid_tok))

        fused_map = grid_tok.transpose(1, 2).reshape(B, self.d_model, H, W)
        spatial_logits = self.spatial_dec(fused_map)  # (B, 2, H, W)
        cover_logits = spatial_logits[:, 0]
        stance_logits = spatial_logits[:, 1]

        # Global pooling: max-cover spatial token + mean threat token + robot token
        map_max = fused_map.amax(dim=(2, 3))  # (B, D)
        active_w = (~inactive).float().unsqueeze(-1)  # (B, K, 1)
        t_mean = (t_tok * active_w).sum(dim=1) / active_w.sum(dim=1).clamp(min=1.0)
        g_in = torch.cat([map_max, t_mean, r_tok.squeeze(1)], dim=-1)
        g_out = self.global_head(g_in)

        return {
            "cover_logits": cover_logits,
            "cover_map": torch.sigmoid(cover_logits),
            "stance_logits": stance_logits,
            "stance_map": torch.sigmoid(stance_logits),
            "cbf_feas_logit": g_out[:, 0],
            "cbf_feasibility": torch.sigmoid(g_out[:, 0]),
            "mode_logits": g_out[:, 1:4],
        }

    @torch.no_grad()
    def infer_single(
        self,
        heightmap: torch.Tensor,
        threats: torch.Tensor,
        robot_state: torch.Tensor,
    ) -> CoverInferenceOutput:
        out = self.forward(heightmap.unsqueeze(0), threats.unsqueeze(0), robot_state.unsqueeze(0))
        cmap = out["cover_map"][0]
        smap = out["stance_map"][0]
        walkable = heightmap[1] > 0.5
        masked = torch.where(walkable, cmap, torch.full_like(cmap, -1.0))
        flat_idx = int(masked.argmax().item())
        iy, ix = divmod(flat_idx, GRID_SIZE)
        # Grid coordinates: ix -> ego +X (forward), iy -> ego +Y (left)
        half = (GRID_SIZE - 1) * 0.5
        dx = (ix - half) * GRID_RES_M
        dy = (iy - half) * GRID_RES_M
        probs = F.softmax(out["mode_logits"][0], dim=-1)
        mode = int(probs.argmax().item())
        return CoverInferenceOutput(
            mode=mode,
            mode_probs=(float(probs[0]), float(probs[1]), float(probs[2])),
            cbf_feasibility=float(out["cbf_feasibility"][0].item()),
            cover_map=cmap.cpu(),
            stance_crouch=bool(smap[iy, ix].item() > 0.5),
            cover_waypoint_ego=(float(dx), float(dy)),
            cover_score=float(cmap[iy, ix].item()),
        )
