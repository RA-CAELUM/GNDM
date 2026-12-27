#!/usr/bin/env python3
"""Train CoverInferenceNet (Layer 1) on the RTX 5070 using exact vectorized
3D ray-occlusion + multi-threat Link-CBF half-space feasibility ground truth.

Zero cheat forces; pure supervised spatial value + feasibility estimation.
Runs in ~2-3 minutes on RTX 5070 and saves `sim/tactical_evasion/checkpoints/cover_net_v1.pt`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from sim.tactical_evasion.cover_net import (
    CoverInferenceNet,
    GRID_RES_M,
    GRID_SIZE,
    MAX_THREATS,
    MODE_ADVANCE,
    MODE_EVADE,
    MODE_TAKE_COVER,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints"

# Precompute 21x21 ego-centric grid coordinates (dx forward, dy left)
_HALF = (GRID_SIZE - 1) * 0.5
_COORDS = (torch.arange(GRID_SIZE, dtype=torch.float32) - _HALF) * GRID_RES_M
# grid_y: (21, 21) row index -> dy, grid_x: (21, 21) col index -> dx
GRID_DY, GRID_DX = torch.meshgrid(_COORDS, _COORDS, indexing="ij")
GRID_DIST = torch.sqrt(GRID_DX**2 + GRID_DY**2)

# 24 candidate evasion velocities (8 directions x 3 speeds: 0.7, 1.4, 2.2 m/s) for exact CBF feasibility check
_ANGLES = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
_CAND_V = torch.cat([
    torch.zeros(1, 2),
    torch.stack([torch.cos(_ANGLES) * 0.8, torch.sin(_ANGLES) * 0.8], dim=-1),
    torch.stack([torch.cos(_ANGLES) * 1.5, torch.sin(_ANGLES) * 1.5], dim=-1),
    torch.stack([torch.cos(_ANGLES) * 2.2, torch.sin(_ANGLES) * 2.2], dim=-1),
], dim=0)  # (49, 2)


def generate_batch(batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Generate a batch of randomized 3D cover layouts + multi-dart Nerf Mega bursts
    with exact ray-occlusion cover value maps and multi-threat CBF feasibility labels."""
    B = batch_size
    H = W = GRID_SIZE
    dx = GRID_DX.to(device)      # (H, W)
    dy = GRID_DY.to(device)      # (H, W)
    gdist = GRID_DIST.to(device) # (H, W)
    cand_v = _CAND_V.to(device)  # (49, 2)

    # 1. Procedural terrain heightmap: 2-5 random obstacles (full walls, half-barriers, pillars, boxes)
    z_map = torch.zeros((B, H, W), device=device)
    n_obs = 5
    for _ in range(n_obs):
        active_o = (torch.rand(B, device=device) < 0.78).float().view(B, 1, 1)
        cx = torch.empty(B, 1, 1, device=device).uniform_(-2.0, 2.2)
        cy = torch.empty(B, 1, 1, device=device).uniform_(-2.2, 2.2)
        # Keep robot spawn cell (0,0) clear (radius >= 0.45 m)
        near0 = (cx**2 + cy**2) < 0.55**2
        cx = torch.where(near0, cx + torch.sign(cx + 1e-4) * 0.75, cx)

        # Mix of thin walls, half barriers, pillars, boxes
        kind = torch.randint(0, 4, (B, 1, 1), device=device)
        hx = torch.where(kind == 0, torch.empty(B, 1, 1, device=device).uniform_(0.15, 0.25),
             torch.where(kind == 1, torch.empty(B, 1, 1, device=device).uniform_(0.18, 0.28),
             torch.where(kind == 2, torch.empty(B, 1, 1, device=device).uniform_(0.25, 0.45),
                                    torch.empty(B, 1, 1, device=device).uniform_(0.50, 0.85))))
        hy = torch.where(kind == 0, torch.empty(B, 1, 1, device=device).uniform_(0.70, 1.35),
             torch.where(kind == 1, torch.empty(B, 1, 1, device=device).uniform_(0.65, 1.25),
             torch.where(kind == 2, torch.empty(B, 1, 1, device=device).uniform_(0.25, 0.45),
                                    torch.empty(B, 1, 1, device=device).uniform_(0.55, 1.00))))
        hz = torch.where(kind == 0, torch.empty(B, 1, 1, device=device).uniform_(1.45, 1.85),  # full wall
             torch.where(kind == 1, torch.empty(B, 1, 1, device=device).uniform_(0.80, 0.98),  # half crouch cover
             torch.where(kind == 2, torch.empty(B, 1, 1, device=device).uniform_(1.50, 1.90),  # pillar
                                    torch.empty(B, 1, 1, device=device).uniform_(0.45, 0.80)))) # parkour box

        # Random 0 or 90 deg rotation
        rot90 = (torch.rand(B, 1, 1, device=device) < 0.35)
        hx_r = torch.where(rot90, hy, hx)
        hy_r = torch.where(rot90, hx, hy)

        in_box = ((dx.unsqueeze(0) - cx).abs() <= hx_r) & ((dy.unsqueeze(0) - cy).abs() <= hy_r)
        # Never block center cell (10, 10)
        in_box[:, H // 2, W // 2] = False
        z_map = torch.maximum(z_map, in_box.float() * hz * active_o)

    walkable = (z_map < 0.15).float()

    # 2. Goal direction & robot velocity
    goal_ang = torch.empty(B, device=device).uniform_(-math.pi * 0.65, math.pi * 0.65)
    gdir_x = torch.cos(goal_ang)
    gdir_y = torch.sin(goal_ang)
    # Goal alignment map: normalized projection of cell vector onto goal_dir
    goal_pot = (dx.unsqueeze(0) * gdir_x.view(B, 1, 1) + dy.unsqueeze(0) * gdir_y.view(B, 1, 1)) / 2.5
    goal_pot = goal_pot.clamp(-1.0, 1.0)

    vx_b = torch.empty(B, device=device).uniform_(-0.6, 1.8)
    vy_b = torch.empty(B, device=device).uniform_(-0.8, 0.8)

    # 3. Multi-projectile threat set (0 darts -> ADVANCE, 1 dart -> EVADE/COVER, 2..6 darts -> saturated)
    # Draw scenario mix: 20% 0 darts, 35% 1 dart, 45% 2..6 dart burst
    u_scen = torch.rand(B, device=device)
    n_threats = torch.where(
        u_scen < 0.20,
        torch.zeros(B, dtype=torch.long, device=device),
        torch.where(
            u_scen < 0.55,
            torch.ones(B, dtype=torch.long, device=device),
            torch.randint(2, 7, (B,), device=device),
        ),
    )

    threats = torch.zeros((B, MAX_THREATS, 8), device=device)
    # Primary shooter bearing per env (bursts come from a shooter cone +/- 18 deg, or flanking 2nd shooter)
    shooter_ang = torch.empty(B, device=device).uniform_(-math.pi, math.pi)
    shooter_dist = torch.empty(B, device=device).uniform_(6.5, 11.0)

    # Track per-env multi-threat Link-CBF feasibility over the 49 candidate evasion velocities
    # Safe velocity set starts with terrain-walkable check at t=0.45s
    cand_pos = cand_v * 0.45  # (49, 2)
    ix_c = torch.round(cand_pos[:, 0] / GRID_RES_M + _HALF).long().clamp(0, W - 1)
    iy_c = torch.round(cand_pos[:, 1] / GRID_RES_M + _HALF).long().clamp(0, H - 1)
    cand_safe = walkable[:, iy_c, ix_c] > 0.5  # (B, 49)

    # Accumulate 3D ray-occlusion exposure for standing (1.25 m) and crouched (0.70 m) at every grid cell
    stand_occluded_all = torch.ones((B, H, W), device=device)
    crouch_occluded_all = torch.ones((B, H, W), device=device)
    has_any_threat = (n_threats > 0)

    for k in range(MAX_THREATS):
        act = (k < n_threats)  # (B,)
        if not act.any():
            continue
        # Burst angular spread (small for same shooter, occasional flanker on k>=3)
        flank = (k >= 3) & (torch.rand(B, device=device) < 0.30)
        ang_jitter = torch.where(
            flank,
            torch.empty(B, device=device).uniform_(-1.4, 1.4),
            torch.empty(B, device=device).uniform_(-0.22, 0.22),
        )
        ang_k = shooter_ang + ang_jitter
        # Drag-aware airsoft-velocity Nerf Mega regime (250-350 fps muzzle = 76-107 m/s,
        # quadratic drag k = 0.0451 m^-1, range 10-38 m -> TTC spans 0.11 s undodgeable to 0.95 s dodgeable!)
        dist_k = torch.empty(B, device=device).uniform_(10.0, 38.0)
        speed_k = torch.empty(B, device=device).uniform_(76.0, 107.0)  # 250-350 fps!
        drag_k = 0.0451
        # Exact quadratic-drag time-to-impact & arrival speed:
        #   t(d) = (exp(k*d) - 1) / (k * v0),   v_imp = v0 * exp(-k*d)
        ttc = ((torch.exp(drag_k * dist_k) - 1.0) / (drag_k * speed_k)).clamp(0.05, 1.5)
        v_imp = speed_k * torch.exp(-drag_k * dist_k)

        px = dist_k * torch.cos(ang_k)
        py = dist_k * torch.sin(ang_k)
        pz = torch.empty(B, device=device).uniform_(0.65, 1.45)

        # Aim toward robot with realistic burst spread (+/- 0.35 m lateral, z in 0.25..1.25 m)
        aim_lat = torch.empty(B, device=device).uniform_(-0.35, 0.35)
        aim_x = -aim_lat * torch.sin(ang_k)
        aim_y = aim_lat * torch.cos(ang_k)
        aim_z = torch.empty(B, device=device).uniform_(0.25, 1.25)

        dir_x = aim_x - px
        dir_y = aim_y - py
        dir_z = aim_z - pz
        dnorm = torch.sqrt(dir_x**2 + dir_y**2 + dir_z**2).clamp(min=1e-4)
        # Encode arrival-scale velocity & normalized range (consistent with cover_net_v1 / v2 inference)
        vx = v_imp * dir_x / dnorm
        vy = v_imp * dir_y / dnorm
        vz = v_imp * dir_z / dnorm

        threats[:, k, 0] = (px / 10.0).clamp(-4.0, 4.0)
        threats[:, k, 1] = (py / 10.0).clamp(-4.0, 4.0)
        threats[:, k, 2] = pz / 2.0
        threats[:, k, 3] = (vx / 15.0).clamp(-6.0, 6.0)
        threats[:, k, 4] = (vy / 15.0).clamp(-6.0, 6.0)
        threats[:, k, 5] = (vz / 15.0).clamp(-6.0, 6.0)
        threats[:, k, 6] = ttc / 1.5
        threats[:, k, 7] = act.float()

        # --- Exact Link-CBF half-space check for dart k on all 49 candidate velocities ---
        # Predicted robot xy at impact t = ttc: p_cand = v * max(0, ttc - 0.12)
        t_eff = (ttc - 0.12).clamp(min=0.05).unsqueeze(1)  # (B, 1)
        p_cand_x = cand_v[:, 0].unsqueeze(0) * t_eff  # (B, 49)
        p_cand_y = cand_v[:, 1].unsqueeze(0) * t_eff  # (B, 49)
        # Distance from p_cand to dart's 2D trajectory line
        vxy = torch.sqrt(vx**2 + vy**2).clamp(min=1e-4)
        ux = (vx / vxy).unsqueeze(1)  # (B, 1)
        uy = (vy / vxy).unsqueeze(1)
        rx = p_cand_x - px.unsqueeze(1)
        ry = p_cand_y - py.unsqueeze(1)
        perp = (rx * (-uy) + ry * ux).abs()  # (B, 49)
        # Safe clearance = body half-width (0.28 m) + dart radius (0.01 m) + margin (0.12 m) = 0.41 m
        # High head-only darts (> 1.15 m) can also be ducked cleanly with smaller lateral clearance
        req_clear = torch.where(aim_z.unsqueeze(1) > 1.12, 0.24, 0.42)
        dart_k_ok = (perp >= req_clear) | (~act.unsqueeze(1))
        cand_safe = cand_safe & dart_k_ok

        # --- Vectorized 3D ray-march occlusion from every grid cell toward shooter bearing ang_k ---
        # Sample 10 steps along ray from cell (dx, dy) toward shooter (cos ang_k, sin ang_k) up to 2.2 m
        ray_dx = torch.cos(ang_k).view(B, 1, 1, 1)
        ray_dy = torch.sin(ang_k).view(B, 1, 1, 1)
        steps = torch.linspace(0.25, 2.25, 9, device=device).view(1, 1, 1, 9)
        sx = dx.view(1, H, W, 1) + ray_dx * steps
        sy = dy.view(1, H, W, 1) + ray_dy * steps
        six = torch.round(sx / GRID_RES_M + _HALF).long()
        siy = torch.round(sy / GRID_RES_M + _HALF).long()
        in_bounds = (six >= 0) & (six < W) & (siy >= 0) & (siy < H)
        six_c = six.clamp(0, W - 1)
        siy_c = siy.clamp(0, H - 1)
        b_idx = torch.arange(B, device=device).view(B, 1, 1, 1).expand(B, H, W, 9)
        ray_z = z_map[b_idx, siy_c, six_c] * in_bounds.float()
        max_block_z = ray_z.amax(dim=-1)  # (B, H, W) tallest obstacle between cell and shooter

        occ_stand_k = torch.where(act.view(B, 1, 1), (max_block_z >= 1.25).float(), torch.ones((B, H, W), device=device))
        occ_crouch_k = torch.where(act.view(B, 1, 1), (max_block_z >= 0.72).float(), torch.ones((B, H, W), device=device))
        stand_occluded_all = torch.minimum(stand_occluded_all, occ_stand_k)
        crouch_occluded_all = torch.minimum(crouch_occluded_all, occ_crouch_k)

    # 4. Ground-truth CBF feasibility margin mu in [0, 1]
    # Fraction of candidate velocities that survive ALL simultaneous darts + terrain
    feas_frac = cand_safe.float().mean(dim=-1)  # (B,)
    # Smoothly map: >= 30% feasible velocities -> high feasibility (mu ~ 1.0); <= 4% -> infeasible (mu ~ 0)
    cbf_feas_gt = (feas_frac / 0.30).clamp(0.0, 1.0)
    # When 0 threats, feasibility is trivially 1.0
    cbf_feas_gt = torch.where(has_any_threat, cbf_feas_gt, torch.ones_like(cbf_feas_gt))

    # 5. Ground-truth Spatial Cover-Value Map V_cover(u, v) in [0, 1] and crouch-stance target
    # Full standing cover gets 1.0 base, crouch-only half-cover gets 0.88 base; penalized by reach distance, bonus for goal progress
    reach_w = torch.exp(-gdist.unsqueeze(0) / 2.2)  # (1, H, W)
    goal_bonus = 0.85 + 0.15 * goal_pot  # [0.70, 1.00]
    raw_cover = torch.maximum(stand_occluded_all * 1.0, crouch_occluded_all * 0.88)
    cover_map_gt = walkable * raw_cover * reach_w * goal_bonus
    # Zero out cover map when there are 0 threats (no cover needed)
    cover_map_gt = torch.where(has_any_threat.view(B, 1, 1), cover_map_gt, torch.zeros_like(cover_map_gt))
    # Crouch needed where crouch_occluded == 1 and stand_occluded == 0
    stance_crouch_gt = ((crouch_occluded_all > 0.5) & (stand_occluded_all < 0.5)).float()

    # 6. Ground-truth Mode label:
    #   ADVANCE (0): 0 threats
    #   TAKE_COVER (2): threats > 0 AND (cbf_feas < 0.35 OR n_threats >= 3) AND viable cover exists (max cover > 0.25)
    #   EVADE (1): otherwise when threats > 0
    best_cover = cover_map_gt.flatten(1).amax(dim=-1)
    need_cover = has_any_threat & ((cbf_feas_gt < 0.35) | (n_threats >= 3)) & (best_cover > 0.25)
    mode_gt = torch.where(
        ~has_any_threat,
        torch.full((B,), MODE_ADVANCE, dtype=torch.long, device=device),
        torch.where(
            need_cover,
            torch.full((B,), MODE_TAKE_COVER, dtype=torch.long, device=device),
            torch.full((B,), MODE_EVADE, dtype=torch.long, device=device),
        ),
    )

    heightmap = torch.stack([z_map.clamp(0.0, 2.0) / 2.0, walkable, goal_pot], dim=1)  # (B, 3, H, W)
    robot_state = torch.stack([vx_b / 2.0, vy_b / 2.0, gdir_x, gdir_y, n_threats.float() / MAX_THREATS], dim=-1)

    return {
        "heightmap": heightmap,
        "threats": threats,
        "robot_state": robot_state,
        "cover_map_gt": cover_map_gt,
        "stance_crouch_gt": stance_crouch_gt,
        "cbf_feas_gt": cbf_feas_gt,
        "mode_gt": mode_gt,
    }


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    model = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_cover_net] device={device} params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    total_steps = 1200
    batch_size = 192
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    # Fixed validation set (2,048 scenarios)
    val_batches = [generate_batch(256, device) for _ in range(8)]

    hist = {"step": [], "loss": [], "val_mode_acc": [], "val_cover_mae": [], "val_feas_mae": []}
    t0 = time.time()

    for step in range(1, total_steps + 1):
        model.train()
        b = generate_batch(batch_size, device)
        out = model(b["heightmap"], b["threats"], b["robot_state"])

        loss_cover = F.smooth_l1_loss(out["cover_map"], b["cover_map_gt"])
        # Stance BCE only where cover exists
        cov_mask = (b["cover_map_gt"] > 0.2).float()
        loss_stance = (F.binary_cross_entropy_with_logits(out["stance_logits"], b["stance_crouch_gt"], reduction="none") * cov_mask).sum() / cov_mask.sum().clamp(min=1.0)
        loss_feas = F.smooth_l1_loss(out["cbf_feasibility"], b["cbf_feas_gt"])
        loss_mode = F.cross_entropy(out["mode_logits"], b["mode_gt"])

        loss = 4.0 * loss_cover + 0.6 * loss_stance + 1.5 * loss_feas + 1.0 * loss_mode
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 150 == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                m_ok = m_tot = 0
                c_mae = f_mae = 0.0
                for vb in val_batches:
                    vo = model(vb["heightmap"], vb["threats"], vb["robot_state"])
                    m_ok += int((vo["mode_logits"].argmax(-1) == vb["mode_gt"]).sum().item())
                    m_tot += len(vb["mode_gt"])
                    c_mae += float((vo["cover_map"] - vb["cover_map_gt"]).abs().mean().item())
                    f_mae += float((vo["cbf_feasibility"] - vb["cbf_feas_gt"]).abs().mean().item())
                acc = m_ok / m_tot
                c_mae /= len(val_batches)
                f_mae /= len(val_batches)
            hist["step"].append(step)
            hist["loss"].append(float(loss.item()))
            hist["val_mode_acc"].append(acc)
            hist["val_cover_mae"].append(c_mae)
            hist["val_feas_mae"].append(f_mae)
            print(
                f"step {step:4d}/{total_steps} | {time.time()-t0:5.1f}s | loss {loss.item():.4f} | "
                f"val_mode_acc {acc*100:5.1f}% | val_cover_mae {c_mae:.4f} | val_feas_mae {f_mae:.4f}",
                flush=True,
            )

    ckpt_path = CKPT_DIR / "cover_net_v2.pt"
    torch.save({"model": model.state_dict(), "hist": hist}, ckpt_path)
    print(f"[train_cover_net] saved {ckpt_path}")

    # Plot training curves
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].plot(hist["step"], [a * 100 for a in hist["val_mode_acc"]], "o-", color="#10b981")
    axes[0].set_title("Mode Classification Acc (%)"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3)
    axes[1].plot(hist["step"], hist["val_cover_mae"], "o-", color="#3b82f6")
    axes[1].set_title("Cover-Value Map MAE"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3)
    axes[2].plot(hist["step"], hist["val_feas_mae"], "o-", color="#f59e0b")
    axes[2].set_title("CBF Feasibility Margin MAE"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plot_path = REPO_ROOT / ".agents" / "cover_net_v1_metrics.png"
    plt.savefig(plot_path, dpi=140)
    print(f"[train_cover_net] saved {plot_path}")


if __name__ == "__main__":
    main()
