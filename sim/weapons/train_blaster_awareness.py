#!/usr/bin/env python3
"""Train BlasterAwarenessNet on the local RTX 5070 (~2-3 min).

Synthesizes 60,000 randomized tactical CQB scenarios (Speedball bunkers, corner peeks,
waist-high 0.95 m brown boxes, full-height walls, sprints, crouch-runs, duck-jogs, and
moving opponent bearings) with analytical kinematic teacher labels (zero FCS) and trains
`BlasterAwarenessNet` on CUDA.

Output:
  - `sim/weapons/checkpoints/blaster_awareness_v1.pt`
"""

from __future__ import annotations

import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sim.weapons.blaster_awareness_net import (
    BlasterAwarenessNet,
    HORIZ_ANGLES,
    MAX_RAY_M,
    MODE_COMPRESSED_CQB,
    MODE_EXTENDED_2H,
    MODE_ONE_HAND_SPRINT,
    MODE_PEEK_OVER_COVER,
    N_HORIZ_RAYS,
    POSE_1H_SPRINT_BASE,
    POSE_COMPRESSED_BASE,
    sense_clearance_rays,
)
from sim.weapons.ik_aim_table import IK_TABLE_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_OUT = REPO_ROOT / "sim" / "weapons" / "checkpoints" / "blaster_awareness_v1.pt"


def _interp_ik(table: np.ndarray, az_grid: np.ndarray, el_grid: np.ndarray, az: float, el: float) -> np.ndarray:
    """Bilinear interpolation on the MuJoCo Jacobian IK grid (smooth, exact arm+wrist aiming)."""
    az_c = float(np.clip(az, az_grid[0], az_grid[-1]))
    el_c = float(np.clip(el, el_grid[0], el_grid[-1]))
    ia = int(np.searchsorted(az_grid, az_c) - 1)
    ie = int(np.searchsorted(el_grid, el_c) - 1)
    ia = max(0, min(len(az_grid) - 2, ia))
    ie = max(0, min(len(el_grid) - 2, ie))
    ta = (az_c - float(az_grid[ia])) / max(1e-6, float(az_grid[ia + 1] - az_grid[ia]))
    te = (el_c - float(el_grid[ie])) / max(1e-6, float(el_grid[ie + 1] - el_grid[ie]))
    q00, q10 = table[ia, ie], table[ia + 1, ie]
    q01, q11 = table[ia, ie + 1], table[ia + 1, ie + 1]
    return ((1 - ta) * (1 - te) * q00 + ta * (1 - te) * q10 + (1 - ta) * te * q01 + ta * te * q11).astype(np.float32)


def _teacher_label(
    ik: dict[str, np.ndarray],
    horiz: np.ndarray,
    vert: np.ndarray,
    az: float,
    el: float,
    dist: float,
    has_los: float,
    vx: float,
    vy: float,
    pelvis_z: float,
    is_ducking: float,
) -> tuple[int, np.ndarray, float, float]:
    """True MuJoCo Dual-Arm + Wrist IK teacher (no FCS, full arm/wrist versatility, zero wall clips)."""
    fwd_mask = np.abs(HORIZ_ANGLES) <= math.radians(55.0)
    aim_mask = np.abs(HORIZ_ANGLES - az) <= math.radians(28.0)
    min_fwd_m = float(np.min(horiz[fwd_mask]) * MAX_RAY_M)
    min_aim_m = float(np.min(horiz[aim_mask]) * MAX_RAY_M) if np.any(aim_mask) else min_fwd_m
    fwd_low_m = float(vert[0] * MAX_RAY_M)
    fwd_high_m = float(vert[2] * MAX_RAY_M)
    spd = math.hypot(vx, vy)

    # 1. Decide tactical blaster mode:
    #    Wall within 1.15 m in EITHER forward cone OR aiming direction -> COMPRESSED_CQB chest tuck!
    if min(min_fwd_m, min_aim_m) < 1.15:
        if fwd_low_m < 1.05 and fwd_high_m > 1.30 and spd < 0.85 and pelvis_z > 0.68 and abs(az) < math.radians(55.0) and has_los > 0.5:
            mode = MODE_PEEK_OVER_COVER
        else:
            mode = MODE_COMPRESSED_CQB
    elif spd > 1.85 or is_ducking > 0.5 or abs(az) > math.radians(65.0):
        mode = MODE_ONE_HAND_SPRINT
    elif has_los > 0.5 and dist < 16.5:
        mode = MODE_EXTENDED_2H
    else:
        mode = MODE_ONE_HAND_SPRINT

    # 2. Sample true MuJoCo Jacobian IK pose (arms & wrists do the real aiming, NOT whole-body rotation!)
    az_grid, el_grid = ik["az_grid"], ik["el_grid"]
    if mode == MODE_COMPRESSED_CQB:
        q = POSE_COMPRESSED_BASE.copy()
        tuck = float(np.clip((1.15 - min(min_fwd_m, min_aim_m)) / 0.65, 0.0, 1.0))
        q[10] += 0.20 * tuck
        q[13] += 0.18 * tuck
        q[6] += 0.15 * tuck
        want_2h = 0.0
        can_fire = 0.0
    elif mode == MODE_PEEK_OVER_COVER:
        q = _interp_ik(ik["PEEK_OVER_COVER"], az_grid, el_grid, az, el)
        want_2h = 1.0 if abs(az) < math.radians(50.0) else 0.0
        can_fire = 1.0 if (has_los > 0.5 and abs(az) < math.radians(58.0)) else 0.0
    elif mode == MODE_EXTENDED_2H:
        q = _interp_ik(ik["EXTENDED_2H"], az_grid, el_grid, az, el)
        want_2h = 1.0 if (abs(az) < math.radians(55.0) and spd < 1.65) else 0.0
        can_fire = 1.0 if (has_los > 0.5 and abs(az) < math.radians(65.0) and min_aim_m > 1.15) else 0.0
    else:  # MODE_ONE_HAND_SPRINT: independent right-arm + 3-DOF wrist aims up to +-105 deg while running!
        if has_los > 0.5 and abs(az) < math.radians(105.0) and min_aim_m > 1.15:
            q = _interp_ik(ik["ONE_HAND_AIM"], az_grid, el_grid, az, el)
            can_fire = 1.0 if abs(az) < math.radians(95.0) else 0.0
        else:
            q = POSE_1H_SPRINT_BASE.copy()
            can_fire = 0.0
        want_2h = 0.0

    return mode, q, want_2h, can_fire


def build_dataset(n_samples: int = 60000, seed: int = 42) -> TensorDataset:
    ik = dict(np.load(IK_TABLE_PATH))
    rng = np.random.default_rng(seed)
    X_h = np.empty((n_samples, N_HORIZ_RAYS), dtype=np.float32)
    X_v = np.empty((n_samples, 3), dtype=np.float32)
    X_t = np.empty((n_samples, 5), dtype=np.float32)
    X_r = np.empty((n_samples, 4), dtype=np.float32)
    Y_m = np.empty((n_samples,), dtype=np.int64)
    Y_q = np.empty((n_samples, 17), dtype=np.float32)
    Y_b = np.empty((n_samples,), dtype=np.float32)
    Y_f = np.empty((n_samples,), dtype=np.float32)

    # Generate diverse randomized bunker layouts in chunks of 200 samples per layout
    chunk = 200
    for c0 in range(0, n_samples, chunk):
        c1 = min(n_samples, c0 + chunk)
        bunkers = []
        n_b = int(rng.integers(5, 13))
        for j in range(n_b):
            cx = float(rng.uniform(1.0, 15.0))
            cy = float(rng.uniform(-3.6, 3.6))
            hx = float(rng.uniform(0.32, 0.50))
            hy = float(rng.uniform(0.60, 0.95))
            is_full = bool(rng.random() < 0.40)
            hz = 0.92 if is_full else 0.475
            bunkers.append((f"b{j}", cx, cy, hx, hy, hz, (0.5, 0.5, 0.5, 1.0), is_full))

        for i in range(c0, c1):
            # Sample robot pose (30% biased right near a bunker to oversample wall-compression & peeks!)
            if rng.random() < 0.35 and bunkers:
                _, bx, by, hx, hy, _, _, _ = bunkers[int(rng.integers(0, len(bunkers)))]
                rx = bx - hx - float(rng.uniform(0.28, 0.95))
                ry = by + float(rng.uniform(-hy * 0.85, hy * 0.85))
                ryaw = float(rng.uniform(-0.7, 0.7))
            else:
                rx = float(rng.uniform(0.0, 15.5))
                ry = float(rng.uniform(-3.8, 3.8))
                ryaw = float(rng.uniform(-math.pi, math.pi))

            pelvis_z = float(rng.choice([0.56, 0.62, 0.74, 0.78]))
            is_ducking = 1.0 if pelvis_z < 0.66 else 0.0
            vx = float(rng.uniform(-0.3, 2.9))
            vy = float(rng.uniform(-0.9, 0.9))

            horiz, vert = sense_clearance_rays(np.array([rx, ry, pelvis_z]), ryaw, bunkers)
            # Slight ray noise for sim robustness
            horiz = np.clip(horiz + rng.normal(0.0, 0.015, size=N_HORIZ_RAYS).astype(np.float32), 0.02, 1.0)
            vert = np.clip(vert + rng.normal(0.0, 0.015, size=3).astype(np.float32), 0.02, 1.0)

            az = float(rng.uniform(math.radians(-115.0), math.radians(115.0)))
            el = float(rng.uniform(-0.32, 0.32))
            dist = float(rng.uniform(1.8, 17.0))
            has_los = 1.0 if (vert[2] * MAX_RAY_M > 1.05 and rng.random() < 0.78) else 0.0

            mode, q, want_2h, can_fire = _teacher_label(
                ik, horiz, vert, az, el, dist, has_los, vx, vy, pelvis_z, is_ducking
            )
            X_h[i] = horiz
            X_v[i] = vert
            X_t[i] = [math.sin(az), math.cos(az), el, min(1.0, dist / 18.0), has_los]
            X_r[i] = [vx / 3.0, vy / 2.0, pelvis_z, is_ducking]
            Y_m[i] = mode
            Y_q[i] = q
            Y_b[i] = want_2h
            Y_f[i] = can_fire

    return TensorDataset(
        torch.from_numpy(X_h),
        torch.from_numpy(X_v),
        torch.from_numpy(X_t),
        torch.from_numpy(X_r),
        torch.from_numpy(Y_m),
        torch.from_numpy(Y_q),
        torch.from_numpy(Y_b),
        torch.from_numpy(Y_f),
    )


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BlasterAwareness] Building 60k tactical dataset (device={device})...", flush=True)
    ds = build_dataset(60000, seed=42)
    n_val = 6000
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(7)
    )
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    model = BlasterAwarenessNet(d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)

    for epoch in range(1, 36):
        model.train()
        for xh, xv, xt, xr, ym, yq, yb, yf in train_loader:
            xh, xv, xt, xr = xh.to(device), xv.to(device), xt.to(device), xr.to(device)
            ym, yq, yb, yf = ym.to(device), yq.to(device), yb.to(device), yf.to(device)
            ml, qp, bl, fl = model(xh, xv, xt, xr)
            loss = (
                F.cross_entropy(ml, ym)
                + 6.0 * F.smooth_l1_loss(qp, yq)
                + F.binary_cross_entropy_with_logits(bl, yb)
                + F.binary_cross_entropy_with_logits(fl, yf)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if epoch in (1, 10, 20, 35):
            model.eval()
            m_ok = b_ok = f_ok = tot = 0
            q_mae = 0.0
            with torch.no_grad():
                for xh, xv, xt, xr, ym, yq, yb, yf in val_loader:
                    xh, xv, xt, xr = xh.to(device), xv.to(device), xt.to(device), xr.to(device)
                    ym, yq, yb, yf = ym.to(device), yq.to(device), yb.to(device), yf.to(device)
                    ml, qp, bl, fl = model(xh, xv, xt, xr)
                    m_ok += int((ml.argmax(-1) == ym).sum().item())
                    b_ok += int(((torch.sigmoid(bl) > 0.5) == (yb > 0.5)).sum().item())
                    f_ok += int(((torch.sigmoid(fl) > 0.5) == (yf > 0.5)).sum().item())
                    q_mae += float((qp - yq).abs().sum().item())
                    tot += len(ym)
            print(
                f"  epoch {epoch:2d}/35 | mode_acc={m_ok/tot:.4f} | q_mae={q_mae/(tot*17):.4f} rad | "
                f"brace_acc={b_ok/tot:.4f} | fire_acc={f_ok/tot:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )

    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "d_model": 128}, CKPT_OUT)
    print(f"[BlasterAwareness] Saved checkpoint -> {CKPT_OUT} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
