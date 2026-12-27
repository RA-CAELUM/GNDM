#!/usr/bin/env python3
"""Empirical Exposure vs. Evasion-Opportunity Analysis for a D-Day Inspired Humanoid Gauntlet.

Quantitatively analyzes Normandy / Omaha-Beach-inspired assault geometry scaled to
320 fps (97.5 m/s) Nerf Mega darts with quadratic air drag (k = 0.0451 m^-1) under
interlocking twin-bunker crossfire:
  - Panel 1: Ballistic time-of-flight TTC(range) & arrival speed v(range) vs. G1 physical
             dodge threshold (0.42 s) -> defines the exact Open-Dodge vs. Mandatory-Cover boundary.
  - Panel 2: Exposure Fraction E(spacing, width) & Cover-to-Cover Sprint Time across
             obstacle belt designs -> identifies the Pareto-optimal D-Day layout that
             prioritizes high exposure (~68-75%) while keeping bounding evasion feasible.
  - Panel 3: Top-down 2D Crossfire Exposure Heatmap of the optimal D-Day inspired map
             (Surf Approach -> Czech Hedgehog / Obstacle Belt -> Seawall Breach + Flag).

Outputs:
  - `.agents/dday_exposure_analysis.png`
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PNG = REPO_ROOT / ".agents" / "dday_exposure_analysis.png"

# Physical constants: 19 mm, 2.5 g Nerf Mega dart @ 320 fps airsoft velocity
DRAG_K = 0.0451       # m^-1 (rho=1.225, Cd=0.65, A=2.835e-4 m^2, m=2.5e-3 kg)
V0_MPS = 97.5         # 320 fps muzzle velocity
G1_RUN_MPS = 2.35     # Verified walk_policy.onnx running speed
G1_DODGE_TTC_S = 0.42 # Minimum physical torque-limited time for 0.28 m G1 torso dodge


def drag_ttc(dist_m: np.ndarray, v0: float = V0_MPS, k: float = DRAG_K) -> np.ndarray:
    return (np.exp(k * dist_m) - 1.0) / (k * v0)


def drag_v_impact(dist_m: np.ndarray, v0: float = V0_MPS, k: float = DRAG_K) -> np.ndarray:
    return v0 * np.exp(-k * dist_m)


def ray_blocked_2d(p0: np.ndarray, p1: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> bool:
    d = p1 - p0
    for cx, cy, hx, hy in boxes:
        bmin = (cx - hx, cy - hy)
        bmax = (cx + hx, cy + hy)
        tmin, tmax = 0.0, 1.0
        hit = True
        for i in range(2):
            if abs(d[i]) < 1e-9:
                if p0[i] < bmin[i] or p0[i] > bmax[i]:
                    hit = False
                    break
            else:
                t1 = (bmin[i] - p0[i]) / d[i]
                t2 = (bmax[i] - p0[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 <= tmin <= 1.0:
            return True
    return False


def build_dday_boxes(spacing: float, half_w: float) -> list[tuple[float, float, float, float]]:
    """Generate D-Day inspired obstacle belt (Zone B: X=10..26 m, Zone C seawall cover: X=26..30 m).
    Zone A (X=0..10 m) is Open Surf Approach with ZERO cover (100% exposure, 30-40 m from bunkers).
    """
    boxes: list[tuple[float, float, float, float]] = []
    x = 10.5
    side = 1.0
    while x <= 27.5:
        # Staggered Czech-hedgehog / concrete obstacle blocks (cx, cy, hx, hy)
        boxes.append((x, side * 1.45, 0.24, half_w))
        # Outer flank obstacle slightly staggered for crossfire occlusion pockets
        if x < 24.0:
            boxes.append((x + 1.2, -side * 3.10, 0.28, half_w * 0.85))
        x += spacing
        side *= -1.0
    return boxes


def evaluate_layout(spacing: float, half_w: float) -> tuple[float, float, float]:
    """Compute (exposure_frac, cover_pocket_frac, sprint_gap_time_s) along the 32 m assault corridor."""
    boxes = build_dday_boxes(spacing, half_w)
    bunkers = [np.array([38.0, 3.8]), np.array([38.0, -3.8])]  # Elevated interlocking twin pillboxes
    xs = np.linspace(0.5, 31.5, 125)
    ys = np.linspace(-2.4, 2.4, 25)
    exposed = 0
    full_cover = 0
    total = 0
    for x in xs:
        for y in ys:
            # Skip points inside boxes
            if any(abs(x - cx) <= hx + 0.15 and abs(y - cy) <= hy + 0.15 for cx, cy, hx, hy in boxes):
                continue
            p = np.array([x, y])
            b0 = ray_blocked_2d(p, bunkers[0], boxes)
            b1 = ray_blocked_2d(p, bunkers[1], boxes)
            total += 1
            if not b0 and not b1:
                exposed += 1
            elif b0 and b1:
                full_cover += 1
    exposure_frac = exposed / max(1, total)
    full_cover_frac = full_cover / max(1, total)
    # Time to sprint between successive staggered cover pockets at 2.35 m/s
    sprint_dist = math.hypot(spacing, 2.2)
    sprint_time_s = sprint_dist / G1_RUN_MPS
    return exposure_frac, full_cover_frac, sprint_time_s


def main() -> None:
    # 1. Sweep obstacle spacing & half-width to find Pareto-optimal D-Day map
    spacings = np.linspace(3.5, 8.5, 11)
    half_ws = np.linspace(0.45, 1.05, 7)
    exp_grid = np.zeros((len(half_ws), len(spacings)))
    sprint_grid = np.zeros((len(half_ws), len(spacings)))

    best_score = -1e9
    best_cfg = (5.5, 0.70, 0.0, 0.0, 0.0)
    for i, hw in enumerate(half_ws):
        for j, sp in enumerate(spacings):
            ef, cf, st = evaluate_layout(float(sp), float(hw))
            exp_grid[i, j] = ef
            sprint_grid[i, j] = st
            # Objective: prioritize high exposure (~0.70-0.78), non-zero real cover pockets,
            # and feasible sprint gap (<= 2.6 s between staggered pockets)
            score = -abs(ef - 0.74) * 3.0 + min(cf, 0.08) * 4.0 - max(0.0, st - 2.6) * 0.8
            if score > best_score:
                best_score = score
                best_cfg = (float(sp), float(hw), ef, cf, st)

    opt_sp, opt_hw, opt_ef, opt_cf, opt_st = best_cfg
    print(
        f"[D-DAY ANALYSIS] Optimal layout: spacing={opt_sp:.2f}m, width={2*opt_hw:.2f}m | "
        f"exposure={opt_ef*100:.1f}% | dual-bunker_full_cover={opt_cf*100:.1f}% | "
        f"bounding_sprint_time={opt_st:.2f}s @ {G1_RUN_MPS}m/s",
        flush=True,
    )

    # 2. Compute exact 2D exposure heatmap for the optimal D-Day map
    opt_boxes = build_dday_boxes(opt_sp, opt_hw)
    bunkers = [np.array([38.0, 3.8]), np.array([38.0, -3.8])]
    hx_g = np.linspace(0.0, 34.0, 170)
    hy_g = np.linspace(-4.2, 4.2, 60)
    heat = np.zeros((len(hy_g), len(hx_g)))
    for iy, y in enumerate(hy_g):
        for ix, x in enumerate(hx_g):
            if any(abs(x - cx) <= hx and abs(y - cy) <= hy for cx, cy, hx, hy in opt_boxes):
                heat[iy, ix] = -0.5  # solid obstacle
                continue
            p = np.array([x, y])
            vis = int(not ray_blocked_2d(p, bunkers[0], opt_boxes)) + int(not ray_blocked_2d(p, bunkers[1], opt_boxes))
            heat[iy, ix] = vis / 2.0  # 0.0 = full cover, 0.5 = single-bunker grazing, 1.0 = dual-bunker exposed

    # 3. Render 3-panel publication-grade empirical analysis figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel A: Ballistic TTC & Arrival Speed vs Range (320 fps + quadratic drag)
    ax = axes[0]
    ranges = np.linspace(6.0, 40.0, 200)
    ttcs = drag_ttc(ranges)
    v_fps = drag_v_impact(ranges) * 3.28084
    ax.plot(ranges, ttcs, color="#2563eb", lw=2.4, label="Flight Time TTC (s)")
    ax.axhline(G1_DODGE_TTC_S, color="#dc2626", ls="--", lw=1.6, label=f"G1 Physical Dodge Limit ({G1_DODGE_TTC_S:.2f} s)")
    ax.axvspan(6.0, 23.0, color="#ef4444", alpha=0.10, label="Mandatory Cover (<23 m)")
    ax.axvspan(23.0, 40.0, color="#22c55e", alpha=0.10, label="PAC-MAN Dodgeable (>23 m)")
    ax.set_xlabel("Range to Bunker (m)")
    ax.set_ylabel("Time-to-Impact TTC (s)", color="#2563eb")
    ax.set_title("A. 320 fps Drag Ballistics vs. G1 Dodge Limit")
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(ranges, v_fps, color="#f59e0b", lw=2.0, ls="-.", label="Arrival Speed (fps)")
    ax2.set_ylabel("Arrival Speed (fps)", color="#d97706")
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel B: Exposure Fraction Heatmap over (Spacing, Obstacle Width)
    ax = axes[1]
    im = ax.imshow(
        exp_grid * 100.0,
        origin="lower",
        aspect="auto",
        extent=[spacings[0], spacings[-1], 2 * half_ws[0], 2 * half_ws[-1]],
        cmap="RdYlGn_r",
    )
    ax.scatter([opt_sp], [2 * opt_hw], c="cyan", edgecolors="black", s=110, marker="*", zorder=5, label=f"Optimal ({opt_sp:.1f}m, {2*opt_hw:.1f}m)")
    ax.set_xlabel("Obstacle Spacing S (m)")
    ax.set_ylabel("Obstacle Width W (m)")
    ax.set_title(f"B. Dual-Bunker Exposure (%) — Opt: {opt_ef*100:.1f}%")
    fig.colorbar(im, ax=ax, label="Exposed Floor Area (%)")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: Top-Down Optimal D-Day Map Crossfire Exposure Field
    ax = axes[2]
    ax.imshow(
        heat,
        origin="lower",
        aspect="auto",
        extent=[hx_g[0], hx_g[-1], hy_g[0], hy_g[-1]],
        cmap="RdYlGn_r",
        vmin=-0.2,
        vmax=1.0,
    )
    ax.axvline(10.0, color="white", ls=":", lw=1.2)
    ax.axvline(26.0, color="white", ls=":", lw=1.2)
    ax.text(5.0, 3.5, "Zone A\nOpen Surf\n(PAC-MAN)", color="white", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(18.0, 3.5, "Zone B\nHedgehog Belt\n(Bound + Dodge)", color="white", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(30.0, 3.5, "Zone C\nSeawall\n+ Flag", color="white", ha="center", fontsize=7.5, fontweight="bold")
    ax.scatter([32.0], [0.0], c="gold", edgecolors="black", s=130, marker="o", zorder=6, label="Objective Flag")
    ax.set_xlabel("Assault Distance X (m)")
    ax.set_ylabel("Lateral Y (m)")
    ax.set_title("C. Optimal D-Day Map Crossfire Exposure")
    ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"[D-DAY ANALYSIS] wrote {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
