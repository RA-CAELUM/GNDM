#!/usr/bin/env python3
"""Build 36-D AMP style transition dataset from all 752 native Unitree G1 Kimodo-G1 clips (ZERO Mixamo).

Each AMP state `s_t` (36-D):
  - pelvis_z (1)
  - grav_b   (3)  projected gravity in base frame
  - linvel_b (3)  linear velocity in base frame
  - q_body   (29) 29-DOF G1 joint positions in MuJoCo order (legs + waist + 2H pistol arms)

Saves paired transitions `(s_t, s_next)` to `sim/unified_wbc/kimodo_amp_dataset.npz`.
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.unified_wbc.build_latent_bank import _resample_to_50hz

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "sim" / "unified_wbc" / "kimodo_amp_dataset.npz"


def main() -> None:
    t0 = time.time()
    dirs = [
        REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb",
        REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases",
        REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset",
    ]
    csvs = sorted(p for d in dirs if d.exists() for p in d.rglob("*.csv"))
    s_curr_list, s_next_list = [], []
    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    for p in csvs:
        try:
            arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
        except Exception:
            arr = np.loadtxt(p, delimiter=",", skiprows=1, dtype=np.float32)
        if arr.ndim == 1 or arr.shape[0] < 10 or arr.shape[1] < 36:
            continue
        pos_50, q_xyzw_50, q_mj_50, _ = _resample_to_50hz(arr, True)
        T = len(pos_50)
        if T < 6:
            continue
        Rm = R.from_quat(q_xyzw_50).as_matrix().astype(np.float32)  # (T, 3, 3)
        vel_w = np.zeros_like(pos_50)
        vel_w[1:] = (pos_50[1:] - pos_50[:-1]) * 50.0
        vel_w[0] = vel_w[1]
        linvel_b = np.einsum("tji,tj->ti", Rm, vel_w)
        grav_b = np.einsum("tji,j->ti", Rm, g_world)
        pz = pos_50[:, 2:3]
        states = np.concatenate([pz, grav_b, linvel_b, q_mj_50], axis=-1).astype(np.float32)  # (T, 36)
        # Subsample stride 2 (25 Hz transitions) -> ~75k crisp transitions across all 752 clips
        s_curr_list.append(states[:-2:2])
        s_next_list.append(states[1:-1:2])

    s_curr = np.concatenate(s_curr_list, axis=0)
    s_next = np.concatenate(s_next_list, axis=0)
    mean = s_curr.mean(axis=0)
    std = np.maximum(s_curr.std(axis=0), 0.05)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, s_curr=s_curr, s_next=s_next, mean=mean, std=std)
    print(f"Saved Kimodo-G1 AMP dataset -> {OUT_PATH} | clips={len(csvs)}, transitions={len(s_curr)}, dim={s_curr.shape[1]} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
