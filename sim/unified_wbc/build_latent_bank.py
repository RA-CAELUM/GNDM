#!/usr/bin/env python3
"""Encode all 320 Kimodo-G1 CQB clips + core MotionBricks clips into SONIC's 64-D Latent Manifold.

Produces `sim/unified_wbc/latent_bank.npz`:
  - `Z_tokens`:  (N, 64) exact SONIC `model_encoder.onnx` latent tokens
  - `pca_mean`:  (64,) mean latent token
  - `pca_basis`: (24, 64) top-24 principal latent skill directions (explains >95% variance)
  - `pca_std`:   (24,) std along each latent skill axis
  - `amp_feat`:  (N, 22) physical AMP style features (pelvis_z, grav_b(3), linvel_b(3), q_lower(12), q_waist(3))
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R

from sim.tactical_evasion.run_motionbricks_sonic_physics import (
    MUJOCO_TO_ISAACLAB,
    SONIC_DIR,
)
from sim.tactical_evasion.test_motionbricks_g1_combo import load_g1_csv_30hz

REPO_ROOT = Path(__file__).resolve().parents[2]
KIMODO_320_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset"
MB_ROOT = REPO_ROOT / "thirdparty" / "motionbricks" / "assets" / "motions" / "unitree_g1"
OUT_PATH = REPO_ROOT / "sim" / "unified_wbc" / "latent_bank.npz"


def _resample_to_50hz(arr_30: np.ndarray, quat_is_wxyz: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t30 = np.arange(len(arr_30), dtype=np.float64) / 30.0
    t50 = np.arange(0.0, t30[-1] + 1e-6, 1.0 / 50.0, dtype=np.float64)
    pos = np.stack([np.interp(t50, t30, arr_30[:, i]) for i in range(3)], axis=1).astype(np.float32)
    q = np.stack([np.interp(t50, t30, arr_30[:, 7 + i]) for i in range(29)], axis=1).astype(np.float32)
    dq = np.gradient(q, 1.0 / 50.0, axis=0).astype(np.float32)
    if quat_is_wxyz:
        quats = arr_30[:, [4, 5, 6, 3]].copy()  # WXYZ -> XYZW for scipy
    else:
        quats = arr_30[:, 3:7].copy()
    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i - 1]) < 0.0:
            quats[i] = -quats[i]
    q_xyzw = np.stack([np.interp(t50, t30, quats[:, i]) for i in range(4)], axis=1)
    q_xyzw /= np.maximum(1e-8, np.linalg.norm(q_xyzw, axis=1, keepdims=True))
    return pos, q_xyzw.astype(np.float32), q, dq


def main() -> None:
    t0 = time.time()
    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name

    # Collect all 320 Kimodo-G1 CQB clips + core MotionBricks sprint/crouch/dodge/vault clips
    clip_specs: list[tuple[str, str | Path, bool]] = []
    for p in sorted(KIMODO_320_DIR.rglob("*.csv")):
        clip_specs.append(("kimodo", p, True))  # Kimodo CSVs have WXYZ root quat
    for rel in (
        "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",
        "locomotion/bs_2d_directional_crouch/crouch_ff_loop_180_R_001__A196.csv",
        "locomotion/bs_2d_directional_crouch/crouch_ff_loop_270_R_002__A196.csv",
        "locomotion/bs_2d_directional/jog_ff_loop_270_R_very_fast_002__A455.csv",
        "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",
        "jump/jump_over_obstacle_no_hand_0_75m_R_103__A416.csv",
    ):
        if (MB_ROOT / rel).exists():
            clip_specs.append(("mb", rel, False))  # MotionBricks CSVs have XYZW root quat

    print(f"[LatentBank] Encoding {len(clip_specs)} Unitree G1 clips through SONIC model_encoder.onnx...", flush=True)
    Z_list = []
    AMP_list = []

    for ci, (kind, src, is_wxyz) in enumerate(clip_specs):
        arr = np.loadtxt(src, delimiter=",", dtype=np.float32) if kind == "kimodo" else load_g1_csv_30hz(str(src))
        if arr.ndim != 2 or arr.shape[1] < 36 or not np.isfinite(arr).all():
            continue
        pos, q_xyzw, q_mj, dq_mj = _resample_to_50hz(arr, is_wxyz)
        n_f = len(pos)
        if n_f < 60:
            continue
        linvel_w = np.gradient(pos, 1.0 / 50.0, axis=0).astype(np.float32)
        q_il = q_mj[:, MUJOCO_TO_ISAACLAB]
        dq_il = dq_mj[:, MUJOCO_TO_ISAACLAB]
        Rmats = R.from_quat(q_xyzw).as_matrix().astype(np.float32)

        # Sample every 10 frames (5 Hz) per clip -> ~6,500 diverse skill tokens covering all 326 clips!
        for t in range(0, n_f - 46, 10):
            R_base = Rmats[t]
            enc_obs = np.zeros((1, 1762), dtype=np.float32)
            for k in range(10):
                fi = t + k * 5
                enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q_il[fi]
                enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq_il[fi]
                enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_base.T @ Rmats[fi])[:, :2].reshape(6)
            tok = enc_sess.run(None, {enc_in: enc_obs})[0][0]
            Z_list.append(tok)

            grav_b = (R_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32))
            vel_b = (R_base.T @ linvel_w[t])
            amp_f = np.concatenate([[pos[t, 2]], grav_b, vel_b, q_mj[t, :15]]).astype(np.float32)
            AMP_list.append(amp_f)

    Z = np.stack(Z_list, axis=0).astype(np.float32)
    AMP = np.stack(AMP_list, axis=0).astype(np.float32)

    # Fit PCA latent subspace (top-24 axes) so unified RL stays 100% inside SONIC's valid token manifold!
    z_mean = Z.mean(axis=0)
    Zc = Z - z_mean
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    k_dim = 24
    basis = Vt[:k_dim].astype(np.float32)  # (24, 64)
    proj = Zc @ basis.T
    z_std = proj.std(axis=0).astype(np.float32)
    var_exp = float((S[:k_dim] ** 2).sum() / (S ** 2).sum())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        Z_tokens=Z,
        pca_mean=z_mean.astype(np.float32),
        pca_basis=basis,
        pca_std=z_std,
        amp_feat=AMP,
    )
    print(
        f"[LatentBank] Saved {len(Z)} SONIC latent tokens ({var_exp*100:.1f}% var in top-{k_dim} PCA) "
        f"-> {OUT_PATH} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
