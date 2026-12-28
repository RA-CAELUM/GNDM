#!/usr/bin/env python3
"""Precompute GPU-ready 24-Brick Kimodo-G1 SONIC latent bank for Stage C Terrain-Aware RL.

Encodes all 24 native Unitree G1 Tactical Bricks from `sim/weapons/kimodo_motionbricks.py`
(ZERO Mixamo!) through `model_encoder.onnx` into:
  - `tokens`      : (24, T_max, 64) float32 SONIC latent trajectories
  - `q_il`        : (24, T_max, 29) float32 IsaacLab joint positions (for GPU Motion-Matching!)
  - `dq_il`       : (24, T_max, 29) float32 IsaacLab joint velocities
  - `pelvis_z`    : (24, T_max)     float32 reference pelvis heights
  - `grasp_state` : (24, T_max)     int32   DexGraspNet 24-DOF grasp state IDs
  - `lengths`     : (24,)           int32   valid frame count per Brick
  - `is_loopable` : (24,)           bool    whether Brick loops cleanly
  - `brick_names` : (24,)           str     Brick names in index order

Saved to `sim/unified_wbc/motionbricks_24_bank.npz`.
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_DIR
from sim.weapons.kimodo_motionbricks import BRICK_SPECS, KimodoMotionBricksEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_BANK = REPO_ROOT / "sim" / "unified_wbc" / "motionbricks_24_bank.npz"


def build_bank() -> None:
    t0 = time.time()
    engine = KimodoMotionBricksEngine(blend_steps=1)
    brick_names = list(BRICK_SPECS.keys())
    n_bricks = len(brick_names)
    t_max = max(len(engine.bricks[n].q_il) for n in brick_names)

    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name

    tokens = np.zeros((n_bricks, t_max, 64), dtype=np.float32)
    q_il = np.zeros((n_bricks, t_max, 29), dtype=np.float32)
    dq_il = np.zeros((n_bricks, t_max, 29), dtype=np.float32)
    pelvis_z = np.zeros((n_bricks, t_max), dtype=np.float32)
    grasp_state = np.zeros((n_bricks, t_max), dtype=np.int32)
    lengths = np.zeros(n_bricks, dtype=np.int32)
    is_loopable = np.zeros(n_bricks, dtype=bool)

    for bi, name in enumerate(brick_names):
        b = engine.bricks[name]
        T = len(b.q_il)
        lengths[bi] = T
        is_loopable[bi] = b.is_loopable
        q_il[bi, :T] = b.q_il
        dq_il[bi, :T] = b.dq_il
        pelvis_z[bi, :T] = b.pelvis_z
        grasp_state[bi, :T] = b.grasp_state

        # Batch-encode all T frames of this Brick through GR00T SONIC encoder
        enc_batch = np.zeros((T, 1762), dtype=np.float32)
        for i in range(T):
            R_ref0 = b.R_root[i]
            for k in range(10):
                fi = (i + k * 5) % T if b.is_loopable else min(T - 1, i + k * 5)
                enc_batch[i, 4 + k * 29 : 4 + (k + 1) * 29] = b.q_il[fi]
                enc_batch[i, 294 + k * 29 : 294 + (k + 1) * 29] = b.dq_il[fi]
                enc_batch[i, 601 + k * 6 : 601 + (k + 1) * 6] = (R_ref0.T @ b.R_root[fi])[:, :2].reshape(6)
        toks = np.stack([enc_sess.run(None, {enc_in: enc_batch[i : i + 1]})[0][0] for i in range(T)], axis=0)
        tokens[bi, :T] = toks.astype(np.float32)
        # Pad tail with last frame so indexing is always safe
        if T < t_max:
            tokens[bi, T:] = toks[-1]
            q_il[bi, T:] = b.q_il[-1]
            dq_il[bi, T:] = b.dq_il[-1]
            pelvis_z[bi, T:] = b.pelvis_z[-1]
            grasp_state[bi, T:] = b.grasp_state[-1]
        print(f"  [{bi:2d}] {name:16s} | T={T:3d} ({T/50:.1f}s) | loop={str(b.is_loopable):5s} | z=[{b.pelvis_z.min():.2f},{b.pelvis_z.max():.2f}]m")

    OUT_BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_BANK,
        tokens=tokens,
        q_il=q_il,
        dq_il=dq_il,
        pelvis_z=pelvis_z,
        grasp_state=grasp_state,
        lengths=lengths,
        is_loopable=is_loopable,
        brick_names=np.array(brick_names),
    )
    print(f"\nSaved 24-Brick SONIC GPU bank -> {OUT_BANK} (shape={tokens.shape}, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    build_bank()
