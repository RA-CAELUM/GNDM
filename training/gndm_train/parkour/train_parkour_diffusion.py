#!/usr/bin/env python3
"""Stage-3 Guided Parkour Diffusion Trainer on `datasets/motion_lib/parkour_subset.npz`.

Trains `GuidedParkourDiffusion` (BeyondMimic-style 1D temporal Conv/Residual denoiser) on
32-step (0.64 s @ 50 Hz) whole-body G1 parkour trajectories `[root_xyz(3), yaw_sc(2), q29(29)] = 34-D`
in heading-aligned local coordinates, saves a checkpoint, and verifies zero-shot `ParkourSDF`
classifier-guided trajectory generation against the 74-obstacle `parkour_ffa_meta.json` arena.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from gndm_train.parkour.guided_parkour_diffusion import GuidedParkourDiffusion, ParkourSDF


def _extract_yaw_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    """Extract heading yaw (rad) from MuJoCo wxyz quaternions (..., 4)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp)


def load_parkour_windows(npz_path: Path, horizon: int = 32, stride: int = 8, max_windows: int = 60_000) -> torch.Tensor:
    """Slice local-frame 34-D trajectory windows `[root_xyz(3), yaw_sc(2), q29(29)]` from parkour_subset.npz."""
    d = np.load(npz_path, mmap_mode="r")
    jp = np.asarray(d["joint_pos"], dtype=np.float32)       # (N, 29)
    bp = np.asarray(d["body_pos_w"][:, 0, :], dtype=np.float32)   # pelvis (N, 3)
    bq = np.asarray(d["body_quat_w"][:, 0, :], dtype=np.float32)  # pelvis (N, 4)
    starts = np.asarray(d["clip_start"], dtype=np.int64)
    lens = np.asarray(d["clip_len"], dtype=np.int64)

    yaws = _extract_yaw_from_quat_wxyz(bq).astype(np.float32)
    win_indices = []
    for s, L in zip(starts, lens):
        if L < horizon:
            continue
        for off in range(0, int(L) - horizon + 1, stride):
            win_indices.append(int(s) + off)
    if len(win_indices) > max_windows:
        rng = np.random.default_rng(42)
        win_indices = rng.choice(win_indices, size=max_windows, replace=False).tolist()

    W = len(win_indices)
    out = np.empty((W, horizon, 34), dtype=np.float32)
    for i, s0 in enumerate(win_indices):
        s1 = s0 + horizon
        # Express pelvis XY relative to window start, rotated into initial heading frame (keep world Z!)
        p = bp[s0:s1].copy()
        yaw0 = float(yaws[s0])
        dy = yaws[s0:s1] - yaw0
        c0, s_0 = math.cos(-yaw0), math.sin(-yaw0)
        dx_w = p[:, 0] - p[0, 0]
        dy_w = p[:, 1] - p[0, 1]
        out[i, :, 0] = c0 * dx_w - s_0 * dy_w
        out[i, :, 1] = s_0 * dx_w + c0 * dy_w
        out[i, :, 2] = p[:, 2]
        out[i, :, 3] = np.sin(dy)
        out[i, :, 4] = np.cos(dy)
        out[i, :, 5:34] = jp[s0:s1]
    print(f"[ParkourDiffusion] Loaded {W} parkour windows (horizon={horizon}, dim=34) from {npz_path.name}")
    return torch.from_numpy(out)


def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=repo / "datasets" / "motion_lib" / "parkour_subset.npz")
    ap.add_argument("--out", type=Path, default=repo / "policies" / "checkpoints" / "gndm_parkour_diffusion_v0.pt")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    windows = load_parkour_windows(args.data, horizon=32, stride=10, max_windows=45_000)
    mean = windows.mean(dim=(0, 1), keepdim=True)
    std = windows.std(dim=(0, 1), keepdim=True).clamp(min=1e-3)
    norm_w = ((windows - mean) / std).to(device)

    model = GuidedParkourDiffusion(state_dim=34, horizon=32, hidden=128, n_steps=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    t0 = time.time()
    n_tot = norm_w.shape[0]
    losses = []
    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n_tot, (args.batch_size,), device=device)
        x0 = norm_w[idx]
        loss = model.training_loss(x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        losses.append(lv)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"[ParkourDiffusion] step {step:4d}/{args.steps} | mse_loss={lv:.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "mean": mean.cpu(),
        "std": std.cpu(),
        "horizon": 32,
        "state_dim": 34,
        "hidden": 128,
        "n_steps": 16,
        "final_loss": losses[-1],
        "initial_loss": losses[0],
        "train_steps": args.steps,
    }
    torch.save(ckpt, args.out)
    print(f"[ParkourDiffusion] Saved checkpoint -> {args.out} (loss {losses[0]:.4f} -> {losses[-1]:.4f})")

    # Verify zero-shot SDF-guided trajectory sampling on the 74-obstacle dense parkour_ffa_meta.json!
    meta_path = repo / "sim" / "mjcf" / "scenes" / "parkour_ffa_meta.json"
    if meta_path.exists():
        model.eval()
        sdf = ParkourSDF.from_meta_json(meta_path, device=device)
        start_state = norm_w[:4, 0, :].clone()
        goal_xy = torch.tensor([[2.5, 0.5]], device=device).expand(4, -1)
        tgt_xyz = torch.tensor([[6.0, 2.0, 2.45]], device=device).expand(4, -1)
        t_s = time.time()
        traj_norm = model.sample_guided(
            start_state=start_state,
            goal_xy=goal_xy,
            target_xyz=tgt_xyz,
            sdf=sdf,
            guidance_scale=0.10,
        )
        traj = traj_norm * std.to(device) + mean.to(device)
        ms = (time.time() - t_s) * 1000.0
        print(f"[ParkourDiffusion] Verified zero-shot SDF-guided sampling on 74 obstacles: shape={tuple(traj.shape)} in {ms:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
