#!/usr/bin/env python3
"""Warm-start the General Soldier KICK policy (`GNDM-Soldier-Kick-G1-v0`) from the GENERAL athletic policy.

The athletic checkpoint observes `[proprio(99) | height_scan(187)]` (actor, 286-D) and
`[proprio(99) | height_scan(187) | foot privileged(12)]` (critic, 298-D). The kick task trains on
flat ground without a height scan and appends a 5-D kick command:

    actor : [proprio(99) | kick_cmd(5)]                       -> 104-D
    critic: [proprio(99) | foot privileged(12) | kick_cmd(5)] -> 116-D

On flat ground the height scan is a constant (pelvis height above the floor, scaled by 1/5), so
its first-layer contribution is folded exactly into the first-layer bias. The new kick command
columns start at zero, so the warm-started policy initially reproduces the athletic stance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

PROPRIO = 99
HSCAN = 187
FOOT_PRIV = 12
KICK = 5


def _fold(sd: dict[str, torch.Tensor], keep_old: list[tuple[int, int]], fold_slice: tuple[int, int], flat_value: float, add_dims: int) -> None:
    w = sd["mlp.0.weight"]
    b = sd["mlp.0.bias"]
    mean = sd["obs_normalizer._mean"]
    var = sd["obs_normalizer._var"]
    std = sd["obs_normalizer._std"]
    eps = 1e-2  # rsl_rl EmpiricalNormalization default
    f0, f1 = fold_slice
    x_norm = (torch.full((f1 - f0,), flat_value, dtype=w.dtype) - mean[0, f0:f1]) / (std[0, f0:f1] + eps)
    sd["mlp.0.bias"] = b + w[:, f0:f1] @ x_norm

    def cat_cols(t: torch.Tensor, fill: float) -> torch.Tensor:
        parts = [t[..., a:c] for a, c in keep_old]
        parts.append(torch.full((*t.shape[:-1], add_dims), fill, dtype=t.dtype))
        return torch.cat(parts, dim=-1)

    sd["mlp.0.weight"] = cat_cols(w, 0.0)
    sd["obs_normalizer._mean"] = cat_cols(mean, 0.0)
    sd["obs_normalizer._var"] = cat_cols(var, 1.0)
    sd["obs_normalizer._std"] = cat_cols(std, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_ckpt", type=Path)
    ap.add_argument("dst_ckpt", type=Path)
    ap.add_argument("--flat-pelvis-height", type=float, default=0.78)
    ap.add_argument("--hscan-scale", type=float, default=0.2)
    ap.add_argument("--init-std", type=float, default=0.55)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    args = ap.parse_args()

    ckpt = torch.load(args.src_ckpt, map_location="cpu", weights_only=False)
    a = ckpt["actor_state_dict"]
    c = ckpt["critic_state_dict"]
    assert a["mlp.0.weight"].shape[1] == PROPRIO + HSCAN, a["mlp.0.weight"].shape
    assert c["mlp.0.weight"].shape[1] == PROPRIO + HSCAN + FOOT_PRIV, c["mlp.0.weight"].shape
    flat = args.flat_pelvis_height * args.hscan_scale

    _fold(a, [(0, PROPRIO)], (PROPRIO, PROPRIO + HSCAN), flat, KICK)
    _fold(c, [(0, PROPRIO), (PROPRIO + HSCAN, PROPRIO + HSCAN + FOOT_PRIV)], (PROPRIO, PROPRIO + HSCAN), flat, KICK)
    # Re-open exploration for the new explosive kick behavior
    if "distribution.std_param" in a:
        a["distribution.std_param"] = torch.clamp(a["distribution.std_param"], min=args.init_std * 0.6, max=args.init_std * 1.4)

    # Fresh Adam moments (shapes changed) but keep param-group structure; learning rate for fine-tuning
    opt = ckpt.get("optimizer_state_dict")
    if isinstance(opt, dict):
        opt["state"] = {}
        for g in opt.get("param_groups", []):
            g["lr"] = args.lr
    ckpt["iter"] = 0
    ckpt["infos"] = {"env_state": {"common_step_counter": 0}}
    args.dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.dst_ckpt)
    print(
        f"[warmstart-kick] {args.src_ckpt} -> {args.dst_ckpt}: actor {PROPRIO + HSCAN}->{a['mlp.0.weight'].shape[1]}, "
        f"critic {PROPRIO + HSCAN + FOOT_PRIV}->{c['mlp.0.weight'].shape[1]} (flat hscan={flat:.3f})"
    )


if __name__ == "__main__":
    main()
