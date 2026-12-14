#!/usr/bin/env python3
"""Expand an RSL-RL checkpoint's actor/critic input observation dimension by zero-padding new columns.

Preserves 100% of the pre-trained policy's exact behavior at iteration 0 when adding new
observation channels (e.g., `290 -> 292` for `lean_cmd` + `jump_cmd` on top of Run 6c).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _expand_module_state(sd: dict[str, torch.Tensor], add_dims: int) -> None:
    for key, val in list(sd.items()):
        if key == "obs_normalizer._mean":
            sd[key] = torch.cat([val, torch.zeros((val.shape[0], add_dims), dtype=val.dtype)], dim=1)
        elif key in ("obs_normalizer._var", "obs_normalizer._std"):
            sd[key] = torch.cat([val, torch.ones((val.shape[0], add_dims), dtype=val.dtype)], dim=1)
        elif key == "mlp.0.weight":
            sd[key] = torch.cat([val, torch.zeros((val.shape[0], add_dims), dtype=val.dtype)], dim=1)


def _expand_optimizer_state(opt_sd: dict, old_dims: tuple[int, int], add_dims: int) -> None:
    state = opt_sd.get("state", {})
    for _pid, pstate in state.items():
        for mkey in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            t = pstate.get(mkey)
            if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[1] in old_dims:
                pstate[mkey] = torch.cat([t, torch.zeros((t.shape[0], add_dims), dtype=t.dtype)], dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_ckpt", type=Path)
    parser.add_argument("dst_ckpt", type=Path)
    parser.add_argument("--add-dims", type=int, default=2)
    args = parser.parse_args()

    ckpt = torch.load(args.src_ckpt, map_location="cpu", weights_only=False)
    old_actor_dim = int(ckpt["actor_state_dict"]["mlp.0.weight"].shape[1])
    old_critic_dim = int(ckpt["critic_state_dict"]["mlp.0.weight"].shape[1])

    _expand_module_state(ckpt["actor_state_dict"], args.add_dims)
    _expand_module_state(ckpt["critic_state_dict"], args.add_dims)
    if "optimizer_state_dict" in ckpt and isinstance(ckpt["optimizer_state_dict"], dict):
        _expand_optimizer_state(ckpt["optimizer_state_dict"], (old_actor_dim, old_critic_dim), args.add_dims)

    args.dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.dst_ckpt)
    print(
        f"[warmstart] Expanded {args.src_ckpt.name} -> {args.dst_ckpt} "
        f"(actor {old_actor_dim}->{old_actor_dim + args.add_dims}, "
        f"critic {old_critic_dim}->{old_critic_dim + args.add_dims})"
    )


if __name__ == "__main__":
    main()
