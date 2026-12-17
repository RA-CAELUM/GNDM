#!/usr/bin/env python3
"""Warm-start an RSL-RL checkpoint for a task whose actor/critic observations gained `--add` trailing dims.

The new first-layer weight columns start at zero and the observation normaliser is extended with mean 0 / std 1,
so the warm-started policy reproduces the source policy exactly until training moves the new weights.
Adam moments are reset (parameter shapes changed); the iteration counter is kept unless `--reset-iter`.

    LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/warmstart_append_obs.py \\
        <src model_N.pt> <dst model_N.pt> --add 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _append(sd: dict[str, torch.Tensor], add: int) -> tuple[int, int]:
    w = sd["mlp.0.weight"]
    n0 = int(w.shape[1])
    sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], add, dtype=w.dtype)], dim=1)
    for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
        if key in sd:
            t = sd[key]
            sd[key] = torch.cat([t, torch.full((*t.shape[:-1], add), fill, dtype=t.dtype)], dim=-1)
    return n0, n0 + add


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src_ckpt", type=Path)
    ap.add_argument("dst_ckpt", type=Path)
    ap.add_argument("--add", type=int, required=True, help="trailing observation dims added to actor AND critic")
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--reset-iter", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.src_ckpt, map_location="cpu", weights_only=False)
    a = _append(ckpt["actor_state_dict"], args.add)
    c = _append(ckpt["critic_state_dict"], args.add)
    opt = ckpt.get("optimizer_state_dict")
    if isinstance(opt, dict):
        opt["state"] = {}
        for g in opt.get("param_groups", []):
            g["lr"] = args.lr
    if args.reset_iter:
        ckpt["iter"] = 0
        ckpt["infos"] = {"env_state": {"common_step_counter": 0}}
    args.dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.dst_ckpt)
    print(f"[warmstart] {args.src_ckpt} -> {args.dst_ckpt}: actor {a[0]}->{a[1]}, critic {c[0]}->{c[1]}, iter {ckpt['iter']}")


if __name__ == "__main__":
    main()
