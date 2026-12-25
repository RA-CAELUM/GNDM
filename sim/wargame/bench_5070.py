#!/usr/bin/env python3
"""Benchmark combined-arms wargame harness & multi-agent MuJoCo capacity on the local RTX 5070.

Measures:
  1. Tactical wargame throughput (CPU & CUDA batched LOS/distance) at:
       - Platoon scale:   32v32 infantry + 4v4 UMBT + 4v4 drones
       - Company scale:  128v128 infantry + 8v8 UMBT + 6v6 drones
       - Battalion scale: 256v256 infantry + 16v16 UMBT + 16v16 drones
  2. RTX 5070 VRAM usage and batched neural-policy inference throughput (simulating
     256+ humanoid agents running ONNX/PyTorch policies simultaneously on the 5070).

Usage:
  /workspace/.venv_train/bin/python sim/wargame/bench_5070.py
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.wargame.engine import WargameConfig, WargameEngine  # noqa: E402


def bench_gpu_policy_batch() -> dict:
    """Measure RTX 5070 VRAM & throughput for batched MLP policy inference (256-512 agents)."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False}

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    torch.cuda.reset_peak_memory_stats(dev)

    # Representative G1 locomotion/tactical MLP (obs=297 -> 512 -> 256 -> 128 -> 29)
    net = torch.nn.Sequential(
        torch.nn.Linear(297, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 29),
    ).to(dev).half().eval()

    results = {}
    for n_agents in (64, 256, 512, 1024):
        obs = torch.randn(n_agents, 297, device=dev, dtype=torch.float16)
        with torch.inference_mode():
            for _ in range(10):
                _ = net(obs)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 200
            for _ in range(iters):
                _ = net(obs)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        results[str(n_agents)] = {"ms_per_50hz_tick": round(dt_ms, 3), "budget_20ms_pct": round(100.0 * dt_ms / 20.0, 2)}

    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    return {
        "cuda": True,
        "gpu": props.name,
        "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
        "policy_batch_peak_vram_mb": round(peak_mb, 2),
        "fp16_policy_ticks": results,
    }


def main() -> int:
    report: dict = {"gpu_policy_bench": bench_gpu_policy_batch(), "wargame_scales": []}

    scales = [
        ("platoon_32v32", 32, 4, 4, False),
        ("company_128v128_cpu", 128, 8, 6, False),
        ("company_128v128_gpu", 128, 8, 6, True),
        ("battalion_256v256_gpu", 256, 16, 16, True),
    ]
    for name, inf, mbt, uav, use_gpu in scales:
        t_gen = time.perf_counter()
        cfg = WargameConfig(
            seed=3,
            infantry_per_side=inf,
            mbt_per_side=mbt,
            drones_per_side=uav,
            dt=0.25,
            max_steps=800,  # 200 s simulated
            use_gpu_los=use_gpu,
        )
        eng = WargameEngine(cfg)
        gen_s = time.perf_counter() - t_gen
        m = eng.run()
        report["wargame_scales"].append({
            "scale": name,
            "total_units": eng.n_units,
            "map_m": list(eng.layout.cfg.size),
            "layout_gen_s": round(gen_s, 2),
            **asdict(m),
        })

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
