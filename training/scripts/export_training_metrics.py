#!/usr/bin/env python3
"""Export RSL-RL TensorBoard scalars of one or more runs into a per-iteration CSV (+ JSON summary).

Used to keep a durable, plottable record of training progression (e.g. for the training-progression GIF)
next to the intermediate `model_*.pt` checkpoints under `training/logs/rsl_rl/<experiment>/<run>/`.

Example (General Soldier kick, stage 1 + stage 2 concatenated by iteration):
    .venv_train/bin/python training/scripts/export_training_metrics.py \
        training/logs/rsl_rl/gndm_g1_soldier_kick/<stage1_run> \
        training/logs/rsl_rl/gndm_g1_soldier_kick/<stage2_run> \
        --out training/logs/soldier_kick_progression.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DEFAULT_TAGS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/kick/min_strike_dist",
    "Metrics/kick/toe_target_dist",
    "Episode_Reward/kick_toe_reach_fine",
    "Episode_Reward/kick_toe_reach_coarse",
    "Episode_Reward/kick_chamber_lift",
    "Episode_Reward/kick_single_support",
    "Episode_Reward/kick_strike_speed",
    "Episode_Reward/kick_home_position",
    "Episode_Reward/kick_heading_hold",
    "Episode_Termination/fell_over",
    "Episode_Termination/pelvis_low",
    "Loss/value_function",
    "Loss/surrogate",
    "Policy/mean_noise_std",
)


def _load_run(run_dir: Path, tags: tuple[str, ...]) -> dict[int, dict[str, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows: dict[int, dict[str, float]] = {}
    for ev_file in sorted(run_dir.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(ev_file), size_guidance={"scalars": 0})
        ea.Reload()
        avail = set(ea.Tags().get("scalars", []))
        for tag in tags:
            if tag not in avail:
                continue
            for e in ea.Scalars(tag):
                rows.setdefault(int(e.step), {})[tag] = float(e.value)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path, help="run directories (later runs override equal iterations)")
    ap.add_argument("--out", type=Path, required=True, help="output CSV path (a .summary.json is written next to it)")
    ap.add_argument("--tags", nargs="*", default=list(DEFAULT_TAGS))
    args = ap.parse_args()

    tags = tuple(args.tags)
    merged: dict[int, dict[str, float]] = {}
    sources: dict[int, str] = {}
    for rd in args.run_dirs:
        for it, vals in _load_run(rd, tags).items():
            merged.setdefault(it, {}).update(vals)
            sources[it] = rd.name
    if not merged:
        print("[export_training_metrics] no scalars found")
        return 1

    present = [t for t in tags if any(t in v for v in merged.values())]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "run", *present])
        for it in sorted(merged):
            w.writerow([it, sources[it], *[merged[it].get(t, "") for t in present]])

    its = sorted(merged)
    summary = {
        "runs": [str(r) for r in args.run_dirs],
        "iterations": [its[0], its[-1]],
        "n_rows": len(its),
        "first": {t: merged[its[0]].get(t) for t in present},
        "last": {t: merged[its[-1]].get(t) for t in present},
        "checkpoints": sorted(str(p) for rd in args.run_dirs for p in rd.glob("model_*.pt")),
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[export_training_metrics] wrote {args.out} ({len(its)} iterations, {len(present)} metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
