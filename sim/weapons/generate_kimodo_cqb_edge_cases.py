#!/usr/bin/env python3
"""Generate 12 real-world CQB edge-case Unitree G1 clips locally via Kimodo-G1-RP-v1 (~75 s on 5070)."""

from __future__ import annotations

import os
from pathlib import Path
import time
import torch

os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")

from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.model.load_model import load_model

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_clips"

CLIPS = [
    # 1-2. Fixed punchy tall-wall corner leans (short, strong physical lean prompt!)
    (
        "wall_tall_lean_left",
        3.5,
        "A person keeps their feet planted and leans their torso and head far out to the left side to peek around a corner while pointing both hands forward, then leans back upright.",
    ),
    (
        "wall_tall_lean_right",
        3.5,
        "A person keeps their feet planted and leans their torso and head far out to the right side to peek around a corner while pointing both hands forward, then leans back upright.",
    ),
    # 3. Left-corner cross-body / off-side peek
    (
        "left_corner_offside_peek",
        4.0,
        "A person steps slightly left and leans their upper body left while bringing both hands across to their left shoulder line to aim forward around a left corner, then pulls back.",
    ),
    # 4. Narrow corridor compression (high-ready)
    (
        "corridor_tight_high_ready",
        4.0,
        "A person walks briskly forward through a very narrow gap with elbows glued tight to their ribs and both hands held upright close against the center of their chest.",
    ),
    # 5. Doorway / corner slice
    (
        "doorway_corner_slice",
        4.5,
        "A person sidesteps smoothly in a tight curved arc around a corner with knees bent, keeping hands tucked to their chest at first and then extending both arms forward to aim as they round the corner.",
    ),
    # 6-7. Hard sprint cuts / jukes (L & R) to break lead aim
    (
        "sprint_hard_cut_left",
        3.5,
        "A person sprinting forward fast plants their right foot hard and cuts sharply 90 degrees to the left at high speed while keeping their right hand near their chest.",
    ),
    (
        "sprint_hard_cut_right",
        3.5,
        "A person sprinting forward fast plants their left foot hard and cuts sharply 90 degrees to the right at high speed while keeping their right hand near their chest.",
    ),
    # 8. Near-miss flinch & snap-back
    (
        "near_miss_flinch_back",
        3.0,
        "A person aiming forward suddenly flinches their head and shoulders sharply back and takes a quick defensive half-step backward while tucking their hands to their chest, then recovers.",
    ),
    # 9. Fast 180-degree threat pivot with tucked retention
    (
        "pivot_180_threat",
        3.5,
        "A person jogging forward suddenly pulls both hands tight to their chest, pivots 180 degrees quickly on the balls of their feet, and extends both arms forward to aim in the opposite direction.",
    ),
    # 10. Low-head breakout sprint from cover
    (
        "low_head_cover_breakout",
        4.0,
        "A person crouched low behind cover explodes forward into a fast sprint while keeping their head and torso hunched low for the first several steps.",
    ),
    # 11. Sprint straight into snap-kneel burst
    (
        "sprint_to_snap_kneel",
        4.0,
        "A person sprinting forward brakes abruptly in two quick steps and drops smoothly onto one knee while extending both arms forward to aim steady straight ahead.",
    ),
    # 12. Retreating covering fire into cover tuck
    (
        "backpedal_fire_to_tuck",
        4.0,
        "A person backpedals briskly while keeping both arms extended forward aiming ahead, then turns sideways and tucks both hands tightly against their chest behind cover.",
    ),
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)

    for idx, (name, dur_s, prompt) in enumerate(CLIPS, 1):
        t1 = time.time()
        nf = int(round(dur_s * model.fps))
        torch.manual_seed(300 + idx)
        out = model(prompts=[prompt], num_frames=[nf], num_denoising_steps=50, post_processing=False)
        qpos = converter.dict_to_qpos(out, device)
        csv_path = OUT_DIR / f"{name}.csv"
        converter.save_csv(qpos, str(csv_path))
        print(f"  [{idx:2d}/{len(CLIPS)}] saved {csv_path.name} ({nf}f, {time.time()-t1:.1f}s)", flush=True)

    print(f"[Kimodo-G1 Edge Cases] All {len(CLIPS)} clips generated in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
