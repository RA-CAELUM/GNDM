#!/usr/bin/env python3
"""Generate Group B CQB MotionBricks clips locally via Kimodo-G1-RP-v1 (excluding reload):
  - lean_peek_left.csv
  - lean_peek_right.csv
  - kneel_shoot.csv
  - slide_to_cover.csv
"""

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
    (
        "lean_peek_left",
        4.0,
        "A person stands with knees slightly bent behind cover, then leans their upper body and head out to the left while keeping their feet planted and extends both arms forward to aim a handgun, then leans smoothly back upright.",
    ),
    (
        "lean_peek_right",
        4.0,
        "A person stands with knees slightly bent behind cover, then leans their upper body and head out to the right while keeping their feet planted and extends both arms forward to aim a handgun, then leans smoothly back upright.",
    ),
    (
        "kneel_shoot",
        4.5,
        "A person jogging forward smoothly drops down onto one knee in a stable kneeling stance while aiming a handgun forward with both hands extended, holds steady, then stands back up into a ready stance.",
    ),
    (
        "slide_to_cover",
        4.5,
        "A person sprints forward fast, then drops into a low athletic slide forward on one knee and shin into a low crouch behind cover while keeping their hands close to their chest.",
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
        torch.manual_seed(100 + idx)
        out = model(prompts=[prompt], num_frames=[nf], num_denoising_steps=50, post_processing=False)
        qpos = converter.dict_to_qpos(out, device)
        csv_path = OUT_DIR / f"{name}.csv"
        converter.save_csv(qpos, str(csv_path))
        print(f"  [{idx}/{len(CLIPS)}] saved {csv_path.name} ({nf}f, {time.time()-t1:.1f}s)", flush=True)

    print(f"[Kimodo-G1 Group B] Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
