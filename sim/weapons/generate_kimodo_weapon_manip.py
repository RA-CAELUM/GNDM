#!/usr/bin/env python3
"""Generate Native Kimodo-G1 Pistol Slide-Rack & Regrasp Clips locally on RTX 5070.

Outputs 30 Hz Unitree G1 MuJoCo qpos CSVs into `sim/weapons/kimodo_clips/` for
whole-body + bimanual arm motion generation (paired with SONIC + GRASP-TO / Tactile-GRU fingers!).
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
        "pistol_slide_rack_overhand",
        4.5,
        "A person stands balanced holding a handgun in their right hand in front of their chest, brings their left hand up over the top of the handgun slide, grips the slide and pulls it sharply back toward their chest while pushing their right hand slightly forward, releases the slide, then brings both hands back together into a steady two-handed aiming stance.",
    ),
    (
        "pistol_tap_rack_aim",
        5.0,
        "A person aiming a handgun with two hands pulls the handgun close to their chest, taps the bottom of the pistol grip with their left palm, reaches over the top of the pistol with their left hand to pull the slide back and release it, then extends both arms forward to aim the handgun straight ahead.",
    ),
    (
        "pistol_1h_to_2h_regrasp",
        4.0,
        "A person walking forward holds a pistol in their right hand with their left arm out to the side, then smoothly brings their left hand in from the side to wrap around the front of the handgun into a stable two-handed aiming stance.",
    ),
    (
        "pistol_crouch_slide_rack",
        4.5,
        "A person crouched low behind cover holds a pistol in their right hand near their chest, reaches over the top with their left hand to pull the pistol slide back and release it, then rises slightly while aiming forward with both hands.",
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
        n_frames = int(round(dur_s * model.fps))
        torch.manual_seed(100 + idx)
        with torch.no_grad():
            out = model(
                prompts=[prompt],
                num_frames=[n_frames],
                num_denoising_steps=50,
                post_processing=False,
            )
        qpos = converter.dict_to_qpos(out, device)
        out_csv = OUT_DIR / f"{name}.csv"
        converter.save_csv(qpos, str(out_csv))
        print(f"Generated {out_csv.name} ({qpos.shape[0]} frames @ 30 Hz) in {time.time()-t1:.1f}s", flush=True)

    print(f"All {len(CLIPS)} Kimodo-G1 weapon-manipulation clips generated in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
