#!/usr/bin/env python3
"""Generate 5 Unitree G1 Tactical/CQB Mocap Clips locally via NVIDIA Kimodo-G1-RP-v1.

Runs 100% locally on the RTX 5070 with `TEXT_ENCODER_DEVICE=cpu` (< 3 GB VRAM).
Outputs standard 30 Hz Unitree G1 MuJoCo qpos CSVs into `sim/weapons/kimodo_clips/`.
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
        "cqb_chest_tuck_unfold",
        5.0,
        "A person walks forward holding a handgun with both hands tucked tightly against the center of their chest with elbows close to their ribs, then steps sideways and smoothly extends both arms forward to aim the handgun straight ahead, then pulls it back tight to their chest.",
    ),
    (
        "crouch_peek_cover",
        5.0,
        "A person jogs forward in a low crouch holding a pistol close to their chest with both hands, pauses behind waist-high cover, rises slightly to extend both arms forward and aim the pistol over the cover, then ducks back down low.",
    ),
    (
        "corner_pie_aim",
        5.0,
        "A person sidesteps smoothly in a half-arc to the right while keeping knees slightly bent and aiming a handgun with both hands extended in front of their chest.",
    ),
    (
        "one_hand_sprint_aim",
        5.0,
        "A person runs forward fast holding a pistol in their right hand while swinging their left arm naturally for balance, turning their right arm and wrist smoothly to aim the pistol to the left and right while continuing to run forward.",
    ),
    (
        "duck_dodge_pistol",
        4.5,
        "A person jogging forward suddenly ducks their head and torso sharply to the side to dodge a ball while keeping a pistol held safely near their chest with their right hand, then recovers smoothly and aims forward with both hands.",
    ),
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Kimodo-G1] Loading Kimodo-G1-RP-v1 (device={device}, text_encoder=cpu)...", flush=True)
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)
    print(f"[Kimodo-G1] Loaded Kimodo-G1-RP-v1 in {time.time()-t0:.1f}s!", flush=True)

    for idx, (name, dur_s, prompt) in enumerate(CLIPS, 1):
        t1 = time.time()
        num_frames = int(round(dur_s * model.fps))
        print(f"  [{idx}/{len(CLIPS)}] Generating {name} ({dur_s}s, {num_frames}f)...", flush=True)
        torch.manual_seed(42 + idx)
        out = model(
            prompts=[prompt],
            num_frames=[num_frames],
            num_denoising_steps=50,
            post_processing=False,
        )
        qpos = converter.dict_to_qpos(out, device)
        csv_path = OUT_DIR / f"{name}.csv"
        converter.save_csv(qpos, str(csv_path))
        print(f"      -> saved {csv_path.name} ({time.time()-t1:.1f}s)", flush=True)

    print(f"[Kimodo-G1] All {len(CLIPS)} clips generated in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
