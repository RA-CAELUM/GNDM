#!/usr/bin/env python3
"""Generate 8 high-speed agile CQB locomotion Kimodo-G1 clips for Path 2 Dynamic AMP training.

Runs locally on the RTX 5070 with `TEXT_ENCODER_DEVICE=cpu` (< 3 GB VRAM).
Outputs 30 Hz Unitree G1 MuJoCo qpos CSVs into `sim/weapons/kimodo_agile_amp/`.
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
OUT_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_agile_amp"

CLIPS = [
    ("agile_sprint_fast_fwd", 4.5, "An athletic person sprints forward quickly with crisp knee drive, balanced upright torso, and smooth rhythmic strides."),
    ("agile_sprint_cut_left", 4.5, "An athletic person runs forward fast, plants their right foot firmly, and makes a sharp agile 90-degree cut to the left while staying balanced."),
    ("agile_sprint_cut_right", 4.5, "An athletic person runs forward fast, plants their left foot firmly, and makes a sharp agile 90-degree cut to the right while staying balanced."),
    ("agile_sprint_to_stop_aim", 4.5, "A tactical operator sprints forward fast, decelerates smoothly over two steps into a balanced athletic bent-knee shooting stance, and holds steady."),
    ("agile_fast_strafe_left", 4.5, "A tactical operator sidesteps quickly to the left in an athletic bent-knee stance while keeping their chest facing straight ahead and head level."),
    ("agile_fast_strafe_right", 4.5, "A tactical operator sidesteps quickly to the right in an athletic bent-knee stance while keeping their chest facing straight ahead and head level."),
    ("agile_backpedal_aim", 4.5, "A tactical operator backpedals smoothly backward with quick athletic steps, knees bent and torso upright while facing forward."),
    ("agile_crouch_walk_fwd", 4.5, "A tactical operator walks forward smoothly in a low athletic crouch with knees deeply bent, keeping their head and pelvis level without bobbing."),
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Kimodo-Agile-AMP] Loading Kimodo-G1-RP-v1 (device={device}, text_encoder=cpu)...", flush=True)
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)
    print(f"[Kimodo-Agile-AMP] Loaded in {time.time() - t0:.1f}s!", flush=True)

    for idx, (name, dur_s, prompt) in enumerate(CLIPS, 1):
        csv_path = OUT_DIR / f"{name}.csv"
        if csv_path.exists():
            print(f"  [{idx}/{len(CLIPS)}] Skipping existing {csv_path.name}", flush=True)
            continue
        t1 = time.time()
        num_frames = int(round(dur_s * model.fps))
        print(f"  [{idx}/{len(CLIPS)}] Generating {name} ({dur_s}s, {num_frames}f)...", flush=True)
        torch.manual_seed(100 + idx)
        out = model(
            prompts=[prompt],
            num_frames=[num_frames],
            num_denoising_steps=50,
            post_processing=False,
        )
        qpos = converter.dict_to_qpos(out, device)
        converter.save_csv(qpos, str(csv_path))
        print(f"      -> saved {csv_path.name} ({time.time() - t1:.1f}s)", flush=True)

    print(f"[Kimodo-Agile-AMP] Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
