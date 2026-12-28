#!/usr/bin/env python3
"""Generate 7 physical-cover Unitree G1 clips for different wall types via Kimodo-G1-RP-v1.

Covers:
  - Tall vertical wall / corner (1.85 m):
      1. wall_tall_brake_plant      (hard sprint -> sharp brake & plant behind tall wall)
      2. wall_tall_lean_left        (planted behind tall wall -> lean head/shoulders past left edge -> snap back)
      3. wall_tall_lean_right       (planted behind tall wall -> lean head/shoulders past right edge -> snap back)
      4. wall_tall_pushoff_breakout (push off tall wall with hand/foot into explosive sprint)
  - Waist-high wall / box (0.95 m):
      5. wall_waist_pop_peek        (hidden low behind waist-high box -> pop up over top lip to aim -> drop back down)
      6. wall_waist_brace_shoot     (crouched/kneeling behind waist-high wall, bracing steady over top edge to aim)
  - Low barrier / emergency cover entry:
      7. wall_low_dive_cover        (sprinting in open -> sharp athletic lunge/drop low into tight crouch behind cover)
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
        "wall_tall_brake_plant",
        4.0,
        "A person sprints forward fast, then brakes sharply by planting both feet and turning their shoulder tight against a tall vertical wall for cover while pulling both hands tightly against their chest.",
    ),
    (
        "wall_tall_lean_left",
        4.0,
        "A person stands pressed closely behind a tall wall with knees bent and hands near their chest, then leans only their upper torso and head out past the left corner edge while extending both arms forward to aim a handgun, then snaps smoothly back behind the wall.",
    ),
    (
        "wall_tall_lean_right",
        4.0,
        "A person stands pressed closely behind a tall wall with knees bent and hands near their chest, then leans only their upper torso and head out past the right corner edge while extending both arms forward to aim a handgun, then snaps smoothly back behind the wall.",
    ),
    (
        "wall_tall_pushoff_breakout",
        3.5,
        "A person crouched tightly behind a tall wall places one hand briefly near the wall to push off and explodes forward into a fast athletic sprint.",
    ),
    (
        "wall_waist_pop_peek",
        4.5,
        "A person hides completely crouched low behind a waist-high box with elbows tucked to their ribs, then rises smoothly to extend both arms forward over the top edge of the box to aim a handgun, then drops quickly back down into a low hidden crouch.",
    ),
    (
        "wall_waist_brace_shoot",
        4.5,
        "A person drops onto one knee behind a waist-high barrier, leans slightly forward to brace both arms steady over the top of the barrier while aiming a handgun level ahead, then pulls back low.",
    ),
    (
        "wall_low_dive_cover",
        4.0,
        "A person jogging across an open space suddenly lunges low and sideways into a tight crouched shelter behind a low barrier while keeping their right hand close to their chest.",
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
        torch.manual_seed(200 + idx)
        out = model(prompts=[prompt], num_frames=[nf], num_denoising_steps=50, post_processing=False)
        qpos = converter.dict_to_qpos(out, device)
        csv_path = OUT_DIR / f"{name}.csv"
        converter.save_csv(qpos, str(csv_path))
        print(f"  [{idx}/{len(CLIPS)}] saved {csv_path.name} ({nf}f, {time.time()-t1:.1f}s)", flush=True)

    print(f"[Kimodo-G1 Wall Cover] All {len(CLIPS)} clips generated in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
