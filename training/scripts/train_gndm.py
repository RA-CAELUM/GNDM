#!/usr/bin/env python3
"""Entrypoint that registers GNDM-Paintball-* tasks and delegates to mjlab's train/play CLI.

Examples:
    # Train unified decoupled policy (12-DOF perceptive legs + 17-DOF analytical rifle aim)
    python training/scripts/train_gndm.py train \
        GNDM-Paintball-Decoupled-G1-v0 \
        --env.scene.num-envs 1024 \
        --agent.max-iterations 3000

    # Play / visualize a trained checkpoint in mjlab's viewer
    python training/scripts/train_gndm.py play \
        GNDM-Paintball-Decoupled-G1-v0 \
        --checkpoint-file training/logs/rsl_rl/gndm_g1_paintball_decoupled/<run>/model_3000.pt
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "play", "list"):
        print(__doc__)
        sys.exit(2)

    mode = sys.argv[1]
    remaining = sys.argv[2:]

    # Register GNDM custom tasks before mjlab parses CLI args
    from gndm_train import register_gndm_tasks

    register_gndm_tasks()

    # Keep RL logs neatly inside training/logs/ instead of repo root
    logs_root = TRAINING_DIR / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    os.chdir(TRAINING_DIR)

    if mode == "list":
        from mjlab.tasks.registry import list_tasks

        for tid in sorted(list_tasks()):
            if "G1" in tid or "GNDM" in tid:
                print(tid)
        return

    sys.argv = [f"mjlab-{mode}", *remaining]
    if mode == "train":
        from mjlab.scripts.train import main as mjlab_train_main

        mjlab_train_main()
    else:
        from mjlab.scripts.play import main as mjlab_play_main

        mjlab_play_main()


if __name__ == "__main__":
    main()
