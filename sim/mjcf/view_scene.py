#!/usr/bin/env python3
"""Launch a generated MJCF paintball scene in the interactive MuJoCo viewer."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer


SCENES_DIR = Path(__file__).resolve().parent / "scenes"
ALIASES = {
    "skylight": SCENES_DIR / "skylight.xml",
    "flat": SCENES_DIR / "paintball_flat.xml",
    "two-level": SCENES_DIR / "paintball_two_level.xml",
    "two_level": SCENES_DIR / "paintball_two_level.xml",
    "course": SCENES_DIR / "combat_obstacle_course.xml",
    "santa-clara": SCENES_DIR / "siege_of_santa_clara.xml",
    "training-complex": SCENES_DIR / "training_complex.xml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Open an MJCF paintball scene in MuJoCo viewer.")
    parser.add_argument(
        "scene",
        nargs="?",
        default="flat",
        help="Scene name ('flat', 'two-level') or path to an .xml file",
    )
    args = parser.parse_args()

    scene_path = ALIASES.get(args.scene, Path(args.scene))
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene not found: {scene_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    print(f"[INFO] Loaded {scene_path} (ngeom={model.ngeom}, nsite={model.nsite}, nhfield={model.nhfield})")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 1.5]
        viewer.cam.distance = 32.0
        viewer.cam.elevation = -32.0
        viewer.cam.azimuth = -135.0
        if scene_path == ALIASES["skylight"]:
            viewer.cam.lookat[:] = [0, 0, 7]
            viewer.cam.distance = 17
            viewer.cam.elevation = -8
            viewer.cam.azimuth = 38
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
