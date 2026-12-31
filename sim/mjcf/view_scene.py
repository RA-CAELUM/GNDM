#!/usr/bin/env python3
"""Launch a generated MJCF scene in the interactive MuJoCo viewer."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer


SCENES_DIR = Path(__file__).resolve().parent / "scenes"
ALIASES = {
    **{p.stem: p for p in (SCENES_DIR / "ringfront").glob("*.xml")},
    "skylight": SCENES_DIR / "skylight.xml",
    "flat": SCENES_DIR / "paintball_flat.xml",
    "two-level": SCENES_DIR / "paintball_two_level.xml",
    "two_level": SCENES_DIR / "paintball_two_level.xml",
    "course": SCENES_DIR / "combat_obstacle_course.xml",
    "ops-compound": SCENES_DIR / "ops_compound.xml",
    "training-complex": SCENES_DIR / "training_complex.xml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Open an MJCF scene in MuJoCo viewer.")
    parser.add_argument(
        "scene",
        nargs="?",
        default="flat",
        help=f"Path to an XML file or one of {', '.join(sorted(ALIASES))}",
    )
    parser.add_argument("--camera", help="Start at a named MJCF camera")
    args = parser.parse_args()

    scene_path = ALIASES.get(args.scene, Path(args.scene))
    if not scene_path.exists():
        raise FileNotFoundError(f"Scene not found: {scene_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    print(f"[INFO] Loaded {scene_path} (ngeom={model.ngeom}, nsite={model.nsite}, nhfield={model.nhfield})")

    camera = args.camera
    if camera is None and scene_path.resolve().parent == SCENES_DIR / "ringfront":
        camera = "overview"
    camera_id = model.camera(camera).id if camera else None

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
        if camera_id is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = camera_id
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
