"""Tier 4 Real-World E2E Application Scenarios (>= 6 scenarios).

Tests full autonomous combat obstacle course completion, legacy paintball
regressions (`paintball_flat` & `paintball_two_level`), independent physical
door breaching/pushing physics, full media & README acceptance, and R5
repository/venv immutability.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import (  # noqa: E402
    COURSE_XML,
    FLAT_XML,
    GIFS_DIR,
    JUSTFILE,
    README_MD,
    REQUIRED_GIFS,
    REQUIRED_TELEMETRY_KEYS,
    REQUIRED_WAYPOINTS,
    RUN_PAINTBALL_PY,
    RUN_SOLDIER_COURSE_PY,
    THIRDPARTY_GROOT,
    THIRDPARTY_UNITREE_ROS,
    TWO_LEVEL_XML,
    audit_gndm_code_zero_cheat_forces,
    check_step_invariants,
    compose_g1_with_scene,
    git_status_lines,
    run_cli,
    run_door_striker_probe,
    validate_gif_file,
)


def _run_headless_router_rollout(
    scene_xml: Path,
    spawn_xyz: tuple[float, float, float],
    spawn_yaw: float,
    config_rel_path: str,
    n_steps: int = 300,
) -> float:
    """Run an isolated headless MuJoCo + StairPolicyRouter rollout with zero cheat forces."""
    from policies.offhand_manipulator import OffhandManipulator
    from policies.stair_policy_router import BODY_29_MUJOCO_NAMES, StairPolicyRouter

    with tempfile.TemporaryDirectory() as tmp:
        sx, sy, _ = spawn_xyz
        xml_path = compose_g1_with_scene(
            scene_xml,
            Path(tmp) / "g1_rollout.xml",
            spawn_xyz=(sx, sy, 0.78),
            spawn_yaw=spawn_yaw,
            with_rifle=True,
        )
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)

        router = StairPolicyRouter(
            model,
            config_path=REPO_ROOT / config_rel_path,
            rifle_pose_path=REPO_ROOT / "sim" / "configs" / "rifle_stance_pose.yaml",
        )
        qadr = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        vadr = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        def_legs = list(router.cfg["policy"]["default_leg_angles"])
        def_upper = list(router.cfg["policy"].get("default_upper_angles", [0.0] * 17))
        q_nom = np.array(def_legs + def_upper, dtype=np.float64)
        data.qpos[qadr] = q_nom
        mujoco.mj_forward(model, data)

        manip = OffhandManipulator(model)
        router.attach_offhand_manipulator(manip)

        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        dt = float(model.opt.timestep)
        min_z = float(data.xpos[pelvis_id, 2])

        for _ in range(n_steps):
            pd_stand = 100.0 * (q_nom - data.qpos[qadr]) - 4.0 * data.qvel[vadr]
            torques = router.blend_torques(data, pd_stand, dt)
            if not np.all(np.isfinite(torques)):
                raise AssertionError("StairPolicyRouter produced non-finite torques")
            data.ctrl[:29] = torques
            mujoco.mj_step(model, data)
            check_step_invariants(data)
            min_z = min(min_z, float(data.xpos[pelvis_id, 2]))
        return min_z


class TestTier4Scenarios(unittest.TestCase):
    """6 comprehensive end-to-end real-world application scenarios."""

    def test_s01_full_combat_obstacle_course_autonomous_completion(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            telemetry_path = Path(tmp) / "course_telemetry.json"
            res = run_cli(
                [
                    str(RUN_SOLDIER_COURSE_PY),
                    "--scene",
                    "combat_obstacle_course",
                    "--no-band",
                    "--headless",
                    "--telemetry-out",
                    str(telemetry_path),
                ],
                timeout=300,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"run_soldier_course.py failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )
            self.assertTrue(telemetry_path.exists(), "Telemetry JSON was not written")
            summary = json.loads(telemetry_path.read_text(encoding="utf-8"))
            for key in REQUIRED_TELEMETRY_KEYS:
                self.assertIn(key, summary, f"Missing telemetry field '{key}'")

            self.assertTrue(summary["completed"], f"Course not marked completed: {summary}")
            self.assertFalse(summary["fell"], f"Robot fell during course: {summary}")
            self.assertGreaterEqual(float(summary["min_pelvis_z_m"]), 0.45)
            self.assertEqual(float(summary["max_abs_qfrc_applied"]), 0.0, "Cheat qfrc_applied detected!")
            self.assertEqual(float(summary["max_abs_xfrc_applied"]), 0.0, "Cheat xfrc_applied detected!")
            self.assertGreaterEqual(float(summary["hand_door_max_force_n"]), 5.0)
            self.assertGreaterEqual(float(summary["hand_door_max_angle_rad"]), 1.0)
            self.assertGreaterEqual(float(summary["foot_door_max_force_n"]), 30.0)
            self.assertGreaterEqual(float(summary["foot_door_max_angle_rad"]), 1.0)
            self.assertGreaterEqual(int(summary["shots_fired"]), 1)
            self.assertGreaterEqual(int(summary["targets_hit"]), 1)
            self.assertGreater(float(summary["duration_s"]), 2.0)

            reached = set(summary["waypoints_reached"])
            for wp in REQUIRED_WAYPOINTS:
                self.assertIn(wp, reached, f"Course rollout missed waypoint '{wp}' (reached={summary['waypoints_reached']})")

    def test_s02_legacy_paintball_flat_headless_regression(self) -> None:
        self.assertTrue(FLAT_XML.exists(), f"Missing {FLAT_XML}")
        min_z = _run_headless_router_rollout(
            FLAT_XML,
            spawn_xyz=(-14.2, -1.0, 0.90),
            spawn_yaw=0.0,
            config_rel_path="sim/configs/gndm_unified_policy_config.yaml",
            n_steps=400,
        )
        self.assertGreaterEqual(min_z, 0.50, f"G1 fell in paintball_flat regression (min_z={min_z:.3f} m)")

    def test_s03_legacy_paintball_two_level_stairs_and_ramp_regression(self) -> None:
        self.assertTrue(TWO_LEVEL_XML.exists(), f"Missing {TWO_LEVEL_XML}")
        for spawn_name, spawn_xyz in (("stairs", (-11.2, 4.6, 0.90)), ("ramp", (0.0, 4.8, 0.90))):
            min_z = _run_headless_router_rollout(
                TWO_LEVEL_XML,
                spawn_xyz=spawn_xyz,
                spawn_yaw=0.0,
                config_rel_path="sim/configs/stair_policy_config.yaml",
                n_steps=250,
            )
            self.assertGreaterEqual(
                min_z,
                0.50,
                f"G1 fell in paintball_two_level ({spawn_name}) regression (min_z={min_z:.3f} m)",
            )

    def test_s04_physical_door_breach_and_push_physics_verification(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        hand_res = run_door_striker_probe(COURSE_XML, "door_hand", motor_force_n=25.0, striker_mass_kg=3.0)
        self.assertGreater(hand_res["peak_force_n"], 5.0)
        self.assertGreaterEqual(hand_res["max_angle_rad"], 1.0)

        nudge_res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=10.0, striker_mass_kg=3.5)
        self.assertLess(nudge_res["max_angle_rad"], 0.25)

        kick_res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=130.0, striker_mass_kg=4.5)
        self.assertGreaterEqual(kick_res["peak_force_n"], 30.0)
        self.assertGreaterEqual(kick_res["max_angle_rad"], 1.0)

    def test_s05_media_gifs_and_readme_acceptance(self) -> None:
        readme_text = README_MD.read_text(encoding="utf-8")
        for gname in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / gname)
            self.assertGreaterEqual(info["n_frames"], 15, f"{gname} needs >= 15 frames")
            self.assertGreater(info["min_rgb_std"], 2.0, f"{gname} has blank frame")
            self.assertGreater(info["max_frame_diff"], 1.0, f"{gname} lacks motion")
            self.assertIn(f"docs/assets/gifs/{gname}", readme_text)
        low = readme_text.lower()
        self.assertIn("general soldier", low)
        self.assertIn("combat_obstacle_course", low)
        self.assertIn("qfrc_applied", low)
        self.assertIn("xfrc_applied", low)

    def test_s06_r5_repository_and_venv_immutability_acceptance(self) -> None:
        groot_lines = [ln for ln in git_status_lines(THIRDPARTY_GROOT) if "__pycache__" not in ln and not ln.endswith(".pyc")]
        self.assertEqual(groot_lines, [], f"thirdparty/GR00T-WholeBodyControl modified: {groot_lines}")
        self.assertEqual(git_status_lines(THIRDPARTY_UNITREE_ROS), [], "thirdparty/unitree_ros modified")
        violations = audit_gndm_code_zero_cheat_forces()
        self.assertEqual(violations, [], f"Cheat-force violations in GNDM codebase: {violations}")
        just_text = JUSTFILE.read_text(encoding="utf-8")
        for recipe in ("paintball-sim", "paintball-rifle", "paintball-unified", "generate-scenes"):
            self.assertIn(recipe, just_text)


if __name__ == "__main__":
    unittest.main()
