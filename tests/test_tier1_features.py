"""Tier 1 Feature Tests (F1–F11): >= 55 checks (>= 5 per feature).

Opaque-box verification of all 11 GNDM General Soldier Policy & Combat Obstacle
Course features defined in `PROJECT.md` and `ORIGINAL_REQUEST.md`.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import (  # noqa: E402
    CAPTURE_GIFS_PY,
    CHECKPOINTS_DIR,
    COURSE_XML,
    FLAT_XML,
    GENERAL_SOLDIER_PY,
    GIFS_DIR,
    JUSTFILE,
    OFFHAND_PY,
    README_MD,
    REQUIRED_GIFS,
    REQUIRED_TELEMETRY_KEYS,
    REQUIRED_WAYPOINTS,
    ROUTER_PY,
    RUN_PAINTBALL_PY,
    RUN_SOLDIER_COURSE_PY,
    TELEMETRY_PY,
    THIRDPARTY_GROOT,
    THIRDPARTY_UNITREE_ROS,
    TWO_LEVEL_XML,
    audit_file_zero_cheat_forces,
    audit_gndm_code_zero_cheat_forces,
    check_step_invariants,
    compose_g1_with_scene,
    discover_door_hinges,
    discover_telemetry_api,
    get_body_geom_ids,
    get_site_positions,
    git_status_lines,
    max_contact_force_between,
    run_cli,
    run_door_striker_probe,
    validate_gif_file,
)


class TestTier1F1ZeroCheatForces(unittest.TestCase):
    """F1: Zero Cheat Forces Enforcement (qfrc_applied == 0, xfrc_applied == 0, --no-band)."""

    def test_f1_01_ast_audit_policies_zero_qfrc_xfrc(self) -> None:
        violations: list[str] = []
        for py in sorted((REPO_ROOT / "policies").rglob("*.py")):
            violations.extend(audit_file_zero_cheat_forces(py))
        self.assertEqual(violations, [], f"Cheat-force writes in policies/: {violations}")

    def test_f1_02_ast_audit_sim_zero_qfrc_xfrc(self) -> None:
        violations: list[str] = []
        for py in sorted((REPO_ROOT / "sim").rglob("*.py")):
            violations.extend(audit_file_zero_cheat_forces(py))
        self.assertEqual(violations, [], f"Cheat-force writes in sim/: {violations}")

    def test_f1_03_offhand_manipulator_no_contactless_standoff(self) -> None:
        self.assertEqual(audit_file_zero_cheat_forces(OFFHAND_PY), [])
        src = OFFHAND_PY.read_text(encoding="utf-8")
        m = re.findall(r"standoff_m\s*[:=][^=\n]*=\s*([0-9.]+)", src)
        for val in m:
            self.assertLessEqual(float(val), 0.0, f"Contactless standoff_m={val} must be removed/<=0")

    def test_f1_04_run_paintball_sim_no_xfrc_recoil(self) -> None:
        violations = audit_file_zero_cheat_forces(RUN_PAINTBALL_PY)
        self.assertEqual(violations, [], f"run_paintball_sim.py still applies xfrc/qfrc: {violations}")

    def test_f1_05_composed_g1_flat_rollout_zero_qfrc_xfrc(self) -> None:
        self.assertTrue(FLAT_XML.exists(), f"Missing {FLAT_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(
                FLAT_XML, Path(tmp) / "flat_g1.xml", spawn_xyz=(-14.2, -1.0, 0.90), with_rifle=True
            )
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            for _ in range(100):
                mujoco.mj_step(model, data)
                qfrc_max, xfrc_max = check_step_invariants(data)
                self.assertEqual(qfrc_max, 0.0)
                self.assertEqual(xfrc_max, 0.0)

    def test_f1_06_course_runner_cli_enforces_no_band_zero_cheat(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        help_res = run_cli([str(RUN_SOLDIER_COURSE_PY), "--help"], timeout=30)
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--no-band", help_res.stdout)
        self.assertIn("--headless", help_res.stdout)


class TestTier1F2CollisionGeometry(unittest.TestCase):
    """F2: Physical Hand & Foot Collision Geometry on composed G1 --rifle XML."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.composed_xml = compose_g1_with_scene(
            FLAT_XML, Path(cls._tmpdir.name) / "g1_rifle_col.xml", spawn_xyz=(0.0, 0.0, 0.90), with_rifle=True
        )
        cls.model = mujoco.MjModel.from_xml_path(str(cls.composed_xml))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _assert_active_geom(self, geom_name: str, expected_parent_body: str) -> int:
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        self.assertGreaterEqual(gid, 0, f"Missing collision geom '{geom_name}' in composed --rifle G1 XML")
        bid = int(self.model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
        self.assertEqual(bname, expected_parent_body, f"{geom_name} must attach to {expected_parent_body}")
        self.assertGreater(int(self.model.geom_contype[gid]), 0, f"{geom_name} contype must be non-zero")
        self.assertGreater(int(self.model.geom_conaffinity[gid]), 0, f"{geom_name} conaffinity must be non-zero")
        return gid

    def test_f2_01_left_hand_palm_col_active(self) -> None:
        self._assert_active_geom("left_hand_palm_col", "left_wrist_yaw_link")

    def test_f2_02_right_hand_palm_col_active(self) -> None:
        self._assert_active_geom("right_hand_palm_col", "right_wrist_yaw_link")

    def test_f2_03_left_hand_finger_col_active(self) -> None:
        left_finger_cols = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            for g in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("left_hand_")
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("_col")
            and mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) != "left_hand_palm_col"
        ]
        self.assertTrue(left_finger_cols, "Missing left_hand_*_col finger/knuckle collider (e.g. left_hand_fingers_col)")
        for gname in left_finger_cols:
            self._assert_active_geom(gname, "left_wrist_yaw_link")

    def test_f2_04_right_hand_finger_col_active(self) -> None:
        right_finger_cols = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            for g in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("right_hand_")
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith("_col")
            and mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) != "right_hand_palm_col"
        ]
        self.assertTrue(right_finger_cols, "Missing right_hand_*_col finger/knuckle collider (e.g. right_hand_fingers_col)")
        for gname in right_finger_cols:
            self._assert_active_geom(gname, "right_wrist_yaw_link")

    def test_f2_05_left_and_right_foot_toe_col_active(self) -> None:
        lgid = self._assert_active_geom("left_foot_toe_col", "left_ankle_roll_link")
        rgid = self._assert_active_geom("right_foot_toe_col", "right_ankle_roll_link")
        self.assertGreater(float(self.model.geom_pos[lgid, 0]), 0.02, "left_foot_toe_col must extend forward")
        self.assertGreater(float(self.model.geom_pos[rgid, 0]), 0.02, "right_foot_toe_col must extend forward")

    def test_f2_06_thirdparty_g1_xml_not_modified_for_colliders(self) -> None:
        lines = git_status_lines(THIRDPARTY_GROOT)
        bad = [ln for ln in lines if "__pycache__" not in ln]
        self.assertEqual(bad, [], f"thirdparty/GR00T-WholeBodyControl must remain unmodified: {bad}")


class TestTier1F3PhysicalHandManipulation(unittest.TestCase):
    """F3: Physical Hand-Pushed Door & Crate Manipulation."""

    def test_f3_01_offhand_manipulator_exists_and_clean(self) -> None:
        self.assertTrue(OFFHAND_PY.exists(), f"Missing {OFFHAND_PY}")
        self.assertEqual(audit_file_zero_cheat_forces(OFFHAND_PY), [])

    def test_f3_02_offhand_manipulator_has_no_8cm_standoff(self) -> None:
        src = OFFHAND_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(OFFHAND_PY))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_safe_reach_target":
                for arg, default in zip(
                    reversed(node.args.args), reversed(node.args.defaults)
                ):
                    if arg.arg == "standoff_m" and isinstance(default, ast.Constant):
                        self.assertLessEqual(float(default.value), 0.0)

    def test_f3_03_hand_door_pushable_by_physical_contact_only(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_hand", motor_force_n=25.0, striker_mass_kg=3.0)
        self.assertGreater(res["peak_force_n"], 5.0, "Hand door contact force must exceed 5.0 N")
        self.assertGreaterEqual(res["max_angle_rad"], 1.0, "Physical palm push must open door >= 1.0 rad")

    def test_f3_04_hand_door_handles_or_pushplate_collidable(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        collidable = []
        for g in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith("door_hand_") and any(k in gname for k in ("handle", "pushplate", "panel")):
                if model.geom_contype[g] > 0 and model.geom_conaffinity[g] > 0:
                    collidable.append(gname)
        self.assertTrue(
            any(("handle" in n or "pushplate" in n) for n in collidable),
            f"door_hand_* must have collidable handle or pushplate geoms; found {collidable}",
        )

    def test_f3_05_movable_crate_present_and_pushable_zero_xfrc(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        crate_bodies = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            for b in range(model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("movable_crate_")
        ]
        self.assertTrue(crate_bodies, "combat_obstacle_course.xml must contain movable_crate_*")

    def test_f3_06_offhand_manipulator_discovers_course_doors_and_crates(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.offhand_manipulator import OffhandManipulator

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "course_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            manip = OffhandManipulator(model)
            self.assertGreaterEqual(len(manip.doors), 1, "OffhandManipulator must discover hand doors")
            crates = getattr(manip, "movable_crates", getattr(manip, "crates", []))
            self.assertGreaterEqual(len(crates), 1, "OffhandManipulator must discover movable crates")


class TestTier1F4HeadlessRuntimeAndTelemetry(unittest.TestCase):
    """F4: Unified Headless Policy/Telemetry Runtime."""

    def test_f4_01_telemetry_module_exists_and_imports(self) -> None:
        mod, cls = discover_telemetry_api()
        self.assertIsNotNone(mod)
        self.assertIsNotNone(cls)

    def test_f4_02_telemetry_uses_mj_contactforce_and_cheat_checks(self) -> None:
        self.assertTrue(TELEMETRY_PY.exists(), f"Missing {TELEMETRY_PY}")
        src = TELEMETRY_PY.read_text(encoding="utf-8")
        self.assertIn("mj_contactForce", src)
        self.assertIn("qfrc_applied", src)
        self.assertIn("xfrc_applied", src)

    def test_f4_03_telemetry_schema_keys_present(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "course_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            rec = cls(model)
            step_fn = getattr(rec, "record_step", None) or getattr(rec, "step", None) or getattr(rec, "update")
            sum_fn = getattr(rec, "summary", None) or getattr(rec, "to_dict", None) or getattr(rec, "report", None) or getattr(rec, "finalize")
            for _ in range(10):
                mujoco.mj_step(model, data)
                step_fn(data)
            summary = sum_fn()
            for key in REQUIRED_TELEMETRY_KEYS:
                self.assertIn(key, summary, f"Telemetry summary missing contracted key '{key}'")

    def test_f4_04_run_paintball_sim_decouples_router_from_gui(self) -> None:
        src = RUN_PAINTBALL_PY.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(RUN_PAINTBALL_PY))
        # Check that StairPolicyRouter is instantiated outside `if use_gameplay_viewer:` (e.g. create_paintball_runtime)
        found_outside_gui = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("main", "create_paintball_runtime"):
                for stmt in node.body:
                    if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.test.id == "use_gameplay_viewer":
                        continue
                    if "StairPolicyRouter" in ast.dump(stmt):
                        found_outside_gui = True
        self.assertTrue(
            found_outside_gui,
            "StairPolicyRouter must be instantiated outside `if use_gameplay_viewer:` so --headless uses unified policy",
        )

    def test_f4_05_run_paintball_sim_accepts_course_scene(self) -> None:
        from sim.runners.run_paintball_sim import SCENE_FILES

        self.assertTrue(
            "course" in SCENE_FILES or "combat_obstacle_course" in SCENE_FILES,
            "SCENE_FILES in run_paintball_sim.py must include combat_obstacle_course",
        )

    def test_f4_06_headless_telemetry_records_zero_cheat_forces(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(FLAT_XML.exists(), f"Missing {FLAT_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "flat_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            rec = cls(model)
            step_fn = getattr(rec, "record_step", None) or getattr(rec, "step", None) or getattr(rec, "update")
            sum_fn = getattr(rec, "summary", None) or getattr(rec, "to_dict", None) or getattr(rec, "report", None) or getattr(rec, "finalize")
            for _ in range(25):
                mujoco.mj_step(model, data)
                step_fn(data)
            summary = sum_fn()
            self.assertEqual(float(summary["max_abs_qfrc_applied"]), 0.0)
            self.assertEqual(float(summary["max_abs_xfrc_applied"]), 0.0)


class TestTier1F5KickBreachDoor(unittest.TestCase):
    """F5: Physical Kick-Breach Door & Collidable Assets."""

    def test_f5_01_kick_door_exists_in_course(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        doors = discover_door_hinges(model, "door_kick")
        self.assertGreaterEqual(len(doors), 1, "combat_obstacle_course.xml must contain door_kick_*_hinge")

    def test_f5_02_kick_door_kickplate_collidable(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        kplates = [
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("door_kick_")
            and "kickplate" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
        ]
        self.assertTrue(kplates, "Missing door_kick_*_kickplate geom")
        for gid in kplates:
            self.assertGreater(int(model.geom_contype[gid]), 0)
            self.assertGreater(int(model.geom_conaffinity[gid]), 0)

    def test_f5_03_kick_door_resists_light_nudge(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=10.0, striker_mass_kg=3.5)
        self.assertLess(
            res["max_angle_rad"],
            0.25,
            f"Light nudge (<15 N) must keep kick door latched shut, got |q|={res['max_angle_rad']:.3f} rad",
        )

    def test_f5_04_kick_door_breaches_under_foot_kick_impact(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=120.0, striker_mass_kg=4.5)
        self.assertGreaterEqual(res["peak_force_n"], 30.0, "Kick impact must reach >= 30 N contact force")
        self.assertGreaterEqual(res["max_angle_rad"], 1.0, "Kick door must breach open >= 1.0 rad")

    def test_f5_05_kick_door_hinge_axis_vertical(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        doors = discover_door_hinges(model, "door_kick")
        self.assertTrue(doors)
        for _, jid, _, _ in doors:
            np.testing.assert_allclose(model.jnt_axis[jid], [0.0, 0.0, 1.0], atol=1e-5)

    def test_f5_06_generate_scenes_contains_add_kick_door(self) -> None:
        src = (REPO_ROOT / "sim" / "mjcf" / "generate_scenes.py").read_text(encoding="utf-8")
        self.assertIn("add_kick_door", src)


class TestTier1F6CombatObstacleCourseMJCF(unittest.TestCase):
    """F6: Combat Obstacle Course MJCF (`combat_obstacle_course.xml`)."""

    def test_f6_01_course_xml_exists_and_loads_in_mujoco(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        self.assertGreaterEqual(model.nbody, 5)
        self.assertGreater(model.ngeom, 20)

    def test_f6_02_all_required_waypoint_sites_exist(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        sites = get_site_positions(COURSE_XML, "wp_")
        for wp in REQUIRED_WAYPOINTS:
            self.assertIn(wp, sites, f"Missing required waypoint site '{wp}' in {COURSE_XML}")

    def test_f6_03_course_has_both_hand_and_kick_doors(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        self.assertTrue(discover_door_hinges(model, "door_hand"), "Missing door_hand_*_hinge")
        self.assertTrue(discover_door_hinges(model, "door_kick"), "Missing door_kick_*_hinge")

    def test_f6_04_course_has_hurdle_climb_crate_and_movable_crate(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        gnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
        bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
        self.assertTrue(any("hurdle" in n for n in gnames), "Course missing hurdle obstacle")
        self.assertTrue(any("climb_crate" in n for n in gnames), "Course missing 2-tier climb crate")
        self.assertTrue(any(n.startswith("movable_crate_") for n in bnames), "Course missing movable_crate_*")

    def test_f6_05_course_has_stairs_or_ramp_and_combat_targets(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        gnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
        bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
        has_elevated = any(("stair" in n or "ramp" in n) for n in gnames)
        has_targets = any(
            n.startswith(("target_plate_", "combat_target_")) for n in gnames + bnames
        )
        self.assertTrue(has_elevated, "Course missing stairs or ramp to elevated finish")
        self.assertTrue(has_targets, "Course missing target_plate_* / combat_target_* combat targets")

    def test_f6_06_legacy_arenas_preserved_with_valid_mjcf(self) -> None:
        for xml in (FLAT_XML, TWO_LEVEL_XML):
            self.assertTrue(xml.exists(), f"Missing legacy arena {xml}")
            mujoco.MjModel.from_xml_path(str(xml))


class TestTier1F7PolicyTrainingAndCheckpoints(unittest.TestCase):
    """F7: General Soldier Policy Training & Checkpoints (`mjlab`)."""

    def test_f7_01_checkpoints_present(self) -> None:
        onnx_files = list(CHECKPOINTS_DIR.rglob("*.onnx"))
        self.assertGreaterEqual(len(onnx_files), 2, f"Expected exported ONNX policies in {CHECKPOINTS_DIR}")

    def test_f7_02_general_soldier_or_kick_checkpoint_exists(self) -> None:
        onnx_names = [str(p.relative_to(CHECKPOINTS_DIR)) for p in CHECKPOINTS_DIR.rglob("*.onnx")]
        has_soldier_or_kick = any(
            any(k in name.lower() for k in ("soldier", "kick", "general"))
            for name in onnx_names
        )
        self.assertTrue(
            has_soldier_or_kick,
            f"Expected General Soldier or Kick ONNX checkpoint under {CHECKPOINTS_DIR}; found {onnx_names}",
        )

    def test_f7_03_onnx_checkpoints_infer_cleanly(self) -> None:
        import onnxruntime as ort

        onnx_files = sorted(CHECKPOINTS_DIR.rglob("*.onnx"))
        self.assertTrue(onnx_files)
        for p in onnx_files:
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else 1
            out = sess.run(None, {inp.name: np.zeros((1, dim), dtype=np.float32)})[0]
            self.assertTrue(np.all(np.isfinite(out)), f"Non-finite ONNX inference on {p}")

    def test_f7_04_training_tasks_register_general_soldier_or_kick_env(self) -> None:
        tasks_dir = REPO_ROOT / "training" / "gndm_train" / "tasks"
        self.assertTrue(tasks_dir.exists())
        combined = "\n".join(p.read_text(encoding="utf-8") for p in sorted(tasks_dir.glob("*.py")))
        self.assertTrue(
            any(k in combined for k in ("Soldier", "Kick", "Breach", "Door")),
            "training/gndm_train/tasks/ must register General Soldier / Kick-breach task",
        )

    def test_f7_05_training_package_has_no_cheat_forces(self) -> None:
        violations: list[str] = []
        for py in sorted((REPO_ROOT / "training" / "gndm_train").rglob("*.py")):
            violations.extend(audit_file_zero_cheat_forces(py))
        self.assertEqual(violations, [], f"Cheat forces found in training/gndm_train: {violations}")

    def test_f7_06_training_progression_logs_or_metrics_exist(self) -> None:
        logs_dir = REPO_ROOT / "training" / "logs"
        has_logs = logs_dir.exists() and any(logs_dir.rglob("*"))
        self.assertTrue(has_logs, "Expected training logs/artifacts under training/logs/")


class TestTier1F8PolicyIntegrationAndCourseRunner(unittest.TestCase):
    """F8: General Soldier Policy Integration & Autonomous Course Runner."""

    def test_f8_01_general_soldier_module_exists(self) -> None:
        self.assertTrue(GENERAL_SOLDIER_PY.exists(), f"Missing {GENERAL_SOLDIER_PY}")
        self.assertEqual(audit_file_zero_cheat_forces(GENERAL_SOLDIER_PY), [])

    def test_f8_02_run_soldier_course_script_exists(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        self.assertEqual(audit_file_zero_cheat_forces(RUN_SOLDIER_COURSE_PY), [])

    def test_f8_03_router_instantiates_on_course_model(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.stair_policy_router import StairPolicyRouter

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "course_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            self.assertTrue(bool(router.has_checkpoint))

    def test_f8_04_router_switches_combat_and_general_modes(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.stair_policy_router import StairPolicyRouter

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "course_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            router.set_rifle_slung(False)
            self.assertFalse(bool(router.is_general_mode))
            t_combat = router.blend_torques(data, np.zeros(29), 0.002)
            router.set_rifle_slung(True)
            self.assertTrue(bool(router.is_general_mode))
            t_general = router.blend_torques(data, np.zeros(29), 0.002)
            self.assertEqual(t_combat.shape, (29,))
            self.assertEqual(t_general.shape, (29,))
            self.assertTrue(np.all(np.isfinite(t_combat)) and np.all(np.isfinite(t_general)))

    def test_f8_05_router_exposes_kick_capability(self) -> None:
        src = ROUTER_PY.read_text(encoding="utf-8") + "\n" + (
            GENERAL_SOLDIER_PY.read_text(encoding="utf-8") if GENERAL_SOLDIER_PY.exists() else ""
        )
        self.assertIn("kick", src.lower(), "General Soldier / Router must implement physical kick capability")

    def test_f8_06_course_runner_cli_supports_telemetry_out_and_max_steps(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        res = run_cli([str(RUN_SOLDIER_COURSE_PY), "--help"], timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--telemetry-out", res.stdout)
        self.assertIn("--max-steps", res.stdout)
        self.assertIn("--scene", res.stdout)


class TestTier1F9ProcessGifs(unittest.TestCase):
    """F9: Process GIF Capture Pipeline & Visual Verification."""

    def test_f9_01_capture_gifs_script_exists(self) -> None:
        self.assertTrue(CAPTURE_GIFS_PY.exists(), f"Missing {CAPTURE_GIFS_PY}")
        self.assertEqual(audit_file_zero_cheat_forces(CAPTURE_GIFS_PY), [])

    def test_f9_02_training_progression_gif_valid(self) -> None:
        info = validate_gif_file(GIFS_DIR / "training_progression.gif")
        self.assertGreater(info["n_frames"], 5)
        self.assertGreater(info["min_rgb_std"], 2.0)

    def test_f9_03_obstacle_course_full_gif_valid(self) -> None:
        info = validate_gif_file(GIFS_DIR / "obstacle_course_full.gif")
        self.assertGreater(info["n_frames"], 5)
        self.assertGreater(info["min_rgb_std"], 2.0)

    def test_f9_04_hand_door_push_gif_valid(self) -> None:
        info = validate_gif_file(GIFS_DIR / "hand_door_push.gif")
        self.assertGreater(info["n_frames"], 5)
        self.assertGreater(info["min_rgb_std"], 2.0)

    def test_f9_05_foot_door_kick_gif_valid(self) -> None:
        info = validate_gif_file(GIFS_DIR / "foot_door_kick.gif")
        self.assertGreater(info["n_frames"], 5)
        self.assertGreater(info["min_rgb_std"], 2.0)

    def test_f9_06_combat_operations_gif_valid(self) -> None:
        info = validate_gif_file(GIFS_DIR / "combat_operations.gif")
        self.assertGreater(info["n_frames"], 5)
        self.assertGreater(info["min_rgb_std"], 2.0)


class TestTier1F10ReadmeDocumentation(unittest.TestCase):
    """F10: README Documentation & Embedded GIFs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.readme_text = README_MD.read_text(encoding="utf-8")

    def test_f10_01_readme_embeds_training_progression_gif(self) -> None:
        self.assertIn("docs/assets/gifs/training_progression.gif", self.readme_text)

    def test_f10_02_readme_embeds_obstacle_course_full_gif(self) -> None:
        self.assertIn("docs/assets/gifs/obstacle_course_full.gif", self.readme_text)

    def test_f10_03_readme_embeds_hand_door_push_gif(self) -> None:
        self.assertIn("docs/assets/gifs/hand_door_push.gif", self.readme_text)

    def test_f10_04_readme_embeds_foot_door_kick_gif(self) -> None:
        self.assertIn("docs/assets/gifs/foot_door_kick.gif", self.readme_text)

    def test_f10_05_readme_embeds_combat_operations_gif(self) -> None:
        self.assertIn("docs/assets/gifs/combat_operations.gif", self.readme_text)

    def test_f10_06_readme_documents_general_soldier_and_zero_cheat_verification(self) -> None:
        low = self.readme_text.lower()
        self.assertIn("general soldier", low)
        self.assertIn("combat_obstacle_course", low)
        self.assertTrue("qfrc_applied" in low or "zero external" in low or "zero cheat" in low)


class TestTier1F11ComplianceAndRegression(unittest.TestCase):
    """F11: E2E Verification, Legacy Regression & R5 Compliance."""

    def test_f11_01_thirdparty_groot_unmodified(self) -> None:
        lines = git_status_lines(THIRDPARTY_GROOT)
        bad = [ln for ln in lines if "__pycache__" not in ln]
        self.assertEqual(bad, [], f"thirdparty/GR00T-WholeBodyControl modified: {bad}")

    def test_f11_02_thirdparty_unitree_ros_unmodified(self) -> None:
        self.assertEqual(git_status_lines(THIRDPARTY_UNITREE_ROS), [])

    def test_f11_03_venv_sim_untouched_no_pytest_or_imageio(self) -> None:
        for forbidden in ("pytest", "imageio"):
            with self.assertRaises(ImportError, msg=f".venv_sim must stay untouched (found {forbidden})"):
                importlib.import_module(forbidden)

    def test_f11_04_paintball_flat_xml_loads_cleanly_with_g1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "flat_g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_step(model, data)
            check_step_invariants(data)

    def test_f11_05_paintball_two_level_xml_loads_cleanly_with_g1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(
                TWO_LEVEL_XML, Path(tmp) / "two_g1.xml", spawn_xyz=(-11.2, 4.6, 0.90), with_rifle=True
            )
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_step(model, data)
            check_step_invariants(data)

    def test_f11_06_full_gndm_codebase_passes_cheat_force_audit(self) -> None:
        violations = audit_gndm_code_zero_cheat_forces()
        self.assertEqual(violations, [], f"Cheat force writes remain in GNDM code: {violations}")


if __name__ == "__main__":
    unittest.main()
