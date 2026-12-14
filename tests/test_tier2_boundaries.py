"""Tier 2 Boundary & Corner Case Tests (F1–F11): >= 55 boundary checks.

Verifies edge cases, physical thresholds, CLI error paths, NaN/Inf guards,
collider bounds, GIF/README constraints, and R5 immutability invariants.
"""

from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
import unittest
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
    GENERATE_SCENES_PY,
    GIFS_DIR,
    JUSTFILE,
    OFFHAND_PY,
    README_MD,
    REQUIRED_GIFS,
    REQUIRED_WAYPOINTS,
    RUN_PAINTBALL_PY,
    RUN_SOLDIER_COURSE_PY,
    THIRDPARTY_GROOT,
    THIRDPARTY_UNITREE_ROS,
    TWO_LEVEL_XML,
    audit_file_zero_cheat_forces,
    check_step_invariants,
    compose_g1_with_scene,
    discover_door_hinges,
    discover_telemetry_api,
    get_site_positions,
    git_status_lines,
    run_cli,
    run_door_striker_probe,
    validate_gif_file,
)


def _call_telemetry(rec, data):
    step_fn = getattr(rec, "record_step", None) or getattr(rec, "step", None) or getattr(rec, "update")
    return step_fn(data)


def _summarize_telemetry(rec):
    sum_fn = getattr(rec, "summary", None) or getattr(rec, "to_dict", None) or getattr(rec, "report", None) or getattr(rec, "finalize")
    return sum_fn()


class TestTier2Boundaries(unittest.TestCase):
    """56 boundary, corner-case, and error-handling tests across F1–F11."""

    # ---- F1 Boundaries (5) ----
    def test_f1_b1_telemetry_catches_tiny_qfrc_applied(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            rec = cls(model)
            data.qfrc_applied[-1] = 1e-4
            _call_telemetry(rec, data)
            summary = _summarize_telemetry(rec)
            self.assertGreater(float(summary["max_abs_qfrc_applied"]), 0.0)

    def test_f1_b2_telemetry_catches_tiny_xfrc_applied_on_body(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            rec = cls(model)
            data.xfrc_applied[min(model.nbody - 1, 1), 0] = 1e-3
            _call_telemetry(rec, data)
            summary = _summarize_telemetry(rec)
            self.assertGreater(float(summary["max_abs_xfrc_applied"]), 0.0)

    def test_f1_b3_run_paintball_sim_help_includes_no_band_and_headless(self) -> None:
        res = run_cli([str(RUN_PAINTBALL_PY), "--help"], timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--no-band", res.stdout)
        self.assertIn("--headless", res.stdout)

    def test_f1_b4_ast_audit_catches_augassign_and_non_zero_in_runners(self) -> None:
        violations = audit_file_zero_cheat_forces(RUN_PAINTBALL_PY)
        if RUN_SOLDIER_COURSE_PY.exists():
            violations.extend(audit_file_zero_cheat_forces(RUN_SOLDIER_COURSE_PY))
        self.assertEqual(violations, [], f"Found cheat-force writes: {violations}")

    def test_f1_b5_rifle_recoil_never_uses_xfrc_applied_in_code(self) -> None:
        self.assertEqual(audit_file_zero_cheat_forces(RUN_PAINTBALL_PY), [])
        src = RUN_PAINTBALL_PY.read_text(encoding="utf-8")
        self.assertNotIn("recoil_buf", src, "External xfrc_applied recoil buffer must be removed")

    # ---- F2 Boundaries (5) ----
    def test_f2_b1_palm_collider_dimensions_physically_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            for name in ("left_hand_palm_col", "right_hand_palm_col"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                self.assertGreaterEqual(gid, 0, f"Missing {name}")
                sz = model.geom_size[gid]
                self.assertTrue(np.all(sz[:2] >= 0.012), f"{name} size too small: {sz}")
                self.assertTrue(np.all(sz <= 0.15), f"{name} size unrealistically huge: {sz}")
                self.assertGreater(float(model.geom_pos[gid, 0]), 0.03, f"{name} should offset forward on wrist")

    def test_f2_b2_foot_toe_collider_does_not_protrude_below_sole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            for side in ("left", "right"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_toe_col")
                self.assertGreaterEqual(gid, 0, f"Missing {side}_foot_toe_col")
                # Sole bottom in ankle_roll_link frame is z = -0.035; toe bottom must not dip far below -0.040
                z_center = float(model.geom_pos[gid, 2])
                z_half = float(model.geom_size[gid, 2]) if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_SPHERE else float(model.geom_size[gid, 0])
                self.assertGreaterEqual(z_center - z_half, -0.042, f"{side}_foot_toe_col dips below foot sole")

    def test_f2_b3_compose_without_rifle_preserves_43_g1_dofs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_no = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1_no.xml", with_rifle=False)
            xml_yes = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1_yes.xml", with_rifle=True)
            m_no = mujoco.MjModel.from_xml_path(str(xml_no))
            m_yes = mujoco.MjModel.from_xml_path(str(xml_yes))
            self.assertEqual(m_no.nq, m_yes.nq, "--rifle must preserve exact DOF count")
            self.assertEqual(m_no.nv, m_yes.nv, "--rifle must preserve exact velocity DOF count")

    def test_f2_b4_compose_with_rifle_has_single_freejoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_yes = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1_yes.xml", with_rifle=True)
            m = mujoco.MjModel.from_xml_path(str(xml_yes))
            free_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
            self.assertEqual(len(free_joints), 1, "Composed G1+flat XML should have exactly 1 freejoint (pelvis)")

    def test_f2_b5_hand_and_foot_colliders_have_nonzero_friction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            for gname in ("left_hand_palm_col", "right_hand_palm_col", "left_foot_toe_col", "right_foot_toe_col"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                self.assertGreaterEqual(gid, 0, f"Missing {gname}")
                self.assertGreaterEqual(float(model.geom_friction[gid, 0]), 0.4, f"{gname} friction too low")

    # ---- F3 Boundaries (5) ----
    def test_f3_b1_hand_door_hinge_parameters_physical_range(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        doors = discover_door_hinges(model, "door_hand")
        self.assertTrue(doors, "Missing door_hand_*")
        for jname, jid, _, _ in doors:
            dof = int(model.jnt_dofadr[jid])
            self.assertGreater(float(model.dof_damping[dof]), 0.0, f"{jname} needs positive damping")
            self.assertLessEqual(float(model.dof_frictionloss[dof]), 1.0, f"{jname} frictionloss too high for arm")

    def test_f3_b2_hand_door_bottom_clearance_above_floor(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for g in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith("door_hand_") and "panel" in gname:
                z_center = float(data.geom_xpos[g, 2])
                z_half = float(model.geom_size[g, 2])
                self.assertGreater(z_center - z_half, 0.005, f"{gname} scrapes floor")

    def test_f3_b3_offhand_manipulator_safe_on_scene_without_doors(self) -> None:
        from policies.offhand_manipulator import OffhandManipulator

        with tempfile.TemporaryDirectory() as tmp:
            empty_xml = Path(tmp) / "empty.xml"
            empty_xml.write_text(
                '<mujoco model="empty"><worldbody><geom type="plane" size="5 5 0.1"/></worldbody></mujoco>',
                encoding="utf-8",
            )
            composed = compose_g1_with_scene(empty_xml, Path(tmp) / "g1_empty.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(composed))
            manip = OffhandManipulator(model)
            self.assertEqual(len(manip.doors), 0)
            crates = getattr(manip, "movable_crates", getattr(manip, "crates", []))
            self.assertEqual(len(crates), 0)

    def test_f3_b4_offhand_manipulator_no_standoff_calls(self) -> None:
        src = OFFHAND_PY.read_text(encoding="utf-8")
        vals = [float(v) for v in re.findall(r"standoff_m\s*=\s*([0-9.]+)", src)]
        for v in vals:
            self.assertLessEqual(v, 0.02, f"Unexpected positive standoff_m={v} in OffhandManipulator")

    def test_f3_b5_movable_crate_mass_and_slide_range(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        crate_bids = [
            b for b in range(model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("movable_crate_")
        ]
        self.assertTrue(crate_bids, "Missing movable_crate_*")
        for bid in crate_bids:
            mass = float(model.body_mass[bid])
            self.assertGreaterEqual(mass, 2.0)
            self.assertLessEqual(mass, 25.0)
            slide_jnts = [
                j for j in range(model.njnt)
                if int(model.jnt_bodyid[j]) == bid and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
            ]
            self.assertTrue(slide_jnts, "movable_crate_* must have slide joint(s)")
            for j in slide_jnts:
                span = float(model.jnt_range[j, 1] - model.jnt_range[j, 0])
                self.assertGreaterEqual(span, 1.0)

    # ---- F4 Boundaries (5) ----
    def test_f4_b1_telemetry_handles_zero_contacts(self) -> None:
        _, cls = discover_telemetry_api()
        with tempfile.TemporaryDirectory() as tmp:
            empty_xml = Path(tmp) / "empty.xml"
            empty_xml.write_text(
                '<mujoco model="empty"><worldbody><geom type="plane" size="5 5 0.1"/></worldbody></mujoco>',
                encoding="utf-8",
            )
            xml_path = compose_g1_with_scene(empty_xml, Path(tmp) / "g1.xml", spawn_xyz=(0.0, 0.0, 5.0), with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            self.assertEqual(int(data.ncon), 0)
            rec = cls(model)
            _call_telemetry(rec, data)
            s = _summarize_telemetry(rec)
            self.assertEqual(float(s["hand_door_max_force_n"]), 0.0)
            self.assertEqual(float(s["foot_door_max_force_n"]), 0.0)

    def test_f4_b2_telemetry_detects_robot_fall(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1.xml", spawn_xyz=(0.0, 0.0, 0.25), with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            rec = cls(model)
            _call_telemetry(rec, data)
            s = _summarize_telemetry(rec)
            self.assertTrue(bool(s["fell"]), "pelvis z=0.25 m must set fell=True")

    def test_f4_b3_check_step_invariants_rejects_nan_qacc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            data.qacc[0] = float("nan")
            with self.assertRaises(AssertionError):
                check_step_invariants(data)

    def test_f4_b4_run_paintball_sim_headless_does_not_require_display(self) -> None:
        res = run_cli(
            [str(RUN_PAINTBALL_PY), "--help"],
            timeout=30,
            env_extra={"DISPLAY": ""},
        )
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_f4_b5_telemetry_summary_is_json_serializable(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_step(model, data)
            rec = cls(model)
            _call_telemetry(rec, data)
            s = _summarize_telemetry(rec)
            dumped = json.dumps(s)
            loaded = json.loads(dumped)
            self.assertIsInstance(loaded["waypoints_reached"], list)
            self.assertIsInstance(loaded["fell"], bool)
            self.assertIsInstance(loaded["completed"], bool)

    # ---- F5 Boundaries (6) ----
    def test_f5_b1_kick_door_light_10n_nudge_holds_shut(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=10.0, striker_mass_kg=3.5)
        self.assertLess(res["max_angle_rad"], 0.25)

    def test_f5_b2_kick_door_zero_input_at_rest_stays_shut(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        doors = discover_door_hinges(model, "door_kick")
        self.assertTrue(doors)
        _, _, qadr, _ = doors[0]
        for _ in range(250):
            mujoco.mj_step(model, data)
            check_step_invariants(data)
        self.assertLess(abs(float(data.qpos[qadr])), 0.05)

    def test_f5_b3_kick_door_strong_impact_breaches_latch(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=130.0, striker_mass_kg=4.5)
        self.assertGreaterEqual(res["peak_force_n"], 30.0)
        self.assertGreaterEqual(res["max_angle_rad"], 1.0)

    def test_f5_b4_kick_door_kickplate_within_foot_height_band(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        kplates = [
            g for g in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("door_kick_")
            and "kickplate" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
        ]
        self.assertTrue(kplates)
        for gid in kplates:
            z = float(data.geom_xpos[gid, 2])
            self.assertGreaterEqual(z, 0.10, f"Kickplate z={z:.3f} below [0.10, 0.45]")
            self.assertLessEqual(z, 0.45, f"Kickplate z={z:.3f} above [0.10, 0.45]")

    def test_f5_b5_kick_door_stays_open_after_breach_release(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        res = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=130.0, striker_mass_kg=4.5, n_steps=600)
        self.assertGreaterEqual(res["end_angle_rad"], 0.80, "Breached kick door should not immediately slam shut")

    def test_f5_b6_kick_door_has_zero_cheat_forces_in_scene(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        for _ in range(50):
            mujoco.mj_step(model, data)
            check_step_invariants(data)

    # ---- F6 Boundaries (5) ----
    def test_f6_b1_course_waypoints_spatially_distinct(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        sites = get_site_positions(COURSE_XML, "wp_")
        for wp in REQUIRED_WAYPOINTS:
            self.assertIn(wp, sites)
        pts = [sites[wp] for wp in REQUIRED_WAYPOINTS]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                self.assertGreaterEqual(dist, 0.8, f"Waypoints {REQUIRED_WAYPOINTS[i]} & {REQUIRED_WAYPOINTS[j]} overlap ({dist:.2f}m)")

    def test_f6_b2_course_spawn_no_initial_penetration(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        sites = get_site_positions(COURSE_XML, "wp_")
        self.assertIn("wp_start", sites)
        sx, sy, sz = sites["wp_start"]
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(
                COURSE_XML, Path(tmp) / "g1_course.xml", spawn_xyz=(float(sx), float(sy), float(sz) + 0.85), with_rifle=True
            )
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            for _ in range(15):
                mujoco.mj_step(model, data)
                check_step_invariants(data)
            pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            self.assertGreater(float(data.xpos[pelvis_id, 2]), 0.65)

    def test_f6_b3_generate_scenes_creates_all_3_scenes_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_cli([str(GENERATE_SCENES_PY), "--seed", "42", "--output-dir", tmp], timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)
            for fname in ("paintball_flat.xml", "paintball_two_level.xml", "combat_obstacle_course.xml"):
                self.assertTrue((Path(tmp) / fname).exists(), f"generate_scenes.py did not generate {fname}")

    def test_f6_b4_course_obstacles_traversable_heights(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for g in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if "hurdle" in gname and "top" in gname:
                top_z = float(data.geom_xpos[g, 2] + model.geom_size[g, 2])
                self.assertLessEqual(top_z, 0.55, f"Hurdle {gname} too tall: {top_z:.2f}m")

    def test_f6_b5_course_targets_reachable_from_start_and_finish(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        sites = get_site_positions(COURSE_XML, "wp_")
        self.assertIn("wp_start", sites)
        self.assertIn("wp_finish", sites)
        model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        target_positions = []
        for g in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith(("target_plate_", "combat_target_")):
                target_positions.append(data.geom_xpos[g].copy())
        self.assertTrue(target_positions, "No target_plate_* or combat_target_* geoms found")
        min_start = min(float(np.linalg.norm(tp - sites["wp_start"])) for tp in target_positions)
        min_finish = min(float(np.linalg.norm(tp - sites["wp_finish"])) for tp in target_positions)
        self.assertLessEqual(min_start, 25.0, "No combat target near wp_start")
        self.assertLessEqual(min_finish, 25.0, "No combat target near wp_finish")

    # ---- F7 Boundaries (5) ----
    def test_f7_b1_onnx_outputs_match_valid_action_dims(self) -> None:
        import onnxruntime as ort

        for p in sorted(CHECKPOINTS_DIR.rglob("*.onnx")):
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            out_meta = sess.get_outputs()[0]
            dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else 1
            out = sess.run(None, {inp.name: np.zeros((1, dim), dtype=np.float32)})[0]
            self.assertGreaterEqual(out.shape[-1], 12, f"{p} action dim unexpectedly small")
            if isinstance(out_meta.shape[-1], int):
                self.assertEqual(out.shape[-1], out_meta.shape[-1])

    def test_f7_b2_onnx_checkpoints_respond_to_observation_perturbation(self) -> None:
        import onnxruntime as ort

        for p in sorted(CHECKPOINTS_DIR.rglob("*.onnx")):
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else 1
            y0 = sess.run(None, {inp.name: np.zeros((1, dim), dtype=np.float32)})[0]
            y1 = sess.run(None, {inp.name: np.ones((1, dim), dtype=np.float32) * 0.5})[0]
            self.assertGreater(float(np.max(np.abs(y1 - y0))), 1e-4, f"{p} appears to be a constant stub")

    def test_f7_b3_training_package_valid_python_ast(self) -> None:
        py_files = sorted((REPO_ROOT / "training" / "gndm_train").rglob("*.py"))
        self.assertTrue(py_files)
        for py in py_files:
            ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    def test_f7_b4_training_artifacts_include_progression_data(self) -> None:
        logs_dir = REPO_ROOT / "training" / "logs"
        self.assertTrue(logs_dir.exists(), f"Missing {logs_dir}")
        non_empty = [p for p in logs_dir.rglob("*") if p.is_file() and p.stat().st_size > 0]
        self.assertTrue(non_empty, "training/logs/ has no non-empty log files")

    def test_f7_b5_policy_configs_valid_yaml_and_checkpoints_exist(self) -> None:
        cfg_files = sorted((REPO_ROOT / "sim" / "configs").glob("*policy*.yaml"))
        self.assertTrue(cfg_files)
        for cfg_path in cfg_files:
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"Invalid YAML in {cfg_path}")
            if "checkpoint_path" in data:
                ckpt = REPO_ROOT / str(data["checkpoint_path"])
                self.assertTrue(ckpt.exists(), f"{cfg_path} points to missing checkpoint {ckpt}")

    # ---- F8 Boundaries (5) ----
    def test_f8_b1_course_runner_invalid_scene_fails_nonzero(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        res = run_cli(
            [str(RUN_SOLDIER_COURSE_PY), "--scene", "nonexistent_scene_xyz", "--no-band", "--headless"],
            timeout=30,
        )
        self.assertNotEqual(res.returncode, 0, "Invalid --scene must fail with non-zero exit code")

    def test_f8_b2_course_runner_tiny_max_steps_fails_incomplete(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "tiny.json"
            res = run_cli(
                [
                    str(RUN_SOLDIER_COURSE_PY),
                    "--scene",
                    "combat_obstacle_course",
                    "--no-band",
                    "--headless",
                    "--max-steps",
                    "5",
                    "--telemetry-out",
                    str(out_json),
                ],
                timeout=60,
            )
            self.assertNotEqual(res.returncode, 0, "5 steps cannot complete the obstacle course; must exit non-zero")
            if out_json.exists():
                data = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertFalse(bool(data.get("completed", True)))

    def test_f8_b3_run_paintball_sim_invalid_scene_fails_nonzero(self) -> None:
        res = run_cli([str(RUN_PAINTBALL_PY), "--scene", "invalid_xyz", "--headless"], timeout=30)
        self.assertNotEqual(res.returncode, 0)

    def test_f8_b4_g1_joints_stay_finite_within_bounds_short_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            for _ in range(200):
                mujoco.mj_step(model, data)
                check_step_invariants(data)
            self.assertTrue(np.all(np.abs(data.qpos[7:36]) < 6.5))

    def test_f8_b5_router_handles_extreme_vel_commands_safely(self) -> None:
        from policies.stair_policy_router import StairPolicyRouter

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(FLAT_XML, Path(tmp) / "g1.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            router.set_rifle_slung(True)
            torques = router.blend_torques(data, np.zeros(29), 0.002)
            self.assertTrue(np.all(np.isfinite(torques)))

    # ---- F9 Boundaries (5) ----
    def test_f9_b1_all_gifs_within_resolution_bounds(self) -> None:
        for name in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / name)
            self.assertGreaterEqual(info["width"], 320, f"{name} width too small")
            self.assertGreaterEqual(info["height"], 240, f"{name} height too small")
            self.assertLessEqual(info["width"], 1920)
            self.assertLessEqual(info["height"], 1080)

    def test_f9_b2_all_gifs_minimum_frame_count(self) -> None:
        for name in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / name)
            self.assertGreaterEqual(info["n_frames"], 10, f"{name} has too few frames: {info['n_frames']}")

    def test_f9_b3_all_gifs_have_interframe_motion(self) -> None:
        for name in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / name)
            self.assertGreater(info["max_frame_diff"], 1.0, f"{name} appears static/frozen")

    def test_f9_b4_all_gifs_reasonable_file_size(self) -> None:
        for name in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / name)
            self.assertGreaterEqual(info["bytes"], 20 * 1024, f"{name} suspiciously tiny")
            self.assertLess(info["bytes"], 50 * 1024 * 1024, f"{name} exceeds 50 MB")

    def test_f9_b5_capture_gifs_cli_help_exits_zero(self) -> None:
        self.assertTrue(CAPTURE_GIFS_PY.exists(), f"Missing {CAPTURE_GIFS_PY}")
        res = run_cli([str(CAPTURE_GIFS_PY), "--help"], timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)

    # ---- F10 Boundaries (5) ----
    def test_f10_b1_readme_referenced_gifs_all_exist(self) -> None:
        text = README_MD.read_text(encoding="utf-8")
        refs = re.findall(r"(docs/assets/[^\s\"')>]+\.gif)", text)
        self.assertGreaterEqual(len(refs), 5, "README.md must embed all 5 GIFs")
        for ref in refs:
            self.assertTrue((REPO_ROOT / ref).exists(), f"README references missing GIF: {ref}")

    def test_f10_b2_readme_documents_zero_cheat_forces(self) -> None:
        low = README_MD.read_text(encoding="utf-8").lower()
        self.assertTrue("qfrc_applied" in low and "xfrc_applied" in low)

    def test_f10_b3_readme_documents_reproducible_commands(self) -> None:
        text = README_MD.read_text(encoding="utf-8")
        self.assertTrue(
            "run_soldier_course.py" in text or "capture_gifs.py" in text,
            "README.md should include reproducible course/GIF commands",
        )

    def test_f10_b4_readme_no_broken_local_asset_links(self) -> None:
        text = README_MD.read_text(encoding="utf-8")
        refs = re.findall(r"(docs/assets/[^\s\"')>]+)", text)
        for ref in refs:
            self.assertTrue((REPO_ROOT / ref).exists(), f"Broken local asset link in README.md: {ref}")

    def test_f10_b5_readme_describes_hand_push_and_foot_kick_doors(self) -> None:
        low = README_MD.read_text(encoding="utf-8").lower()
        self.assertIn("hand", low)
        self.assertIn("kick", low)
        self.assertIn("door", low)

    # ---- F11 Boundaries (5) ----
    def test_f11_b1_thirdparty_groot_zero_tracked_diffs(self) -> None:
        import subprocess

        for args in (["diff", "--name-only"], ["diff", "--cached", "--name-only"]):
            res = subprocess.run(["git", "-C", str(THIRDPARTY_GROOT), *args], capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(res.stdout.strip(), "", f"Tracked files modified in thirdparty/GR00T-WholeBodyControl: {res.stdout}")

    def test_f11_b2_thirdparty_groot_no_non_pycache_untracked(self) -> None:
        lines = git_status_lines(THIRDPARTY_GROOT)
        bad = [ln for ln in lines if "__pycache__" not in ln and not ln.endswith(".pyc")]
        self.assertEqual(bad, [], f"Unauthorized files in thirdparty/GR00T-WholeBodyControl: {bad}")

    def test_f11_b3_thirdparty_unitree_ros_completely_clean(self) -> None:
        self.assertEqual(git_status_lines(THIRDPARTY_UNITREE_ROS), [])

    def test_f11_b4_venv_sim_no_extra_packages_installed(self) -> None:
        res = run_cli(["-c", "import importlib.util; print(bool(importlib.util.find_spec('pytest')), bool(importlib.util.find_spec('imageio')))"], timeout=30)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout.strip(), "False False")

    def test_f11_b5_justfile_preserves_existing_recipes(self) -> None:
        text = JUSTFILE.read_text(encoding="utf-8")
        for recipe in ("paintball-sim", "paintball-rifle", "paintball-unified", "generate-scenes", "setup-sim"):
            self.assertIn(recipe, text, f"justfile missing legacy recipe '{recipe}'")


if __name__ == "__main__":
    unittest.main()
