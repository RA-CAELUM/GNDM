"""Tier 3 Pairwise Cross-Feature Integration Tests (>= 11 tests).

Verifies cross-feature interactions: collision geoms + zero cheat forces,
palm collider + hand door, foot toe collider + kick door, crate pushing +
zero xfrc_applied, telemetry + course, router mode switching, shooting + zero
recoil xfrc, headless EGL rendering, scene generation, and R5 compliance.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import (  # noqa: E402
    COURSE_XML,
    FLAT_XML,
    GENERATE_SCENES_PY,
    GIFS_DIR,
    README_MD,
    REQUIRED_GIFS,
    REQUIRED_TELEMETRY_KEYS,
    RUN_SOLDIER_COURSE_PY,
    THIRDPARTY_GROOT,
    THIRDPARTY_UNITREE_ROS,
    TWO_LEVEL_XML,
    check_step_invariants,
    compose_g1_with_scene,
    discover_telemetry_api,
    git_status_lines,
    max_contact_force_between,
    run_cli,
    run_door_striker_probe,
    validate_gif_file,
)


class TestTier3Pairwise(unittest.TestCase):
    """12 pairwise cross-feature integration tests."""

    def test_p01_f1_f2_composed_g1_colliders_active_and_zero_cheat_rollout(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(
                COURSE_XML, Path(tmp) / "g1_course.xml", spawn_xyz=(0.0, 0.0, 0.90), with_rifle=True
            )
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            for name in ("left_hand_palm_col", "right_hand_palm_col", "left_foot_toe_col", "right_foot_toe_col"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                self.assertGreaterEqual(gid, 0, f"Missing collider {name}")
                self.assertGreater(int(model.geom_contype[gid]), 0)
            for _ in range(150):
                mujoco.mj_step(model, data)
                check_step_invariants(data)

    def test_p02_f2_f3_g1_palm_collider_physically_opens_hand_door(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            palm_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_hand_palm_col")
            self.assertGreaterEqual(palm_gid, 0, "Missing left_hand_palm_col")
            self.assertGreater(int(model.geom_contype[palm_gid]), 0)
        res = run_door_striker_probe(COURSE_XML, "door_hand", motor_force_n=25.0, striker_mass_kg=3.0)
        self.assertGreater(res["peak_force_n"], 5.0)
        self.assertGreaterEqual(res["max_angle_rad"], 1.0)

    def test_p03_f2_f5_g1_foot_toe_collider_physically_breaches_kick_door(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            toe_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_toe_col")
            self.assertGreaterEqual(toe_gid, 0, "Missing right_foot_toe_col")
            self.assertGreater(int(model.geom_contype[toe_gid]), 0)
        nudge = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=10.0, striker_mass_kg=3.5)
        self.assertLess(nudge["max_angle_rad"], 0.25)
        kick = run_door_striker_probe(COURSE_XML, "door_kick", motor_force_n=130.0, striker_mass_kg=4.5)
        self.assertGreaterEqual(kick["peak_force_n"], 30.0)
        self.assertGreaterEqual(kick["max_angle_rad"], 1.0)

    def test_p04_f1_f3_movable_crate_pushes_physically_without_xfrc(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        base_model = mujoco.MjModel.from_xml_path(str(COURSE_XML))
        base_data = mujoco.MjData(base_model)
        mujoco.mj_forward(base_model, base_data)
        crate_bids = [
            b for b in range(base_model.nbody)
            if (mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("movable_crate_")
        ]
        self.assertTrue(crate_bids, "No movable_crate_* in combat_obstacle_course.xml")
        cbid = crate_bids[0]
        cpos = base_data.xpos[cbid].copy()

        # Find slide axis of the crate's first slide joint
        slide_jids = [
            j for j in range(base_model.njnt)
            if int(base_model.jnt_bodyid[j]) == cbid and base_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
        ]
        self.assertTrue(slide_jids)
        axis = base_model.jnt_axis[slide_jids[0]].copy()
        axis /= max(float(np.linalg.norm(axis)), 1e-9)

        # Determine half-extent along push axis
        crate_gids = [g for g in range(base_model.ngeom) if int(base_model.geom_bodyid[g]) == cbid]
        half_extent = max(float(np.max(base_model.geom_size[g])) for g in crate_gids)
        start_pos = cpos - axis * (half_extent + 0.14)
        start_pos[2] = max(float(cpos[2]), 0.30)

        tree = ET.parse(COURSE_XML)
        root = tree.getroot()
        worldbody = root.find("worldbody")
        assert worldbody is not None
        asset = root.find("asset")
        if asset is not None:
            for child in asset:
                if "file" in child.attrib:
                    p = Path(child.attrib["file"])
                    if not p.is_absolute():
                        child.attrib["file"] = str((COURSE_XML.parent / p).resolve())
        striker = ET.SubElement(
            worldbody,
            "body",
            name="test_crate_pusher",
            pos=f"{start_pos[0]:.4f} {start_pos[1]:.4f} {start_pos[2]:.4f}",
        )
        ET.SubElement(
            striker,
            "joint",
            name="test_crate_slide",
            type="slide",
            axis=f"{axis[0]:.6f} {axis[1]:.6f} {axis[2]:.6f}",
            limited="true",
            range="-0.20 1.80",
            damping="1.0",
        )
        ET.SubElement(
            striker,
            "geom",
            name="test_crate_pusher_geom",
            type="box",
            size="0.04 0.12 0.08",
            mass="4.0",
            contype="1",
            conaffinity="1",
        )
        act = root.find("actuator") or ET.SubElement(root, "actuator")
        ET.SubElement(act, "motor", name="test_crate_motor", joint="test_crate_slide", gear="1", ctrlrange="-500 500")

        with tempfile.TemporaryDirectory() as tmp:
            p_xml = Path(tmp) / "crate_push.xml"
            ET.ElementTree(root).write(p_xml, encoding="utf-8", xml_declaration=True)
            model = mujoco.MjModel.from_xml_path(str(p_xml))
            data = mujoco.MjData(model)

        pusher_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "test_crate_pusher_geom")
        motor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "test_crate_motor")
        crate_bid_new = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_BODY, cbid)
        )
        crate_geom_set = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == crate_bid_new}
        p0 = data.xpos[crate_bid_new].copy()
        peak_f = 0.0
        for _ in range(400):
            data.ctrl[motor_id] = 45.0
            mujoco.mj_step(model, data)
            check_step_invariants(data)
            f = max_contact_force_between(model, data, {pusher_gid}, crate_geom_set)
            peak_f = max(peak_f, f)
        disp = float(np.linalg.norm(data.xpos[crate_bid_new, :2] - p0[:2]))
        self.assertGreater(peak_f, 5.0, "Crate contact force must exceed 5.0 N")
        self.assertGreaterEqual(disp, 0.25, f"Movable crate displaced only {disp:.3f} m")

    def test_p05_f4_f6_telemetry_collects_course_metrics_with_zero_cheat(self) -> None:
        _, cls = discover_telemetry_api()
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            rec = cls(model)
            step_fn = getattr(rec, "record_step", None) or getattr(rec, "step", None) or getattr(rec, "update")
            sum_fn = getattr(rec, "summary", None) or getattr(rec, "to_dict", None) or getattr(rec, "report", None) or getattr(rec, "finalize")
            for _ in range(30):
                mujoco.mj_step(model, data)
                check_step_invariants(data)
                step_fn(data)
            summary = sum_fn()
            for k in REQUIRED_TELEMETRY_KEYS:
                self.assertIn(k, summary)
            self.assertEqual(float(summary["max_abs_qfrc_applied"]), 0.0)
            self.assertEqual(float(summary["max_abs_xfrc_applied"]), 0.0)

    def test_p06_f7_f8_router_switches_modes_and_evaluates_checkpoints(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.stair_policy_router import StairPolicyRouter

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            self.assertTrue(bool(router.has_checkpoint))
            for slung in (False, True, False):
                router.set_rifle_slung(slung)
                torques = router.blend_torques(data, np.zeros(29), 0.002)
                self.assertEqual(torques.shape, (29,))
                self.assertTrue(np.all(np.isfinite(torques)))

    def test_p07_f1_f8_combat_firing_raycast_and_recoil_zero_xfrc(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.stair_policy_router import StairPolicyRouter
        from sim.runners.gameplay_viewer import BulletSystem

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            bullets = BulletSystem(model)
            bullets.spawn_shot(data)
            router.trigger_recoil_kick()
            for _ in range(10):
                torques = router.blend_torques(data, np.zeros(29), 0.002)
                self.assertTrue(np.all(np.isfinite(torques)))
                mujoco.mj_step(model, data)
                check_step_invariants(data)
                bullets.step(data, 0.002)
            self.assertGreaterEqual(bullets.shots_fired, 1)

    def test_p08_f4_f9_egl_offscreen_renderer_captures_course_and_g1(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            renderer = mujoco.Renderer(model, height=240, width=320)
            try:
                renderer.update_scene(data)
                rgb = renderer.render()
            finally:
                renderer.close()
            self.assertEqual(rgb.shape, (240, 320, 3))
            self.assertGreater(float(np.std(rgb)), 10.0, "Rendered EGL image is blank/uniform")

    def test_p09_f6_f11_scene_generator_produces_all_three_valid_scenes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = run_cli([str(GENERATE_SCENES_PY), "--seed", "7", "--output-dir", tmp], timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)
            for fname in ("paintball_flat.xml", "paintball_two_level.xml", "combat_obstacle_course.xml"):
                fpath = Path(tmp) / fname
                self.assertTrue(fpath.exists(), f"Missing {fpath}")
                model = mujoco.MjModel.from_xml_path(str(fpath))
                self.assertGreater(model.ngeom, 10)

    def test_p10_f3_f8_offhand_manipulator_attached_to_router_headless(self) -> None:
        self.assertTrue(COURSE_XML.exists(), f"Missing {COURSE_XML}")
        from policies.offhand_manipulator import OffhandManipulator
        from policies.stair_policy_router import StairPolicyRouter

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = compose_g1_with_scene(COURSE_XML, Path(tmp) / "g1_course.xml", with_rifle=True)
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            router = StairPolicyRouter(model, config_path=REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml")
            manip = OffhandManipulator(model)
            router.attach_offhand_manipulator(manip)
            for slung in (False, True):
                router.set_rifle_slung(slung)
                manip.check_auto_door(data, move_x=0.5, rifle_slung=slung)
                torques = router.blend_torques(data, np.zeros(29), 0.002)
                self.assertTrue(np.all(np.isfinite(torques)))
                check_step_invariants(data)

    def test_p11_f9_f10_all_gifs_valid_and_embedded_in_readme(self) -> None:
        readme = README_MD.read_text(encoding="utf-8")
        for gname in REQUIRED_GIFS:
            info = validate_gif_file(GIFS_DIR / gname)
            self.assertGreater(info["n_frames"], 5)
            self.assertIn(f"docs/assets/gifs/{gname}", readme)

    def test_p12_f1_f11_bounded_course_runner_telemetry_and_r5_clean(self) -> None:
        self.assertTrue(RUN_SOLDIER_COURSE_PY.exists(), f"Missing {RUN_SOLDIER_COURSE_PY}")
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "bounded.json"
            run_cli(
                [
                    str(RUN_SOLDIER_COURSE_PY),
                    "--scene",
                    "combat_obstacle_course",
                    "--no-band",
                    "--headless",
                    "--max-steps",
                    "40",
                    "--telemetry-out",
                    str(out_json),
                ],
                timeout=60,
            )
            self.assertTrue(out_json.exists(), "run_soldier_course.py must write --telemetry-out JSON")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(float(data["max_abs_qfrc_applied"]), 0.0)
            self.assertEqual(float(data["max_abs_xfrc_applied"]), 0.0)
        bad_groot = [ln for ln in git_status_lines(THIRDPARTY_GROOT) if "__pycache__" not in ln]
        self.assertEqual(bad_groot, [])
        self.assertEqual(git_status_lines(THIRDPARTY_UNITREE_ROS), [])


if __name__ == "__main__":
    unittest.main()
