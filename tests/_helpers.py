"""Shared opaque-box verification helpers for the GNDM 4-tier E2E test suite.

All helpers interact strictly through public interfaces (MJCF scenes, `compose_g1_arena_xml`,
MuJoCo `MjModel`/`MjData`, `mj_contactForce`, CLI entrypoints, ONNX checkpoints, GIFs,
`README.md`, and `git status`). No helper ever modifies implementation files or injects
`qfrc_applied` / `xfrc_applied` cheat forces.
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCENES_DIR = REPO_ROOT / "sim" / "mjcf" / "scenes"
COURSE_XML = SCENES_DIR / "combat_obstacle_course.xml"
FLAT_XML = SCENES_DIR / "paintball_flat.xml"
TWO_LEVEL_XML = SCENES_DIR / "paintball_two_level.xml"
GENERATE_SCENES_PY = REPO_ROOT / "sim" / "mjcf" / "generate_scenes.py"
RUN_PAINTBALL_PY = REPO_ROOT / "sim" / "runners" / "run_paintball_sim.py"
RUN_SOLDIER_COURSE_PY = REPO_ROOT / "sim" / "runners" / "run_soldier_course.py"
CAPTURE_GIFS_PY = REPO_ROOT / "sim" / "runners" / "capture_gifs.py"
TELEMETRY_PY = REPO_ROOT / "sim" / "telemetry.py"
OFFHAND_PY = REPO_ROOT / "policies" / "offhand_manipulator.py"
ROUTER_PY = REPO_ROOT / "policies" / "stair_policy_router.py"
GENERAL_SOLDIER_PY = REPO_ROOT / "policies" / "general_soldier.py"
README_MD = REPO_ROOT / "README.md"
JUSTFILE = REPO_ROOT / "justfile"
GIFS_DIR = REPO_ROOT / "docs" / "assets" / "gifs"
CHECKPOINTS_DIR = REPO_ROOT / "policies" / "checkpoints"
THIRDPARTY_GROOT = REPO_ROOT / "thirdparty" / "GR00T-WholeBodyControl"
THIRDPARTY_UNITREE_ROS = REPO_ROOT / "thirdparty" / "unitree_ros"

REQUIRED_WAYPOINTS = (
    "wp_start",
    "wp_hand_door",
    "wp_after_hand_door",
    "wp_obstacles",
    "wp_kick_door",
    "wp_after_kick_door",
    "wp_finish",
)

REQUIRED_GIFS = (
    "training_progression.gif",
    "obstacle_course_full.gif",
    "hand_door_push.gif",
    "foot_door_kick.gif",
    "combat_operations.gif",
)

REQUIRED_TELEMETRY_KEYS = (
    "max_abs_qfrc_applied",
    "max_abs_xfrc_applied",
    "hand_door_max_force_n",
    "hand_door_max_angle_rad",
    "foot_door_max_force_n",
    "foot_door_max_angle_rad",
    "min_pelvis_z_m",
    "fell",
    "waypoints_reached",
    "shots_fired",
    "targets_hit",
    "completed",
    "duration_s",
)


def _is_zero_ast(node: ast.AST) -> bool:
    """Return True only if `node` statically represents zero / zeros."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and float(node.value) == 0.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_zero_ast(node.operand)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_zero_ast(el) for el in node.elts)
    if isinstance(node, ast.Call):
        fn = node.func
        fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fname in ("zeros", "zeros_like"):
            return True
    return False


def _target_touches_cheat_attr(target: ast.AST) -> str | None:
    """Return 'qfrc_applied' or 'xfrc_applied' if an assignment target mutates it."""
    cur = target
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Attribute) and cur.attr in ("qfrc_applied", "xfrc_applied"):
        return cur.attr
    return None


def audit_file_zero_cheat_forces(path: Path) -> list[str]:
    """AST audit returning a list of non-zero qfrc_applied / xfrc_applied writes."""
    if not path.exists():
        return [f"{path}: file missing"]
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                attr = _target_touches_cheat_attr(tgt)
                if attr and not _is_zero_ast(node.value):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: non-zero write to {attr}")
        elif isinstance(node, ast.AugAssign):
            attr = _target_touches_cheat_attr(node.target)
            if attr:
                violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: augmented write to {attr}")
        elif isinstance(node, ast.Call):
            # Catch np.copyto(data.xfrc_applied, ...) or data.xfrc_applied.fill(...)
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "fill":
                attr = _target_touches_cheat_attr(fn.value)
                if attr and node.args and not _is_zero_ast(node.args[0]):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: .fill() write to {attr}")
    return violations


def audit_gndm_code_zero_cheat_forces() -> list[str]:
    """Audit all Python files under `policies/` and `sim/` for cheat force writes."""
    violations: list[str] = []
    for folder in (REPO_ROOT / "policies", REPO_ROOT / "sim"):
        if not folder.exists():
            continue
        for py in sorted(folder.rglob("*.py")):
            violations.extend(audit_file_zero_cheat_forces(py))
    return violations


def run_cli(
    args: list[str],
    *,
    timeout: int = 120,
    cwd: Path | None = None,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command inside the current Python environment (`.venv_sim` in `gndm-dev`)."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ""
    env["MUJOCO_GL"] = "egl"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def compose_g1_with_scene(
    scene_xml: Path,
    out_xml: Path,
    *,
    spawn_xyz: tuple[float, float, float] = (0.0, 0.0, 0.90),
    spawn_yaw: float = 0.0,
    with_rifle: bool = True,
    foregrip_lock: bool = True,
) -> Path:
    """Compose G1 + arena XML via the public `compose_g1_arena_xml` entrypoint."""
    from sim.runners.run_paintball_sim import compose_g1_arena_xml

    return compose_g1_arena_xml(
        scene_xml,
        spawn_xyz,
        spawn_yaw,
        out_xml,
        with_rifle=with_rifle,
        foregrip_lock=foregrip_lock,
    )


def get_body_geom_ids(model: mujoco.MjModel, body_names: tuple[str, ...]) -> set[int]:
    """Collect all geom IDs belonging to any body in `body_names` (or descendants)."""
    target_bids: set[int] = set()
    for name in body_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            target_bids.add(bid)
    # Include descendant bodies (except m4a1_rifle)
    rifle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
    changed = True
    while changed:
        changed = False
        for b in range(model.nbody):
            if b == rifle_bid or b in target_bids:
                continue
            if int(model.body_parentid[b]) in target_bids:
                target_bids.add(b)
                changed = True
    gids: set[int] = set()
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) in target_bids:
            gids.add(gid)
    return gids


def get_prefix_body_geom_ids(model: mujoco.MjModel, body_prefixes: tuple[str, ...]) -> set[int]:
    """Collect all geom IDs belonging to bodies whose names start with any prefix."""
    gids: set[int] = set()
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith(body_prefixes):
            gids.add(gid)
    return gids


def max_contact_force_between(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geoms_a: set[int],
    geoms_b: set[int],
) -> float:
    """Compute peak 3D contact force magnitude (N) between geom sets `geoms_a` and `geoms_b`."""
    if not geoms_a or not geoms_b:
        return 0.0
    peak = 0.0
    f6 = np.zeros(6, dtype=np.float64)
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 in geoms_a and g2 in geoms_b) or (g1 in geoms_b and g2 in geoms_a):
            mujoco.mj_contactForce(model, data, i, f6)
            mag = float(np.linalg.norm(f6[:3]))
            if mag > peak:
                peak = mag
    return peak


def check_step_invariants(data: mujoco.MjData, tol: float = 1e-9) -> tuple[float, float]:
    """Verify finite states and zero cheat forces on a live `MjData` step."""
    if not (
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
        and np.all(np.isfinite(data.qacc))
    ):
        raise AssertionError("Non-finite NaN/Inf detected in MuJoCo state (qpos/qvel/qacc)")
    qfrc_max = float(np.max(np.abs(data.qfrc_applied))) if data.qfrc_applied.size else 0.0
    xfrc_max = float(np.max(np.abs(data.xfrc_applied))) if data.xfrc_applied.size else 0.0
    if qfrc_max > tol:
        raise AssertionError(f"Cheat force violation: max |qfrc_applied| = {qfrc_max:.6g} > {tol}")
    if xfrc_max > tol:
        raise AssertionError(f"Cheat force violation: max |xfrc_applied| = {xfrc_max:.6g} > {tol}")
    return qfrc_max, xfrc_max


def get_site_positions(xml_path: Path, prefix: str = "wp_") -> dict[str, np.ndarray]:
    """Load `xml_path` in MuJoCo and return world positions of all sites starting with `prefix`."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out: dict[str, np.ndarray] = {}
    for sid in range(model.nsite):
        sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
        if sname.startswith(prefix):
            out[sname] = data.site_xpos[sid].copy()
    return out


def discover_door_hinges(model: mujoco.MjModel, prefix: str) -> list[tuple[str, int, int, int]]:
    """Return list of `(joint_name, joint_id, qpos_adr, body_id)` for hinges starting with `prefix`."""
    doors: list[tuple[str, int, int, int]] = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname.startswith(prefix) and jname.endswith("_hinge"):
            doors.append(
                (jname, jid, int(model.jnt_qposadr[jid]), int(model.jnt_bodyid[jid]))
            )
    return doors


def run_door_striker_probe(
    scene_xml: Path,
    door_prefix: str,
    *,
    motor_force_n: float,
    striker_mass_kg: float = 3.5,
    hit_z_override: float | None = None,
    n_steps: int = 450,
) -> dict[str, float]:
    """Pure-physics MuJoCo door test using a 1-DOF actuator-driven physical striker.

    ZERO `qfrc_applied` and ZERO `xfrc_applied` are used: the striker body moves on a
    MuJoCo slide joint driven solely by a `<motor>` joint actuator (`mj_data.ctrl`).
    """
    base_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    base_data = mujoco.MjData(base_model)
    mujoco.mj_forward(base_model, base_data)

    doors = discover_door_hinges(base_model, door_prefix)
    if not doors:
        raise AssertionError(f"No door hinge matching '{door_prefix}*_hinge' in {scene_xml}")
    jname, jid, _, door_bid = doors[0]

    # Pick open direction allowed by hinge range
    q_min, q_max = float(base_model.jnt_range[jid, 0]), float(base_model.jnt_range[jid, 1])
    swing_sign = 1.0 if abs(q_max) >= abs(q_min) else -1.0

    # Find target geom on the door (kickplate for door_kick, handle/panel for door_hand)
    door_geoms = [g for g in range(base_model.ngeom) if int(base_model.geom_bodyid[g]) == door_bid]
    target_gid = None
    for g in door_geoms:
        gname = mujoco.mj_id2name(base_model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if door_prefix == "door_kick" and "kickplate" in gname:
            target_gid = g
            break
        if door_prefix == "door_hand" and ("pushplate" in gname or "panel" in gname):
            target_gid = g
            if "pushplate" in gname:
                break
    if target_gid is None and door_geoms:
        target_gid = door_geoms[0]
    if target_gid is None:
        raise AssertionError(f"Door body for {jname} has no geoms")

    # Door body local +X is along panel width, +Y is normal (+swing_sign direction)
    door_pos = base_data.xpos[door_bid].copy()
    door_R = base_data.xmat[door_bid].reshape(3, 3).copy()
    local_x = door_R[:, 0]
    local_y = door_R[:, 1]
    push_dir = swing_sign * local_y
    push_dir = push_dir / max(float(np.linalg.norm(push_dir)), 1e-9)

    # Strike directly at the target geom center (kickplate / pushplate / panel)
    target_pos = base_data.geom_xpos[target_gid].copy()
    strike_xy = target_pos[:2]
    if hit_z_override is not None:
        strike_z = float(hit_z_override)
    elif door_prefix == "door_hand":
        # Push upper pushplate zone (above protruding 0.96 m lever handle) so straight-line slide doesn't hook handle
        strike_z = max(float(target_pos[2]), 1.12)
    else:
        strike_z = float(target_pos[2])

    half_t = float(base_model.geom_size[target_gid, 1])
    is_gentle_nudge = motor_force_n <= 20.0
    if is_gentle_nudge:
        gap = 0.0005
        ramp_steps = 100
    elif door_prefix == "door_hand":
        gap = 0.01
        ramp_steps = 20
        n_steps = max(n_steps, 800)
    else:
        gap = 0.10
        ramp_steps = 1

    # Place striker behind the door face along -push_dir
    start_pos = np.array([strike_xy[0], strike_xy[1], strike_z], dtype=np.float64) - push_dir * (
        0.045 + half_t + gap
    )

    tree = ET.parse(scene_xml)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Resolve any relative asset paths (e.g. hfields)
    asset = root.find("asset")
    if asset is not None:
        for child in asset:
            if "file" in child.attrib:
                p = Path(child.attrib["file"])
                if not p.is_absolute():
                    child.attrib["file"] = str((scene_xml.parent / p).resolve())

    striker_body = ET.SubElement(
        worldbody,
        "body",
        name="test_phys_striker",
        pos=f"{start_pos[0]:.5f} {start_pos[1]:.5f} {start_pos[2]:.5f}",
    )
    ET.SubElement(
        striker_body,
        "joint",
        name="test_striker_slide",
        type="slide",
        axis=f"{push_dir[0]:.6f} {push_dir[1]:.6f} {push_dir[2]:.6f}",
        limited="true",
        range="-0.20 1.80",
        damping="2.0",
    )
    ET.SubElement(
        striker_body,
        "geom",
        name="test_striker_geom",
        type="sphere",
        size="0.045",
        mass=f"{striker_mass_kg:.3f}",
        contype="1",
        conaffinity="1",
        friction="0.8 0.005 0.0001",
    )
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    ET.SubElement(
        actuator,
        "motor",
        name="test_striker_motor",
        joint="test_striker_slide",
        gear="1",
        ctrlrange="-500 500",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_xml = Path(tmpdir) / "door_probe.xml"
        ET.ElementTree(root).write(tmp_xml, encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(tmp_xml))
        data = mujoco.MjData(model)

    striker_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "test_striker_geom")
    motor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "test_striker_motor")
    hinge_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    hinge_qadr = int(model.jnt_qposadr[hinge_jid])
    hinge_bid = int(model.jnt_bodyid[hinge_jid])
    door_geom_set = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == hinge_bid}

    peak_force = 0.0
    max_angle = 0.0
    end_angle = 0.0
    for step in range(n_steps):
        scale = min(1.0, (step + 1) / ramp_steps) if ramp_steps > 0 else 1.0
        # Drive striker during first 65% of probe, then release motor to observe latch/swing
        data.ctrl[motor_id] = float(motor_force_n * scale) if step < int(n_steps * 0.65) else 0.0
        mujoco.mj_step(model, data)
        check_step_invariants(data)
        f = max_contact_force_between(model, data, {striker_gid}, door_geom_set)
        if f > peak_force:
            peak_force = f
        ang = abs(float(data.qpos[hinge_qadr]))
        if ang > max_angle:
            max_angle = ang
        end_angle = ang

    return {
        "peak_force_n": peak_force,
        "max_angle_rad": max_angle,
        "end_angle_rad": end_angle,
    }


def validate_gif_file(gif_path: Path) -> dict[str, object]:
    """Validate an animated GIF file via PIL (header, resolution, frame count, non-blank, motion)."""
    if not gif_path.exists():
        raise AssertionError(f"GIF file missing: {gif_path}")
    raw_hdr = gif_path.read_bytes()[:6]
    if raw_hdr not in (b"GIF87a", b"GIF89a"):
        raise AssertionError(f"{gif_path} invalid GIF header: {raw_hdr!r}")

    with Image.open(gif_path) as img:
        n_frames = int(getattr(img, "n_frames", 1))
        width, height = img.size
        durations: list[int] = []
        sample_indices = sorted({0, n_frames // 3, (2 * n_frames) // 3, max(0, n_frames - 1)})
        frames_rgb: list[np.ndarray] = []
        for idx in sample_indices:
            img.seek(idx)
            durations.append(int(img.info.get("duration", 0)))
            frames_rgb.append(np.asarray(img.convert("RGB"), dtype=np.float32))

    # Non-blank & motion metrics
    stds = [float(np.std(f)) for f in frames_rgb]
    motion_diff = 0.0
    if len(frames_rgb) >= 2:
        diffs = [float(np.mean(np.abs(frames_rgb[i + 1] - frames_rgb[i]))) for i in range(len(frames_rgb) - 1)]
        motion_diff = max(diffs)

    return {
        "path": str(gif_path),
        "bytes": gif_path.stat().st_size,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "min_rgb_std": min(stds) if stds else 0.0,
        "max_frame_diff": motion_diff,
        "durations_ms": durations,
    }


def discover_telemetry_api():
    """Opaque-box discovery of `sim/telemetry.py` recorder class if present."""
    if not TELEMETRY_PY.exists():
        raise AssertionError(f"Telemetry module missing: {TELEMETRY_PY}")
    mod = importlib.import_module("sim.telemetry")
    for attr_name in dir(mod):
        obj = getattr(mod, attr_name)
        if isinstance(obj, type) and any(
            hasattr(obj, m) for m in ("record_step", "step", "update")
        ) and any(hasattr(obj, s) for s in ("summary", "to_dict", "report", "finalize")):
            return mod, obj
    raise AssertionError(
        "sim/telemetry.py does not expose a telemetry recorder class with step/record_step and summary/to_dict"
    )


def git_status_lines(repo_dir: Path) -> list[str]:
    """Return non-empty `git status --porcelain` lines for `repo_dir`."""
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(f"git status failed on {repo_dir}: {res.stderr}")
    return [line for line in res.stdout.splitlines() if line.strip()]
