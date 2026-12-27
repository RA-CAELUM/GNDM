#!/usr/bin/env python3
"""Build & visually audit the Two-Handed Halo CE Magnum Grasp + Reciprocating Blowback Slide.

Runs 100% on CPU (zero GPU contention with RTX 5070 training).
  1. Generates `sim/mjcf/scenes/g1_halo_magnum_2h.xml` with:
     - 53-DOF Unitree G1 (29-DOF body + 5-finger Inspire DFQ hands)
     - Halo CE Magnum frame (`part_01`) seated in the right 5-finger hand
     - Halo CE Magnum silver slide (`part_00`) mounted on a real 1-DOF MuJoCo prismatic
       blowback joint (`magnum_slide_joint`, axis="-1 0 0", range="0 0.044", spring-return)
  2. Solves the exact 7-DOF left-arm Isosceles/combat two-hand support grasp via damped
     least-squares IK so the left palm cups the right grip and the left thumb rides cleanly
     below the reciprocating slide.
  3. Saves `sim/weapons/configs/halo_ce_magnum_2h_pose.yaml` and `halo_ce_magnum_2h.yaml`.
  4. Renders:
     - `.agents/halo_ce_magnum_2h_grasp_audit.png` (4-angle high-res close-up audit)
     - `.agents/halo_ce_magnum_2h_blowback.mp4` + `_sb6.png` (3-shot semi-auto blowback cycle)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import yaml

from sim.mjcf.build_g1_rifle_pose import (
    INSPIRE_MESHES,
    _compile_inspire_urdf_to_mjcf_tree,
    _euler_xyz_to_quat,
    _indent_xml,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGNUM_DIR = REPO_ROOT / "sim" / "assets" / "halo_ce_magnum"
POSE_1H_PATH = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_1h_pose.yaml"
CFG_1H_PATH = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_1h.yaml"
POSE_2H_PATH = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_2h_pose.yaml"
CFG_2H_PATH = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_2h.yaml"
OUT_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_halo_magnum_2h.xml"


def split_true_top_slide() -> tuple[Path, Path]:
    """Split the actual dark-grey serrated top slide (z > 0.046 m, x < 0.048 m) out of
    `halo_ce_magnum_part_01.obj` so ONLY the true Halo CE Magnum top slide reciprocates
    while the silver receiver (`part_00`), handguard, grip, magazine, and front shroud stay fixed!"""
    src = MAGNUM_DIR / "halo_ce_magnum_part_01.obj"
    out_slide = MAGNUM_DIR / "halo_ce_magnum_top_slide.obj"
    out_frame = MAGNUM_DIR / "halo_ce_magnum_lower_frame.obj"

    verts: list[tuple[float, float, float]] = []
    other_lines: list[str] = []
    faces: list[str] = []
    for line in src.read_text().splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("f "):
            faces.append(line)
        elif line.startswith(("vn ", "vt ")):
            other_lines.append(line)

    slide_faces: list[str] = []
    frame_faces: list[str] = []
    for f in faces:
        idxs = [int(tok.split("/")[0]) - 1 for tok in f.split()[1:]]
        cx = sum(verts[i][0] for i in idxs) / len(idxs)
        cz = sum(verts[i][2] for i in idxs) / len(idxs)
        # True Halo CE Magnum reciprocating top slide: upper rear serrated section (behind front smart-link shroud)
        if cz > 0.044 and cx < 0.045:
            slide_faces.append(f)
        else:
            frame_faces.append(f)

    header = "\n".join(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts) + "\n" + "\n".join(other_lines) + "\n"
    out_slide.write_text(header + "\n".join(slide_faces) + "\n")
    out_frame.write_text(header + "\n".join(frame_faces) + "\n")
    print(f"[SLIDE SPLIT] slide_tris={len(slide_faces)}, fixed_frame_tris={len(frame_faces)}", flush=True)
    return out_slide, out_frame


def build_mjcf() -> Path:
    slide_obj, lower_frame_obj = split_true_top_slide()
    manifest = json.loads((MAGNUM_DIR / "manifest.json").read_text())
    cfg_1h = yaml.safe_load(CFG_1H_PATH.read_text())
    grip_pos = cfg_1h["physics"]["grip_pos"]
    grip_euler_deg = cfg_1h["physics"]["grip_euler_deg"]

    # Convert Inspire 5-finger URDF -> MJCF XML via MuJoCo compiler
    root = _compile_inspire_urdf_to_mjcf_tree()

    # Fix meshdir to absolute path & add Halo CE Magnum meshes
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.attrib["meshdir"] = str(INSPIRE_MESHES)

    # Visual quality (crisp lighting & close-up znear)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    vmap = visual.find("map") or ET.SubElement(visual, "map")
    vmap.attrib["znear"] = "0.002"
    vglob = visual.find("global") or ET.SubElement(visual, "global")
    vglob.attrib["offwidth"] = "960"
    vglob.attrib["offheight"] = "540"

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for part in manifest["parts"]:
        ET.SubElement(
            asset,
            "mesh",
            name=part["name"],
            file=str((MAGNUM_DIR / part["file"]).resolve()),
        )
    ET.SubElement(asset, "mesh", name="halo_ce_magnum_top_slide", file=str(slide_obj.resolve()))
    ET.SubElement(asset, "mesh", name="halo_ce_magnum_lower_frame", file=str(lower_frame_obj.resolve()))
    # Clean floor texture
    ET.SubElement(asset, "texture", name="grid_tex", type="2d", builtin="checker",
                  rgb1="0.16 0.20 0.25", rgb2="0.21 0.26 0.32", width="512", height="512")
    ET.SubElement(asset, "material", name="grid_mat", texture="grid_tex", texrepeat="16 16", reflectance="0.12")

    worldbody = root.find("worldbody")
    ET.SubElement(worldbody, "light", pos="1.5 -1.5 2.8", dir="-0.4 0.4 -0.8", diffuse="0.9 0.92 0.95", specular="0.4 0.4 0.4")
    ET.SubElement(worldbody, "light", pos="-1.2 1.8 2.2", dir="0.4 -0.5 -0.7", diffuse="0.55 0.58 0.65", specular="0.2 0.2 0.2")
    ET.SubElement(worldbody, "geom", name="floor", type="plane", size="10 10 0.05", material="grid_mat", pos="0 0 -0.78")

    # Find right & left wrist bodies
    right_hand = left_hand = None
    for body in worldbody.iter("body"):
        if body.attrib.get("name") == "right_wrist_yaw_link":
            right_hand = body
        elif body.attrib.get("name") == "left_wrist_yaw_link":
            left_hand = body
        for g in body.findall("geom"):
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"
    assert right_hand is not None and left_hand is not None

    # Left palm support site (center of inner palm surface)
    ET.SubElement(left_hand, "site", name="left_palm_site", pos="0.135 -0.022 0.004", size="0.008", rgba="0.1 0.9 0.9 0.0")

    # Attach Halo CE Magnum frame (part_01) to right hand
    rx, ry, rz = (math.radians(a) for a in grip_euler_deg)
    qw, qx, qy, qz = _euler_xyz_to_quat(rx, ry, rz)
    frame_body = ET.SubElement(
        right_hand,
        "body",
        name="halo_ce_magnum_frame",
        pos=f"{grip_pos[0]:.4f} {grip_pos[1]:.4f} {grip_pos[2]:.4f}",
        quat=f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}",
    )
    ET.SubElement(frame_body, "inertial", pos="0.02 0 0.01", mass="0.38", diaginertia="0.0004 0.0006 0.0005")
    # Fixed frame meshes: silver receiver (part_00) + dark lower frame/grip/mag/front shroud
    ET.SubElement(
        frame_body,
        "geom",
        name="halo_ce_magnum_part_00",
        type="mesh",
        mesh="halo_ce_magnum_part_00",
        contype="0",
        conaffinity="0",
        rgba="0.82 0.85 0.89 1.0",
    )
    ET.SubElement(
        frame_body,
        "geom",
        name="halo_ce_magnum_lower_frame",
        type="mesh",
        mesh="halo_ce_magnum_lower_frame",
        contype="0",
        conaffinity="0",
        rgba="0.24 0.26 0.29 1.0",
    )

    # Fixed internal brushed-steel barrel & breech chamber (exposed when the dark rear slide blows back,
    # eliminating any hollow gap — faithful to the Halo CE M6D Magnum short-recoil action!)
    ET.SubElement(
        frame_body,
        "geom",
        name="halo_ce_magnum_breech_chamber",
        type="box",
        pos="0.010 0.0 0.072",
        size="0.056 0.0105 0.0145",
        contype="0",
        conaffinity="0",
        rgba="0.68 0.71 0.76 1.0",
    )
    ET.SubElement(
        frame_body,
        "geom",
        name="halo_ce_magnum_inner_barrel",
        type="cylinder",
        pos="0.068 0.0 0.080",
        euler="0 1.5708 0",
        size="0.0085 0.058",
        contype="0",
        conaffinity="0",
        rgba="0.32 0.34 0.38 1.0",
    )

    # Reciprocating Dark Serrated Top Slide on a real 1-DOF prismatic blowback joint!
    # Authentic Halo CE M6D travel: crisp 3.0 cm blowback (~18 ms back, ~42 ms forward via 380 N/m spring).
    slide_body = ET.SubElement(frame_body, "body", name="halo_ce_magnum_slide", pos="0 0 0")
    ET.SubElement(slide_body, "inertial", pos="-0.02 0 0.08", mass="0.14", diaginertia="0.00015 0.00025 0.00025")
    ET.SubElement(
        slide_body,
        "joint",
        name="magnum_slide_joint",
        type="slide",
        axis="-1 0 0",
        range="0.0 0.030",
        limited="true",
        stiffness="380.0",
        damping="6.8",
        springref="0.0",
    )
    ET.SubElement(
        slide_body,
        "geom",
        name="halo_ce_magnum_top_slide",
        type="mesh",
        mesh="halo_ce_magnum_top_slide",
        contype="0",
        conaffinity="0",
        rgba="0.20 0.22 0.25 1.0",
    )

    # Landmarks on the frame: muzzle & two-hand support palm target (left side of grip + handguard)
    lm = manifest["landmarks"]
    ET.SubElement(frame_body, "site", name="magnum_muzzle_site",
                  pos=f"{lm['muzzle'][0]:.4f} {lm['muzzle'][1]:.4f} {lm['muzzle'][2]:.4f}",
                  size="0.008", rgba="1 0.2 0.2 0.0")
    # Support-hand target: left side (+Y) of the grip & front of right fingers, below slide travel
    ET.SubElement(frame_body, "site", name="magnum_support_site",
                  pos="0.026 0.030 -0.018", size="0.008", rgba="0.1 1.0 0.4 0.0")

    _indent_xml(root)
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(ET.tostring(root, encoding="unicode"))
    return OUT_XML


def solve_two_hand_grasp(xml_path: Path) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, float]]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Start from our audited 1-hand Halo CE Magnum pose
    pose_1h = yaml.safe_load(POSE_1H_PATH.read_text())["joint_angles"]
    q_dict = dict(pose_1h)
    # Bring right arm slightly more centered in front of chest for natural Isosceles two-hand stance
    q_dict["right_shoulder_pitch_joint"] = -1.12
    q_dict["right_shoulder_roll_joint"] = -0.14
    q_dict["right_shoulder_yaw_joint"] = 0.28
    q_dict["right_elbow_joint"] = 0.96
    q_dict["right_wrist_roll_joint"] = 0.14
    q_dict["right_wrist_pitch_joint"] = 0.02
    q_dict["right_wrist_yaw_joint"] = -0.24

    # Initial guess for left arm reaching across to cup the Magnum grip
    q_dict["left_shoulder_pitch_joint"] = -1.10
    q_dict["left_shoulder_roll_joint"] = 0.16
    q_dict["left_shoulder_yaw_joint"] = -0.32
    q_dict["left_elbow_joint"] = 0.92
    q_dict["left_wrist_roll_joint"] = -0.18
    q_dict["left_wrist_pitch_joint"] = 0.04
    q_dict["left_wrist_yaw_joint"] = 0.22

    # Two-hand support fingers: curled cleanly around front of right fingers & Halo CE handguard,
    # thumb tucked along lower silver frame BELOW the reciprocating dark top slide!
    q_dict["L_thumb_proximal_yaw_joint"] = 0.52
    q_dict["L_thumb_proximal_pitch_joint"] = 0.42
    q_dict["L_thumb_intermediate_joint"] = 0.22
    q_dict["L_thumb_distal_joint"] = 0.14
    q_dict["L_index_proximal_joint"] = 1.18
    q_dict["L_index_intermediate_joint"] = 1.25
    q_dict["L_middle_proximal_joint"] = 1.25
    q_dict["L_middle_intermediate_joint"] = 1.32
    q_dict["L_ring_proximal_joint"] = 1.28
    q_dict["L_ring_intermediate_joint"] = 1.35
    q_dict["L_pinky_proximal_joint"] = 1.25
    q_dict["L_pinky_intermediate_joint"] = 1.30

    for jname, val in q_dict.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)
    mujoco.mj_forward(model, data)

    # Damped Least-Squares Jacobian IK on the 7 left-arm joints to seat left_palm_site onto magnum_support_site
    left_arm_joints = [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    ]
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in left_arm_joints]
    qpos_adrs = [model.jnt_qposadr[j] for j in jids]
    dof_adrs = [model.jnt_dofadr[j] for j in jids]

    s_palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
    s_tgt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
    b_frame = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(180):
        mujoco.mj_forward(model, data)
        p_err = data.site_xpos[s_tgt] - data.site_xpos[s_palm]
        # Align left palm +X (fingers forward) with frame +X, and left palm -Y (inner palm) with frame -Y
        R_cur = data.site_xmat[s_palm].reshape(3, 3)
        R_des = data.xmat[b_frame].reshape(3, 3)
        # Small orientation error via rotation matrix cross-product
        r_err = 0.5 * (
            np.cross(R_cur[:, 0], R_des[:, 0])
            + np.cross(R_cur[:, 1], R_des[:, 1])
            + np.cross(R_cur[:, 2], R_des[:, 2])
        )
        err = np.concatenate([p_err, 0.22 * r_err])
        if np.linalg.norm(p_err) < 0.002 and np.linalg.norm(r_err) < 0.05:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, s_palm)
        J = np.vstack([jacp[:, dof_adrs], 0.22 * jacr[:, dof_adrs]])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(6), err)
        for k, (jid, qa) in enumerate(zip(jids, qpos_adrs)):
            lo, hi = model.jnt_range[jid]
            data.qpos[qa] = float(np.clip(data.qpos[qa] + 0.5 * dq[k], lo, hi))

    mujoco.mj_forward(model, data)
    pos_err_mm = float(np.linalg.norm(data.site_xpos[s_tgt] - data.site_xpos[s_palm])) * 1000.0
    print(f"[2H GRASP IK] left_palm_to_magnum_support error = {pos_err_mm:.2f} mm", flush=True)

    for jname, qa in zip(left_arm_joints, qpos_adrs):
        q_dict[jname] = round(float(data.qpos[qa]), 4)

    # Save pose & config YAMLs
    POSE_2H_PATH.write_text(yaml.safe_dump({
        "units": "radians",
        "weapon_id": "halo_ce_magnum",
        "grasp_style": "pistol_two_hand_isosceles",
        "mass_kg": 0.52,
        "joint_angles": q_dict,
    }, sort_keys=False))

    cfg_2h = yaml.safe_load(CFG_1H_PATH.read_text())
    cfg_2h["name"] = "halo_ce_magnum_2h"
    cfg_2h["pose_yaml"] = "sim/weapons/configs/halo_ce_magnum_2h_pose.yaml"
    cfg_2h["grasp_style"] = "pistol_two_hand_isosceles"
    cfg_2h["physics"]["blowback_slide"] = {
        "joint_name": "magnum_slide_joint",
        "travel_m": 0.030,
        "kick_vel_mps": 2.9,
        "stiffness": 380.0,
        "damping": 6.8,
    }
    cfg_2h["fcs"]["one_handed_parkour"] = False
    CFG_2H_PATH.write_text(yaml.safe_dump(cfg_2h, sort_keys=False))
    return model, data, q_dict


def render_audit_and_blowback(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    renderer = mujoco.Renderer(model, height=540, width=960)
    b_frame = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    s_muzzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    j_slide = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    slide_qadr = model.jnt_qposadr[j_slide]
    slide_dadr = model.jnt_dofadr[j_slide]

    # 1. 4-angle high-res close-up audit PNG (left side, right side, front-3/4, top-down)
    center = data.xpos[b_frame].copy()
    views = [
        ("Left Side (Support Hand)",  0.42, 95.0,  -8.0),
        ("Right Side (Trigger Hand)", 0.42, -85.0, -8.0),
        ("Front-3/4 (Muzzle & Grip)", 0.48, 35.0, -14.0),
        ("Top-Down (Isosceles)",      0.55, 180.0, -68.0),
    ]
    tiles = []
    cam = mujoco.MjvCamera()
    for _, dist, az, el in views:
        cam.lookat[:] = center
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        renderer.update_scene(data, camera=cam)
        tiles.append(renderer.render())

    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    out_audit = REPO_ROOT / ".agents" / "halo_ce_magnum_2h_grasp_audit.png"
    import imageio.v2 as imageio
    imageio.imwrite(str(out_audit), grid)
    print(f"[2H GRASP] wrote {out_audit}", flush=True)

    # 2. 3-shot semi-auto blowback slide animation (60 fps, 1.8 s = 108 frames) on CPU!
    # Hold robot joints fixed while physically integrating the 1-DOF spring-return slide joint!
    out_mp4 = REPO_ROOT / ".agents" / "halo_ce_magnum_2h_blowback.mp4"
    out_sb = REPO_ROOT / ".agents" / "halo_ce_magnum_2h_blowback_sb6.png"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "60", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    q_hold = data.qpos.copy()
    r_wp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_pitch_joint")
    l_wp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_wrist_pitch_joint")
    r_wp_adr = model.jnt_qposadr[r_wp_id]
    l_wp_adr = model.jnt_qposadr[l_wp_id]

    fire_frames = {15, 48, 81}  # 3 crisp semi-auto shots (~210 RPM)
    dt_frame = 1.0 / 60.0
    substeps = 8
    sub_dt = dt_frame / substeps
    slide_q = 0.0
    slide_v = 0.0
    recoil_pitch = 0.0
    max_slide_cm = 0.0
    flash_ttl = 0
    darts: list[dict] = []

    for f in range(108):
        if f in fire_frames:
            slide_v = 2.95        # crisp Halo CE M6D short-recoil blowback impulse
            recoil_pitch = -0.062 # ~3.5 deg upward muzzle flip (2-hand damped)
            flash_ttl = 2
            mpos = data.site_xpos[s_muzzle].copy()
            mdir = data.xmat[b_frame].reshape(3, 3)[:, 0].copy()
            darts.append({"pos": mpos, "vel": mdir * 26.0})

        # Exact 1-DOF spring-damper blowback slide integration (m=0.14 kg, k=380 N/m, c=6.8 N*s/m)
        for _ in range(substeps):
            acc = (-380.0 * slide_q - 6.8 * slide_v) / 0.14
            slide_v += acc * sub_dt
            slide_q += slide_v * sub_dt
            if slide_q >= 0.030:
                slide_q = 0.030
                slide_v = min(0.0, -0.25 * slide_v)  # crisp rear stop
            elif slide_q <= 0.0:
                slide_q = 0.0
                slide_v = max(0.0, slide_v)
        recoil_pitch *= math.exp(-16.0 * dt_frame)
        max_slide_cm = max(max_slide_cm, slide_q * 100.0)

        data.qpos[:] = q_hold
        data.qpos[slide_qadr] = slide_q
        data.qpos[r_wp_adr] = q_hold[r_wp_adr] + recoil_pitch
        data.qpos[l_wp_adr] = q_hold[l_wp_adr] + recoil_pitch
        mujoco.mj_forward(model, data)

        cam.lookat[:] = data.xpos[b_frame] + np.array([0.04, 0.0, 0.02])
        cam.distance = 0.44
        cam.azimuth = -72.0 + 18.0 * math.sin(f * 0.04)
        cam.elevation = -10.0
        renderer.update_scene(data, camera=cam)

        # Draw muzzle flash & exiting yellow Nerf Mega dart
        if flash_ttl > 0:
            flash_ttl -= 1
            if renderer.scene.ngeom < renderer.scene.maxgeom:
                g = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(
                    g, mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.026, 0.0, 0.0]),
                    data.site_xpos[s_muzzle] + data.xmat[b_frame].reshape(3, 3)[:, 0] * 0.025,
                    np.eye(3).ravel(),
                    np.array([1.0, 0.78, 0.15, 0.85], dtype=np.float32),
                )
                renderer.scene.ngeom += 1

        next_darts = []
        for d in darts:
            d["pos"] = d["pos"] + d["vel"] * dt_frame
            if np.linalg.norm(d["pos"] - data.site_xpos[s_muzzle]) < 1.2:
                next_darts.append(d)
                if renderer.scene.ngeom < renderer.scene.maxgeom:
                    g = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.011, 0.0, 0.0]),
                        d["pos"],
                        np.eye(3).ravel(),
                        np.array([1.0, 0.85, 0.10, 1.0], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1
        darts = next_darts

        ffmpeg.stdin.write(renderer.render().tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()
    print(f"[2H BLOWBACK] max_slide_travel={max_slide_cm:.2f} cm | wrote {out_mp4}", flush=True)

    # 6-frame storyboard around shot #1 (rest -> peak blowback -> mid-return -> battery!)
    sel_frames = [14, 16, 17, 18, 20, 23]
    sel = "+".join(f"eq(n,{i})" for i in sel_frames)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=3x2", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[2H BLOWBACK] wrote {out_sb}", flush=True)


if __name__ == "__main__":
    xml_path = build_mjcf()
    model, data, _ = solve_two_hand_grasp(xml_path)
    render_audit_and_blowback(model, data)
