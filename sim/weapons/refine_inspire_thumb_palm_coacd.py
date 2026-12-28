#!/usr/bin/env python3
"""Refine Inspire DFQ palm & concave thumb links with true multi-hull CoACD and render close-up audit PNG."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import coacd
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import trimesh
import yaml

from sim.weapons.build_g1_inspire_magnum_xml import INSPIRE_COACD_DIR, build_sonic_inspire_magnum_xml
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
MESH_DIR = REPO_ROOT / "thirdparty" / "unitree_ros" / "robots" / "g1_description" / "meshes"


def _save_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n" for v in verts]
    lines += [f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n" for f in faces]
    path.write_text("".join(lines))


def _run_coacd_body(
    stl_path: Path,
    body_prefix: str,
    pos: np.ndarray | None,
    quat_wxyz: np.ndarray | None,
    threshold: float,
    max_hulls: int,
    resolution: int = 30,
) -> list[Path]:
    # Remove old hulls for this body
    for old in INSPIRE_COACD_DIR.glob(f"{body_prefix}_h*.obj"):
        old.unlink()

    mesh = trimesh.load(str(stl_path), force="mesh")
    # Subsample/merge vertices if huge so CoACD runs fast at high accuracy
    if len(mesh.faces) > 8000:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=6000)
        except Exception:
            pass

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if pos is not None and quat_wxyz is not None:
        Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
        verts = (verts @ Rm.T) + pos[None, :]

    cmesh = coacd.Mesh(verts, faces)
    parts = coacd.run_coacd(
        cmesh,
        threshold=threshold,
        max_convex_hull=max_hulls,
        resolution=resolution,
        preprocess_mode="auto",
    )
    out_paths = []
    for idx, (pv, pf) in enumerate(parts):
        out_p = INSPIRE_COACD_DIR / f"{body_prefix}_h{idx}.obj"
        _save_obj(out_p, np.asarray(pv, dtype=np.float64), np.asarray(pf, dtype=np.int32))
        out_paths.append(out_p)
    print(f"  {body_prefix:26s}: {len(out_paths)} CoACD hulls (threshold={threshold}, max={max_hulls})")
    return out_paths


def main() -> None:
    t0 = time.time()
    print("[CoACD] Refining Inspire DFQ palms (8 hulls each) + concave thumb links...")

    # Palms (skip if already refined to 8 CoACD hulls)
    if len(list(INSPIRE_COACD_DIR.glob("left_wrist_yaw_link_h*.obj"))) < 8:
        _run_coacd_body(
            MESH_DIR / "L_hand_base_link.STL",
            "left_wrist_yaw_link",
            pos=np.array([0.0415, 0.0, 0.0]),
            quat_wxyz=np.array([0.707107, 0.0, 0.0, 0.707107]),
            threshold=0.035,
            max_hulls=8,
            resolution=28,
        )
    if len(list(INSPIRE_COACD_DIR.glob("right_wrist_yaw_link_h*.obj"))) < 8:
        _run_coacd_body(
            MESH_DIR / "R_hand_base_link.STL",
            "right_wrist_yaw_link",
            pos=np.array([0.0415, 0.0, 0.0]),
            quat_wxyz=np.array([0.0, 0.707107, -0.707107, 0.0]),
            threshold=0.035,
            max_hulls=8,
            resolution=28,
        )

    # Concave L-shaped thumb_proximal (Link12_{L,R}.STL) + curved thumb_intermediate (Link13_{L,R}.STL)
    for side in ("L", "R"):
        _run_coacd_body(
            MESH_DIR / f"Link12_{side}.STL",
            f"{side}_thumb_proximal",
            pos=None, quat_wxyz=None,
            threshold=0.035, max_hulls=4, resolution=28,
        )
        _run_coacd_body(
            MESH_DIR / f"Link13_{side}.STL",
            f"{side}_thumb_intermediate",
            pos=None, quat_wxyz=None,
            threshold=0.040, max_hulls=2, resolution=26,
        )

    print(f"CoACD refinement finished in {time.time() - t0:.1f}s. Rendering close-up thumb+palm audit...")

    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Color-code clearly for visual audit:
    #   Palms = translucent cyan, Thumb links = bright yellow/orange, Fingers = green, Magnum = coral/magenta
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "thumb" in gn and gn.startswith("col_"):
            if "proximal_base" in gn:
                model.geom_rgba[gid] = [1.0, 0.90, 0.10, 0.65]
            elif "proximal" in gn:
                model.geom_rgba[gid] = [1.0, 0.60, 0.05, 0.65]
            elif "intermediate" in gn:
                model.geom_rgba[gid] = [1.0, 0.35, 0.05, 0.65]
            else:  # distal
                model.geom_rgba[gid] = [1.0, 0.15, 0.45, 0.70]
        elif "wrist_yaw_link" in gn and gn.startswith("col_"):
            model.geom_rgba[gid] = [0.10, 0.78, 0.95, 0.42]

    pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    for jn, val in pose_2h.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)
    data.qpos[2] = 0.793
    mujoco.mj_forward(model, data)

    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    p_mag = data.xpos[mag_bid]

    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    renderer = mujoco.Renderer(model, height=480, width=640)
    opt = mujoco.MjvOption()

    views = [
        ("Right Side (CAD + CoACD: Cyan=Palm, Gold/Orange=Thumb, Green=Fingers)", (0.34, -8.0, 95.0), True),
        ("Left Side (CAD + CoACD: Cyan=Palm, Gold/Orange=Thumb, Green=Fingers)",  (0.34, -8.0, -85.0), True),
        ("Top-Down Thumb Saddle (CoACD ONLY — Thumb Clearly Separate from Palm)", (0.32, -62.0, 120.0), False),
        ("3/4 Rear-Right Thumb + Grip (CoACD ONLY)",                              (0.32, -16.0, 145.0), False),
    ]

    tiles = []
    for label, (dist, elev, azim), show_cad in views:
        opt.geomgroup[:] = 0
        opt.geomgroup[3] = 1  # CoACD collision hulls
        if show_cad:
            opt.geomgroup[0] = 1
            opt.geomgroup[1] = 1
            opt.geomgroup[2] = 1
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [float(p_mag[0]), float(p_mag[1]), float(p_mag[2]) + 0.02]
        cam.distance, cam.elevation, cam.azimuth = dist, elev, azim
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render().copy()
        img = Image.fromarray(rgb)
        ImageDraw.Draw(img).text((10, 8), label, fill=(250, 250, 250))
        tiles.append(img)

    out_png = REPO_ROOT / ".agents" / "inspire_thumb_palm_coacd.png"
    grid = Image.new("RGB", (1280, 960), (14, 16, 20))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (640, 0))
    grid.paste(tiles[2], (0, 480))
    grid.paste(tiles[3], (640, 480))
    grid.save(out_png)
    print(f"SAVED: {out_png}")


if __name__ == "__main__":
    main()
