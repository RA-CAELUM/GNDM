#!/usr/bin/env python3
"""Render top-down + perspective previews of training_complex.xml into docs/assets/training_complex/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "sim/mjcf/scenes/training_complex.xml"
OUT = ROOT / "docs/assets/training_complex"
OUT.mkdir(parents=True, exist_ok=True)
ROUTE = json.loads((ROOT / "sim/mjcf/scenes/training_complex_route.json").read_text())

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
W, H = 1600, 1000
r = mujoco.Renderer(m, H, W)
opt = mujoco.MjvOption()

VIEWS = {
    "top_down": dict(lookat=(21.0, 0.5, 0.0), distance=90.0, azimuth=90.0, elevation=-89.9),
    "persp_southeast": dict(lookat=(24.0, -2.0, 2.0), distance=48.0, azimuth=135.0, elevation=-30.0),
    "persp_northwest": dict(lookat=(18.0, 8.0, 2.5), distance=40.0, azimuth=-45.0, elevation=-28.0),
    "persp_switchback": dict(lookat=(17.5, -1.5, 4.2), distance=17.0, azimuth=125.0, elevation=-22.0),
    # D4 kicked open (1.57 rad) with the L2 corridor route drawn: the leaf must stay north of wp_30 -> wp_31
    "l2_d4_open": dict(lookat=(16.5, 0.3, 3.0), distance=12.0, azimuth=90.0, elevation=-70.0,
                       doors={"door_kick_tc_l2_hinge": 1.57, "door_hand_tc_l2_hinge": 1.57}),
}
only = set(sys.argv[1:])
for name, v in VIEWS.items():
    if only and name not in only:
        continue
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = v["lookat"]
    cam.distance, cam.azimuth, cam.elevation = v["distance"], v["azimuth"], v["elevation"]
    ortho = name == "top_down"
    mujoco.mj_resetData(m, d)
    for jn, q in v.get("doors", {}).items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = q
    mujoco.mj_forward(m, d)
    m.vis.global_.fovy = 58.0 if ortho else 45.0
    if ortho:
        cam.orthographic = 1
    r.update_scene(d, camera=cam, scene_option=opt)
    img = Image.fromarray(r.render())
    if name == "top_down":
        # overlay route polyline by projecting world xy with the free-camera intrinsics (near-orthographic top view)
        # orthographic free camera: fovy (degrees) is the full visible height in metres
        gl = r.scene.camera[0]
        scale = H / (gl.frustum_top - gl.frustum_bottom)
        cx, cy = v["lookat"][0], v["lookat"][1]

        def px(p):
            # azimuth 90 -> camera looks along +y... top view: image right = +x, image up = +y
            return (W / 2 + (p[0] - cx) * scale, H / 2 - (p[1] - cy) * scale)

        dr = ImageDraw.Draw(img)
        main = [px(w["pos"]) for w in ROUTE["waypoints"]]
        dr.line(main, fill=(40, 200, 255), width=3)
        alt = [px(ROUTE["waypoints"][1]["pos"])] + [px(w["pos"]) for w in ROUTE["alt_waypoints"]]
        dr.line(alt, fill=(255, 150, 30), width=3)
        for i, w in enumerate(ROUTE["waypoints"]):
            x, y = px(w["pos"])
            dr.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 255, 255))
            if i % 2 == 0 or "station" in w["tag"]:
                dr.text((x + 5, y - 12), w["name"][3:], fill=(255, 255, 255))
        for sid, st in ROUTE["stations"].items():
            x, y = px(st["pos"])
            dr.text((x - 8, y + 6), sid.upper(), fill=(255, 230, 40))
            for t in st["targets"]:
                tx, ty = px(t["center"])
                dr.line([(x, y), (tx, ty)], fill=(255, 80, 60), width=1)
        if name == "top_down":
            a, b2 = px((-21.5, 26.5)), px((63.5, -30.5))
            img = img.crop((int(a[0]), int(a[1]), int(b2[0]), int(b2[1]))).resize((1700, 1120), Image.LANCZOS)
    p = OUT / f"{name}.png"
    img.save(p)
    print("wrote", p)
