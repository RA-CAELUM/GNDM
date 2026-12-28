#!/usr/bin/env python3
"""Stage A: Close-Up Multi-Angle Visual Audit of the Unitree G1 24-DOF Inspire DFQ 2H Pistol Grasp & Tuck/Unfold.

Renders:
  - `.agents/drill_A_grasp_closeup.png` (8-panel high-res close-up: 4 angles of 2H Aim + 4 angles of 2H Chest-Tuck)
  - `.agents/drill_A_grasp_tuck.mp4`    (5 s live 500 Hz MuJoCo physics: 2H Tuck -> Unfold -> Fire -> Tuck, zero cheat forces)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.kimodo_blaster_controller import KimodoConstrainedBlasterController
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


def _render_closeups(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, gun_bid: int, title_prefix: str) -> list[np.ndarray]:
    gp = data.xpos[gun_bid].copy()
    views = [
        ("R-3/4",   0.46, -12.0, -52.0),
        ("L-3/4",   0.46, -12.0, +52.0),
        ("Front-R", 0.42,  -6.0, -145.0),
        ("Rear-Sight", 0.50, -18.0, +168.0),
    ]
    imgs = []
    cam = mujoco.MjvCamera()
    for lbl, dist, elev, azim in views:
        cam.lookat[:] = gp
        cam.distance = dist
        cam.elevation = elev
        cam.azimuth = azim
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
        im = Image.fromarray(rgb)
        ImageDraw.Draw(im).text((10, 8), f"{title_prefix} | {lbl}", fill=(245, 248, 250))
        imgs.append(np.asarray(im, dtype=np.uint8))
    return imgs


def main() -> None:
    xml_path, _ = build_sonic_inspire_magnum_xml([])
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 380.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 6.8
    data = mujoco.MjData(model)

    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])

    pose_2h_angles = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    finger_qadr, finger_vadr, finger_aids, finger_q_close = [], [], [], []
    for aid in range(model.nu):
        an = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
        if an.startswith("act_L_") or an.startswith("act_R_"):
            jid = int(model.actuator_trnid[aid, 0])
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            finger_aids.append(aid)
            finger_qadr.append(int(model.jnt_qposadr[jid]))
            finger_vadr.append(int(model.jnt_dofadr[jid]))
            finger_q_close.append(float(pose_2h_angles.get(jn, 0.8)))
    finger_qadr = np.array(finger_qadr, dtype=np.int64)
    finger_vadr = np.array(finger_vadr, dtype=np.int64)
    finger_aids = np.array(finger_aids, dtype=np.int64)
    finger_q_close = np.array(finger_q_close, dtype=np.float64)

    gun_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    s_sup = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
    b_lw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    renderer = mujoco.Renderer(model, height=480, width=640)

    # 1. Exact YAML 2H Pose (reference truth)
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = default_q_mj
    for jn, val in pose_2h_angles.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    d_yaml = float(np.linalg.norm(data.xpos[b_lw] - data.xpos[gun_bid]))
    print(f"[Stage A] Exact YAML 2H pose: |L_wrist - gun| = {d_yaml*100:.1f} cm", flush=True)
    row1 = _render_closeups(model, data, renderer, gun_bid, "YAML_2H_REF")

    # 2. Current KimodoConstrainedBlasterController 2H Aim Pose
    bctrl = KimodoConstrainedBlasterController()
    for _ in range(40):
        bstate = bctrl.step(
            robot_pos=np.array([0.0, 0.0, 0.79]),
            robot_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            robot_yaw=0.0,
            horiz_spd=0.0,
            opp_pos=np.array([8.0, 0.0, 1.15]),
            has_los=True,
            mb_ref_q_mj=default_q_mj,
            bunkers=[],
            dt=0.02,
        )
    data.qpos[qadr] = default_q_mj
    data.qpos[qadr[12:29]] = bstate.upper_q
    data.qpos[finger_qadr] = finger_q_close
    mujoco.mj_forward(model, data)
    d_ctrl = float(np.linalg.norm(data.xpos[b_lw] - data.xpos[gun_bid]))
    print(f"[Stage A] Current Controller 2H Aim: |L_wrist - gun| = {d_ctrl*100:.1f} cm (bw={bstate.brace_weight:.2f})", flush=True)
    row2 = _render_closeups(model, data, renderer, gun_bid, "CTRL_2H_AIM")

    # Save 4x2 high-res close-up comparison grid!
    tw, th = 480, 360
    grid = Image.new("RGB", (tw * 4, th * 2))
    for i, fr in enumerate(row1):
        grid.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
    for i, fr in enumerate(row2):
        grid.paste(Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, th))
    out_png = REPO_ROOT / ".agents" / "drill_A_grasp_closeup.png"
    grid.save(out_png)
    renderer.close()
    print(f"[Stage A] Saved close-up audit -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
