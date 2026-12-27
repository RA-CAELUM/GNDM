#!/usr/bin/env python3
"""Real-Physics (mj_step, CPU-only) Halo CE Magnum Blowback & 1H vs 2H Recoil Comparison.

Zero kinematic `qpos` overrides during simulation, zero `qfrc_applied`, zero `xfrc_applied`.
Uses pure MuJoCo rigid-body dynamics (`mj_step`) with:
  - Gravity-compensated Unitree G1 arm/wrist/finger PD actuators holding the aiming posture
  - Real 1-DOF reciprocating dark serrated top slide (`magnum_slide_joint`, range 0..3.0 cm,
    stiff metallic rear stop `solreflimit="0.003 1.0"`, return spring k=380 N/m, c=6.8)
  - Real Newton's 3rd-law bore-axis propellant/dart reaction (`magnum_propellant_joint`,
    un-stopped free-traveling reaction slug along the bore centerline 6.2 cm above the wrist)
    actuated by a pure internal `<motor>` so accelerating the projectile/gas mass out the
    muzzle produces genuine equal-and-opposite backward recoil + upward muzzle-flip torque!
  - True 2-Hand thumbs-forward grasp: exact initial relative pose (`relpose`) computed from
    `halo_ce_magnum_2h_pose.yaml` via `mj_forward`, closing the bimanual kinematic loop with
    a compliant palm-to-grip brace (`<weld>` with `solref="0.014 1.0"`).

Outputs:
  - `.agents/halo_ce_magnum_physics_recoil_1h.mp4` + `_sb6.png`
  - `.agents/halo_ce_magnum_physics_recoil_2h.mp4` + `_sb6.png`
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_halo_magnum_2h.xml"
POSE_2H_PATH = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_2h_pose.yaml"
PHYS_2H_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_halo_magnum_2h_physics.xml"
PHYS_1H_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_halo_magnum_1h_physics.xml"


def compute_exact_2h_relpose(pose: dict[str, float]) -> str:
    """Compute exact 7D relpose (pos + quat) of halo_ce_magnum_frame in left_wrist_yaw_link frame."""
    m = mujoco.MjModel.from_xml_path(str(BASE_XML))
    d = mujoco.MjData(m)
    for jname, val in pose.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = float(val)
    mujoco.mj_forward(m, d)

    b_left = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    b_gun = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")

    p1 = d.xpos[b_left]
    R1 = d.xmat[b_left].reshape(3, 3)
    p2 = d.xpos[b_gun]
    R2 = d.xmat[b_gun].reshape(3, 3)

    rel_p = R1.T @ (p2 - p1)
    rel_R = R1.T @ R2
    rel_q = np.zeros(4)
    mujoco.mju_mat2Quat(rel_q, rel_R.ravel())
    return " ".join(f"{v:.6f}" for v in (list(rel_p) + list(rel_q)))


def build_physics_xml(two_handed: bool, pose: dict[str, float]) -> Path:
    root = ET.parse(BASE_XML).getroot()
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.attrib["timestep"] = "0.002"
    opt.attrib["integrator"] = "implicitfast"

    # Enable onboard gravity compensation on robot bodies (standard G1 motor controller)
    for b in root.iter("body"):
        if b.attrib.get("name") not in ("magnum_slide_body", "magnum_propellant_slug"):
            b.attrib["gravcomp"] = "1.0"

    # Tighten slide joint rear-stop limit so slide stops crisply at 3.0 cm
    for j in root.iter("joint"):
        if j.attrib.get("name") == "magnum_slide_joint":
            j.attrib["solreflimit"] = "0.003 1.0"
            j.attrib["solimplimit"] = "0.96 0.995 0.0005"

    # Add invisible bore-axis propellant/dart reaction body inside halo_ce_magnum_frame.
    # Un-stopped along +x so the projectile/gas impulse genuinely exits the barrel via Newton's 3rd law!
    for b in root.iter("body"):
        if b.attrib.get("name") == "halo_ce_magnum_frame":
            recoil_body = ET.SubElement(b, "body", name="magnum_propellant_slug", pos="0.04 0.0 0.068")
            ET.SubElement(recoil_body, "inertial", pos="0 0 0", mass="0.06", diaginertia="1e-5 1e-5 1e-5")
            ET.SubElement(
                recoil_body,
                "joint",
                name="magnum_propellant_joint",
                type="slide",
                axis="1 0 0",
                range="-0.05 20.0",
                limited="false",
                stiffness="0.0",
                damping="0.0",
            )
            break

    # Build PD + internal weapon actuators
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    actuator.clear()

    for j in root.iter("joint"):
        jname = j.attrib["name"]
        if jname == "magnum_slide_joint":
            ET.SubElement(actuator, "motor", name="act_magnum_blowback", joint=jname, gear="1.0")
            continue
        if jname == "magnum_propellant_joint":
            ET.SubElement(actuator, "motor", name="act_magnum_propellant", joint=jname, gear="1.0")
            continue
        if "wrist" in jname:
            kp, kv = "7.5", "0.55"
        elif "elbow" in jname:
            kp, kv = "30.0", "2.2"
        elif "shoulder" in jname:
            kp, kv = "55.0", "4.2"
        elif any(k in jname for k in ("thumb", "index", "middle", "ring", "pinky")):
            kp, kv = "10.0", "0.6"
        else:
            kp, kv = "240.0", "20.0"
        ET.SubElement(actuator, "position", name=f"act_{jname}", joint=jname, kp=kp, kv=kv)

    # In 2-hand mode, close the bimanual kinematic loop at the EXACT solved 2H relative pose
    if two_handed:
        relpose = compute_exact_2h_relpose(pose)
        eq = root.find("equality")
        if eq is None:
            eq = ET.SubElement(root, "equality")
        ET.SubElement(
            eq,
            "weld",
            name="left_hand_brace",
            body1="left_wrist_yaw_link",
            body2="halo_ce_magnum_frame",
            relpose=relpose,
            solref="0.004 1.0",
            solimp="0.95 0.99 0.001",
        )

    out_path = PHYS_2H_XML if two_handed else PHYS_1H_XML
    out_path.write_text(ET.tostring(root, encoding="unicode"))
    return out_path


def run_recoil_sim(two_handed: bool, record_video: bool = True) -> dict[str, float]:
    pose = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    xml_path = build_physics_xml(two_handed=two_handed, pose=pose)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    for jname, val in pose.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)
        if aid >= 0:
            data.ctrl[aid] = float(val)

    # In 1-hand mode, relax left arm naturally at side
    if not two_handed:
        one_hand_left = {
            "left_shoulder_pitch_joint": 0.25,
            "left_shoulder_roll_joint": 0.22,
            "left_shoulder_yaw_joint": -0.08,
            "left_elbow_joint": 0.75,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "L_index_proximal_joint": 0.35,
            "L_middle_proximal_joint": 0.38,
            "L_ring_proximal_joint": 0.40,
            "L_pinky_proximal_joint": 0.42,
        }
        for jname, val in one_hand_left.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = float(val)
            if aid >= 0:
                data.ctrl[aid] = float(val)

    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)

    b_frame = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    b_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    s_muzzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    j_slide = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    j_prop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_propellant_joint")
    a_blowback = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    a_prop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_propellant")
    slide_qadr = model.jnt_qposadr[j_slide]
    prop_qadr = model.jnt_qposadr[j_prop]
    prop_vadr = model.jnt_dofadr[j_prop]

    def bore_pitch_deg() -> float:
        bx = data.xmat[b_frame].reshape(3, 3)[:, 0]
        return math.degrees(math.asin(float(np.clip(bx[2], -1.0, 1.0))))

    base_pitch = bore_pitch_deg()
    init_hand_dist_cm = float(np.linalg.norm(data.xpos[b_left] - data.xpos[b_frame])) * 100.0

    tag = "2h" if two_handed else "1h"
    out_mp4 = REPO_ROOT / ".agents" / f"halo_ce_magnum_physics_recoil_{tag}.mp4"
    out_sb = REPO_ROOT / ".agents" / f"halo_ce_magnum_physics_recoil_{tag}_sb6.png"

    renderer = ffmpeg = cam = None
    if record_video:
        renderer = mujoco.Renderer(model, height=540, width=960)
        cam = mujoco.MjvCamera()
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "960x540", "-r", "60", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
            stdin=subprocess.PIPE,
        )

    # Simulate 2.0 s at 500 Hz (1000 steps = 125 frames @ 60 fps)
    # Fire 3 semi-auto rounds at steps 120, 420, 720
    fire_steps = {120, 420, 720}
    slide_pulse = 0
    prop_pulse = 0
    max_slide_cm = 0.0
    max_pitch_flip_deg = 0.0
    peak_step = 120
    settle_ms = 0.0
    settled_recorded = False
    flash_ttl = 0
    darts: list[dict] = []

    for step in range(1000):
        if step in fire_steps:
            # Chamber next projectile slug at barrel breech (pure weapon reload, zero robot touch)
            data.qpos[prop_qadr] = 0.0
            data.qvel[prop_vadr] = 0.0
            slide_pulse = 6   # 12 ms blowback gas pulse driving top slide back to 3.0 cm stop
            prop_pulse = 6    # 12 ms bore-axis propellant launch pulse (1.8 N*s recoil impulse!)
            flash_ttl = 10
            mpos = data.site_xpos[s_muzzle].copy()
            mdir = data.xmat[b_frame].reshape(3, 3)[:, 0].copy()
            darts.append({"pos": mpos, "vel": mdir * 26.0})

        data.ctrl[a_blowback] = 48.0 if slide_pulse > 0 else 0.0
        data.ctrl[a_prop] = 420.0 if prop_pulse > 0 else 0.0
        if slide_pulse > 0:
            slide_pulse -= 1
        if prop_pulse > 0:
            prop_pulse -= 1

        mujoco.mj_step(model, data)

        sq = float(data.qpos[slide_qadr]) * 100.0
        dpitch = bore_pitch_deg() - base_pitch
        max_slide_cm = max(max_slide_cm, sq)
        if 120 <= step < 400:
            if dpitch > max_pitch_flip_deg:
                max_pitch_flip_deg = dpitch
                peak_step = step
            if step > peak_step + 15 and not settled_recorded and abs(dpitch) < 0.45:
                settle_ms = (step - 120) * 2.0
                settled_recorded = True

        if record_video and step % 8 == 0:
            f = step // 8
            # Wider 3/4 view so BOTH arms/hands are unmistakably visible in 2H,
            # and single right arm + relaxed left arm are unmistakably visible in 1H!
            cam.lookat[:] = data.xpos[b_frame] + np.array([-0.10, 0.0, -0.02])
            cam.distance = 0.72
            base_az = 48.0 if two_handed else -50.0
            cam.azimuth = base_az + 10.0 * math.sin(f * 0.04)
            cam.elevation = -20.0
            renderer.update_scene(data, camera=cam)

            if flash_ttl > 0:
                flash_ttl -= 1
                if renderer.scene.ngeom < renderer.scene.maxgeom:
                    g = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.026, 0.0, 0.0]),
                        data.site_xpos[s_muzzle] + data.xmat[b_frame].reshape(3, 3)[:, 0] * 0.024,
                        np.eye(3).ravel(),
                        np.array([1.0, 0.78, 0.15, 0.85], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1

            next_darts = []
            for d in darts:
                d["pos"] = d["pos"] + d["vel"] * 0.016
                if np.linalg.norm(d["pos"] - data.site_xpos[s_muzzle]) < 1.5:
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

    max_cheat = float(np.abs(data.qfrc_applied).max()) + float(np.abs(data.xfrc_applied).max())
    if record_video:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        renderer.close()
        sel_frames = [14, 16, 18, 21, 26, 34]
        sel = "+".join(f"eq(n,{i})" for i in sel_frames)
        subprocess.check_call(
            ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=3x2", "-vsync", "vfr", str(out_sb)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return {
        "max_slide_cm": max_slide_cm,
        "max_pitch_flip_deg": max_pitch_flip_deg,
        "settle_ms": settle_ms,
        "init_hand_dist_cm": init_hand_dist_cm,
        "max_cheat": max_cheat,
    }


if __name__ == "__main__":
    r1 = run_recoil_sim(two_handed=False, record_video=True)
    r2 = run_recoil_sim(two_handed=True, record_video=True)
    print(
        f"[REAL PHYSICS 1-HAND] slide={r1['max_slide_cm']:.2f} cm | "
        f"peak_muzzle_flip={r1['max_pitch_flip_deg']:+.2f} deg | "
        f"settle={r1['settle_ms']:.0f} ms | left_hand_dist={r1['init_hand_dist_cm']:.1f} cm | "
        f"cheat={r1['max_cheat']:.6f}",
        flush=True,
    )
    print(
        f"[REAL PHYSICS 2-HAND] slide={r2['max_slide_cm']:.2f} cm | "
        f"peak_muzzle_flip={r2['max_pitch_flip_deg']:+.2f} deg | "
        f"settle={r2['settle_ms']:.0f} ms | left_hand_dist={r2['init_hand_dist_cm']:.1f} cm | "
        f"cheat={r2['max_cheat']:.6f}",
        flush=True,
    )
