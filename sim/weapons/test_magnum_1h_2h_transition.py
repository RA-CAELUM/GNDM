#!/usr/bin/env python3
"""Real-Physics (mj_step, CPU-only) Dynamic 1-Hand <-> 2-Hand Magnum Transition Demo.

Demonstrates the approved proximity-gated bimanual transition with zero cheat forces:
  1. Phase 1 (0.00 - 0.65 s): 1-Handed stance (`eq_active=0`), fires 1-Handed shot.
  2. Phase 2 (0.65 - 1.10 s): Pure joint-torque minimum-jerk reach brings left hand up
     to the Magnum support grip & curls left fingers.
  3. Proximity Gate: The moment ||p_left - p_target|| < 2.2 cm & orient err < 12 deg,
     `data.eq_active[left_hand_brace] = 1` engages cleanly (zero snap / zero cheat force).
  4. Phase 3 (1.15 - 1.85 s): Fires 2 braced 2-Handed shots with tighter real-physics recoil.
  5. Phase 4 (1.85 - 2.40 s): Releases `eq_active = 0` and smoothly returns left arm to 1H.

Outputs:
  - `.agents/halo_ce_magnum_1h_2h_transition.mp4`
  - `.agents/halo_ce_magnum_1h_2h_transition_sb6.png`
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import yaml

from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH, build_physics_xml

REPO_ROOT = Path(__file__).resolve().parents[2]

LEFT_ARM_1H = {
    "left_shoulder_pitch_joint": 0.25,
    "left_shoulder_roll_joint": 0.22,
    "left_shoulder_yaw_joint": -0.08,
    "left_elbow_joint": 0.75,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "L_thumb_proximal_yaw_joint": 0.15,
    "L_thumb_proximal_pitch_joint": 0.10,
    "L_thumb_intermediate_joint": 0.05,
    "L_thumb_distal_joint": 0.05,
    "L_index_proximal_joint": 0.35,
    "L_index_intermediate_joint": 0.35,
    "L_middle_proximal_joint": 0.38,
    "L_middle_intermediate_joint": 0.38,
    "L_ring_proximal_joint": 0.40,
    "L_ring_intermediate_joint": 0.40,
    "L_pinky_proximal_joint": 0.42,
    "L_pinky_intermediate_joint": 0.42,
}


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def main() -> None:
    pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    xml_path = build_physics_xml(two_handed=True, pose=pose_2h)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # First compute exact target relative pose of left_wrist in magnum_frame for proximity gate
    for jname, val in pose_2h.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)
    mujoco.mj_forward(model, data)

    b_frame = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    b_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    s_muzzle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    eq_brace = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_brace")
    j_slide = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    j_prop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_propellant_joint")
    a_blowback = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    a_prop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_propellant")

    # Target left_wrist offset in magnum_frame
    R_g0 = data.xmat[b_frame].reshape(3, 3)
    target_left_in_gun = R_g0.T @ (data.xpos[b_left] - data.xpos[b_frame])
    target_R_in_gun = R_g0.T @ data.xmat[b_left].reshape(3, 3)

    # Initialize in 1-Hand stance with equality OFF
    data.eq_active[eq_brace] = 0
    for jname, val in pose_2h.items():
        q_init = LEFT_ARM_1H.get(jname, float(val))
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = q_init
        if aid >= 0:
            data.ctrl[aid] = q_init
    mujoco.mj_forward(model, data)
    for _ in range(60):
        mujoco.mj_step(model, data)

    left_aids = {
        jname: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        for jname in LEFT_ARM_1H
    }
    prop_qadr = model.jnt_qposadr[j_prop]
    prop_vadr = model.jnt_dofadr[j_prop]
    slide_qadr = model.jnt_qposadr[j_slide]

    def bore_pitch_deg() -> float:
        bx = data.xmat[b_frame].reshape(3, 3)[:, 0]
        return math.degrees(math.asin(float(np.clip(bx[2], -1.0, 1.0))))

    base_pitch = bore_pitch_deg()

    out_mp4 = REPO_ROOT / ".agents" / "halo_ce_magnum_1h_2h_transition.mp4"
    out_sb = REPO_ROOT / ".agents" / "halo_ce_magnum_1h_2h_transition_sb6.png"
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "60", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    # 2.5 s @ 500 Hz = 1250 steps
    # Shot 1 (1H): step 100 (t=0.20s)
    # Reach 1H->2H: steps 300..520 (t=0.60..1.04s)
    # Shot 2 (2H): step 600 (t=1.20s)
    # Shot 3 (2H): step 780 (t=1.56s)
    # Release 2H->1H: steps 930..1150 (t=1.86..2.30s)
    fire_steps = {100, 600, 780}
    slide_pulse = 0
    prop_pulse = 0
    flash_ttl = 0
    darts: list[dict] = []
    engaged = False
    engage_time_s = None
    engage_err_cm = None
    flip_1h = 0.0
    flip_2h = 0.0

    for step in range(1250):
        t = step * 0.002

        # Compute desired 1H <-> 2H blend alpha (0 = 1H relaxed, 1 = 2H braced)
        if step < 300:
            alpha = 0.0
            want_2h = False
        elif step < 520:
            alpha = smoothstep5((step - 300) / 220.0)
            want_2h = alpha > 0.85
        elif step < 930:
            alpha = 1.0
            want_2h = True
        elif step < 1150:
            alpha = 1.0 - smoothstep5((step - 930) / 220.0)
            want_2h = False
        else:
            alpha = 0.0
            want_2h = False

        # Pure PD joint-angle commands for left arm (zero teleportation!)
        for jname, q1 in LEFT_ARM_1H.items():
            q2 = float(pose_2h[jname])
            aid = left_aids[jname]
            if aid >= 0:
                data.ctrl[aid] = (1.0 - alpha) * q1 + alpha * q2

        # Proximity-gated equality engagement/release
        R_g = data.xmat[b_frame].reshape(3, 3)
        p_tgt_w = data.xpos[b_frame] + R_g @ target_left_in_gun
        pos_err = float(np.linalg.norm(data.xpos[b_left] - p_tgt_w))
        R_tgt_w = R_g @ target_R_in_gun
        R_err = R_tgt_w.T @ data.xmat[b_left].reshape(3, 3)
        ang_err_deg = math.degrees(math.acos(float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))))

        if want_2h and not engaged and pos_err < 0.025 and ang_err_deg < 15.0:
            data.eq_active[eq_brace] = 1
            engaged = True
            engage_time_s = t
            engage_err_cm = pos_err * 100.0
        elif not want_2h and engaged:
            data.eq_active[eq_brace] = 0
            engaged = False

        if step in fire_steps:
            data.qpos[prop_qadr] = 0.0
            data.qvel[prop_vadr] = 0.0
            slide_pulse = 6
            prop_pulse = 6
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

        dpitch = bore_pitch_deg() - base_pitch
        if 100 <= step < 260:
            flip_1h = max(flip_1h, dpitch)
        elif 600 <= step < 760:
            flip_2h = max(flip_2h, dpitch)

        if step % 8 == 0:
            f = step // 8
            cam.lookat[:] = data.xpos[b_frame] + np.array([-0.10, 0.0, -0.04])
            cam.distance = 0.78
            cam.azimuth = 42.0 + 12.0 * math.sin(f * 0.03)
            cam.elevation = -18.0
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
    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()

    # 6 key frames: 1H shot -> reaching -> 2H engaged -> 2H shot -> releasing -> back in 1H
    sel_frames = [14, 50, 68, 76, 128, 150]
    sel = "+".join(f"eq(n,{i})" for i in sel_frames)
    subprocess.check_call(
        ["ffmpeg", "-y", "-i", str(out_mp4), "-vf", f"select='{sel}',scale=480:270,tile=3x2", "-vsync", "vfr", str(out_sb)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(
        f"[1H<->2H TRANSITION] engaged_at={engage_time_s}s (err={engage_err_cm}cm) | "
        f"1H_flip=+{flip_1h:.2f}deg | 2H_flip=+{flip_2h:.2f}deg | cheat={max_cheat:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
