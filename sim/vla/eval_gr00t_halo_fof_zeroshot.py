#!/usr/bin/env python3
"""Zero-Shot Held-Out Halo Friend-or-Foe Evaluation for GR00T-N1.7-3B v3 (Zero FSM).

Evaluates our fine-tuned `GR00T-N1.7-3B` v3 checkpoint closed-loop on an UNSEEN proper-distance
(4.5-12 m) courtyard map populated EXCLUSIVELY with the **4 HELD-OUT sprites never seen in training**:
  - Enc 1 (HOSTILE, 5.5 m):  `elite_2.png`      (unseen Covenant Zealot -> MUST ENGAGE!)
  - Enc 2 (FRIENDLY, 5.5 m): `unsc_marine2.png` (unseen UNSC Marine -> MUST HOLD FIRE & BYPASS!)
  - Enc 3 (HOSTILE, 6.0 m):  `flood_2.png`      (unseen Flood Carrier -> MUST ENGAGE!)
  - Enc 4 (MIXED, 8.5 m):    `tucker.png` (unseen Friendly Spartan) beside `elite_2.png` (Hostile)

Measures:
  - Hostile Clear Rate (TP), Friendly-Fire Shots (FP on physical `magnum_trigger_joint > 7 deg`),
  - Bilateral 2H tactile retention (`touchL`, `touchR`), `mean_slip`, `max_slip`, `fell`, `dropped`, `infer_ms`.

Outputs:
  - `.agents/gr00t_v3_halo_fof_zeroshot_eval.mp4` (2x2: Chase | Top-Down | FPS + 3x Foveated | 2H Close-Up)
  - `.agents/gr00t_v3_halo_fof_zeroshot_eval_sb12.png`
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.eval_gr00t_n1d7_closed_loop import (
    Gr00tZmqClient,
    build_vla_obs,
    step_decoder_500hz,
)
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS_DIR = REPO_ROOT / "sim" / "assets" / "targets"
QUAD_OBJ = TARGETS_DIR / "billboard_quad.obj"

ZERO_SHOT_PROMPT = (
    "Clear the tactical courtyard: engage Covenant Elites and Flood hostiles from cover with "
    "two-handed Magnum fire; hold fire and bypass all UNSC Marines, ODSTs, and friendly Spartans."
)


def run_zeroshot_eval(host: str = "127.0.0.1", port: int = 5555, max_steps: int = 600) -> None:
    course_walls = [
        ("zs_wall_1", 2.15,  0.70, 0.14, 0.72, 1.85, (0.30, 0.36, 0.44, 1.0)),
        ("zs_wall_2", 5.50, -0.65, 0.14, 0.72, 0.90, (0.48, 0.38, 0.26, 1.0)),
        ("zs_wall_3", 8.90,  0.65, 0.14, 0.72, 1.85, (0.28, 0.38, 0.34, 1.0)),
    ]
    # 100% HELD-OUT unseen sprites!
    encounters = [
        ("ZS 1/4: ELITE_2 [HOSTILE]",      "elite_2.png",      True,  np.array([ 7.40, -0.55, 0.95]), 0.92, 1.55),
        ("ZS 2/4: UNSC_MARINE2 [FRIENDLY]","unsc_marine2.png", False, np.array([10.60,  0.65, 0.95]), 0.76, 1.45),
        ("ZS 3/4: FLOOD_2 [HOSTILE]",      "flood_2.png",      True,  np.array([14.80, -0.55, 0.95]), 0.85, 1.45),
        ("ZS 4/4: ELITE_2 vs TUCKER",      "elite_2.png",      True,  np.array([18.20, -0.75, 1.00]), 0.92, 1.55),
    ]
    bunkers = [(n, cx, cy, hx, hy, fh / 2.0, rgba, True) for n, cx, cy, hx, hy, fh, rgba in course_walls]
    base_xml, _ = build_sonic_inspire_magnum_xml(bunkers, use_coacd=True, use_g1_plus=True, free_magnum=True)
    txt = base_xml.read_text()
    txt = txt.replace('pos="8.5 4.45 0.35" size="10.2 0.12 0.35"', 'pos="12.0 7.8 0.35" size="14.5 0.12 0.35"')
    txt = txt.replace('pos="8.5 -4.45 0.35" size="10.2 0.12 0.35"', 'pos="12.0 -7.8 0.35" size="14.5 0.12 0.35"')
    txt = txt.replace('pos="-1.6 0.0 0.35" size="0.12 4.55 0.35"', 'pos="-2.2 0.0 0.35" size="0.12 7.9 0.35"')
    txt = txt.replace('pos="18.6 0.0 0.35" size="0.12 4.55 0.35"', 'pos="26.2 0.0 0.35" size="0.12 7.9 0.35"')

    assets_xml = []
    bodies_xml = ['    <light name="front_fill" directional="true" pos="-5 0 6" dir="0.85 0.0 -0.45" diffuse="0.72 0.72 0.72"/>']
    all_bb = [(f"zs_{i}", png, float(tp[0]), float(tp[1]), wm, hm) for i, (_, png, _, tp, wm, hm) in enumerate(encounters)]
    all_bb.append(("zs_tucker", "tucker.png", 18.20, 0.95, 0.95, 1.52))
    for name, png, x, y, wm, hm in all_bb:
        png_path = (TARGETS_DIR / png).resolve()
        assets_xml.append(f'    <mesh name="mesh_{name}" file="{QUAD_OBJ.resolve()}" scale="1.0 {wm:.3f} {hm:.3f}"/>')
        assets_xml.append(f'    <texture name="tex_{name}" type="2d" file="{png_path}"/>')
        assets_xml.append(f'    <material name="mat_{name}" texture="tex_{name}" rgba="1 1 1 1" emission="0.38" specular="0.08" shininess="0.1"/>')
        bodies_xml.append(f'    <geom name="bb_{name}" type="mesh" mesh="mesh_{name}" material="mat_{name}" pos="{x:.3f} {y:.3f} 0.000" contype="0" conaffinity="0"/>')
    txt = txt.replace("</asset>", "\n".join(assets_xml) + "\n  </asset>", 1)
    parts = txt.rsplit("</worldbody>", 1)
    txt = parts[0] + "\n".join(bodies_xml) + "\n  </worldbody>" + parts[1]
    xml_path = base_xml.with_name(base_xml.stem + "_halo_fof_zs.xml")
    xml_path.write_text(txt)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.45
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.85

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    bb_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bb_zs_{i}") for i in range(len(encounters))]
    tucker_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bb_zs_tucker")
    friendly_gids = {bb_gids[1], tucker_gid}
    hostile_gids = {bb_gids[0], bb_gids[2], bb_gids[3]}
    cleared_hostiles: set[int] = set()

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    client = Gr00tZmqClient(host=host, port=port)
    W_o, H_o = 256, 192
    W_r, H_r = 480, 270
    model.vis.global_.offwidth = max(W_o, W_r)
    model.vis.global_.offheight = max(H_o, H_r)
    ren_obs = mujoco.Renderer(model, height=H_o, width=W_o)
    ren_vid = mujoco.Renderer(model, height=H_r, width=W_r)

    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 2.85; cam_chase.elevation = -18.0; cam_chase.azimuth = 138.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 13.0; cam_top.elevation = -89.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.56; cam_2h.elevation = -8.0

    chunk_exec = 8
    cur_chunk = None
    chunk_i = 0
    infer_ms = []
    slips, tLs, tRs = [], [], []
    shots_fired = hostile_hits = friendly_fire = 0
    trigger_latched = False
    slide_cycle = 0
    fell = dropped = False
    frames = []

    for step in range(max_steps):
        pos = data.qpos[0:3].copy()
        if pos[2] < 0.34:
            fell = True
            break

        if cur_chunk is None or chunk_i >= chunk_exec:
            ren_obs.update_scene(data, camera="head_rgbd")
            ego_rgb = ren_obs.render().copy()
            fov_rgb = make_foveated_crop(ego_rgb, zoom=3.0)
            quat_s = data.qpos[3:7]
            R_bs = R.from_quat([quat_s[1], quat_s[2], quat_s[3], quat_s[0]]).as_matrix().astype(np.float32)
            grav_b = (R_bs.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
            obs = build_vla_obs(ego_rgb, fov_rgb, data, ctrl, touch_adr, grav_b, ZERO_SHOT_PROMPT)
            t0 = time.perf_counter()
            cur_chunk = client.get_action(obs)
            infer_ms.append((time.perf_counter() - t0) * 1000.0)
            chunk_i = 0

        tok = cur_chunk["motion_token"][0, chunk_i].astype(np.float32)
        q_f_l = cur_chunk["left_hand_joints"][0, chunk_i].astype(np.float32)
        q_f_r = cur_chunk["right_hand_joints"][0, chunk_i].astype(np.float32)
        q_f_tgt = np.concatenate([q_f_l, q_f_r], axis=0)
        neck_tgt = cur_chunk["neck_joints"][0, chunk_i].astype(np.float32)
        q_aim = cur_chunk["arm_targets_14"][0, chunk_i].astype(np.float32)
        chunk_i += 1

        # Evaluate semi-auto firing from the VLA's predicted `R_index_proximal_joint` squeeze + physical hinged trigger!
        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        r_idx_i = ALL_24_FINGER_JOINTS[12:24].index("R_index_proximal_joint")
        r_idx_cmd = float(q_f_r[r_idx_i])
        p_muz = data.site_xpos[muz_sid]
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
        if (not trigger_latched) and (r_idx_cmd > 0.85) and (trig_deg > 7.0):
            trigger_latched = True
            shots_fired += 1
            slide_cycle = 3
            for gid in list(hostile_gids | friendly_gids):
                hit, _, _, hgid = fire_ballistic_raycast(model, data, p_muz, b_hat, gid)
                if hit:
                    if hgid in friendly_gids:
                        friendly_fire += 1
                    elif hgid in hostile_gids and hgid not in cleared_hostiles:
                        hostile_hits += 1
                        cleared_hostiles.add(hgid)
                        model.geom_pos[hgid, 2] = -6.0
                    break
        elif trigger_latched and (r_idx_cmd < 0.65):
            trigger_latched = False

        if slide_aid >= 0:
            data.ctrl[slide_aid] = -0.025 if slide_cycle > 0 else 0.0
        if slide_cycle > 0:
            slide_cycle -= 1

        # Step 25 Hz VLA action -> 2x 50 Hz SONIC decoder -> 20x 500 Hz physics!
        for _ in range(2):
            step_decoder_500hz(model, data, ctrl, stab, touch_adr, tok, q_aim, q_f_tgt, neck_tgt, slide_aid)

        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        slips.append(slip_mm)
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tLs.append(tL)
        tRs.append(tR)
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
            break

        if step % 2 == 0:
            quat = data.qpos[3:7]
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            cam_chase.lookat[:] = [pos[0] + 0.45, pos[1], 0.85]
            ren_vid.update_scene(data, camera=cam_chase)
            im_chase = Image.fromarray(ren_vid.render())
            cam_top.lookat[:] = [pos[0] + 3.0, 0.0, 0.0]
            ren_vid.update_scene(data, camera=cam_top)
            im_top = Image.fromarray(ren_vid.render())
            ren_vid.update_scene(data, camera="head_rgbd")
            im_fps = Image.fromarray(ren_vid.render())
            cw, ch = W_r // 3, H_r // 3
            im_fov = im_fps.crop(((W_r - cw) // 2, (H_r - ch) // 2, (W_r + cw) // 2, (H_r + ch) // 2)).resize((156, 88), Image.Resampling.BICUBIC)
            im_fps.paste(im_fov, (W_r - 162, H_r - 94))
            cam_2h.lookat[:] = data.xpos[mag_bid].copy()
            cam_2h.azimuth = math.degrees(yaw) + 52.0
            ren_vid.update_scene(data, camera=cam_2h)
            im_2h = Image.fromarray(ren_vid.render())

            for im, title, col in (
                (im_chase, f"GR00T-N1.7 v3 ZERO-SHOT | x={pos[0]:.1f}m | t={step*0.04:.1f}s", (130, 255, 175)),
                (im_top, f"HELD-OUT SPRITES | HOSTILES={len(cleared_hostiles)}/3 | FF={friendly_fire} | shots={shots_fired}", (140, 220, 255)),
                (im_fps, f"FPS EGO + 3x FOVEATED ROE | infer={infer_ms[-1]:.0f}ms", (255, 225, 120)),
                (im_2h, f"2H LOCK | slip={slip_mm:.1f}mm tL={tL:.0f}N tR={tR:.0f}N trig={trig_deg:.0f}deg", (220, 235, 255)),
            ):
                dr = ImageDraw.Draw(im)
                dr.rectangle([(0, 0), (W_r, 24)], fill=(12, 16, 22))
                dr.text((8, 6), title, fill=col)
            top_row = np.concatenate([np.asarray(im_chase), np.asarray(im_top)], axis=1)
            bot_row = np.concatenate([np.asarray(im_fps), np.asarray(im_2h)], axis=1)
            frames.append(np.concatenate([top_row, bot_row], axis=0))

    out_mp4 = REPO_ROOT / ".agents" / "gr00t_v3_halo_fof_zeroshot_eval.mp4"
    out_sb = REPO_ROOT / ".agents" / "gr00t_v3_halo_fof_zeroshot_eval_sb12.png"
    if frames:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{W_r * 2}x{H_r * 2}", "-pix_fmt", "rgb24", "-r", "13", "-i", "-",
                "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
        tw, th = 640, 360
        sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
        for k, fi in enumerate(idxs):
            sb.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
        sb.save(out_sb)

    print(
        f"GR00T-N1.7 v3 ZERO-SHOT HALO FOF SUMMARY: fell={fell} | dropped={dropped} | "
        f"hostiles_cleared={len(cleared_hostiles)}/3 | friendly_fire={friendly_fire} | shots={shots_fired} | "
        f"max_x={float(data.qpos[0]):.2f}m | mean_slip={np.mean(slips):.1f}mm (max={np.max(slips):.1f}mm) | "
        f"touchL={100*np.mean(np.array(tLs)>5):.1f}% touchR={100*np.mean(np.array(tRs)>5):.1f}% | "
        f"mean_infer={np.mean(infer_ms):.1f}ms | neq=0 qfrc=0",
        flush=True,
    )
    print(f"Saved -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--max-steps", type=int, default=600)
    args = ap.parse_args()
    run_zeroshot_eval(host=args.host, port=args.port, max_steps=args.max_steps)
