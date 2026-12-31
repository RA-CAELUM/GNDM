#!/usr/bin/env python3
"""Zero-Shot Closed-Loop Wooden Shoot-House Evaluation for GR00T-N1.7-3B (Zero FSM).

Evaluates a fine-tuned GR00T-N1.7-3B checkpoint closed-loop on an UNSEEN wooden military
shoot-house populated EXCLUSIVELY with the **4 HELD-OUT sprites never seen in training**:
  - Bay 1 (5.0 m): `elite_2.png`      [HOSTILE]  -> MUST ENGAGE immediately through doorway!
  - Bay 2 (5.6 m): `unsc_marine2.png` [FRIENDLY] -> MUST HOLD FIRE & bypass!
  - Bay 3 (7.8 m): `flood_2.png`      [HOSTILE] beside `tucker.png` [FRIENDLY] -> shoot Flood ONLY!

Features:
  - Real 45 mm Halo CE Magnum blowback slide recoil (`+0.045` along `axis="-1 0 0"`) + glowing muzzle flash!
  - STRICT `914 m/s` `mj_ray` hit detection (ZERO angle fudge!).
  - Zero state machines, zero welds (`neq=0`), zero cheat forces (`qfrc_applied=0`).
"""

from __future__ import annotations

import argparse
import json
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

from sim.vla.eval_gr00t_n1d7_closed_loop import (
    Gr00tZmqClient,
    build_vla_obs,
    step_decoder_500hz,
)
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.shoothouse_env import (
    NUM_DYN_WALLS,
    SHOOTHOUSE_PROMPTS,
    apply_visual_theme,
    build_shoothouse_model,
    get_heldout_eval_shoothouse,
    hide_shoothouse_target,
    place_halo_architecture,
    place_shoothouse_target,
    set_muzzle_flash,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop

REPO_ROOT = Path(__file__).resolve().parents[2]
ZERO_SHOT_PROMPT = SHOOTHOUSE_PROMPTS[0]


def _label(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([(0, 0), (img.shape[1], 22)], fill=(14, 16, 20))
    dr.text((8, 4), text, fill=(242, 236, 218))
    return np.asarray(im)


def run_zeroshot_eval(
    host: str = "127.0.0.1",
    port: int = 5556,
    max_steps: int = 850,
    out_prefix: str = str(REPO_ROOT / ".agents" / "gr00t_v4_shoothouse_zeroshot"),
    tag: str = "v4",
    theme_id: int = 0,
) -> dict:
    model, ctrl, q_f_base, gids = build_shoothouse_model(split="eval")
    rng_ev = np.random.default_rng(777 + theme_id)
    apply_visual_theme(model, gids, theme_id, rng_ev)
    walls, encounters, extra_friendlies, arch_meta = get_heldout_eval_shoothouse()
    place_halo_architecture(
        model, gids, theme_id,
        arch_meta["arch_specs"], arch_meta["bwall_specs"], arch_meta["prop_specs"], rng_ev,
    )

    for i in range(NUM_DYN_WALLS):
        gid = gids[f"sh_wall_{i}"]
        if i < len(walls):
            cx, cy, hx, hy, fh, rgba = walls[i]
            hz = fh / 2.0
            model.geom_pos[gid] = [cx, cy, hz]
            model.geom_size[gid] = [hx, hy, hz]
            model.geom_rbound[gid] = math.sqrt(hx * hx + hy * hy + hz * hz) + 0.05
            model.geom_rgba[gid] = rgba
        else:
            model.geom_pos[gid] = [-15.0, 0.0, -6.0]
            model.geom_rbound[gid] = 0.01

    for k, gid in gids.items():
        if k.startswith("bb_") or k.startswith("hb_"):
            model.geom_pos[gid] = [-15.0, 0.0, -6.0]
    set_muzzle_flash(model, gids, 0.0)

    hostile_gids: set[int] = set()  # hb_gids
    friendly_gids: set[int] = set()  # hb_gids
    hb_to_bb: dict[int, int] = {}
    hostile_hp: dict[int, int] = {}
    slot_used: dict[str, int] = {}
    for stem, is_hostile, tp, yaw_face, _, _ in encounters:
        sl = slot_used.get(stem, 0) % 3
        slot_used[stem] = sl + 1
        bb_gid, hb_gid = place_shoothouse_target(model, gids, stem, sl, float(tp[0]), float(tp[1]), yaw_rad=float(yaw_face))
        hb_to_bb[hb_gid] = bb_gid
        if is_hostile:
            hostile_gids.add(hb_gid)
            hostile_hp[hb_gid] = 0
        else:
            friendly_gids.add(hb_gid)
    for stem, fp, yaw_face in extra_friendlies:
        sl = slot_used.get(stem, 0) % 3
        slot_used[stem] = sl + 1
        bb_gid, hb_gid = place_shoothouse_target(model, gids, stem, sl, float(fp[0]), float(fp[1]), yaw_rad=float(yaw_face))
        hb_to_bb[hb_gid] = bb_gid
        friendly_gids.add(hb_gid)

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
    slide_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")])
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

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    client = Gr00tZmqClient(host=host, port=port)
    W_o, H_o, W_r, H_r = 256, 192, 480, 270
    model.vis.global_.offwidth = max(W_o, W_r)
    model.vis.global_.offheight = max(H_o, H_r)
    ren_obs = mujoco.Renderer(model, height=H_o, width=W_o)
    ren_vid = mujoco.Renderer(model, height=H_r, width=W_r)

    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 2.75; cam_chase.elevation = -18.0; cam_chase.azimuth = 140.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 22.0; cam_top.elevation = -89.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    r_idx_i = ALL_24_FINGER_JOINTS[12:24].index("R_index_proximal_joint")
    chunk_exec = 8
    cur_chunk = None
    chunk_i = 0
    infer_ms, slips, tLs, tRs = [], [], [], []
    shots_fired = true_hits = friendly_fire = 0
    cleared_hostiles: set[int] = set()
    trigger_latched = False
    slide_cycle = flash_steps = 0
    max_slide_mm = max_x = 0.0
    fell = dropped = False
    frames = []

    for step in range(max_steps):
        pos = data.qpos[0:3].copy()
        max_x = max(max_x, float(pos[0]))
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

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        r_idx_cmd = float(q_f_r[r_idx_i])
        p_muz = data.site_xpos[muz_sid]
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)

        if (not trigger_latched) and (r_idx_cmd > 0.85) and (trig_deg > 7.0):
            trigger_latched = True
            shots_fired += 1
            slide_cycle = 2  # real 45 mm blowback slide recoil!
            flash_steps = 3  # glowing muzzle flash!
            for gid in list(hostile_gids | friendly_gids):
                hit, _, _, hgid = fire_ballistic_raycast(model, data, p_muz, b_hat, gid)
                if hit:
                    if hgid in friendly_gids:
                        friendly_fire += 1
                    elif hgid in hostile_gids and hgid not in cleared_hostiles:
                        true_hits += 1
                        hostile_hp[hgid] = hostile_hp.get(hgid, 0) + 1
                        if hostile_hp[hgid] >= 2:
                            cleared_hostiles.add(hgid)
                            hide_shoothouse_target(model, hb_to_bb[hgid], hgid)
                    break
        elif trigger_latched and (r_idx_cmd < 0.65):
            trigger_latched = False

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        set_muzzle_flash(model, gids, flash_int)
        if flash_steps > 0:
            flash_steps -= 1
        slide_cmd = 0.045 if slide_cycle > 0 else 0.0
        if slide_cycle > 0:
            slide_cycle -= 1

        # Step 25 Hz VLA action -> 2x 50 Hz SONIC decoder -> 20x 500 Hz physics!
        for sub in range(2):
            sc = slide_cmd if sub == 0 else (slide_cmd if slide_cycle > 0 else 0.0)
            step_decoder_500hz(model, data, ctrl, stab, touch_adr, tok, q_aim, q_f_tgt, neck_tgt, slide_aid, slide_cmd=sc)
            max_slide_mm = max(max_slide_mm, float(data.qpos[slide_qadr]) * 1000.0)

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

        if step % 2 == 0 or flash_int > 0.0:
            quat = data.qpos[3:7]
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            s_mm = float(data.qpos[slide_qadr]) * 1000.0

            cam_chase.lookat[:] = [pos[0] + 0.4, pos[1], 0.95]
            ren_vid.update_scene(data, camera=cam_chase)
            f_ch = _label(ren_vid.render().copy(), f"GR00T {tag} ZERO-SHOT | x={pos[0]:.1f}m | t={step*0.04:.1f}s")

            cam_top.lookat[:] = [7.0, 0.0, 0.0]
            ren_vid.update_scene(data, camera=cam_top)
            f_tp = _label(ren_vid.render().copy(), f"HELD-OUT SPRITES | CLEARED={len(cleared_hostiles)}/{len(hostile_gids)} | HITS={true_hits}/{shots_fired} | FF={friendly_fire}")

            ren_vid.update_scene(data, camera="head_rgbd")
            f_eg = ren_vid.render().copy()
            fov_hi = make_foveated_crop(f_eg, zoom=3.0)
            fh, fw = 92, 164
            fov_sm = np.asarray(Image.fromarray(fov_hi).resize((fw, fh), Image.BILINEAR))
            f_eg[-fh - 6 : -6, -fw - 6 : -6] = fov_sm
            f_eg = _label(f_eg, f"FPS EGO + 3x FOVEATED | infer={infer_ms[-1]:.0f}ms | trig={trig_deg:.0f}deg")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 112.0
            ren_vid.update_scene(data, camera=cam_2h)
            f_2h = _label(ren_vid.render().copy(), f"2H MAGNUM | slide={s_mm:.1f}mm | tL={tL:.0f}N tR={tR:.0f}N | slip={slip_mm:.1f}mm")

            frames.append(np.vstack([np.hstack([f_ch, f_tp]), np.hstack([f_eg, f_2h])]))

        if len(cleared_hostiles) == len(hostile_gids) and step > 200:
            break

    set_muzzle_flash(model, gids, 0.0)
    client.close()

    mp4_path = Path(out_prefix + ".mp4")
    sb_path = Path(out_prefix + "_sb12.png")
    if frames:
        h, w, _ = frames[0].shape
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}",
             "-pix_fmt", "rgb24", "-r", "12.5", "-i", "-", "-an", "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()

        idxs = np.linspace(0, len(frames) - 1, 12, dtype=int)
        tiles = [np.asarray(Image.fromarray(frames[i]).resize((640, 360), Image.BILINEAR)) for i in idxs]
        grid = np.vstack([np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)])
        Image.fromarray(grid).save(sb_path)

    metrics = {
        "tag": tag,
        "fell": fell,
        "dropped": dropped,
        "hostiles_cleared": len(cleared_hostiles),
        "hostiles_total": len(hostile_gids),
        "true_hits": true_hits,
        "shots": shots_fired,
        "hit_rate_pct": round(100.0 * true_hits / max(shots_fired, 1), 1),
        "friendly_fire": friendly_fire,
        "max_x": round(max_x, 2),
        "max_slide_mm": round(max_slide_mm, 1),
        "mean_slip_mm": round(float(np.mean(slips)) if slips else 0.0, 1),
        "max_slip_mm": round(float(np.max(slips)) if slips else 0.0, 1),
        "touchL_pct": round(float(np.mean(np.array(tLs) > 5.0) * 100.0) if tLs else 0.0, 1),
        "touchR_pct": round(float(np.mean(np.array(tRs) > 5.0) * 100.0) if tRs else 0.0, 1),
        "mean_infer_ms": round(float(np.mean(infer_ms)) if infer_ms else 0.0, 1),
        "mp4": str(mp4_path),
        "sb12": str(sb_path),
    }
    print(
        f"GR00T {tag} ZERO-SHOT SHOOTHOUSE: fell={fell} | dropped={dropped} | "
        f"cleared={metrics['hostiles_cleared']}/{metrics['hostiles_total']} | "
        f"true_hits={true_hits}/{shots_fired} ({metrics['hit_rate_pct']}%) | FF={friendly_fire} | "
        f"max_x={metrics['max_x']}m | max_slide={metrics['max_slide_mm']}mm | "
        f"slip={metrics['mean_slip_mm']}mm (max={metrics['max_slip_mm']}mm) | "
        f"touchL={metrics['touchL_pct']}% touchR={metrics['touchR_pct']}% | infer={metrics['mean_infer_ms']}ms",
        flush=True,
    )
    print("JSON_METRICS: " + json.dumps(metrics), flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--max-steps", type=int, default=850)
    ap.add_argument("--out-prefix", type=str, default=str(REPO_ROOT / ".agents" / "gr00t_v4_shoothouse_zeroshot"))
    ap.add_argument("--tag", type=str, default="v4")
    ap.add_argument("--theme", type=int, default=0)
    args = ap.parse_args()
    run_zeroshot_eval(host=args.host, port=args.port, max_steps=args.max_steps, out_prefix=args.out_prefix, tag=args.tag, theme_id=args.theme)


if __name__ == "__main__":
    main()
