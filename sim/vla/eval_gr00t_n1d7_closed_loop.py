#!/usr/bin/env python3
"""Phase 3: Closed-Loop End-to-End Evaluation of Fine-Tuned GR00T-N1.7-3B on Full G1+ SONIC Stack.

ZERO CQB state machine, ZERO recovery state machine, ZERO privileged info at deployment,
ZERO welds (`neq=0`), ZERO cheat forces (`qfrc_applied=0`).

Connects via ZeroMQ to NVIDIA's official `gr00t/eval/run_gr00t_server.py` (serving our
fine-tuned `sim/vla/checkpoints/gr00t_n1d7_g1_plus_cqb_4k/` in `bf16` on RTX 5070) and
executes 8-step receding-horizon chunks from the 16-step predicted action chunk:
  - `motion_token (64-D)` -> frozen `GR00T SONIC model_decoder.onnx` (15 lower-body DOFs)
  - `arm_targets_14 (14-D)` -> 500 Hz critically-damped `G1_ARM14_KP/KD` + `1.0*qfrc_bias` + `0.52 kg` payload FF
  - `left_hand_joints (12-D)` + `right_hand_joints (12-D)` -> CoACD Inspire DFQ servos
  - `neck_joints (2-D)` -> empirically stabilized critically-damped 2-DOF neck PD

Evaluates 3 unseen closed-loop scenarios and renders:
  - `.agents/gr00t_n1d7_closed_loop_vla.mp4` (3-column x 2-row: chase + ego_view)
  - `.agents/gr00t_n1d7_closed_loop_vla_sb12.png`
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import msgpack
import msgpack_numpy as mnp
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import zmq

from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.vla.collect_g1_sonic_lerobot_dataset import (
    BANK_DIR,
    init_g1_plus_model,
    reset_robot_with_magnum,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import (
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop

REPO_ROOT = Path(__file__).resolve().parents[2]


class Gr00tZmqClient:
    """Minimal ZMQ client matching `gr00t.policy.server_client.PolicyServer` wire protocol."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 60000) -> None:
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.sock.connect(f"tcp://{host}:{port}")

    def get_action(self, observation: dict) -> dict:
        req = {"endpoint": "get_action", "data": {"observation": observation, "options": None}}
        self.sock.send(msgpack.packb(req, default=mnp.encode))
        raw = self.sock.recv()
        if raw == b"ERROR":
            raise RuntimeError("GR00T server returned ERROR")
        resp = msgpack.unpackb(raw, object_hook=mnp.decode, raw=False)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"GR00T server error: {resp['error']}")
        return resp[0]  # (action_dict, info_dict) -> action_dict

    def close(self) -> None:
        self.sock.close(linger=0)
        self.ctx.term()


def build_vla_obs(
    rgb: np.ndarray,
    fov: np.ndarray,
    data: mujoco.MjData,
    ctrl,
    touch_adr: np.ndarray,
    grav_b: np.ndarray,
    prompt: str,
) -> dict:
    q29 = data.qpos[ctrl.qadr].astype(np.float32)
    qf24 = data.qpos[ctrl.f_qadr].astype(np.float32)
    qn2 = data.qpos[ctrl.n_qadr].astype(np.float32)
    t12 = np.tanh(np.clip(data.sensordata[touch_adr], 0.0, 200.0).astype(np.float32) / 25.0)
    return {
        "video": {
            "ego_view": rgb[None, None, ...].astype(np.uint8),
            "foveated_crop": fov[None, None, ...].astype(np.uint8),
        },
        "state": {
            "left_leg": q29[0:6][None, None, :],
            "right_leg": q29[6:12][None, None, :],
            "waist": q29[12:15][None, None, :],
            "left_arm": q29[15:22][None, None, :],
            "right_arm": q29[22:29][None, None, :],
            "left_hand": qf24[0:12][None, None, :],
            "right_hand": qf24[12:24][None, None, :],
            "projected_gravity": grav_b.astype(np.float32)[None, None, :],
            "neck": qn2[None, None, :],
            "inspire_touch": t12[None, None, :],
        },
        "language": {
            "annotation.human.task_description": [[prompt]],
        },
    }


def step_decoder_500hz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl,
    stabilizer: Mink2HWeaponStabilizer,
    touch_adr: np.ndarray,
    motion_token_64: np.ndarray,
    q_aim_14: np.ndarray,
    q_f_tgt_24: np.ndarray,
    neck_tgt_2: np.ndarray,
    slide_aid: int,
    slide_cmd: float | None = None,
) -> np.ndarray:
    """Decode VLA-predicted 64-D SONIC motion token via frozen SONIC decoder + 500 Hz payload-compensated arms."""
    quat = data.qpos[3:7].copy()
    R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)
    angvel_b = data.qvel[3:6].astype(np.float32)
    grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
    q_il_rel = (data.qpos[ctrl.qadr].astype(np.float32) - ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
    dq_il_cur = data.qvel[ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]
    for buf, val in (
        (ctrl.hist_angvel, angvel_b), (ctrl.hist_q, q_il_rel),
        (ctrl.hist_dq, dq_il_cur), (ctrl.hist_act, ctrl.last_act_il), (ctrl.hist_grav, grav_b),
    ):
        if not buf:
            buf.extend([val.copy() for _ in range(10)])
        else:
            buf.append(val.copy())

    dec_obs = np.concatenate([
        motion_token_64.astype(np.float32),
        np.stack(ctrl.hist_angvel).reshape(-1),
        np.stack(ctrl.hist_q).reshape(-1),
        np.stack(ctrl.hist_dq).reshape(-1),
        np.stack(ctrl.hist_act).reshape(-1),
        np.stack(ctrl.hist_grav).reshape(-1),
    ], axis=0)[None, :].astype(np.float32)
    act_il = ctrl.dec_sess.run(None, {ctrl.dec_in: dec_obs})[0][0]
    ctrl.last_act_il = act_il.copy()
    q_tgt_29 = ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * ctrl.scale_mj
    q_tgt_29[15:29] = q_aim_14

    if slide_aid >= 0 and slide_cmd is not None:
        data.ctrl[slide_aid] = float(slide_cmd)
    elif slide_aid >= 0:
        data.ctrl[slide_aid] = 0.0
    data.ctrl[ctrl.f_act] = q_f_tgt_24

    for _ in range(10):
        assert float(np.abs(data.qfrc_applied).max()) == 0.0
        tau_29 = ctrl.kp_mj * (q_tgt_29 - data.qpos[ctrl.qadr]) - ctrl.kd_mj * data.qvel[ctrl.vadr]
        tL_sub = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR_sub = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        tau_29[15:29] = stabilizer.compute_arm_torques_500hz(
            data, q_aim_14, touch_L_N=tL_sub, touch_R_N=tR_sub
        )
        data.ctrl[ctrl.act_ids] = np.clip(tau_29, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
        tau_n = np.clip(
            np.array([18.0, 5.5]) * (neck_tgt_2 - data.qpos[ctrl.n_qadr])
            - np.array([0.80, 0.08]) * data.qvel[ctrl.n_vadr],
            -ctrl.n_lim, ctrl.n_lim,
        )
        data.ctrl[ctrl.n_act] = tau_n
        mujoco.mj_step(model, data)

    return grav_b


def run_vla_scenario(
    client: Gr00tZmqClient,
    name: str,
    prompt: str,
    walls: list | None = None,
    target_xyz: tuple[float, float, float] | None = None,
    apply_knockoff: bool = False,
    n_vla_steps: int = 90,   # 90 * 25Hz = 3.6s (180 sim steps @ 50Hz)
    chunk_exec: int = 8,     # execute 8 steps of each 16-step predicted chunk before replanning
) -> tuple[list[np.ndarray], dict]:
    W, H = 320, 240
    targets = [(target_xyz[0], target_xyz[1], target_xyz[2], 0.28, 0.28, 0.65)] if target_xyz else None
    model, ctrl, q_f_base = init_g1_plus_model(walls=walls, targets=targets)
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren_ego = mujoco.Renderer(model, height=H, width=W)
    ren_chase = mujoco.Renderer(model, height=H, width=W)
    cam_chase = mujoco.MjvCamera()
    cam_chase.distance = 2.05
    cam_chase.elevation = -16.0
    cam_chase.azimuth = 132.0

    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    arm_jids = np.array([next(j for j in range(model.njnt) if model.jnt_qposadr[j] == adr) for adr in ctrl.qadr[15:29]])
    f_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
    arm_lo = model.jnt_range[arm_jids, 0].astype(np.float32)
    arm_hi = model.jnt_range[arm_jids, 1].astype(np.float32)
    f_lo = model.jnt_range[f_jids, 0].astype(np.float32)
    f_hi = model.jnt_range[f_jids, 1].astype(np.float32)

    data = mujoco.MjData(model)
    ctrl.reset()
    rw_bid, lw_bid, mag_bid, _ = reset_robot_with_magnum(model, data, ctrl, q_f_base)
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - data.xpos[rw_bid])
    p_L_in_R_nom = rw_R0.T @ (data.xpos[lw_bid] - data.xpos[rw_bid])
    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    # For recovery test, load start perturbation from unseen knock-off profile
    knock_arm_d = np.zeros(14, dtype=np.float32)
    knock_fing_d = np.zeros(24, dtype=np.float32)
    if apply_knockoff:
        npz = np.load(BANK_DIR / "rec_l_knock_low_walk.npz")
        knock_arm_d = (npz["delta_arm_14"][0] * 0.95).astype(np.float32)
        knock_fing_d = npz["delta_fing_24"][0].astype(np.float32)

    # Brief 10-step (0.2s) standing settle using nominal SONIC idle token before handing 100% control to VLA
    q_prev_aim = ctrl.q_arm_2h.copy()
    grav_b = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    frames: list[np.ndarray] = []
    fell, dropped = False, False
    slips, tLs, tRs, bore_errs, infer_ms = [], [], [], [], []
    action_chunk = None
    chunk_ptr = chunk_exec

    for vs in range(n_vla_steps):
        # Optional external physical knock-off disturbance during first 8 VLA steps (0.32s)
        in_knock = apply_knockoff and (vs < 8)
        ren_ego.update_scene(data, camera="head_rgbd")
        rgb = ren_ego.render().copy()
        fov = make_foveated_crop(rgb, 0.0, 0.0, zoom=3.0)

        if in_knock:
            # Query VLA anyway to keep timing realistic, or apply knock-off before releasing to 100% VLA!
            alpha = float(vs + 1) / 8.0
            q_aim_cmd = np.clip(ctrl.q_arm_2h + alpha * knock_arm_d, arm_lo, arm_hi)
            q_f_cmd = np.clip(q_f_base + alpha * knock_fing_d, f_lo, f_hi)
            neck_cmd = np.array([0.05, 0.0], dtype=np.float32)
            # Get idle token from SONIC encoder during initial disturbance only
            obs_tmp = build_vla_obs(rgb, fov, data, ctrl, touch_adr, grav_b, prompt)
            if action_chunk is None:
                t_i0 = time.time()
                action_chunk = client.get_action(obs_tmp)
                infer_ms.append((time.time() - t_i0) * 1000.0)
            tok_cmd = action_chunk["motion_token"][0, 0]
            chunk_ptr = chunk_exec  # force fresh VLA replan immediately when disturbance ends!
            status = "DISTURBANCE"
            st_col = (255, 130, 110)
        else:
            if chunk_ptr >= chunk_exec or action_chunk is None:
                obs = build_vla_obs(rgb, fov, data, ctrl, touch_adr, grav_b, prompt)
                t_i0 = time.time()
                action_chunk = client.get_action(obs)
                infer_ms.append((time.time() - t_i0) * 1000.0)
                chunk_ptr = 0
            tok_cmd = action_chunk["motion_token"][0, chunk_ptr]
            q_f_L = action_chunk["left_hand_joints"][0, chunk_ptr]
            q_f_R = action_chunk["right_hand_joints"][0, chunk_ptr]
            q_f_cmd = np.clip(np.concatenate([q_f_L, q_f_R]), f_lo, f_hi).astype(np.float32)
            neck_cmd = np.clip(action_chunk["neck_joints"][0, chunk_ptr], [-0.35, -1.4], [0.40, 1.4]).astype(np.float32)
            q_aim_cmd = np.clip(action_chunk["arm_targets_14"][0, chunk_ptr], arm_lo, arm_hi).astype(np.float32)
            chunk_ptr += 1
            status = "GR00T-N1.7 VLA (ZERO FSM)"
            st_col = (130, 255, 175)

        # Execute 2 sim steps (50 Hz) per 25 Hz VLA action step
        for _ in range(2):
            stab._dq_ref = np.clip((q_aim_cmd - q_prev_aim) / 0.02, -3.0, 3.0).astype(np.float64)
            q_prev_aim = q_aim_cmd.copy()
            grav_b = step_decoder_500hz(
                model, data, ctrl, stab, touch_adr,
                motion_token_64=tok_cmd, q_aim_14=q_aim_cmd, q_f_tgt_24=q_f_cmd,
                neck_tgt_2=neck_cmd, slide_aid=slide_aid,
            )

        if data.qpos[2] < 0.34:
            fell = True
        rw_R_now = data.xmat[rw_bid].reshape(3, 3)
        slip_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[mag_bid] - data.xpos[rw_bid]) - p_mag0_rel) * 1000.0)
        werr_mm = float(np.linalg.norm(rw_R_now.T @ (data.xpos[lw_bid] - data.xpos[rw_bid]) - p_L_in_R_nom) * 1000.0)
        tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        tR = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
        if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
            dropped = True
        slips.append(slip_mm)
        tLs.append(tL)
        tRs.append(tR)

        gt_err_deg = 99.0
        if target_xyz is not None:
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            to_t = np.array(target_xyz) - p_muz
            to_t = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_t), -1.0, 1.0))))
            bore_errs.append(gt_err_deg)

        # Render chase + ego stacked vertically (320 x 480)
        pos = data.qpos[0:3]
        cam_chase.lookat[:] = [pos[0] + 0.15, pos[1], 0.85]
        ren_chase.update_scene(data, camera=cam_chase)
        chase_im = Image.fromarray(ren_chase.render())
        ego_im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(chase_im)
        dr.rectangle([(0, 0), (W, 34)], fill=(12, 16, 22))
        dr.text((6, 3), f"{name} | {status}", fill=st_col)
        err_s = f"bore={gt_err_deg:4.1f}deg" if target_xyz else f"w={werr_mm:3.0f}mm"
        dr.text((6, 18), f"slip={slip_mm:4.1f}mm tL={tL:4.0f}N tR={tR:4.0f}N {err_s}", fill=(220, 235, 250))
        dr2 = ImageDraw.Draw(ego_im)
        dr2.rectangle([(0, 0), (W, 18)], fill=(12, 16, 22))
        dr2.text((6, 3), f"ego_view (VLA input) | t={vs*0.04:.2f}s", fill=(255, 220, 130))
        frames.append(np.concatenate([np.asarray(chase_im), np.asarray(ego_im)], axis=0))

    metrics = {
        "fell": fell,
        "dropped": dropped,
        "max_slip_mm": round(float(np.max(slips)), 1),
        "touchL_pct": round(float(np.mean([x > 2.0 for x in tLs[12:]]) * 100.0), 1),
        "post_tL_N": round(float(np.mean(tLs[-20:])), 1),
        "post_tR_N": round(float(np.mean(tRs[-20:])), 1),
        "min_bore_err_deg": round(float(np.min(bore_errs)), 1) if bore_errs else None,
        "mean_infer_ms": round(float(np.mean(infer_ms)), 1) if infer_ms else 0.0,
    }
    print(f"[{name:20s}] {metrics}", flush=True)
    return frames, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    args = ap.parse_args()

    client = Gr00tZmqClient(host=args.host, port=args.port)
    scenarios = [
        (
            "VLA_RECOVERY",
            "recover two-handed pistol grasp after arm disturbance while maintaining balance",
            None,
            None,
            True,
        ),
        (
            "VLA_FAR_RGB_AIM",
            "advance smoothly and aim handgun at red target in two-handed stance",
            None,
            (6.2, -0.8, 1.18),
            False,
        ),
        (
            "VLA_COVER_FLANK",
            "maneuver around cover wall and engage red target in two-handed stance",
            [("vla_cover_wall", 2.1, 0.35, 0.14, 0.68, 1.05, (0.42, 0.45, 0.49, 1.0), True)],
            (5.4, -0.9, 1.15),
            False,
        ),
    ]

    panels = []
    for name, prompt, walls, tgt, knock in scenarios:
        frs, _ = run_vla_scenario(client, name, prompt, walls=walls, target_xyz=tgt, apply_knockoff=knock, n_vla_steps=100)
        panels.append(frs)
    client.close()

    n_fr = min(len(p) for p in panels)
    combined = [np.concatenate([panels[0][t], panels[1][t], panels[2][t]], axis=1) for t in range(n_fr)]
    H_tot, W_tot, _ = combined[0].shape

    out_mp4 = REPO_ROOT / ".agents" / "gr00t_n1d7_closed_loop_vla.mp4"
    out_sb = REPO_ROOT / ".agents" / "gr00t_n1d7_closed_loop_vla_sb12.png"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_tot}x{H_tot}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in combined:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(combined) - 1, 12, dtype=int)
    tw, th = 640, 320
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved closed-loop GR00T-N1.7 VLA footage -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    main()
