#!/usr/bin/env python3
"""GRASP-TO (Harvard GRASP_code) Multi-Step Regrasping Trajectory Synthesizer in MuJoCo-Warp.

Adapts `thirdparty/GRASP_code`'s AR(1) smooth-knot prior + Tempered SMC / Elitist Surrogate
Trajectory Optimization directly onto our exact CoACD Halo CE Magnum + Inspire DFQ XML
(ZERO welds `neq=0`, ZERO cheat forces `qfrc=0`) on the local RTX 5070!

Synthesizes 3 physics-verified 1.0s (50-frame @ 50 Hz) multi-step finger + wrist regrasping
trajectories:
  1. `left_knock_outward`: Left support hand knocked 14cm outward (fingers open) -> smooth re-wrap
  2. `left_knock_low`:     Left support hand knocked 10cm low/back -> clear magazine -> wrap tguard
  3. `right_slip_reseat`:  Right trigger hand loosened + Magnum shifted 2cm -> left anchor -> re-clamp

Outputs:
  - `sim/weapons/regrasping_library/{scenario}.npz`
  - `.agents/grasp_to_regrasping_library.mp4`
  - `.agents/grasp_to_regrasping_library_sb12.png`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import mujoco_warp as mjw
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import torch
import warp as wp
import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import SONIC_CONSTS
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.grasp_recovery_2h import L_FOUR_FINGER_INT, L_FOUR_FINGER_PROX, R_GRIP_ALL
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
from sim.weapons.mink_2h_stabilizer import TOUCH_SENSOR_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
LIB_DIR = REPO_ROOT / "sim" / "weapons" / "regrasping_library"


def sample_ar1_knots(
    mean_knots: torch.Tensor, sigma: torch.Tensor, n_particles: int, rho: float = 0.85
) -> torch.Tensor:
    """GRASP_code AR(1) temporally correlated knot prior: [N, K, D]."""
    K, D = mean_knots.shape
    eps = torch.randn((n_particles, K, D), device=mean_knots.device)
    ar = torch.zeros_like(eps)
    ar[:, 0] = eps[:, 0]
    s_innov = math.sqrt(max(1.0 - rho * rho, 1e-4))
    for k in range(1, K):
        ar[:, k] = rho * ar[:, k - 1] + s_innov * eps[:, k]
    return mean_knots.unsqueeze(0) + ar * sigma.view(1, 1, D)


def interpolate_knots(knots: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Linearly interpolate K knots [N, K, D] to T steps [N, T, D]."""
    N, K, D = knots.shape
    t_grid = torch.linspace(0.0, K - 1.0, n_steps, device=knots.device)
    idx0 = torch.clamp(t_grid.long(), 0, K - 2)
    idx1 = idx0 + 1
    frac = (t_grid - idx0.float()).view(1, n_steps, 1)
    return (1.0 - frac) * knots[:, idx0] + frac * knots[:, idx1]


def synthesize_library(n_particles: int = 96, n_stages: int = 10, n_knots: int = 8, n_steps: int = 50) -> None:
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * kp_mj * scale_mj

    j29 = json.loads(MANIFEST_PATH.read_text())["joint_names"]
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in j29])
    act_ids = np.array([
        next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j))
        for j in j29
    ])

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_arm_2h_np = default_q_mj[15:29].copy()
    for idx, jn in enumerate(j29[15:29]):
        if jn in mc_cfg:
            q_arm_2h_np[idx] = float(mc_cfg[jn])
    q_f_base_np = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base_np[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base_np[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base_np[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02

    f_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ALL_24_FINGER_JOINTS])
    f_act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in ALL_24_FINGER_JOINTS])
    f_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ALL_24_FINGER_JOINTS])
    arm_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in j29[15:29]])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")

    # Compute nominal seated 2H pose
    d0 = mujoco.MjData(model)
    mujoco.mj_resetData(model, d0)
    d0.qpos[0:3] = [0.0, 0.0, 0.79]
    d0.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = default_q_mj.copy()
    q_init[15:29] = q_arm_2h_np.copy()
    d0.qpos[qadr] = q_init
    d0.qpos[f_qadr] = q_f_base_np
    mujoco.mj_forward(model, d0)

    rw_p0 = d0.xpos[rw_bid].copy()
    rw_R0 = d0.xmat[rw_bid].reshape(3, 3).copy()
    lw_p0 = d0.xpos[lw_bid].copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125], dtype=np.float32)
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix().astype(np.float32)
    d0.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    d0.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, d0)

    p_L_in_R_nom = torch.tensor(rw_R0.T @ (lw_p0 - rw_p0), dtype=torch.float32, device=device)
    p_mag_in_R_nom = torch.tensor(rw_R0.T @ (d0.xpos[mag_bid] - rw_p0), dtype=torch.float32, device=device)
    qpos_nom_np = d0.qpos.copy()

    mw = mjw.put_model(model)
    if hasattr(mw.opt, "warn_overflow"):
        mw.opt.warn_overflow = 0
    dw = mjw.make_data(model, nworld=n_particles, nconmax=192, njmax=768)
    qpos_t = wp.to_torch(dw.qpos)
    qvel_t = wp.to_torch(dw.qvel)
    ctrl_t = wp.to_torch(dw.ctrl)
    xpos_t = wp.to_torch(dw.xpos)
    xmat_t = wp.to_torch(dw.xmat)
    sensor_t = wp.to_torch(dw.sensordata)
    qfrc_bias_t = wp.to_torch(dw.qfrc_bias)

    qadr_t = torch.tensor(qadr, dtype=torch.long, device=device)
    vadr_t = torch.tensor(vadr, dtype=torch.long, device=device)
    act_ids_t = torch.tensor(act_ids, dtype=torch.long, device=device)
    f_act_t = torch.tensor(f_act, dtype=torch.long, device=device)
    touch_adr_t = torch.tensor(touch_adr, dtype=torch.long, device=device)
    q_default_29_t = torch.tensor(q_init, dtype=torch.float32, device=device)
    q_arm_nom_t = torch.tensor(q_arm_2h_np, dtype=torch.float32, device=device)
    q_f_nom_t = torch.tensor(q_f_base_np, dtype=torch.float32, device=device)
    kp_29_t = torch.tensor(kp_mj, dtype=torch.float32, device=device)
    kd_29_t = torch.tensor(kd_mj, dtype=torch.float32, device=device)
    eff_29_t = torch.tensor(eff_lim_mj, dtype=torch.float32, device=device)
    arm_lo = torch.tensor(model.jnt_range[arm_jids, 0], dtype=torch.float32, device=device)
    arm_hi = torch.tensor(model.jnt_range[arm_jids, 1], dtype=torch.float32, device=device)
    f_lo = torch.tensor(model.jnt_range[f_jids, 0], dtype=torch.float32, device=device)
    f_hi = torch.tensor(model.jnt_range[f_jids, 1], dtype=torch.float32, device=device)

    scenarios = ["left_knock_outward", "left_knock_low", "right_slip_reseat"]
    best_trajs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for sc in scenarios:
        t0 = time.time()
        q0_sc = qpos_nom_np.copy()
        if sc == "left_knock_outward":
            q0_sc[qadr[16]] += 0.36   # L shoulder_roll outward (~14cm)
            q0_sc[qadr[18]] -= 0.22   # L elbow open
            for idx in L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT:
                q0_sc[f_qadr[idx]] = 0.08
        elif sc == "left_knock_low":
            q0_sc[qadr[15]] += 0.28   # L shoulder_pitch down
            q0_sc[qadr[16]] += 0.24   # L shoulder_roll out
            for idx in L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT:
                q0_sc[f_qadr[idx]] = 0.08
        elif sc == "right_slip_reseat":
            q0_sc[mag_qadr : mag_qadr + 3] += np.array([0.018, 0.005, -0.006])
            for idx in R_GRIP_ALL:
                q0_sc[f_qadr[idx]] = max(0.20, q0_sc[f_qadr[idx]] - 0.55)

        q0_t = torch.tensor(q0_sc, dtype=torch.float32, device=device)
        mean_knots = torch.zeros((n_knots, 38), dtype=torch.float32, device=device)
        # Seed knot 0 near perturbed start so trajectory starts smoothly!
        mean_knots[0, :14] = (q0_t[qadr_t[15:29]] - q_arm_nom_t)
        mean_knots[0, 14:38] = (q0_t[torch.tensor(f_qadr, device=device)] - q_f_nom_t)
        for k in range(1, n_knots):
            frac = 1.0 - float(k) / float(n_knots - 1)
            mean_knots[k] = mean_knots[0] * (frac ** 1.5)

        sigma = torch.cat([torch.full((14,), 0.14, device=device), torch.full((24,), 0.35, device=device)])
        best_cost = 1e9
        best_k = mean_knots.clone()

        for st in range(n_stages):
            # Tempered SMC / CEM update with AR(1) smooth knots (GRASP-TO)
            cand_knots = sample_ar1_knots(mean_knots, sigma, n_particles, rho=0.82)
            cand_knots[0] = best_k  # elitist preserve
            traj = interpolate_knots(cand_knots, n_steps)  # [N, T, 38]

            qpos_t[:] = q0_t.unsqueeze(0)
            qvel_t[:] = 0.0
            mjw.forward(mw, dw)

            total_cost = torch.zeros(n_particles, device=device)
            for t in range(n_steps):
                q_tgt_29 = q_default_29_t.unsqueeze(0).repeat(n_particles, 1)
                q_tgt_29[:, 15:29] = torch.clamp(q_arm_nom_t.unsqueeze(0) + traj[:, t, :14], arm_lo, arm_hi)
                q_f_tgt = torch.clamp(q_f_nom_t.unsqueeze(0) + traj[:, t, 14:38], f_lo, f_hi)
                if slide_aid >= 0:
                    ctrl_t[:, slide_aid] = 0.0
                ctrl_t[:, f_act_t] = q_f_tgt
                for _ in range(10):
                    tau_29 = kp_29_t * (q_tgt_29 - qpos_t[:, qadr_t]) - kd_29_t * qvel_t[:, vadr_t]
                    tau_29[:, 15:29] += 0.85 * qfrc_bias_t[:, vadr_t[15:29]]
                    ctrl_t[:, act_ids_t] = torch.clamp(tau_29, -eff_29_t, eff_29_t)
                    mjw.step(mw, dw)

                rw_p = xpos_t[:, rw_bid, :]
                rw_R = xmat_t[:, rw_bid, :].view(-1, 3, 3)
                lw_p = xpos_t[:, lw_bid, :]
                mag_p = xpos_t[:, mag_bid, :]
                p_mag_err = torch.norm(torch.bmm(rw_R.transpose(1, 2), (mag_p - rw_p).unsqueeze(-1)).squeeze(-1) - p_mag_in_R_nom, dim=-1)
                p_w_err = torch.norm(torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1) - p_L_in_R_nom, dim=-1)
                touch_raw = torch.clamp(sensor_t[:, touch_adr_t], 0.0, 200.0)
                tL = torch.tanh(touch_raw[:, :6].sum(dim=-1) / 8.0)
                tR = torch.tanh(touch_raw[:, 6:12].sum(dim=-1) / 12.0)

                # Higher terminal weight in second half of horizon (multi-step clearance -> wrap!)
                w_time = 0.5 + 1.5 * (t / float(n_steps - 1))
                step_cost = w_time * (20.0 * p_mag_err + 12.0 * p_w_err - 1.5 * tL - 1.5 * tR)
                total_cost += step_cost

            # Tempered softmax weights (Tempered SMC) + elite mean update
            costs_shifted = total_cost - total_cost.min()
            temp = max(float(costs_shifted.std().item()) * 0.35, 1e-3)
            weights = torch.softmax(-costs_shifted / temp, dim=0)
            mean_knots = (weights.view(-1, 1, 1) * cand_knots).sum(dim=0)
            sigma = sigma * 0.86

            min_idx = int(torch.argmin(total_cost).item())
            if float(total_cost[min_idx].item()) < best_cost:
                best_cost = float(total_cost[min_idx].item())
                best_k = cand_knots[min_idx].clone()

        best_seq = interpolate_knots(best_k.unsqueeze(0), n_steps)[0].cpu().numpy()
        best_trajs[sc] = (q0_sc, best_seq)
        np.savez(LIB_DIR / f"{sc}.npz", qpos_init=q0_sc, delta_arm_14=best_seq[:, :14], delta_fing_24=best_seq[:, 14:38], best_cost=best_cost)
        print(f"GRASP-TO [{sc:18s}]: best_cost={best_cost:7.2f} | saved {LIB_DIR / (sc + '.npz')} ({time.time()-t0:.1f}s)", flush=True)

    # Render 3-panel side-by-side MP4 + 12-frame storyboard verifying all 3 synthesized regrasps in CPU MuJoCo!
    W, H = 426, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.distance = 0.58
    cam.elevation = -10.0
    cam.azimuth = 52.0

    panel_frames: dict[str, list[np.ndarray]] = {}
    for sc, (q0_sc, seq) in best_trajs.items():
        d = mujoco.MjData(model)
        d.qpos[:] = q0_sc
        d.qvel[:] = 0.0
        mujoco.mj_forward(model, d)
        frs = []
        for t in range(n_steps):
            q_tgt_29 = q_init.copy()
            q_tgt_29[15:29] = np.clip(q_arm_2h_np + seq[t, :14], model.jnt_range[arm_jids, 0], model.jnt_range[arm_jids, 1])
            q_f_tgt = np.clip(q_f_base_np + seq[t, 14:38], model.jnt_range[f_jids, 0], model.jnt_range[f_jids, 1])
            if slide_aid >= 0:
                d.ctrl[slide_aid] = 0.0
            d.ctrl[f_act] = q_f_tgt
            for _ in range(10):
                tau_29 = kp_mj * (q_tgt_29 - d.qpos[qadr]) - kd_mj * d.qvel[vadr]
                tau_29[15:29] += 0.85 * d.qfrc_bias[vadr[15:29]]
                d.ctrl[act_ids] = np.clip(tau_29, -eff_lim_mj, eff_lim_mj)
                mujoco.mj_step(model, d)
            cam.lookat[:] = d.xpos[mag_bid].copy()
            ren.update_scene(d, camera=cam)
            im = Image.fromarray(ren.render())
            tL = float(np.clip(d.sensordata[touch_adr[:6]], 0, 200).sum())
            tR = float(np.clip(d.sensordata[touch_adr[6:12]], 0, 200).sum())
            dr = ImageDraw.Draw(im)
            dr.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
            dr.text((6, 6), f"{sc} | t={t*0.02:.2f}s | tL={tL:.1f}N tR={tR:.1f}N", fill=(140, 255, 170))
            frs.append(np.asarray(im))
        panel_frames[sc] = frs

    out_mp4 = REPO_ROOT / ".agents" / "grasp_to_regrasping_library.mp4"
    out_sb = REPO_ROOT / ".agents" / "grasp_to_regrasping_library_sb12.png"
    combined = [np.concatenate([panel_frames[s][t] for s in scenarios], axis=1) for t in range(n_steps)]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*3}x{H}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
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
    tw, th = 640, 180
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved GRASP-TO multi-step regrasping footage -> {out_mp4} and {out_sb}")


if __name__ == "__main__":
    synthesize_library()
