#!/usr/bin/env python3
"""Build Upgraded AMP Latent Bank + Physics-Verified Phase Bank from ALL 240 Composite Kimodo-G1 + 320 Atomic + PHP Clips.

1. Encodes all 240 long 5.5-6.0 s high-level composite Kimodo-G1 sequences (`sim/weapons/kimodo_composite_cqb/`)
   + 320 atomic Kimodo-G1 clips + PHP parkour clips into `sim/unified_wbc/latent_bank.npz` (rich 22-D AMP expert bank!).
2. Selects 24 diverse, high-level tactical & WCT parkour skills (steerable sprint, sustained low crouch-run,
   tall-wall brake/peek, waist-wall crouch/popup, WCT slide/dive/hurdle/platform, shoot-evade lunges, PHP parkour),
   verifies EVERY SINGLE ONE in real 2.0 s `mujoco_warp` physics, and saves all 100% zero-fall skills into
   `sim/unified_wbc/phase_bank.npz`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import mujoco_warp as mjw
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R
import torch
import warp as wp

from sim.tactical_evasion.run_motionbricks_sonic_physics import MUJOCO_TO_ISAACLAB, SONIC_DIR
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH, load_g1_csv_30hz
from sim.unified_wbc.build_latent_bank import KIMODO_320_DIR, _resample_to_50hz
from sim.unified_wbc.build_phase_bank_v8 import PHP_ROOT, _load_php_50hz, _rot_z
from sim.unified_wbc.train_unified_wbc import REPO_ROOT, UnifiedWBCEnv, _quat_wxyz_to_rotmat

COMPOSITE_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb"
LATENT_OUT = REPO_ROOT / "sim" / "unified_wbc" / "latent_bank.npz"
PHASE_OUT = REPO_ROOT / "sim" / "unified_wbc" / "phase_bank.npz"


def main() -> None:
    t0 = time.time()
    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name
    mj_joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])

    # 1. Build rich 22-D AMP expert bank from ALL 240 composite Kimodo clips + 320 atomic + 60 PHP parkour clips!
    amp_list = []
    comp_files = sorted(COMPOSITE_DIR.rglob("*.csv"))
    atom_files = sorted(KIMODO_320_DIR.rglob("*.csv"))
    php_files = (
        sorted((PHP_ROOT / "motions-locomotion").glob("*_motion.npz"))[:20]
        + sorted((PHP_ROOT / "motions-low-step").glob("*_motion.npz"))[:20]
        + sorted((PHP_ROOT / "motions-high-step").glob("*_motion.npz"))[:20]
    )
    print(f"[CompositeBanks] Extracting AMP style bank from {len(comp_files)} composite + {len(atom_files)} atomic + {len(php_files)} PHP clips...", flush=True)

    for p in comp_files + atom_files:
        arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 36 or not np.isfinite(arr).all() or len(arr) < 40:
            continue
        pos, q_xyzw, q_mj, _ = _resample_to_50hz(arr, True)
        linvel_w = np.gradient(pos, 1.0 / 50.0, axis=0).astype(np.float32)
        Rmats = R.from_quat(q_xyzw).as_matrix().astype(np.float32)
        for t in range(0, len(pos) - 5, 8):
            Rb = Rmats[t]
            grav_b = Rb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            vel_b = Rb.T @ linvel_w[t]
            amp_list.append(np.concatenate([[pos[t, 2]], grav_b, vel_b, q_mj[t, :15]]).astype(np.float32))

    for p in php_files:
        pos, q_xyzw, q_mj, _ = _load_php_50hz(p, mj_joint_names, start_frac=0.15)
        linvel_w = np.gradient(pos, 1.0 / 50.0, axis=0).astype(np.float32)
        Rmats = R.from_quat(q_xyzw).as_matrix().astype(np.float32)
        for t in range(0, len(pos) - 5, 10):
            Rb = Rmats[t]
            grav_b = Rb.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
            vel_b = Rb.T @ linvel_w[t]
            amp_list.append(np.concatenate([[pos[t, 2]], grav_b, vel_b, q_mj[t, :15]]).astype(np.float32))

    amp_feat = np.stack(amp_list, axis=0).astype(np.float32)
    old_bank = dict(np.load(LATENT_OUT)) if LATENT_OUT.exists() else {}
    old_bank["amp_feat"] = amp_feat
    np.savez(LATENT_OUT, **old_bank)
    print(f"[CompositeBanks] Saved {len(amp_feat)} AMP style frames -> {LATENT_OUT} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Build 24-skill high-level composite + PHP + steerable sprint Phase Bank & verify in mujoco_warp!
    php_loco = sorted((PHP_ROOT / "motions-locomotion").glob("*_motion.npz"))
    php_low = sorted((PHP_ROOT / "motions-low-step").glob("*_motion.npz"))
    php_high = sorted((PHP_ROOT / "motions-high-step").glob("*_motion.npz"))

    CANDIDATES = [
        # Steerable sprinting (MotionBricks + PHP)
        ("sprint_fwd",         "mb",   "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   -0.45),
        ("sprint_turn_L",      "mb",   "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   +0.55),
        ("sprint_turn_R",      "mb",   "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   -1.15),
        ("php_run_fwd",        "php",  php_loco[1],                                                               0.0),
        ("php_run_L",          "php",  php_loco[1],                                                              +0.85),
        ("php_run_R",          "php",  php_loco[1],                                                              -0.85),
        # High-level composite Kimodo-G1 tall-wall & corner sequences
        ("comp_tall_peek_L",   "comp", "tall_wall_seq/tall_sprint_brake_peek_L_bound_s0.csv",                     0.0),
        ("comp_tall_peek_R",   "comp", "tall_wall_seq/tall_sprint_brake_peek_R_bound_s0.csv",                     0.0),
        ("comp_pie_L_evade",   "comp", "tall_wall_seq/tall_pie_corner_L_evade_s0.csv",                            0.0),
        ("comp_pie_R_evade",   "comp", "tall_wall_seq/tall_pie_corner_R_evade_s0.csv",                            0.0),
        # High-level composite Kimodo-G1 waist-high wall crouch-run & pop-up sequences
        ("comp_waist_crouch",  "comp", "waist_wall_seq/waist_crouch_run_popup_duck_bound_s0.csv",                 0.0),
        ("comp_waist_zig",     "comp", "waist_wall_seq/waist_duck_run_zigzag_cover_s0.csv",                       0.0),
        ("comp_waist_flank_L", "comp", "waist_wall_seq/waist_crouch_run_fast_L_flank_s0.csv",                     0.0),
        ("comp_waist_flank_R", "comp", "waist_wall_seq/waist_crouch_run_fast_R_flank_s0.csv",                     0.0),
        # High-level composite Kimodo-G1 shoot-on-move & active evasion
        ("comp_evade_L",       "comp", "shoot_evade_seq/advance_2h_duck_lunge_L_continue_s0.csv",                 0.0),
        ("comp_evade_R",       "comp", "shoot_evade_seq/advance_2h_duck_lunge_R_continue_s0.csv",                 0.0),
        ("comp_zigzag_aim",    "comp", "shoot_evade_seq/zigzag_sprint_evade_aim_burst_s0.csv",                    0.0),
        ("comp_juke_cut",      "comp", "shoot_evade_seq/slow_pie_advance_explosive_juke_s0.csv",                  0.0),
        # High-level composite Kimodo-G1 WCT parkour & PHP hurdle/step
        ("comp_wct_hurdle",    "comp", "low_barrier_wct/wct_hurdle_low_barrier_land_aim_s0.csv",                  0.0),
        ("comp_wct_rail_duck", "comp", "low_barrier_wct/wct_sprint_duck_under_rail_cut_s0.csv",                   0.0),
        ("comp_wct_bank_L",    "comp", "wct_parkour_seq/wct_wall_bank_cut_L_sprint_s0.csv",                       0.0),
        ("comp_wct_bank_R",    "comp", "wct_parkour_seq/wct_wall_bank_cut_R_sprint_s0.csv",                       0.0),
        ("php_high_step",      "php",  php_high[0],                                                               0.0),
        ("comp_full_assault",  "comp", "cross_height_seq/full_cqb_assault_chain_s0.csv",                          0.0),
    ]

    L = 64
    Z_phase = np.zeros((len(CANDIDATES), L, 64), dtype=np.float32)
    names = []
    for ci, (name, kind, src, yaw_rate) in enumerate(CANDIDATES):
        names.append(name)
        if kind == "mb":
            arr = load_g1_csv_30hz(str(src))
            pos, q_xyzw, q_mj, dq_mj = _resample_to_50hz(arr, False)
        elif kind == "php":
            pos, q_xyzw, q_mj, dq_mj = _load_php_50hz(Path(src), mj_joint_names, start_frac=0.25)
        else:
            p = COMPOSITE_DIR / str(src)
            arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
            pos, q_xyzw, q_mj, dq_mj = _resample_to_50hz(arr, True)

        n_f = len(pos)
        q_il = q_mj[:, MUJOCO_TO_ISAACLAB]
        dq_il = dq_mj[:, MUJOCO_TO_ISAACLAB]
        Rmats = R.from_quat(q_xyzw).as_matrix().astype(np.float32)
        max_t = max(1, n_f - 46)
        ts = np.linspace(0, max_t - 1, L).astype(int)
        for pi, t in enumerate(ts):
            Rb = Rmats[t]
            enc_obs = np.zeros((1, 1762), dtype=np.float32)
            for k in range(10):
                fi = min(n_f - 1, t + k * 5)
                enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q_il[fi]
                enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq_il[fi]
                R_rel = _rot_z(float(yaw_rate) * (k * 0.10)) @ (Rb.T @ Rmats[fi])
                enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)
            Z_phase[ci, pi] = enc_sess.run(None, {enc_in: enc_obs})[0][0]

    # Physics-verify ALL 24 skills in mujoco_warp for 2.0 s!
    n_s = len(CANDIDATES)
    env = UnifiedWBCEnv(n_envs=n_s, device="cuda:0")
    Zp = torch.tensor(Z_phase, device="cuda:0")
    idx = torch.arange(n_s, device="cuda:0")
    max_spd = torch.zeros(n_s, device="cuda:0")
    min_z = torch.full((n_s,), 2.0, device="cuda:0")
    max_z = torch.zeros(n_s, device="cuda:0")

    for st in range(100):
        z_tok = Zp[idx, st % L]
        Rm = _quat_wxyz_to_rotmat(env.qpos_t[:, 3:7])
        grav_b = torch.bmm(Rm.transpose(1, 2), torch.tensor([0.0, 0.0, -1.0], device="cuda:0").view(1, 3, 1).expand(n_s, 3, 1)).squeeze(-1)
        q_il_rel = (env.qpos_t[:, env.qadr] - env.default_q_mj.unsqueeze(0))[:, env.mj_to_il]
        dq_il = env.qvel_t[:, env.vadr][:, env.mj_to_il]
        env.hist_angvel = torch.roll(env.hist_angvel, -1, 1); env.hist_angvel[:, -1] = env.qvel_t[:, 3:6]
        env.hist_q = torch.roll(env.hist_q, -1, 1); env.hist_q[:, -1] = q_il_rel
        env.hist_dq = torch.roll(env.hist_dq, -1, 1); env.hist_dq[:, -1] = dq_il
        env.hist_act = torch.roll(env.hist_act, -1, 1); env.hist_act[:, -1] = env.last_act_il
        env.hist_grav = torch.roll(env.hist_grav, -1, 1); env.hist_grav[:, -1] = grav_b
        dec_obs = torch.cat([
            z_tok,
            env.hist_angvel.reshape(n_s, -1),
            env.hist_q.reshape(n_s, -1),
            env.hist_dq.reshape(n_s, -1),
            env.hist_act.reshape(n_s, -1),
            env.hist_grav.reshape(n_s, -1),
        ], dim=-1)
        act_il = env.sonic_dec(dec_obs)
        env.last_act_il = act_il
        tgt = act_il[:, env.il_to_mj] * env.scale_mj.unsqueeze(0) + env.default_q_mj.unsqueeze(0)
        for _ in range(5):
            tau = torch.clamp(env.kp_mj * (tgt - env.qpos_t[:, env.qadr]) - env.kd_mj * env.qvel_t[:, env.vadr], -env.eff_lim_mj, env.eff_lim_mj)
            env.ctrl_t[:, env.act_ids] = tau
            mjw.step(env.mw, env.dw)
        wp.synchronize()
        max_spd = torch.maximum(max_spd, torch.linalg.norm(env.qvel_t[:, 0:2], dim=-1))
        min_z = torch.minimum(min_z, env.qpos_t[:, 2])
        max_z = torch.maximum(max_z, env.qpos_t[:, 2])

    ok_idx = []
    print("\n--- REALIZED MUJOCO_WARP PHYSICS (24-SKILL COMPOSITE V9 PHASE BANK) ---", flush=True)
    for i, name in enumerate(names):
        Rm = _quat_wxyz_to_rotmat(env.qpos_t[i : i + 1, 3:7])[0]
        yaw_deg = math.degrees(math.atan2(Rm[1, 0].item(), Rm[0, 0].item()))
        mz = min_z[i].item()
        st_lbl = "OK" if mz >= 0.36 else "FELL"
        if mz >= 0.36:
            ok_idx.append(i)
        print(
            f"  [{st_lbl:4s}] {name:18s} -> x={env.qpos_t[i,0].item():+.2f}m y={env.qpos_t[i,1].item():+.2f}m "
            f"yaw={yaw_deg:+6.1f}deg spd={max_spd[i].item():.2f}m/s z=[{mz:.2f},{max_z[i].item():.2f}]m",
            flush=True,
        )

    np.savez(PHASE_OUT, Z_phase=Z_phase[ok_idx], names=np.array([names[i] for i in ok_idx]))
    print(f"\n[CompositeBanks] Saved {len(ok_idx)}/{n_s} ZERO-FALL skills -> {PHASE_OUT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
