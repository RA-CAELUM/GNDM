#!/usr/bin/env python3
"""Build & Physics-Verify the 20-Skill `GNDM-WBC v8` Phase Bank (MotionBricks + PHP Parkour + Kimodo CQB).

Every single skill is encoded into `GR00T SONIC`'s 64-D token manifold (`L=64` phase steps) and
verified in real `mujoco_warp` physics for 2.0 s before saving `sim/unified_wbc/phase_bank.npz`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R
import torch
import warp as wp
import mujoco_warp as mjw

from sim.tactical_evasion.run_motionbricks_sonic_physics import MUJOCO_TO_ISAACLAB, SONIC_DIR
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH, load_g1_csv_30hz
from sim.unified_wbc.build_latent_bank import KIMODO_320_DIR, _resample_to_50hz
from sim.unified_wbc.train_unified_wbc import REPO_ROOT, UnifiedWBCEnv, _quat_wxyz_to_rotmat

PHP_ROOT = REPO_ROOT / "thirdparty" / "instantACP" / "data" / "php_parkour"
OUT_PATH = REPO_ROOT / "sim" / "unified_wbc" / "phase_bank.npz"


def _rot_z(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _load_php_50hz(npz_path: Path, mj_joint_names: list[str], start_frac: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a 50 Hz PHP parkour NPZ and map its 29 joints to exact MuJoCo joint order."""
    d = np.load(npz_path)
    jpos = d["joint_pos"].astype(np.float32)  # (T, 36): pos(3), quat_wxyz(4), q(29)
    php_names = [str(x) for x in d["joint_names"]]
    perm = [php_names.index(jn) for jn in mj_joint_names]

    s0 = int(len(jpos) * start_frac)
    jpos = jpos[s0:]
    pos = jpos[:, :3].copy()
    qwxyz = jpos[:, 3:7].copy()
    q_xyzw = qwxyz[:, [1, 2, 3, 0]]
    q_xyzw /= np.maximum(1e-8, np.linalg.norm(q_xyzw, axis=1, keepdims=True))
    q_mj = jpos[:, 7:][:, perm].copy()
    dq_mj = np.gradient(q_mj, 1.0 / 50.0, axis=0).astype(np.float32)
    return pos, q_xyzw.astype(np.float32), q_mj, dq_mj


def main() -> None:
    enc_sess = ort.InferenceSession(str(SONIC_DIR / "model_encoder.onnx"), providers=["CPUExecutionProvider"])
    enc_in = enc_sess.get_inputs()[0].name
    mj_joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])

    # Pick representative PHP parkour & locomotion clips
    php_loco = sorted((PHP_ROOT / "motions-locomotion").glob("*_motion.npz"))
    php_low = sorted((PHP_ROOT / "motions-low-step").glob("*_motion.npz"))
    php_high = sorted((PHP_ROOT / "motions-high-step").glob("*_motion.npz"))

    # 20-skill unified library: Sprint + Steer + True Low-Crouch + PHP Parkour + Kimodo CQB!
    CLIPS = [
        # High-speed steerable sprint (MotionBricks)
        ("sprint_fwd",      "mb",  "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   -0.45),
        ("sprint_turn_L",   "mb",  "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   +0.55),
        ("sprint_turn_R",   "mb",  "locomotion/bs_1d_linear/run_loop_180_R_003__A326.csv",                   -1.15),
        # PHP agile running & turning
        ("php_run_fwd",     "php", php_loco[1],                                                               0.0),
        ("php_run_L",       "php", php_loco[1],                                                              +0.85),
        ("php_run_R",       "php", php_loco[1],                                                              -0.85),
        # Low-crouch / duck-run / evasion lunges (for 0.95 m brown boxes & incoming 60 fps darts!)
        ("duck_jog_fwd",    "mb",  "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",   0.0),
        ("duck_jog_L",      "mb",  "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",  +0.90),
        ("duck_jog_R",      "mb",  "avoidance/neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544.csv",  -0.90),
        ("km_lunge_L",      "km",  "evasion/evade_side_lunge_L_s0.csv",                                       0.0),
        ("km_lunge_R",      "km",  "evasion/evade_side_lunge_R_s0.csv",                                       0.0),
        ("km_crouch_adv",   "km",  "waist_cover/waist_crouch_strafe_L_s1.csv",                                0.0),
        # PHP Parkour + No-Hand Vault + Gap Jump!
        ("php_low_step",    "php", php_low[0],                                                                0.0),
        ("php_high_step",   "php", php_high[0],                                                               0.0),
        ("mb_vault_075",    "mb",  "jump/jump_over_obstacle_no_hand_0_75m_R_103__A416.csv",                   0.0),
        ("km_jump_gap",     "km",  "elevation/elev_jump_gap_land_aim_s1.csv",                                 0.0),
        # Kimodo-G1 CQB cover-braking, corner-leaning & shoot-on-move
        ("km_tall_brake",   "km",  "tall_wall/tall_brake_plant_L_s0.csv",                                     0.0),
        ("km_peek_L",       "km",  "tall_wall/tall_peek_left_s0.csv",                                         0.0),
        ("km_peek_R",       "km",  "tall_wall/tall_peek_right_s0.csv",                                        0.0),
        ("km_shoot_move",   "km",  "shoot_move/shoot_advance_slow_s0.csv",                                    0.0),
    ]

    L = 64
    Z_phase = np.zeros((len(CLIPS), L, 64), dtype=np.float32)
    names = []

    for ci, (name, kind, src, yaw_rate) in enumerate(CLIPS):
        names.append(name)
        if kind == "mb":
            arr = load_g1_csv_30hz(str(src))
            pos, q_xyzw, q_mj, dq_mj = _resample_to_50hz(arr, False)
        elif kind == "php":
            pos, q_xyzw, q_mj, dq_mj = _load_php_50hz(Path(src), mj_joint_names, start_frac=0.25)
        else:
            p = KIMODO_320_DIR / str(src)
            if not p.exists():
                cat = str(src).split("/")[0]
                p = sorted((KIMODO_320_DIR / cat).glob("*.csv"))[0]
            arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
            pos, q_xyzw, q_mj, dq_mj = _resample_to_50hz(arr, True)

        n_f = len(pos)
        q_il = q_mj[:, MUJOCO_TO_ISAACLAB]
        dq_il = dq_mj[:, MUJOCO_TO_ISAACLAB]
        Rmats = R.from_quat(q_xyzw).as_matrix().astype(np.float32)
        max_t = max(1, n_f - 46)
        ts = np.linspace(0, max_t - 1, L).astype(int)
        for pi, t in enumerate(ts):
            R_base = Rmats[t]
            enc_obs = np.zeros((1, 1762), dtype=np.float32)
            for k in range(10):
                fi = min(n_f - 1, t + k * 5)
                enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q_il[fi]
                enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq_il[fi]
                R_rel = _rot_z(float(yaw_rate) * (k * 0.10)) @ (R_base.T @ Rmats[fi])
                enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)
            Z_phase[ci, pi] = enc_sess.run(None, {enc_in: enc_obs})[0][0]

    # Physics-verify ALL 20 skills in mujoco_warp for 2.0 s!
    n_s = len(CLIPS)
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

    print("\n--- REALIZED MUJOCO_WARP PHYSICS (20-SKILL V8 PHASE BANK) ---", flush=True)
    ok_indices = []
    for i, name in enumerate(names):
        Rm = _quat_wxyz_to_rotmat(env.qpos_t[i : i + 1, 3:7])[0]
        yaw_deg = math.degrees(math.atan2(Rm[1, 0].item(), Rm[0, 0].item()))
        mz = min_z[i].item()
        status = "OK" if mz >= 0.36 else "FELL"
        if mz >= 0.36:
            ok_indices.append(i)
        print(
            f"  [{status:4s}] {name:14s} -> x={env.qpos_t[i,0].item():+.2f}m y={env.qpos_t[i,1].item():+.2f}m "
            f"yaw={yaw_deg:+6.1f}deg spd={max_spd[i].item():.2f}m/s z=[{mz:.2f},{max_z[i].item():.2f}]m",
            flush=True,
        )

    # Keep only 100% zero-fall skills!
    Z_ok = Z_phase[ok_indices]
    names_ok = [names[i] for i in ok_indices]
    np.savez(OUT_PATH, Z_phase=Z_ok, names=np.array(names_ok))
    print(f"\n[PhaseBank v8] Saved {len(names_ok)}/{n_s} ZERO-FALL skills -> {OUT_PATH}: {names_ok}", flush=True)


if __name__ == "__main__":
    main()
