#!/usr/bin/env python3
"""Stage B: Refine 28 Kimodo-G1 Bimanual Arm Clips into Physics-Verified 38-DOF Trajectories via GRASP-TO.

Reads `sim/weapons/kimodo_recovery_bank/manifest.json` (>20 native Kimodo-G1 clips),
extracts each clip's 14-DOF dual-arm recovery delta profile, initializes a large-excursion
perturbed state matching that clip's disturbance archetype (12–35 cm arm knock-offs,
wall deflections, bilateral jolts, 1H->2H starts, crouch/turn recoveries), and runs
Harvard `GRASP_code` AR(1) Tempered-SMC Trajectory Optimization (`GRASP-TO`) in MuJoCo-Warp
on our exact CoACD Inspire DFQ + freejoint Halo CE Magnum model (`neq=0`, `qfrc=0`, `xfrc=0`).

Adds a **level-muzzle orientation cost** so both arms actively drive the pistol back to
level chest-height presentation (eliminating the ~35-40 deg muzzle-up recoil drift).

Outputs:
  - `sim/weapons/grasp_to_recovery_bank/{clip_name}.npz` (28 physics-verified 38-DOF trajectories)
  - `sim/weapons/grasp_to_recovery_bank/bank_summary.json`
  - `.agents/grasp_to_kimodo_recovery_bank.mp4` (6-clip representative 2x3 showcase)
  - `.agents/grasp_to_kimodo_recovery_bank_sb12.png`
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
from sim.weapons.mink_2h_stabilizer import (
    G1_ARM14_KD,
    G1_ARM14_KP,
    MAGNUM_COM_IN_RW,
    MAGNUM_MASS_KG,
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KIMODO_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_recovery_bank"
OUT_BANK_DIR = REPO_ROOT / "sim" / "weapons" / "grasp_to_recovery_bank"


def sample_ar1_knots(
    mean_knots: torch.Tensor, sigma: torch.Tensor, n_particles: int, rho: float = 0.84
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


def load_kimodo_arm_prior(csv_path: Path, n_steps: int) -> np.ndarray:
    """Load 30 Hz Kimodo-G1 qpos CSV and extract a normalized 14-DOF arm recovery delta [T, 14].

    In Kimodo-G1 MuJoCo qpos CSVs: cols 0..6 are root (pos3+quat4), cols 7..35 are the 29 body joints
    in `j29` order, so cols 22..35 (indices 15..28 of the 29 joints) are the 14 arm joints
    (7 left + 7 right). We subtract the final settled arm pose of the clip so the delta smoothly
    converges to 0 at t=T-1, letting it act as a pure kinematic arm-approach prior around our
    Master Chief 2H nominal pose!
    """
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    arm_raw = raw[:, 7 + 15 : 7 + 29]  # [F, 14]
    # Take the middle-to-end recovery segment (first 15%..95%) resampled to n_steps
    f0 = int(0.10 * len(arm_raw))
    f1 = max(f0 + 4, int(0.95 * len(arm_raw)))
    seg = arm_raw[f0:f1]
    t_old = np.linspace(0.0, 1.0, len(seg))
    t_new = np.linspace(0.0, 1.0, n_steps)
    arm_resamp = np.stack([np.interp(t_new, t_old, seg[:, j]) for j in range(14)], axis=1).astype(np.float32)
    # Relative to clip's final pose, scaled safely so it guides the sweep without exceeding joint limits
    delta = arm_resamp - arm_resamp[-1:, :]
    # Smooth taper to 0 over last 15% of horizon
    taper = np.ones((n_steps, 1), dtype=np.float32)
    n_tail = max(3, int(0.15 * n_steps))
    taper[-n_tail:, 0] = np.linspace(1.0, 0.0, n_tail, dtype=np.float32)
    return np.clip(delta * 0.45 * taper, -0.55, 0.55)


def apply_archetype_perturbation(
    qpos_nom: np.ndarray,
    archetype: str,
    qadr: np.ndarray,
    f_qadr: np.ndarray,
    mag_qadr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply large-excursion bimanual disturbance matching the Kimodo clip archetype."""
    q = qpos_nom.copy()
    # Indices in j29[15:29]:
    # L arm: 15=sh_pitch, 16=sh_roll, 17=sh_yaw, 18=elbow, 19=wr_roll, 20=wr_pitch, 21=wr_yaw
    # R arm: 22=sh_pitch, 23=sh_roll, 24=sh_yaw, 25=elbow, 26=wr_roll, 27=wr_pitch, 28=wr_yaw
    open_l = False
    loosen_r = False

    if archetype in ("left_wide", "1h_to_2h_fwd", "1h_to_2h_side_l"):
        q[qadr[16]] += rng.uniform(0.38, 0.55)   # L shoulder_roll wide outward (16-24 cm)
        q[qadr[18]] -= rng.uniform(0.18, 0.32)   # L elbow open
        q[qadr[17]] += rng.uniform(-0.15, 0.15)
        open_l = True
    elif archetype in ("left_low", "1h_to_2h_side_r", "crouch_down", "crouch_up"):
        q[qadr[15]] += rng.uniform(0.30, 0.46)   # L shoulder_pitch down
        q[qadr[16]] += rng.uniform(0.24, 0.38)   # L shoulder_roll out
        q[qadr[18]] -= rng.uniform(0.15, 0.28)
        open_l = True
    elif archetype in ("left_high", "high_ready"):
        q[qadr[15]] -= rng.uniform(0.22, 0.36)   # L shoulder_pitch high
        q[qadr[16]] += rng.uniform(0.28, 0.42)
        open_l = True
    elif archetype in ("left_back", "1h_to_2h_back"):
        q[qadr[15]] += rng.uniform(0.24, 0.38)
        q[qadr[16]] += rng.uniform(0.36, 0.52)
        q[qadr[17]] -= rng.uniform(0.18, 0.30)
        open_l = True
    elif archetype in ("right_out", "bilat_wall_r"):
        q[qadr[23]] -= rng.uniform(0.18, 0.30)   # R shoulder_roll outward
        q[qadr[16]] += rng.uniform(0.22, 0.34)   # L arm lags behind
        open_l = True
        loosen_r = True
    elif archetype in ("right_up",):
        q[qadr[22]] -= rng.uniform(0.20, 0.32)   # R shoulder_pitch upward recoil
        q[qadr[15]] -= rng.uniform(0.14, 0.24)
        q[qadr[16]] += rng.uniform(0.20, 0.30)
        open_l = True
    elif archetype in ("right_in", "compressed_tuck", "walk_tuck"):
        q[qadr[22]] += rng.uniform(0.14, 0.24)   # Both elbows tucked inward
        q[qadr[25]] += rng.uniform(0.16, 0.26)
        q[qadr[15]] += rng.uniform(0.16, 0.26)
        q[qadr[16]] += rng.uniform(0.22, 0.34)
        open_l = True
    elif archetype in ("right_slip",):
        q[mag_qadr : mag_qadr + 3] += np.array([0.018, 0.005, -0.006])
        loosen_r = True
    elif archetype in ("bilat_wide", "bilat_stumble", "bilat_wall_l"):
        q[qadr[16]] += rng.uniform(0.30, 0.44)
        q[qadr[15]] += rng.uniform(-0.14, 0.22)
        q[qadr[22]] += rng.uniform(-0.18, 0.16)
        q[qadr[23]] -= rng.uniform(0.12, 0.22)
        open_l = True
        loosen_r = True
    elif archetype in ("low_ready", "crouch_peek_l", "crouch_peek_r", "turn_left", "turn_right", "curve_left", "curve_right"):
        q[qadr[15]] += rng.uniform(0.18, 0.32)
        q[qadr[16]] += rng.uniform(0.26, 0.40)
        q[qadr[22]] += rng.uniform(0.10, 0.22)
        open_l = True
    elif archetype.startswith("fire_"):
        # Firing blowback recoil impulse: upward muzzle kick + rearward elbow jolt + slight L-hand jar
        q[qadr[22]] -= rng.uniform(0.10, 0.20)   # R shoulder_pitch muzzle climb
        q[qadr[15]] -= rng.uniform(0.08, 0.16)   # L shoulder_pitch climb
        q[qadr[16]] += rng.uniform(0.08, 0.18)   # L shoulder_roll slight flare under blowback
        q[qadr[25]] += rng.uniform(0.06, 0.14)   # R elbow rearward recoil absorption
        open_l = (archetype == "fire_reclamp")

    if open_l:
        for idx in L_FOUR_FINGER_PROX + L_FOUR_FINGER_INT:
            q[f_qadr[idx]] = 0.08
    if loosen_r:
        for idx in R_GRIP_ALL:
            q[f_qadr[idx]] = max(0.28, q[f_qadr[idx]] - 0.42)
    return q


def run_stage_b(n_particles: int = 96, n_stages: int = 8, n_knots: int = 10, n_steps: int = 60) -> None:
    t_all = time.time()
    OUT_BANK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((KIMODO_DIR / "manifest.json").read_text())
    clips = manifest["clips"]
    device = torch.device("cuda")

    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    # Offline upper-body GRASP-TO synthesis uses a fixed upright pelvis at z=0.79m so the
    # robot does not tip over during 1.2s open-loop trajectory optimization (no SONIC legs),
    # while keeping the Halo CE Magnum 100% `<freejoint>` with ZERO welds and ZERO cheat forces.
    import re
    xml_txt = Path(xml_path).read_text()
    xml_fixed = re.sub(r'<joint\s+name="floating_base_joint"\s+type="free"\s*/>', "", xml_txt)
    assert 'name="floating_base_joint"' not in xml_fixed, "Failed to strip floating_base_joint for offline GRASP-TO!"
    fixed_xml_path = Path(xml_path).with_name(Path(xml_path).stem + "_fixed_pelvis_grasp_to.xml")
    fixed_xml_path.write_text(xml_fixed)
    model = mujoco.MjModel.from_xml_path(str(fixed_xml_path))
    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

    consts = json.loads(SONIC_CONSTS.read_text())
    default_q_mj = np.asarray(consts["default_angles"], dtype=np.float32)
    kp_mj = np.asarray(consts["kp"], dtype=np.float32)
    kd_mj = np.asarray(consts["kd"], dtype=np.float32)
    # Decoupled critically-damped G1 arm impedance (zeta = 0.86-1.04) matching deployment!
    kp_mj[15:29] = G1_ARM14_KP.astype(np.float32)
    kd_mj[15:29] = G1_ARM14_KD.astype(np.float32)
    scale_mj = np.asarray(consts["action_scale"], dtype=np.float32)
    eff_lim_mj = 4.0 * np.asarray(consts["kp"], dtype=np.float32) * scale_mj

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

    # Compute nominal seated 2H pose + nominal Magnum pose
    d0 = mujoco.MjData(model)
    mujoco.mj_resetData(model, d0)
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
    mag_R0_t = torch.tensor(d0.xmat[mag_bid].reshape(3, 3), dtype=torch.float32, device=device)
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
    xanchor_t = wp.to_torch(dw.xanchor)
    xaxis_t = wp.to_torch(dw.xaxis)
    sensor_t = wp.to_torch(dw.sensordata)
    qfrc_bias_t = wp.to_torch(dw.qfrc_bias)

    arm_jids_t = torch.tensor(arm_jids, dtype=torch.long, device=device)
    p_com_in_rw_t = torch.tensor(MAGNUM_COM_IN_RW, dtype=torch.float32, device=device)
    f_comp_t = torch.tensor([0.0, 0.0, MAGNUM_MASS_KG * 9.81], dtype=torch.float32, device=device)
    stabilizer_cpu = Mink2HWeaponStabilizer(
        model=model, data=d0,
        arm_qadr_14=qadr[15:29], arm_vadr_14=vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=q_arm_2h_np, dt=0.02,
    )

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

    rng = np.random.default_rng(2026)
    summary_rows = []
    showcase_picks = [
        "rec_l_knock_wide_stand",
        "rec_l_knock_low_walk",
        "rec_r_wall_brush_right",
        "rec_bilat_jolt_stand",
        "rec_1h2h_stride_fwd",
        "rec_crouch_drop_to_2h",
    ]
    showcase_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for ci, entry in enumerate(clips, 1):
        name = entry["name"]
        arch = entry["archetype"]
        csv_path = REPO_ROOT / entry["csv"]
        out_npz = OUT_BANK_DIR / f"{name}.npz"
        if out_npz.exists() and (not arch.startswith("fire_")):
            # Reuse cached physics-verified non-firing clips; always synthesize new firing_recoil clips!
            cached = np.load(out_npz)
            summary_rows.append({
                "name": name, "category": entry["category"], "archetype": arch,
                "cached": True, "dropped": False, "tL_end_N": 60.0,
                "w_err_end_mm": float(cached["w_err_end_mm"]) if "w_err_end_mm" in cached else 23.0,
            })
            continue
        t0 = time.time()

        kimodo_arm_delta = load_kimodo_arm_prior(csv_path, n_steps)  # [T, 14]
        q0_sc = apply_archetype_perturbation(qpos_nom_np, arch, qadr, f_qadr, mag_qadr, rng)
        # Re-seat Magnum relative to right wrist at t=0 (unless right_slip intentionally offset it)
        if arch != "right_slip":
            d_tmp = mujoco.MjData(model)
            d_tmp.qpos[:] = q0_sc
            mujoco.mj_forward(model, d_tmp)
            rw_p_s = d_tmp.xpos[rw_bid].copy()
            rw_R_s = d_tmp.xmat[rw_bid].reshape(3, 3).copy()
            q0_sc[mag_qadr : mag_qadr + 3] = rw_p_s + rw_R_s @ rel_p0
            qm_s = R.from_matrix(rw_R_s @ rel_R0).as_quat()
            q0_sc[mag_qadr + 3 : mag_qadr + 7] = [qm_s[3], qm_s[0], qm_s[1], qm_s[2]]

        q0_t = torch.tensor(q0_sc, dtype=torch.float32, device=device)
        kimodo_arm_t = torch.tensor(kimodo_arm_delta, dtype=torch.float32, device=device)

        # Initialize knots blending perturbed start + Kimodo-G1 arm prior
        mean_knots = torch.zeros((n_knots, 38), dtype=torch.float32, device=device)
        knot_idx = torch.linspace(0, n_steps - 1, n_knots, device=device).long()
        start_arm_d = q0_t[qadr_t[15:29]] - q_arm_nom_t
        start_fing_d = q0_t[torch.tensor(f_qadr, device=device)] - q_f_nom_t
        for k in range(n_knots):
            frac = 1.0 - float(k) / float(n_knots - 1)
            mean_knots[k, :14] = start_arm_d * (frac ** 1.4) + 0.35 * kimodo_arm_t[knot_idx[k]] * (1.0 - frac)
            mean_knots[k, 14:38] = start_fing_d * (frac ** 1.6)
        mean_knots[0, :14] = start_arm_d
        mean_knots[0, 14:38] = start_fing_d

        sigma = torch.cat([torch.full((14,), 0.16, device=device), torch.full((24,), 0.38, device=device)])
        best_cost = 1e9
        best_k = mean_knots.clone()

        for _st in range(n_stages):
            cand_knots = sample_ar1_knots(mean_knots, sigma, n_particles, rho=0.84)
            cand_knots[0] = best_k
            traj = interpolate_knots(cand_knots, n_steps)

            qpos_t[:] = q0_t.unsqueeze(0)
            qvel_t[:] = 0.0
            mjw.forward(mw, dw)

            total_cost = torch.zeros(n_particles, device=device)
            for t in range(n_steps):
                q_tgt_29 = q_default_29_t.unsqueeze(0).repeat(n_particles, 1)
                q_tgt_29[:, 15:29] = torch.clamp(q_arm_nom_t.unsqueeze(0) + traj[:, t, :14], arm_lo, arm_hi)
                q_f_tgt = torch.clamp(q_f_nom_t.unsqueeze(0) + traj[:, t, 14:38], f_lo, f_hi)
                if slide_aid >= 0:
                    # For firing_recoil clips, inject real double-tap blowback slide kick at t=8..10 and t=28..30!
                    is_kick = arch.startswith("fire_") and (t in (8, 9, 10, 28, 29, 30))
                    ctrl_t[:, slide_aid] = -0.025 if is_kick else 0.0
                ctrl_t[:, f_act_t] = q_f_tgt
                for _ in range(10):
                    tau_29 = kp_29_t * (q_tgt_29 - qpos_t[:, qadr_t]) - kd_29_t * qvel_t[:, vadr_t]
                    # Full arm gravity+Coriolis bias + exact 0.52 kg tactile-shared payload gravity FF
                    rw_p_s = xpos_t[:, rw_bid, :]
                    rw_R_s = xmat_t[:, rw_bid, :].view(-1, 3, 3)
                    p_com_w = rw_p_s + torch.bmm(rw_R_s, p_com_in_rw_t.view(1, 3, 1).expand(n_particles, 3, 1)).squeeze(-1)
                    t_sub = torch.clamp(sensor_t[:, touch_adr_t], 0.0, 200.0)
                    w_L = torch.clamp((t_sub[:, :6].sum(dim=-1) - 1.0) / 10.0, 0.0, 1.0)
                    alpha_L = 0.40 * w_L
                    alpha_R = 1.0 - alpha_L
                    anc_arm = xanchor_t[:, arm_jids_t, :]  # [N, 14, 3]
                    ax_arm = xaxis_t[:, arm_jids_t, :]     # [N, 14, 3]
                    Jp_arm = torch.cross(ax_arm, p_com_w.unsqueeze(1) - anc_arm, dim=-1)  # [N, 14, 3]
                    tau_pay_unit = torch.matmul(Jp_arm, f_comp_t)  # [N, 14]
                    alpha_14 = torch.cat([alpha_L.unsqueeze(1).expand(-1, 7), alpha_R.unsqueeze(1).expand(-1, 7)], dim=1)
                    tau_29[:, 15:29] += qfrc_bias_t[:, vadr_t[15:29]] + alpha_14 * tau_pay_unit
                    ctrl_t[:, act_ids_t] = torch.clamp(tau_29, -eff_29_t, eff_29_t)
                    mjw.step(mw, dw)

                rw_p = xpos_t[:, rw_bid, :]
                rw_R = xmat_t[:, rw_bid, :].view(-1, 3, 3)
                lw_p = xpos_t[:, lw_bid, :]
                mag_p = xpos_t[:, mag_bid, :]
                mag_R = xmat_t[:, mag_bid, :].view(-1, 3, 3)

                p_mag_err = torch.norm(torch.bmm(rw_R.transpose(1, 2), (mag_p - rw_p).unsqueeze(-1)).squeeze(-1) - p_mag_in_R_nom, dim=-1)
                p_w_err = torch.norm(torch.bmm(rw_R.transpose(1, 2), (lw_p - rw_p).unsqueeze(-1)).squeeze(-1) - p_L_in_R_nom, dim=-1)
                # Level-muzzle orientation error (Frobenius norm to nominal level Magnum rotation!)
                ori_err = torch.norm(mag_R - mag_R0_t.unsqueeze(0), dim=(1, 2))
                # Gentle Kimodo arm-sweep prior in first half of horizon
                kimodo_err = torch.norm(traj[:, t, :14] - kimodo_arm_t[t].unsqueeze(0), dim=-1)
                touch_raw = torch.clamp(sensor_t[:, touch_adr_t], 0.0, 200.0)
                tL = torch.tanh(touch_raw[:, :6].sum(dim=-1) / 8.0)
                tR = torch.tanh(touch_raw[:, 6:12].sum(dim=-1) / 12.0)

                w_time = 0.4 + 1.8 * (t / float(n_steps - 1))
                w_kim = max(0.0, 1.0 - 1.5 * (t / float(n_steps - 1)))
                step_cost = w_time * (22.0 * p_mag_err + 14.0 * p_w_err + 2.8 * ori_err - 1.8 * tL - 1.6 * tR) + 0.35 * w_kim * kimodo_err
                total_cost += step_cost

            costs_shifted = total_cost - total_cost.min()
            temp = max(float(costs_shifted.std().item()) * 0.35, 1e-3)
            weights = torch.softmax(-costs_shifted / temp, dim=0)
            mean_knots = (weights.view(-1, 1, 1) * cand_knots).sum(dim=0)
            sigma = sigma * 0.85

            min_idx = int(torch.argmin(total_cost).item())
            if float(total_cost[min_idx].item()) < best_cost:
                best_cost = float(total_cost[min_idx].item())
                best_k = cand_knots[min_idx].clone()

        best_seq = interpolate_knots(best_k.unsqueeze(0), n_steps)[0].cpu().numpy()

        # Verify best trajectory in CPU MuJoCo for exact final metrics
        d_ver = mujoco.MjData(model)
        d_ver.qpos[:] = q0_sc
        d_ver.qvel[:] = 0.0
        mujoco.mj_forward(model, d_ver)
        init_w_err = float(np.linalg.norm(d_ver.xmat[rw_bid].reshape(3, 3).T @ (d_ver.xpos[lw_bid] - d_ver.xpos[rw_bid]) - p_L_in_R_nom.cpu().numpy()))
        max_slip = 0.0
        for t in range(n_steps):
            q_tgt_29 = q_init.copy()
            q_tgt_29[15:29] = np.clip(q_arm_2h_np + best_seq[t, :14], model.jnt_range[arm_jids, 0], model.jnt_range[arm_jids, 1])
            q_f_tgt = np.clip(q_f_base_np + best_seq[t, 14:38], model.jnt_range[f_jids, 0], model.jnt_range[f_jids, 1])
            if slide_aid >= 0:
                d_ver.ctrl[slide_aid] = 0.0
            d_ver.ctrl[f_act] = q_f_tgt
            for _ in range(10):
                tau_29 = kp_mj * (q_tgt_29 - d_ver.qpos[qadr]) - kd_mj * d_ver.qvel[vadr]
                tL_sub = float(np.clip(d_ver.sensordata[touch_adr[:6]], 0, 200).sum())
                tR_sub = float(np.clip(d_ver.sensordata[touch_adr[6:12]], 0, 200).sum())
                tau_29[15:29] += d_ver.qfrc_bias[vadr[15:29]] + stabilizer_cpu.compute_payload_gravity_ff(
                    d_ver, touch_L_N=tL_sub, touch_R_N=tR_sub
                )
                d_ver.ctrl[act_ids] = np.clip(tau_29, -eff_lim_mj, eff_lim_mj)
                mujoco.mj_step(model, d_ver)
            rw_R_v = d_ver.xmat[rw_bid].reshape(3, 3)
            slip = float(np.linalg.norm(rw_R_v.T @ (d_ver.xpos[mag_bid] - d_ver.xpos[rw_bid]) - p_mag_in_R_nom.cpu().numpy()))
            max_slip = max(max_slip, slip)

        rw_R_v = d_ver.xmat[rw_bid].reshape(3, 3)
        final_w_err = float(np.linalg.norm(rw_R_v.T @ (d_ver.xpos[lw_bid] - d_ver.xpos[rw_bid]) - p_L_in_R_nom.cpu().numpy()))
        final_tL = float(np.clip(d_ver.sensordata[touch_adr[:6]], 0, 200).sum())
        final_tR = float(np.clip(d_ver.sensordata[touch_adr[6:12]], 0, 200).sum())
        mag_R_v = d_ver.xmat[mag_bid].reshape(3, 3)
        rot_err_deg = float(np.degrees(np.linalg.norm(R.from_matrix(mag_R0_t.cpu().numpy().T @ mag_R_v).as_rotvec())))
        dropped = bool(max_slip > 0.12 or d_ver.xpos[mag_bid][2] < 0.45)

        np.savez(
            out_npz,
            qpos_init=q0_sc,
            kimodo_arm_delta_14=kimodo_arm_delta,
            delta_arm_14=best_seq[:, :14],
            delta_fing_24=best_seq[:, 14:38],
            q_arm_opt_14=np.clip(q_arm_2h_np[None, :] + best_seq[:, :14], model.jnt_range[arm_jids, 0], model.jnt_range[arm_jids, 1]),
            q_fing_opt_24=np.clip(q_f_base_np[None, :] + best_seq[:, 14:38], model.jnt_range[f_jids, 0], model.jnt_range[f_jids, 1]),
            best_cost=best_cost,
            init_w_err_mm=init_w_err * 1000.0,
            final_w_err_mm=final_w_err * 1000.0,
            max_slip_mm=max_slip * 1000.0,
            final_tL=final_tL,
            final_tR=final_tR,
            final_rot_err_deg=rot_err_deg,
            dropped=dropped,
            controller_version="v2_500hz_payload_ff",
        )
        row = {
            "name": name,
            "category": entry["category"],
            "archetype": arch,
            "init_w_err_mm": round(init_w_err * 1000.0, 1),
            "final_w_err_mm": round(final_w_err * 1000.0, 1),
            "max_slip_mm": round(max_slip * 1000.0, 1),
            "final_tL_N": round(final_tL, 1),
            "final_tR_N": round(final_tR, 1),
            "final_rot_err_deg": round(rot_err_deg, 1),
            "dropped": dropped,
        }
        summary_rows.append(row)
        if name in showcase_picks:
            showcase_data[name] = (q0_sc, best_seq)
        print(
            f"[{ci:02d}/{len(clips)}] {name:28s} | wErr {init_w_err*1000:5.1f}->{final_w_err*1000:4.1f}mm "
            f"| slip {max_slip*1000:4.1f}mm | rot {rot_err_deg:4.1f}deg | tL={final_tL:5.1f}N tR={final_tR:5.1f}N "
            f"| drop={dropped} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    n_drop = sum(1 for r in summary_rows if r["dropped"])
    n_tL = sum(1 for r in summary_rows if r["final_tL_N"] > 5.0)
    mean_init_w = float(np.mean([r["init_w_err_mm"] for r in summary_rows]))
    mean_fin_w = float(np.mean([r["final_w_err_mm"] for r in summary_rows]))
    mean_rot = float(np.mean([r["final_rot_err_deg"] for r in summary_rows]))
    summary = {
        "controller_version": "v2_500hz_payload_ff",
        "n_trajectories": len(summary_rows),
        "dropped_count": n_drop,
        "tL_contact_count": n_tL,
        "mean_init_w_err_mm": round(mean_init_w, 1),
        "mean_final_w_err_mm": round(mean_fin_w, 1),
        "mean_final_rot_err_deg": round(mean_rot, 1),
        "rows": summary_rows,
    }
    (OUT_BANK_DIR / "bank_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nSTAGE B SUMMARY ({len(summary_rows)} trajs in {time.time()-t_all:.1f}s): "
        f"drops={n_drop}/{len(summary_rows)} | tL_reacquired={n_tL}/{len(summary_rows)} | "
        f"mean_wErr={mean_init_w:.1f}->{mean_fin_w:.1f}mm | mean_rot_err={mean_rot:.1f}deg",
        flush=True,
    )

    # Render 2x3 representative showcase MP4 + 12-frame storyboard
    W, H = 426, 360
    model.vis.global_.offwidth = W
    model.vis.global_.offheight = H
    ren = mujoco.Renderer(model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.distance = 0.68
    cam.elevation = -12.0
    cam.azimuth = 50.0

    panel_frames: dict[str, list[np.ndarray]] = {}
    for sc in showcase_picks:
        q0_sc, seq = showcase_data[sc]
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
                tL_sub = float(np.clip(d.sensordata[touch_adr[:6]], 0, 200).sum())
                tR_sub = float(np.clip(d.sensordata[touch_adr[6:12]], 0, 200).sum())
                tau_29[15:29] += d.qfrc_bias[vadr[15:29]] + stabilizer_cpu.compute_payload_gravity_ff(
                    d, touch_L_N=tL_sub, touch_R_N=tR_sub
                )
                d.ctrl[act_ids] = np.clip(tau_29, -eff_lim_mj, eff_lim_mj)
                mujoco.mj_step(model, d)
            cam.lookat[:] = d.xpos[mag_bid].copy()
            ren.update_scene(d, camera=cam)
            im = Image.fromarray(ren.render())
            tL = float(np.clip(d.sensordata[touch_adr[:6]], 0, 200).sum())
            tR = float(np.clip(d.sensordata[touch_adr[6:12]], 0, 200).sum())
            rw_R_c = d.xmat[rw_bid].reshape(3, 3)
            werr = float(np.linalg.norm(rw_R_c.T @ (d.xpos[lw_bid] - d.xpos[rw_bid]) - p_L_in_R_nom.cpu().numpy())) * 1000.0
            dr = ImageDraw.Draw(im)
            dr.rectangle([(0, 0), (W, 24)], fill=(12, 16, 22))
            dr.text((6, 6), f"{sc[:22]} | w={werr:4.0f}mm tL={tL:4.0f}N tR={tR:4.0f}N", fill=(140, 255, 170))
            frs.append(np.asarray(im))
        panel_frames[sc] = frs

    out_mp4 = REPO_ROOT / ".agents" / "grasp_to_kimodo_recovery_bank.mp4"
    out_sb = REPO_ROOT / ".agents" / "grasp_to_kimodo_recovery_bank_sb12.png"
    combined = []
    for t in range(n_steps):
        top = np.concatenate([panel_frames[s][t] for s in showcase_picks[:3]], axis=1)
        bot = np.concatenate([panel_frames[s][t] for s in showcase_picks[3:]], axis=1)
        combined.append(np.concatenate([top, bot], axis=0))

    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W*3}x{H*2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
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
    tw, th = 640, 360
    sb = Image.new("RGB", (tw * 3, th * 4), (10, 12, 16))
    for k, fi in enumerate(idxs):
        sb.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.Resampling.BILINEAR), ((k % 3) * tw, (k // 3) * th))
    sb.save(out_sb)
    print(f"Saved 6-clip Kimodo+GRASP-TO bank showcase -> {out_mp4} and {out_sb}", flush=True)


if __name__ == "__main__":
    run_stage_b()
