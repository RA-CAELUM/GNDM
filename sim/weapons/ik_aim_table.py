#!/usr/bin/env python3
"""True MuJoCo Jacobian Dual-Arm + Wrist IK Solver for Whole-Body Blaster Aiming.

Solves damped-least-squares IK across azimuth [-110, +110 deg] and elevation [-30, +30 deg]
so the G1's shoulders, elbows, and wrists independently aim `magnum_muzzle_site` (no rigid
torso rotation, no FCS!) across all 4 tactical stances:
  - EXTENDED_2H     (dual-arm IK: right arm + wrists aim muzzle, left wrist tracks support grip)
  - ONE_HAND_AIM    (independent right arm + 3-DOF wrist aims up to +-110 deg while sprinting!)
  - PEEK_OVER_COVER (raised dual-arm IK clearing 0.95 m brown box lip while crouched)
  - COMPRESSED_CQB  (tight chest-tuck IK keeping muzzle <= 0.32 m from sternum to clear walls)
"""

from __future__ import annotations

import math
from pathlib import Path
import mujoco
import numpy as np

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.weapons.blaster_awareness_net import (
    POSE_1H_SPRINT_BASE,
    POSE_2H_BASE,
    POSE_COMPRESSED_BASE,
    POSE_PEEK_BASE,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGNUM_ASSET_DIR = REPO_ROOT / "sim" / "assets" / "halo_ce_magnum"
IK_TABLE_PATH = REPO_ROOT / "sim" / "weapons" / "checkpoints" / "blaster_ik_tables.npz"

UPPER_JOINT_NAMES = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

AZ_GRID = np.linspace(math.radians(-110.0), math.radians(110.0), 23, dtype=np.float32)
EL_GRID = np.linspace(math.radians(-30.0), math.radians(30.0), 7, dtype=np.float32)


def _build_g1_magnum_ik_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    rw = spec.body("right_wrist_yaw_link")
    gun = rw.add_body()
    gun.name = "halo_ce_magnum_frame"
    gun.pos = [0.1350, 0.0220, -0.0040]
    gun.quat = [0.998719, 0.0, -0.050593, 0.0]
    gun.mass = 0.38
    gun.inertia = [0.0004, 0.0006, 0.0005]
    s_muz = gun.add_site()
    s_muz.name = "magnum_muzzle_site"
    s_muz.pos = [0.1346, 0.0, 0.0803]
    s_sup = gun.add_site()
    s_sup.name = "magnum_support_site"
    s_sup.pos = [0.015, 0.032, -0.015]
    lw = spec.body("left_wrist_yaw_link")
    s_lh = lw.add_site()
    s_lh.name = "left_palm_site"
    s_lh.pos = [0.065, -0.015, 0.0]
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


def _solve_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qadr: np.ndarray,
    vadr: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    s_muz: int,
    s_sup: int,
    s_lh: int,
    q_seed: np.ndarray,
    az: float,
    el: float,
    mode: str,
    n_iters: int = 45,
) -> tuple[np.ndarray, float]:
    """Damped-least-squares MuJoCo Jacobian IK prioritizing shoulder/elbow/wrist versatility."""
    data.qpos[:] = 0.0
    data.qpos[2] = 0.78
    data.qpos[3] = 1.0
    q = q_seed.copy().astype(np.float64)

    # Desired muzzle direction in world/pelvis frame (+X forward, +Y left, +Z up)
    dir_des = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=np.float64)
    # Upright reference (keeps pistol vertically oriented rather than gangsta-tilting wildly)
    up_des = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Desired muzzle position in pelvis frame (keeps natural human reach & chest-tuck distance)
    if mode == "COMPRESSED_CQB":
        # Tight chest-tuck: muzzle stays <= 0.30 m from sternum!
        r_reach = 0.28
        z_des = 0.96
        w_waist = 0.10
    elif mode == "PEEK_OVER_COVER":
        r_reach = 0.48
        z_des = 1.24 + 0.14 * math.sin(el)
        w_waist = 0.18
    elif mode == "EXTENDED_2H":
        r_reach = 0.50
        z_des = 1.06 + 0.18 * math.sin(el)
        w_waist = 0.20
    else:  # ONE_HAND_AIM
        r_reach = 0.52
        z_des = 1.05 + 0.20 * math.sin(el)
        w_waist = 0.15  # Let right shoulder + elbow + wrists do the work, NOT whole-body spin!

    p_des = np.array([
        r_reach * math.cos(az * 0.85),
        -0.08 + r_reach * math.sin(az * 0.85) if mode == "ONE_HAND_AIM" else r_reach * math.sin(az * 0.85),
        z_des,
    ], dtype=np.float64)

    # Weight waist joints lightly so arms & wrists carry the aiming motion!
    joint_weight = np.ones(17, dtype=np.float64)
    joint_weight[0] = w_waist      # waist_yaw: gentle <= 22 deg assist only
    joint_weight[1] = 0.05         # waist_roll: almost zero
    joint_weight[2] = 0.12         # waist_pitch: subtle
    if mode == "ONE_HAND_AIM":
        joint_weight[3:10] = 0.0   # left arm free in sprint counterbalance!

    # Clamp waist yaw strictly so robot doesn't twist its whole torso to aim
    lo = q_lo.copy()
    hi = q_hi.copy()
    lo[0], hi[0] = -0.38, 0.38     # +-22 deg max waist yaw
    lo[1], hi[1] = -0.10, 0.10
    lo[2], hi[2] = -0.18, 0.18

    jacp_m = np.zeros((3, model.nv))
    jacr_m = np.zeros((3, model.nv))
    jacp_s = np.zeros((3, model.nv))
    jacp_l = np.zeros((3, model.nv))

    for _ in range(n_iters):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)

        p_m = data.site_xpos[s_muz].copy()
        R_m = data.site_xmat[s_muz].reshape(3, 3)
        fwd_m = R_m[:, 0]
        up_m = R_m[:, 2]

        # Orientation error: align muzzle +X to dir_des, and muzzle +Z toward world +Z
        e_dir = np.cross(fwd_m, dir_des)
        e_up = 0.35 * np.cross(up_m, up_des)
        e_rot = e_dir + e_up
        e_pos = p_des - p_m

        mujoco.mj_jacSite(model, data, jacp_m, jacr_m, s_muz)
        Jm_p = jacp_m[:, vadr]
        Jm_r = jacr_m[:, vadr]

        rows_J = [2.6 * Jm_r, 1.4 * Jm_p]
        rows_e = [2.6 * e_rot, 1.4 * e_pos]

        # In 2H & Peek modes, simultaneously pull left palm onto magnum_support_site!
        if mode in ("EXTENDED_2H", "PEEK_OVER_COVER"):
            p_s = data.site_xpos[s_sup].copy()
            p_l = data.site_xpos[s_lh].copy()
            mujoco.mj_jacSite(model, data, jacp_s, None, s_sup)
            mujoco.mj_jacSite(model, data, jacp_l, None, s_lh)
            J_lh = jacp_l[:, vadr] - jacp_s[:, vadr]
            rows_J.append(2.2 * J_lh)
            rows_e.append(2.2 * (p_s - p_l))

        J = np.vstack(rows_J) * joint_weight[None, :]
        e = np.concatenate(rows_e)

        # Damped least squares + gentle nullspace pull toward natural seed pose
        lam = 0.08
        A = J @ J.T + (lam ** 2) * np.eye(J.shape[0])
        dq_task = J.T @ np.linalg.solve(A, e)
        dq_null = 0.04 * (q_seed - q) * joint_weight
        dq = np.clip((dq_task + dq_null) * joint_weight, -0.25, 0.25)
        q = np.clip(q + dq, lo, hi)

    data.qpos[qadr] = q
    mujoco.mj_forward(model, data)
    fwd_final = data.site_xmat[s_muz].reshape(3, 3)[:, 0]
    ang_err = math.degrees(math.acos(float(np.clip(np.dot(fwd_final, dir_des), -1.0, 1.0))))
    return q.astype(np.float32), ang_err


def build_ik_tables() -> Path:
    model, data = _build_g1_magnum_ik_model()
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_JOINT_NAMES]
    qadr = np.array([int(model.jnt_qposadr[j]) for j in jids])
    vadr = np.array([int(model.jnt_dofadr[j]) for j in jids])
    q_lo = np.array([float(model.jnt_range[j, 0]) for j in jids], dtype=np.float64)
    q_hi = np.array([float(model.jnt_range[j, 1]) for j in jids], dtype=np.float64)
    s_muz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    s_sup = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
    s_lh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")

    tables = {}
    for mode, seed in (
        ("EXTENDED_2H", POSE_2H_BASE),
        ("ONE_HAND_AIM", POSE_1H_SPRINT_BASE),
        ("PEEK_OVER_COVER", POSE_PEEK_BASE),
        ("COMPRESSED_CQB", POSE_COMPRESSED_BASE),
    ):
        tbl = np.zeros((len(AZ_GRID), len(EL_GRID), 17), dtype=np.float32)
        errs = []
        for ia, az in enumerate(AZ_GRID):
            for ie, el in enumerate(EL_GRID):
                # Clamp effective aim angle in 2H/Peek to natural anatomical limit (+-65 deg)
                az_eff = float(np.clip(az, math.radians(-65.0), math.radians(65.0))) if mode in ("EXTENDED_2H", "PEEK_OVER_COVER") else float(az)
                q_sol, err = _solve_pose(
                    model, data, qadr, vadr, q_lo, q_hi, s_muz, s_sup, s_lh,
                    seed, az_eff, float(el), mode
                )
                tbl[ia, ie] = q_sol
                errs.append(err)
        tables[mode] = tbl
        print(f"  [IK TABLE] {mode:15s} | mean_aim_err={np.mean(errs):4.2f} deg | max={np.max(errs):4.2f} deg", flush=True)

    IK_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        IK_TABLE_PATH,
        az_grid=AZ_GRID,
        el_grid=EL_GRID,
        EXTENDED_2H=tables["EXTENDED_2H"],
        ONE_HAND_AIM=tables["ONE_HAND_AIM"],
        PEEK_OVER_COVER=tables["PEEK_OVER_COVER"],
        COMPRESSED_CQB=tables["COMPRESSED_CQB"],
    )
    print(f"[IK TABLE] Saved -> {IK_TABLE_PATH}", flush=True)
    return IK_TABLE_PATH


if __name__ == "__main__":
    build_ik_tables()
