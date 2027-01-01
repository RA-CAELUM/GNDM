#!/usr/bin/env python3
"""Omnidirectional (vx, vy, wz) + Crouch + Peek-Lean Whole-Body Controller for 31-DOF Unitree G1+.

Combines:
  - Lower Body (12 Leg DOFs): Trained omnidirectional `gndm_mw_apex_v7/policy.onnx`
    (decoupled `(vx, vy, wz)` strafe/backpedal/sprint + continuous `stance_height` + `lean_cmd`!)
  - Upper Body (3 Waist + 14 Arm DOFs): Rigid-torso `waist_yaw` aiming + `Mink2HWeaponStabilizer`
    (analytical 0.52 kg Magnum payload gravity FF + RelativeFrameTask 2H trigger-guard lock)
  - Active Head (2-DOF G1+ Neck Gimbal): `neck_pitch_joint` + `neck_yaw_joint` visual servo
  - Hands (24-DOF CoACD Inspire DFQ): Closed-loop 2H Magnum grasp + hinged trigger pull

Multi-robot ready (`prefix=""` for BLUE-1, `prefix="red_"` for RED-1). ZERO welds (`neq == 0`),
ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
"""

from __future__ import annotations

import math
from pathlib import Path
import mujoco
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R
import yaml

from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OMNI_ONNX = REPO_ROOT / "policies" / "checkpoints" / "gndm_mw_apex_v7" / "policy.onnx"

# Gait frequencies matching `policies/stair_policy_router.py` (0=walk, 1=run, 2=tactical)
GAIT_FREQ_HZ = (1.8, 2.7, 1.5)


class OmnidirectionalG1PlusController:
    """50 Hz omnidirectional `(vx, vy, wz)` leg policy + 2-DOF G1+ neck + 24-DOF Inspire hands."""

    def __init__(
        self,
        model: mujoco.MjModel,
        onnx_path: Path = DEFAULT_OMNI_ONNX,
        prefix: str = "",
    ) -> None:
        self.model = model
        self.prefix = prefix
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map

        self.j29 = [j.strip() for j in meta["joint_names"].split(",")]
        self.default_q_mj = np.array([float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32)
        self.kp_mj = np.array([float(x) for x in meta["joint_stiffness"].split(",")], dtype=np.float32)
        self.kd_mj = np.array([float(x) for x in meta["joint_damping"].split(",")], dtype=np.float32)
        self.action_scale = float(meta.get("action_scale", "0.25"))
        self.default_upper_17 = self.default_q_mj[12:29].copy()

        self.qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in self.j29])
        self.vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in self.j29])
        self.act_ids = np.array([
            next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}"))
            for j in self.j29
        ])
        self.eff_lim_mj = np.array([
            max(abs(float(model.actuator_ctrlrange[a, 0])), abs(float(model.actuator_ctrlrange[a, 1])))
            if model.actuator_ctrllimited[a] else 120.0
            for a in self.act_ids
        ], dtype=np.float32)

        # Official Unitree G1 motor armature
        A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
        g1_arm = np.array([
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_22, A7520_22, A7520_14, A7520_22, A5020, A5020,
            A7520_14, A5020, A5020,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
            A5020, A5020, A5020, A5020, A5020, A4010, A4010,
        ], dtype=np.float64)
        model.dof_armature[self.vadr] = np.maximum(model.dof_armature[self.vadr], g1_arm)

        # Master Chief 2H nominal arm pose
        pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        self.q_arm_2h = self.default_q_mj[15:29].copy()
        for idx, jn in enumerate(self.j29[15:29]):
            if jn in pose_2h:
                self.q_arm_2h[idx] = float(pose_2h[jn])

        # Pelvis root joint & body
        self.pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis")
        p_jid = int(model.body_jntadr[self.pelvis_bid])
        self.root_qadr = int(model.jnt_qposadr[p_jid])
        self.root_vadr = int(model.jnt_dofadr[p_jid])

        # 2-DOF G1+ Neck
        neck_jns = [f"{prefix}neck_pitch_joint", f"{prefix}neck_yaw_joint"]
        self.n_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_vadr = np.array([int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in neck_jns])
        self.n_act = np.array([
            next(k for k in range(model.nu) if model.actuator_trnid[k, 0] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j))
            for j in neck_jns
        ])
        self.n_lim = np.array([float(model.actuator_ctrlrange[a, 1]) for a in self.n_act], dtype=np.float32)

        # 24-DOF Inspire hands
        self.f_qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")]) for j in ALL_24_FINGER_JOINTS])
        self.f_act = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}act_{j}") for j in ALL_24_FINGER_JOINTS])

        self.reset()

    def reset(self) -> None:
        self.last_act_12 = np.zeros(12, dtype=np.float32)
        self.gait_phase = 0.0

    def compute_targets_50hz(
        self,
        data: mujoco.MjData,
        vx_cmd: float,
        vy_cmd: float,
        wz_cmd: float,
        q_arm_14: np.ndarray,
        waist_yaw: float = 0.0,
        stance_height: float = 0.74,
        lean_cmd: float = 0.0,
        aim_pitch: float = 0.0,
        jump_cmd: bool = False,
    ) -> np.ndarray:
        """Compute 29-DOF joint position targets from omnidirectional `(vx, vy, wz)` + upper-body aim."""
        q_29 = data.qpos[self.qadr].astype(np.float32)
        dq_29 = data.qvel[self.vadr].astype(np.float32)

        R_b = data.xmat[self.pelvis_bid].reshape(3, 3).astype(np.float32)
        v0 = self.root_vadr
        lin_vel_b = (R_b.T @ data.qvel[v0 : v0 + 3].astype(np.float32)).astype(np.float32)
        ang_vel_b = data.qvel[v0 + 3 : v0 + 6].astype(np.float32)
        proj_grav = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)

        # Select gait mode: 1=run when fast, 2=tactical when upright aiming, 0=walk
        spd = math.hypot(vx_cmd, vy_cmd)
        if spd > 0.95 and stance_height > 0.68:
            g = 1
        elif stance_height > 0.70 and spd <= 0.85:
            g = 2
        else:
            g = 0
        self.gait_phase = (self.gait_phase + 0.02 * GAIT_FREQ_HZ[g]) % 1.0
        oh = np.zeros(3, dtype=np.float32)
        oh[g] = 1.0
        gait_clock = np.array([oh[0], oh[1], oh[2], math.sin(2.0 * math.pi * self.gait_phase), math.cos(2.0 * math.pi * self.gait_phase)], dtype=np.float32)

        # Flat-ground height scan (187 dims, height_scan_offset=0.0, scale=0.2 per soldier_2026-12-22e.yaml!)
        pel_z = float(data.qpos[self.root_qadr + 2])
        hscan = np.full(187, pel_z * 0.2, dtype=np.float32)

        # Upper-body desired 17 DOFs (3 waist + 14 arms)
        waist_3 = np.array([float(np.clip(waist_yaw, -0.45, 0.45)), 0.0, 0.0], dtype=np.float32)
        upper_17 = np.concatenate([waist_3, q_arm_14.astype(np.float32)])
        crouch_scale = float(np.clip((stance_height - 0.44) / 0.28, 0.55, 1.0))

        obs = np.concatenate([
            lin_vel_b,                                                        # 3
            ang_vel_b,                                                        # 3
            proj_grav,                                                        # 3
            q_29 - self.default_q_mj,                                         # 29
            dq_29,                                                            # 29
            self.last_act_12,                                                 # 12
            np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float32),             # 3
            hscan,                                                            # 187
            np.array([stance_height], dtype=np.float32),                      # 1
            np.array([aim_pitch, waist_yaw, 1.0], dtype=np.float32),          # 3
            upper_17 - self.default_upper_17,                                 # 17
            np.array([lean_cmd * crouch_scale], dtype=np.float32),            # 1
            np.array([1.0 if jump_cmd else 0.0], dtype=np.float32),           # 1
            gait_clock,                                                       # 5
        ], axis=0)[None, :].astype(np.float32)  # [1, 297]

        act_12 = np.clip(self.sess.run(None, {self.in_name: obs})[0][0], -10.0, 10.0).astype(np.float32)
        self.last_act_12 = act_12.copy()

        q_tgt_29 = self.default_q_mj.copy()
        q_tgt_29[:12] = self.default_q_mj[:12] + act_12 * self.action_scale
        q_tgt_29[12:29] = upper_17
        return q_tgt_29


def run_zero_shot_g1_plus_smoke_test() -> None:
    """Test `gndm_mw_apex_v7` zero-shot on 31-DOF G1+ (2-DOF neck + Inspire hands + freejoint Magnum)."""
    from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
    from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES

    xml_path, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

    ctrl = OmnidirectionalG1PlusController(model)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ np.array([0.1406, 0.0300, -0.0125])
    qm0 = R.from_matrix(rw_R0 @ R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)

    stab = Mink2HWeaponStabilizer(model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], rw_bid, lw_bid, ctrl.q_arm_2h, dt=0.02)

    phases = [
        ("SETTLE",           0,  30, (0.0,  0.00, 0.0, 0.74, 0.0)),
        ("STRAFE_LEFT",     30, 130, (0.0,  0.50, 0.0, 0.74, 0.0)),
        ("STRAFE_R_CROUCH", 130, 230, (0.0, -0.50, 0.0, 0.60, 0.0)),
        ("BACKPEDAL_PEEK",  230, 330, (-0.55, 0.0, 0.0, 0.72, 0.60)),
        ("SPRINT_FWD",      330, 430, (1.15,  0.0, 0.0, 0.74, 0.0)),
    ]
    min_pz = 9.9
    tL_hist = []
    for pname, s0, s1, (vx, vy, wz, sh, lean) in phases:
        p_start = data.qpos[0:2].copy()
        for step in range(s0, s1):
            tL = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            tL_hist.append(tL)
            if step == 10:
                stab.rezero_level_frame(data)
            q_aim = ctrl.q_arm_2h.copy() if step < 10 else stab.compute_stabilized_arm_targets(data, desired_pitch_rad=-0.42, touch_L_N=tL)
            q_tgt = ctrl.compute_targets_50hz(data, vx, vy, wz, q_aim, stance_height=sh, lean_cmd=lean)
            neck_tgt = np.array([0.05 * math.sin(step * 0.1), 0.35 * math.sin(step * 0.08)], dtype=np.float32)
            for _ in range(10):
                q_cur = data.qpos[ctrl.qadr].astype(np.float32)
                dq_cur = data.qvel[ctrl.vadr].astype(np.float32)
                tau = ctrl.kp_mj * (q_tgt - q_cur) - ctrl.kd_mj * dq_cur
                tL_sub = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
                tR_sub = float(np.clip(data.sensordata[touch_adr[6:12]], 0.0, 200.0).sum())
                tau[15:29] = stab.compute_arm_torques_500hz(data, q_tgt[15:29], touch_L_N=tL_sub, touch_R_N=tR_sub)
                data.ctrl[ctrl.act_ids] = np.clip(tau, -ctrl.eff_lim_mj, ctrl.eff_lim_mj)
                q_n = data.qpos[ctrl.n_qadr].astype(np.float32)
                dq_n = data.qvel[ctrl.n_vadr].astype(np.float32)
                data.ctrl[ctrl.n_act] = np.clip(12.0 * (neck_tgt - q_n) - 1.2 * dq_n, -ctrl.n_lim, ctrl.n_lim)
                data.ctrl[ctrl.f_act] = q_f_base
                mujoco.mj_step(model, data)
            min_pz = min(min_pz, float(data.qpos[2]))
        dp = data.qpos[0:2] - p_start
        print(f"PHASE {pname:16s} | dx={dp[0]:+.2f}m dy={dp[1]:+.2f}m | pz={data.qpos[2]:.2f}m (min={min_pz:.2f}m) | tL={tL_hist[-1]:.0f}N", flush=True)
    print(f"SUMMARY: FALL={min_pz < 0.35} | min_pz={min_pz:.2f}m | mean_tL={np.mean(tL_hist):.1f}N | min_tL={np.min(tL_hist):.1f}N")


if __name__ == "__main__":
    run_zero_shot_g1_plus_smoke_test()
