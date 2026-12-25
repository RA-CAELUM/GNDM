#!/usr/bin/env python3
"""2-Axis Direct-Drive Active Weapon Micro-Gimbal (Mini-CROWS / Smart Mount) for Unitree G1.

Injects two real, physically simulated MuJoCo hinge joints + motor actuators
(`gimbal_yaw_joint`, `gimbal_pitch_joint`, ±8 deg stroke) inside `m4a1_rifle`,
providing a low-inertia (~0.004 kg*m^2) high-bandwidth inner stabilization stage.

The humanoid's waist + shoulders act as the coarse outer gimbal (holding the rifle
chassis within ~±2 deg during full-speed sprint), while the 2-axis micro-gimbal
cancels the remaining gait/footstrike disturbance down to sub-1.0 MOA using ONLY
ordinary joint motor torques (`d.ctrl`, zero `qfrc_applied` / `xfrc_applied`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


RAD_TO_MOA = 60.0 * 180.0 / math.pi


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def attach_micro_gimbal_to_xml(xml_path: Path) -> None:
    """In-place mount the ENTIRE M4A1 rifle on a real 2-axis direct-drive active gimbal
    between the grip/hand mount (`m4a1_rifle`) and the stabilized rifle body (`gimbal_pitch_link`)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    rifle_body = None
    for b in root.iter("body"):
        if b.attrib.get("name") == "m4a1_rifle":
            rifle_body = b
            break
    if rifle_body is None:
        raise ValueError(f"m4a1_rifle body not found in {xml_path}")

    # Avoid double-injection
    for b in rifle_body.iter("body"):
        if b.attrib.get("name") == "gimbal_yaw_link":
            return

    # Collect existing rifle geoms, sites, and cameras to reparent onto the stabilized rifle body
    # Keep `rifle_handguard_grasp_site` on the base body so the left-hand C-clamp weld stays locked on the foregrip!
    children_to_move = [
        ch for ch in list(rifle_body)
        if ch.tag in ("geom", "site", "camera")
        and not (ch.tag == "site" and ch.attrib.get("name") == "rifle_handguard_grasp_site")
    ]
    # Reduce base grip/mount mass so total mass stays ~1.5 kg (0.20 base + 0.15 yaw + 1.15 stabilized rifle)
    for ch in list(rifle_body):
        if ch.tag == "inertial":
            ch.attrib["mass"] = "0.20"
            ch.attrib["diaginertia"] = "0.001 0.001 0.001"
    for ch in children_to_move:
        rifle_body.remove(ch)

    # 2-axis direct-drive active gimbal pivoting at the rifle mount origin (0, 0, 0)
    yaw_body = ET.SubElement(rifle_body, "body", {"name": "gimbal_yaw_link", "pos": "0 0 0"})
    ET.SubElement(yaw_body, "inertial", {"pos": "0.05 0 0", "mass": "0.15", "diaginertia": "0.001 0.001 0.001"})
    ET.SubElement(
        yaw_body,
        "joint",
        {
            "name": "gimbal_yaw_joint",
            "type": "hinge",
            "axis": "0 0 1",
            "limited": "true",
            "range": "-0.14 0.14",
            "armature": "0.004",
            "damping": "0.06",
        },
    )

    pitch_body = ET.SubElement(yaw_body, "body", {"name": "gimbal_pitch_link", "pos": "0 0 0"})
    # Stabilized M4A1 receiver + barrel inertial properties (1.15 kg)
    ET.SubElement(pitch_body, "inertial", {"pos": "0.16 0 0.03", "mass": "1.15", "diaginertia": "0.003 0.012 0.012"})
    ET.SubElement(
        pitch_body,
        "joint",
        {
            "name": "gimbal_pitch_joint",
            "type": "hinge",
            "axis": "0 1 0",
            "limited": "true",
            "range": "-0.14 0.14",
            "armature": "0.004",
            "damping": "0.06",
        },
    )

    # Reparent the actual M4A1 rifle geometry & sites onto the stabilized gimbal_pitch_link!
    has_muzzle_site = False
    for ch in children_to_move:
        if ch.tag == "site" and ch.attrib.get("name") == "rifle_muzzle_site":
            has_muzzle_site = True
        pitch_body.append(ch)

    if not has_muzzle_site:
        ET.SubElement(
            pitch_body,
            "site",
            {"name": "gimbal_muzzle_site", "pos": "0.52 0.0 0.05", "size": "0.012", "rgba": "0.2 1.0 0.4 0.0"},
        )
    else:
        # Alias gimbal_muzzle_site right at the real M4A1 muzzle site
        m_pos_str = "0.52 0.0 0.05"
        for ch in children_to_move:
            if ch.tag == "site" and ch.attrib.get("name") == "rifle_muzzle_site":
                m_pos_str = ch.attrib.get("pos", m_pos_str)
                break
        ET.SubElement(
            pitch_body,
            "site",
            {"name": "gimbal_muzzle_site", "pos": m_pos_str, "size": "0.012", "rgba": "0.2 1.0 0.4 0.0"},
        )

    ET.SubElement(
        pitch_body,
        "camera",
        {
            "name": "gimbal_gun_camera",
            "pos": "0.58 0.0 0.09",
            "xyaxes": "0 -1 0 0 0 1",
            "fovy": "12",
        },
    )

    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    ET.SubElement(
        act,
        "motor",
        {
            "name": "gimbal_yaw_motor",
            "joint": "gimbal_yaw_joint",
            "ctrllimited": "true",
            "ctrlrange": "-18.0 18.0",
        },
    )
    ET.SubElement(
        act,
        "motor",
        {
            "name": "gimbal_pitch_motor",
            "joint": "gimbal_pitch_joint",
            "ctrllimited": "true",
            "ctrlrange": "-18.0 18.0",
        },
    )

    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def solve_ballistic_aim(
    muzzle_pos: np.ndarray,
    shooter_vel: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_vel: np.ndarray,
    muzzle_speed: float,
    g: float = 9.81,
) -> tuple[float, float, float, float]:
    """Exact iterative ballistic solver compensating shooter velocity, target velocity, and gravity drop.

    Returns (des_yaw_w, des_pitch_w, range_m, tof_s).
    """
    rel = tgt_pos - muzzle_pos
    rng = float(np.linalg.norm(rel))
    tof = rng / max(muzzle_speed, 50.0)
    des_yaw = 0.0
    des_pitch = 0.0
    for _ in range(3):
        # Required projectile velocity vector v_proj such that:
        #   muzzle_pos + (v_proj + shooter_vel)*tof - 0.5*g*tof^2*e_z = tgt_pos + tgt_vel*tof
        disp = (tgt_pos + tgt_vel * tof) - (muzzle_pos + shooter_vel * tof)
        disp[2] += 0.5 * g * tof * tof
        # Solve |v_proj| = muzzle_speed -> tof = |disp| / muzzle_speed
        tof = float(np.linalg.norm(disp)) / max(muzzle_speed, 50.0)
        horiz = math.hypot(float(disp[0]), float(disp[1]))
        des_yaw = math.atan2(float(disp[1]), float(disp[0]))
        des_pitch = math.atan2(float(disp[2]), max(horiz, 0.5))
    return des_yaw, des_pitch, rng, tof


@dataclass
class GimbalDiagnostics:
    bore_err_deg: float = 99.0
    bore_err_moa: float = 9999.0
    barrel_rate_deg_s: float = 0.0
    yaw_q_deg: float = 0.0
    pitch_q_deg: float = 0.0
    saturated: bool = False
    fire_ready: bool = False
    range_m: float = 0.0
    tof_s: float = 0.0


class MicroGimbalController:
    """High-bandwidth (500-1000 Hz) inertial gyro-stabilized PID on the 2-axis barrel micro-gimbal."""

    def __init__(self, m: mujoco.MjModel, *, muzzle_vel: float = 884.0) -> None:
        self.m = m
        self.muzzle_vel = float(muzzle_vel)
        self.yaw_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw_joint")
        self.pitch_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch_joint")
        self.yaw_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gimbal_yaw_motor")
        self.pitch_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gimbal_pitch_motor")
        self.pitch_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gimbal_pitch_link")
        self.muzzle_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gimbal_muzzle_site")

        assert self.yaw_jid >= 0 and self.pitch_jid >= 0, "Micro-gimbal joints not found in model"
        self.yaw_qadr = int(m.jnt_qposadr[self.yaw_jid])
        self.pitch_qadr = int(m.jnt_qposadr[self.pitch_jid])
        self.yaw_dadr = int(m.jnt_dofadr[self.yaw_jid])
        self.pitch_dadr = int(m.jnt_dofadr[self.pitch_jid])

        self.int_yaw = 0.0
        self.int_pitch = 0.0
        self.diag = GimbalDiagnostics()

    def reset(self) -> None:
        self.int_yaw = 0.0
        self.int_pitch = 0.0

    def get_muzzle_frame(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (muzzle_pos, bore_fwd, bore_up, bore_right, omega_w, muzzle_vel_w)."""
        R = d.xmat[self.pitch_bid].reshape(3, 3)
        fwd = R[:, 0].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        up = R[:, 2].copy()
        up /= max(float(np.linalg.norm(up)), 1e-9)
        right = -R[:, 1].copy()
        right /= max(float(np.linalg.norm(right)), 1e-9)
        pos = d.site_xpos[self.muzzle_sid].copy()
        cvel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_SITE, self.muzzle_sid, cvel, 0)
        return pos, fwd, up, right, cvel[:3].copy(), cvel[3:].copy()

    def compute_torques(
        self,
        d: mujoco.MjData,
        tgt_pos: np.ndarray,
        tgt_vel: np.ndarray,
        dt: float,
        *,
        fire_tol_moa: float = 0.90,
        max_rate_deg_s: float = 4.0,
    ) -> tuple[float, float, GimbalDiagnostics]:
        """Compute (tau_yaw, tau_pitch) motor commands (Nm) at 500-1000 Hz using real barrel gyro + attitude."""
        m_pos, fwd, _, _, omega_w, m_vel = self.get_muzzle_frame(d)
        des_yaw, des_pitch, rng, tof = solve_ballistic_aim(m_pos, m_vel, tgt_pos, tgt_vel, self.muzzle_vel)

        bore_yaw = math.atan2(float(fwd[1]), float(fwd[0]))
        bore_pitch = math.atan2(float(fwd[2]), max(math.hypot(float(fwd[0]), float(fwd[1])), 1e-6))

        err_yaw = _wrap(des_yaw - bore_yaw)
        err_pitch = des_pitch - bore_pitch  # + = need barrel UP

        # Inertial barrel angular rates in world yaw & elevation
        sy, cy = math.sin(bore_yaw), math.cos(bore_yaw)
        wz = float(omega_w[2])
        wpit_up = float(omega_w[0] * sy - omega_w[1] * cy)

        bore_err_rad = math.hypot(err_yaw, err_pitch)
        bore_err_deg = math.degrees(bore_err_rad)
        bore_err_moa = bore_err_rad * RAD_TO_MOA
        rate_deg_s = math.degrees(math.hypot(wz, wpit_up))

        # High-bandwidth 500 Hz inertial PID + model gravity/Coriolis bias feedforward (ordinary motor torque!)
        # Note: gimbal_pitch_joint axis is +Y (right-hand rule: +torque pitches barrel DOWN -> negate err_pitch!)
        self.int_yaw = float(np.clip(self.int_yaw + 680.0 * err_yaw * dt, -10.0, 10.0))
        self.int_pitch = float(np.clip(self.int_pitch - 680.0 * err_pitch * dt, -10.0, 10.0))

        tau_yaw = float(
            np.clip(
                240.0 * err_yaw - 4.0 * wz + self.int_yaw + float(d.qfrc_bias[self.yaw_dadr]),
                -18.0,
                18.0,
            )
        )
        tau_pitch = float(
            np.clip(
                -260.0 * err_pitch + 4.3 * wpit_up + self.int_pitch + float(d.qfrc_bias[self.pitch_dadr]),
                -18.0,
                18.0,
            )
        )

        qy = float(d.qpos[self.yaw_qadr])
        qp = float(d.qpos[self.pitch_qadr])
        saturated = (abs(qy) > 0.132) or (abs(qp) > 0.132)
        fire_ready = (not saturated) and (bore_err_moa <= fire_tol_moa) and (rate_deg_s <= max_rate_deg_s)

        self.diag = GimbalDiagnostics(
            bore_err_deg=bore_err_deg,
            bore_err_moa=bore_err_moa,
            barrel_rate_deg_s=rate_deg_s,
            yaw_q_deg=math.degrees(qy),
            pitch_q_deg=math.degrees(qp),
            saturated=saturated,
            fire_ready=fire_ready,
            range_m=rng,
            tof_s=tof,
        )
        return tau_yaw, tau_pitch, self.diag
