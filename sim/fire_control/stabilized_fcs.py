#!/usr/bin/env python3
"""High-rate Cascaded Fire-Control System (EKF + 200/500 Hz Gyro Stab + 1x-10x Optics + Coincidence Gate).

Designed to beat US Army M4 marksmanship standards (TC 3-22.9: 4 cm @ 25 m ≈ 5.5 MOA)
even while walking, sprinting, firing broadside, and crossing washboard bumps — using
ONLY ordinary joint actuator torques (zero qfrc_applied / xfrc_applied).

Architecture:
  1. TargetTrackEKF      6-state [px, py, pz, vx, vy, vz] EKF fusing zoomed gun-camera
                         optical bearing + laser rangefinder (`fc_laser_range`).
  2. BarrelStateEKF      200/500 Hz inertial filter on the rifle-mounted gyro & bore
                         attitude; outputs low-latency (bore_yaw, bore_pitch, wy, wz).
  3. VariableOptics      Continuous 1x-10x magnification (45 deg -> 4.5 deg FOV) on
                         `fc_gun_camera`, auto-zooming with range & stabilization lock.
  4. CascadedGyroStab    Outer optical/ballistic PID (50-200 Hz) -> Inner 200/500 Hz
                         2-axis inertial rate damper + wrist/shoulder/waist micro-gimbal.
  5. CoincidenceGate     Tank-style fire gate: releases shots only when BOTH angular
                         error AND barrel gyro rate are inside tight thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

DEFAULT_WEAPON_GAINS_YAML = Path(__file__).resolve().parent / "weapon_fcs_gains.yaml"


def load_weapon_fcs_gains(
    weapon_id: str | None,
    *,
    category: str | None = None,
    gains_yaml: Path = DEFAULT_WEAPON_GAINS_YAML,
) -> dict[str, float]:
    """Load empirically tuned (kp_inner, kd_inner, ki_outer) for a weapon from YAML."""
    defaults = {
        "kp_inner": 1.10,
        "kd_inner": 0.085,
        "ki_outer": 4.5,
        "w_waist_yaw": 0.85,
        "w_sh_pitch": 0.85,
        "w_wrist": 0.30,
        "alpha_rate": 0.50,
    }
    if not gains_yaml.exists():
        return defaults
    try:
        import yaml
        data = yaml.safe_load(gains_yaml.read_text()) or {}
    except Exception:
        return defaults
    weapons = data.get("weapons") if isinstance(data.get("weapons"), dict) else data
    wid_norm = weapon_id.removesuffix("_paintball") if weapon_id else None
    for cand in (weapon_id, wid_norm):
        if cand and cand in weapons and isinstance(weapons[cand], dict):
            entry = weapons[cand]
            return {k: float(entry.get(k, defaults[k])) for k in defaults}
    # Fallback: match any tuned weapon in the same category
    if category:
        for entry in weapons.values():
            if isinstance(entry, dict) and entry.get("category") == category:
                return {k: float(entry.get(k, defaults[k])) for k in defaults}
    return defaults


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# --------------------------------------------------------------------------------------------------
# 1. 6-State Constant-Velocity Target Track EKF (fuses Gun-Cam Bearing + Laser Rangefinder)
# --------------------------------------------------------------------------------------------------
class TargetTrackEKF:
    """6-state [x, y, z, vx, vy, vz] EKF for stationary & moving targets."""

    def __init__(self, *, q_accel: float = 2.2, r_pos: float = 0.015) -> None:
        self.q_accel = float(q_accel)
        self.r_pos = float(r_pos)
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 10.0
        self.initialized = False
        self.track_id: str | None = None

    def reset(self) -> None:
        self.initialized = False
        self.track_id = None
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * 10.0

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        self.x = F @ self.x
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.q_accel ** 2
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = 0.25 * dt4 * q
            Q[i, i + 3] = 0.5 * dt3 * q
            Q[i + 3, i] = 0.5 * dt3 * q
            Q[i + 3, i + 3] = dt2 * q
        self.P = F @ self.P @ F.T + Q

    def update_measurement(self, track_id: str, meas_pos_w: np.ndarray, *, sigma_m: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Update with 3D target position derived from (gun-cam bearing + laser range)."""
        z = np.asarray(meas_pos_w, dtype=np.float64)
        if (not self.initialized) or (track_id != self.track_id):
            self.track_id = track_id
            self.x[:3] = z
            self.x[3:] = 0.0
            self.P = np.diag([0.04, 0.04, 0.04, 1.5, 1.5, 0.5])
            self.initialized = True
            return self.x[:3].copy(), self.x[3:].copy()

        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        r = (self.r_pos if sigma_m is None else float(sigma_m)) ** 2
        R = np.eye(3, dtype=np.float64) * r
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x[:3].copy(), self.x[3:].copy()


# --------------------------------------------------------------------------------------------------
# 2. High-Rate Barrel Inertial State EKF (200-500 Hz rifle-mounted gyro + attitude)
# --------------------------------------------------------------------------------------------------
class BarrelStateEKF:
    """Filters barrel world orientation (yaw, pitch) & angular rates (wy, wz) at 200-500 Hz."""

    def __init__(self, *, alpha_rate: float = 0.45) -> None:
        self.alpha_rate = float(alpha_rate)
        self.yaw = 0.0
        self.pitch = 0.0
        self.yaw_rate = 0.0
        self.pitch_rate = 0.0
        self.rate_mag_deg_s = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.initialized = False
        self.yaw_rate = 0.0
        self.pitch_rate = 0.0
        self.rate_mag_deg_s = 0.0

    def update(self, bore_fwd_w: np.ndarray, rifle_omega_w: np.ndarray, dt: float) -> None:
        yaw_meas = math.atan2(float(bore_fwd_w[1]), float(bore_fwd_w[0]))
        pit_meas = math.atan2(float(bore_fwd_w[2]), max(math.hypot(float(bore_fwd_w[0]), float(bore_fwd_w[1])), 1e-6))

        # Project world angular velocity onto bore yaw (world +Z) and bore elevation rate
        # d(pitch)/dt from world omega: right_horiz = [-sin(yaw), cos(yaw), 0] -> dot(omega, -right_horiz)
        sy, cy = math.sin(yaw_meas), math.cos(yaw_meas)
        wz_meas = float(rifle_omega_w[2])
        # World pitch-up angular rate around horizontal right axis (unit vector [sy, -cy, 0])
        wpit_meas = float(rifle_omega_w[0] * sy - rifle_omega_w[1] * cy)

        if not self.initialized:
            self.yaw = yaw_meas
            self.pitch = pit_meas
            self.yaw_rate = wz_meas
            self.pitch_rate = wpit_meas
            self.initialized = True
        else:
            # Complementary prediction + measurement fusion
            yaw_pred = _wrap(self.yaw + self.yaw_rate * dt)
            pit_pred = self.pitch + self.pitch_rate * dt
            self.yaw = _wrap(yaw_pred + 0.65 * _wrap(yaw_meas - yaw_pred))
            self.pitch = pit_pred + 0.65 * (pit_meas - pit_pred)
            a = self.alpha_rate
            self.yaw_rate = (1.0 - a) * self.yaw_rate + a * wz_meas
            self.pitch_rate = (1.0 - a) * self.pitch_rate + a * wpit_meas

        self.rate_mag_deg_s = math.degrees(math.hypot(self.yaw_rate, self.pitch_rate))


# --------------------------------------------------------------------------------------------------
# 3. Variable 1x-10x Gun Optics Controller
# --------------------------------------------------------------------------------------------------
class VariableOptics:
    """Controls continuous 1x-10x magnification (45 deg -> 4.5 deg FOV) on `fc_gun_camera`."""

    def __init__(self, m: mujoco.MjModel, cam_name: str = "fc_gun_camera", *, base_fovy_deg: float = 45.0, max_zoom: float = 10.0) -> None:
        self.m = m
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.base_fovy_deg = float(base_fovy_deg)
        self.max_zoom = float(max_zoom)
        self.zoom = 1.0
        self.fovy_deg = self.base_fovy_deg

    @property
    def available(self) -> bool:
        return self.cam_id >= 0

    def update(self, range_m: float, bore_err_deg: float, dt: float) -> float:
        """Smoothly auto-zoom 1x-10x based on range and bore stabilization lock."""
        # Target zoom scales with range, but steps down if bore error is large so target never leaves FOV
        range_zoom = float(np.clip(range_m / 3.5, 1.5, self.max_zoom))
        if bore_err_deg > 4.0:
            lock_cap = 1.5
        elif bore_err_deg > 2.0:
            lock_cap = 3.0
        elif bore_err_deg > 0.9:
            lock_cap = 6.0
        else:
            lock_cap = self.max_zoom
        des_zoom = min(range_zoom, lock_cap)
        # Smooth zoom servo (~6x/s)
        alpha = min(1.0, 5.0 * dt)
        self.zoom = float(np.clip(self.zoom + alpha * (des_zoom - self.zoom), 1.0, self.max_zoom))
        self.fovy_deg = self.base_fovy_deg / self.zoom
        if self.cam_id >= 0:
            self.m.cam_fovy[self.cam_id] = self.fovy_deg
        return self.zoom

    def project_target_px(self, d: mujoco.MjData, p_w: np.ndarray, *, width: int = 640, height: int = 480) -> tuple[float, float] | None:
        """Project world point into zoomed gun camera -> (dx_right_px, dy_down_px) from reticle center."""
        if self.cam_id < 0:
            return None
        pos = d.cam_xpos[self.cam_id]
        R = d.cam_xmat[self.cam_id].reshape(3, 3)
        v = R.T @ (np.asarray(p_w) - pos)
        if v[2] >= -1e-6:
            return None
        f = 0.5 * height / math.tan(math.radians(self.fovy_deg) / 2.0)
        return float(f * v[0] / -v[2]), float(-f * v[1] / -v[2])


# --------------------------------------------------------------------------------------------------
# 4. Cascaded 200/500 Hz Stabilized FCS + Wrist/Shoulder Micro-Gimbal + Coincidence Gate
# --------------------------------------------------------------------------------------------------
@dataclass
class FCSDiagnostics:
    bore_err_deg: float = 99.0
    yaw_err_deg: float = 0.0
    pitch_err_deg: float = 0.0
    barrel_rate_deg_s: float = 0.0
    range_m: float = 0.0
    zoom_x: float = 1.0
    fovy_deg: float = 45.0
    fire_ready: bool = False
    fire_reason: str = "acquiring"


class HighRateStabilizedFCS:
    """Cascaded EKF + 200/500 Hz Inertial Gyro-Stabilized FCS with Wrist Micro-Gimbal."""

    # Indices inside the 17-DOF upper-body slice (`target_29[12:]`):
    #  0: waist_yaw, 1: waist_roll, 2: waist_pitch
    #  3: L_sh_pitch, 4: L_sh_roll, 5: L_sh_yaw, 6: L_elbow, 7..9: L_wrist(r,p,y)
    # 10: R_sh_pitch, 11: R_sh_roll, 12: R_sh_yaw, 13: R_elbow, 14: R_wrist_roll, 15: R_wrist_pitch, 16: R_wrist_yaw
    IDX_WAIST_YAW = 0
    IDX_WAIST_PITCH = 2
    IDX_L_SH_PITCH = 3
    IDX_R_SH_PITCH = 10
    IDX_R_SH_YAW = 12
    IDX_R_WRIST_ROLL = 14
    IDX_R_WRIST_PITCH = 15
    IDX_R_WRIST_YAW = 16

    def __init__(
        self,
        m: mujoco.MjModel,
        *,
        muzzle_vel: float = 884.0,
        yaw_trim_deg: float = 0.0,
        pitch_trim_deg: float = 0.0,
        aim_yaw_bias: float = -0.22,
        aim_pitch_bias: float = 0.0,
        kp_inner: float | None = None,
        kd_inner: float | None = None,
        ki_outer: float | None = None,
        w_waist_yaw: float | None = None,
        w_sh_pitch: float | None = None,
        w_wrist: float | None = None,
        alpha_rate: float | None = None,
        weapon_id: str | None = None,
        weapon_category: str | None = None,
        max_aim_yaw_rad: float = 0.80,
        max_aim_pitch_rad: float = 0.65,
    ) -> None:
        self.m = m
        self.muzzle_vel = float(muzzle_vel)
        self.yaw_trim_rad = math.radians(yaw_trim_deg)
        self.pitch_trim_rad = math.radians(pitch_trim_deg)
        self.aim_yaw_bias = float(aim_yaw_bias)
        self.aim_pitch_bias = float(aim_pitch_bias)
        self.max_aim_yaw_rad = float(max_aim_yaw_rad)
        self.max_aim_pitch_rad = float(max_aim_pitch_rad)
        tuned = load_weapon_fcs_gains(weapon_id, category=weapon_category) if weapon_id is not None else {
            "kp_inner": 1.10, "kd_inner": 0.085, "ki_outer": 4.5,
            "w_waist_yaw": 0.85, "w_sh_pitch": 0.85, "w_wrist": 0.30, "alpha_rate": 0.50,
        }
        self.kp_inner = float(tuned["kp_inner"] if kp_inner is None else kp_inner)
        self.kd_inner = float(tuned["kd_inner"] if kd_inner is None else kd_inner)
        self.ki_outer = float(tuned["ki_outer"] if ki_outer is None else ki_outer)
        self.w_waist_yaw = float(tuned["w_waist_yaw"] if w_waist_yaw is None else w_waist_yaw)
        self.w_sh_pitch = float(tuned["w_sh_pitch"] if w_sh_pitch is None else w_sh_pitch)
        self.w_wrist = float(tuned["w_wrist"] if w_wrist is None else w_wrist)
        self.alpha_rate = float(tuned["alpha_rate"] if alpha_rate is None else alpha_rate)

        self.rifle_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        self.muzzle_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "rifle_muzzle_site")
        self.pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        self.target_ekf = TargetTrackEKF(q_accel=2.5, r_pos=0.015)
        self.barrel_ekf = BarrelStateEKF(alpha_rate=self.alpha_rate)
        self.optics = VariableOptics(m, cam_name="fc_gun_camera", base_fovy_deg=45.0, max_zoom=10.0)

        # Outer-loop PID state
        self.int_yaw = 0.0
        self.int_pitch = 0.0
        self.des_yaw_w = 0.0
        self.des_pitch_w = 0.0
        self.cur_aim_yaw = 0.0
        self.cur_aim_pitch = 0.0
        self.diag = FCSDiagnostics()

        # 200/500 Hz micro-gimbal trim (added directly to router._target_29[12:] every physics step!)
        self.upper_delta_17 = np.zeros(17, dtype=np.float64)
        self._last_tgt_name: str | None = None

    def reset_for_target(self, tgt_name: str) -> None:
        if tgt_name != self._last_tgt_name:
            self._last_tgt_name = tgt_name
            self.target_ekf.reset()
            self.int_yaw = 0.0
            self.int_pitch = 0.0
            self.upper_delta_17[:] = 0.0

    def _read_rifle_kinematics(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (muzzle_pos_w, bore_fwd_w, rifle_omega_w, muzzle_vel_w)."""
        R = d.xmat[self.rifle_body_id].reshape(3, 3)
        fwd = R[:, 0].copy()
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        pos = d.site_xpos[self.muzzle_site_id].copy() if self.muzzle_site_id >= 0 else (d.xpos[self.rifle_body_id] + 0.5 * fwd)
        # 6D spatial velocity of rifle body in world-aligned frame: [ang_vel(3), lin_vel(3)]
        cvel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, self.rifle_body_id, cvel, 0)
        return pos, fwd, cvel[:3].copy(), cvel[3:].copy()

    def step_high_rate(
        self,
        d: mujoco.MjData,
        tgt_name: str,
        tgt_meas_pos_w: np.ndarray,
        dt: float,
        *,
        fire_tol_deg: float = 0.35,
        max_barrel_rate_deg_s: float = 28.0,
        one_handed_parkour: bool = False,
        right_hand_push: bool = False,
        flip_active: bool = False,
    ) -> tuple[float, float, np.ndarray, FCSDiagnostics]:
        """Run ONE 200/500 Hz cascaded stabilization + EKF + optics tick.

        Returns:
          (aim_yaw_cmd, aim_pitch_cmd, upper_delta_17, diagnostics)
        """
        self.reset_for_target(tgt_name)

        # 1. EKF predictions & updates
        self.target_ekf.predict(dt)
        p_tgt, v_tgt = self.target_ekf.update_measurement(tgt_name, tgt_meas_pos_w)

        m_pos, bore_fwd, omega_w, m_vel = self._read_rifle_kinematics(d)
        self.barrel_ekf.update(bore_fwd, omega_w, dt)

        R_pel = d.xmat[self.pelvis_id].reshape(3, 3)
        pel_yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))

        # 2. Ballistic lead (target velocity - muzzle velocity) + gravity drop
        rel = p_tgt - m_pos
        rng = float(np.linalg.norm(rel))
        tof = rng / max(self.muzzle_vel, 50.0)
        aim_pt = p_tgt + (v_tgt - m_vel) * tof
        aim_pt[2] += 0.5 * 9.81 * tof * tof
        v_aim = aim_pt - m_pos
        horiz = math.hypot(float(v_aim[0]), float(v_aim[1]))

        self.des_yaw_w = math.atan2(float(v_aim[1]), float(v_aim[0]))
        self.des_pitch_w = math.atan2(float(v_aim[2]), max(horiz, 0.5))

        # 3. Bore angular errors in world frame (+trim)
        err_yaw = _wrap(self.des_yaw_w - self.barrel_ekf.yaw) + self.yaw_trim_rad
        err_pitch = (self.des_pitch_w - self.barrel_ekf.pitch) + self.pitch_trim_rad  # + = need barrel UP
        bore_err_deg = math.degrees(math.hypot(err_yaw, err_pitch))

        # 4. Variable 1x-10x gun optics zoom
        zoom = self.optics.update(rng, bore_err_deg, dt)

        # 5. Outer PID -> coarse waist + shoulder target
        self.int_yaw = float(np.clip(self.int_yaw + self.ki_outer * err_yaw * dt, -0.50, 0.50))
        self.int_pitch = float(np.clip(self.int_pitch - self.ki_outer * err_pitch * dt, -0.55, 0.55))

        yaw_ff = _wrap(self.des_yaw_w - pel_yaw) + self.aim_yaw_bias
        pitch_ff = self.aim_pitch_bias - self.des_pitch_w
        self.cur_aim_yaw = float(np.clip(yaw_ff + 0.40 * err_yaw + self.int_yaw, -self.max_aim_yaw_rad, self.max_aim_yaw_rad))
        self.cur_aim_pitch = float(np.clip(pitch_ff - 0.40 * err_pitch + self.int_pitch, -self.max_aim_pitch_rad, self.max_aim_pitch_rad))

        # 6. Inner 200/500 Hz Inertial Gyro-Stabilized Gimbal (moves waist + both shoulders rigidly so it
        #    never fights the left-hand handguard weld, plus gentle wrist micro-trim inside weld compliance!)
        u_pit = float(np.clip(-self.kp_inner * err_pitch + self.kd_inner * self.barrel_ekf.pitch_rate, -0.32, 0.32))
        u_yaw = float(np.clip(self.kp_inner * err_yaw - (self.kd_inner * 0.94) * self.barrel_ekf.yaw_rate, -0.30, 0.30))

        self.upper_delta_17[:] = 0.0
        if one_handed_parkour:
            # Contact-aware right-arm residual FCS: leaves all 7 left-arm DOFs 100% free for parkour vaults/balance;
            # yields smoothly during a right-hand forearm/palm wall push or 360-deg flip, snaps back in 0.15 s!
            w_cur = float(getattr(self, "_parkour_fcs_w", 1.0))
            if right_hand_push or flip_active:
                w_cur = max(0.0, w_cur - dt / 0.06)
            else:
                w_cur = min(1.0, w_cur + dt / 0.15)
            self._parkour_fcs_w = w_cur
            self.upper_delta_17[self.IDX_WAIST_YAW] = w_cur * (0.35 * self.w_waist_yaw * u_yaw)
            self.upper_delta_17[self.IDX_R_SH_YAW] = w_cur * (0.45 * u_yaw)
            self.upper_delta_17[self.IDX_R_WRIST_YAW] = w_cur * float(np.clip(self.w_wrist * 1.25 * u_yaw, -0.18, 0.18))
            self.upper_delta_17[self.IDX_R_SH_PITCH] = w_cur * (self.w_sh_pitch * u_pit)
            self.upper_delta_17[self.IDX_R_WRIST_PITCH] = w_cur * float(np.clip(self.w_wrist * 1.25 * u_pit, -0.18, 0.18))
            if right_hand_push:
                # Rotate right wrist outboard ~26 deg so ulnar heel/forearm pushes off wall with muzzle clear
                self.upper_delta_17[self.IDX_R_WRIST_ROLL] = 0.45 * (1.0 - w_cur)
        else:
            self.upper_delta_17[self.IDX_WAIST_YAW] = self.w_waist_yaw * u_yaw
            self.upper_delta_17[self.IDX_R_SH_YAW] = 0.25 * u_yaw
            self.upper_delta_17[self.IDX_R_WRIST_YAW] = float(np.clip(self.w_wrist * u_yaw, -0.12, 0.12))

            self.upper_delta_17[self.IDX_WAIST_PITCH] = 0.35 * u_pit
            self.upper_delta_17[self.IDX_L_SH_PITCH] = self.w_sh_pitch * u_pit
            self.upper_delta_17[self.IDX_R_SH_PITCH] = self.w_sh_pitch * u_pit
            self.upper_delta_17[self.IDX_R_WRIST_PITCH] = float(np.clip(self.w_wrist * u_pit, -0.12, 0.12))

        # 7. Tank-style Coincidence Fire Gate (tight angular error AND low barrel angular velocity!)
        rate = self.barrel_ekf.rate_mag_deg_s
        if bore_err_deg > fire_tol_deg:
            fire_ready, reason = False, f"err {bore_err_deg:.2f} > {fire_tol_deg:.2f} deg"
        elif rate > max_barrel_rate_deg_s:
            fire_ready, reason = False, f"rate {rate:.1f} > {max_barrel_rate_deg_s:.0f} deg/s"
        else:
            fire_ready, reason = True, "COINCIDENCE LOCK"

        self.diag = FCSDiagnostics(
            bore_err_deg=bore_err_deg,
            yaw_err_deg=math.degrees(err_yaw),
            pitch_err_deg=math.degrees(err_pitch),
            barrel_rate_deg_s=rate,
            range_m=rng,
            zoom_x=zoom,
            fovy_deg=self.optics.fovy_deg,
            fire_ready=fire_ready,
            fire_reason=reason,
        )
        return self.cur_aim_yaw, self.cur_aim_pitch, self.upper_delta_17, self.diag

    def step_teleop_direction(
        self,
        d: mujoco.MjData,
        des_yaw_w: float,
        des_pitch_w: float,
        dt: float,
        *,
        smooth_tau: float = 0.015,
    ) -> tuple[np.ndarray, FCSDiagnostics]:
        """Direct direction-hold stabilization for interactive teleop (no TargetTrackEKF velocity spikes)."""
        _, bore_fwd, omega_w, _ = self._read_rifle_kinematics(d)
        self.barrel_ekf.update(bore_fwd, omega_w, dt)

        err_yaw = _wrap(float(des_yaw_w) - self.barrel_ekf.yaw) + self.yaw_trim_rad
        err_pitch = (float(des_pitch_w) - self.barrel_ekf.pitch) + self.pitch_trim_rad
        bore_err_deg = math.degrees(math.hypot(err_yaw, err_pitch))

        # Scale gains gently for lower-rate (200 Hz, dt=0.005) GEAR-SONIC teleop vs 500 Hz (dt=0.002)
        rate_scale = float(np.clip(0.002 / max(dt, 1e-4), 0.45, 1.0))
        kp = self.kp_inner * rate_scale
        kd = self.kd_inner * (0.75 + 0.25 * rate_scale)

        u_pit = float(np.clip(-kp * err_pitch + kd * self.barrel_ekf.pitch_rate, -0.28, 0.28))
        u_yaw = float(np.clip(kp * err_yaw - (kd * 0.94) * self.barrel_ekf.yaw_rate, -0.26, 0.26))

        raw_delta = np.zeros(17, dtype=np.float64)
        raw_delta[self.IDX_WAIST_YAW] = self.w_waist_yaw * u_yaw
        raw_delta[self.IDX_R_SH_YAW] = 0.25 * u_yaw
        raw_delta[self.IDX_R_WRIST_YAW] = float(np.clip(self.w_wrist * u_yaw, -0.10, 0.10))

        raw_delta[self.IDX_WAIST_PITCH] = 0.35 * u_pit
        raw_delta[self.IDX_L_SH_PITCH] = self.w_sh_pitch * u_pit
        raw_delta[self.IDX_R_SH_PITCH] = self.w_sh_pitch * u_pit
        raw_delta[self.IDX_R_WRIST_PITCH] = float(np.clip(self.w_wrist * u_pit, -0.10, 0.10))

        # First-order low-pass filter on delta_17 to suppress any high-frequency handguard-weld chatter
        alpha = float(np.clip(dt / max(smooth_tau + dt, 1e-5), 0.05, 1.0))
        self.upper_delta_17 = (1.0 - alpha) * self.upper_delta_17 + alpha * raw_delta

        self.diag = FCSDiagnostics(
            bore_err_deg=bore_err_deg,
            yaw_err_deg=math.degrees(err_yaw),
            pitch_err_deg=math.degrees(err_pitch),
            barrel_rate_deg_s=self.barrel_ekf.rate_mag_deg_s,
            range_m=0.0,
            zoom_x=1.0,
            fovy_deg=self.optics.fovy_deg,
            fire_ready=(bore_err_deg <= 0.5),
            fire_reason="TELEOP LOCK" if bore_err_deg <= 0.5 else "tracking",
        )
        return self.upper_delta_17, self.diag
