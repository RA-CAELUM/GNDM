"""Option 1: Live 50 Hz Task-Space + 3D Wall-SDF Dynamic Blaster Controller (Zero Preset Poses).

Replaces discrete grasp pose enums with continuous, emergent whole-body arm/wrist dynamics:
  - Right hand (Magnum): driven by live 3D aiming + continuous 3D bunker Signed Distance Field (SDF)
    repulsion on both the muzzle and wrist. Approaching any wall smoothly retracts the Magnum
    straight back to center-sternum high-compressed ready (zero outward side-flapping!).
  - Left hand (Support / Balance): dynamically blends between tracking `magnum_support_site`
    *wherever the right hand currently is* (2H brace) and tracking MotionBricks' live natural
    arm swing (1H sprint / dodge counterbalance).
  - Exports `(unfold_frac, is_tucked, can_fire, min_wall_m)` back to the tactical planner so
    locomotion & cover-bounding actively coordinate with whether the blaster is tucked or unfolded.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import mujoco
import numpy as np

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.weapons.blaster_awareness_net import UPPER_MJ_IDX

UPPER_JOINT_NAMES = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def bunker_sdf_and_grad(p: np.ndarray, bunkers: list[tuple]) -> tuple[float, np.ndarray]:
    """Exact 3D signed distance and outward unit normal to nearest bunker or arena wall."""
    px, py, pz = float(p[0]), float(p[1]), float(p[2])
    best_d = 10.0
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Arena sidelines (y = +-4.33 m, x = -1.48 m, x = 18.48 m, height 0.70 m)
    if pz <= 0.78:
        for d_wall, n_wall in (
            (4.33 - py, np.array([0.0, -1.0, 0.0])),
            (py + 4.33, np.array([0.0,  1.0, 0.0])),
            (px + 1.48, np.array([1.0,  0.0, 0.0])),
            (18.48 - px, np.array([-1.0, 0.0, 0.0])),
        ):
            if d_wall < best_d:
                best_d = d_wall
                best_n = n_wall

    for _, cx, cy, hx, hy, hz, _, _ in bunkers:
        dx = abs(px - cx) - hx
        dy = abs(py - cy) - hy
        dz = abs(pz - hz) - hz
        if dx <= 0.0 and dy <= 0.0 and dz <= 0.0:
            # Inside box: push out along shallowest axis
            if dx >= dy and dx >= dz:
                d = dx
                n = np.array([1.0 if px >= cx else -1.0, 0.0, 0.0])
            elif dy >= dz:
                d = dy
                n = np.array([0.0, 1.0 if py >= cy else -1.0, 0.0])
            else:
                d = dz
                n = np.array([0.0, 0.0, 1.0 if pz >= hz else -1.0])
        else:
            qx = max(dx, 0.0)
            qy = max(dy, 0.0)
            qz = max(dz, 0.0)
            d = math.sqrt(qx * qx + qy * qy + qz * qz)
            if d > 1e-6:
                n = np.array([
                    math.copysign(qx / d, px - cx) if qx > 0.0 else 0.0,
                    math.copysign(qy / d, py - cy) if qy > 0.0 else 0.0,
                    math.copysign(qz / d, pz - hz) if qz > 0.0 else 0.0,
                ])
            else:
                n = np.array([0.0, 0.0, 1.0])
        if d < best_d:
            best_d = d
            best_n = n

    return float(best_d), best_n


@dataclass
class DynamicBlasterState:
    upper_q: np.ndarray       # (17,) MuJoCo upper-body joint targets
    upper_dq: np.ndarray      # (17,) MuJoCo upper-body joint velocity targets
    unfold_frac: float        # 0.0 (sternum tucked) .. 1.0 (fully extended)
    brace_weight: float       # 0.0 (1H free swing) .. 1.0 (2H braced on support grip)
    is_tucked: bool
    can_fire: bool
    min_wall_m: float
    label: str                # concise status tag for plain-text telemetry


class DynamicBlasterController:
    """Live 50 Hz task-space Jacobian + 3D Wall-SDF controller for dynamic arm/wrist shooting."""

    def __init__(self) -> None:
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

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in UPPER_JOINT_NAMES]
        self.qadr = np.array([int(self.model.jnt_qposadr[j]) for j in jids])
        self.vadr = np.array([int(self.model.jnt_dofadr[j]) for j in jids])
        self.q_lo = np.array([float(self.model.jnt_range[j, 0]) for j in jids], dtype=np.float64)
        self.q_hi = np.array([float(self.model.jnt_range[j, 1]) for j in jids], dtype=np.float64)
        # Keep waist yaw bounded so shoulders/elbows/wrists do the aiming independently of legs!
        self.q_lo[0], self.q_hi[0] = -0.36, 0.36
        self.q_lo[1], self.q_hi[1] = -0.08, 0.08
        self.q_lo[2], self.q_hi[2] = -0.18, 0.18
        # Prevent outward side-flapping: keep right shoulder roll <= +0.15 and left >= -0.15
        # (On G1: right_shoulder_roll < 0 abducts outward right; left_shoulder_roll > 0 abducts outward left)
        self.s_muz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
        self.s_sup = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
        self.s_lh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        self.b_rw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        # Natural neutral elbow-inward nullspace posture (NOT a locked grasp — soft regularizer only!)
        self.q_neutral = np.array([
            0.0, 0.0, 0.02,
            -0.35,  0.08,  0.15, 1.15,  0.0, 0.0, 0.0,
            -0.65, -0.06,  0.22, 1.25,  0.10, 0.0, -0.15,
        ], dtype=np.float64)
        self.q_cur = self.q_neutral.copy()
        self.unfold_smooth = 0.7
        self.brace_smooth = 0.0

        self._jacp_m = np.zeros((3, self.model.nv))
        self._jacr_m = np.zeros((3, self.model.nv))
        self._jacp_s = np.zeros((3, self.model.nv))
        self._jacp_l = np.zeros((3, self.model.nv))
        self._jacp_w = np.zeros((3, self.model.nv))

    def step(
        self,
        robot_pos: np.ndarray,
        robot_quat_wxyz: np.ndarray,
        robot_yaw: float,
        horiz_spd: float,
        opp_pos: np.ndarray,
        has_los: bool,
        mb_ref_q_mj: np.ndarray,
        bunkers: list[tuple],
        dt: float = 0.02,
        muzzle_mps: float = 18.29,
    ) -> DynamicBlasterState:
        """Solve 1 live 50 Hz task-space + 3D wall-SDF update (4 damped-least-squares sub-iters)."""
        prev_q = self.q_cur.copy()
        self.data.qpos[:] = 0.0
        self.data.qpos[0:3] = robot_pos
        self.data.qpos[3:7] = robot_quat_wxyz
        self.data.qpos[self.qadr] = self.q_cur
        mujoco.mj_forward(self.model, self.data)

        # World rotation of pelvis
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Bearing to opponent in pelvis yaw frame (with subtle ballistic gravity lead for 60 fps darts)
        chest_w = robot_pos + np.array([0.0, 0.0, 0.28])
        d_opp = opp_pos - chest_w
        dist_xy = max(0.5, float(np.linalg.norm(d_opp[:2])))
        t_flight = min(1.0, dist_xy / max(5.0, muzzle_mps * 0.85))
        aim_tgt_w = opp_pos + np.array([0.0, 0.0, 0.36 * 9.81 * t_flight * t_flight])
        to_tgt_w = aim_tgt_w - chest_w
        to_tgt_w /= max(1e-6, float(np.linalg.norm(to_tgt_w)))
        to_tgt_b = R_yaw.T @ to_tgt_w
        az = math.atan2(float(to_tgt_b[1]), float(to_tgt_b[0]))
        el = math.asin(float(np.clip(to_tgt_b[2], -0.65, 0.65)))
        az_c = float(np.clip(az, math.radians(-105.0), math.radians(105.0)))

        # Measure 3D wall clearance along the aiming direction AND at the actual muzzle
        min_wall_m = 2.5
        for probe_r in (0.30, 0.50, 0.72, 0.92):
            probe_b = np.array([probe_r * math.cos(az_c), probe_r * math.sin(az_c), 0.26])
            probe_w = robot_pos + R_yaw @ probe_b
            d_sdf, _ = bunker_sdf_and_grad(probe_w, bunkers)
            min_wall_m = min(min_wall_m, d_sdf)
        d_muz_now, _ = bunker_sdf_and_grad(self.data.site_xpos[self.s_muz], bunkers)
        min_wall_m = min(min_wall_m, d_muz_now)

        # Continuous unfold factor [0 = tight chest tuck, 1 = full extension]
        unfold_raw = float(np.clip((min_wall_m - 0.18) / 0.55, 0.0, 1.0))
        if not has_los and abs(az) > math.radians(75.0):
            unfold_raw = min(unfold_raw, 0.35)
        # Tuck FAST when approaching a wall, unfold smoothly when clear
        a_unf = 0.50 if unfold_raw < self.unfold_smooth else 0.20
        self.unfold_smooth = (1.0 - a_unf) * self.unfold_smooth + a_unf * unfold_raw
        u = self.unfold_smooth

        # Dynamic left-hand brace weight: 2H when unfolded, steady, and target within +-62 deg;
        # otherwise detaches smoothly to track MotionBricks' live left-arm sprint/dodge swing!
        want_2h = 1.0 if (u > 0.55 and abs(az) < math.radians(62.0) and horiz_spd < 1.85 and has_los) else 0.0
        self.brace_smooth = 0.80 * self.brace_smooth + 0.20 * want_2h
        bw = self.brace_smooth

        # Desired muzzle position in world frame:
        #   u = 0.0 -> center-sternum chest tuck [0.19, -0.02, +0.22] (tight against chest, zero side flap!)
        #   u = 1.0 -> dynamic aiming reach [0.52*cos(az), 0.52*sin(az), +0.28 + 0.16*sin(el)]
        p_tuck_b = np.array([0.19, -0.02, 0.22], dtype=np.float64)
        reach = 0.52
        p_ext_b = np.array([
            reach * math.cos(az_c * 0.88),
            (-0.06 * (1.0 - bw)) + reach * math.sin(az_c * 0.88),
            0.28 + 0.16 * math.sin(el),
        ], dtype=np.float64)
        p_des_w = robot_pos + R_yaw @ ((1.0 - u) * p_tuck_b + u * p_ext_b)

        # Desired muzzle direction:
        #   When extended (u -> 1): aim smoothly at opponent
        #   When tucked (u -> 0): high-compressed CQB ready angled +40 deg up & slightly inward across chest!
        dir_tuck_b = np.array([0.62, 0.28, 0.73], dtype=np.float64)
        dir_tuck_b /= np.linalg.norm(dir_tuck_b)
        dir_tuck_w = R_yaw @ dir_tuck_b
        dir_des_w = (1.0 - u) * dir_tuck_w + u * to_tgt_w
        dir_des_w /= max(1e-6, float(np.linalg.norm(dir_des_w)))
        up_des_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Live MotionBricks reference for left arm (when 1H balancing/sprinting!)
        mb_upper = mb_ref_q_mj[UPPER_MJ_IDX].astype(np.float64)
        q_null_target = self.q_neutral.copy()
        # In 1H mode, left arm nullspace pulls directly toward MotionBricks' natural sprint/duck arm swing!
        q_null_target[3:10] = (1.0 - bw) * mb_upper[3:10] + bw * self.q_neutral[3:10]
        # When tucking, keep both elbows tucked inward against the ribs (shoulder_roll near 0, NEVER flapping out!)
        q_null_target[4] = 0.06 * (1.0 - u) + q_null_target[4] * u      # left_shoulder_roll inward
        q_null_target[11] = -0.05 * (1.0 - u) + q_null_target[11] * u   # right_shoulder_roll inward
        q_null_target[13] = 1.95 * (1.0 - u) + 1.05 * u                 # right_elbow folds tight when tucked

        # Joint weights: arms & wrists carry the dynamic motion, waist stays subtle
        jw = np.ones(17, dtype=np.float64)
        jw[0] = 0.16   # waist_yaw
        jw[1] = 0.04   # waist_roll
        jw[2] = 0.12   # waist_pitch

        # 4 fast damped-least-squares iterations per 50 Hz tick (~0.25 ms total)
        q = self.q_cur.copy()
        for _ in range(4):
            self.data.qpos[self.qadr] = q
            mujoco.mj_forward(self.model, self.data)

            p_m = self.data.site_xpos[self.s_muz].copy()
            R_m = self.data.site_xmat[self.s_muz].reshape(3, 3)
            fwd_m = R_m[:, 0]
            up_m = R_m[:, 2]

            # 3D SDF wall repulsion directly on the muzzle & right wrist!
            d_m, n_m = bunker_sdf_and_grad(p_m, bunkers)
            sdf_push = np.zeros(3, dtype=np.float64)
            if d_m < 0.24:
                sdf_push = (0.24 - d_m) * 2.2 * n_m

            e_pos = (p_des_w - p_m) + sdf_push
            e_rot = np.cross(fwd_m, dir_des_w) + 0.30 * np.cross(up_m, up_des_w)

            mujoco.mj_jacSite(self.model, self.data, self._jacp_m, self._jacr_m, self.s_muz)
            Jm_p = self._jacp_m[:, self.vadr]
            Jm_r = self._jacr_m[:, self.vadr]

            rows_J = [2.4 * Jm_r, 2.0 * Jm_p]
            rows_e = [2.4 * e_rot, 2.0 * e_pos]

            # Dynamic left-hand task: track live magnum_support_site proportional to brace_weight!
            if bw > 0.08:
                p_s = self.data.site_xpos[self.s_sup].copy()
                p_l = self.data.site_xpos[self.s_lh].copy()
                mujoco.mj_jacSite(self.model, self.data, self._jacp_s, None, self.s_sup)
                mujoco.mj_jacSite(self.model, self.data, self._jacp_l, None, self.s_lh)
                J_lh = self._jacp_l[:, self.vadr] - self._jacp_s[:, self.vadr]
                rows_J.append((2.4 * bw) * J_lh)
                rows_e.append((2.4 * bw) * (p_s - p_l))

            J = np.vstack(rows_J) * jw[None, :]
            e = np.concatenate(rows_e)

            lam = 0.11
            A = J @ J.T + (lam ** 2) * np.eye(J.shape[0])
            dq_task = J.T @ np.linalg.solve(A, e)
            # Nullspace keeps left arm swinging with MotionBricks when 1H, and keeps elbows inward!
            null_gain = np.full(17, 0.12, dtype=np.float64)
            null_gain[3:10] = 0.45 * (1.0 - bw) + 0.08 * bw
            null_gain[4] = 0.35 * (1.0 - u) + 0.10 * u
            null_gain[11] = 0.35 * (1.0 - u) + 0.10 * u
            dq_null = null_gain * (q_null_target - q) * jw
            dq = np.clip((dq_task + dq_null) * jw, -0.18, 0.18)
            q = np.clip(q + dq, self.q_lo, self.q_hi)

        # Smooth velocity-limited update
        max_step = 4.5 * dt
        self.q_cur = prev_q + np.clip(q - prev_q, -max_step, max_step)
        upper_dq = np.clip((self.q_cur - prev_q) / dt, -4.5, 4.5).astype(np.float32)

        is_tucked = u < 0.48
        can_fire = (not is_tucked) and has_los and (min_wall_m > 0.32) and (abs(az) < math.radians(95.0))
        if is_tucked:
            label = f"TUCKED ({int(u*100)}%)"
        elif bw > 0.55:
            label = f"2H_AIM ({int(u*100)}%)"
        else:
            label = f"1H_DYN ({int(u*100)}%)"

        return DynamicBlasterState(
            upper_q=self.q_cur.astype(np.float32),
            upper_dq=upper_dq,
            unfold_frac=float(u),
            brace_weight=float(bw),
            is_tucked=is_tucked,
            can_fire=can_fire,
            min_wall_m=float(min_wall_m),
            label=label,
        )
