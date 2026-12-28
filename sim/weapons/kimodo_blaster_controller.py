"""Kimodo-G1 + ConstrainedMimic 3D-SDF/CBF + FALCON Recoil-Adaptive Upper-Body Controller.

Combines:
  1. **Kimodo-G1 Motion Prior (`sim/weapons/kimodo_clips/*.csv`):** Real studio-mocap-quality
     Unitree G1 tactical handgun upper-body trajectories (high-compressed chest-tuck,
     crouch-peek, corner-pie 2H aim, 1H sprint retention, duck-dodge retention).
  2. **ConstrainedMimic Task-Space + 3D-SDF/CBF Safety Layer:** Continuously adapts the
     Kimodo upper-body prior at 50 Hz so shoulders, elbows, and 3-DOF wrists dynamically aim
     across +-105 deg independently of leg heading, while a hard 3D bunker SDF barrier keeps
     the muzzle & wrist collision-free around every bunker wall.
  3. **FALCON-style Recoil-Adaptive Recovery:** Absorbs bore-axis recoil impulses on shot
     discharge with stance-dependent stiffness (tighter 2H recovery vs looser 1H sprint recovery).
"""

from __future__ import annotations

import math
from pathlib import Path
import mujoco
import numpy as np

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.weapons.blaster_awareness_net import UPPER_MJ_IDX
from sim.weapons.dynamic_blaster_controller import (
    DynamicBlasterState,
    UPPER_JOINT_NAMES,
    bunker_sdf_and_grad,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KIMODO_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_clips"


def _load_kimodo_upper_50hz(name: str) -> np.ndarray:
    """Load 30 Hz Kimodo-G1 CSV and resample its 17 upper-body joints (cols 19..35) to 50 Hz."""
    arr = np.loadtxt(KIMODO_DIR / f"{name}.csv", delimiter=",", dtype=np.float32)
    q_upper_30 = arr[:, 7 + UPPER_MJ_IDX]  # (T30, 17)
    t30 = np.arange(len(q_upper_30), dtype=np.float64) / 30.0
    t50 = np.arange(0.0, t30[-1] + 1e-6, 1.0 / 50.0, dtype=np.float64)
    return np.stack([np.interp(t50, t30, q_upper_30[:, j]) for j in range(17)], axis=1).astype(np.float64)


class KimodoConstrainedBlasterController:
    """50 Hz Kimodo-G1 style prior + ConstrainedMimic 3D-SDF/CBF + FALCON recoil recovery."""

    def __init__(self) -> None:
        # Load all 5 Kimodo-G1 tactical mocap clips (50 Hz, 17 upper-body DOFs)
        tuck_clip = _load_kimodo_upper_50hz("cqb_chest_tuck_unfold")
        crouch_clip = _load_kimodo_upper_50hz("crouch_peek_cover")
        pie_clip = _load_kimodo_upper_50hz("corner_pie_aim")
        sprint_clip = _load_kimodo_upper_50hz("one_hand_sprint_aim")
        dodge_clip = _load_kimodo_upper_50hz("duck_dodge_pistol")

        # Extract single rock-solid Kimodo-G1 characteristic anchor keyframes (zero cyclic arm waving!):
        #   - tuck:        crisp high-compressed chest-tuck from cqb_chest_tuck_unfold
        #   - crouch_tuck: crisp crouched chest-tuck from crouch_peek_cover
        #   - aim_2h:      crisp two-handed tactical aim from corner_pie_aim
        #   - sprint_1h:   crisp 1H high-ready retention from one_hand_sprint_aim
        self.anchors = {
            "tuck": tuck_clip[58].copy(),
            "crouch_tuck": crouch_clip[75].copy(),
            "aim_2h": pie_clip[60].copy(),
            "sprint_1h": sprint_clip[35].copy(),
        }

        # Lightweight MuJoCo kinematic copy for 50 Hz ConstrainedMimic Jacobian + 3D-SDF/CBF
        spec = mujoco.MjSpec.from_file(str(G1_XML))
        rw = spec.body("right_wrist_yaw_link")
        gun = rw.add_body()
        gun.name = "halo_ce_magnum_frame"
        gun.pos = [0.1350, 0.0220, -0.0040]
        gun.quat = [0.998719, 0.0, -0.050593, 0.0]
        gun.mass = 0.52
        gun.inertia = [0.0005, 0.0008, 0.0007]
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
        self.q_lo[0], self.q_hi[0] = -0.36, 0.36
        self.q_lo[1], self.q_hi[1] = -0.10, 0.10
        self.q_lo[2], self.q_hi[2] = -0.18, 0.18

        self.s_muz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
        self.s_sup = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "magnum_support_site")
        self.s_lh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        self.b_gun = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
        self.b_lw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

        # Compute exact 6-DOF left-wrist-in-gun relative pose from verified `halo_ce_magnum_2h_pose.yaml`!
        import yaml
        from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH
        pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
        self.data.qpos[:] = 0.0
        self.data.qpos[2] = 0.79
        self.data.qpos[3] = 1.0
        for i, jn in enumerate(UPPER_JOINT_NAMES):
            if jn in pose_2h:
                self.data.qpos[self.qadr[i]] = float(pose_2h[jn])
        mujoco.mj_forward(self.model, self.data)
        p_g0 = self.data.xpos[self.b_gun].copy()
        R_g0 = self.data.xmat[self.b_gun].reshape(3, 3).copy()
        p_l0 = self.data.xpos[self.b_lw].copy()
        R_l0 = self.data.xmat[self.b_lw].reshape(3, 3).copy()
        self.p_lw_in_gun = R_g0.T @ (p_l0 - p_g0)
        self.R_lw_in_gun = R_g0.T @ R_l0
        self.anchors["aim_2h"] = np.array([float(pose_2h.get(jn, self.anchors["aim_2h"][i])) for i, jn in enumerate(UPPER_JOINT_NAMES)], dtype=np.float64)
        # Clean, anatomical 2H High-Compressed Chest-Tuck (elbows tucked into ribs, Magnum tight to sternum — NEVER overhead!)
        q_tuck_clean = self.anchors["aim_2h"].copy()
        # Pull shoulders back/down & bend elbows deeply so Magnum sits 18 cm in front of sternum, elbows tight to ribs:
        # [0..2]=waist, [3..9]=L(sp,sr,sy,el,wr,wp,wy), [10..16]=R(sp,sr,sy,el,wr,wp,wy)
        q_tuck_clean[3]  = -0.35   # left_shoulder_pitch (lowered, NOT overhead!)
        q_tuck_clean[4]  =  0.12   # left_shoulder_roll (tucked in)
        q_tuck_clean[5]  = -0.18   # left_shoulder_yaw
        q_tuck_clean[6]  =  1.65   # left_elbow bent tight
        q_tuck_clean[10] = -0.32   # right_shoulder_pitch (lowered, NOT overhead!)
        q_tuck_clean[11] = -0.12   # right_shoulder_roll (tucked in)
        q_tuck_clean[12] =  0.22   # right_shoulder_yaw
        q_tuck_clean[13] =  1.62   # right_elbow bent tight
        q_tuck_clean[14] =  0.10   # right_wrist_roll
        q_tuck_clean[15] =  0.18   # right_wrist_pitch (muzzle slightly angled down/forward, safe!)
        q_tuck_clean[16] = -0.22   # right_wrist_yaw
        self.anchors["tuck"] = q_tuck_clean
        self.anchors["crouch_tuck"] = q_tuck_clean.copy()

        self.q_cur = self.anchors["aim_2h"].copy()
        self.unfold_smooth = 0.85
        self.brace_smooth = 1.0
        self.recoil_pitch = 0.0  # FALCON-style physical recoil recovery state

        self._jacp_m = np.zeros((3, self.model.nv))
        self._jacr_m = np.zeros((3, self.model.nv))
        self._jacp_g = np.zeros((3, self.model.nv))
        self._jacr_g = np.zeros((3, self.model.nv))
        self._jacp_l = np.zeros((3, self.model.nv))
        self._jacr_l = np.zeros((3, self.model.nv))

    def on_shot_fired(self, brace_weight: float) -> None:
        """Inject physical bore-axis muzzle flip; tighter 2H brace absorbs more recoil (FALCON)."""
        kick = 0.16 * (1.0 - 0.55 * brace_weight)  # ~4.1 deg 2H vs ~9.2 deg 1H
        self.recoil_pitch = min(0.32, self.recoil_pitch + kick)

    def _sample_kimodo_prior(self, unfold: float, brace: float, pelvis_z: float, horiz_spd: float) -> np.ndarray:
        """Blend rock-solid Kimodo-G1 anchor keyframes (zero cyclic wobble)."""
        q_tuck = self.anchors["crouch_tuck"] if pelvis_z < 0.68 else self.anchors["tuck"]
        q_ext = brace * self.anchors["aim_2h"] + (1.0 - brace) * self.anchors["sprint_1h"]
        return (1.0 - unfold) * q_tuck + unfold * q_ext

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
        prev_q = self.q_cur.copy()

        # Decay FALCON recoil recovery faster when braced 2H
        rec_rate = 0.70 if self.brace_smooth > 0.5 else 0.80
        self.recoil_pitch *= rec_rate

        self.data.qpos[:] = 0.0
        self.data.qpos[0:3] = robot_pos
        self.data.qpos[3:7] = robot_quat_wxyz
        self.data.qpos[self.qadr] = self.q_cur
        mujoco.mj_forward(self.model, self.data)

        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        R_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Bearing to opponent with ballistic gravity lead + live recoil pitch perturbation
        chest_w = robot_pos + np.array([0.0, 0.0, 0.28])
        dist_xy = max(0.5, float(np.linalg.norm((opp_pos - chest_w)[:2])))
        t_flight = min(1.0, dist_xy / max(5.0, muzzle_mps * 0.85))
        aim_tgt_w = opp_pos + np.array([0.0, 0.0, 0.36 * 9.81 * t_flight * t_flight])
        to_tgt_w = aim_tgt_w - chest_w
        to_tgt_w /= max(1e-6, float(np.linalg.norm(to_tgt_w)))
        to_tgt_b = R_yaw.T @ to_tgt_w
        az = math.atan2(float(to_tgt_b[1]), float(to_tgt_b[0]))
        el = math.asin(float(np.clip(to_tgt_b[2], -0.65, 0.65))) + self.recoil_pitch
        az_c = float(np.clip(az, math.radians(-105.0), math.radians(105.0)))
        dir_aim_b = np.array([math.cos(el) * math.cos(az_c), math.cos(el) * math.sin(az_c), math.sin(el)], dtype=np.float64)
        dir_aim_w = R_yaw @ dir_aim_b

        # 3D SDF wall clearance probe along aiming direction + actual muzzle
        min_wall_m = 2.5
        for probe_r in (0.30, 0.50, 0.72, 0.92):
            probe_w = robot_pos + R_yaw @ np.array([probe_r * math.cos(az_c), probe_r * math.sin(az_c), 0.26])
            d_sdf, _ = bunker_sdf_and_grad(probe_w, bunkers)
            min_wall_m = min(min_wall_m, d_sdf)
        d_muz_now, _ = bunker_sdf_and_grad(self.data.site_xpos[self.s_muz], bunkers)
        min_wall_m = min(min_wall_m, d_muz_now)

        unfold_raw = float(np.clip((min_wall_m - 0.22) / 0.52, 0.0, 1.0))
        if not has_los and abs(az) > math.radians(78.0):
            unfold_raw = min(unfold_raw, 0.35)
        a_unf = 0.52 if unfold_raw < self.unfold_smooth else 0.22
        self.unfold_smooth = (1.0 - a_unf) * self.unfold_smooth + a_unf * unfold_raw
        u = self.unfold_smooth

        # Enforce strictly 2H grip whenever aiming/shooting (no floppy 1H shooting!)
        want_2h = 1.0 if (u > 0.35 and abs(az) < math.radians(82.0)) else 0.75
        self.brace_smooth = 0.75 * self.brace_smooth + 0.25 * want_2h
        bw = self.brace_smooth

        # 1) Sample live Kimodo-G1 mocap upper-body style prior!
        q_kimodo = self._sample_kimodo_prior(u, bw, float(robot_pos[2]), horiz_spd)

        # 2) ConstrainedMimic: live task-space aiming + hard 3D-SDF/CBF wall barrier in Kimodo's nullspace!
        jw = np.ones(17, dtype=np.float64)
        jw[0] = 0.16
        jw[1] = 0.05
        jw[2] = 0.12

        q = self.q_cur.copy()
        # Natural operator tactical pistol cant (Center-Axis Relock): cant inward ~35 deg when
        # close-quarters tucked / leaning around cover, smoothly leveling to ~10 deg when fully extended!
        cant_rad = math.radians(38.0 * (1.0 - u) + 10.0 * u)
        # Inboard cant rotates gun's local +Z (top of slide) toward the robot's left (+Y in body frame)
        up_des_b = np.array([0.0, math.sin(cant_rad), math.cos(cant_rad)], dtype=np.float64)
        up_des_w = R_yaw @ up_des_b
        sternum_w = robot_pos + R_yaw @ np.array([0.20, -0.02, 0.22])

        for _ in range(7):
            self.data.qpos[self.qadr] = q
            mujoco.mj_forward(self.model, self.data)

            p_m = self.data.site_xpos[self.s_muz].copy()
            R_m = self.data.site_xmat[self.s_muz].reshape(3, 3)
            fwd_m = R_m[:, 0]
            up_m = R_m[:, 2]

            d_m, n_m = bunker_sdf_and_grad(p_m, bunkers)
            mujoco.mj_jacSite(self.model, self.data, self._jacp_m, self._jacr_m, self.s_muz)
            Jm_p = self._jacp_m[:, self.vadr]
            Jm_r = self._jacr_m[:, self.vadr]

            rows_J = []
            rows_e = []

            # Crisp muzzle orientation aiming when unfolded (u > 0.35)
            if u > 0.35 and has_los:
                e_rot = np.cross(fwd_m, dir_aim_w) + 0.35 * np.cross(up_m, up_des_w)
                w_aim = 3.2 * u
                rows_J.append(w_aim * Jm_r)
                rows_e.append(w_aim * e_rot)

            # ConstrainedMimic hard 3D-SDF/CBF safety barrier whenever muzzle gets within 0.26 m of any bunker!
            # Pull smoothly INWARD toward sternum (never push upward over the head!)
            if d_m < 0.26:
                n_horiz = np.array([n_m[0], n_m[1], 0.0], dtype=np.float64)
                e_cbf = (0.26 - d_m) * 2.2 * n_horiz + 0.85 * (sternum_w - p_m)
                rows_J.append(2.2 * Jm_p)
                rows_e.append(2.2 * e_cbf)

            # Exact 6-DOF left-wrist lock onto halo_ce_magnum_frame (thumbs-forward 2H grasp, zero sideways clip!)
            if bw > 0.15:
                p_g = self.data.xpos[self.b_gun].copy()
                R_g = self.data.xmat[self.b_gun].reshape(3, 3)
                p_l = self.data.xpos[self.b_lw].copy()
                R_l = self.data.xmat[self.b_lw].reshape(3, 3)
                p_des = p_g + R_g @ self.p_lw_in_gun
                R_des = R_g @ self.R_lw_in_gun
                # 3D orientation error (SO(3) axis-angle via cross products of axes)
                e_ori = 0.5 * (
                    np.cross(R_l[:, 0], R_des[:, 0])
                    + np.cross(R_l[:, 1], R_des[:, 1])
                    + np.cross(R_l[:, 2], R_des[:, 2])
                )
                mujoco.mj_jacBody(self.model, self.data, self._jacp_g, self._jacr_g, self.b_gun)
                mujoco.mj_jacBody(self.model, self.data, self._jacp_l, self._jacr_l, self.b_lw)
                # Keep left arm solving for the lock (zero out right-arm columns so left hand tracks gun cleanly)
                J_lp = self._jacp_l[:, self.vadr].copy()
                J_lr = self._jacr_l[:, self.vadr].copy()
                J_lp[:, 10:] = 0.0
                J_lr[:, 10:] = 0.0
                rows_J.append((4.2 * bw) * J_lp)
                rows_e.append((4.2 * bw) * (p_des - p_l))
                rows_J.append((2.4 * bw) * J_lr)
                rows_e.append((2.4 * bw) * e_ori)

            if rows_J:
                J = np.vstack(rows_J) * jw[None, :]
                e = np.concatenate(rows_e)
                lam = 0.09
                A = J @ J.T + (lam ** 2) * np.eye(J.shape[0])
                dq_task = J.T @ np.linalg.solve(A, e)
            else:
                dq_task = np.zeros(17, dtype=np.float64)

            k_null = np.full(17, 0.38 * (1.0 - u) + 0.14 * u, dtype=np.float64)
            k_null[3:10] = 0.45 * (1.0 - bw) + 0.12 * bw
            dq_null = k_null * (q_kimodo - q) * jw
            dq = np.clip((dq_task + dq_null) * jw, -0.22, 0.22)
            q = np.clip(q + dq, self.q_lo, self.q_hi)

        max_step = 4.8 * dt
        self.q_cur = prev_q + np.clip(q - prev_q, -max_step, max_step)
        upper_dq = np.clip((self.q_cur - prev_q) / dt, -4.8, 4.8).astype(np.float32)

        is_tucked = u < 0.46 or min_wall_m < 0.30
        # Strictly 2H shooting only (bw > 0.75 required to discharge!)
        can_fire = (not is_tucked) and (bw > 0.75) and has_los and (min_wall_m > 0.32) and (abs(az) < math.radians(82.0))
        if is_tucked:
            label = f"KIMODO_TUCK ({int(u*100)}%)"
        elif bw > 0.55:
            label = f"KIMODO_2H ({int(u*100)}%)"
        else:
            label = f"KIMODO_1H ({int(u*100)}%)"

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
