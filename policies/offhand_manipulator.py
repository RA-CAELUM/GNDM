#!/usr/bin/env python3
"""Off-hand (left arm) manipulation controller for Unitree G1 while holding the M4A1 rifle.

Handles automatic hinged-door breaching & manual off-hand reaching using G1's support hand
(left arm) while the firing hand (right arm) retains the M4A1 rifle at high-port:
  - Auto-discovers every physical hinged door (`*_hinge`) and double-sided handle site
    (`door_handle_*`) in the arena XML.
  - As G1 walks or sprints toward a closed door, automatically detaches the
    `left_hand_handguard` weld, paces approach briefly until the door clears 55 deg, reaches
    the lever handle via 7-DOF MuJoCo analytical Jacobian IK (`mujoco.mj_jac`), glides the
    door smoothly open away from G1, and re-locks onto the M4A1 C-clamp handguard once open.
  - Auto-discovers arena hurdles (`*hurdle*_top`) purely for HUD proximity prompts and
    routing `Space` into the dedicated 100%-actuator-torque RL hurdling policy (zero external
    pelvis forces!).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import mujoco
import numpy as np


LEFT_ARM_7_JOINTS: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

RIGHT_ARM_7_JOINTS: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Comfortable neutral postures for nullspace regularization while reaching
_LEFT_ARM_NULLSPACE_Q7 = np.array([-0.55, 0.20, 0.15, 0.75, 0.0, 0.0, 0.0], dtype=np.float64)
_RIGHT_ARM_NULLSPACE_Q7 = np.array([-0.55, -0.20, -0.15, 0.75, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass
class MovableCrateInfo:
    name: str
    body_id: int
    geom_id: int
    half_x: float
    half_y: float
    half_z: float


@dataclass
class HingedDoorInfo:
    name: str
    body_id: int
    joint_id: int
    qpos_adr: int
    dof_adr: int
    handle_pos_site: int
    handle_neg_site: int
    q_min: float
    q_max: float
    is_kick_door: bool = False
    panel_half_thick: float = 0.026


@dataclass
class VaultBarrierInfo:
    name: str
    geom_id: int
    center_xy: np.ndarray     # (2,)
    axis_u: np.ndarray        # (2,) unit vector along thin (crossing) axis
    axis_v: np.ndarray        # (2,) unit vector along long (rail) axis
    half_thick: float         # half-extent along axis_u
    half_width: float         # half-extent along axis_v
    top_z: float              # world Z of top rail surface
    base_z: float             # world Z of floor under barrier


class OffhandManipulator:
    """7-DOF left/right-arm Jacobian IK for pure-contact door pushing & crate pushing."""

    def __init__(self, mj_model: mujoco.MjModel) -> None:
        self.mj_model = mj_model
        self._lock = threading.Lock()

        self._weld_eq_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_handguard")
        self._lhand_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._lsh_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link")
        self._rhand_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self._rsh_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")
        self._rifle_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        self._pelvis_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        # Weld sites: the C-clamp weld may only engage once the palm is physically seated on the handguard
        self._palm_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        self._hg_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "rifle_handguard_grasp_site")
        self.weld_seat_pos_tol_m: float = 0.025
        self.weld_seat_ang_tol_rad: float = 0.45
        self.weld_seat_vel_tol_mps: float = 0.40
        self._seating: bool = False
        self._seat_timer: float = 0.0
        self._hg_ref_pelvis: np.ndarray | None = None
        self._seat_dq = np.zeros(7, dtype=np.float64)
        self._seat_rdq = np.zeros(7, dtype=np.float64)

        self._qpos_adr = np.array(
            [mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in LEFT_ARM_7_JOINTS],
            dtype=np.int32,
        )
        self._dof_adr = np.array(
            [mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in LEFT_ARM_7_JOINTS],
            dtype=np.int32,
        )
        self._q_low = np.array(
            [mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in LEFT_ARM_7_JOINTS],
            dtype=np.float64,
        )
        self._q_high = np.array(
            [mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in LEFT_ARM_7_JOINTS],
            dtype=np.float64,
        )
        self._rqpos_adr = np.array(
            [mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in RIGHT_ARM_7_JOINTS],
            dtype=np.int32,
        )
        self._rdof_adr = np.array(
            [mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in RIGHT_ARM_7_JOINTS],
            dtype=np.int32,
        )
        self._rq_low = np.array(
            [mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in RIGHT_ARM_7_JOINTS],
            dtype=np.float64,
        )
        self._rq_high = np.array(
            [mj_model.jnt_range[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in RIGHT_ARM_7_JOINTS],
            dtype=np.float64,
        )

        # Compute total robot mass (G1 + Inspire hands + M4A1) for exact vault gravity compensation
        self._robot_mass = 0.0
        for b in range(mj_model.nbody):
            cur = b
            while cur > 0:
                if cur == self._pelvis_body_id:
                    self._robot_mass += float(mj_model.body_mass[b])
                    break
                cur = int(mj_model.body_parentid[cur])
        if self._robot_mass < 10.0:
            self._robot_mass = 37.7

        # Auto-discover all physical hinged doors and their double-sided handle sites
        self.doors: list[HingedDoorInfo] = []
        for jid in range(mj_model.njnt):
            jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if not jname.endswith("_hinge"):
                continue
            door_name = jname[: -len("_hinge")]
            bid = int(mj_model.jnt_bodyid[jid])
            s_pos = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"door_handle_{door_name}_pos")
            s_neg = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"door_handle_{door_name}_neg")
            panel_gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{door_name}_panel")
            half_t = float(mj_model.geom_size[panel_gid, 1]) if panel_gid >= 0 else 0.026
            is_kick = door_name.startswith("door_kick") or ("kick_door" in door_name)
            if bid >= 0 and (s_pos >= 0 or s_neg >= 0 or panel_gid >= 0):
                self.doors.append(
                    HingedDoorInfo(
                        name=door_name,
                        body_id=bid,
                        joint_id=jid,
                        qpos_adr=int(mj_model.jnt_qposadr[jid]),
                        dof_adr=int(mj_model.jnt_dofadr[jid]),
                        handle_pos_site=s_pos,
                        handle_neg_site=s_neg,
                        q_min=float(mj_model.jnt_range[jid, 0]),
                        q_max=float(mj_model.jnt_range[jid, 1]),
                        is_kick_door=is_kick,
                        panel_half_thick=half_t,
                    )
                )

        # Auto-discover waist-high vaultable barriers (all *hurdle*_top geoms + thin low cover walls)
        self.barriers: list[VaultBarrierInfo] = []
        tmp_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, tmp_data)
        for gid in range(mj_model.ngeom):
            if int(mj_model.geom_bodyid[gid]) != 0:
                continue  # static world arena geoms only
            if int(mj_model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if "hurdle" in gname and "base" in gname:
                continue  # represent each hurdle by its top vault rail geom
            sz = mj_model.geom_size[gid]  # half-sizes (hx, hy, hz)
            pos = tmp_data.geom_xpos[gid]
            top_z = float(pos[2] + sz[2])
            is_hurdle_top = ("hurdle" in gname and "top" in gname)
            is_climb_crate = ("climb_crate" in gname or "parkour_box" in gname)
            is_low_barrier = (
                ("cover" in gname or "bunker" in gname or "barrier" in gname or "sandbag" in gname)
                and (0.35 <= top_z <= 0.85)
                and (min(float(sz[0]), float(sz[1])) <= 0.28)
                and (max(float(sz[0]), float(sz[1])) >= 0.65)
            )
            if not (is_hurdle_top or is_climb_crate or is_low_barrier):
                continue
            R = tmp_data.geom_xmat[gid].reshape(3, 3)
            if sz[0] <= sz[1]:
                axis_u = R[:2, 0].copy()
                axis_v = R[:2, 1].copy()
                half_thick = float(sz[0])
                half_width = float(sz[1])
            else:
                axis_u = R[:2, 1].copy()
                axis_v = R[:2, 0].copy()
                half_thick = float(sz[1])
                half_width = float(sz[0])
            axis_u /= max(float(np.linalg.norm(axis_u)), 1e-6)
            axis_v /= max(float(np.linalg.norm(axis_v)), 1e-6)
            base_z = max(0.0, float(pos[2] - sz[2])) if not is_hurdle_top else max(0.0, top_z - 0.68)
            self.barriers.append(
                VaultBarrierInfo(
                    name=gname,
                    geom_id=gid,
                    center_xy=pos[:2].copy(),
                    axis_u=axis_u,
                    axis_v=axis_v,
                    half_thick=half_thick,
                    half_width=half_width,
                    top_z=top_z,
                    base_z=base_z,
                )
            )

        # Auto-discover dynamic movable tactical crates for two-handed pushing in GENERAL (rifle-slung) mode
        self.movable_crates: list[MovableCrateInfo] = []
        for bid in range(1, mj_model.nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if not bname.startswith("movable_crate"):
                continue
            for gid in range(mj_model.ngeom):
                if int(mj_model.geom_bodyid[gid]) == bid and int(mj_model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                    sz = mj_model.geom_size[gid]
                    self.movable_crates.append(
                        MovableCrateInfo(
                            name=bname,
                            body_id=bid,
                            geom_id=gid,
                            half_x=float(sz[0]),
                            half_y=float(sz[1]),
                            half_z=float(sz[2]),
                        )
                    )
                    break

        self._jacp = np.zeros((3, mj_model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, mj_model.nv), dtype=np.float64)
        self._palm_local = np.array([0.125, -0.008, 0.0], dtype=np.float64)
        self._right_palm_local = np.array([0.125, 0.008, 0.0], dtype=np.float64)
        # Palm-push geometry (wrist_yaw_link frame): fingers run along +x, the left palm faces -y and the right
        # palm faces +y. Pushes put this palm-face point (on the palm collider face) on the surface with the palm
        # normal along the push direction and the fingers pointing up/outward -- a flat-palm push, not a
        # knuckles-first "punch" along the forearm axis.
        self._palm_face_local = {
            "left": np.array([0.110, -0.026, 0.0], dtype=np.float64),
            "right": np.array([0.110, 0.026, 0.0], dtype=np.float64),
        }
        self._palm_normal_sign = {"left": -1.0, "right": 1.0}
        self.palm_push_finger_out_rad: float = 0.35  # fingers tilted outward from vertical (natural push)
        self.palm_push_rot_weight: float = 0.30
        self.crate_push_max_s: float = 2.0
        # Legacy crate push (pre palm-IK: 3-D position IK, 55 % blend, 1 s pulses) for A/B comparison
        self.legacy_crate_push: bool = True  # held palm push stalls the posture-v3 GENERAL policy; pulsed push is reliable
        self.legacy_crate_palm_orient: bool = False  # palm-orienting IK in the pulsed push makes the robot bounce off the crate
        self.crate_push_finger_out_rad: float = 1.0  # orientation vs position weight in the 6-D IK [m/rad]
        self._last_push_dir_xy = np.array([1.0, 0.0], dtype=np.float64)
        # Visual hand sets injected by the arena composer: grip (curled) vs open palm (hidden by default)
        self._hand_geoms: dict[str, dict[str, list[int]]] = {"left": {"hgrip": [], "hopen": []}, "right": {"hgrip": [], "hopen": []}}
        for gid in range(mj_model.ngeom):
            gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            for side in ("left", "right"):
                for tag in ("hgrip", "hopen"):
                    if gname.startswith(f"{side}_{tag}_"):
                        self._hand_geoms[side][tag].append(gid)
        self._hand_open = {"left": False, "right": False}

        # Live state machine: GRIPPED | REACHING | ACTUATING | FREE_REACH | PUSHING_CRATE | RETURNING
        self.mode: str = "GRIPPED"
        self._mode_timer: float = 0.0
        self._sim_time: float = 0.0
        self._active_door: HingedDoorInfo | None = None
        self._active_crate: MovableCrateInfo | None = None
        self._active_handle_site: int = -1
        self._door_target_q: float = 0.0
        self._door_push_sign: float = 1.0
        self._door_cooldown: dict[str, float] = {}
        self.auto_open_doors: bool = True

        self._free_target_w = np.zeros(3, dtype=np.float64)
        self._left_q_target = np.zeros(7, dtype=np.float64)
        self._right_q_target = np.zeros(7, dtype=np.float64)
        self._dual_arm_active: bool = False
        self._high_port_blend: float = 0.0
        self._handguard_rel_palm: np.ndarray | None = None

    @property
    def is_active(self) -> bool:
        return self.mode != "GRIPPED"

    @property
    def is_vaulting(self) -> bool:
        return False

    @property
    def status_label(self) -> str:
        if self.mode == "GRIPPED":
            return "C-CLAMP (AUTO DOOR)" if self.auto_open_doors else "C-CLAMP"
        if self.mode == "REACHING":
            return "2-HAND DOOR: REACH" if self._dual_arm_active else "AUTO-DOOR: REACH"
        if self.mode == "ACTUATING":
            return "2-HAND DOOR: PUSH" if self._dual_arm_active else "AUTO-DOOR: PUSH"
        if self.mode == "PUSHING_CRATE":
            return "2-HAND CRATE PUSH"
        if self.mode == "FREE_REACH":
            return "OFFHAND REACH"
        return "RETURNING->C-CLAMP"

    def _left_palm_pos(self, mj_data: mujoco.MjData) -> np.ndarray:
        if self._lhand_body_id < 0:
            return np.zeros(3, dtype=np.float64)
        R = mj_data.xmat[self._lhand_body_id].reshape(3, 3)
        return mj_data.xpos[self._lhand_body_id] + R @ self._palm_local

    def _right_palm_pos(self, mj_data: mujoco.MjData) -> np.ndarray:
        if self._rhand_body_id < 0:
            return np.zeros(3, dtype=np.float64)
        R = mj_data.xmat[self._rhand_body_id].reshape(3, 3)
        return mj_data.xpos[self._rhand_body_id] + R @ self._right_palm_local

    def weld_seat_error(self, mj_data: mujoco.MjData) -> tuple[float, float]:
        """(position gap [m], orientation gap [rad]) between left palm site and the handguard grasp site."""
        if self._palm_site_id < 0 or self._hg_site_id < 0:
            return 0.0, 0.0
        gap = float(np.linalg.norm(mj_data.site_xpos[self._palm_site_id] - mj_data.site_xpos[self._hg_site_id]))
        R1 = mj_data.site_xmat[self._palm_site_id].reshape(3, 3)
        R2 = mj_data.site_xmat[self._hg_site_id].reshape(3, 3)
        c = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
        return gap, float(math.acos(c))

    def weld_seated(self, mj_data: mujoco.MjData) -> bool:
        """True when engaging the C-clamp weld would not yank the hand (palm already on the handguard)."""
        gap, ang = self.weld_seat_error(mj_data)
        if gap > self.weld_seat_pos_tol_m or ang > self.weld_seat_ang_tol_rad:
            return False
        # ...and the palm is not sweeping past the handguard (relative speed small)
        v1 = np.zeros(6, dtype=np.float64)
        v2 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.mj_model, mj_data, mujoco.mjtObj.mjOBJ_SITE, self._palm_site_id, v1, 0)
        mujoco.mj_objectVelocity(self.mj_model, mj_data, mujoco.mjtObj.mjOBJ_SITE, self._hg_site_id, v2, 0)
        return float(np.linalg.norm(v1[3:] - v2[3:])) <= self.weld_seat_vel_tol_mps

    def _seat_on_handguard(
        self, mj_data: mujoco.MjData, upper_target_17: np.ndarray, sim_dt: float
    ) -> tuple[np.ndarray, bool]:
        """Weld inactive while holding the rifle: actuator-guide the left palm onto the handguard (IK on PD
        targets only) and engage the weld only once the palm is seated. Never force-locks on a timeout."""
        if self._weld_eq_id < 0:
            return upper_target_17, False
        if int(mj_data.eq_active[self._weld_eq_id]) == 1:
            self._seating = False
            # Remember where the (two-hand supported) handguard sits in the pelvis frame
            if self._hg_site_id >= 0 and self._pelvis_body_id >= 0:
                Rp = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
                rel = Rp.T @ (mj_data.site_xpos[self._hg_site_id] - mj_data.xpos[self._pelvis_body_id])
                if self._hg_ref_pelvis is None:
                    self._hg_ref_pelvis = rel.copy()
                else:
                    self._hg_ref_pelvis += min(1.0, 2.0 * sim_dt) * (rel - self._hg_ref_pelvis)
            return upper_target_17, False
        if self.weld_seated(mj_data):
            mj_data.eq_active[self._weld_eq_id] = 1
            if self._seating:
                print(f"[Offhand] Left palm seated on handguard after {self._seat_timer:.2f}s -> C-clamp weld engaged", flush=True)
            self._seating = False
            return upper_target_17, False
        out = upper_target_17.copy()
        if not self._seating:
            self._seating = True
            self._seat_timer = 0.0
            self._seat_dq = np.zeros(7, dtype=np.float64)
            self._seat_rdq = np.zeros(7, dtype=np.float64)
        self._seat_timer += sim_dt
        if self._palm_site_id >= 0 and self._hg_site_id >= 0:
            # Feed-forward nominal C-clamp pose (tracks the aiming rifle) + integrated IK correction (sag)
            self._seat_ik_step(mj_data, sim_dt)
            self._left_q_target = np.clip(upper_target_17[3:10] + self._seat_dq, self._q_low + 0.02, self._q_high - 0.02)
            out[3:10] = self._left_q_target
            # The right arm (actuators only) also brings the handguard toward the left palm: unsupported, the
            # one-handed rifle otherwise sits a few cm outside the left arm's reach. Nominal aim pose is the
            # feed-forward; the correction is integrated (also cancels the 1.5 kg droop when weighted).
            e = 0.5 * (mj_data.site_xpos[self._palm_site_id] - mj_data.site_xpos[self._hg_site_id])
            if self._hg_ref_pelvis is not None and self._pelvis_body_id >= 0:
                Rp = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
                hg_goal = mj_data.xpos[self._pelvis_body_id] + Rp @ self._hg_ref_pelvis
                e = e + 0.5 * (hg_goal - mj_data.site_xpos[self._hg_site_id])
            n = float(np.linalg.norm(e))
            if n > 0.10:
                e = e * (0.10 / n)
            mujoco.mj_jacSite(self.mj_model, mj_data, self._jacp, self._jacr, self._hg_site_id)
            Jr_arm = self._jacp[:, self._rdof_adr]
            q_dot = Jr_arm.T @ np.linalg.solve(Jr_arm @ Jr_arm.T + (0.03 ** 2) * np.eye(3), 3.0 * e)
            self._seat_rdq = np.clip(self._seat_rdq + np.clip(q_dot, -1.0, 1.0) * sim_dt, -0.6, 0.6)
            self._right_q_target = np.clip(upper_target_17[10:17] + self._seat_rdq, self._rq_low + 0.02, self._rq_high - 0.02)
            out[10:17] = self._right_q_target
        return out, True

    def _seat_ik_step(self, mj_data: mujoco.MjData, dt: float) -> None:
        """6-D damped least-squares IK on the left-arm PD target: palm site -> handguard grasp site frame."""
        p1 = mj_data.site_xpos[self._palm_site_id]
        p2 = mj_data.site_xpos[self._hg_site_id]
        ep = p2 - p1
        n = float(np.linalg.norm(ep))
        if n > 0.10:
            ep = ep * (0.10 / n)
        R1 = mj_data.site_xmat[self._palm_site_id].reshape(3, 3)
        R2 = mj_data.site_xmat[self._hg_site_id].reshape(3, 3)
        Re = R2 @ R1.T
        c = float(np.clip((np.trace(Re) - 1.0) * 0.5, -1.0, 1.0))
        ang = math.acos(c)
        if ang < 1e-6:
            er = np.zeros(3, dtype=np.float64)
        else:
            axis = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float64)
            axis /= max(2.0 * math.sin(ang), 1e-6)
            er = axis * min(ang, 0.5)
        mujoco.mj_jacSite(self.mj_model, mj_data, self._jacp, self._jacr, self._palm_site_id)
        # Position first (prioritised), orientation in the remaining null space
        Jp = self._jacp[:, self._dof_adr]
        Jr = self._jacr[:, self._dof_adr]
        lam2 = 0.03 ** 2
        Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + lam2 * np.eye(3, dtype=np.float64))
        dq_p = Jp_pinv @ (4.0 * ep)
        N = np.eye(7, dtype=np.float64) - Jp_pinv @ Jp
        JrN = Jr @ N
        dq_r = N @ (JrN.T @ np.linalg.solve(JrN @ JrN.T + 0.1 * np.eye(3, dtype=np.float64), 1.0 * er - Jr @ dq_p))
        q_dot = np.clip(dq_p + dq_r, -1.0, 1.0)
        self._dbg_seat = (ep.copy(), er.copy(), q_dot.copy())
        self._seat_dq = np.clip(self._seat_dq + q_dot * dt, -0.6, 0.6)

    def _capture_handguard_ref(self, mj_data: mujoco.MjData) -> None:
        if self._handguard_rel_palm is not None or self._rifle_body_id < 0 or self._lhand_body_id < 0:
            return
        palm_w = self._left_palm_pos(mj_data)
        R_rif = mj_data.xmat[self._rifle_body_id].reshape(3, 3)
        self._handguard_rel_palm = R_rif.T @ (palm_w - mj_data.xpos[self._rifle_body_id])

    def find_nearest_door(
        self,
        mj_data: mujoco.MjData,
        max_dist_m: float = 1.75,
        *,
        include_kick_doors: bool = False,
    ) -> tuple[HingedDoorInfo | None, int, float]:
        """Return `(door_info, closest_handle_site_id, dist_m)` relative to G1's left shoulder."""
        if not self.doors or self._lsh_body_id < 0:
            return None, -1, 999.0
        sh_pos = mj_data.xpos[self._lsh_body_id]
        best_door: HingedDoorInfo | None = None
        best_site = -1
        best_d = float(max_dist_m)
        for door in self.doors:
            if (not include_kick_doors) and door.is_kick_door:
                continue
            sites = [sid for sid in (door.handle_pos_site, door.handle_neg_site) if sid >= 0]
            if sites:
                for sid in sites:
                    d = float(np.linalg.norm(mj_data.site_xpos[sid] - sh_pos))
                    if d < best_d:
                        best_d = d
                        best_door = door
                        best_site = sid
            else:
                R_d = mj_data.xmat[door.body_id].reshape(3, 3)
                p_est = mj_data.xpos[door.body_id] + R_d[:, 0] * 1.1 + np.array([0.0, 0.0, 0.96])
                d = float(np.linalg.norm(p_est - sh_pos))
                if d < best_d:
                    best_d = d
                    best_door = door
                    best_site = -1
        return best_door, best_site, best_d

    def find_nearest_kick_door(
        self, mj_data: mujoco.MjData, max_dist_m: float = 2.0
    ) -> tuple[HingedDoorInfo | None, float]:
        """Return `(kick_door_info, dist_m)` for `door_kick_*` doors ahead of G1."""
        if not self.doors or self._pelvis_body_id < 0:
            return None, 999.0
        pel_xy = mj_data.xpos[self._pelvis_body_id][:2]
        best_door: HingedDoorInfo | None = None
        best_d = float(max_dist_m)
        for door in self.doors:
            if not door.is_kick_door:
                continue
            R_d = mj_data.xmat[door.body_id].reshape(3, 3)
            door_mid = mj_data.xpos[door.body_id][:2] + R_d[:2, 0] * 0.7
            d = float(np.linalg.norm(door_mid - pel_xy))
            if d < best_d:
                best_d = d
                best_door = door
        return best_door, best_d

    def _start_door_action_locked(
        self, mj_data: mujoco.MjData, door: HingedDoorInfo, hsite: int, dist: float, auto: bool, *, rifle_slung: bool = False
    ) -> str:
        self._left_q_target = mj_data.qpos[self._qpos_adr].copy()
        self._right_q_target = mj_data.qpos[self._rqpos_adr].copy()
        self._dual_arm_active = bool(rifle_slung)
        self._active_door = door
        self._active_crate = None
        self._active_handle_site = hsite
        cur_q = float(mj_data.qpos[door.qpos_adr])
        p_hinge = mj_data.xpos[door.body_id][:2]
        R_d = mj_data.xmat[door.body_id].reshape(3, 3)
        leaf_dir = R_d[:2, 0]
        if hsite >= 0:
            p_handle = mj_data.site_xpos[hsite][:2]
            r_h = max(0.5, float(np.dot(p_handle - p_hinge, leaf_dir)))
        else:
            r_h = 1.15
        p_panel_edge = p_hinge + leaf_dir * r_h
        p_pel = mj_data.xpos[self._pelvis_body_id][:2]
        v_pos = R_d[:2, 1]
        away = p_panel_edge - p_pel
        swing_dir = 1.0 if float(np.dot(v_pos, away)) >= 0.0 else -1.0
        # Respect asymmetric hinge limits if any exist
        if swing_dir > 0.0 and door.q_max < 0.25 and door.q_min < -0.5:
            swing_dir = -1.0
        elif swing_dir < 0.0 and door.q_min > -0.25 and door.q_max > 0.5:
            swing_dir = 1.0
        self._door_push_sign = swing_dir
        if abs(cur_q) > 0.55:
            self._door_target_q = 0.0
        else:
            self._door_target_q = float(np.clip(swing_dir * 1.65, door.q_min + 0.1, door.q_max - 0.1))
        self.mode = "REACHING"
        self._mode_timer = 0.0
        self._door_cooldown[door.name] = self._sim_time + 4.5
        tag = ("2-Hand Auto-door" if rifle_slung else "Auto-door") if auto else "Manual"
        print(
            f"[Offhand:{tag}] {'Both hands' if rifle_slung else 'Left hand'} engaging physical push -> {door.name} "
            f"(dist={dist:.2f}m, target={math.degrees(self._door_target_q):+.0f}deg)",
            flush=True,
        )
        return self.mode

    @staticmethod
    def _crate_near_face(
        mj_data: mujoco.MjData, crate: MovableCrateInfo, pel_pos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return `(face_center_xy, push_dir_xy, lat_dir_xy, face_dist_m)` for a movable crate."""
        c_pos = mj_data.xpos[crate.body_id]
        R_c = mj_data.xmat[crate.body_id].reshape(3, 3)
        rel_w = pel_pos[:2] - c_pos[:2]
        rel_l = R_c[:2, :2].T @ rel_w
        nx_ratio = abs(rel_l[0]) / max(crate.half_x, 1e-4)
        ny_ratio = abs(rel_l[1]) / max(crate.half_y, 1e-4)
        if nx_ratio >= ny_ratio:
            sgn = 1.0 if rel_l[0] >= 0.0 else -1.0
            face_n_l = np.array([sgn, 0.0], dtype=np.float64)
            half_ext = crate.half_x
        else:
            sgn = 1.0 if rel_l[1] >= 0.0 else -1.0
            face_n_l = np.array([0.0, sgn], dtype=np.float64)
            half_ext = crate.half_y
        # Outward normal from crate toward robot, and push direction into crate
        out_n_xy = R_c[:2, :2] @ face_n_l
        out_n_xy /= max(float(np.linalg.norm(out_n_xy)), 1e-6)
        push_dir_xy = -out_n_xy
        lat_xy = np.array([-push_dir_xy[1], push_dir_xy[0]], dtype=np.float64)
        face_center_xy = c_pos[:2] + out_n_xy * half_ext
        face_dist = float(np.dot(rel_w, out_n_xy) - half_ext)
        return face_center_xy, push_dir_xy, lat_xy, face_dist

    def check_auto_door(
        self,
        mj_data: mujoco.MjData,
        move_x: float,
        *,
        rifle_slung: bool = False,
        include_kick_doors: bool = False,
    ) -> bool:
        """Automatically engage pure-contact hand door-pushing or two-handed crate pushing."""
        if not self.auto_open_doors or self._pelvis_body_id < 0:
            return False
        if move_x <= 0.10:
            with self._lock:
                if self.mode == "PUSHING_CRATE":
                    self.mode = "GRIPPED"
                    self._active_crate = None
                    self._dual_arm_active = False
            return False
        with self._lock:
            if self.mode == "PUSHING_CRATE":
                if not rifle_slung or self._active_crate is None:
                    self.mode = "GRIPPED"
                    self._active_crate = None
                    self._dual_arm_active = False
                return False
            if self.mode != "GRIPPED":
                return False
            self._capture_handguard_ref(mj_data)
            pel_pos = mj_data.xpos[self._pelvis_body_id]
            pel_xy = pel_pos[:2]
            R_p = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
            fwd_xy = R_p[:2, 0]
            fwd_xy = fwd_xy / max(float(np.linalg.norm(fwd_xy)), 1e-6)

            for door in self.doors:
                if (not include_kick_doors) and door.is_kick_door:
                    continue
                if self._sim_time < self._door_cooldown.get(door.name, 0.0):
                    continue
                cur_q = float(mj_data.qpos[door.qpos_adr])
                if abs(cur_q) >= 0.55:
                    continue  # already open!
                if door.handle_pos_site >= 0 or door.handle_neg_site >= 0:
                    sid_z = door.handle_pos_site if door.handle_pos_site >= 0 else door.handle_neg_site
                    if abs(float(mj_data.site_xpos[sid_z][2]) - float(pel_pos[2])) > 1.0:
                        continue  # door on another floor (multi-level maps): handle not at hand height
                hsite = door.handle_neg_site if door.handle_neg_site >= 0 else door.handle_pos_site
                best_d = 999.0
                for sid in (door.handle_pos_site, door.handle_neg_site):
                    if sid >= 0:
                        d_s = float(np.linalg.norm(mj_data.site_xpos[sid][:2] - pel_xy))
                        if d_s < best_d:
                            best_d = d_s
                            hsite = sid
                p_hinge = mj_data.xpos[door.body_id][:2]
                R_d = mj_data.xmat[door.body_id].reshape(3, 3)
                p_handle = (
                    mj_data.site_xpos[hsite][:2]
                    if hsite >= 0
                    else (p_hinge + R_d[:2, 0] * 1.15)
                )
                door_mid = 0.5 * (p_hinge + p_handle)
                vec_mid = door_mid - pel_xy
                dist_mid = float(np.linalg.norm(vec_mid))
                dist_eff = min(best_d, dist_mid)
                max_engage = 1.15 if rifle_slung else 1.45
                if dist_eff > max_engage:
                    continue
                facing = float(np.dot(fwd_xy, vec_mid / max(dist_mid, 1e-6)))
                if facing < 0.35:
                    continue
                self._start_door_action_locked(mj_data, door, hsite, dist_eff, auto=True, rifle_slung=rifle_slung)
                return True

            # In GENERAL (rifle-slung) mode, walking into a movable tactical crate engages 2-handed physical pushing!
            if rifle_slung and self.movable_crates and move_x > 0.20:
                pel_z = float(pel_pos[2])
                for crate in self.movable_crates:
                    if self._sim_time < self._door_cooldown.get(crate.name, 0.0):
                        continue
                    c_pos = mj_data.xpos[crate.body_id]
                    if abs(c_pos[2] - (pel_z - 0.74 + crate.half_z)) > 0.50:
                        continue
                    _, push_dir_xy, _, face_dist = self._crate_near_face(mj_data, crate, pel_pos)
                    if face_dist > 0.90:
                        continue
                    facing = float(np.dot(fwd_xy, push_dir_xy))
                    if facing < 0.50:
                        continue
                    self._active_crate = crate
                    self._active_door = None
                    self._dual_arm_active = True
                    self._left_q_target = mj_data.qpos[self._qpos_adr].copy()
                    self._right_q_target = mj_data.qpos[self._rqpos_adr].copy()
                    self.mode = "PUSHING_CRATE"
                    self._mode_timer = 0.0
                    print(f"[Offhand:2-Hand] Engaging physical crate push -> {crate.name}", flush=True)
                    return True
        return False

    def door_approach_speed_cap(self, mj_data: mujoco.MjData) -> float | None:
        """Maintain firm walking pace into the door until it swings past 60 deg, or pace crate pushing."""
        with self._lock:
            if self.mode == "PUSHING_CRATE" and self._active_crate is not None:
                return 0.55
            if self.mode not in ("REACHING", "ACTUATING") or self._active_door is None:
                return None
            cur_q = abs(float(mj_data.qpos[self._active_door.qpos_adr]))
            if cur_q >= 1.05:
                return None  # Door is >60 deg open — clear to stride through at full speed!
            pel_xy = mj_data.xpos[self._pelvis_body_id][:2]
            p_hinge = mj_data.xpos[self._active_door.body_id][:2]
            R_d = mj_data.xmat[self._active_door.body_id].reshape(3, 3)
            # Perpendicular distance to the door panel plane
            leaf_dir = R_d[:2, 0]
            rel = pel_xy - p_hinge
            proj_along = float(np.dot(rel, leaf_dir))
            nearest_pt = p_hinge + leaf_dir * float(np.clip(proj_along, 0.2, 1.35))
            perp_dist = float(np.linalg.norm(pel_xy - nearest_pt))
            if self.mode == "ACTUATING":
                return 0.52 if perp_dist < 1.15 else 0.65
            if perp_dist < 1.15:
                return 0.50
            if perp_dist < 1.75:
                return 0.65
            return None

    def find_nearest_barrier(
        self, mj_data: mujoco.MjData, max_dist_m: float = 1.30
    ) -> tuple[VaultBarrierInfo | None, float, float, float]:
        """Find closest waist-high vaultable barrier directly ahead of G1.

        Returns `(barrier, face_dist_m, s_cross_sign, s_along)`.
        """
        if not self.barriers or self._pelvis_body_id < 0:
            return None, 999.0, 1.0, 0.0
        pel_xy = mj_data.xpos[self._pelvis_body_id][:2]
        pel_z = float(mj_data.xpos[self._pelvis_body_id][2])
        R_p = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
        fwd_xy = R_p[:2, 0]
        fwd_xy = fwd_xy / max(float(np.linalg.norm(fwd_xy)), 1e-6)

        best: VaultBarrierInfo | None = None
        best_dist = float(max_dist_m)
        best_sign = 1.0
        best_along = 0.0
        for b in self.barriers:
            if abs((pel_z - 0.74) - b.base_z) > 0.55:
                continue  # different floor level
            rel = pel_xy - b.center_xy
            s_cross = float(np.dot(rel, b.axis_u))
            s_along = float(np.dot(rel, b.axis_v))
            if abs(s_along) > (b.half_width - 0.10):
                continue
            face_d = abs(s_cross) - b.half_thick
            if face_d < -0.05 or face_d > best_dist:
                continue
            # Direction straight across barrier from G1's side to far side
            cross_sign = -1.0 if s_cross >= 0.0 else 1.0
            cross_dir = cross_sign * b.axis_u
            if float(np.dot(fwd_xy, cross_dir)) < 0.42:
                continue
            best = b
            best_dist = max(0.0, face_d)
            best_sign = cross_sign
            best_along = s_along
        return best, best_dist, best_sign, best_along

    def trigger_interact(
        self,
        mj_data: mujoco.MjData,
        *,
        fallback_target_w: np.ndarray | None = None,
    ) -> str:
        """Manual off-hand interact (RMB/Tab): close/open nearest hinged door, or free-reach toward crosshair."""
        with self._lock:
            self._capture_handguard_ref(mj_data)
            if self.mode != "GRIPPED":
                self.mode = "RETURNING"
                self._mode_timer = 0.0
                self._active_door = None
                return self.mode

            door, hsite, dist = self.find_nearest_door(mj_data, max_dist_m=1.75)
            if door is not None and (hsite >= 0 or door.body_id >= 0):
                return self._start_door_action_locked(mj_data, door, hsite, dist, auto=False)

            self._left_q_target = mj_data.qpos[self._qpos_adr].copy()
            if fallback_target_w is not None and self._lsh_body_id >= 0:
                sh_pos = mj_data.xpos[self._lsh_body_id]
                vec = np.asarray(fallback_target_w, dtype=np.float64) - sh_pos
                nrm = float(np.linalg.norm(vec))
                reach_d = min(0.54, max(0.30, nrm))
                self._free_target_w = sh_pos + (vec / max(nrm, 1e-6)) * reach_d
            elif self._pelvis_body_id >= 0:
                R_p = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
                self._free_target_w = mj_data.xpos[self._lsh_body_id] + R_p[:, 0] * 0.46 + R_p[:, 1] * 0.08
            self._active_door = None
            self.mode = "FREE_REACH"
            self._mode_timer = 0.0
            print("[Offhand] Left hand detaching from C-clamp -> free-hand reach/push", flush=True)
            return self.mode

    def _clamp_arm_reach(
        self,
        mj_data: mujoco.MjData,
        raw_target_w: np.ndarray,
        *,
        max_reach_m: float = 0.56,
        min_reach_m: float = 0.18,
        sh_body_id: int | None = None,
    ) -> np.ndarray:
        """Clamp target within anatomical shoulder reach without adding artificial contactless standoff."""
        sid = self._lsh_body_id if sh_body_id is None else sh_body_id
        if sid < 0:
            return raw_target_w
        sh_pos = mj_data.xpos[sid]
        vec = raw_target_w - sh_pos
        dist = float(np.linalg.norm(vec))
        if dist < 1e-5:
            return raw_target_w
        desired_d = min(max_reach_m, max(min_reach_m, dist))
        return sh_pos + (vec / dist) * desired_d

    def _compute_door_push_targets(
        self,
        mj_data: mujoco.MjData,
        door: HingedDoorInfo,
        hsite: int,
        penetration_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute left & right world palm targets directly INTO the door panel push-zone."""
        p_hinge = mj_data.xpos[door.body_id][:2]
        R_d = mj_data.xmat[door.body_id].reshape(3, 3)
        leaf_dir = R_d[:2, 0]
        leaf_dir /= max(float(np.linalg.norm(leaf_dir)), 1e-6)
        pel_pos = mj_data.xpos[self._pelvis_body_id]

        if hsite >= 0:
            h_xyz = mj_data.site_xpos[hsite]
            r_handle = max(0.60, float(np.dot(h_xyz[:2] - p_hinge, leaf_dir)))
            raw_z = float(h_xyz[2])
        else:
            r_handle = 1.25
            raw_z = 0.98

        # Bias push point laterally toward G1's shoulder projection for reliable palm contact.
        lsh_xy = mj_data.xpos[self._lsh_body_id][:2] if self._lsh_body_id >= 0 else pel_pos[:2]
        rsh_xy = mj_data.xpos[self._rsh_body_id][:2] if self._rsh_body_id >= 0 else pel_pos[:2]
        r_proj_l = float(np.dot(lsh_xy - p_hinge, leaf_dir))
        r_proj_r = float(np.dot(rsh_xy - p_hinge, leaf_dir))
        if self._dual_arm_active:
            side_sign = 1.0 if r_proj_l >= r_proj_r else -1.0
            r_push_l = float(np.clip(r_proj_l + 0.05 * side_sign, 0.35 * r_handle, 0.95 * r_handle))
            r_push_r = float(np.clip(r_proj_r - 0.05 * side_sign, 0.35 * r_handle, 0.95 * r_handle))
        else:
            r_push_l = float(np.clip(r_proj_l + 0.14, 0.58 * r_handle, 0.94 * r_handle))
            r_push_r = float(np.clip(r_proj_r - 0.04, 0.35 * r_handle, 0.92 * r_handle))

        # Push normal follows the active swing direction (away from G1)
        push_n = self._door_push_sign * R_d[:2, 1]
        push_n /= max(float(np.linalg.norm(push_n)), 1e-6)
        self._last_push_dir_xy = push_n.copy()

        push_z = float(np.clip(raw_z, pel_pos[2] + 0.12, pel_pos[2] + 0.34))
        p_panel_l = p_hinge + leaf_dir * r_push_l + push_n * penetration_m
        p_panel_r = p_hinge + leaf_dir * r_push_r + push_n * penetration_m

        l_raw = np.array([p_panel_l[0], p_panel_l[1], push_z], dtype=np.float64)
        r_raw = np.array([p_panel_r[0], p_panel_r[1], push_z], dtype=np.float64)
        return (
            self._clamp_arm_reach(mj_data, l_raw, max_reach_m=0.57, sh_body_id=self._lsh_body_id),
            self._clamp_arm_reach(mj_data, r_raw, max_reach_m=0.57, sh_body_id=self._rsh_body_id),
        )

    def _solve_ik_step(
        self,
        mj_data: mujoco.MjData,
        target_w: np.ndarray,
        dt: float,
        *,
        gain: float = 10.5,
        damping: float = 0.14,
        max_qdot: float = 2.8,
    ) -> float:
        """Advance 7-DOF left-arm target toward `target_w` via anti-windup damped least-squares IK."""
        palm_w = self._left_palm_pos(mj_data)
        err = target_w - palm_w
        err_norm = float(np.linalg.norm(err))
        if err_norm > 0.24:
            err = err * (0.24 / err_norm)

        mujoco.mj_jac(self.mj_model, mj_data, self._jacp, self._jacr, palm_w, self._lhand_body_id)
        J = self._jacp[:, self._dof_adr]  # (3, 7)
        JJt = J @ J.T + (damping * damping) * np.eye(3, dtype=np.float64)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(3, dtype=np.float64))  # (7, 3)
        q_cur = mj_data.qpos[self._qpos_adr]
        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq_null = np.array([1.4, 1.4, 1.4, 1.4, 2.8, 2.8, 2.8], dtype=np.float64) * (_LEFT_ARM_NULLSPACE_Q7 - q_cur)
        q_dot = gain * (J_pinv @ err) + null_proj @ dq_null
        q_dot = np.clip(q_dot, -max_qdot, max_qdot)

        lq_low = self._q_low + 0.05
        lq_low[1] = max(lq_low[1], 0.18 if self._dual_arm_active else 0.05)
        cand = np.clip(self._left_q_target + q_dot * dt, lq_low, self._q_high - 0.05)
        self._left_q_target = np.clip(cand, q_cur - 0.30, q_cur + 0.30)
        return err_norm

    def _solve_right_ik_step(
        self,
        mj_data: mujoco.MjData,
        target_w: np.ndarray,
        dt: float,
        *,
        gain: float = 10.5,
        damping: float = 0.14,
        max_qdot: float = 2.8,
    ) -> float:
        """Advance 7-DOF right-arm target toward `target_w` via anti-windup damped least-squares IK."""
        palm_w = self._right_palm_pos(mj_data)
        err = target_w - palm_w
        err_norm = float(np.linalg.norm(err))
        if err_norm > 0.24:
            err = err * (0.24 / err_norm)

        mujoco.mj_jac(self.mj_model, mj_data, self._jacp, self._jacr, palm_w, self._rhand_body_id)
        J = self._jacp[:, self._rdof_adr]  # (3, 7)
        JJt = J @ J.T + (damping * damping) * np.eye(3, dtype=np.float64)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(3, dtype=np.float64))  # (7, 3)
        q_cur = mj_data.qpos[self._rqpos_adr]
        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq_null = np.array([1.4, 1.4, 1.4, 1.4, 2.8, 2.8, 2.8], dtype=np.float64) * (_RIGHT_ARM_NULLSPACE_Q7 - q_cur)
        q_dot = gain * (J_pinv @ err) + null_proj @ dq_null
        q_dot = np.clip(q_dot, -max_qdot, max_qdot)

        rq_high = self._rq_high - 0.05
        rq_high[1] = min(rq_high[1], -0.18)  # Prevent right_shoulder_roll from adducting into torso
        cand = np.clip(self._right_q_target + q_dot * dt, self._rq_low + 0.05, rq_high)
        self._right_q_target = np.clip(cand, q_cur - 0.30, q_cur + 0.30)
        return err_norm

    def _set_hand_open(self, side: str, want_open: bool) -> None:
        """Swap the visual hand set (curled grip <-> open palm); visual only, colliders are unchanged."""
        if self._hand_open[side] == want_open or not self._hand_geoms[side]["hopen"]:
            return
        self._hand_open[side] = want_open
        for gid in self._hand_geoms[side]["hgrip"]:
            self.mj_model.geom_rgba[gid, 3] = 0.0 if want_open else 1.0
        for gid in self._hand_geoms[side]["hopen"]:
            self.mj_model.geom_rgba[gid, 3] = 1.0 if want_open else 0.0

    def _palm_push_ik(
        self,
        mj_data: mujoco.MjData,
        side: str,
        contact_w: np.ndarray,
        push_dir_xy: np.ndarray,
        dt: float,
        *,
        gain: float = 10.0,
        damping: float = 0.14,
        max_qdot: float = 2.5,
    ) -> float:
        """6-D damped least-squares IK on one 7-DOF arm PD target for a flat-palm push.

        Position: the palm-face point onto `contact_w`. Orientation: the palm normal along the (horizontal)
        push direction and the fingers up, tilted outward, orthogonal to the push. Returns position error [m].
        """
        left = side == "left"
        bid = self._lhand_body_id if left else self._rhand_body_id
        qadr = self._qpos_adr if left else self._rqpos_adr
        dadr = self._dof_adr if left else self._rdof_adr
        if bid < 0:
            return 0.0
        R = mj_data.xmat[bid].reshape(3, 3)
        p = mj_data.xpos[bid] + R @ self._palm_face_local[side]
        err_p = contact_w - p
        ep = float(np.linalg.norm(err_p))
        if ep > 0.24:
            err_p = err_p * (0.24 / ep)

        push = np.array([push_dir_xy[0], push_dir_xy[1], 0.0], dtype=np.float64)
        push /= max(float(np.linalg.norm(push)), 1e-6)
        if self._pelvis_body_id >= 0:
            lat = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)[:, 1].copy()
        else:
            lat = np.array([-push[1], push[0], 0.0])
        out_lat = lat if left else -lat
        # Fingers up (tilted outward) at chest height; the lower the contact is below the shoulder, the more
        # the fingers turn outward (pushing a waist-high crate like a car: palms flat, fingers out).
        a = self.palm_push_finger_out_rad
        sh_id = self._lsh_body_id if left else self._rsh_body_id
        if sh_id >= 0:
            drop = float(mj_data.xpos[sh_id][2] - contact_w[2])
            a = float(np.clip(a + 1.6 * (drop - 0.25), a, 1.15))
        f = math.cos(a) * np.array([0.0, 0.0, 1.0]) + math.sin(a) * out_lat
        f -= float(np.dot(f, push)) * push
        f /= max(float(np.linalg.norm(f)), 1e-6)
        R_des = np.empty((3, 3), dtype=np.float64)
        R_des[:, 0] = f
        R_des[:, 1] = self._palm_normal_sign[side] * push  # palm normal = sign * y_wrist  ->  y_wrist
        R_des[:, 2] = np.cross(R_des[:, 0], R_des[:, 1])
        err_r = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
        er = float(np.linalg.norm(err_r))
        if er > 0.6:
            err_r = err_r * (0.6 / er)

        w = self.palm_push_rot_weight
        mujoco.mj_jac(self.mj_model, mj_data, self._jacp, self._jacr, p, bid)
        J = np.vstack([self._jacp[:, dadr], w * self._jacr[:, dadr]])  # (6, 7)
        e = np.concatenate([err_p, w * err_r])
        JJt = J @ J.T + (damping * damping) * np.eye(6, dtype=np.float64)
        J_pinv = J.T @ np.linalg.solve(JJt, np.eye(6, dtype=np.float64))
        q_cur = mj_data.qpos[qadr]
        q_null = _LEFT_ARM_NULLSPACE_Q7 if left else _RIGHT_ARM_NULLSPACE_Q7
        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq_null = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64) * (q_null - q_cur)
        q_dot = np.clip(gain * (J_pinv @ e) + null_proj @ dq_null, -max_qdot, max_qdot)

        if left:
            lo = self._q_low + 0.05
            lo[1] = max(lo[1], 0.18 if self._dual_arm_active else 0.05)
            cand = np.clip(self._left_q_target + q_dot * dt, lo, self._q_high - 0.05)
            self._left_q_target = np.clip(cand, q_cur - 0.30, q_cur + 0.30)
        else:
            hi = self._rq_high - 0.05
            hi[1] = min(hi[1], -0.18)  # keep right_shoulder_roll from adducting into the torso
            cand = np.clip(self._right_q_target + q_dot * dt, self._rq_low + 0.05, hi)
            self._right_q_target = np.clip(cand, q_cur - 0.30, q_cur + 0.30)
        return float(np.linalg.norm(contact_w - p))

    def step_upper_override(
        self,
        mj_data: mujoco.MjData,
        upper_target_17: np.ndarray,
        sim_dt: float,
        *,
        rifle_slung: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Arm override (see `_step_upper_override_impl`) + open-palm / grip hand visuals per mode."""
        out = self._step_upper_override_impl(mj_data, upper_target_17, sim_dt, rifle_slung=rifle_slung)
        pushing = self.mode in ("REACHING", "ACTUATING", "PUSHING_CRATE", "FREE_REACH")
        self._set_hand_open("left", pushing)
        self._set_hand_open("right", pushing and self._dual_arm_active)
        return out

    def _step_upper_override_impl(
        self,
        mj_data: mujoco.MjData,
        upper_target_17: np.ndarray,
        sim_dt: float,
        *,
        rifle_slung: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Update 1-arm (COMBAT) or 2-arm (GENERAL/SLUNG) pure-contact manipulation (zero external forces)."""
        with self._lock:
            self._sim_time += sim_dt
            self._capture_handguard_ref(mj_data)

            if self.mode == "GRIPPED":
                self._high_port_blend *= math.exp(-8.0 * sim_dt)
                self._dual_arm_active = False
                if rifle_slung:
                    self._seating = False
                    if self._weld_eq_id >= 0:
                        mj_data.eq_active[self._weld_eq_id] = 0
                    return upper_target_17, True
                return self._seat_on_handguard(mj_data, upper_target_17, sim_dt)

            # Detach handguard weld whenever manipulating OR when rifle is slung on back
            if self._weld_eq_id >= 0:
                mj_data.eq_active[self._weld_eq_id] = 0

            self._mode_timer += sim_dt
            out = upper_target_17.copy()

            # Two-handed physical movable crate pushing in GENERAL (rifle-slung) mode (zero xfrc_applied!)
            if self.mode == "PUSHING_CRATE":
                crate = self._active_crate
                if (not rifle_slung) or crate is None or self._pelvis_body_id < 0:
                    self.mode = "GRIPPED"
                    self._active_crate = None
                    self._dual_arm_active = False
                    return upper_target_17, bool(rifle_slung)
                pel_pos = mj_data.xpos[self._pelvis_body_id]
                R_p = mj_data.xmat[self._pelvis_body_id].reshape(3, 3)
                fwd = R_p[:, 0]
                face_center_xy, push_dir_xy, lat_xy, face_dist = self._crate_near_face(mj_data, crate, pel_pos)
                facing = float(np.dot(fwd[:2] / max(float(np.linalg.norm(fwd[:2])), 1e-6), push_dir_xy))
                # Let go while the body re-aligns (planted palms + a turn command tip the robot over)
                if face_dist > 1.10 or facing < (0.60 if (self._mode_timer > 0.5 and not self.legacy_crate_push) else 0.25):
                    self.mode = "GRIPPED"
                    self._active_crate = None
                    self._dual_arm_active = False
                    return upper_target_17, True
                c_pos = mj_data.xpos[crate.body_id]
                # Palms on the upper front face (just under the top edge), not at hip height
                if self.legacy_crate_push:
                    push_z = float(np.clip(c_pos[2] + 0.28, pel_pos[2] - 0.06, pel_pos[2] + 0.06))
                else:
                    push_z = float(np.clip(c_pos[2] + crate.half_z - 0.05, pel_pos[2] - 0.06, pel_pos[2] + 0.12))
                # Pre-position palms symmetrically ahead of torso and press squarely into crate front face
                pen = 0.030 + 0.035 * min(1.0, self._mode_timer / 0.40)
                lat_offset = float(np.dot(pel_pos[:2] - face_center_xy, lat_xy))
                lat_clamped = float(np.clip(lat_offset, -0.22, 0.22))
                contact_center_xy = face_center_xy + lat_xy * lat_clamped + push_dir_xy * pen
                lat_w = np.array([lat_xy[0], lat_xy[1], 0.0], dtype=np.float64)
                l_raw = np.array([contact_center_xy[0], contact_center_xy[1], push_z], dtype=np.float64) + lat_w * 0.17
                r_raw = np.array([contact_center_xy[0], contact_center_xy[1], push_z], dtype=np.float64) - lat_w * 0.17
                l_tgt = self._clamp_arm_reach(mj_data, l_raw, max_reach_m=0.54, sh_body_id=self._lsh_body_id)
                r_tgt = self._clamp_arm_reach(mj_data, r_raw, max_reach_m=0.54, sh_body_id=self._rsh_body_id)
                if self.legacy_crate_push:
                    if self.legacy_crate_palm_orient:
                        fo0 = self.palm_push_finger_out_rad
                        self.palm_push_finger_out_rad = self.crate_push_finger_out_rad
                        self._palm_push_ik(mj_data, "left", l_tgt, push_dir_xy, sim_dt, gain=9.5, max_qdot=2.2)
                        self._palm_push_ik(mj_data, "right", r_tgt, push_dir_xy, sim_dt, gain=9.5, max_qdot=2.2)
                        self.palm_push_finger_out_rad = fo0
                    else:
                        self._solve_ik_step(mj_data, l_tgt, sim_dt, gain=9.5, max_qdot=2.2)
                        self._solve_right_ik_step(mj_data, r_tgt, sim_dt, gain=9.5, max_qdot=2.2)
                    out[3:10] = 0.55 * self._left_q_target + 0.45 * out[3:10]
                    out[10:17] = 0.55 * self._right_q_target + 0.45 * out[10:17]
                    if self._mode_timer > 1.0:
                        self._door_cooldown[crate.name] = self._sim_time + 1.4
                        self.mode = "GRIPPED"
                        self._active_crate = None
                        self._dual_arm_active = False
                        self._mode_timer = 0.0
                    return out, True
                fo0 = self.palm_push_finger_out_rad
                self.palm_push_finger_out_rad = self.crate_push_finger_out_rad  # low push: fingers out, palms flat
                self._palm_push_ik(mj_data, "left", l_tgt, push_dir_xy, sim_dt, gain=9.5, max_qdot=2.2)
                self._palm_push_ik(mj_data, "right", r_tgt, push_dir_xy, sim_dt, gain=9.5, max_qdot=2.2)
                self.palm_push_finger_out_rad = fo0
                # Shoulder/elbow: 55 % IK over the locomotion policy's own arm output (it balances with them);
                # wrists (roll/pitch/yaw): full IK -- they set the palm orientation and barely move the CoM.
                bl = np.array([0.55] * 4 + [1.0] * 3, dtype=np.float64)
                out[3:10] = bl * self._left_q_target + (1.0 - bl) * out[3:10]
                out[10:17] = bl * self._right_q_target + (1.0 - bl) * out[10:17]
                # Held pushes with short re-squaring gaps (lets the body re-align; no rapid jab cycle)
                if self._mode_timer > self.crate_push_max_s:
                    self._door_cooldown[crate.name] = self._sim_time + 0.35
                    self.mode = "GRIPPED"
                    self._active_crate = None
                    self._dual_arm_active = False
                    self._mode_timer = 0.0
                return out, True

            # Smooth high-port right-arm retention while opening doors in COMBAT mode only
            want_hp = 1.0 if ((not rifle_slung) and self.mode in ("REACHING", "ACTUATING")) else 0.0
            self._high_port_blend += (1.0 - math.exp(-10.0 * sim_dt)) * (want_hp - self._high_port_blend)
            if self._high_port_blend > 1e-3:
                hp = self._high_port_blend
                out[10] = float(np.clip(out[10] - 0.22 * hp, -2.2, 0.7))
                out[13] = float(np.clip(out[13] + 0.28 * hp, -0.5, 1.8))

            if self.mode == "REACHING":
                if self._active_door is None:
                    self.mode = "GRIPPED" if rifle_slung else "RETURNING"
                    self._mode_timer = 0.0
                else:
                    l_tgt, r_tgt = self._compute_door_push_targets(
                        mj_data, self._active_door, self._active_handle_site, penetration_m=0.02
                    )
                    pdir = self._last_push_dir_xy
                    dist = self._palm_push_ik(mj_data, "left", l_tgt, pdir, sim_dt, gain=9.5, max_qdot=2.4)
                    if rifle_slung:
                        self._palm_push_ik(mj_data, "right", r_tgt, pdir, sim_dt, gain=9.5, max_qdot=2.4)
                        out[3:10] = self._left_q_target
                        out[10:17] = self._right_q_target
                    else:
                        out[3:10] = self._left_q_target
                    p_hinge = mj_data.xpos[self._active_door.body_id][:2]
                    R_d = mj_data.xmat[self._active_door.body_id].reshape(3, 3)
                    leaf_dir = R_d[:2, 0]
                    pel_xy = mj_data.xpos[self._pelvis_body_id][:2]
                    proj_along = float(np.dot(pel_xy - p_hinge, leaf_dir))
                    nearest_pt = p_hinge + leaf_dir * float(np.clip(proj_along, 0.2, 1.35))
                    perp_dist = float(np.linalg.norm(pel_xy - nearest_pt))
                    if (perp_dist < 0.88 and dist < 0.18) or perp_dist < 0.74 or self._mode_timer > 1.80:
                        self.mode = "ACTUATING"
                        self._mode_timer = 0.0
                return out, True

            if self.mode == "ACTUATING":
                door = self._active_door
                if door is None:
                    self.mode = "GRIPPED" if rifle_slung else "RETURNING"
                    self._mode_timer = 0.0
                else:
                    # Ramp palm penetration smoothly into the door panel normal so real contact opens it cleanly
                    max_pen = 0.030 if rifle_slung else 0.050
                    pen = 0.025 + max_pen * min(1.0, self._mode_timer / 0.35)
                    l_tgt, r_tgt = self._compute_door_push_targets(
                        mj_data, door, self._active_handle_site, penetration_m=pen
                    )
                    pdir = self._last_push_dir_xy
                    self._palm_push_ik(mj_data, "left", l_tgt, pdir, sim_dt, gain=10.0, max_qdot=2.5)
                    if rifle_slung:
                        self._palm_push_ik(mj_data, "right", r_tgt, pdir, sim_dt, gain=10.0, max_qdot=2.5)
                        out[3:10] = self._left_q_target
                        out[10:17] = self._right_q_target
                    else:
                        out[3:10] = self._left_q_target

                    cur_q = float(mj_data.qpos[door.qpos_adr])
                    open_thresh = 1.05 if rifle_slung else 1.28
                    door_opened = abs(cur_q) >= open_thresh if abs(self._door_target_q) > 0.5 else (abs(cur_q) < 0.15)
                    q_err_final = abs(self._door_target_q - cur_q)
                    p_hinge = mj_data.xpos[door.body_id][:2]
                    R_d = mj_data.xmat[door.body_id].reshape(3, 3)
                    leaf_dir = R_d[:2, 0]
                    pel_xy = mj_data.xpos[self._pelvis_body_id][:2]
                    proj_along = float(np.dot(pel_xy - p_hinge, leaf_dir))
                    nearest_pt = p_hinge + leaf_dir * float(np.clip(proj_along, 0.2, 1.35))
                    perp_dist = float(np.linalg.norm(pel_xy - nearest_pt))
                    max_act_t = 1.40 if rifle_slung else 4.50
                    timed_out = (self._mode_timer > max_act_t) or (perp_dist > 1.65 and self._mode_timer > 1.0)
                    if door_opened or q_err_final < 0.18 or timed_out:
                        self.mode = "GRIPPED" if rifle_slung else "RETURNING"
                        self._mode_timer = 0.0
                        if rifle_slung:
                            self._door_cooldown[door.name] = self._sim_time + 2.5
                            self._active_door = None
                            self._dual_arm_active = False
                return out, True

            if self.mode == "FREE_REACH":
                self._solve_ik_step(mj_data, self._free_target_w, sim_dt, gain=11.0)
                if self._mode_timer > 0.90:
                    self.mode = "GRIPPED" if rifle_slung else "RETURNING"
                    self._mode_timer = 0.0
                out[3:10] = self._left_q_target
                return out, True

            # RETURNING (COMBAT mode only): guide left palm back onto M4A1 handguard & re-lock C-clamp!
            if rifle_slung:
                self.mode = "GRIPPED"
                self._active_door = None
                self._dual_arm_active = False
                return upper_target_17, True
            cclamp_q7 = out[3:10]
            blend = 1.0 - math.exp(-7.0 * sim_dt)
            self._left_q_target = (1.0 - blend) * self._left_q_target + blend * cclamp_q7
            q_err_norm = float(np.linalg.norm(mj_data.qpos[self._qpos_adr] - cclamp_q7))
            palm_close = True
            if self._handguard_rel_palm is not None and self._rifle_body_id >= 0:
                R_rif = mj_data.xmat[self._rifle_body_id].reshape(3, 3)
                hg_w = mj_data.xpos[self._rifle_body_id] + R_rif @ self._handguard_rel_palm
                palm_close = float(np.linalg.norm(self._left_palm_pos(mj_data) - hg_w)) < 0.065
            if (q_err_norm < 0.14 and palm_close and self._mode_timer > 0.25) or self._mode_timer > 1.15:
                # Hand back near the C-clamp: GRIPPED seats the palm and engages the weld only once seated
                # (no timeout force-lock, which used to yank the hand/rifle up to 0.7 m in one step).
                self.mode = "GRIPPED"
                self._mode_timer = 0.0
                self._active_door = None
                print("[Offhand] Left hand returned to M4A1 C-clamp handguard (seating)", flush=True)
                return self._seat_on_handguard(mj_data, upper_target_17, sim_dt)
            out[3:10] = self._left_q_target
            return out, True

