#!/usr/bin/env python3
"""Structured MuJoCo physics & physical-contact telemetry recorder for GNDM.

Tracks per-step zero-cheat-force invariants (`qfrc_applied`, `xfrc_applied`),
real 3D contact forces via `mujoco.mj_contactForce` (hand<->door, foot<->door,
hand<->crate), hinged door openings, movable crate displacements, robot fall
detection, and course waypoint traversal.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


@dataclass
class DoorTelemetryState:
    name: str
    is_kick_door: bool
    body_id: int
    joint_id: int
    qpos_adr: int
    geom_ids: set[int]
    max_abs_angle_rad: float = 0.0
    last_angle_rad: float = 0.0
    hand_max_force_n: float = 0.0
    hand_impulse_ns: float = 0.0
    foot_max_force_n: float = 0.0
    foot_impulse_ns: float = 0.0


@dataclass
class CrateTelemetryState:
    name: str
    body_id: int
    geom_ids: set[int]
    init_xy: np.ndarray | None = None
    max_displacement_m: float = 0.0
    last_displacement_m: float = 0.0
    hand_max_force_n: float = 0.0
    hand_impulse_ns: float = 0.0


class PhysicsTelemetryRecorder:
    """Step-level MuJoCo telemetry collector enforcing zero external cheat forces."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        fall_pelvis_z_m: float = 0.48,
        min_upright_zz: float = 0.35,
        waypoint_radius_m: float = 0.85,
    ) -> None:
        self.mj_model = mj_model
        self.fall_pelvis_z_m = float(fall_pelvis_z_m)
        self.min_upright_zz = float(min_upright_zz)
        self.waypoint_radius_m = float(waypoint_radius_m)

        self._pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        # Identify hand geoms (wrist_yaw_link + descendant hand links) & upper-limb geoms
        self.hand_geom_ids: set[int] = set()
        self.upper_limb_geom_ids: set[int] = set()
        self.foot_geom_ids: set[int] = set()
        self.lower_limb_geom_ids: set[int] = set()

        hand_body_ids: set[int] = set()
        upper_limb_body_ids: set[int] = set()
        foot_body_ids: set[int] = set()
        lower_limb_body_ids: set[int] = set()

        for bid in range(1, mj_model.nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if (
                bname in ("left_wrist_yaw_link", "right_wrist_yaw_link")
                or bname.startswith(("left_hand_", "right_hand_"))
            ):
                hand_body_ids.add(bid)
                upper_limb_body_ids.add(bid)
            elif any(
                k in bname
                for k in ("shoulder_", "elbow_", "wrist_roll_", "wrist_pitch_")
            ):
                upper_limb_body_ids.add(bid)
            if bname in ("left_ankle_roll_link", "right_ankle_roll_link"):
                foot_body_ids.add(bid)
                lower_limb_body_ids.add(bid)
            elif any(k in bname for k in ("hip_", "knee_", "ankle_pitch_")):
                lower_limb_body_ids.add(bid)

        # Every geom of the robot kinematic tree (pelvis root), for robot<->object penetration depth
        self.robot_geom_ids: set[int] = set()
        if self._pelvis_id >= 0:
            root = int(mj_model.body_rootid[self._pelvis_id])
            for gid in range(mj_model.ngeom):
                if int(mj_model.body_rootid[int(mj_model.geom_bodyid[gid])]) == root:
                    self.robot_geom_ids.add(gid)

        for gid in range(mj_model.ngeom):
            bid = int(mj_model.geom_bodyid[gid])
            if bid in hand_body_ids:
                self.hand_geom_ids.add(gid)
            if bid in upper_limb_body_ids:
                self.upper_limb_geom_ids.add(gid)
            if bid in foot_body_ids:
                self.foot_geom_ids.add(gid)
            if bid in lower_limb_body_ids:
                self.lower_limb_geom_ids.add(gid)

        # Discover hinged doors (`*_hinge`) and classify kick doors (`door_kick*`) vs hand doors
        self.doors: dict[str, DoorTelemetryState] = {}
        self._geom_to_door: dict[int, DoorTelemetryState] = {}
        for jid in range(mj_model.njnt):
            jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if not jname.endswith("_hinge"):
                continue
            door_name = jname[: -len("_hinge")]
            bid = int(mj_model.jnt_bodyid[jid])
            if bid < 0:
                continue
            door_bodies = {bid}
            for b in range(1, mj_model.nbody):
                p = int(mj_model.body_parentid[b])
                while p > 0:
                    if p == bid:
                        door_bodies.add(b)
                        break
                    p = int(mj_model.body_parentid[p])
            gids = {
                gid for gid in range(mj_model.ngeom) if int(mj_model.geom_bodyid[gid]) in door_bodies
            }
            is_kick = door_name.startswith("door_kick") or ("kick_door" in door_name)
            st = DoorTelemetryState(
                name=door_name,
                is_kick_door=is_kick,
                body_id=bid,
                joint_id=jid,
                qpos_adr=int(mj_model.jnt_qposadr[jid]),
                geom_ids=gids,
            )
            self.doors[door_name] = st
            for gid in gids:
                self._geom_to_door[gid] = st

        # Discover movable crates (`movable_crate*`)
        self.crates: dict[str, CrateTelemetryState] = {}
        self._geom_to_crate: dict[int, CrateTelemetryState] = {}
        for bid in range(1, mj_model.nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if not bname.startswith("movable_crate"):
                continue
            gids = {gid for gid in range(mj_model.ngeom) if int(mj_model.geom_bodyid[gid]) == bid}
            cst = CrateTelemetryState(name=bname, body_id=bid, geom_ids=gids)
            self.crates[bname] = cst
            for gid in gids:
                self._geom_to_crate[gid] = cst

        # Discover waypoint sites (`wp_*`)
        self._waypoint_sites: list[tuple[str, int]] = []
        for sid in range(mj_model.nsite):
            sname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if sname.startswith("wp_"):
                self._waypoint_sites.append((sname, sid))

        # Accumulated metrics
        self.steps: int = 0
        self.duration_s: float = 0.0
        self.max_abs_qfrc_applied: float = 0.0
        self.max_abs_xfrc_applied: float = 0.0
        self.cheat_force_step_violations: int = 0

        self.hand_door_max_force_n: float = 0.0
        self.hand_door_impulse_ns: float = 0.0
        self.hand_door_max_angle_rad: float = 0.0

        self.foot_door_max_force_n: float = 0.0
        self.foot_door_impulse_ns: float = 0.0
        self.foot_door_max_angle_rad: float = 0.0

        self.foot_any_door_max_force_n: float = 0.0
        self.hand_crate_max_force_n: float = 0.0
        self.max_robot_object_penetration_m: float = 0.0
        self.max_robot_object_penetration_pair: str = ""
        self.max_arm_object_penetration_m: float = 0.0
        self.hand_crate_impulse_ns: float = 0.0
        self.crate_max_displacement_m: float = 0.0

        self.min_pelvis_z_m: float = float("inf")
        self.fell: bool = False
        self.waypoints_reached: list[str] = []
        self._reached_wp_set: set[str] = set()

        self.shots_fired: int = 0
        self.targets_hit: int = 0  # impacts on named combat target plates
        self.bullet_impacts: int = 0  # all projectile impacts (targets, walls, floor)
        self.target_hit_names: list[str] = []
        self.completed: bool = False

        self._f6 = np.zeros(6, dtype=np.float64)

    def record_step(self, mj_data: mujoco.MjData, dt: float | None = None) -> None:
        """Record one simulation step of forces, contacts, kinematics, and waypoints."""
        step_dt = float(self.mj_model.opt.timestep) if dt is None else float(dt)
        self.steps += 1
        self.duration_s += step_dt

        # 1. Zero cheat-force check across every DOF & every body
        step_qfrc = float(np.max(np.abs(mj_data.qfrc_applied))) if self.mj_model.nv > 0 else 0.0
        step_xfrc = float(np.max(np.abs(mj_data.xfrc_applied))) if self.mj_model.nbody > 0 else 0.0
        if step_qfrc > self.max_abs_qfrc_applied:
            self.max_abs_qfrc_applied = step_qfrc
        if step_xfrc > self.max_abs_xfrc_applied:
            self.max_abs_xfrc_applied = step_xfrc
        if step_qfrc > 0.0 or step_xfrc > 0.0:
            self.cheat_force_step_violations += 1

        # 2. Scan active MuJoCo contacts for genuine hand/foot physical interaction
        f6 = self._f6
        ncon = int(mj_data.ncon)
        for i in range(ncon):
            c = mj_data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)

            # Robot <-> door / movable crate interpenetration depth (contact distance < 0)
            if (g1 in self.robot_geom_ids) != (g2 in self.robot_geom_ids):
                obj = g2 if g1 in self.robot_geom_ids else g1
                if obj in self._geom_to_door or obj in self._geom_to_crate:
                    pen = -float(c.dist)
                    rgeom = g1 if obj == g2 else g2
                    if rgeom in self.upper_limb_geom_ids and pen > self.max_arm_object_penetration_m:
                        self.max_arm_object_penetration_m = pen  # hands/arms (weld-snap signature)
                    if pen > self.max_robot_object_penetration_m:
                        self.max_robot_object_penetration_m = pen
                        rg = g1 if obj == g2 else g2
                        self.max_robot_object_penetration_pair = (
                            f"{mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, rg) or rg}"
                            f"<->{mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, obj) or obj}"
                            f"@{self.duration_s:.2f}s"
                        )

            # Check hand <-> door or foot <-> door
            door = self._geom_to_door.get(g1)
            other = g2
            if door is None:
                door = self._geom_to_door.get(g2)
                other = g1
            if door is not None:
                is_hand = other in self.hand_geom_ids
                is_foot = other in self.foot_geom_ids
                if is_hand or is_foot:
                    mujoco.mj_contactForce(self.mj_model, mj_data, i, f6)
                    fnorm = float(np.linalg.norm(f6[:3]))
                    if is_hand:
                        if fnorm > door.hand_max_force_n:
                            door.hand_max_force_n = fnorm
                        door.hand_impulse_ns += fnorm * step_dt
                        if not door.is_kick_door:
                            if fnorm > self.hand_door_max_force_n:
                                self.hand_door_max_force_n = fnorm
                            self.hand_door_impulse_ns += fnorm * step_dt
                    if is_foot:
                        if fnorm > door.foot_max_force_n:
                            door.foot_max_force_n = fnorm
                        door.foot_impulse_ns += fnorm * step_dt
                        if fnorm > self.foot_any_door_max_force_n:
                            self.foot_any_door_max_force_n = fnorm
                        if door.is_kick_door:
                            if fnorm > self.foot_door_max_force_n:
                                self.foot_door_max_force_n = fnorm
                            self.foot_door_impulse_ns += fnorm * step_dt
                    continue

            # Check hand <-> movable crate
            crate = self._geom_to_crate.get(g1)
            other = g2
            if crate is None:
                crate = self._geom_to_crate.get(g2)
                other = g1
            if crate is not None and other in self.hand_geom_ids:
                mujoco.mj_contactForce(self.mj_model, mj_data, i, f6)
                fnorm = float(np.linalg.norm(f6[:3]))
                if fnorm > crate.hand_max_force_n:
                    crate.hand_max_force_n = fnorm
                crate.hand_impulse_ns += fnorm * step_dt
                if fnorm > self.hand_crate_max_force_n:
                    self.hand_crate_max_force_n = fnorm
                self.hand_crate_impulse_ns += fnorm * step_dt

        # 3. Door joint angles
        for door in self.doors.values():
            ang = float(mj_data.qpos[door.qpos_adr])
            abs_ang = abs(ang)
            door.last_angle_rad = ang
            if abs_ang > door.max_abs_angle_rad:
                door.max_abs_angle_rad = abs_ang
            if door.is_kick_door:
                if abs_ang > self.foot_door_max_angle_rad:
                    self.foot_door_max_angle_rad = abs_ang
            else:
                if abs_ang > self.hand_door_max_angle_rad:
                    self.hand_door_max_angle_rad = abs_ang

        # 4. Crate displacements
        for crate in self.crates.values():
            xy = mj_data.xpos[crate.body_id][:2].copy()
            if crate.init_xy is None:
                crate.init_xy = xy
            disp = float(np.linalg.norm(xy - crate.init_xy))
            crate.last_displacement_m = disp
            if disp > crate.max_displacement_m:
                crate.max_displacement_m = disp
            if disp > self.crate_max_displacement_m:
                self.crate_max_displacement_m = disp

        # 5. Pelvis height, fall detection & waypoint tracking
        if self._pelvis_id >= 0:
            p_pos = mj_data.xpos[self._pelvis_id]
            pel_z = float(p_pos[2])
            if pel_z < self.min_pelvis_z_m:
                self.min_pelvis_z_m = pel_z
            upright_zz = float(mj_data.xmat[self._pelvis_id].reshape(3, 3)[2, 2])
            if pel_z < self.fall_pelvis_z_m or upright_zz < self.min_upright_zz:
                self.fell = True

            for wp_name, sid in self._waypoint_sites:
                if wp_name in self._reached_wp_set:
                    continue
                wp_xy = mj_data.site_xpos[sid][:2]
                if float(np.linalg.norm(p_pos[:2] - wp_xy)) <= self.waypoint_radius_m:
                    self._reached_wp_set.add(wp_name)
                    self.waypoints_reached.append(wp_name)

    def assert_zero_cheat_forces(self) -> None:
        if self.max_abs_qfrc_applied > 0.0 or self.max_abs_xfrc_applied > 0.0:
            raise AssertionError(
                f"Cheat external force violation detected: "
                f"max_abs_qfrc_applied={self.max_abs_qfrc_applied:.6g}, "
                f"max_abs_xfrc_applied={self.max_abs_xfrc_applied:.6g}"
            )

    def summary(self) -> dict[str, Any]:
        min_z = 0.0 if self.min_pelvis_z_m == float("inf") else self.min_pelvis_z_m
        return {
            "max_abs_qfrc_applied": self.max_abs_qfrc_applied,
            "max_abs_xfrc_applied": self.max_abs_xfrc_applied,
            "cheat_force_step_violations": self.cheat_force_step_violations,
            "hand_door_max_force_n": self.hand_door_max_force_n,
            "max_robot_object_penetration_m": self.max_robot_object_penetration_m,
            "max_robot_object_penetration_pair": self.max_robot_object_penetration_pair,
            "max_arm_object_penetration_m": self.max_arm_object_penetration_m,
            "hand_door_impulse_ns": self.hand_door_impulse_ns,
            "hand_door_max_angle_rad": self.hand_door_max_angle_rad,
            "foot_door_max_force_n": self.foot_door_max_force_n,
            "foot_door_impulse_ns": self.foot_door_impulse_ns,
            "foot_door_max_angle_rad": self.foot_door_max_angle_rad,
            "foot_any_door_max_force_n": self.foot_any_door_max_force_n,
            "hand_crate_max_force_n": self.hand_crate_max_force_n,
            "hand_crate_impulse_ns": self.hand_crate_impulse_ns,
            "crate_max_displacement_m": self.crate_max_displacement_m,
            "min_pelvis_z_m": min_z,
            "fell": self.fell,
            "waypoints_reached": list(self.waypoints_reached),
            "shots_fired": self.shots_fired,
            "targets_hit": self.targets_hit,
            "bullet_impacts": self.bullet_impacts,
            "target_hit_names": list(self.target_hit_names),
            "completed": self.completed,
            "duration_s": self.duration_s,
            "steps": self.steps,
            "doors": {
                name: {
                    "is_kick_door": d.is_kick_door,
                    "max_abs_angle_rad": d.max_abs_angle_rad,
                    "last_angle_rad": d.last_angle_rad,
                    "hand_max_force_n": d.hand_max_force_n,
                    "hand_impulse_ns": d.hand_impulse_ns,
                    "foot_max_force_n": d.foot_max_force_n,
                    "foot_impulse_ns": d.foot_impulse_ns,
                }
                for name, d in self.doors.items()
            },
            "crates": {
                name: {
                    "max_displacement_m": c.max_displacement_m,
                    "last_displacement_m": c.last_displacement_m,
                    "hand_max_force_n": c.hand_max_force_n,
                    "hand_impulse_ns": c.hand_impulse_ns,
                }
                for name, c in self.crates.items()
            },
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        return out_path
