#!/usr/bin/env python3
"""General Soldier Policy: autonomous combat executive for the GNDM Combat Obstacle Course.

A hierarchical policy for the Unitree G1 humanoid:

  * Low level (500/200 Hz actuator PD torques through `StairPolicyRouter`):
      - `COMBAT`  : 12-DOF unified RL locomotion (`gndm_unified`) + 17-DOF C-clamp M4A1 aiming,
                    one-handed physical door pushing via `OffhandManipulator` (palm contact).
      - `GENERAL` : 29-DOF athletic RL (`gndm_athletic`) with the rifle slung on the back:
                    hurdling, 2-tier crate climbing, ramps; two-handed physical crate pushing.
      - `KICK`    : 29-DOF physical foot-kick breaching RL skill (`gndm_soldier_kick`, trained with
                    mjlab tasks `GNDM-Soldier-Kick-G1-v0` (stage 1) + `GNDM-Soldier-Kick-Robust-G1-v0`
                    (stage 2 fine-tune)); the right foot physically strikes the kickplate.
  * High level (this module, 50 Hz): perception of named course features (waypoint sites,
    door hinges/kickplates, movable crate, target plates) from the MuJoCo model/state, a stage
    FSM, a line-following navigator that emits velocity commands, closed-loop rifle aiming
    using the true barrel frame, and BulletSystem projectile firing.

Hard physical-integrity rules (R1): this module NEVER writes `qfrc_applied`, `xfrc_applied`,
`qpos`, `qvel`, door/crate state, or joint limits. Every interaction with doors, crates and
the terrain happens through the robot's own actuators and MuJoCo contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import mujoco
import numpy as np


COURSE_WAYPOINTS: tuple[str, ...] = (
    "wp_start",
    "wp_hand_door",
    "wp_after_hand_door",
    "wp_obstacles",
    "wp_kick_door",
    "wp_after_kick_door",
    "wp_finish",
)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class StageRecord:
    name: str
    t_start: float
    t_end: float | None = None
    note: str = ""


@dataclass
class SoldierConfig:
    """Tunable executive parameters (all in SI units)."""

    walk_speed: float = 0.80          # normalized move_x (x 0.85 m/s max_lin_vel_x)
    approach_speed: float = 0.55
    line_gain: float = 1.4            # lateral error -> heading correction gain
    max_heading_corr: float = 0.45
    turn_gain: float = 1.6
    min_turn: float = 0.45
    aim_gain: float = 0.05            # closed-loop barrel aim trim integrator gain per 50 Hz tick
    aim_tol_rad: float = 0.020
    aim_fire_tol_rad: float = 0.035
    aim_pitch_bias: float = -0.55     # C-clamp stance barrel sits ~31 deg low at aim_pitch = 0
    aim_yaw_bias: float = -0.33       # ...and ~19 deg left of the pelvis heading at aim_yaw = 0
    aim_timeout_s: float = 4.0
    shots_per_target: int = 2
    shot_interval_s: float = 0.35
    crate_push_dist_m: float = 1.45   # how far to shove the movable crate out of the lane (+y)
    kick_standoff_m: float = 0.72     # pelvis -> kick target distance along course axis
    kick_target_lat_m: float = -0.16  # kick target lateral offset (right foot) in pelvis frame
    kick_target_z_m: float = 0.30     # strike height above floor (kickplate z in [0.11, 0.45])
    kick_target_depth_m: float = 0.12 # aim this far *through* the kickplate face
    kick_door_point_y: float = -0.35  # strike point along the door leaf (latch side) in world y
    max_kick_attempts: int = 4
    climb_lineup_gate_m: float = 2.50                 # line-up check this far before the first tier (sprint run-up)
    climb_lineup_tol_y: float = 0.15                  # |y| [m] required before the sprint step-up
    climb_lineup_tol_yaw: float = 0.25                # |yaw| [rad] (line-following steering itself needs ~0.2)
    climb_yaw_ff: float = -0.35                       # heading bias (rad) before the 0.76 m tier step-up
    climb_yaw_ff_window: tuple[float, float] = (-1.9, 0.2)  # x window of that bias relative to the top tier's -x edge
    stage_timeout_s: float = 45.0
    # KICK_ALIGN may need several back-off/re-approach cycles (~15 s each) with the athletic policy
    kick_align_timeout_s: float = 110.0
    kick_accept_ey_m: tuple[float, float] = (-0.26, 0.25)  # goal_y - p_y window keeping the strike on the kickplate
    kick_accept_yaw_rad: float = 0.35
    kick_entry_lane_y: float = -0.05                  # doorway centre line for walking through after the breach
    kick_creep_yaw_bias: float = 0.15                 # left bias while squaring up (cancels creep drift + stop transient)
    max_kick_realigns: int = 10


@dataclass
class _CourseMap:
    waypoints: dict[str, np.ndarray] = field(default_factory=dict)
    start_targets: list[tuple[str, int]] = field(default_factory=list)
    finish_targets: list[tuple[str, int]] = field(default_factory=list)
    hand_door_qadr: int = -1
    kick_door_qadr: int = -1
    kick_door_bid: int = -1
    kickplate_gid: int = -1
    crate_bid: int = -1
    crate_half_y: float = 0.52
    climb_exit_x: float = 25.0   # +x end of the climb crate's step-down (discovered from course_climb_crate_* geoms)
    climb_tier2_x: tuple[float, float] = (22.5, 23.9)  # x extent of the highest climb tier
    climb_start_x: float = 21.1  # -x edge of the first climb tier
    hurdle_x: tuple[float, float] = (14.09, 14.31)  # x extent of the hurdle (course_hurdle_* geoms)
    hurdle_half_y: float = 1.3


class GeneralSoldierPolicy:
    """Autonomous stage-based General Soldier executive for `combat_obstacle_course.xml`."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        router: Any,
        offhand: Any,
        bullets: Any,
        *,
        sim_dt: float,
        cfg: SoldierConfig | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.m = mj_model
        self.router = router
        self.offhand = offhand
        self.bullets = bullets
        self.dt = float(sim_dt)
        self.cfg = cfg or SoldierConfig()
        self.log = log
        self.decim = max(1, int(round(0.02 / self.dt)))
        self.pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.map = self._discover(mj_model)

        self.t = 0.0
        self._tick = 0
        self.stage = "SETTLE"
        self.stage_t0 = 0.0
        self.stage_log: list[StageRecord] = [StageRecord("SETTLE", 0.0)]
        self.done = False
        self.failed = False
        self.fail_reason = ""
        self.kick_attempts = 0
        self.kick_realigns = 0
        self.crate_reapproaches = 0
        self.kick_line_off = 0.0  # learned lateral offset of the creep line (compensates per-run creep drift)
        self.kick_log: list[dict[str, float]] = []
        self.shots_by_stage: dict[str, int] = {}

        # Command state fed to the router
        self._mx = 0.0
        self._my = 0.0
        self._turn = 0.0
        self._sprint = False
        self._aim_pitch = 0.0
        self._aim_yaw = 0.0
        self._jump = False

        # Stage-local scratch
        self._sv: dict[str, Any] = {}
        self._progress_ref = (0.0, None)

    # ------------------------------------------------------------------
    # Perception of the course (named MJCF entities)
    # ------------------------------------------------------------------
    @staticmethod
    def _discover(m: mujoco.MjModel) -> _CourseMap:
        cm = _CourseMap()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for sid in range(m.nsite):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
            if n.startswith("wp_"):
                cm.waypoints[n] = d.site_xpos[sid].copy()
        climb: list[tuple[float, float, float]] = []
        hurdle: list[tuple[float, float, float]] = []
        for gid in range(m.ngeom):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if n.startswith("course_hurdle") and int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                hurdle.append((float(m.geom_pos[gid][0]), float(m.geom_size[gid][0]), float(m.geom_size[gid][1])))
            if n.startswith(("target_plate_", "combat_target_")):
                (cm.finish_targets if "finish" in n else cm.start_targets).append((n, gid))
            if n.startswith("door_kick") and n.endswith("_kickplate"):
                cm.kickplate_gid = gid
            if n.startswith("course_climb_crate") and int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                climb.append((float(m.geom_pos[gid][0]), float(m.geom_size[gid][0]),
                              float(m.geom_pos[gid][2] + m.geom_size[gid][2])))
        if climb:
            cm.climb_exit_x = max(x + hx for x, hx, _top in climb)
            x2, hx2, _ = max(climb, key=lambda c: c[2])
            cm.climb_tier2_x = (x2 - hx2, x2 + hx2)
            cm.climb_start_x = min(x - hx for x, hx, _top in climb)
        if hurdle:
            cm.hurdle_x = (min(x - hx for x, hx, _ in hurdle), max(x + hx for x, hx, _ in hurdle))
            cm.hurdle_half_y = max(hy for _x, _hx, hy in hurdle)
        cm.start_targets.sort()
        cm.finish_targets.sort()
        for jid in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if n.startswith("door_hand") and n.endswith("_hinge") and cm.hand_door_qadr < 0:
                cm.hand_door_qadr = int(m.jnt_qposadr[jid])
            if n.startswith("door_kick") and n.endswith("_hinge") and cm.kick_door_qadr < 0:
                cm.kick_door_qadr = int(m.jnt_qposadr[jid])
                cm.kick_door_bid = int(m.jnt_bodyid[jid])
        for bid in range(m.nbody):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if n.startswith("movable_crate") and cm.crate_bid < 0:
                cm.crate_bid = bid
                for gid in range(m.ngeom):
                    if int(m.geom_bodyid[gid]) == bid and int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                        cm.crate_half_y = float(m.geom_size[gid][1])
                        break
        missing = [w for w in COURSE_WAYPOINTS if w not in cm.waypoints]
        if missing:
            raise ValueError(f"Scene is not a Combat Obstacle Course (missing waypoint sites: {missing})")
        if cm.kick_door_qadr < 0 or cm.hand_door_qadr < 0:
            raise ValueError("Scene is missing door_hand_* / door_kick_* hinges required by the course")
        return cm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _pose(self, d: mujoco.MjData) -> tuple[np.ndarray, float]:
        p = d.xpos[self.pelvis_id].copy()
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        return p, math.atan2(float(R[1, 0]), float(R[0, 0]))

    def _wp(self, name: str) -> np.ndarray:
        return self.map.waypoints[name]

    def _set_stage(self, name: str, note: str = "") -> None:
        if self.stage_log and self.stage_log[-1].t_end is None:
            self.stage_log[-1].t_end = self.t
        self.stage = name
        self.stage_t0 = self.t
        self._sv = {}
        self._progress_ref = (self.t, None)
        self.stage_log.append(StageRecord(name, self.t, note=note))
        self.log(f"[GeneralSoldier t={self.t:6.2f}s] -> {name}{(' (' + note + ')') if note else ''}")

    def _fail(self, reason: str) -> None:
        self.failed = True
        self.fail_reason = reason
        self._mx = self._my = self._turn = 0.0
        self.log(f"[GeneralSoldier t={self.t:6.2f}s] FAILED: {reason}")

    def _stage_time(self) -> float:
        return self.t - self.stage_t0

    def _stop(self) -> None:
        self._mx = 0.0
        self._my = 0.0
        self._turn = 0.0
        self._sprint = False

    def _face(self, yaw: float, yaw_des: float) -> float:
        err = _wrap(yaw_des - yaw)
        cmd = self.cfg.turn_gain * err
        # RL locomotion has a small yaw-rate deadband: keep at least min_turn while misaligned
        if abs(err) > 0.05:
            cmd = math.copysign(max(abs(cmd), self.cfg.min_turn), cmd)
        self._turn = float(np.clip(cmd, -1.0, 1.0))
        return err

    def _follow_line(
        self,
        d: mujoco.MjData,
        a_xy: np.ndarray,
        b_xy: np.ndarray,
        *,
        speed: float,
        sprint: bool = False,
        stop_dist: float = 0.15,
    ) -> float:
        """Follow the segment a->b; returns remaining along-track distance to b."""
        p, yaw = self._pose(d)
        ab = np.asarray(b_xy[:2], dtype=np.float64) - np.asarray(a_xy[:2], dtype=np.float64)
        L = float(np.linalg.norm(ab))
        u = ab / max(L, 1e-6)
        n = np.array([-u[1], u[0]])
        rel = p[:2] - np.asarray(a_xy[:2], dtype=np.float64)
        along = float(rel @ u)
        lat = float(rel @ n)
        remaining = L - along
        heading = math.atan2(u[1], u[0])
        corr = float(np.clip(-self.cfg.line_gain * lat, -self.cfg.max_heading_corr, self.cfg.max_heading_corr))
        yaw_err = self._face(yaw, heading + corr)
        if remaining <= stop_dist:
            self._mx = 0.0
            self._my = 0.0
            self._sprint = False
            return remaining
        align = max(0.0, math.cos(yaw_err)) ** 2
        self._mx = float(min(speed, 0.25 + 1.1 * remaining)) * align
        self._my = 0.0
        self._sprint = bool(sprint)
        return remaining

    def _goto(self, d: mujoco.MjData, goal_xy: np.ndarray, *, speed: float, tol: float = 0.12) -> float:
        """Walk to a point (heading toward it); returns distance."""
        p, yaw = self._pose(d)
        vec = np.asarray(goal_xy[:2], dtype=np.float64) - p[:2]
        dist = float(np.linalg.norm(vec))
        if dist <= tol:
            self._stop()
            return dist
        yaw_err = self._face(yaw, math.atan2(vec[1], vec[0]))
        align = max(0.0, math.cos(yaw_err)) ** 3
        self._mx = float(min(speed, 0.2 + 1.0 * dist)) * align
        self._my = 0.0
        self._sprint = False
        return dist

    def _hold_pose(self, d: mujoco.MjData, goal_xy: np.ndarray, yaw_des: float, *, max_v: float = 0.45,
                   min_v: float = 0.0) -> tuple[float, float, float]:
        """Fine omnidirectional station keeping at goal_xy with heading yaw_des (body-frame x/y commands)."""
        p, yaw = self._pose(d)
        e_w = np.asarray(goal_xy[:2], dtype=np.float64) - p[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        ex = c * e_w[0] + s * e_w[1]
        ey = -s * e_w[0] + c * e_w[1]
        yaw_err = self._face(yaw, yaw_des)
        self._mx = float(np.clip(1.5 * ex, -max_v, max_v))
        self._my = float(np.clip(1.8 * ey, -0.6, 0.6))
        if min_v > 0.0:
            # deadband compensation (the athletic policy ignores very small velocity commands)
            if 0.035 < abs(ex):
                self._mx = math.copysign(max(abs(self._mx), min_v), ex)
            else:
                self._mx = 0.0
            if 0.05 < abs(ey):
                self._my = math.copysign(max(abs(self._my), min_v), ey)
            else:
                self._my = 0.0
        self._sprint = False
        return ex, ey, yaw_err

    def _check_progress(self, d: mujoco.MjData, metric: float, *, window_s: float, min_gain: float) -> bool:
        """Return False if `metric` (to be decreased) has not improved by min_gain within window_s."""
        t_ref, m_ref = self._progress_ref
        if m_ref is None or metric < m_ref - min_gain:
            self._progress_ref = (self.t, metric)
            return True
        return (self.t - t_ref) <= window_s

    # ------------------------------------------------------------------
    # Combat: closed-loop aiming through the real barrel frame + projectile firing
    # ------------------------------------------------------------------
    def _aim_errors(self, d: mujoco.MjData, target_gid: int) -> tuple[float, float, float]:
        pos, fwd, _up, _right = self.bullets.get_muzzle_frame(d)
        tgt = d.geom_xpos[target_gid]
        v = tgt - pos
        yaw_t = math.atan2(v[1], v[0])
        pit_t = math.atan2(v[2], math.hypot(v[0], v[1]))
        yaw_f = math.atan2(fwd[1], fwd[0])
        pit_f = math.atan2(fwd[2], math.hypot(fwd[0], fwd[1]))
        return _wrap(yaw_t - yaw_f), pit_t - pit_f, float(np.linalg.norm(v))

    def _engage_targets(self, d: mujoco.MjData, targets: list[tuple[str, int]], tag: str) -> bool:
        """Sequentially aim at and fire on each target plate. Returns True when finished."""
        sv = self._sv
        if "idx" not in sv:
            sv.update(idx=0, phase="AIM", t_phase=self.t, shots=0, t_last_shot=-9.0)
        self._stop()
        p, yaw = self._pose(d)
        if sv["idx"] >= len(targets):
            self._aim_yaw *= 0.9
            self._aim_pitch *= 0.9
            return self.t - sv["t_phase"] > 0.8
        name, gid = targets[sv["idx"]]
        yaw_err, pit_err, _rng = self._aim_errors(d, gid)
        # Body heading tracks the target bearing so the waist/arm aim stays in its comfortable range
        tgt = d.geom_xpos[gid]
        yaw_to_tgt = math.atan2(tgt[1] - p[1], tgt[0] - p[0])
        body_err = _wrap(yaw_to_tgt - yaw)
        self._turn = float(np.clip(1.0 * body_err, -0.5, 0.5)) if abs(body_err) > 0.08 else 0.0
        if abs(body_err) > 0.25:
            # legs ignore small yaw-rate commands (deadband): with the waist/arm aim saturated the body must turn
            self._turn = math.copysign(max(abs(self._turn), 0.6), body_err)
        # Feed-forward aim (measured C-clamp stance barrel bias) + closed-loop barrel-frame trim.
        # Router convention: aim_pitch > 0 points the barrel DOWN, aim_yaw > 0 turns LEFT.
        mz = self.bullets.get_muzzle_frame(d)[0]
        horiz = math.hypot(tgt[0] - mz[0], tgt[1] - mz[1])
        yaw_ff = _wrap(yaw_to_tgt - yaw) + self.cfg.aim_yaw_bias
        pitch_ff = self.cfg.aim_pitch_bias - math.atan2(tgt[2] - mz[2], max(horiz, 0.5))
        if self.t - sv["t_phase"] > 0.30:
            sv["iy"] = float(np.clip(sv.get("iy", 0.0) + self.cfg.aim_gain * yaw_err, -0.40, 0.40))
            sv["ip"] = float(np.clip(sv.get("ip", 0.0) - self.cfg.aim_gain * pit_err, -0.40, 0.40))
        self._aim_yaw = float(np.clip(yaw_ff + sv.get("iy", 0.0), -0.52, 0.52))
        self._aim_pitch = float(np.clip(pitch_ff + sv.get("ip", 0.0), -0.62, 0.60))
        on_target = abs(yaw_err) < self.cfg.aim_tol_rad and abs(pit_err) < self.cfg.aim_tol_rad
        if sv["phase"] == "AIM":
            if (on_target and self.t - sv["t_phase"] > 0.5) or (self.t - sv["t_phase"] > self.cfg.aim_timeout_s):
                sv["phase"] = "FIRE"
                sv["t_phase"] = self.t
        elif sv["phase"] == "FIRE":
            fire_ok = abs(yaw_err) < self.cfg.aim_fire_tol_rad and abs(pit_err) < self.cfg.aim_fire_tol_rad
            if self.t - sv["t_last_shot"] >= self.cfg.shot_interval_s and fire_ok:
                self.bullets.spawn_shot(d)
                self.router.trigger_recoil_kick()
                sv["shots"] += 1
                sv["t_last_shot"] = self.t
                self.shots_by_stage[tag] = self.shots_by_stage.get(tag, 0) + 1
                self.log(
                    f"[GeneralSoldier t={self.t:6.2f}s] FIRE #{sv['shots']} at {name} "
                    f"(aim err yaw={math.degrees(yaw_err):+.2f} deg pitch={math.degrees(pit_err):+.2f} deg)"
                )
            if sv["shots"] == 0 and self.t - sv["t_phase"] > 5.0 and sv.get("reaims", 0) < 3:
                # never got a clean firing solution on this plate: re-aim (keep the integrators) instead of skipping
                sv["reaims"] = sv.get("reaims", 0) + 1
                sv["phase"] = "AIM"
                sv["t_phase"] = self.t
            elif sv["shots"] >= self.cfg.shots_per_target or self.t - sv["t_phase"] > 5.0:
                sv["reaims"] = 0
                sv["idx"] += 1
                sv["phase"] = "AIM"
                sv["t_phase"] = self.t
                sv["shots"] = 0
                sv["iy"] = 0.0
                sv["ip"] = 0.0
        return False

    # ------------------------------------------------------------------
    # Main 50 Hz executive tick
    # ------------------------------------------------------------------
    def step(self, d: mujoco.MjData) -> None:
        """Advance the executive by one physics step (commands are refreshed at 50 Hz)."""
        self.t += self.dt
        self._tick += 1
        if self.done or self.failed:
            self._stop()
            self._push_commands()
            return
        if self._tick % self.decim != 0:
            return
        try:
            self._update(d)
        except Exception as exc:  # pragma: no cover - defensive: report instead of crashing the rollout
            self._fail(f"executive exception in {self.stage}: {exc!r}")
        limit = self.cfg.kick_align_timeout_s if self.stage == "KICK_ALIGN" else self.cfg.stage_timeout_s
        if (not self.done) and (not self.failed) and self._stage_time() > limit:
            self._fail(f"stage {self.stage} stalled (> {limit:.0f} s)")
        self._push_commands()

    def _push_commands(self) -> None:
        stand_h = float(self.router.router_cfg.get("stand_height_m", 0.74))
        self.router.update_perception(
            "FLAT",
            None,
            move_x=self._mx,
            move_y=self._my,
            turn=self._turn,
            sprint=self._sprint,
            stance_height=stand_h,
            aim_pitch=self._aim_pitch,
            aim_yaw=self._aim_yaw,
            rifle_hold=True,
            lean=0.0,
            jump=self._jump,
        )

    def _update(self, d: mujoco.MjData) -> None:
        cfg = self.cfg
        st = self.stage
        p, yaw = self._pose(d)
        r = self.router

        if st == "SETTLE":
            self._stop()
            if self._stage_time() > 1.2:
                self._set_stage("ENGAGE_START_TARGETS", f"{len(self.map.start_targets)} plates")
            return

        if st == "ENGAGE_START_TARGETS":
            if self._engage_targets(d, self.map.start_targets, "start"):
                self._set_stage("ADVANCE_TO_HAND_DOOR")
            return

        if st == "ADVANCE_TO_HAND_DOOR":
            self._aim_yaw *= 0.95
            self._aim_pitch *= 0.95
            a = self._sv.setdefault("a", p[:2].copy())
            rem = self._follow_line(d, a, self._wp("wp_hand_door"), speed=cfg.walk_speed, stop_dist=0.10)
            if rem < 0.35:
                self._set_stage("BREACH_HAND_DOOR", "COMBAT one-hand physical push")
            return

        if st == "BREACH_HAND_DOOR":
            a = self._wp("wp_hand_door")
            b = self._wp("wp_after_hand_door")
            rem = self._follow_line(d, a, b, speed=cfg.walk_speed, stop_dist=0.05)
            if not self._check_progress(d, rem, window_s=8.0, min_gain=0.10):
                self._fail("hand door breach stalled")
                return
            if rem < 0.30:
                q = abs(float(d.qpos[self.map.hand_door_qadr]))
                self._set_stage("ADVANCE_TO_OBSTACLES", f"door_hand |q|={q:.2f} rad")
            return

        if st == "ADVANCE_TO_OBSTACLES":
            rem = self._follow_line(d, self._wp("wp_after_hand_door"), self._wp("wp_obstacles"), speed=cfg.walk_speed, stop_dist=0.10)
            if rem < 0.30:
                self._set_stage("SLING_RIFLE", "COMBAT -> GENERAL")
            return

        if st == "SLING_RIFLE":
            self._stop()
            if self._stage_time() < 0.05:
                r.set_rifle_slung(True)
            if r.general_mode_ready and self._stage_time() > 0.8:
                self._set_stage("HURDLE")
            return

        if st == "HURDLE":
            a = self._wp("wp_obstacles")
            crate_x = float(d.xpos[self.map.crate_bid][0]) if self.map.crate_bid >= 0 else a[0] + 5.0
            b = np.array([crate_x - 1.6, 0.0])
            hx0, hx1 = self.map.hurdle_x
            # (R) recovery: stumbled into the hurdle at an angle / pinned against its end -> walk backward
            #     (steering back toward the axis), then re-approach centred and square (max 2 retries).
            ph = self._sv.get("hph", 0)
            if ph == 1:
                self._stop()
                self._face(yaw, float(np.clip(0.5 * p[1], -0.5, 0.5)))  # backing up with yaw<0 moves toward +y
                self._mx = -0.45
                if p[0] < hx0 - 1.6 or self.t - self._sv.get("ht", 0.0) > 8.0:
                    self._sv["hph"] = 2
                    self._sv["ht"] = self.t
                return
            if ph == 2:
                dist = self._goto(d, np.array([hx0 - 1.0, 0.0]), speed=0.45, tol=0.20)
                if dist <= 0.25 or self.t - self._sv.get("ht", 0.0) > 10.0:
                    self._sv["hph"] = 3
                    self._progress_ref = (self.t, None)
                return
            if p[0] < hx1 + 0.3 and not self._check_progress(d, -float(p[0]), window_s=4.0, min_gain=0.10):
                n_h = self._sv.get("h_retries", 0)
                if n_h < 2:
                    self._sv["h_retries"] = n_h + 1
                    self._sv["hph"] = 1
                    self._sv["ht"] = self.t
                    self.stage_t0 = self.t
                    self.log(f"[GeneralSoldier t={self.t:6.2f}s]    blocked at the hurdle ({p[0]:.2f},{p[1]:+.2f}) "
                             f"yaw={yaw:+.2f} -> back off & re-approach #{n_h + 1}")
                    return
            if ph == 3:
                a = np.array([hx0 - 1.0, 0.0])
            rem = self._follow_line(d, a, b, speed=cfg.walk_speed, stop_dist=0.10)
            if rem < 0.25:
                self._set_stage("CRATE_APPROACH", "flank movable crate")
            return

        if st == "CRATE_APPROACH":
            # Precise flanking maneuver in COMBAT (rifle drawn): crisp turning / station keeping.
            # Two-leg path keeps a safe 1 m berth from the crate corner.
            if self._stage_time() < 0.05:
                r.set_rifle_slung(False)
            c = d.xpos[self.map.crate_bid]
            lane_y = c[1] - self.map.crate_half_y - 1.20  # berth so the drawn rifle clears the crate while turning
            if self._stage_time() < 0.6 or ((not r.rifle_two_hand_ready) and self._stage_time() < 5.0):
                self._stop()
                return
            leg = self._sv.get("leg", 0)
            goal = np.array([c[0] - 1.25, lane_y]) if leg == 0 else np.array([c[0], lane_y])
            dist = self._goto(d, goal, speed=0.55, tol=0.15)
            if dist <= (0.20 if leg == 0 else 0.30):
                if leg == 0:
                    self._sv["leg"] = 1
                else:
                    self._set_stage("CRATE_FACE")
            return

        if st == "CRATE_FACE":
            c = d.xpos[self.map.crate_bid]
            goal = np.array([c[0], c[1] - self.map.crate_half_y - 1.20])
            ex, ey, yerr = self._hold_pose(d, goal, math.pi / 2.0, max_v=0.25, min_v=0.25)
            if ex < 0.0:
                self._mx = 0.0  # COMBAT cannot walk backward; being closer to the crate is fine (we push next)
            if abs(yerr) > 0.30:
                # big re-orientation: turn a little more gently (full-rate spins next to the crate tripped it once)
                self._turn = float(np.clip(self._turn, -0.8, 0.8))
            # facing the crate (+y), centred on it along x, and still on the -y side of it
            ok = abs(yerr) < 0.10 and abs(ey) < 0.32 and p[1] < c[1] - self.map.crate_half_y - 0.25
            self._sv["ok_t"] = (self._sv.get("ok_t", 0.0) + 0.02) if ok else 0.0
            too_close = p[1] > c[1] - self.map.crate_half_y - 0.45
            if self._sv["ok_t"] <= 0.3 and (self._stage_time() > 10.0 or (too_close and abs(ey) >= 0.32)) \
                    and self.crate_reapproaches < 3:
                # COMBAT strafes poorly: if the lateral offset will not close (or we crept up to the crate
                # off-centre), go around again via the flanking approach instead of stalling here
                self.crate_reapproaches += 1
                self._set_stage("CRATE_APPROACH", f"re-approach #{self.crate_reapproaches} (ey={ey:+.2f})")
                self._sv["redo"] = True
                return
            if self._sv["ok_t"] > 0.3:
                self._sv_crate_y0 = float(c[1])
                self._set_stage("CRATE_PUSH", "GENERAL two-hand physical shove out of the lane (+y)")
            return

        if st == "CRATE_PUSH":
            if self._stage_time() < 0.05:
                r.set_rifle_slung(True)
            c = d.xpos[self.map.crate_bid]
            y0 = getattr(self, "_sv_crate_y0", 0.0)
            pushed = float(c[1]) - y0
            if self._stage_time() < 0.7:
                self._stop()
                self._face(yaw, math.pi / 2.0)
                return
            a = np.array([c[0], p[1] - 0.5])
            b = np.array([c[0], p[1] + 2.0])
            self._follow_line(d, a, b, speed=0.60, stop_dist=0.0)
            lane_clear = float(c[1]) - self.map.crate_half_y >= 0.75  # crate's near face well clear of the y=0 lane
            if lane_clear or pushed >= cfg.crate_push_dist_m or p[1] > 1.0:
                self._set_stage("CRATE_CLEAR", f"crate shoved {pushed:.2f} m (now at y={float(c[1]):.2f})")
            elif not self._check_progress(d, -float(c[1]), window_s=10.0, min_gain=0.05):
                self._fail("crate push stalled")
            return

        if st == "CRATE_CLEAR":
            # Back off the crate (GENERAL), draw the rifle, re-face the course axis and rejoin the lane at y = 0
            # stand still (release the shove), draw the rifle, then back off in COMBAT
            if self._stage_time() < 0.8:
                self._stop()
                return
            # Back straight off the crate in GENERAL (athletic walks backward) so the rifle draw and the
            # off-hand re-grip happen >= 0.6 m clear of the crate (no hand/rifle-crate contact on the draw)
            if "backed" not in self._sv:
                c = d.xpos[self.map.crate_bid]
                clearance = float(c[1] - self.map.crate_half_y - p[1])
                if clearance < 1.0 and self._stage_time() < 7.0:
                    self._mx = -0.45
                    self._face(yaw, math.pi / 2)
                    return
                self._sv["backed"] = self.t
            if self.t - self._sv["backed"] < 0.8:
                self._stop()
                return
            if "drawn" not in self._sv:
                self._sv["drawn"] = self.t
                r.set_rifle_slung(False)
            if self.t - self._sv["drawn"] < 1.0:
                self._stop()
                return
            if self.t - self._sv["drawn"] < 2.2 or ((not r.rifle_two_hand_ready) and self.t - self._sv["drawn"] < 5.0):
                self._stop()
                return
            if "goal" not in self._sv:
                c = d.xpos[self.map.crate_bid]
                x_cap = self.map.climb_start_x - self.cfg.climb_lineup_gate_m  # climb run-up starts here
                self._sv["goal"] = np.array([min(max(c[0] + 1.6, p[0] + 0.8), x_cap), 0.0])
            goal = self._sv["goal"]
            if "reached" not in self._sv:
                dist = self._goto(d, goal, speed=0.55, tol=0.15)
                if dist <= 0.20:
                    self._sv["reached"] = self.t
                return
            ex, ey, yerr = self._hold_pose(d, self._sv["goal"], 0.0, max_v=0.3)
            if ex < 0.0:
                self._mx = 0.0  # COMBAT cannot walk backward
            # loose hand-off: CLIMB_CRATES runs its own centring line-up gate (GENERAL) before the sprint
            if (abs(yerr) < 0.08 and abs(ey) < 0.20) or (abs(yerr) < 0.15 and self.t - self._sv["reached"] > 6.0):
                self._set_stage("SLING_FOR_CLIMB", "COMBAT -> GENERAL")
            return

        if st == "SLING_FOR_CLIMB":
            self._stop()
            self._face(yaw, 0.0)
            if self._stage_time() < 0.05:
                r.set_rifle_slung(True)
            if r.general_mode_ready and self._stage_time() > 0.8:
                self._set_stage("CLIMB_CRATES", "2-tier climb + step-down (athletic RL)")
            return

        if st == "CLIMB_CRATES":
            # (R) recovery: slid off the side of the crate stack -> walk (car-like) back behind the line-up gate
            #     and redo the line-up + sprint (max 2 retries)
            if self._sv.get("retry", False):
                gate_x = self.map.climb_start_x - cfg.climb_lineup_gate_m
                tgt = np.array([gate_x - 1.0, 0.0])
                vec = tgt - p[:2]
                dist = float(np.linalg.norm(vec))
                yerr = self._face(yaw, math.atan2(vec[1], vec[0]))
                self._mx = 0.22 + 0.25 * max(0.0, math.cos(yerr))
                self._my, self._sprint = 0.0, False
                if dist < 0.45:
                    keep = {"climb_retries": self._sv.get("climb_retries", 0)}
                    self._sv.clear()
                    self._sv.update(keep)
                    self._progress_ref = (self.t, None)
                    self.stage_t0 = self.t  # fresh climb attempt (own stage budget)
                elif self._stage_time() > 40.0:
                    self._fail("climb recovery stalled")
                return
            if (self._sv.get("lined_up", False) and p[2] < 0.80 and abs(p[1]) > 1.30
                    and self.map.climb_start_x - 0.3 < p[0] < self.map.climb_exit_x):
                n_retry = self._sv.get("climb_retries", 0)
                if n_retry < 2:
                    self._sv["climb_retries"] = n_retry + 1
                    self._sv["retry"] = True
                    self.stage_t0 = self.t
                    self.log(f"[GeneralSoldier t={self.t:6.2f}s]    slid off the climb stack at ({p[0]:.2f},{p[1]:+.2f}) -> retry #{n_retry + 1}")
                    return
            # (0) line-up gate: slow walk onto the course axis and arrive centred & square (|y|, |yaw| < 0.15)
            # before the sprint step-up; otherwise back off and re-centre (max 3 tries).
            if not self._sv.get("lined_up", False) and p[2] < 0.85:
                gate_x = self.map.climb_start_x - cfg.climb_lineup_gate_m
                cl = self._sv.get("cl", 0)
                if cl == 1:  # backing off to re-centre
                    self._stop()
                    self._face(yaw, 0.0)
                    self._mx = -0.40
                    if p[0] < gate_x - 1.8 or self._stage_time() - self._sv.get("cl_t", 0.0) > 9.0:
                        self._sv["cl"] = 0
                        self._progress_ref = (self.t, None)
                    return
                if p[0] < gate_x:
                    a0 = np.array([min(p[0], gate_x - 1.5) - 0.5, 0.0])
                    rem0 = self._follow_line(d, a0, np.array([gate_x + 0.3, 0.0]), speed=0.4, sprint=False, stop_dist=0.0)
                    self._mx = max(self._mx, 0.25)
                    if not self._check_progress(d, rem0, window_s=12.0, min_gain=0.10):
                        self._fail("climb line-up stalled")
                    return
                centred = abs(p[1]) < cfg.climb_lineup_tol_y and abs(_wrap(-yaw)) < cfg.climb_lineup_tol_yaw
                tries = self._sv.get("cl_tries", 0)
                if centred or tries >= 3:
                    self._sv["lined_up"] = True
                    self._progress_ref = (self.t, None)
                    self.log(f"[GeneralSoldier t={self.t:6.2f}s]    climb line-up y={p[1]:+.2f} yaw={yaw:+.2f} (tries={tries}) -> sprint")
                else:
                    self._sv["cl_tries"] = tries + 1
                    self._sv["cl"] = 1
                    self._sv["cl_t"] = self._stage_time()
                    self.log(f"[GeneralSoldier t={self.t:6.2f}s]    climb line-up off (y={p[1]:+.2f} yaw={yaw:+.2f}) -> back off & re-centre")
                    return
            a = self._sv.setdefault("a", np.array([p[0], 0.0]))
            b = np.array([self._wp("wp_kick_door")[0], 0.0])
            b = np.array([self._wp("wp_kick_door")[0] - 0.6, 0.0])  # stop short of the kick door (momentum)
            fast = p[0] < self.map.climb_exit_x + 0.25  # sprint until just past the step-down
            if fast:
                # Sprint over the tiers with gentle heading-hold steering only: large turn commands while
                # climbing / stepping down make the athletic policy spin on the crate.
                hdg = float(np.clip(-0.5 * p[1], -0.30, 0.30))
                x_t2 = self.map.climb_tier2_x[0]
                if x_t2 + cfg.climb_yaw_ff_window[0] <= p[0] <= x_t2 + cfg.climb_yaw_ff_window[1]:
                    # feed-forward: the athletic step-up onto the 0.76 m tier kicks the pelvis ~+0.5-1.1 rad
                    # to the left, so line up pointing slightly right on tier 1 -- faded out once the robot has
                    # already drifted right of the axis (otherwise it walks off the right edge of the 2.4 m stack)
                    hdg += cfg.climb_yaw_ff * float(np.clip(1.0 + p[1] / 0.35, 0.0, 1.0))
                err = _wrap(hdg - yaw)
                self._my = 0.0
                if abs(err) < 0.6:
                    self._turn = float(np.clip(1.6 * err, -0.8, 0.8))
                    self._mx, self._sprint = 1.0, True
                else:
                    # yaw kick (step-up onto the top tier): stop sprinting, turn back while walking slowly
                    self._turn = float(np.clip(1.6 * err, -1.0, 1.0))
                    self._mx, self._sprint = (0.55 if abs(err) < 1.4 else 0.3), False
                rem = float(b[0] - p[0])
            else:
                rem = self._follow_line(d, a, b, speed=0.4, sprint=False, stop_dist=0.10)
            if not self._check_progress(d, rem, window_s=10.0, min_gain=0.10):
                self._fail("crate climb stalled")
                return
            # settled = back on the floor and walking slowly for a while (no stop straight out of a sprint)
            if fast or p[2] > 0.80:
                self._sv["slow_t"] = 0.0
            else:
                self._sv["slow_t"] = self._sv.get("slow_t", 0.0) + 0.02
            if self._sv.get("slow_t", 0.0) > 1.0:
                self._set_stage("KICK_ALIGN", f"attempt {self.kick_attempts + 1}, off the climb at ({p[0]:.2f},{p[1]:+.2f}) yaw={yaw:+.2f}")
            return

        if st == "KICK_ALIGN":
            # Entirely in GENERAL (no rifle draw/sling hand-overs next to the door). The athletic policy cannot
            # strafe or turn in place and ignores tiny commands, so: (0) heading-based walk to an entry point
            # ~1 m in front of the kick stance on the strike line, (1) slow line-following along the course
            # axis into the stance (line following also squares the heading to the door), (2) stop and check.
            face_x = self._kickplate_face_x(d)
            goal = np.array([face_x + cfg.kick_target_depth_m - cfg.kick_standoff_m, cfg.kick_door_point_y - cfg.kick_target_lat_m])
            entry = np.array([max(goal[0] - 1.4, self.map.climb_exit_x + 0.6), goal[1]])
            ph = self._sv.get("ph", 0)
            if self.kick_attempts == 0 and abs(float(d.qpos[self.map.kick_door_qadr])) > 0.35:
                # never fake a breach: an incidental (non-kick) contact unlatched the door -> honest failure
                self._fail("kick door unlatched by incidental contact before any kick")
                return
            if ph == 3:
                # retreat: walk backward (the athletic policy backs up fine) holding heading 0, then retry
                self._stop()
                self._face(yaw, 0.0)
                self._mx = -0.40
                # back off further the larger the lateral offset, so the car-like re-approach (which needs room
                # to turn while walking) does not overshoot the entry point again and loop
                lat = abs(p[1] - goal[1])
                back_x = entry[0] - 0.3 - 0.8 * max(0.0, lat - 0.30)
                floor_x = self.map.climb_exit_x + 0.45 if abs(p[1]) < 1.4 else self.map.climb_exit_x - 1.5
                t3 = self._sv.setdefault("t3", self.t)
                if p[0] < max(back_x, floor_x) or self.t - t3 > 8.0:  # (heels may touch the step-down crate)
                    self._sv["ph"] = 0
                    self._sv.pop("t3", None)
                return
            if ph == 5:
                # short backward walk while turning back square to the door (yaw-only correction), then creep in
                self._stop()
                if self.t - self._sv.get("t5", self.t) > 1.0:  # straight back first: turning next to the door
                    self._turn = float(np.clip(3.0 * _wrap(cfg.kick_creep_yaw_bias - yaw), -1.0, 1.0))  # swings an arm into it
                self._mx = -0.40
                back = self._sv.get("back5", 0.9)
                if self.t - self._sv.get("t5", self.t) > 1.5 + 3.0 * back or p[0] < goal[0] - back:
                    self._sv["ph"] = 1
                return
            if ph == 0:
                if abs(p[1] - goal[1]) < 0.30 and p[0] < goal[0] - 0.30 and abs(_wrap(-yaw)) < 0.8:
                    self._sv["ph"] = 1  # already on the strike line, facing the door: just line up and creep in
                    return
                if p[0] > entry[0] + 0.25 and abs(p[1] - goal[1]) > 0.30:
                    self._sv["ph"] = 3  # already past the entry point and off the strike line
                    return
                # car-like: keep walking while turning (the athletic policy barely turns in place)
                vec = entry - p[:2]
                dist = float(np.linalg.norm(vec))
                yerr = self._face(yaw, math.atan2(vec[1], vec[0]))
                self._mx = 0.22 + 0.18 * max(0.0, math.cos(yerr))
                self._my = 0.0
                self._sprint = False
                if dist <= 0.30:
                    self._sv["ph"] = 1
                return
            if ph == 1:
                # creep line = strike line shifted by the lateral offset learned from previous stops (the slow
                # athletic creep has a run-dependent sideways drift that heading control alone does not remove)
                line_y = goal[1] + self.kick_line_off
                a = np.array([entry[0] - 0.6, line_y])
                rem = self._follow_line(d, a, np.array([goal[0], line_y]), speed=0.30, stop_dist=0.05)
                if rem > 0.05:
                    if rem < 0.45:
                        # last ~0.45 m: square up to the door, keeping only a small lateral correction. The slow
                        # athletic creep drifts right and the stop transient adds ~-0.2 rad, so steer hard with a
                        # small left bias (kicks at |yaw| > ~0.35 rad only graze the kickplate).
                        des = float(np.clip(0.8 * (line_y - p[1]), -0.15, 0.15)) + cfg.kick_creep_yaw_bias
                        self._turn = float(np.clip(3.0 * _wrap(des - yaw), -1.0, 1.0))
                    self._mx = max(self._mx, 0.20)  # deadband compensation; keep walking while squaring up
                    return
                self._sv["ph"] = 2
                self._sv["t_stop"] = self.t
                return
            # ph 2: stand, let the stop transient settle, then verify the stance
            self._stop()
            if self.t - self._sv["t_stop"] < 0.5:
                return
            ex_w, ey_w = float(goal[0] - p[0]), float(goal[1] - p[1])
            lat_ok = cfg.kick_accept_ey_m[0] <= ey_w <= cfg.kick_accept_ey_m[1]
            if not lat_ok:
                # learn from the miss: shift the next creep line by most of the observed lateral error
                self.kick_line_off = float(np.clip(self.kick_line_off + 0.7 * ey_w, -0.35, 0.35))
            lat_near = cfg.kick_accept_ey_m[0] - 0.15 <= ey_w <= cfg.kick_accept_ey_m[1] + 0.15
            if lat_near and (not lat_ok or abs(_wrap(-yaw)) > cfg.kick_accept_yaw_rad) \
                    and self.kick_realigns < cfg.max_kick_realigns and self._sv.get("n5", 0) < 3:
                self._sv["n5"] = self._sv.get("n5", 0) + 1
                # lateral near-miss: back up further so the line-following creep has room to fix it
                self._sv["back5"] = 0.9 if lat_ok else 1.5
                self.kick_realigns += 1
                self.log(f"[GeneralSoldier t={self.t:6.2f}s]    kick stance slightly off (ey={ey_w:+.2f} yaw={yaw:+.2f}) -> short back-up & re-square #{self.kick_realigns}")
                self._sv["ph"] = 5
                self._sv["t5"] = self.t
                return
            if ((not lat_ok) or abs(_wrap(-yaw)) > cfg.kick_accept_yaw_rad) and self.kick_realigns < cfg.max_kick_realigns:
                self.kick_realigns += 1
                self.log(f"[GeneralSoldier t={self.t:6.2f}s]    kick stance off (ex={ex_w:+.2f} ey={ey_w:+.2f} yaw={yaw:+.2f}) -> back off & re-approach #{self.kick_realigns}")
                self._sv["ph"] = 3  # off the strike line / not square to the door: back up and re-approach
                return
            if ex_w > 0.12 and self.kick_realigns < cfg.max_kick_realigns:
                self.kick_realigns += 1
                self._sv["ph"] = 1  # stopped short: creep in again
                return
            self._set_stage("KICK_SETTLE", f"ex={ex_w:+.3f} ey={ey_w:+.3f} yaw={yaw:+.3f}")
            return

        if st == "KICK_SETTLE":
            self._stop()
            # brief: the athletic policy creeps forward at zero command; the KICK skill holds its own stance
            if self._stage_time() > 0.12:
                face_x = self._kickplate_face_x(d)
                # aim at the latch-side door point, within the skill's trained lateral band
                tgt_y = float(np.clip(cfg.kick_door_point_y, p[1] - 0.26, p[1] - 0.06))
                tgt = np.array([face_x + cfg.kick_target_depth_m, tgt_y, cfg.kick_target_z_m])
                # stay inside the skill's trained reach band (0.50-0.75 m ahead of the pelvis)
                tgt[0] = float(np.clip(tgt[0], p[0] + 0.50, p[0] + 0.75))
                floor_z = float(d.xpos[self.map.kick_door_bid][2])
                if r.start_kick(tgt + np.array([0.0, 0.0, floor_z]), floor_z=floor_z):
                    self.kick_attempts += 1
                    self._sv_q_before = abs(float(d.qpos[self.map.kick_door_qadr]))
                    self._set_stage("KICK", f"target=({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f}) rel_x={tgt[0] - p[0]:.2f}")
                else:
                    self._fail("router refused KICK skill (no kick checkpoint or not in GENERAL mode)")
            return

        if st == "KICK":
            self._stop()
            if not r.is_kick_mode:
                q = abs(float(d.qpos[self.map.kick_door_qadr]))
                self.kick_log.append({"attempt": float(self.kick_attempts), "t": self.t, "door_abs_q": q})
                if q >= 0.35:
                    self._set_stage("ENTER_KICK_DOOR", f"door breached |q|={q:.2f} rad")
                elif self.kick_attempts >= cfg.max_kick_attempts:
                    self._fail(f"kick door not breached after {self.kick_attempts} kicks (|q|={q:.2f})")
                else:
                    self._set_stage("KICK_ALIGN", f"re-kick, |q|={q:.2f} rad")
                    self._sv["ph"] = 2  # already in front of the door: re-check the stance, then kick again
                    self._sv["t_stop"] = self.t
            return

        if st == "ENTER_KICK_DOOR":
            # walk through the middle of the doorway (jamb/stop at y~-0.66, hinge at y~+0.74)
            lane_y = cfg.kick_entry_lane_y
            if self._sv.get("unjam_t") is not None:
                # jammed on the jamb: walk straight back a little, then re-enter on the lane
                self._stop()
                self._face(yaw, 0.0)
                self._mx = -0.40
                if self.t - self._sv["unjam_t"] > 2.0:
                    self._sv.pop("unjam_t")
                    self._sv["a"] = np.array([p[0] - 1.0, lane_y])
                    self._progress_ref = (self.t, None)
                return
            a = self._sv.setdefault("a", np.array([p[0] - 1.0, lane_y]))
            b = np.array([self._wp("wp_after_kick_door")[0], lane_y])
            rem = self._follow_line(d, a, b, speed=0.55, stop_dist=0.10)
            if not self._check_progress(d, rem, window_s=10.0, min_gain=0.10):
                q_now = abs(float(d.qpos[self.map.kick_door_qadr]))
                if q_now > 0.9 and self._sv.get("unjams", 0) < 2:
                    self._sv["unjams"] = self._sv.get("unjams", 0) + 1
                    self._sv["unjam_t"] = self.t
                    return
                if self.kick_attempts < cfg.max_kick_attempts:
                    # door only partly breached and blocking the way: back off and kick it again
                    self._set_stage("KICK_ALIGN", f"entry blocked, re-kick (|q|={abs(float(d.qpos[self.map.kick_door_qadr])):.2f} rad)")
                    self._sv["ph"] = 3
                    return
                self._fail("kick door entry stalled")
                return
            if rem < 0.30:
                q = abs(float(d.qpos[self.map.kick_door_qadr]))
                self._set_stage("ASCEND_TO_FINISH", f"door_kick |q|={q:.2f} rad")
            return

        if st == "ASCEND_TO_FINISH":
            a = self._sv.setdefault("a", np.array([p[0], 0.0]))
            fin = self._wp("wp_finish")
            rem = self._follow_line(d, a, np.array([fin[0], 0.0]), speed=cfg.walk_speed, stop_dist=0.10)
            if not self._check_progress(d, rem, window_s=10.0, min_gain=0.10):
                self._fail("ramp ascent stalled")
                return
            if rem < 0.25:
                self._set_stage("DRAW_RIFLE", "GENERAL -> COMBAT")
            return

        if st == "DRAW_RIFLE":
            self._stop()
            self._face(yaw, 0.0)
            # come to a stop on the platform first (GENERAL -> COMBAT hand-over while still walking at ~0.6 m/s
            # with a heading correction toppled the robot once), then draw
            if 0.8 <= self._stage_time() and not self._sv.get("drawn", False):
                self._sv["drawn"] = True
                r.set_rifle_slung(False)
            if self._sv.get("drawn", False) and r.combat_mode_ready and self._stage_time() > 2.0 \
                    and (r.rifle_two_hand_ready or self._stage_time() > 5.8):
                self._set_stage("ENGAGE_FINISH_TARGETS", f"{len(self.map.finish_targets)} plates")
            return

        if st == "ENGAGE_FINISH_TARGETS":
            if self._engage_targets(d, self.map.finish_targets, "finish"):
                self._set_stage("COURSE_COMPLETE")
                self.done = True
                if self.stage_log and self.stage_log[-1].t_end is None:
                    self.stage_log[-1].t_end = self.t
            return

    def _kickplate_face_x(self, d: mujoco.MjData) -> float:
        """World x of the robot-facing kickplate face (course axis = +x)."""
        gid = self.map.kickplate_gid
        if gid < 0:
            return float(d.xpos[self.map.kick_door_bid][0]) - 0.06
        R = d.geom_xmat[gid].reshape(3, 3)
        half = self.m.geom_size[gid]
        # Face extent along world x from the box's oriented half sizes
        ext_x = float(np.sum(np.abs(R[0, :]) * half))
        return float(d.geom_xpos[gid][0]) - ext_x

    # ------------------------------------------------------------------
    def dev_jump_to_stage(self, stage: str) -> None:
        """DEVELOPMENT ONLY: start the executive at `stage` (GENERAL stages pre-sling the rifle)."""
        general = {"HURDLE", "CRATE_APPROACH", "CRATE_PUSH", "CLIMB_CRATES",
                   "KICK_ALIGN", "KICK_SETTLE", "ENTER_KICK_DOOR", "ASCEND_TO_FINISH"}
        if stage in general:
            self.router.set_rifle_slung(True)
            self._dev_hold = 1.0
        self._set_stage(stage, "dev start")
        self.stage_t0 = self.t

    def debug_line(self, d: mujoco.MjData) -> str:
        p, yaw = self._pose(d)
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        extra = ""
        if self.map.crate_bid >= 0:
            c = d.xpos[self.map.crate_bid]
            extra += f" crate=({c[0]:.2f},{c[1]:.2f})"
        extra += f" qhand={float(d.qpos[self.map.hand_door_qadr]):+.2f} qkick={float(d.qpos[self.map.kick_door_qadr]):+.2f}"
        return (
            f"  [dbg t={self.t:6.2f}] {self.stage:<22} pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) yaw={yaw:+.2f} up={R[2, 2]:.2f} "
            f"cmd=({self._mx:+.2f},{self._my:+.2f},{self._turn:+.2f}{',S' if self._sprint else ''}) "
            f"aim=({self._aim_pitch:+.2f},{self._aim_yaw:+.2f}) {self.router.status_summary()} off={self.offhand.mode}{extra}"
        )

    def summary(self) -> dict[str, Any]:
        return {
            "final_stage": self.stage,
            "done": self.done,
            "failed": self.failed,
            "fail_reason": self.fail_reason,
            "kick_attempts": self.kick_attempts,
            "kick_log": self.kick_log,
            "shots_by_stage": dict(self.shots_by_stage),
            "stages": [
                {"name": s.name, "t_start": round(s.t_start, 3), "t_end": None if s.t_end is None else round(s.t_end, 3), "note": s.note}
                for s in self.stage_log
            ],
        }
