#!/usr/bin/env python3
"""Route Soldier: route-following autonomous executive for the GNDM Training Complex.

Drives the Unitree G1 along the machine-readable route `sim/mjcf/scenes/training_complex_route.json`
(`wp_00` -> finish): sprint lane, zig-zag, seven firing stations (stand / crouch / kneel, static and moving
targets), two hand-push doors (`OffhandManipulator` palm contact), two foot-kick doors (29-DOF KICK skill),
the movable crate push into its bay, CQB hurdle lane (beam + stepping stones with --precision-yard), rubble, three stair flights (up, switchback, down)
and two ramps down.

Layering (same as `policies/general_soldier.py`, whose helpers this module reuses):

  * Low level: `StairPolicyRouter` (COMBAT unified RL legs + C-clamp rifle aim, GENERAL 29-DOF athletic RL with
    the rifle slung, KICK 29-DOF skill). This module never touches joint targets or torques.
  * High level (this module, 50 Hz): a task list compiled from the route JSON. Each task is a small state
    machine (leg pursuit, station, hand door, kick door, crate push, mode switch). Velocity, turn, stance and
    aim commands go to `router.update_perception`.

Perception is privileged (named MJCF entities: waypoint list, door hinges/kickplates, crate body, target plate
geoms and their observed motion). The RL phase has to replace this with onboard sensing.

Hard physical-integrity rules: this module NEVER writes `qfrc_applied`, `xfrc_applied`, `qpos`, `qvel`,
door / crate / target state, or joint limits. All interaction is through the robot's own actuators and contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from policies.general_soldier import StageRecord, _wrap

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_JSON = REPO_ROOT / "sim" / "mjcf" / "scenes" / "training_complex_route.json"

# Stance heights [m] commanded to the router (pelvis height target). SPEC bands: crouch 0.55-0.70, kneel 0.38-0.50.
STATION_COVER_TOP_M = {"c1": 0.70, "c2": 0.95, "c3": 0.80, "c4": None, "c5": 0.60, "c6": 0.55}


def robot_body_ids(m: mujoco.MjModel, root_name: str = "pelvis") -> set[int]:
    """All bodies of the robot kinematic tree (incl. rifle / hands attached to it)."""
    pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name)
    if pid < 0:
        return set()
    root = int(m.body_rootid[pid])
    return {b for b in range(m.nbody) if int(m.body_rootid[b]) == root}


def ray_skip_bodies(m: mujoco.MjModel, d: mujoco.MjData, p0: np.ndarray, v: np.ndarray, skip: set[int],
                    max_iter: int = 8) -> tuple[float, int]:
    """mj_ray from p0 along unit v, skipping geoms of bodies in `skip`. Returns (distance, geom) or (-1, -1)."""
    p = np.asarray(p0, dtype=np.float64).copy()
    v = np.asarray(v, dtype=np.float64)
    travelled = 0.0
    gid = np.array([-1], dtype=np.int32)
    for _ in range(max_iter):
        dist = mujoco.mj_ray(m, d, p, v, None, 1, -1, gid)
        if dist < 0 or gid[0] < 0:
            return -1.0, -1
        if int(m.geom_bodyid[gid[0]]) in skip:
            step = dist + 1e-3
            p = p + v * step
            travelled += step
            continue
        return travelled + float(dist), int(gid[0])
    return -1.0, -1


def floor_z_below(m: mujoco.MjModel, d: mujoco.MjData, xy: np.ndarray, z_from: float, skip: set[int]) -> float:
    """Height of the first non-robot surface below (xy, z_from); nan if none."""
    dist, _g = ray_skip_bodies(m, d, np.array([xy[0], xy[1], z_from]), np.array([0.0, 0.0, -1.0]), skip)
    return float("nan") if dist < 0 else float(z_from - dist)


@dataclass
class RouteSoldierConfig:
    """Tunable executive parameters (SI units; speeds in m/s, converted to router-normalised commands)."""

    # speed limits per segment type [m/s]
    v_flat: float = 0.80
    v_zigzag: float = 0.80
    v_door: float = 0.55
    v_stairs: float = 0.55
    v_stairs_down: float | None = None  # descent speed (None = v_stairs); a firmer command commits over the top edge
    v_ramp_down: float = 0.55
    v_beam: float = 0.30
    v_step_up: float = 0.35
    v_stones: float = 0.30
    v_rubble: float = 0.50
    v_hurdles: float = 0.50
    v_general: float = 0.50
    v_tunnel: float = 0.35             # crouch-walk through the crouch tunnel
    tunnel_stance_h: float = 0.55      # pelvis height in the tunnel (head ~1.08 m under the 1.22 m roof)
    v_strafe_lane: float = 0.45        # strafe lane speed cap (when "strafe" is in strafe_seg_types)
    v_sprint: float = 3.6              # requested; clipped to the router's sprint limit (v1 1.45, v2 3.5)
    a_decel: float = 0.8               # [m/s^2] planned deceleration before turns / stops
    line_gain: float = 1.4
    max_heading_corr: float = 0.45
    flight_lat_bias: dict = field(default_factory=lambda: {"s2a_step": 0.3})  # +n = left of travel (S2A: south, rail side)
    flight_handover_back_m: float = 0.25  # switchback: hand GENERAL->COMBAT this far before the via point
    stairs_recover_mx: float = -0.35     # stall recovery forward cmd on stair flights (backing off the top step fell)
    flight_general_align: bool = False  # after slinging, GENERAL (athletic v6+ pivots in place) squares up to the
                                         # flight heading: the COMBAT face-flight pivot can time out 0.3-0.6 rad off
    sling_twist_comp_rad: float = 0.3     # the sling animation yaws the robot ~0.3 rad right: pre-turn left
    stair_runup_m: dict = field(default_factory=lambda: {"s1_step": 0.9})  # straight run-up before a flight
    strafe_seg_types: tuple = ()       # COMBAT legs driven by strafing (hold the heading at segment-group entry and
    strafe_v_max: float = 0.6          # translate with vx / vy) instead of turn-point-walk, e.g. ("zigzag",)
    strafe_vy_frac: float = 0.9        # use at most this fraction of the router's lateral limit
    flight_vy_gain: float = 0.0        # GENERAL on stair flights: strafe back to the line (vy = -gain * lat), since the
    flight_vy_max: float = 0.25        # athletic policy barely yaws on stairs and drifts into the handrail posts
    stairs_general: bool = True        # climb / descend stair flights in GENERAL (rifle slung, athletic policy)
    stair_skill: bool = False          # stair legs: swap in the router's stair COMBAT specialist (stair_checkpoint_path)
    stairs_down_general: bool = True   # False: descend in COMBAT (athletic v7 / v9 freeze at the top of course S3;
                                       # COMBAT v4 walks it) while still climbing in GENERAL
    stair_kp: float = 1.2              # stair-flight PI heading loop (tuned for the left-yaw bias of older legs)
    stair_ki: float = 1.0
    stair_line_gain: float = -1.0      # cross-track gain on flights; < 0 = line_gain
    turn_gain: float = 1.6
    min_turn: float = 0.45             # normalised; RL legs have a yaw-rate deadband
    turn_in_place_rad: float = 0.70    # COMBAT stops translating above this heading error
    combat_flight_align: bool = False  # COMBAT stair flights: pivot onto the flight heading on the spot first (a
                                       # walking turn at the foot of a flight arcs wide and can catch its side)
    pass_tol_m: float = 0.25           # along-track remaining distance at which a pass-through waypoint is taken
    stop_tol_m: float = 0.15
    leg_stall_s: float = 9.0
    max_recoveries: int = 4
    # combat
    aim_gain: float = 0.05
    aim_pitch_bias: float = -0.55
    aim_yaw_bias: float = -0.33
    body_yaw_offset: float = 0.0       # weapon hold: body faces this far right of the target (wide-barrel holds)
    kneel_yaw_twist_rad: float = 0.38  # the one-knee kneel rotates the pelvis ~0.33-0.46 rad CCW (course C6, v4 legs)
    kneel_face_targets: bool = True    # kneel stations: arrive facing the target group (a kneeling body barely turns,
                                       # and the waist alone cannot reach plates > ~11 deg right of the pad heading)
    fire_mode: str = "primary"         # primary | alt (second action, e.g. XM29 20 mm) | alt_first (alt, then primary
                                       # once the alt magazine is empty)
    aim_tol_rad: float = 0.020
    aim_fire_frac: float = 0.60        # fire when angular error < frac * plate half-angle
    aim_fire_floor_rad: float = 0.004
    aim_fire_cap_rad: float = 0.030
    aim_timeout_s: float = 6.0
    max_shots_static: int = 3
    max_shots_moving: int = 4
    shot_interval_s: float = 0.40
    mover_latency_s: float = 0.03      # extra lead beyond the bullet flight time (one control tick + aim lag)
    stand_height: float | None = None  # None -> router config
    crouch_height: float = 0.60
    kneel_height: float = 0.40
    # kick (door frame; see general_soldier for the original +x-course tuning)
    kick_standoff_m: float = 0.72
    kick_target_lat_m: float = -0.16
    kick_target_z_m: float = 0.30
    kick_target_depth_m: float = 0.12
    kick_point_lat_m: float = 0.35     # strike point offset from door centre toward the latch side
    max_kick_attempts: int = 4
    kick_align_timeout_s: float = 110.0
    kick_accept_ey_m: tuple[float, float] = (-0.26, 0.25)
    kick_accept_yaw_rad: float = 0.35
    kick_creep_yaw_bias: float = 0.15
    kick_settle_mx: float = 0.0  # residual forward command while settling/pivoting at the kick stance (avoid the
    #                               GENERAL policy's walk->stand squaring lurch); 0 = full stop
    kick_creep_v_frac: float = 0.30   # stance creep speed as a fraction of the router's max vx
    kick_creep_mx_min: float = 0.20   # floor on the creep forward command (style-prior GENERAL v7 stands still at ~0.3)
    kick_creep_stop_early_m: float = 0.0  # end the stance creep this much short (GENERAL stop lurch lands on the stance)
    kick_pivot_realign: bool = False
    # No turning within arm's reach of a kick door: turning in place 0.5-0.7 m from the door swings the arms into it
    # and shoves it open (v23 G1). Closer than kick_turn_clear_m to the kick-plate face, realign phases may only
    # back straight up; if the robot cannot get clear within kick_clear_timeout_s the task fails honestly.
    kick_no_turn_near_door: bool = True
    kick_turn_clear_m: float = 0.95
    kick_clear_timeout_s: float = 6.0
    # While realigning at a kick door, show the door / wall in the GENERAL height scan as floor: with the door filling
    # the scan, athletic v9-v11 stood frozen under a -0.34 m/s back-up command (flat scan: backs off at 0.33-0.48 m/s).
    kick_scan_wall_cap_m: float | None = 0.5
    crate_palm_skill: bool = False  # push crates with the router's learned PalmPush policy (if loaded) during PUSH
    general_seg_types: tuple = ()  # segment types run slung in GENERAL (e.g. ("step_up", "beam")); consecutive ones share
    #                                one sling / draw  # in-place pivot when only the yaw is off (needs a GENERAL policy that pivots)
    max_kick_realigns: int = 10
    # crate
    crate_stop_early_m: float = 0.12
    # learned palm push (crate_palm_skill): keep commands inside the PalmPush training range and taper the speed,
    # the light course crate glides ~0.3-0.8 m after release at full push speed
    crate_palm_turn_max: float = 0.15
    crate_palm_v_max: float = 0.40
    crate_palm_v_min: float = 0.15
    crate_palm_taper: float = 0.5      # v = taper * remaining [m/s], clipped to [v_min, v_max]
    task_timeout_s: float = 90.0


@dataclass
class Task:
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    label: str = ""
    mode: str = "COMBAT"   # locomotion mode required while this task runs


class RouteSoldierPolicy:
    """Autonomous route-following executive for `training_complex.xml`."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        router: Any,
        offhand: Any,
        bullets: Any,
        *,
        sim_dt: float,
        route: dict[str, Any] | str | Path | None = None,
        cfg: RouteSoldierConfig | None = None,
        log: Callable[[str], None] = print,
        start_wp: str | None = None,
        continue_on_fail: bool = False,
    ) -> None:
        self.m = mj_model
        self.router = router
        self.offhand = offhand
        self.bullets = bullets
        self.dt = float(sim_dt)
        self.cfg = cfg or RouteSoldierConfig()
        self.log = log
        self.continue_on_fail = bool(continue_on_fail)
        self.decim = max(1, int(round(0.02 / self.dt)))
        if route is None:
            route = DEFAULT_ROUTE_JSON
        if not isinstance(route, dict):
            route = json.loads(Path(route).read_text(encoding="utf-8"))
        self.route = route
        self.wp: dict[str, np.ndarray] = {w["name"]: np.array(w["pos"], dtype=np.float64)
                                          for w in route["waypoints"] + route.get("alt_waypoints", [])}
        self.wp_tag: dict[str, str] = {w["name"]: w.get("tag", "") for w in route["waypoints"] + route.get("alt_waypoints", [])}
        self.pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.robot_bodies = robot_body_ids(mj_model)
        self._start_wp = start_wp
        self._discover()

        pc = router.pol_cfg
        self.max_vx = float(pc.get("max_lin_vel_x", 0.85))
        self.sprint_vx = float(pc.get("sprint_lin_vel_x", self.max_vx))
        gen_lim = pc.get("general_cmd_limits", None) or {}
        self.general_sprint_vx = float(gen_lim.get("sprint_lin_vel_x", self.sprint_vx))
        self.stand_h = float(self.cfg.stand_height or router.router_cfg.get("stand_height_m", 0.74))


        self.t = 0.0
        self._tick = 0
        self.done = False
        self.failed = False
        self.fail_reason = ""
        self.task_t0 = 0.0
        self.stage = "INIT"
        self.stage_log: list[StageRecord] = []
        self.task_results: list[dict[str, Any]] = []
        self.shots: list[dict[str, Any]] = []
        self.localizer: Any = None
        self.sensor_driver: Any = None
        self._loc_est: Any = None
        self._loc_lidar_every = max(1, int(round(0.10 / self.dt)))
        self.loc_pos_errs: list[float] = []
        self.loc_yaw_errs_deg: list[float] = []
        self.kick_attempts: dict[str, int] = {}
        # doors that unlatched while the KICK skill was running (survives task restarts after a fall / get-up)
        self.kick_opened: set[str] = set()
        self.kick_log: list[dict[str, float]] = []
        self.recoveries: list[dict[str, Any]] = []
        self.station_log: dict[str, dict[str, Any]] = {}
        self.stance_events: list[dict[str, Any]] = []

        # outward-facing state for metrics
        self.cur_leg: tuple[str, str, str] | None = None   # (from, to, seg_type)
        self.cur_station: str | None = None
        self.engaging = False
        self.terrain_label = "FLAT"

        # command state
        self._mx = self._my = self._turn = 0.0
        self._sprint = False
        self._aim_pitch = 0.0
        self._aim_yaw = 0.0
        self._stance = self.stand_h
        self._sv: dict[str, Any] = {}
        self._progress_ref: tuple[float, float | None] = (0.0, None)
        self._mover_est: dict[int, dict[str, Any]] = {}
        self._pending_shot: dict[str, Any] | None = None
        self.weapon = None                  # sim.weapons.spec.WeaponSpec (attach_weapon); None = legacy single shots
        # Fire-control seam (sim/fire_control): `fire_control` (a FireControl) replaces the aim / fire decision below
        # when set; `fc_recorder` logs every engagement tick + shot; `fc_sensors` reads the gun rangefinder / camera.
        self.fire_control = None
        self.fc_recorder = None
        self.fc_sensors = None
        self.weapon_mechs: dict[str, Any] = {}
        self.weapon_fire_cfg: dict[str, Any] = {}
        self._recoil_scale: dict[str, float] = {}
        self._d: mujoco.MjData | None = None
        self._start_task()

    # ------------------------------------------------------------------
    # Scene discovery
    # ------------------------------------------------------------------
    def _discover(self) -> None:
        m = self.m
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.door_info: dict[str, dict[str, Any]] = {}
        for name, info in self.route["doors"].items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_hinge")
            if jid < 0:
                raise ValueError(f"door hinge {name}_hinge missing from the scene")
            kp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_kickplate")
            self.door_info[name] = {
                **info,
                "qadr": int(m.jnt_qposadr[jid]),
                "bid": int(m.jnt_bodyid[jid]),
                "kickplate_gid": int(kp),
            }
        self.crate_info: dict[str, dict[str, Any]] = {}
        for name, info in self.route["crates"].items():
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_box")
            half = m.geom_size[gid].copy() if gid >= 0 else np.array([0.38, 0.52, 0.42])
            self.crate_info[name] = {**info, "bid": int(bid), "half": half}
        self.target_gid: dict[str, int] = {}
        self.target_station: dict[int, str] = {}
        for sid, st in self.route["stations"].items():
            for t in st["targets"]:
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, t["geom"])
                if gid < 0:
                    raise ValueError(f"target geom {t['geom']} missing")
                self.target_gid[t["geom"]] = gid
                self.target_station[gid] = sid
        # stair flight centre lines (used to keep the S2A leg on its 1.2 m flight)
        self.flights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for prefix in ("s1_step", "s2a_step", "s2b_step", "s3_step"):
            pts = [d.geom_xpos[g].copy() for g in range(m.ngeom)
                   if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(prefix)]
            if pts:
                pts.sort(key=lambda p: p[2])
                self.flights[prefix] = (pts[0], pts[-1])
        # plan compiled once the flight centre lines are known (stair legs are aligned to them)
        self.tasks: list[Task] = self._compile_plan()
        self.task_idx = 0
        self._down = False
        self.falls = 0
        if self._start_wp:
            self._jump_to_wp(self._start_wp)

    # ------------------------------------------------------------------
    # Plan compilation (route JSON -> task list)
    # ------------------------------------------------------------------
    def _seg_type(self, a: str, b: str) -> str:
        ta, tb = self.wp_tag.get(a, ""), self.wp_tag.get(b, "")
        za, zb = self.wp[a][2], self.wp[b][2]
        if a == "wp_00":
            return "sprint"
        if ta.startswith("crouch_tunnel") or tb.startswith("crouch_tunnel"):
            return "crouch_tunnel"
        if tb.startswith("strafe_end"):
            return "strafe"
        if a in ("wp_02", "wp_03", "wp_04", "wp_05"):
            return "zigzag"
        if ta.startswith("beam_start"):
            return "beam"
        if ta.startswith("hurdle_lane") and not ta.startswith("hurdle_lane_end"):
            return "hurdles"
        if ta.startswith("beam_end"):
            return "stones"
        if ta.startswith(("stones_end", "rubble_start")):
            return "rubble"
        if tb.startswith("beam_start"):
            return "step_up"
        if abs(zb - za) > 0.5:
            if ta.startswith("ramp_down_top") or tb.startswith("ramp_down_bottom"):
                return "ramp_down"
            if ta.startswith("ramp_up") or tb.startswith("ramp_up_top"):
                return "ramp_up"
            return "stairs_up" if zb > za else "stairs_down"
        if tb.startswith(("hand_door_approach", "kick_door_approach")):
            return "door_approach"
        return "flat"

    def _compile_plan(self) -> list[Task]:
        wps = [w["name"] for w in self.route["waypoints"]]
        T: list[Task] = [Task("settle", {"dur": 1.2}, "settle")]
        i = 0
        mode = "COMBAT"
        while i < len(wps) - 1:
            a, b = wps[i], wps[i + 1]
            tb = self.wp_tag.get(b, "")
            if tb.startswith("hand_door_approach"):
                door = tb.split(":", 1)[1]
                T.append(Task("leg", {"a": a, "b": b, "seg": "door_approach", "stop": False}, f"{a}->{b}", mode))
                exit_wp = wps[i + 2]
                T.append(Task("hand_door", {"door": door, "a": b, "b": exit_wp}, f"hand door {door}", mode))
                i += 2
                continue
            if tb.startswith("kick_door_approach"):
                door = tb.split(":", 1)[1]
                exit_wp = wps[i + 2]
                T.append(Task("leg", {"a": a, "b": b, "seg": "door_approach", "stop": True}, f"{a}->{b}", mode))
                T.append(Task("kick_prep", {"door": door, "a": b, "b": exit_wp}, f"kick prep {door}", "COMBAT"))
                T.append(Task("mode", {"want": "GENERAL"}, "sling (COMBAT->GENERAL)", "GENERAL"))
                T.append(Task("kick_door", {"door": door, "a": b, "b": exit_wp}, f"kick door {door}", "GENERAL"))
                T.append(Task("mode", {"want": "COMBAT"}, "draw (GENERAL->COMBAT)", "COMBAT"))
                mode = "COMBAT"
                i += 2
                continue
            if tb.startswith("crate_push"):
                crate = tb.split(":", 1)[1]
                T.append(Task("mode", {"want": "GENERAL"}, "sling (COMBAT->GENERAL)", "GENERAL"))
                T.append(Task("leg", {"a": a, "b": b, "seg": "general", "stop": False}, f"{a}->{b}", "GENERAL"))
                T.append(Task("crate", {"crate": crate}, f"crate push {crate}", "GENERAL"))
                T.append(Task("mode", {"want": "COMBAT"}, "draw (GENERAL->COMBAT)", "COMBAT"))
                mode = "COMBAT"
                i += 1
                continue
            seg = self._seg_type(a, b)
            nxt_station = tb.startswith("station_")
            stop = nxt_station or seg in ("step_up",) or (i + 1 == len(wps) - 1)
            # square up before entering stairs / beam / stones
            nb = wps[i + 2] if i + 2 < len(wps) else None
            if nb is not None and self._seg_type(b, nb) in ("stairs_up", "stairs_down", "beam", "stones"):
                stop = True
            if self.cfg.stairs_general and (seg == "stairs_up" or (seg == "stairs_down" and self.cfg.stairs_down_general)):
                # long flights: the COMBAT legs drift left and slide back when they pause on a flight; the GENERAL
                # athletic policy (trained on stairs) climbs with the rifle slung, then the rifle is drawn again
                pts_ = self._leg_points(a, b, seg)
                switchback = len(pts_) > 2
                fl = self._flight_at(a, seg)
                runup = float(self.cfg.stair_runup_m.get(fl[0], 0.0)) if fl else 0.0
                if runup > 0.0 and T and T[-1].kind == "leg" and T[-1].args.get("b") == a:
                    # stop `runup` m short of the foot ON the flight axis, so the slung climb starts square & centred
                    pr = np.array([*(pts_[0][:2] - fl[2] * runup), pts_[0][2]])
                    prev = T[-1]
                    prev_pts = prev.args.get("pts") or self._leg_points(prev.args["a"], a, prev.args["seg"])
                    prev.args["pts"] = [*prev_pts[:-1], pr]
                    prev.args["stop"] = True
                    pts_ = [pr, *pts_]
                yaw_in = math.atan2(pts_[1][1] - pts_[0][1], pts_[1][0] - pts_[0][0])
                T.append(Task("align", {"yaw": yaw_in + self.cfg.sling_twist_comp_rad}, f"face flight {a}->{b}", "COMBAT"))
                T.append(Task("mode", {"want": "GENERAL"}, "sling (stairs)", "GENERAL"))
                if self.cfg.flight_general_align:
                    T.append(Task("align", {"yaw": yaw_in}, f"square up {a}->{b}", "GENERAL"))
                if switchback:
                    # switchback: climb the flight slung, draw at its top, then make the landing turn in COMBAT
                    # (the athletic policy can only arc and cannot hold a hairpin on a small landing)
                    f_dir = (pts_[1][:2] - pts_[0][:2]) / max(float(np.linalg.norm(pts_[1][:2] - pts_[0][:2])), 1e-6)
                    lip = np.array([*(pts_[1][:2] - f_dir * float(self.cfg.flight_handover_back_m)), pts_[1][2]])
                    T.append(Task("leg", {"a": a, "b": b, "seg": seg, "stop": False, "pts": [pts_[0], lip]},
                                  f"{a}->{b} (flight)", "GENERAL"))
                    T.append(Task("mode", {"want": "COMBAT"}, "draw (top of flight)", "COMBAT"))
                    T.append(Task("leg", {"a": a, "b": b, "seg": "landing", "stop": stop, "pts": pts_[1:]},
                                  f"{a}->{b} (landing)", "COMBAT"))
                else:
                    T.append(Task("leg", {"a": a, "b": b, "seg": seg, "stop": stop, "pts": pts_}, f"{a}->{b}", "GENERAL"))
                    T.append(Task("mode", {"want": "COMBAT"}, "draw (after stairs)", "COMBAT"))
                if nxt_station:
                    sid = tb.split("_", 1)[1].split(":")[0]
                    T.append(Task("station", {"sid": sid, "wp": b}, f"station {sid.upper()}", "COMBAT"))
                i += 1
                continue
            if seg in self.cfg.general_seg_types:
                gsegs = tuple(self.cfg.general_seg_types)
                prev_g = bool(T) and T[-1].kind == "leg" and T[-1].mode == "GENERAL" and T[-1].args.get("seg") in gsegs
                if not prev_g:
                    T.append(Task("mode", {"want": "GENERAL"}, f"sling ({seg})", "GENERAL"))
                T.append(Task("leg", {"a": a, "b": b, "seg": seg, "stop": stop}, f"{a}->{b}", "GENERAL"))
                nseg = self._seg_type(b, wps[i + 2]) if i + 2 < len(wps) else None
                if nseg not in gsegs:
                    T.append(Task("mode", {"want": "COMBAT"}, f"draw (after {seg})", "COMBAT"))
                if nxt_station:
                    sid = tb.split("_", 1)[1].split(":")[0]
                    T.append(Task("station", {"sid": sid, "wp": b}, f"station {sid.upper()}", "COMBAT"))
                i += 1
                continue
            if self.cfg.combat_flight_align and seg in ("stairs_up", "stairs_down") and mode == "COMBAT":
                pts_ = self._leg_points(a, b, seg)
                if len(pts_) >= 2:
                    yaw_in = math.atan2(pts_[1][1] - pts_[0][1], pts_[1][0] - pts_[0][0])
                    T.append(Task("align", {"yaw": yaw_in}, f"face flight {a}->{b}", "COMBAT"))
            T.append(Task("leg", {"a": a, "b": b, "seg": seg, "stop": stop}, f"{a}->{b}", mode))
            if nxt_station:
                sid = tb.split("_", 1)[1].split(":")[0]
                T.append(Task("station", {"sid": sid, "wp": b}, f"station {sid.upper()}", mode))
            i += 1
        T.append(Task("finish", {}, "finish"))
        return T

    def _jump_to_wp(self, wp: str) -> None:
        """DEVELOPMENT / segment evaluation: start at the first task that begins at waypoint `wp`."""
        for k, t in enumerate(self.tasks):
            if t.args.get("a") == wp or t.args.get("wp") == wp:
                req = self.tasks[k].mode
                head = [Task("settle", {"dur": 1.2}, "settle")]
                if req == "GENERAL" and self.tasks[k].kind != "mode":
                    head.append(Task("mode", {"want": "GENERAL"}, "sling (segment start)", "GENERAL"))
                self.tasks = head + self.tasks[k:]
                return
        raise ValueError(f"no task starts at {wp}")

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------
    def _pose(self, d: mujoco.MjData) -> tuple[np.ndarray, float]:
        if self._loc_est is not None and self._loc_est.acquired:
            p_est = np.array([self._loc_est.x, self._loc_est.y, float(d.xpos[self.pelvis_id][2])], dtype=np.float64)
            return p_est, float(self._loc_est.yaw)
        p = d.xpos[self.pelvis_id].copy()
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        return p, math.atan2(float(R[1, 0]), float(R[0, 0]))

    @property
    def general(self) -> bool:
        return bool(self.router.rifle_slung or self.router.is_general_mode)

    def _stop(self) -> None:
        self._mx = self._my = self._turn = 0.0
        self._sprint = False

    def _face(self, yaw: float, yaw_des: float, *, max_rate: float = 1.0, floor_above: float = 0.05) -> float:
        err = _wrap(yaw_des - yaw)
        cmd = self.cfg.turn_gain * err
        if abs(err) > floor_above:
            cmd = math.copysign(max(abs(cmd), self.cfg.min_turn), cmd)
        self._turn = float(np.clip(cmd, -max_rate, max_rate))
        return err

    def _tag_face(self, wp: str) -> float | None:
        """Facing yaw [rad] from a waypoint tag such as 'strafe_end:face=0.0' (None when the tag has none)."""
        for part in self.wp_tag.get(wp, "").split(":")[1:]:
            if part.startswith("face="):
                try:
                    return float(part[5:])
                except ValueError:
                    return None
        return None

    def _strafe_line(self, yaw: float, u: np.ndarray, n: np.ndarray, rem: float, lat: float, v_max: float, *,
                     stop: bool) -> tuple[float, float, float]:
        """Translate along the line with vx / vy while holding the heading the robot had on entering the strafe
        segments (rifle stays on the course direction / targets; no turn-point-walk through the slalom)."""
        c = self.cfg
        if getattr(self, "_strafe_hdg", None) is None:
            face = self._tag_face(self.cur_leg[1]) if self.cur_leg is not None else None
            self._strafe_hdg = yaw if face is None else face
        hdg_err = self._face(yaw, self._strafe_hdg)
        v = v_max if not stop else min(v_max, 0.12 + math.sqrt(max(0.0, 2.0 * c.a_decel * max(rem - 0.05, 0.0))))
        v_w = v * u - float(np.clip(c.line_gain * lat, -0.4, 0.4)) * n   # along the line + back onto it
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx, vy = cy * v_w[0] + sy * v_w[1], -sy * v_w[0] + cy * v_w[1]
        vy_lim = c.strafe_vy_frac * float(self.router.pol_cfg.get("max_lin_vel_y", 0.5))
        k = min(1.0, vy_lim / max(abs(vy), 1e-6), self.max_vx / max(abs(vx), 1e-6))
        vx, vy = vx * k, vy * k
        self._set_speed(vx)
        self._my = float(np.clip(vy / float(self.router.pol_cfg.get("max_lin_vel_y", 0.5)), -1.0, 1.0))
        return rem, lat, hdg_err

    def _set_speed(self, v: float, *, allow_sprint: bool = False) -> None:
        """Convert a forward speed [m/s] to the router's normalised move_x (+ sprint flag)."""
        if v <= 0.0:
            self._mx = float(np.clip(v / self.max_vx, -1.0, 0.0))
            self._sprint = False
            return
        lim = self.max_vx
        if allow_sprint and v > self.max_vx + 0.05:
            s_lim = self.general_sprint_vx if self.general else self.sprint_vx
            v = min(v, s_lim)
            self._mx = float(np.clip(v / s_lim, 0.0, 1.0))
            self._sprint = self._mx > 0.2 and v > self.max_vx + 0.05
            if not self._sprint:
                self._mx = float(np.clip(v / lim, 0.0, 1.0))
            return
        self._mx = float(np.clip(v / lim, 0.0, 1.0))
        self._sprint = False

    def _hold_pose(self, d: mujoco.MjData, goal_xy: np.ndarray, yaw_des: float, *, max_v: float = 0.45,
                   min_v: float = 0.0) -> tuple[float, float, float]:
        p, yaw = self._pose(d)
        e_w = np.asarray(goal_xy[:2], dtype=np.float64) - p[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        ex = c * e_w[0] + s * e_w[1]
        ey = -s * e_w[0] + c * e_w[1]
        yaw_err = self._face(yaw, yaw_des)
        self._mx = float(np.clip(1.5 * ex, -max_v, max_v))
        self._my = float(np.clip(1.8 * ey, -0.6, 0.6))
        if min_v > 0.0:
            self._mx = math.copysign(max(abs(self._mx), min_v), ex) if abs(ex) > 0.035 else 0.0
            self._my = math.copysign(max(abs(self._my), min_v), ey) if abs(ey) > 0.05 else 0.0
        self._sprint = False
        return ex, ey, yaw_err

    def _check_progress(self, metric: float, *, window_s: float, min_gain: float) -> bool:
        t_ref, m_ref = self._progress_ref
        if m_ref is None or metric < m_ref - min_gain:
            self._progress_ref = (self.t, metric)
            return True
        return (self.t - t_ref) <= window_s

    def _probe_clear(self, d: mujoco.MjData, heading: float, lateral: float, dist: float = 0.8) -> bool:
        """True if a horizontal probe from the pelvis (shifted `lateral` m left) along `heading` is clear."""
        p, _ = self._pose(d)
        u = np.array([math.cos(heading), math.sin(heading), 0.0])
        n = np.array([-u[1], u[0], 0.0])
        for h in (-0.35, 0.15):
            o = p + n * lateral + np.array([0.0, 0.0, h])
            dd, _g = ray_skip_bodies(self.m, self._d, o, u, self.robot_bodies)
            if 0.0 <= dd < dist:
                return False
        return True

    # ------------------------------------------------------------------
    # Leg pursuit
    # ------------------------------------------------------------------
    def _leg_speed(self, seg: str) -> float:
        c = self.cfg
        return {
            "sprint": c.v_sprint, "zigzag": c.v_zigzag, "door_approach": c.v_door, "stairs_up": c.v_stairs,
            "stairs_down": c.v_stairs if c.v_stairs_down is None else c.v_stairs_down, "ramp_down": c.v_ramp_down, "ramp_up": c.v_stairs, "beam": c.v_beam,
            "stones": c.v_stones, "rubble": c.v_rubble, "hurdles": c.v_hurdles, "step_up": c.v_step_up, "general": c.v_general,
            "crouch_tunnel": c.v_tunnel, "strafe": c.v_strafe_lane,
        }.get(seg, c.v_flat)

    def _terrain_for(self, seg: str) -> str:
        return {"stairs_up": "STAIRS_UP", "stairs_down": "STAIRS_DOWN", "ramp_up": "RAMP_UP",
                "ramp_down": "RAMP_DOWN"}.get(seg, "FLAT")

    def _track_line(self, d: mujoco.MjData, a: np.ndarray, b: np.ndarray, v_max: float, *, stop: bool,
                    next_turn: float = 0.0, allow_sprint: bool = False) -> tuple[float, float, float]:
        """Follow segment a->b. Returns (remaining along-track, lateral offset, heading error)."""
        c = self.cfg
        p, yaw = self._pose(d)
        ab = b[:2] - a[:2]
        L = float(np.linalg.norm(ab))
        u = ab / max(L, 1e-6)
        n = np.array([-u[1], u[0]])
        rel = p[:2] - a[:2]
        along = float(rel @ u)
        lat = float(rel @ n)
        rem = L - along
        heading = math.atan2(u[1], u[0])
        on_stairs = self.cur_leg is not None and self.cur_leg[2] in ("stairs_up", "stairs_down")
        lg = c.stair_line_gain if (on_stairs and c.stair_line_gain >= 0.0) else c.line_gain
        corr = float(np.clip(-lg * lat, -c.max_heading_corr, c.max_heading_corr))
        if rem < 0.4:
            corr *= max(0.0, rem / 0.4)
        seg_now = self.cur_leg[2] if self.cur_leg is not None else None
        if c.strafe_seg_types and seg_now in c.strafe_seg_types and not self.general:
            return self._strafe_line(yaw, u, n, rem, lat, min(v_max, c.strafe_v_max), stop=stop)
        self._strafe_hdg = None
        if on_stairs:
            # stairs: PI heading control. The legged policies have a strong left-yaw bias on flights (a -0.5 turn
            # command still drifts left ~+0.4 rad/s); a bang-bang P loop oscillated +-0.5 rad and fell. The integral
            # term learns the bias; the robot keeps stepping (turning in place on a flight made it slip back).
            err_s = _wrap(heading + corr - yaw)
            key = (self.cur_leg, id(b))
            if getattr(self, "_stair_i_key", None) != key:
                self._stair_i_key, self._stair_i = key, 0.0
            self._stair_i = float(np.clip(self._stair_i + err_s * 0.02, -0.8, 0.8))
            self._turn = float(np.clip(c.stair_kp * err_s + c.stair_ki * self._stair_i, -1.0, 1.0))
            yaw_err = err_s
        else:
            yaw_err = self._face(yaw, heading + corr)
        if stop:
            v = min(v_max, 0.12 + math.sqrt(max(0.0, 2.0 * c.a_decel * max(rem - 0.05, 0.0))))
        else:
            v_turn = max(0.30, v_max * max(0.0, math.cos(min(abs(next_turn), math.pi / 2))) ** 0.5) \
                if abs(next_turn) > 0.35 else v_max
            v_turn = min(v_turn, self.max_vx)
            v = min(v_max, v_turn + math.sqrt(max(0.0, 2.0 * c.a_decel * max(rem, 0.0))))
        align = max(0.0, math.cos(yaw_err)) ** 2
        v *= align
        if self.general:
            # athletic policy barely turns in place: keep a minimum forward speed while turning (car-like)
            v = max(v, 0.22) if rem > 0.1 else v
        elif abs(yaw_err) > c.turn_in_place_rad:
            v = 0.0
        if on_stairs:
            v = max(v, 0.25 if abs(yaw_err) < 0.9 else 0.0)  # keep stepping while correcting heading
        self._my = 0.0
        self._set_speed(v, allow_sprint=allow_sprint and abs(yaw_err) < 0.25)
        return rem, lat, yaw_err

    def _next_turn(self, b: str) -> float:
        names = [w["name"] for w in self.route["waypoints"]]
        if b not in names:
            return 0.0
        k = names.index(b)
        if k == 0 or k + 1 >= len(names):
            return 0.0
        a, c = self.wp[names[k - 1]], self.wp[names[k + 1]]
        h1 = math.atan2(self.wp[b][1] - a[1], self.wp[b][0] - a[0])
        h2 = math.atan2(c[1] - self.wp[b][1], c[0] - self.wp[b][0])
        return _wrap(h2 - h1)

    def _flight_at(self, a: str, seg: str):
        """(prefix, start_xyz, unit_dir_xy) of the flight whose foot (stairs_up) / head (stairs_down) is at wp `a`."""
        pa = self.wp[a]
        for prefix, (lo, hi) in self.flights.items():
            start, end = (lo, hi) if seg == "stairs_up" else (hi, lo)
            ax = end[:2] - start[:2]
            Lf = float(np.linalg.norm(ax))
            if Lf < 1e-6:
                continue
            u = ax / Lf
            n = np.array([-u[1], u[0]])
            if float(np.linalg.norm(pa[:2] - (start[:2] - u * 0.5))) < 1.6 and abs(float((pa[:2] - start[:2]) @ n)) < 0.3:
                return prefix, start, u
        return None

    def _leg_points(self, a: str, b: str, seg: str) -> list[np.ndarray]:
        """Waypoint polyline for a leg (adds a flight-centreline via point where the straight leg would leave it)."""
        pa, pb = self.wp[a], self.wp[b]
        pts = [pa, pb]
        if seg in ("stairs_up", "stairs_down"):
            for prefix, (lo, hi) in self.flights.items():
                start, end = (lo, hi) if seg == "stairs_up" else (hi, lo)
                ax = end[:2] - start[:2]
                Lf = float(np.linalg.norm(ax))
                if Lf < 1e-6:
                    continue
                u = ax / Lf
                n = np.array([-u[1], u[0]])
                # leg starts at this flight's foot?
                if float(np.linalg.norm(pa[:2] - (start[:2] - u * 0.5))) < 1.6 and abs(float((pa[:2] - start[:2]) @ n)) < 0.3:
                    lat_b = float((pb[:2] - start[:2]) @ n)
                    # keep off the flight's walled side (the athletic policy's balance arm scrapes the wall)
                    off = n * float(self.cfg.flight_lat_bias.get(prefix, 0.0))
                    if abs(lat_b) > 0.15:
                        via = np.array([*(end[:2] + u * 0.45 + off), pb[2]])
                        pa0 = np.array([*(pa[:2] + off), pa[2]])
                        pts = [pa0, via, pb]
                    break
        return pts

    def _run_leg(self, d: mujoco.MjData, task: Task) -> bool:
        a, b, seg, stop = task.args["a"], task.args["b"], task.args["seg"], task.args.get("stop", False)
        sv = self._sv
        if "pts" not in sv:
            sv["pts"] = [np.array(q, dtype=np.float64) for q in task.args["pts"]] if task.args.get("pts") \
                else self._leg_points(a, b, seg)
            sv["k"] = 0
            sv["rec"] = 0
            p, _ = self._pose(d)
            # start from the robot itself when it is far from the leg (e.g. after the crate push or a recovery)
            pa0, pb0 = sv["pts"][0], sv["pts"][1]
            ab = pb0[:2] - pa0[:2]
            s_ = float(np.clip((p[:2] - pa0[:2]) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
            if float(np.linalg.norm(p[:2] - (pa0[:2] + s_ * ab))) > 0.8:
                sv["pts"][0] = np.array([p[0], p[1], pa0[2]])
            self._progress_ref = (self.t, None)
        pts = sv["pts"]
        k = sv["k"]
        pa, pb = pts[k], pts[k + 1]
        last = k + 1 == len(pts) - 1
        self.cur_leg = (a, b, seg)
        self.terrain_label = self._terrain_for(seg)
        if hasattr(self.router, "use_strafe_combat"):
            self.router.use_strafe_combat(seg == "strafe" and "strafe" in self.cfg.strafe_seg_types)
        if hasattr(self.router, "use_stair_skill"):
            self.router.use_stair_skill(self.cfg.stair_skill and seg in ("stairs_up", "stairs_down"))
        if seg == "crouch_tunnel":           # crouch-walk under the tunnel roof
            self._stance = self.cfg.tunnel_stance_h
            self._tunnel_crouch = True
        elif getattr(self, "_tunnel_crouch", False):
            self._stance = self.stand_h
            self._tunnel_crouch = False
        p, yaw = self._pose(d)

        # recovery manoeuvre in progress
        if sv.get("recover_until", -1.0) > self.t:
            self._mx = sv["rec_mx"]
            self._my = sv["rec_my"]
            heading = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
            self._face(yaw, heading, max_rate=0.6)
            self._sprint = False
            return False

        next_turn = self._next_turn(b) if last else _wrap(
            math.atan2(pts[k + 2][1] - pb[1], pts[k + 2][0] - pb[0]) - math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
        rem, lat, yerr = self._track_line(d, pa, pb, self._leg_speed(seg), stop=(stop and last),
                                          next_turn=next_turn, allow_sprint=(seg == "sprint"))
        if self.cfg.flight_vy_gain > 0.0 and seg in ("stairs_up", "stairs_down") and self.general:
            self._my = float(np.clip(-self.cfg.flight_vy_gain * lat, -self.cfg.flight_vy_max, self.cfg.flight_vy_max))
        tol = self.cfg.stop_tol_m if (stop and last) else self.cfg.pass_tol_m
        if rem <= tol:
            if not last:
                sv["k"] = k + 1
                self._progress_ref = (self.t, None)
                return False
            if stop:
                self._stop()
                # settle: the final waypoint has to be inside the capture circle
                dist = float(np.linalg.norm(p[:2] - pb[:2]))
                if dist > 0.22 and sv.get("fine_t", 0.0) < 3.0:
                    sv["fine_t"] = sv.get("fine_t", 0.0) + 0.02
                    self._hold_pose(d, pb, yaw, max_v=0.25, min_v=0.18 if self.general else 0.0)
                    return False
            return True
        if not self._check_progress(rem, window_s=self.cfg.leg_stall_s, min_gain=0.10):
            return self._recover(d, task, pa, pb, lat)
        return False

    def _recover(self, d: mujoco.MjData, task: Task, pa: np.ndarray, pb: np.ndarray, lat: float) -> bool:
        sv = self._sv
        sv["rec"] = sv.get("rec", 0) + 1
        p, yaw = self._pose(d)
        heading = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        if sv["rec"] > self.cfg.max_recoveries:
            self._task_fail(f"{task.label} stalled at ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) after {sv['rec'] - 1} recoveries")
            return False
        left_ok = self._probe_clear(d, heading, +0.35)
        right_ok = self._probe_clear(d, heading, -0.35)
        # strafe toward the leg line if possible, else toward whichever side is clear; back off a little
        side = -math.copysign(1.0, lat) if abs(lat) > 0.08 else (1.0 if left_ok else -1.0)
        if side > 0 and not left_ok and right_ok:
            side = -1.0
        if side < 0 and not right_ok and left_ok:
            side = 1.0
        sv["rec_my"] = 0.6 * side
        on_flight = task.args.get("seg") in ("stairs_up", "stairs_down")
        sv["rec_mx"] = self.cfg.stairs_recover_mx if on_flight else -0.35
        sv["recover_until"] = self.t + 1.6
        self._progress_ref = (self.t + 1.6, None)
        self.recoveries.append({"t": round(self.t, 2), "task": task.label, "pos": [round(float(v), 2) for v in p],
                                "lat": round(lat, 3), "side": side, "n": sv["rec"]})
        self.log(f"[RouteSoldier t={self.t:7.2f}s]    stall in {task.label} at ({p[0]:.2f},{p[1]:.2f}) lat={lat:+.2f} "
                 f"-> recovery #{sv['rec']} (back + strafe {'left' if side > 0 else 'right'})")
        return False

    # ------------------------------------------------------------------
    # Mode switches
    # ------------------------------------------------------------------
    def _run_mode(self, d: mujoco.MjData, task: Task) -> bool:
        r = self.router
        st = self._stage_time()
        self._stop()
        want_general = task.args["want"] == "GENERAL"
        if want_general:
            if r.general_mode_ready and self._sv.get("cmd"):
                return st > 0.8
            if st > 0.4 and not self._sv.get("cmd"):
                r.set_rifle_slung(True)
                self._sv["cmd"] = True
            if st > 8.0:
                self._task_fail("sling did not complete")
            return False
        if st > 0.8 and not self._sv.get("cmd"):
            r.set_rifle_slung(False)
            self._sv["cmd"] = self.t
        if self._sv.get("cmd") and r.combat_mode_ready and st > 2.0 and (r.rifle_two_hand_ready or st > 5.8):
            return True
        if st > 10.0:
            self._task_fail("rifle draw did not complete")
        return False

    # ------------------------------------------------------------------
    # Firing stations
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Weapon (sim/weapons): fire modes, cycling, magazine + timed reload, per-weapon projectile and recoil
    def attach_weapon(self, weapon_id: str, firing_cfg: dict[str, Any]) -> None:
        from sim.weapons.mechanism import make_mechanisms, recoil_scale
        from sim.weapons.spec import load_weapon

        self.weapon = load_weapon(weapon_id)
        self.weapon_mechs = make_mechanisms(self.weapon)
        self.weapon_fire_cfg = {"primary": dict(firing_cfg)}
        if "alt_fire" in firing_cfg:
            self.weapon_fire_cfg["alt"] = {**firing_cfg, **firing_cfg["alt_fire"]}
        self._recoil_scale = {"primary": recoil_scale(self.weapon)}
        if "alt" in self.weapon_mechs:
            self._recoil_scale["alt"] = recoil_scale(self.weapon, alt=True)
        self.log(f"[RouteSoldier] weapon {weapon_id}: modes {list(self.weapon_mechs)} "
                 f"recoil x{self._recoil_scale['primary']:.2f} mag {self.weapon_mechs['primary'].capacity}")

    def _active_mode(self) -> str:
        m = self.cfg.fire_mode
        if "alt" not in self.weapon_mechs or not m.startswith("alt"):
            return "primary"
        if m == "alt":
            return "alt"
        return "alt" if self.weapon_mechs["alt"].rounds > 0 else "primary"  # alt_first

    def _muzzle_velocity(self) -> float:
        if self.weapon_fire_cfg:
            return float(self.weapon_fire_cfg[self._active_mode()].get("muzzle_velocity_mps", 884.0))
        return float(self.bullets.firing_cfg.get("muzzle_velocity_mps", 884.0))

    def _weapon_tick(self, d: mujoco.MjData) -> None:
        """Rounds due this tick leave the muzzle (bursts span several ticks); recoil scales per weapon / mode."""
        for mode, mech in self.weapon_mechs.items():
            fc = self.weapon_fire_cfg[mode]
            for _rnd in mech.update(self.t):
                self.bullets.spawn_shot(d, speed=float(fc["muzzle_velocity_mps"]), pellets=int(fc.get("pellets", 1)),
                                        spread_deg=float(fc["spread_deg"]), projectile=str(fc.get("projectile", "bullet")),
                                        blast_radius=float(fc.get("blast_radius_m", 0.0)),
                                        max_flight_time=float(fc.get("max_flight_time_s", 0.6)))
                k = self._recoil_scale.get(mode, 1.0)
                self.router.trigger_recoil_kick(pitch_kick_rad=0.052 * min(k, 1.6), max_pitch_rad=min(0.24 * k, 0.30),
                                                yaw_jitter_rad=0.016 * k, max_yaw_rad=min(0.06 * k, 0.12))

    def weapon_summary(self) -> dict[str, Any] | None:
        if self.weapon is None:
            return None
        return {"weapon": self.weapon.id, "category": self.weapon.category,
                "modes": {k: m.summary() for k, m in self.weapon_mechs.items()},
                "pellets_fired": int(getattr(self.bullets, "pellets_fired", 0)),
                "explosions": int(getattr(self.bullets, "explosions", 0))}

    def _weapon_state_dict(self) -> dict[str, Any] | None:
        if not self.weapon_mechs:
            return None
        mode = self._active_mode()
        mech, fc = self.weapon_mechs[mode], self.weapon_fire_cfg[mode]
        return {"weapon_id": self.weapon.id, "mode": mode, "projectile": str(fc.get("projectile", "bullet")),
                "muzzle_velocity_mps": float(fc["muzzle_velocity_mps"]), "spread_deg": float(fc["spread_deg"]),
                "pellets": int(fc.get("pellets", 1)), "blast_radius_m": float(fc.get("blast_radius_m", 0.0)),
                "rounds_left": mech.rounds, "capacity": mech.capacity, "ready": mech.ready(self.t),
                "reloading": mech.is_reloading(self.t)}

    def _fire_control_step(self, d, sid: str, tinfo: dict[str, Any], gid: int, tgt: np.ndarray, mz: np.ndarray,
                           fwd: np.ndarray):
        """Build FireControlInputs (ground-truth track until perception exists) and run the attached FCS."""
        from sim.fire_control.interfaces import FireControlInputs, MuzzleState, TargetTrack, WeaponState

        ws = self._weapon_state_dict()
        weapon = WeaponState(**ws) if ws else WeaponState(
            weapon_id="m4a1", mode="primary", projectile="bullet",
            muzzle_velocity_mps=float(self.bullets.firing_cfg.get("muzzle_velocity_mps", 884.0)),
            spread_deg=float(self.bullets.firing_cfg.get("spread_deg", 0.07)), pellets=1, blast_radius_m=0.0,
            rounds_left=999, capacity=999, ready=self._pending_shot is None, reloading=False)
        est = self._mover_est.get(gid)
        track = TargetTrack(track_id=tinfo["geom"], position_w=tuple(float(v) for v in d.geom_xpos[gid]),
                            velocity_w=tuple(float(v) for v in (est["v"] if est else np.zeros(3))),
                            size_m=2.0 * float(tinfo.get("half", 0.28)), source="truth", t_last_seen=self.t)
        R = d.xmat[self.bullets.rifle_body_id].reshape(3, 3)
        _p, yaw = self._pose(d)
        inp = FireControlInputs(t=self.t, muzzle=MuzzleState(tuple(mz), tuple(fwd), tuple(R[:, 2])), weapon=weapon,
                                tracks=[track], laser_range=self.fc_sensors.laser_range(d) if self.fc_sensors else None,
                                body_yaw_w=yaw, aim_yaw_cmd=self._aim_yaw, aim_pitch_cmd=self._aim_pitch,
                                selected_track=tinfo["geom"])
        return self.fire_control.update(inp)

    def _target_point(self, d: mujoco.MjData, gid: int, rng: float) -> tuple[np.ndarray, np.ndarray]:
        """Aim point for a plate: current centre (static) or lead-compensated (moving). Returns (point, velocity)."""
        pos = d.geom_xpos[gid].copy()
        t_flight = rng / max(self._muzzle_velocity(), 1.0)
        if self.weapon is not None:
            # gravity holdover (slow grenades / rockets); negligible for rifle bullets
            pos[2] += 0.5 * float(self.bullets.firing_cfg.get("gravity_mps2", 9.81)) * t_flight ** 2
        est = self._mover_est.get(gid)
        if est is None:
            return pos, np.zeros(3)
        v = est["v"]
        return pos + v * (t_flight + self.cfg.mover_latency_s), v

    def _update_movers(self, d: mujoco.MjData, gids: list[int]) -> None:
        for gid in gids:
            pos = d.geom_xpos[gid].copy()
            est = self._mover_est.setdefault(gid, {"p": pos, "v": np.zeros(3), "t": self.t})
            dt = self.t - est["t"]
            if dt > 1e-6:
                v_raw = (pos - est["p"]) / dt
                est["v"] = 0.6 * est["v"] + 0.4 * v_raw   # observed velocity (EMA over 50 Hz finite differences)
            est["p"], est["t"] = pos, self.t

    def _los_target(self, d: mujoco.MjData) -> tuple[int, float]:
        """First non-robot geom along the barrel axis (what a shot would hit, ignoring spread/drop)."""
        pos, fwd, _u, _r = self.bullets.get_muzzle_frame(d)
        dist, g = ray_skip_bodies(self.m, d, pos, fwd, self.robot_bodies)
        return g, dist

    def _resolve_pending_shot(self) -> None:
        ps = self._pending_shot
        if ps is None:
            return
        b = self.bullets
        hits_now = int(b.hits)
        names_now = len(b.target_hit_names)
        if names_now > ps["_names0"]:
            name = b.target_hit_names[ps["_names0"]]
            ps["hit_geom"] = name
            ps["hit"] = name == ps["target"]
            ps["wrong_target"] = (name != ps["target"]) and not name.startswith(f"target_plate_{ps['station']}_")
            ps["hit_station_plate"] = name.startswith(f"target_plate_{ps['station']}_")
        elif hits_now > ps["_hits0"]:
            ps["hit_geom"] = "world"
            ps["hit"] = False
        elif self.t - ps["t"] > 0.7:
            ps["hit_geom"] = "none"
            ps["hit"] = False
        else:
            return
        # lead error at impact: barrel direction vs. muzzle -> target position now (mover has moved)
        if ps.get("_gid") is not None and self._d is not None:
            tp = self._d.geom_xpos[ps["_gid"]]
            v = tp - ps["_muzzle"]
            ang = math.acos(float(np.clip(np.dot(v / max(np.linalg.norm(v), 1e-9), ps["_fwd"]), -1.0, 1.0)))
            ps["err_at_impact_deg"] = math.degrees(ang)
            ps["t_resolve"] = self.t
        for k in [k for k in ps if k.startswith("_")]:
            ps.pop(k)
        self._pending_shot = None

    def _run_station(self, d: mujoco.MjData, task: Task) -> bool:
        cfg = self.cfg
        sid = task.args["sid"]
        st = self.route["stations"][sid]
        sv = self._sv
        p, yaw = self._pose(d)
        self.cur_station = sid
        self.cur_leg = None
        rec = self.station_log.setdefault(sid, {"t_arrive": None, "t_last_hit": None, "t_done": None,
                                                 "stance_cmd": st["stance"], "stance_adapt": [],
                                                 "targets": {}})
        if "phase" not in sv:
            sv.update(phase="ARRIVE", t_phase=self.t)
            rec["t_arrive"] = round(self.t, 3)
            static = [t for t in st["targets"] if not t["moving"]]
            moving = [t for t in st["targets"] if t["moving"]]
            sv["targets"] = static + moving
            sv["idx"] = 0
            sv["stance"] = {"crouch": cfg.crouch_height, "kneel": cfg.kneel_height}.get(st["stance"], self.stand_h)
        goal = np.array(st["pos"][:2])
        yaw_st = float(st["yaw"])
        if cfg.kneel_face_targets and st["stance"] == "kneel" and st["targets"]:
            # face the middle of the plates, split so the waist works around half the barrel-offset bias
            tp = np.array([d.geom_xpos[self.target_gid[t["geom"]]][:2] for t in st["targets"]])
            bearings = np.arctan2(tp[:, 1] - goal[1], tp[:, 0] - goal[0])
            mid = math.atan2(float(np.mean(np.sin(bearings))), float(np.mean(np.cos(bearings))))
            yaw_st = _wrap(mid + 0.5 * cfg.aim_yaw_bias - cfg.body_yaw_offset - cfg.kneel_yaw_twist_rad)
        mover_gids = [self.target_gid[t["geom"]] for t in st["targets"] if t["moving"]]
        self._update_movers(d, mover_gids)
        ph = sv["phase"]
        if ph == "ARRIVE":
            ex, ey, yerr = self._hold_pose(d, goal, yaw_st, max_v=0.3)
            ok = math.hypot(ex, ey) < 0.15 and abs(yerr) < 0.08
            sv["ok_t"] = sv.get("ok_t", 0.0) + 0.02 if ok else 0.0
            if sv["ok_t"] > 0.3 or self.t - sv["t_phase"] > 6.0:
                if os.environ.get("GNDM_AIM_DBG"):
                    self.log(f"[aimdbg] {sid} arrive: yaw_st={math.degrees(yaw_st):+.1f} yaw={math.degrees(yaw):+.1f} "
                             f"pos_err={math.hypot(ex, ey):.2f} ok={sv['ok_t'] > 0.3}")
                self._stop()
                sv.update(phase="STANCE", t_phase=self.t)
            return False
        if ph == "STANCE":
            self._stop()
            self._stance = sv["stance"]
            settle = 3.0 if st["stance"] == "kneel" else (1.8 if st["stance"] == "crouch" else 0.6)
            if self.t - sv["t_phase"] > settle:
                sv.update(phase="ENGAGE", t_phase=self.t)
            return False
        if ph == "ENGAGE":
            self.engaging = True
            done = self._engage(d, sv, sid, st, rec)
            if done:
                self.engaging = False
                sv.update(phase="RISE", t_phase=self.t)
            return False
        if ph == "RISE":
            self._stop()
            self._aim_yaw *= 0.9
            self._aim_pitch *= 0.9
            self._stance = self.stand_h
            rise = 2.5 if st["stance"] == "kneel" else (1.5 if st["stance"] == "crouch" else 0.4)
            if self.t - sv["t_phase"] > rise:
                rec["t_done"] = round(self.t, 3)
                self.cur_station = None
                return True
        return False

    def _engage(self, d: mujoco.MjData, sv: dict[str, Any], sid: str, st: dict[str, Any], rec: dict[str, Any]) -> bool:
        cfg = self.cfg
        self._mx = self._my = 0.0
        self._sprint = False
        p, yaw = self._pose(d)
        self._resolve_pending_shot()
        if sv["idx"] >= len(sv["targets"]):
            self._turn = 0.0
            return self._pending_shot is None
        tinfo = sv["targets"][sv["idx"]]
        gid = self.target_gid[tinfo["geom"]]
        trec = rec["targets"].setdefault(tinfo["geom"], {"shots": 0, "hit": False, "first_shot_hit": None,
                                                           "moving": bool(tinfo["moving"])})
        if "tphase" not in sv:
            sv.update(tphase="AIM", t_t=self.t, iy=0.0, ip=0.0, shots=0, t_last=-9.0, blocked_t=0.0)
        mz, fwd, _u, _r = self.bullets.get_muzzle_frame(d)
        rng0 = float(np.linalg.norm(d.geom_xpos[gid] - mz))
        tgt, _vel = self._target_point(d, gid, rng0)
        v = tgt - mz
        rng = float(np.linalg.norm(v))
        yaw_t = math.atan2(v[1], v[0])
        pit_t = math.atan2(v[2], math.hypot(v[0], v[1]))
        yaw_f = math.atan2(fwd[1], fwd[0])
        pit_f = math.atan2(fwd[2], math.hypot(fwd[0], fwd[1]))
        yaw_err, pit_err = _wrap(yaw_t - yaw_f), pit_t - pit_f
        # body heading follows the target bearing (gently when kneeling)
        yaw_to_tgt = math.atan2(tgt[1] - p[1], tgt[0] - p[0])
        body_err = _wrap(yaw_to_tgt - cfg.body_yaw_offset - yaw)
        kneel = st["stance"] == "kneel"
        dead = 0.30 if kneel else 0.08
        self._turn = float(np.clip(1.0 * body_err, -0.5, 0.5)) if abs(body_err) > dead else 0.0
        if abs(body_err) > (0.45 if kneel else 0.25):
            self._turn = math.copysign(max(abs(self._turn), 0.6), body_err)
        horiz = math.hypot(tgt[0] - mz[0], tgt[1] - mz[1])
        yaw_ff = _wrap(yaw_to_tgt - yaw) + cfg.aim_yaw_bias
        pitch_ff = cfg.aim_pitch_bias - math.atan2(tgt[2] - mz[2], max(horiz, 0.5))
        if self.t - sv["t_t"] > 0.30:
            sv["iy"] = float(np.clip(sv["iy"] + cfg.aim_gain * yaw_err, -0.45, 0.45))
            sv["ip"] = float(np.clip(sv["ip"] - cfg.aim_gain * pit_err, -0.45, 0.45))
        self._aim_yaw = float(np.clip(yaw_ff + sv["iy"], -0.52, 0.52))
        self._aim_pitch = float(np.clip(pitch_ff + sv["ip"], -0.62, 0.62))
        half_ang = math.atan2(float(tinfo.get("half", 0.28)), max(rng, 0.5))
        fire_tol = float(np.clip(cfg.aim_fire_frac * half_ang, cfg.aim_fire_floor_rad, cfg.aim_fire_cap_rad))
        err = math.hypot(yaw_err, pit_err)
        max_shots = cfg.max_shots_moving if tinfo["moving"] else cfg.max_shots_static
        if self._pending_shot is not None:
            return False
        if trec["hit"] or sv["shots"] >= max_shots or (self.t - sv["t_t"] > cfg.aim_timeout_s + 4.0 * sv["shots"]):
            if not trec["hit"] and sv["shots"] == 0:
                trec["note"] = "never got a firing solution"
            if self.fc_recorder is not None:
                self.fc_recorder.outcome(sid, tinfo["geom"], trec)
            sv["idx"] += 1
            sv.pop("tphase")
            return False
        if self.t - sv["t_last"] < cfg.shot_interval_s:
            return False
        settled = self.t - sv["t_t"] > 0.5
        if self.fire_control is not None:
            fco = self._fire_control_step(d, sid, tinfo, gid, tgt, mz, fwd)
            self._aim_yaw, self._aim_pitch, self._turn = fco.aim_yaw_cmd, fco.aim_pitch_cmd, fco.body_turn_cmd
            err = 0.0 if fco.fire else float("inf")
            settled = True
        if self.fc_recorder is not None:
            lr = self.fc_sensors.laser_range(d) if self.fc_sensors is not None else None
            px = self.fc_sensors.project_to_gun_camera(d, tgt) if self.fc_sensors is not None else None
            self.fc_recorder.tick(t=self.t, station=sid, target=tinfo["geom"], moving=bool(tinfo["moving"]),
                                  truth_w=d.geom_xpos[gid], muzzle_w=mz, fwd_w=fwd, yaw_err=yaw_err, pit_err=pit_err,
                                  fire_tol=fire_tol, aim_yaw_cmd=self._aim_yaw, aim_pitch_cmd=self._aim_pitch,
                                  laser_range=None if lr is None else lr.range_m, truth_range=rng, gun_cam_px=px,
                                  weapon=self._weapon_state_dict(), settled=settled, blocked=False)
        if os.environ.get("GNDM_AIM_DBG") and int(self.t * 50) % 25 == 0:
            self.log(f"[aimdbg t={self.t:7.2f}] {tinfo['geom']} rng={rng:.1f} yaw_err={math.degrees(yaw_err):+.1f} "
                     f"pit_err={math.degrees(pit_err):+.1f} tol={math.degrees(fire_tol):.2f} aim=({self._aim_yaw:+.2f},"
                     f"{self._aim_pitch:+.2f}) i=({sv['iy']:+.2f},{sv['ip']:+.2f}) body_err={math.degrees(body_err):+.1f} yaw={math.degrees(yaw):+.1f} brg={math.degrees(yaw_to_tgt):+.1f}")
        if err < fire_tol and settled:
            # line of sight along the barrel: never shoot into our own cover
            g_los, d_los = self._los_target(d)
            static_ok = (g_los == gid) if not tinfo["moving"] else True
            blocked = g_los >= 0 and g_los not in self.target_station and 0.0 <= d_los < rng - 0.6
            if blocked:
                sv["blocked_t"] += 0.02
                if sv["blocked_t"] > 1.2 and self._stance < self.stand_h - 0.02:
                    old = self._stance
                    self._stance = min(self.stand_h, self._stance + 0.04)
                    sv["stance"] = self._stance
                    rec["stance_adapt"].append({"t": round(self.t, 2), "from": round(old, 3), "to": round(self._stance, 3),
                                                "blocked_by": mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g_los)})
                    sv["blocked_t"] = 0.0
                return False
            if not static_ok:
                return False
            # angular error vs. the plate centre at trigger (SPEC angular_error_deg), miss distance at range
            c_now = d.geom_xpos[gid].copy()
            vc = c_now - mz
            ang_c = math.acos(float(np.clip(np.dot(vc / max(np.linalg.norm(vc), 1e-9), fwd), -1.0, 1.0)))
            miss = float(np.linalg.norm(np.cross(fwd, vc)))
            if self.weapon_mechs:
                mode = self._active_mode()
                if not self.weapon_mechs[mode].pull_trigger(self.t):
                    return False          # cycling (pump / bolt), reloading or empty: keep aiming
                self._weapon_tick(d)      # first round now; the rest of a burst follows at the cyclic rate
            else:
                self.bullets.spawn_shot(d)
                self.router.trigger_recoil_kick()
            sv["shots"] += 1
            sv["t_last"] = self.t
            trec["shots"] += 1
            shot = {"t": round(self.t, 3), "station": sid, "target": tinfo["geom"], "moving": bool(tinfo["moving"]),
                    "shot_idx": sv["shots"], "range_m": round(rng0, 2), "ang_err_deg": math.degrees(ang_c),
                    "aim_err_pred_deg": math.degrees(err), "miss_dist_m": miss, "stance_cmd": round(self._stance, 3),
                    "_names0": len(self.bullets.target_hit_names), "_hits0": int(self.bullets.hits),
                    "_gid": gid, "_muzzle": mz.copy(), "_fwd": fwd.copy()}
            self.shots.append(shot)
            self._pending_shot = shot
            if self.fc_recorder is not None:
                self.fc_recorder.shot(shot)
            self.log(f"[RouteSoldier t={self.t:7.2f}s] FIRE {sid.upper()} #{sv['shots']} at {tinfo['geom']} "
                     f"(err {math.degrees(ang_c):.2f} deg, tol {math.degrees(fire_tol):.2f})")
        return False

    def on_shot_resolved_update(self) -> None:
        """Book hit/first-shot results onto the station record (called every tick)."""
        for s in self.shots:
            if s.get("_booked") or "hit" not in s:
                continue
            s["_booked"] = True
            rec = self.station_log.get(s["station"], {})
            trec = rec.get("targets", {}).get(s["target"])
            if trec is None:
                continue
            if s["shot_idx"] == 1:
                trec["first_shot_hit"] = bool(s["hit"])
            if s["hit"]:
                trec["hit"] = True
                rec["t_last_hit"] = round(s["t"], 3)

    # ------------------------------------------------------------------
    # Doors
    # ------------------------------------------------------------------
    def _door_frame(self, door: str, a: str, b: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        info = self.door_info[door]
        c = np.array(info["center"][:2], dtype=np.float64)
        ab = self.wp[b][:2] - self.wp[a][:2]
        u = ab / max(float(np.linalg.norm(ab)), 1e-9)
        n = np.array([-u[1], u[0]])
        return c, u, n, math.atan2(u[1], u[0])

    def _run_hand_door(self, d: mujoco.MjData, task: Task) -> bool:
        door, a, b = task.args["door"], task.args["a"], task.args["b"]
        info = self.door_info[door]
        sv = self._sv
        self.cur_leg = (a, b, "door")
        q = abs(float(d.qpos[info["qadr"]]))
        sv["qmax"] = max(sv.get("qmax", 0.0), q)
        if sv.get("recover_until", -1.0) > self.t:
            p, yaw = self._pose(d)
            c, u, n, hdg = self._door_frame(door, a, b)
            self._face(yaw, hdg, max_rate=0.6)
            self._mx, self._my = sv["rec_mx"], sv["rec_my"]
            return False
        if "lane" not in sv:
            sv["lane"] = (self.wp[a], self.wp[b])
            self._progress_ref = (self.t, None)
        pa, pb = sv["lane"]
        rem, lat, _ = self._track_line(d, pa, pb, self.cfg.v_door, stop=False, next_turn=self._next_turn(b))
        if rem < self.cfg.pass_tol_m:
            self.log(f"[RouteSoldier t={self.t:7.2f}s]    through {door} (|q| max {sv['qmax']:.2f} rad)")
            return True
        if not self._check_progress(rem, window_s=10.0, min_gain=0.10):
            sv["rec"] = sv.get("rec", 0) + 1
            if sv["rec"] > 3:
                self._task_fail(f"{door}: door push stalled (|q|={q:.2f})")
                return False
            # back off straight and retry (the offhand cooldown re-arms after 4.5 s)
            sv["rec_mx"], sv["rec_my"] = -0.35, float(np.clip(-1.2 * lat, -0.4, 0.4))
            sv["recover_until"] = self.t + 2.5
            self._progress_ref = (self.t + 2.5, None)
            self.recoveries.append({"t": round(self.t, 2), "task": task.label, "q": round(q, 3), "n": sv["rec"]})
            self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} push stalled (|q|={q:.2f}) -> back off & retry #{sv['rec']}")
        return False

    def _kickplate_face_a(self, d: mujoco.MjData, door: str, c: np.ndarray, u: np.ndarray) -> float:
        info = self.door_info[door]
        gid = info["kickplate_gid"]
        if gid < 0:
            return float((d.xpos[info["bid"]][:2] - c) @ u) - 0.06
        R = d.geom_xmat[gid].reshape(3, 3)
        half = self.m.geom_size[gid]
        u3 = np.array([u[0], u[1], 0.0])
        ext = float(np.sum(np.abs(R.T @ u3) * half))
        return float((d.geom_xpos[gid][:2] - c) @ u) - ext

    def _kick_goal(self, d: mujoco.MjData, door: str, a: str, b: str) -> tuple[np.ndarray, float, float]:
        cfg = self.cfg
        c, u, n, hdg = self._door_frame(door, a, b)
        info = self.door_info[door]
        l_hinge = float((np.array(info["hinge"][:2]) - c) @ n)
        point_l = -math.copysign(cfg.kick_point_lat_m, l_hinge)  # latch side
        face_a = self._kickplate_face_a(d, door, c, u)
        goal = np.array([face_a + cfg.kick_target_depth_m - cfg.kick_standoff_m, point_l - cfg.kick_target_lat_m])
        return goal, point_l, face_a

    def _to_door(self, p: np.ndarray, c: np.ndarray, u: np.ndarray, n: np.ndarray) -> tuple[float, float]:
        rel = p[:2] - c
        return float(rel @ u), float(rel @ n)

    def _from_door(self, al: np.ndarray, c: np.ndarray, u: np.ndarray, n: np.ndarray) -> np.ndarray:
        return c + u * al[0] + n * al[1]

    def _run_kick_prep(self, d: mujoco.MjData, task: Task) -> bool:
        """COMBAT: precise station keeping onto the strike line, square to the door (before slinging)."""
        door, a, b = task.args["door"], task.args["a"], task.args["b"]
        c, u, n, hdg = self._door_frame(door, a, b)
        goal, _pl, _fa = self._kick_goal(d, door, a, b)
        pre = self._from_door(np.array([goal[0] - 0.55, goal[1]]), c, u, n)
        self.cur_leg = (a, b, "door")
        ex, ey, yerr = self._hold_pose(d, pre, hdg, max_v=0.3)
        ok = math.hypot(ex, ey) < 0.10 and abs(yerr) < 0.06
        self._sv["ok_t"] = self._sv.get("ok_t", 0.0) + 0.02 if ok else 0.0
        if self._sv["ok_t"] > 0.4 or self._stage_time() > 12.0:
            self._stop()
            return True
        return False

    def _run_kick_door(self, d: mujoco.MjData, task: Task) -> bool:
        cfg = self.cfg
        r = self.router
        door, a, b = task.args["door"], task.args["a"], task.args["b"]
        info = self.door_info[door]
        c, u, n, hdg = self._door_frame(door, a, b)
        sv = self._sv
        p3, yaw_w = self._pose(d)
        pa_, pl_ = self._to_door(p3, c, u, n)
        yaw = _wrap(yaw_w - hdg)  # door-frame yaw (0 = square to the door)
        q = abs(float(d.qpos[info["qadr"]]))
        self.cur_leg = (a, b, "door")
        nk = self.kick_attempts.get(door, 0)
        ph = sv.setdefault("ph", "ALIGN0")

        def face(yaw_des_door: float, max_rate: float = 1.0) -> float:
            return self._face(yaw_w, hdg + yaw_des_door, max_rate=max_rate)

        goal, point_l, face_a = self._kick_goal(d, door, a, b)
        entry = np.array([goal[0] - 1.4, goal[1]])
        if ph == "KICK" and q >= 0.35:
            self.kick_opened.add(door)
        if ph.startswith("ALIGN") and door in self.kick_opened and q >= 0.35 and not sv.get("breached"):
            # restarted after a fall during a kick that did open the door: go straight through
            sv["breached"] = True
            sv["ph"] = "ENTER"
            sv["a_enter"] = None
            self._progress_ref = (self.t, None)
            self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} already kicked open (|q|={q:.2f} rad) -> enter")
            return False
        if ph.startswith("ALIGN") and q > 0.35 and not sv.get("breached") and door not in self.kick_opened:
            # Any ALIGN phase -- before the first kick or while re-squaring after a missed one -- means the door was
            # not opened by a kick (hands / body walked into it). Never credit the next kick for an already-open door.
            when = "before any kick" if nk == 0 else f"while realigning after missed kick #{nk}"
            self._task_fail(f"{door}: unlatched by incidental contact {when} (|q|={q:.2f})")
            return False
        if self._stage_time() > cfg.kick_align_timeout_s and ph.startswith("ALIGN"):
            self._task_fail(f"{door}: kick alignment timed out")
            return False

        r.scan_wall_cap_m = cfg.kick_scan_wall_cap_m if ph.startswith("ALIGN") else None
        close = cfg.kick_no_turn_near_door and (face_a - pa_) < cfg.kick_turn_clear_m
        if ph in ("ALIGN0", "ALIGN5", "ALIGN6") and close:
            # Too close to turn safely: back straight off first (ALIGN3 holds turn at 0 while close).
            sv["ph"] = ph = "ALIGN3"
            sv.pop("t3", None)
        if ph == "ALIGN3":  # retreat straight back holding the door heading
            self._stop()
            face(0.0)
            self._mx = -0.40
            if close:
                self._turn = 0.0
                tc = sv.setdefault("t_clear", self.t)
                if self.t - tc > cfg.kick_clear_timeout_s:
                    self._task_fail(f"{door}: could not back clear of the door to realign "
                                    f"({face_a - pa_:.2f} m from it after {cfg.kick_clear_timeout_s:.0f} s)")
                    return False
                return False
            sv.pop("t_clear", None)
            lat = abs(pl_ - goal[1])
            back_a = entry[0] - 0.3 - 0.8 * max(0.0, lat - 0.30)
            t3 = sv.setdefault("t3", self.t)
            if pa_ < back_a or self.t - t3 > 8.0:
                sv["ph"] = "ALIGN0"
                sv.pop("t3", None)
            return False
        if ph == "ALIGN5":  # short back-up while re-squaring
            self._stop()
            if self.t - sv.get("t5", self.t) > 1.0 and not cfg.kick_pivot_realign:  # pivot mode: back straight, square later
                self._turn = float(np.clip(3.0 * _wrap(cfg.kick_creep_yaw_bias - yaw), -1.0, 1.0))
            self._mx = -0.40
            back = sv.get("back5", 0.9)
            if self.t - sv.get("t5", self.t) > 1.5 + 3.0 * back or pa_ < goal[0] - back:
                sv["ph"] = "ALIGN1"
            return False
        if ph == "ALIGN6":  # pivot in place onto the door heading (lateral stance already fine)
            self._stop()
            self._mx = cfg.kick_settle_mx
            err = _wrap(cfg.kick_creep_yaw_bias - yaw)
            w = float(np.clip(2.5 * err, -0.7, 0.7))
            if abs(w) < 0.35:
                w = math.copysign(0.35, err)
            self._turn = w
            if pa_ > goal[0] - 0.05:  # drifting onto the door while turning: ease back so the hands stay clear
                self._mx = -0.15
            if abs(err) < 0.12 or self.t - sv.get("t6", self.t) > 4.0:
                sv["ph"] = "ALIGN2"
                sv["t_stop"] = self.t
            return False
        if ph == "ALIGN0":  # car-like walk to the entry point on the strike line
            if abs(pl_ - goal[1]) < 0.30 and pa_ < goal[0] - 0.30 and abs(yaw) < 0.8:
                sv["ph"] = "ALIGN1"
                return False
            if pa_ > entry[0] + 0.25 and abs(pl_ - goal[1]) > 0.30:
                sv["ph"] = "ALIGN3"
                return False
            vec_l = entry - np.array([pa_, pl_])
            dist = float(np.linalg.norm(vec_l))
            yerr = face(math.atan2(vec_l[1], vec_l[0]))
            self._mx = 0.22 + 0.18 * max(0.0, math.cos(yerr))
            self._my = 0.0
            self._sprint = False
            if dist <= 0.30:
                sv["ph"] = "ALIGN1"
            return False
        if ph == "ALIGN1":  # slow line-following creep onto the stance
            line_l = goal[1] + sv.get("line_off", 0.0)
            a_w = self._from_door(np.array([entry[0] - 0.6, line_l]), c, u, n)
            b_w = self._from_door(np.array([goal[0], line_l]), c, u, n)
            rem, _lat, _ = self._track_line(d, a_w, b_w, cfg.kick_creep_v_frac * self.max_vx, stop=True)
            if rem > 0.05 + cfg.kick_creep_stop_early_m:
                if rem < 0.45:
                    des = float(np.clip(0.8 * (line_l - pl_), -0.15, 0.15)) + cfg.kick_creep_yaw_bias
                    self._turn = float(np.clip(3.0 * _wrap(des - yaw), -1.0, 1.0))
                self._mx = max(self._mx, cfg.kick_creep_mx_min)
                return False
            sv["ph"] = "ALIGN2"
            sv["t_stop"] = self.t
            return False
        if ph == "ALIGN2":  # stand, settle, verify stance
            self._stop()
            self._mx = cfg.kick_settle_mx
            if self.t - sv["t_stop"] < 0.5:
                return False
            ex, ey = float(goal[0] - pa_), float(goal[1] - pl_)
            lat_ok = cfg.kick_accept_ey_m[0] <= ey <= cfg.kick_accept_ey_m[1]
            lat_near = cfg.kick_accept_ey_m[0] - 0.15 <= ey <= cfg.kick_accept_ey_m[1] + 0.15
            if not lat_ok:
                sv["line_off"] = float(np.clip(sv.get("line_off", 0.0) + 0.7 * ey, -0.35, 0.35))
            nre = sv.get("realigns", 0)
            if cfg.kick_pivot_realign and lat_near and abs(yaw) > cfg.kick_accept_yaw_rad and sv.get("n6", 0) < 4:
                sv["n6"] = sv.get("n6", 0) + 1
                sv["ph"] = "ALIGN6"
                sv["t6"] = self.t
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} stance yaw off (ey={ey:+.2f} yaw={yaw:+.2f}) -> pivot")
                return False
            if lat_near and (not lat_ok or abs(yaw) > cfg.kick_accept_yaw_rad) and nre < cfg.max_kick_realigns \
                    and sv.get("n5", 0) < 3:
                sv["n5"] = sv.get("n5", 0) + 1
                sv["back5"] = 0.9 if lat_ok else 1.5
                sv["realigns"] = nre + 1
                sv["ph"] = "ALIGN5"
                sv["t5"] = self.t
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} stance slightly off (ey={ey:+.2f} yaw={yaw:+.2f}) -> re-square")
                return False
            if ((not lat_ok) or abs(yaw) > cfg.kick_accept_yaw_rad) and nre < cfg.max_kick_realigns:
                sv["realigns"] = nre + 1
                sv["ph"] = "ALIGN3"
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} stance off (ex={ex:+.2f} ey={ey:+.2f} yaw={yaw:+.2f}) -> back off")
                return False
            if ex > 0.12 + cfg.kick_creep_stop_early_m and nre < cfg.max_kick_realigns:
                sv["realigns"] = nre + 1
                sv["ph"] = "ALIGN1"
                return False
            sv["ph"] = "SETTLE"
            sv["t_settle"] = self.t
            return False
        if ph == "SETTLE":
            self._stop()
            if self.t - sv["t_settle"] > 0.12:
                tgt_l = float(np.clip(point_l, pl_ - 0.26, pl_ - 0.06))  # right foot: right of the pelvis
                tgt_a = float(np.clip(face_a + cfg.kick_target_depth_m, pa_ + 0.50, pa_ + 0.75))
                floor_z = float(info.get("floor_z", 0.0))
                xy = self._from_door(np.array([tgt_a, tgt_l]), c, u, n)
                tgt = np.array([xy[0], xy[1], floor_z + cfg.kick_target_z_m])
                if r.start_kick(tgt, floor_z=floor_z):
                    self.kick_attempts[door] = nk + 1
                    sv["ph"] = "KICK"
                    self.log(f"[RouteSoldier t={self.t:7.2f}s]    KICK #{nk + 1} {door} target=({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f}) "
                             f"rel_a={tgt_a - pa_:.2f}")
                else:
                    self._task_fail("router refused KICK skill (no kick checkpoint or not in GENERAL mode)")
            return False
        if ph == "KICK":
            self._stop()
            if not r.is_kick_mode:
                self.kick_log.append({"door": door, "attempt": float(nk), "t": round(self.t, 3), "door_abs_q": round(q, 3)})
                if q >= 0.35:
                    sv["breached"] = True  # a kick opened it: later re-kicks (entry blocked) may start from ajar
                    sv["ph"] = "ENTER"
                    sv["a_enter"] = None
                    self._progress_ref = (self.t, None)
                    self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} breached |q|={q:.2f} rad")
                elif nk >= cfg.max_kick_attempts:
                    self._task_fail(f"{door}: not breached after {nk} kicks (|q|={q:.2f})")
                else:
                    sv["ph"] = "ALIGN2"
                    sv["t_stop"] = self.t
            return False
        if ph == "UNJAM":
            self._stop()
            face(0.0)
            self._mx = -0.40
            if self.t - sv["unjam_t"] > 2.0:
                sv["ph"] = "ENTER"
                sv["a_enter"] = None
                self._progress_ref = (self.t, None)
            return False
        if ph == "ENTER":
            exit_al = self._to_door(self.wp[b], c, u, n)
            if sv.get("a_enter") is None:
                sv["a_enter"] = pa_ - 1.0
            a_w = self._from_door(np.array([sv["a_enter"], 0.0]), c, u, n)
            b_w = self._from_door(np.array([exit_al[0], exit_al[1]]), c, u, n)
            rem, _lat, _ = self._track_line(d, a_w, b_w, 0.55 * self.max_vx, stop=True)
            self._mx = max(self._mx, 0.22) if rem > 0.15 else self._mx
            if rem < self.cfg.pass_tol_m:
                self._stop()
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    through {door} |q|={q:.2f} rad")
                return True
            if not self._check_progress(rem, window_s=10.0, min_gain=0.10):
                if q > 0.9 and sv.get("unjams", 0) < 2:
                    sv["unjams"] = sv.get("unjams", 0) + 1
                    sv["ph"] = "UNJAM"
                    sv["unjam_t"] = self.t
                    return False
                if nk < cfg.max_kick_attempts:
                    sv["ph"] = "ALIGN3"
                    self.log(f"[RouteSoldier t={self.t:7.2f}s]    {door} entry blocked (|q|={q:.2f}) -> re-kick")
                    return False
                self._task_fail(f"{door}: entry stalled")
            return False
        return False

    # ------------------------------------------------------------------
    # Crate push (GENERAL, two-hand physical contact through OffhandManipulator)
    # ------------------------------------------------------------------
    def _run_crate(self, d: mujoco.MjData, task: Task) -> bool:
        cfg = self.cfg
        name = task.args["crate"]
        ci = self.crate_info[name]
        sv = self._sv
        p, yaw = self._pose(d)
        cpos = d.xpos[ci["bid"]][:2].copy()
        goal = np.array(ci["goal"], dtype=np.float64)
        start = np.array(ci["start"], dtype=np.float64)
        u = goal - start
        u /= max(float(np.linalg.norm(u)), 1e-9)
        hdg = math.atan2(u[1], u[0])
        remaining = float((goal - cpos) @ u)
        half_u = float(np.sum(np.abs(np.array([u[0], u[1]])) * ci["half"][:2]))
        self.cur_leg = None
        ph = sv.setdefault("ph", "PUSH")
        if cfg.crate_palm_skill and hasattr(self.router, "set_palm_push_crate"):
            self.router.set_palm_push_crate(ci["bid"] if ph == "PUSH" else None)
        if ph == "PUSH":
            if sv.get("t_first") is None:
                sv["t_first"] = self.t
                self._progress_ref = (self.t, None)
            # push line through the crate centre along the goal direction (follows lateral crate drift)
            a_w = cpos - u * 3.0
            b_w = goal + u * 0.5
            if cfg.crate_palm_skill:
                v = float(np.clip(cfg.crate_palm_taper * remaining, cfg.crate_palm_v_min, cfg.crate_palm_v_max))
                self._track_line(d, a_w, b_w, v, stop=False)
                self._mx = float(np.clip(self._mx, v * 0.5, v))
                self._my = 0.0
                self._turn = float(np.clip(self._turn, -cfg.crate_palm_turn_max, cfg.crate_palm_turn_max))
            else:
                self._track_line(d, a_w, b_w, cfg.v_general, stop=False)
                self._mx = max(self._mx, 0.30)
            if remaining <= cfg.crate_stop_early_m:
                sv["ph"] = "HOLD"
                sv["t_hold"] = self.t
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    crate at ({cpos[0]:.2f},{cpos[1]:.2f}), {remaining:+.2f} m to goal -> release")
                return False
            if not self._check_progress(remaining, window_s=10.0, min_gain=0.05):
                sv["rec"] = sv.get("rec", 0) + 1
                if sv["rec"] > 2:
                    self.log(f"[RouteSoldier t={self.t:7.2f}s]    crate push stalled ({remaining:.2f} m short)")
                    self._task_fail(f"crate push stalled {remaining:.2f} m short of the bay", blocking=False)
                    sv["ph"] = "BACK"
                    sv["t_back"] = self.t
                    return False
                sv["ph"] = "REAPPROACH"
                sv["t_re"] = self.t
            return False
        if ph == "REAPPROACH":
            self._stop()
            self._face(yaw, hdg)
            self._mx = -0.40
            if self.t - sv["t_re"] > 2.0:
                sv["ph"] = "PUSH"
                self._progress_ref = (self.t, None)
            return False
        if ph == "HOLD":
            self._stop()
            if self.t - sv["t_hold"] > 1.0:
                sv["ph"] = "BACK"
                sv["t_back"] = self.t
            return False
        if ph == "BACK":
            self._stop()
            self._face(yaw, hdg, max_rate=0.5)
            clearance = float((cpos - p[:2]) @ u) - half_u
            if clearance < 1.0 and self.t - sv["t_back"] < 6.0:
                self._mx = -0.45
                return False
            if self.t - sv["t_back"] > 0.6:
                err = float(np.linalg.norm(goal - cpos))
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    crate final error {err:.2f} m")
                return True
        return False

    # ------------------------------------------------------------------
    # Task machinery
    # ------------------------------------------------------------------
    def _stage_time(self) -> float:
        return self.t - self.task_t0

    def _start_task(self) -> None:
        if self.stage_log and self.stage_log[-1].t_end is None:
            self.stage_log[-1].t_end = self.t
        self._sv = {}
        self._progress_ref = (self.t, None)
        self.task_t0 = self.t
        if self.task_idx >= len(self.tasks):
            return
        t = self.tasks[self.task_idx]
        self.stage = t.label
        self.stage_log.append(StageRecord(t.label, self.t))
        self.log(f"[RouteSoldier t={self.t:7.2f}s] -> [{self.task_idx:02d}] {t.label} ({t.kind}, {t.mode})")

    def _finish_task(self, ok: bool = True, note: str = "") -> None:
        t = self.tasks[self.task_idx]
        if getattr(self.router, "scan_wall_cap_m", None) is not None:
            self.router.scan_wall_cap_m = None  # task-scoped perception override never leaks into the next task
        self.task_results.append({"idx": self.task_idx, "label": t.label, "kind": t.kind, "ok": bool(ok),
                                  "t_start": round(self.task_t0, 3), "t_end": round(self.t, 3), "note": note})
        if self.stage_log:
            self.stage_log[-1].note = note
        self.task_idx += 1
        self._start_task()

    def _resume_after_getup(self) -> None:
        """Back on its feet (rifle slung): redo the interrupted task, re-drawing the rifle first if it needs COMBAT."""
        if self.task_idx >= len(self.tasks):
            return
        t = self.tasks[self.task_idx]
        if t.kind == "leg" and t.args.get("seg") in ("stairs_up", "stairs_down") and self._d is not None:
            # still near the foot of the flight: square up again (align + sling) instead of climbing from a skew
            pts = t.args.get("pts") or self._leg_points(t.args["a"], t.args["b"], t.args["seg"])
            p, _ = self._pose(self._d)
            ab = pts[1][:2] - pts[0][:2]
            along = float((p[:2] - pts[0][:2]) @ ab) / max(float(np.linalg.norm(ab)), 1e-6)
            k = self.task_idx
            while k > 0 and self.tasks[k - 1].kind in ("mode", "align") and self.tasks[k - 1].kind != "leg":
                k -= 1
                if self.tasks[k].kind == "align":
                    break
            if along < 1.2 and self.tasks[k].kind == "align":
                # walk back onto the approach point first (getting up leaves the robot off the centre line)
                if k > 0 and self.tasks[k - 1].kind == "leg":
                    k -= 1
                self.task_idx = k
                t = self.tasks[k]
        self.log(f"[RouteSoldier t={self.t:7.2f}s]    stood back up -> restarting '{t.label}'")
        if t.mode == "COMBAT" and not (t.kind == "mode" and t.args.get("want") == "COMBAT"):
            self.tasks.insert(self.task_idx, Task("mode", {"want": "COMBAT"}, "draw (after get-up)", "COMBAT"))
        self._start_task()

    def _task_fail(self, reason: str, *, blocking: bool = True) -> None:
        self.log(f"[RouteSoldier t={self.t:7.2f}s] TASK FAILED: {reason}")
        if blocking and not self.continue_on_fail:
            self.failed = True
            self.fail_reason = reason
            self._stop()
            t = self.tasks[self.task_idx]
            self.task_results.append({"idx": self.task_idx, "label": t.label, "kind": t.kind, "ok": False,
                                      "t_start": round(self.task_t0, 3), "t_end": round(self.t, 3), "note": reason})
            return
        self._sv["_failed_note"] = reason
        if blocking:
            self._finish_task(False, reason)

    def step(self, d: mujoco.MjData) -> None:
        """Advance by one physics step (commands are refreshed at 50 Hz)."""
        self.t += self.dt
        self._tick += 1
        self._d = d
        if self.localizer is not None and self.sensor_driver is not None:
            do_lidar = (self._tick % self._loc_lidar_every) == 1
            pkt = self.sensor_driver.read(d, include_lidar=do_lidar)
            self._loc_est = self.localizer.update(pkt)
            if self._loc_est.acquired and (self._tick % self.decim == 0):
                tp = d.xpos[self.pelvis_id]
                tR = d.xmat[self.pelvis_id].reshape(3, 3)
                tyaw = math.atan2(float(tR[1, 0]), float(tR[0, 0]))
                self.loc_pos_errs.append(math.hypot(self._loc_est.x - float(tp[0]), self._loc_est.y - float(tp[1])))
                dy = math.atan2(math.sin(self._loc_est.yaw - tyaw), math.cos(self._loc_est.yaw - tyaw))
                self.loc_yaw_errs_deg.append(abs(math.degrees(dy)))
        if self.weapon_mechs:
            self._weapon_tick(d)
        if self.done or self.failed:
            self._stop()
            self._push_commands()
            return
        if getattr(self.router, "is_getup_mode", False):
            # fell: the router's GET-UP skill owns the robot. Freeze the task clock, then restart the task.
            self.task_t0 += self.dt
            if not self._down:
                self._down = True
                self.falls += 1
                self.log(f"[RouteSoldier t={self.t:7.2f}s]    FELL during '{self.stage}' -> get-up skill")
            if self._tick % self.decim == 0:
                self._stop()
                self._push_commands()
            return
        if self._down:
            self._down = False
            self._resume_after_getup()
        if self._tick % self.decim != 0:
            return
        try:
            self._update(d)
        except Exception as exc:  # pragma: no cover - report instead of crashing the rollout
            import traceback

            traceback.print_exc()
            self.failed = True
            self.fail_reason = f"executive exception in {self.stage}: {exc!r}"
        self.on_shot_resolved_update()
        if (not self.done) and (not self.failed) and self.task_idx < len(self.tasks):
            t = self.tasks[self.task_idx]
            limit = self.cfg.kick_align_timeout_s + 60.0 if t.kind == "kick_door" else self.cfg.task_timeout_s
            if t.kind == "leg":
                L = float(np.linalg.norm(self.wp[t.args["b"]][:2] - self.wp[t.args["a"]][:2]))
                limit = max(limit, 25.0 + 4.0 * L)
            if self._stage_time() > limit:
                self._task_fail(f"{t.label} timed out (> {limit:.0f} s)")
        self._push_commands()

    def _push_commands(self) -> None:
        self.router.update_perception(
            self.terrain_label,
            None,
            move_x=self._mx,
            move_y=self._my,
            turn=self._turn,
            sprint=self._sprint,
            stance_height=self._stance,
            aim_pitch=self._aim_pitch,
            aim_yaw=self._aim_yaw,
            rifle_hold=True,
            lean=0.0,
            jump=False,
        )

    def _update(self, d: mujoco.MjData) -> None:
        if self.task_idx >= len(self.tasks):
            self.done = True
            return
        task = self.tasks[self.task_idx]
        if task.kind != "crate" and getattr(self.router, "_palm_crate_bid", None) is not None:
            self.router.set_palm_push_crate(None)
        if task.kind not in ("station",):
            self._stance = self.stand_h
            self._aim_yaw *= 0.92
            self._aim_pitch *= 0.92
            self.engaging = False
        if task.kind != "leg":
            self.terrain_label = "FLAT"
        if task.kind == "settle":
            self._stop()
            if self._stage_time() > task.args["dur"]:
                self._finish_task()
            return
        if task.kind == "align":
            # square up to a heading on the spot (COMBAT legs can pivot; GENERAL can only arc) before a stair flight
            p_, yaw_ = self._pose(d)
            err_ = self._face(yaw_, task.args["yaw"], max_rate=0.8)
            self._mx = self._my = 0.0
            self._sprint = False
            # settle: the error must stay small for 0.5 s (a pivot overshoots once it stops turning)
            if abs(err_) >= 0.08:
                self._sv["ok_since"] = None
            elif self._sv.get("ok_since") is None:
                self._sv["ok_since"] = self.t
            if (self._sv.get("ok_since") is not None and self.t - self._sv["ok_since"] > 0.5) \
                    or self._stage_time() > 10.0:
                self._stop()
                self._finish_task()
            return
        if task.kind == "leg":
            if self._run_leg(d, task) and not self.failed:
                self._finish_task()
            return
        if task.kind == "station":
            if self._run_station(d, task):
                rec = self.station_log[task.args["sid"]]
                n_hit = sum(1 for v in rec["targets"].values() if v["hit"])
                self._finish_task(True, f"{n_hit}/{len(rec['targets'])} plates hit")
            return
        if task.kind == "mode":
            if self._run_mode(d, task) and not self.failed:
                self._finish_task()
            return
        if task.kind == "hand_door":
            if self._run_hand_door(d, task) and not self.failed:
                q = abs(float(d.qpos[self.door_info[task.args['door']]['qadr']]))
                self._finish_task(True, f"|q|={q:.2f}")
            return
        if task.kind == "kick_prep":
            if self._run_kick_prep(d, task):
                self._finish_task()
            return
        if task.kind == "kick_door":
            if self._run_kick_door(d, task) and not self.failed:
                q = abs(float(d.qpos[self.door_info[task.args['door']]['qadr']]))
                self._finish_task(True, f"kicks={self.kick_attempts.get(task.args['door'], 0)} |q|={q:.2f}")
            return
        if task.kind == "crate":
            if self._run_crate(d, task) and not self.failed:
                self._finish_task(self._sv.get("_failed_note") is None, self._sv.get("_failed_note", ""))
            return
        if task.kind == "finish":
            self._stop()
            self.done = True
            self._finish_task(True, "course complete")
            return
        raise ValueError(f"unknown task kind {task.kind}")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def debug_line(self, d: mujoco.MjData) -> str:
        p, yaw = self._pose(d)
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        return (f"  [dbg t={self.t:7.2f}] {self.stage:<28} pel=({p[0]:.2f},{p[1]:.2f},{p[2]:.2f}) yaw={yaw:+.2f} "
                f"up={R[2, 2]:.2f} cmd=({self._mx:+.2f},{self._my:+.2f},{self._turn:+.2f}{',S' if self._sprint else ''}) "
                f"h={self._stance:.2f} aim=({self._aim_pitch:+.2f},{self._aim_yaw:+.2f}) {self.router.status_summary()} "
                f"off={self.offhand.mode} waist_yaw={float(d.qpos[self.router._qpos_adr[12]]):+.2f}"
                f"{self._door_dbg(d)}{self._posture_dbg(d)}{self._contact_dbg(d)}{self._gait_dbg(d)}")

    def _gait_dbg(self, d: mujoco.MjData) -> str:
        """Gait diagnostics (GNDM_GAIT_DBG=1): each foot's position along / across the heading relative to the pelvis
        (m), foot heights (m) and the pelvis ground speed (m/s), to measure step length and cadence offline."""
        if os.environ.get("GNDM_GAIT_DBG", "0") != "1":
            return ""
        m = self.m
        p, yaw = self._pose(d)
        c, s = math.cos(yaw), math.sin(yaw)
        out = []
        for side in ("left", "right"):
            f = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")]
            dx, dy = f[0] - p[0], f[1] - p[1]
            out.append(f"{dx * c + dy * s:+.3f},{-dx * s + dy * c:+.3f},{f[2]:.3f}")
        v = d.qvel[0:2]
        g = getattr(self.router, "_gait_id", -1)
        ph = getattr(self.router, "_gait_phase", -1.0)
        return f" gait=L({out[0]}) R({out[1]}) v={float(math.hypot(v[0], v[1])):.3f} clk={g},{ph:.3f}"

    def _posture_dbg(self, d: mujoco.MjData) -> str:
        """Posture diagnostics: pelvis / torso pitch (deg, + = leaning forward), hip/knee/waist pitch (rad) and the
        whole-robot COM offset from the mid-foot along the heading (m, + = ahead)."""
        if os.environ.get("GNDM_POSTURE_DBG", "0") != "1":
            return ""
        m = self.m
        def pitch(bid):
            R = d.xmat[bid].reshape(3, 3)
            return math.degrees(math.atan2(R[0, 2] * math.cos(yaw) + R[1, 2] * math.sin(yaw), R[2, 2]))
        _, yaw = self._pose(d)
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        q = lambda n: float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]])
        root = int(m.body_rootid[self.pelvis_id])
        ids = [b for b in range(m.nbody) if int(m.body_rootid[b]) == root]
        mass = m.body_mass[ids]
        com = (d.xipos[ids] * mass[:, None]).sum(0) / mass.sum()
        feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
        mid = d.xpos[feet].mean(0)
        dx = float((com[0] - mid[0]) * math.cos(yaw) + (com[1] - mid[1]) * math.sin(yaw))
        hp = 0.5 * (q("left_hip_pitch_joint") + q("right_hip_pitch_joint"))
        kn = 0.5 * (q("left_knee_joint") + q("right_knee_joint"))
        wd = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")])
        return (f" post=[pel={pitch(self.pelvis_id):+.1f} tor={pitch(tid):+.1f} hip={hp:+.2f} knee={kn:+.2f} "
                f"waistP={q('waist_pitch_joint'):+.2f}/T{float(self.router._target_29[14]):+.2f} comX={dx:+.3f} "
                f"wF=a{d.qfrc_actuator[wd]:+.1f}/c{d.qfrc_constraint[wd]:+.1f}/b{d.qfrc_bias[wd]:+.1f}/p{d.qfrc_passive[wd]:+.1f}]")

    def _contact_dbg(self, d: mujoco.MjData) -> str:
        """Robot contacts with anything but the ground plane (diagnostics only): ' touch=[robot_geom>other_geom ...]'."""
        m = self.m if hasattr(self, "m") else None
        if m is None:
            return ""
        root = int(m.body_rootid[self.pelvis_id])
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            r1 = int(m.body_rootid[m.geom_bodyid[g1]]) == root
            r2 = int(m.body_rootid[m.geom_bodyid[g2]]) == root
            if r1 == r2 or m.geom_type[g2 if r1 else g1] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            rg, og = (g1, g2) if r1 else (g2, g1)
            name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"g{g}"
            out.append(f"{name(rg)}>{name(og)}")
        return f" touch=[{' '.join(sorted(set(out))[:6])}]" if out else ""

    def _door_dbg(self, d: mujoco.MjData) -> str:
        """During a door task, append the door hinge angle and the active sub-phase (diagnostics only)."""
        if self.task_idx >= len(self.tasks):
            return ""
        task = self.tasks[self.task_idx]
        door = task.args.get("door") if isinstance(task.args, dict) else None
        if not door or door not in self.door_info:
            return ""
        q = float(d.qpos[self.door_info[door]["qadr"]])
        return f" door_q={q:+.2f} ph={self._sv.get('ph', '-')}"

    def summary(self) -> dict[str, Any]:
        shots = [{k: v for k, v in s.items() if not k.startswith("_")} for s in self.shots]
        return {
            "final_task": self.stage,
            "task_idx": self.task_idx,
            "n_tasks": len(self.tasks),
            "done": self.done,
            "failed": self.failed,
            "fail_reason": self.fail_reason,
            "kick_attempts": dict(self.kick_attempts),
            "kick_log": self.kick_log,
            "recoveries": self.recoveries,
            "tasks": self.task_results,
            "stations": self.station_log,
            "shots": shots,
        }
