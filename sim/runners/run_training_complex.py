#!/usr/bin/env python3
"""Headless Training Complex evaluation: RouteSoldier executive + full SPEC metric set + 0-100 composite score.

Runs `policies/route_soldier.py` on `sim/mjcf/scenes/training_complex.xml` with ZERO cheat forces
(`qfrc_applied == 0`, `xfrc_applied == 0`, elastic band always disabled, no robot state writes) and prints one
`[run_training_complex] RESULT {...}` JSON line. The full metric dictionary (SPEC §2: accuracy, speed, precision,
stability incl. slung-arm metrics, manipulation, integrity, composite score) goes to --telemetry-out.

Usage (inside gndm-dev, under the shared sim lock):
    flock /workspace/.agents/sim.lock python sim/runners/run_training_complex.py --seed 0 \
        --telemetry-out /tmp/tc_seed0.json

Exit codes:
    0  route completed (finish reached, every station engaged, no fall, zero cheat forces)
    3  robot fell (floor-relative pelvis height or torso tilt)
    4  cheat external force detected (qfrc_applied / xfrc_applied != 0)
    5  executive failure / stall
    6  incomplete (step budget exhausted, or partial segment run)
"""

from __future__ import annotations

import argparse
import json
import math
import os

import yaml as _yaml_mod
from pathlib import Path
import random
import sys
import time
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policies.route_soldier import (  # noqa: E402
    DEFAULT_ROUTE_JSON,
    STATION_COVER_TOP_M,
    RouteSoldierConfig,
    RouteSoldierPolicy,
    floor_z_below,
    robot_body_ids,
)

DEFAULT_POLICY_CONFIG = REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml"
EXIT_OK, EXIT_FELL, EXIT_CHEAT, EXIT_STALL, EXIT_INCOMPLETE = 0, 3, 4, 5, 6

ARM_JOINTS = tuple(f"{s}_{j}_joint" for s in ("left", "right") for j in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
GUARD_KEYS = ("rail", "wall", "column", "jamb", "sill", "lintel", "partition", "parapet", "cover_", "backstop",
              "zig_pylon", "curb", "target_stand", "target_track")
FALL_PELVIS_REL_M = 0.45
FALL_TILT_DEG = 60.0
KNEEL_FALL_PELVIS_REL_M = 0.25
KNEEL_EXIT_GRACE_S = 2.0   # the kneel threshold still applies this long after the kneel command ends (stand-up)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _lin(x: float, good: float, bad: float) -> float:
    """1.0 at `good`, 0.0 at `bad`, clipped linear in between (works for either ordering)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return _clip01((bad - x) / (bad - good))


def _rms(v: list[float]) -> float | None:
    return float(math.sqrt(np.mean(np.square(v)))) if v else None


class CourseMetrics:
    """SPEC §2 metric recorder (contacts every physics step, kinematics at 50 Hz)."""

    def __init__(self, m: mujoco.MjModel, route: dict[str, Any], soldier: RouteSoldierPolicy, router: Any,
                 offhand: Any, tel: Any, spawn_xy: tuple[float, float]) -> None:
        self.m, self.route, self.sol, self.router, self.offhand, self.tel = m, route, soldier, router, offhand, tel
        self.dt = float(m.opt.timestep)
        self.decim = max(1, int(round(0.02 / self.dt)))
        self.n = 0
        self.t = 0.0
        nm = lambda o, i: mujoco.mj_id2name(m, o, i) or ""  # noqa: E731
        self.gname = [nm(mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]
        self.robot_bodies = robot_body_ids(m)
        self.is_robot = np.array([int(m.geom_bodyid[g]) in self.robot_bodies for g in range(m.ngeom)])
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.pelvis = bid("pelvis")
        self.torso = bid("torso_link")
        self.foot_body = {"L": bid("left_ankle_roll_link"), "R": bid("right_ankle_roll_link")}
        self.hand_body = {"L": bid("left_wrist_yaw_link"), "R": bid("right_wrist_yaw_link")}
        self.foot_side = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            for s, fb in self.foot_body.items():
                if b == fb:
                    self.foot_side[g] = s
        self.hand_geoms = set(tel.hand_geom_ids)
        self.foot_geoms = set(self.foot_side)
        self.mass = float(m.body_subtreemass[self.pelvis])
        self.bw = self.mass * 9.81
        self.arm_qadr = []
        self.arm_dadr = []
        for j in ARM_JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if jid >= 0:
                self.arm_qadr.append(int(m.jnt_qposadr[jid]))
                self.arm_dadr.append(int(m.jnt_dofadr[jid]))
        self.guard = {g for g in range(m.ngeom) if (not self.is_robot[g]) and any(k in self.gname[g] for k in GUARD_KEYS)}
        self.step_geoms = {g for g in range(m.ngeom) if self.gname[g].startswith(("s1_step", "s2a_step", "s2b_step", "s3_step"))}
        self.beam_geoms = {g for g in range(m.ngeom) if self.gname[g].startswith("beam_01")}
        self.stone_geoms = {g for g in range(m.ngeom) if self.gname[g].startswith("stone_")}
        self.stone_sites = []
        for s in range(m.nsite):
            if nm(mujoco.mjtObj.mjOBJ_SITE, s).startswith("stone_site_"):
                self.stone_sites.append(s)
        # beam + stones are optional (the default course has no precision yard): their metrics are then None / 0
        self.stones = route["precision"].get("stones", [])
        beam = route["precision"].get("beam_01")
        self.beam_a = np.array(beam["axis_from"], dtype=float) if beam else None
        self.beam_b = np.array(beam["axis_to"], dtype=float) if beam else None
        self.beam_widths = beam["width_m"] if beam else None
        rb = route["precision"]["rubble"]
        self.stone_box = ((min(s["center"][0] for s in self.stones) - 0.35, max(s["center"][0] for s in self.stones) + 0.35,
                           min(s["center"][1] for s in self.stones) - 0.45, max(s["center"][1] for s in self.stones) + 0.45)
                          if self.stones else (np.inf, -np.inf, np.inf, -np.inf))
        self.rubble = rb
        # doors / crate
        self.doors = {}
        for dn, info in route["doors"].items():
            st = tel.doors.get(dn)
            if st is None:
                continue
            hinge = np.array(info["hinge"], dtype=float)
            self.doors[dn] = {"kind": info["kind"], "geoms": set(st.geom_ids), "qadr": st.qpos_adr, "hinge": hinge,
                              "first_contact": None, "t_open": None, "q_max": 0.0,
                              "hand_imp_good": 0.0, "hand_imp_other": 0.0, "foot_imp_kickplate": 0.0,
                              "foot_imp_other": 0.0, "body_imp_other": 0.0, "ang_imp": 0.0, "lin_imp": 0.0,
                              "foot_strikes": 0, "_foot_on": False}
        self.crate = None
        for cn, info in route["crates"].items():
            cb = bid(cn)
            if cb >= 0:
                self.crate = {"name": cn, "bid": cb, "goal": np.array(info["goal"], dtype=float),
                              "tol": float(info.get("goal_tol_m", 0.5)), "t_first_hand": None, "t_in_goal": None,
                              "tilt_max": 0.0, "geoms": {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == cb}}
        # waypoints
        self.wps = [(w["name"], np.array(w["pos"], dtype=float)) for w in route["waypoints"]]
        self.wp_t: dict[str, float] = {}
        self.wp_min: dict[str, float] = {w: 9e9 for w, _ in self.wps}
        self.wp_ptr = 0
        # sprint gate
        self.spawn_xy = np.array(spawn_xy, dtype=float)
        self.sprint_x0 = max(0.0, float(spawn_xy[0]) + 0.05)
        self.sprint_t0 = None
        self.sprint_t1 = None
        # foot stance state
        self.foot_state = {s: {"on": False, "t0": 0.0, "p0": None, "acc": np.zeros(2), "n": 0, "geoms": {}, "fz": 0.0,
                               "spike": False} for s in ("L", "R")}
        self.stances: list[dict[str, Any]] = []
        self.spikes = 0
        self.spike_peak_bw = 0.0
        self.guard_eps: dict[tuple[int, int], dict[str, Any]] = {}
        self.guard_impacts = 0
        self.scuff_eps: set[tuple[int, int]] = set()
        self.stair_scuffs = 0
        self.toe_clear_min = float("inf")
        # 50 Hz series
        self.pel_rel: list[float] = []
        self.min_pel_rel = float("inf")
        self.min_pel_rel_nokneel = float("inf")
        self.fell = False
        self.fall_reason = ""
        self.down = False
        self.down_t = 0.0
        self.fall_events: list[dict[str, Any]] = []
        self.tilt: list[float] = []
        self.yaw_rate: list[float] = []
        self.roll_rate: list[float] = []
        self.lat_dev: list[float] = []
        self.lat_dev_sprint: list[float] = []
        self.head_err: list[float] = []
        self.exposure = {}
        self.shot_pel_rel: dict[int, float] = {}
        # arm (GENERAL, slung, idle)
        self.gen_hand_speed: list[float] = []
        self.gen_env_in: list[bool] = []
        self.gen_Lz: list[float] = []
        self.all_Lz: list[float] = []
        self.gen_runs: list[dict[str, list]] = []
        self._run_open = False
        self.combat_hand_speed: list[float] = []
        self.manip_ready: list[dict[str, Any]] = []
        self._off_mode_prev = "GRIPPED"
        self._manip_t0 = None
        self._manip_target = None
        self._v = np.zeros(6)

    # ------------------------------------------------------------------
    def floor_rel(self, d: mujoco.MjData) -> tuple[float, float]:
        p = d.xpos[self.pelvis]
        fz = floor_z_below(self.m, d, p[:2], float(p[2]) + 0.05, self.robot_bodies)
        if math.isnan(fz):
            fz = 0.0
        return float(p[2] - fz), fz

    def _body_vel(self, d: mujoco.MjData, b: int) -> np.ndarray:
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_BODY, b, self._v, 0)
        return self._v.copy()  # [ang(3), lin(3)] world frame

    def step(self, d: mujoco.MjData) -> None:
        self.n += 1
        self.t = float(d.time)
        self._contacts(d)
        if self.n % self.decim == 0:
            self._kinematics(d)

    # ------------------------------------------------------------------
    def _contacts(self, d: mujoco.MjData) -> None:
        m = self.m
        f6 = np.zeros(6)
        foot_f = {"L": 0.0, "R": 0.0}
        foot_geoms = {"L": {}, "R": {}}
        active_guard: set[tuple[int, int]] = set()
        active_scuff: set[tuple[int, int]] = set()
        door_foot_now = {dn: False for dn in self.doors}
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            r1, r2 = bool(self.is_robot[g1]), bool(self.is_robot[g2])
            if r1 == r2:
                continue
            rg, og = (g1, g2) if r1 else (g2, g1)
            mujoco.mj_contactForce(m, d, i, f6)
            fn = abs(float(f6[0]))
            side = self.foot_side.get(rg)
            if side is not None:
                foot_f[side] += fn
                foot_geoms[side][og] = foot_geoms[side].get(og, 0.0) + fn
                if og in self.step_geoms and abs(float(c.frame[2])) < 0.5 and fn > 5.0:
                    active_scuff.add((rg, og))
            if og in self.guard:
                key = (int(m.geom_bodyid[rg]), og)
                active_guard.add(key)
                ep = self.guard_eps.get(key)
                if ep is None or not ep["open"]:
                    self.guard_eps[key] = ep = {"open": True, "t0": self.t, "fmax": 0.0, "n": (ep["n"] + 1) if ep else 1,
                                                "geom": self.gname[og], "robot": self.gname[rg] or str(rg)}
                if fn > ep["fmax"]:
                    if ep["fmax"] <= 150.0 < fn:
                        self.guard_impacts += 1
                    ep["fmax"] = fn
            for dn, dd in self.doors.items():
                if og not in dd["geoms"]:
                    continue
                if dd["first_contact"] is None:
                    cat = "foot" if rg in self.foot_geoms else ("hand" if rg in self.hand_geoms else "other")
                    dd["first_contact"] = {"t": round(self.t, 3), "robot_geom": self.gname[rg] or str(rg),
                                           "door_geom": self.gname[og], "category": cat}
                fvec = np.linalg.norm(f6[:3])
                ogn = self.gname[og]
                if rg in self.hand_geoms:
                    good = ("pushplate" in ogn) or ("handle" in ogn)
                    dd["hand_imp_good" if good else "hand_imp_other"] += fvec * self.dt
                    # world contact force on the door and its moment about the hinge axis (z)
                    R = np.array(c.frame).reshape(3, 3)
                    fw = R.T @ f6[:3]
                    if og == g1:
                        fw = -fw  # force on geom2 by convention; flip if the door is geom1
                    r = np.array(c.pos) - dd["hinge"]
                    dd["ang_imp"] += abs(float(r[0] * fw[1] - r[1] * fw[0])) * self.dt
                    dd["lin_imp"] += fvec * self.dt
                elif rg in self.foot_geoms:
                    door_foot_now[dn] = True
                    dd["foot_imp_kickplate" if "kickplate" in ogn else "foot_imp_other"] += fvec * self.dt
                else:
                    dd["body_imp_other"] += fvec * self.dt
            if self.crate is not None and og in self.crate["geoms"] and rg in self.hand_geoms and self.crate["t_first_hand"] is None:
                self.crate["t_first_hand"] = self.t
            if self._manip_t0 is not None and self._manip_target is not None and rg in self.hand_geoms \
                    and og in self._manip_target[1]:
                self.manip_ready.append({"target": self._manip_target[0], "t": round(self._manip_t0, 3),
                                         "ready_time_s": round(self.t - self._manip_t0, 3)})
                self._manip_t0 = None
        for dn, on in door_foot_now.items():
            dd = self.doors[dn]
            if on and not dd["_foot_on"]:
                dd["foot_strikes"] += 1
            dd["_foot_on"] = on
        for key, ep in self.guard_eps.items():
            if ep["open"] and key not in active_guard:
                ep["open"] = False
                ep["t1"] = self.t
        new_scuffs = active_scuff - self.scuff_eps
        self.stair_scuffs += len(new_scuffs)
        self.scuff_eps = active_scuff
        # speed-dependent impact threshold (1.8 + 0.45 v) BW, rising-edge counting per foot
        v = float(np.linalg.norm(d.qvel[0:2]))
        fmax = (1.8 + 0.45 * v) * self.bw
        for s in ("L", "R"):
            fs = self.foot_state[s]
            self.spike_peak_bw = max(self.spike_peak_bw, foot_f[s] / self.bw)
            over = foot_f[s] > fmax
            if over and not fs["spike"]:
                self.spikes += 1
            fs["spike"] = over
            self._stance_update(d, s, foot_f[s], foot_geoms[s])

    def _stance_update(self, d: mujoco.MjData, s: str, f: float, geoms: dict[int, float]) -> None:
        fs = self.foot_state[s]
        p = d.xpos[self.foot_body[s]]
        on = f > 30.0
        if on and not fs["on"]:
            fs.update(on=True, t0=self.t, p0=p[:2].copy(), acc=np.zeros(2), n=0, geoms={})
        if fs["on"]:
            fs["acc"] += p[:2]
            fs["n"] += 1
            for g, fv in geoms.items():
                fs["geoms"][g] = fs["geoms"].get(g, 0.0) + fv
        if (not on) and fs["on"]:
            fs["on"] = False
            if fs["n"] >= 6:  # >= 30 ms of stance
                mean = fs["acc"] / fs["n"]
                gmain = max(fs["geoms"], key=fs["geoms"].get) if fs["geoms"] else -1
                self.stances.append({"foot": s, "t0": fs["t0"], "t1": self.t, "xy": mean,
                                     "slip": float(np.linalg.norm(p[:2] - fs["p0"])),
                                     "geom": self.gname[gmain] if gmain >= 0 else "",
                                     "geoms": {self.gname[g] for g in fs["geoms"]}})

    # ------------------------------------------------------------------
    def _kinematics(self, d: mujoco.MjData) -> None:
        sol = self.sol
        m = self.m
        p = d.xpos[self.pelvis]
        rel, fz = self.floor_rel(d)
        kneel_cmd = sol._stance <= 0.45 or self.router._stance_height <= 0.47
        if kneel_cmd:
            self._kneel_t = self.t
        # standing up from a kneel: the stance command switches to standing at once while the pelvis rises over
        # ~1 s, so the standing threshold flagged every kneel station exit as a fall (pelvis 0.44 m, torso upright)
        kneel_grace = kneel_cmd or (self.t - getattr(self, "_kneel_t", -1e9)) < KNEEL_EXIT_GRACE_S
        self.pel_rel.append(rel)
        self.min_pel_rel = min(self.min_pel_rel, rel)
        if not kneel_cmd:
            self.min_pel_rel_nokneel = min(self.min_pel_rel_nokneel, rel)
        Rt = d.xmat[self.torso].reshape(3, 3)
        tilt = math.degrees(math.acos(float(np.clip(Rt[2, 2], -1.0, 1.0))))
        self.tilt.append(tilt)
        if (rel < (KNEEL_FALL_PELVIS_REL_M if kneel_grace else FALL_PELVIS_REL_M)) or tilt > FALL_TILT_DEG:
            reason = (f"pelvis {rel:.2f} m above local floor z={fz:.2f} / torso tilt {tilt:.0f} deg "
                      f"during '{sol.stage}' at ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})")
            if not self.fell:  # a fall is never forgiven: `fell` stays true even if the robot gets back up
                self.fell, self.fall_reason = True, reason
            if getattr(self.router, "getup_policy", None) is None and not self.down:
                self.down, self.down_t = True, 0.0
                self.fall_events.append({"t": round(sol.t, 2), "reason": reason})
        # fall events are counted by the router's fall detector (the floor-relative height flickers on flights)
        nf = int(getattr(self.router, "falls_detected", 0))
        while len(self.fall_events) < nf:
            self.fall_events.append({"t": round(sol.t, 2), "reason": f"torso tilt {tilt:.0f} deg during '{sol.stage}' "
                                     f"at ({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})"})
            self.down, self.down_t = True, 0.0
            self.fell = True
            self.fall_reason = self.fall_reason or self.fall_events[-1]["reason"]
        if self.down:
            self.down_t += self.dt * self.decim
            if int(getattr(self.router, "getups_completed", 0)) >= len(self.fall_events) \
                    and not getattr(self.router, "is_getup_mode", False):
                self.down = False
                self.fall_events[-1]["recovered_after_s"] = round(self.down_t, 2)
        w = d.qvel[3:6]
        self.yaw_rate.append(float(w[2]))
        self.roll_rate.append(float(w[0]))
        # waypoint capture (0.35 m horizontal, |dz| < 0.3 m vs. the local floor)
        for k in range(self.wp_ptr, len(self.wps)):
            name, wp = self.wps[k]
            if name in self.wp_t:
                continue
            if abs(fz - wp[2]) >= 0.3:
                continue
            dist = float(np.linalg.norm(p[:2] - wp[:2]))
            self.wp_min[name] = min(self.wp_min[name], dist)
            if dist <= 0.35 and k <= self.wp_ptr + 3:
                self.wp_t[name] = self.t
                self.wp_ptr = k + 1
                break
        # sprint gates (y = -22 lane)
        if abs(p[1] + 22.0) < 2.5:
            if self.sprint_t0 is None and p[0] >= self.sprint_x0:
                self.sprint_t0 = self.t
            if self.sprint_t0 is not None and self.sprint_t1 is None and p[0] >= 30.0:
                self.sprint_t1 = self.t
        # path tracking on flat legs
        yaw = math.atan2(float(d.xmat[self.pelvis][3]), float(d.xmat[self.pelvis][0]))
        speed = float(np.linalg.norm(d.qvel[0:2]))
        if sol.cur_leg is not None and sol.cur_leg[2] in ("sprint", "zigzag", "flat", "door_approach", "general", "strafe", "crouch_tunnel"):
            a, b = sol.wp[sol.cur_leg[0]], sol.wp[sol.cur_leg[1]]
            ab = b[:2] - a[:2]
            L2 = float(ab @ ab)
            if L2 > 1e-6:
                s_ = float(np.clip((p[:2] - a[:2]) @ ab / L2, 0.0, 1.0))
                dev = float(np.linalg.norm(p[:2] - (a[:2] + s_ * ab)))
                self.lat_dev.append(dev)
                if sol.cur_leg[2] == "sprint":
                    self.lat_dev_sprint.append(dev)
                if speed > 0.3 and 0.05 < s_ < 0.95:
                    self.head_err.append(math.degrees(abs(math.atan2(math.sin(yaw - math.atan2(ab[1], ab[0])),
                                                                     math.cos(yaw - math.atan2(ab[1], ab[0]))))))
        # cover discipline: head (pelvis + 0.55 m) above the cover top while at a station and not engaging
        sid = sol.cur_station
        if sid is not None:
            ex = self.exposure.setdefault(sid, {"exposed_s": 0.0, "station_s": 0.0})
            ex["station_s"] += 0.02
            top = STATION_COVER_TOP_M.get(sid)
            if top is not None and (not sol.engaging) and (p[2] + 0.55 > fz + top):
                ex["exposed_s"] += 0.02
        for k, s in enumerate(sol.shots):
            if k not in self.shot_pel_rel:
                self.shot_pel_rel[k] = rel
        # stairs: swing-foot clearance to the nearest step geoms
        if sol.cur_leg is not None and sol.cur_leg[2] in ("stairs_up", "stairs_down"):
            self._toe_clearance(d)
        # manipulation readiness (offhand engagement -> first hand contact)
        mode = self.offhand.mode
        if mode != self._off_mode_prev and mode in ("REACHING", "PUSHING_CRATE"):
            self._manip_t0 = self.t
            if mode == "PUSHING_CRATE" and self.crate is not None:
                self._manip_target = (self.crate["name"], self.crate["geoms"])
            else:
                door = getattr(self.offhand, "_active_door", None)
                dn = getattr(door, "name", None)
                self._manip_target = (dn, self.doors[dn]["geoms"]) if dn in self.doors else None
        self._off_mode_prev = mode
        # arm stability metrics
        self._arm_metrics(d, p, rel)
        # doors / crate
        for dn, dd in self.doors.items():
            q = abs(float(d.qpos[dd["qadr"]]))
            dd["q_max"] = max(dd["q_max"], q)
            if dd["t_open"] is None and q >= 1.3:
                dd["t_open"] = self.t
        if self.crate is not None:
            Rc = d.xmat[self.crate["bid"]].reshape(3, 3)
            self.crate["tilt_max"] = max(self.crate["tilt_max"], math.degrees(math.acos(float(np.clip(Rc[2, 2], -1, 1)))))
            cxy = d.xpos[self.crate["bid"]][:2]
            if self.crate["t_in_goal"] is None and float(np.linalg.norm(cxy - self.crate["goal"])) <= self.crate["tol"]:
                self.crate["t_in_goal"] = self.t

    def _toe_clearance(self, d: mujoco.MjData) -> None:
        for s in ("L", "R"):
            if self.foot_state[s]["on"]:
                continue
            fp = d.xpos[self.foot_body[s]]
            near = [g for g in self.step_geoms if float(np.linalg.norm(d.geom_xpos[g][:2] - fp[:2])) < 0.6]
            for fg in (g for g, sd in self.foot_side.items() if sd == s):
                for sg in near:
                    try:
                        dist = mujoco.mj_geomDistance(self.m, d, fg, sg, 0.3, None)
                    except Exception:
                        return
                    if dist < self.toe_clear_min:
                        self.toe_clear_min = float(dist)

    def _arm_metrics(self, d: mujoco.MjData, p: np.ndarray, pel_rel: float) -> None:
        r = self.router
        slung_idle = bool(r.rifle_slung and r.general_mode_ready and not r.is_kick_mode and not self.offhand.is_active)
        vt = self._body_vel(d, self.torso)
        pt = d.xpos[self.torso]
        Rt = d.xmat[self.torso].reshape(3, 3)
        speeds = []
        env_ok = True
        ref = 0.5 * (p + pt + Rt @ np.array([0.0, 0.0, 0.30]))
        for s in ("L", "R"):
            hb = self.hand_body[s]
            vh = self._body_vel(d, hb)
            ph = d.xpos[hb]
            v_rel = vh[3:] - vt[3:] - np.cross(vt[:3], ph - pt)
            speeds.append(float(np.linalg.norm(Rt.T @ v_rel)))
            h = Rt.T @ (ph - ref)
            if not (-0.10 <= h[0] <= 0.40 and 0.12 <= abs(h[1]) <= 0.45 and -0.35 <= h[2] <= 0.20):
                env_ok = False
        mujoco.mj_subtreeVel(self.m, d)
        Lz = float(d.subtree_angmom[self.pelvis][2])
        com = d.subtree_com[self.pelvis]
        v = float(np.linalg.norm(d.subtree_linvel[self.pelvis][:2]))
        h = max(0.3, float(com[2] - (p[2] - pel_rel)))
        lz_n = Lz / (self.mass * h * max(v, 0.5))
        self.all_Lz.append(lz_n)
        if slung_idle:
            self.gen_hand_speed.extend(speeds)
            self.gen_env_in.append(env_ok)
            self.gen_Lz.append(lz_n)
            if not self._run_open:
                self.gen_runs.append({"wt": [], "qarm": [], "dqarm": []})
                self._run_open = True
            run = self.gen_runs[-1]
            run["wt"].append(vt[:3].copy())
            run["qarm"].append(d.qpos[self.arm_qadr].copy())
            run["dqarm"].append(d.qvel[self.arm_dadr].copy())
        else:
            self._run_open = False
            if (not r.rifle_slung) and not self.offhand.is_active:
                self.combat_hand_speed.extend(speeds)

    # ------------------------------------------------------------------
    def _arm_spectral(self) -> dict[str, Any]:
        out: dict[str, Any] = {"arm_jerk_rms": None, "arm_induced_torso_wobble": None, "torso_angvel_1_6hz_var": None,
                               "coherent_frac": None, "general_idle_s": 0.0}
        runs = [r for r in self.gen_runs if len(r["wt"]) >= 8]
        out["general_idle_s"] = round(sum(len(r["wt"]) for r in self.gen_runs) * 0.02, 2)
        if not runs:
            return out
        jerks = []
        for r in runs:
            q = np.array(r["qarm"])
            if len(q) >= 4:
                jerks.append((np.diff(q, n=3, axis=0) / 0.02 ** 3).ravel())
        if jerks:
            out["arm_jerk_rms"] = float(np.sqrt(np.mean(np.square(np.concatenate(jerks)))))
        try:
            from scipy.signal import coherence, welch
        except Exception:
            return out
        tot_w = tot_var = tot_coh_var = 0.0
        coh_bins = all_bins = 0
        for r in runs:
            n = len(r["wt"])
            if n < 128:
                continue
            wt = np.array(r["wt"])
            dq = np.array(r["dqarm"])
            nper = 128
            for ax in range(3):
                f, P = welch(wt[:, ax], fs=50.0, nperseg=nper)
                band = (f >= 1.0) & (f <= 6.0)
                df = float(f[1] - f[0])
                cmax = np.zeros_like(f)
                for j in range(dq.shape[1]):
                    if np.std(dq[:, j]) < 1e-6:
                        continue
                    _f, C = coherence(wt[:, ax], dq[:, j], fs=50.0, nperseg=nper)
                    cmax = np.maximum(cmax, C)
                var = float(np.sum(P[band]) * df)
                cvar = float(np.sum(P[band & (cmax > 0.5)]) * df)
                tot_var += var * n
                tot_coh_var += cvar * n
                coh_bins += int(np.sum(band & (cmax > 0.5)))
                all_bins += int(np.sum(band))
            tot_w += n
        if tot_w > 0:
            out["torso_angvel_1_6hz_var"] = tot_var / tot_w
            out["arm_induced_torso_wobble"] = tot_coh_var / tot_w
            out["coherent_frac"] = coh_bins / max(all_bins, 1)
        return out

    # ------------------------------------------------------------------
    def finalize(self, d: mujoco.MjData) -> dict[str, Any]:
        sol, route = self.sol, self.route
        T = self.wp_t
        names = [w for w, _ in self.wps]
        tag_wp = {w["tag"]: w["name"] for w in route["waypoints"]}  # waypoints by tag: robust to course edits
        FINISH_WP = route["waypoints"][-1]["name"]

        def TG(tag: str) -> str:
            return tag_wp.get(tag, "")

        def seg_t(a: str, b: str) -> float | None:
            return round(T[b] - T[a], 3) if a in T and b in T else None

        t_segment = {f"{a}->{b}": seg_t(a, b) for a, b in zip(names[:-1], names[1:])}
        pos = {w: p for w, p in self.wps}

        def mean_speed(a: str, b: str) -> float | None:
            t = seg_t(a, b)
            if not t or t <= 0:
                return None
            return round(float(np.linalg.norm(pos[b] - pos[a])) / t, 3)

        seg_speed = {k: mean_speed(*k.split("->")) for k in t_segment}

        def vz(a: str, b: str) -> float | None:
            t = seg_t(a, b)
            return round(abs(pos[b][2] - pos[a][2]) / t, 3) if t else None

        sprint = None
        if self.sprint_t0 is not None and self.sprint_t1 is not None:
            dt_s = self.sprint_t1 - self.sprint_t0
            dist = 30.0 - self.sprint_x0
            sprint = {"time_s": round(dt_s, 3), "dist_m": round(dist, 3), "mean_mps": round(dist / dt_s, 3),
                      "time_30m_equiv_s": round(dt_s * 30.0 / dist, 3), "start": "standing (includes acceleration)"}
        speed = {
            "t_segment": t_segment,
            "segment_mean_mps": seg_speed,
            "sprint": sprint,
            "sprint_time_30m": sprint["time_30m_equiv_s"] if sprint else None,
            "sprint_mean_mps": sprint["mean_mps"] if sprint else None,
            "zigzag_time": seg_t("wp_02", "wp_06"),
            "zigzag_mean_mps": (round(sum(float(np.linalg.norm(pos[names[k + 1]][:2] - pos[names[k]][:2]))
                                          for k in range(2, 6)) / seg_t("wp_02", "wp_06"), 3)
                                if seg_t("wp_02", "wp_06") else None),
            "stairs_up_vz": {"S1": vz(TG("stairs_up_bottom:S1"), TG("stairs_up_top:S1")),
                             "S2A": vz(TG("stairs_up_bottom:S2A"), TG("station_c5:landing")),
                             "S2B": vz(TG("stairs_up_bottom:S2B"), TG("stairs_up_top:S2B"))},
            "stairs_down_vz": {"S3": vz(TG("stairs_down_top:S3"), TG("stairs_down_bottom:S3"))},
            "ramp_speed": {"R15": mean_speed(TG("ramp_down_top:R15"), TG("ramp_down_bottom:R15")),
                           "R8": mean_speed(TG("ramp_down_top:R8"), TG("ramp_down_bottom:R8")), "R12": None},
            "t_door": {},
            "t_station": {},
            "course_time": seg_t("wp_00", FINISH_WP),
        }
        speed["course_mean_mps"] = round(route["primary_length_m"] / speed["course_time"], 3) if speed["course_time"] else None
        for w, tag in ((w["name"], w["tag"]) for w in route["waypoints"]):
            if "door_approach:" in tag:
                dn = tag.split(":", 1)[1]
                ex = next(x["name"] for x in route["waypoints"] if x["tag"].endswith(f"door_exit:{dn}"))
                speed["t_door"][dn] = seg_t(w, ex)
        # ---------------- accuracy ----------------
        shots = sol.shots
        acc: dict[str, Any] = {"stations": {}}
        all_t = all_h = all_first = n_first = mv_shots = mv_hits = wrong = 0
        stance_ok = stance_n = 0
        for sid, st in route["stations"].items():
            ss = [s for s in shots if s["station"] == sid]
            rec = sol.station_log.get(sid)
            hits = sum(1 for s in ss if s.get("hit"))
            own_plate_hits = sum(1 for s in ss if s.get("hit_station_plate"))
            wr = sum(1 for s in ss if s.get("wrong_target"))
            n_targets = len(st["targets"])
            tg = rec["targets"] if rec else {}
            plates_hit = sum(1 for v in tg.values() if v.get("hit"))
            fsh = [v["first_shot_hit"] for v in tg.values() if v.get("first_shot_hit") is not None]
            mv = [s for s in ss if s["moving"]]
            band = {"crouch": (0.55, 0.70), "kneel": (0.38, 0.50)}.get(st["stance"])
            heights = [self.shot_pel_rel.get(shots.index(s)) for s in ss]
            heights = [h for h in heights if h is not None]
            comp = None
            if band and heights:
                ok = sum(1 for h in heights if band[0] <= h <= band[1])
                comp = ok / len(heights)
                stance_ok += ok
                stance_n += len(heights)
            t_station = (round(rec["t_last_hit"] - rec["t_arrive"], 3)
                         if rec and rec.get("t_last_hit") is not None and rec.get("t_arrive") is not None else None)
            speed["t_station"][sid] = t_station
            ex = self.exposure.get(sid, {})
            acc["stations"][sid] = {
                "reached": rec is not None,
                "stance": st["stance"],
                "shots": len(ss),
                "hits": hits,
                "own_plate_hits": own_plate_hits,
                "plates_hit": f"{plates_hit}/{n_targets}",
                "hit_rate": round(hits / len(ss), 3) if ss else None,
                "first_shot_hit_rate": round(sum(fsh) / len(fsh), 3) if fsh else None,
                "angular_error_deg_mean": round(float(np.mean([s["ang_err_deg"] for s in ss])), 3) if ss else None,
                "angular_error_deg_max": round(float(np.max([s["ang_err_deg"] for s in ss])), 3) if ss else None,
                "miss_distance_m_mean": round(float(np.mean([s["miss_dist_m"] for s in ss])), 4) if ss else None,
                "wrong_target_hits": wr,
                "moving_shots": len(mv),
                "moving_hits": sum(1 for s in mv if s.get("hit")),
                "lead_error_deg_mean": (round(float(np.mean([s["err_at_impact_deg"] for s in mv if "err_at_impact_deg" in s])), 3)
                                        if any("err_at_impact_deg" in s for s in mv) else None),
                "stance_band_m": band,
                "pelvis_rel_at_shots_m": [round(h, 3) for h in heights],
                "stance_compliance": None if comp is None else round(comp, 3),
                "stance_adapt": rec.get("stance_adapt") if rec else None,
                "exposure_s": round(ex.get("exposed_s", 0.0), 2) if ex else None,
                "time_at_station_s": round(ex.get("station_s", 0.0), 2) if ex else None,
                "targets": tg,
            }
            all_t += len(ss)
            all_h += hits
            all_first += sum(fsh)
            n_first += len(fsh)
            mv_shots += len(mv)
            mv_hits += sum(1 for s in mv if s.get("hit"))
            wrong += wr
        n_targets_total = sum(len(st["targets"]) for st in route["stations"].values())
        plates_total = sum(int(v["plates_hit"].split("/")[0]) for v in acc["stations"].values())
        acc.update({
            "shots": all_t, "hits": all_h,
            "hit_rate": round(all_h / all_t, 3) if all_t else None,
            "first_shot_hit_rate": round(all_first / n_first, 3) if n_first else None,
            "moving_hit_rate": round(mv_hits / mv_shots, 3) if mv_shots else None,
            "wrong_target_hits": wrong,
            "plates_hit": plates_total, "plates_total": n_targets_total,
            "stance_compliance": round(stance_ok / stance_n, 3) if stance_n else None,
            "angular_error_deg_mean": round(float(np.mean([s["ang_err_deg"] for s in shots])), 3) if shots else None,
            "miss_distance_m_mean": round(float(np.mean([s["miss_dist_m"] for s in shots])), 4) if shots else None,
        })
        # ---------------- precision ----------------
        has_beam = self.beam_a is not None
        u = (self.beam_b - self.beam_a) if has_beam else np.array([1.0, 0.0])
        Lb = float(np.linalg.norm(u))
        u /= Lb
        nb = np.array([-u[1], u[0]])
        beam_lat, beam_off, edge_risk = [], 0, 0
        stone_err, stone_miss, stone_n = [], 0, 0
        stone_xy = np.array([s["center"] for s in self.stones]).reshape(-1, 2)
        stone_half = np.array([s["half"] for s in self.stones])
        for stc in self.stances:
            xy = stc["xy"]
            rel = xy - (self.beam_a if has_beam else 0.0)
            along, lat = float(rel @ u), float(rel @ nb)
            in_beam_zone = has_beam and 0.0 <= along <= Lb and abs(lat) < 1.2 and not any("platform" in g for g in stc["geoms"])
            on_beam = any(g.startswith("beam_01") for g in stc["geoms"])
            if in_beam_zone and (on_beam or "floor" in stc["geoms"] or stc["geom"] == "floor"):
                y_world = self.beam_a[1] + along * u[1]
                width = next((w for y0, y1, w in self.beam_widths if y0 <= y_world <= y1), self.beam_widths[-1][2])
                beam_lat.append(lat)
                if (not on_beam) or abs(lat) > width / 2.0:
                    beam_off += 1
                elif width / 2.0 - abs(lat) < 0.05:
                    edge_risk += 1
                continue
            bx0, bx1, by0, by1 = self.stone_box
            if bx0 <= xy[0] <= bx1 and by0 <= xy[1] <= by1 and not any("platform" in g for g in stc["geoms"]):
                stone_n += 1
                dists = np.linalg.norm(stone_xy - xy, axis=1)
                k = int(np.argmin(dists))
                stone_err.append(float(dists[k]))
                on_stone = any(g.startswith("stone_") for g in stc["geoms"])
                if not on_stone:
                    stone_miss += 1
                else:
                    margin = float(stone_half[k] - np.max(np.abs(xy - stone_xy[k])))
                    if margin < 0.05:
                        edge_risk += 1
        prec = {
            "beam_steps": len(beam_lat),
            "beam_lateral_rms_m": _rms(beam_lat),
            "beam_max_dev_m": float(np.max(np.abs(beam_lat))) if beam_lat else None,
            "beam_off_steps": beam_off,
            "stone_footfalls": stone_n,
            "stone_placement_err_m": float(np.mean(stone_err)) if stone_err else None,
            "stone_misses": stone_miss,
            "lateral_dev_rms_m": _rms(self.lat_dev),
            "lateral_dev_rms_sprint_m": _rms(self.lat_dev_sprint),
            "heading_err_rms_deg": _rms(self.head_err),
            "door_contact_precision": {},
            "stair_toe_clearance_min_m": None if self.toe_clear_min == float("inf") else round(self.toe_clear_min, 4),
            "stair_edge_scuffs": self.stair_scuffs,
        }
        for dn, dd in self.doors.items():
            if dd["kind"] == "hand":
                tot = dd["hand_imp_good"] + dd["hand_imp_other"]
                prec["door_contact_precision"][dn] = None if tot <= 0 else round(dd["hand_imp_good"] / tot, 3)
            else:
                tot = dd["foot_imp_kickplate"] + dd["foot_imp_other"]
                prec["door_contact_precision"][dn] = None if tot <= 0 else round(dd["foot_imp_kickplate"] / tot, 3)
        # ---------------- stability ----------------
        guard_eps = list(self.guard_eps.values())
        by_geom: dict[str, int] = {}
        for ep in guard_eps:
            k = ep["geom"].split("_0")[0]
            by_geom[k] = by_geom.get(k, 0) + ep["n"]
        n_guard = sum(ep["n"] for ep in guard_eps)
        arm = self._arm_spectral()
        stab = {
            "fell": self.fell,
            "falls": len(self.fall_events),
            "fall_events": self.fall_events,
            "falls_recovered": sum(1 for e in self.fall_events if "recovered_after_s" in e),
            "fall_reason": self.fall_reason,
            "min_pelvis_height_m": None if self.min_pel_rel == float("inf") else round(self.min_pel_rel, 3),
            "min_pelvis_height_excl_kneel_m": None if self.min_pel_rel_nokneel == float("inf") else round(self.min_pel_rel_nokneel, 3),
            "torso_tilt_rms_deg": _rms(self.tilt),
            "torso_tilt_max_deg": float(np.max(self.tilt)) if self.tilt else None,
            "pelvis_yaw_rate_rms": _rms(self.yaw_rate),
            "pelvis_roll_rate_rms": _rms(self.roll_rate),
            "contact_impulse_spikes": self.spikes,
            "foot_force_peak_bw": round(self.spike_peak_bw, 3),
            "guard_impacts_over_150n": self.guard_impacts,
            "foot_slip_m_mean": float(np.mean([s["slip"] for s in self.stances])) if self.stances else None,
            "foot_slip_m_p95": float(np.percentile([s["slip"] for s in self.stances], 95)) if self.stances else None,
            "edge_risk_events": edge_risk,
            "rail_contacts": n_guard,
            "rail_contacts_by_geom": by_geom,
            "braces": 0,
            "braces_note": "no environment push schedule in this eval -> no contact qualifies as a brace (SPEC 2.4 rule a)",
            "arm": {
                "hand_speed_rms_rel_torso": _rms(self.gen_hand_speed),
                "hand_speed_rms_rel_torso_combat": _rms(self.combat_hand_speed),
                "hands_in_ready_envelope_frac": (round(float(np.mean(self.gen_env_in)), 3) if self.gen_env_in else None),
                "whole_body_yaw_ang_mom_rms": _rms(self.gen_Lz),
                "whole_body_yaw_ang_mom_rms_all": _rms(self.all_Lz),
                "manip_ready_time_s": self.manip_ready,
                **arm,
            },
        }
        # ---------------- manipulation ----------------
        manip: dict[str, Any] = {"doors": {}, "crate": None}
        for dn, dd in self.doors.items():
            ts = self.tel.doors[dn]
            appr = next((w["name"] for w in route["waypoints"] if w["tag"].endswith(f"door_approach:{dn}")), None)
            ex = next((w["name"] for w in route["waypoints"] if w["tag"].endswith(f"door_exit:{dn}")), None)
            t_app = T.get(appr)
            manip["doors"][dn] = {
                "kind": dd["kind"],
                "door_max_angle_rad": round(dd["q_max"], 3),
                "door_open": dd["q_max"] >= 1.3,
                "breached": dd["q_max"] >= 1.0,
                "robot_through": ex in T,
                "success": bool(dd["q_max"] >= 1.3 and ex in T),
                "door_open_time_s": (round(dd["t_open"] - t_app, 3) if (dd["t_open"] is not None and t_app is not None) else None),
                "door_contact_force_peak_n": round(ts.hand_max_force_n if dd["kind"] == "hand" else ts.foot_max_force_n, 2),
                "door_impulse_ns": round(ts.hand_impulse_ns if dd["kind"] == "hand" else ts.foot_impulse_ns, 3),
                "first_contact": dd["first_contact"],
                "kick_foot_first": (None if dd["kind"] != "kick" or dd["first_contact"] is None
                                    else dd["first_contact"]["category"] == "foot"),
                "kick_attempts": sol.kick_attempts.get(dn) if dd["kind"] == "kick" else None,
                "foot_strikes": dd["foot_strikes"] if dd["kind"] == "kick" else None,
                "push_force_efficiency_m": (round(dd["ang_imp"] / dd["lin_imp"], 3) if dd["kind"] == "hand" and dd["lin_imp"] > 0 else None),
                "non_limb_contact_impulse_ns": round(dd["body_imp_other"], 3),
            }
        if self.crate is not None:
            cxy = d.xpos[self.crate["bid"]][:2]
            err = float(np.linalg.norm(cxy - self.crate["goal"]))
            tf = self.crate["t_first_hand"]
            ti = self.crate["t_in_goal"]
            manip["crate"] = {
                "name": self.crate["name"],
                "final_xy": [round(float(v), 3) for v in cxy],
                "crate_final_err_m": round(err, 3),
                "success": err <= self.crate["tol"],
                "crate_tilt_max_deg": round(self.crate["tilt_max"], 2),
                "crate_push_time_s": round(ti - tf, 3) if (tf is not None and ti is not None) else None,
                "hand_max_force_n": round(self.tel.hand_crate_max_force_n, 2),
            }
        integrity = {
            "max_abs_qfrc_applied": float(self.tel.max_abs_qfrc_applied),
            "max_abs_xfrc_applied": float(self.tel.max_abs_xfrc_applied),
            "elastic_band": False,
            "robot_state_writes": False,
        }
        return {"speed": speed, "accuracy": acc, "precision": prec, "stability": stab, "manipulation": manip,
                "integrity": integrity,
                "waypoints": {"captured": [w for w in names if w in T], "missed": [w for w in names if w not in T],
                              "capture_t": {w: round(t, 3) for w, t in T.items()},
                              "min_dist_m": {w: (round(v, 3) if v < 1e8 else None) for w, v in self.wp_min.items() if w not in T}}}


def composite_score(mt: dict[str, Any], *, completed: bool, fell: bool, cheat: bool, stations_skipped: list[str],
                    route_len: float, elapsed: float, frac_route: float) -> dict[str, Any]:
    """SPEC §2.6: 25 accuracy + 20 speed + 15 precision + 25 stability + 15 manipulation (clipped linear maps)."""
    acc, spd, pre, sta, man = mt["accuracy"], mt["speed"], mt["precision"], mt["stability"], mt["manipulation"]
    a_hit = _clip01((acc["hit_rate"] or 0.0) / 0.9)
    a_cov = acc["plates_hit"] / max(acc["plates_total"], 1)
    a_st = acc["stance_compliance"] if acc["stance_compliance"] is not None else 0.0
    accuracy = 0.5 * a_hit + 0.3 * a_cov + 0.2 * a_st
    s_sprint = _lin(spd["sprint_time_30m"], 8.6, 30.0) if spd["sprint_time_30m"] else 0.0
    if spd["course_time"]:
        s_course = _lin(spd["course_time"], 360.0, 1200.0)
    else:  # incomplete: mean progress speed vs. the 242 m / 360 s anchor
        s_course = _clip01((frac_route * route_len / max(elapsed, 1e-6)) / (route_len / 360.0)) * frac_route
    speed = 0.3 * s_sprint + 0.7 * s_course
    p_beam = _lin(pre["beam_lateral_rms_m"], 0.04, 0.15) * (1.0 - _clip01(pre["beam_off_steps"] / 6.0)) if pre["beam_steps"] else 0.0
    p_st = (_lin(pre["stone_placement_err_m"], 0.05, 0.25) * (1.0 - _clip01(pre["stone_misses"] / 7.0))
            if pre["stone_footfalls"] else 0.0)
    p_lat = _lin(pre["lateral_dev_rms_m"], 0.05, 0.30) if pre["lateral_dev_rms_m"] is not None else 0.0
    p_head = _lin(pre["heading_err_rms_deg"], 5.0, 30.0) if pre["heading_err_rms_deg"] is not None else 0.0
    precision = 0.3 * p_beam + 0.3 * p_st + 0.2 * p_lat + 0.2 * p_head
    st_fall = 0.0 if fell else 1.0
    st_tilt = _lin(sta["torso_tilt_rms_deg"], 4.0, 15.0) if sta["torso_tilt_rms_deg"] is not None else 0.0
    st_spk = _lin(float(sta["contact_impulse_spikes"]), 0.0, 50.0)
    st_rail = _lin(float(sta["rail_contacts"] + 0.5 * sta["braces"]), 0.0, 20.0)
    stability = (0.4 * st_fall + 0.3 * st_tilt + 0.15 * st_spk + 0.15 * st_rail) * frac_route ** 0.5
    items = [v["success"] for v in man["doors"].values()] + ([man["crate"]["success"]] if man["crate"] else [])
    manipulation = sum(1.0 for x in items if x) / max(len(items), 1)
    blocks = {"accuracy": accuracy, "speed": speed, "precision": precision, "stability": stability,
              "manipulation": manipulation}
    raw = 25 * accuracy + 20 * speed + 15 * precision + 25 * stability + 15 * manipulation
    cap = None
    if fell or cheat or stations_skipped or not completed:
        cap = 40.0
    score = min(raw, cap) if cap is not None else raw
    return {"score": round(score, 2), "raw_score": round(raw, 2), "cap": cap,
            "blocks": {k: round(v, 3) for k, v in blocks.items()},
            "terms": {"hit": round(a_hit, 3), "plate_coverage": round(a_cov, 3), "stance": round(a_st, 3),
                      "sprint": round(s_sprint, 3), "course": round(s_course, 3), "beam": round(p_beam, 3),
                      "stones": round(p_st, 3), "lateral": round(p_lat, 3), "heading": round(p_head, 3),
                      "no_fall": st_fall, "tilt": round(st_tilt, 3), "spikes": round(st_spk, 3), "rail": round(st_rail, 3)}}


class _DivergenceDiag:
    """GNDM_DIAG=1: ring buffer of per-step physics summaries, dumped when the sim diverges (BADQACC)."""

    def __init__(self, m: mujoco.MjModel, sim_env, n: int = 60) -> None:
        import collections
        self.m, self.sim_env, self.buf = m, sim_env, collections.deque(maxlen=n)
        self.jn = {}
        for j in range(m.njnt):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j{j}"
            nd = {0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])]
            for k in range(nd):
                self.jn[int(m.jnt_dofadr[j]) + k] = nm + (f"[{k}]" if nd > 1 else "")

    def _geom(self, g: int) -> str:
        m = self.m
        return (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
                or f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))}/g{g}")

    def step(self, k: int, d: mujoco.MjData, stage: str) -> None:
        if d.time > 0.0:   # keep the last good full state + ctrl (dumped to .agents/tmp/diverge_state.npz on divergence)
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            st = np.empty(mujoco.mj_stateSize(self.m, spec))
            mujoco.mj_getState(self.m, d, st, spec)
            self.prev, self.last = getattr(self, "last", None), (st, self.m.dof_damping.copy())
        if k % 2:
            return
        qa, qv = np.abs(d.qacc), np.abs(d.qvel)
        ia, iv = int(np.argmax(qa)), int(np.argmax(qv))
        pen, pair = 0.0, ""
        if d.ncon:
            dist = d.contact.dist[:d.ncon]
            c = int(np.argmin(dist))
            pen = float(-dist[c])
            pair = f"{self._geom(int(d.contact.geom1[c]))}|{self._geom(int(d.contact.geom2[c]))}"
        tq = getattr(self.sim_env, "torques", None)
        it = int(np.argmax(np.abs(tq))) if tq is not None and len(tq) else -1
        self.buf.append(f"step {k} t={d.time:.3f} [{stage}] ncon={d.ncon} |qacc|max={qa[ia]:.3g}@{self.jn.get(ia, ia)} "
                        f"|qvel|max={qv[iv]:.3g}@{self.jn.get(iv, iv)} pen={pen:.4f} {pair} "
                        f"tau_max={abs(tq[it]) if it >= 0 else 0:.1f}@act{it} solver_iter={int(d.solver_niter[0])}")

    def dump(self, log) -> None:
        if getattr(self, "prev", None) is not None:
            os.makedirs(".agents/tmp", exist_ok=True)
            np.savez(".agents/tmp/diverge_state.npz", state=self.prev[0], damping=self.prev[1],
                     state_last=self.last[0], damping_last=self.last[1])
            log("[diag] saved .agents/tmp/diverge_state.npz (state 2 steps and 1 step before the divergence)")
        tq = getattr(self.sim_env, "torques", None)
        if tq is not None:
            log(f"[diag] torques at the diverging step: finite={bool(np.all(np.isfinite(tq)))} "
                f"max|tau|={np.nanmax(np.abs(tq)) if np.any(np.isfinite(tq)) else float('nan'):.1f} "
                f"nan_idx={np.where(~np.isfinite(tq))[0].tolist()}")
        d = getattr(self.sim_env, "mj_data", None)
        if d is not None:
            w = {mujoco.mjtWarning(i).name: (int(d.warning[i].number), int(d.warning[i].lastinfo)) for i in range(len(d.warning))
                 if d.warning[i].number > 0}
            log(f"[diag] warnings={w} time={d.time}")
        r = getattr(self, "router", None)
        if r is not None:
            log(f"[diag] router: {r.status_summary()} getup={getattr(r, '_getup_mode', None)} slung={r.rifle_slung} "
                f"sling_anim={getattr(r, '_sling_anim_rem', None)} alpha={r.blend_alpha:.3f}")
        log(f"[diag] dof_damping finite={bool(np.all(np.isfinite(self.m.dof_damping)))} max={np.nanmax(self.m.dof_damping):.2f}")
        log("[diag] last physics summaries before divergence:")
        for line in self.buf:
            log("[diag] " + line)

class _Recorder:
    """Offscreen chase-camera MP4 of a live rollout (mujoco.Renderer -> ffmpeg libx264). Rendering only reads state."""

    def __init__(self, args, m, bullets, soldier, metrics) -> None:
        import subprocess

        from sim.runners.capture_gifs import SceneRenderer

        w, h = (int(v) for v in str(args.record_size).lower().split("x"))
        self.w, self.h = w, h
        self.r = SceneRenderer(m, w, h, bullets)
        self.soldier, self.metrics, self.bullets = soldier, metrics, bullets
        dt = float(m.opt.timestep)
        self.every = max(1, int(round(float(args.record_speed) / (int(args.record_fps) * dt))))
        self.speed = float(args.record_speed)
        out = Path(args.record)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(int(args.record_fps)), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
            stdin=subprocess.PIPE,
        )
        self.look = None
        self.az = None
        self.frames = 0

    def _frame(self, d, banner: str | None = None) -> None:
        from sim.runners.capture_gifs import draw_overlay, free_camera

        pid = self.soldier.pelvis_id
        p = d.xpos[pid].copy()
        R = d.xmat[pid].reshape(3, 3)
        yaw = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
        target = np.array([p[0], p[1], p[2] + 0.1])
        self.look = target if self.look is None else self.look + 0.12 * (target - self.look)
        az_t = yaw + 30.0  # chase view: azimuth is the viewing direction (look along the heading, from behind-right)
        if self.az is None:
            self.az = az_t
        self.az += 0.04 * ((az_t - self.az + 180.0) % 360.0 - 180.0)
        cam = free_camera(self.look, azimuth=self.az, elevation=-22.0, distance=4.2)
        img = self.r.render(d, cam)
        t = float(d.time)
        ti = self.soldier.task_idx
        cur = self.soldier.tasks[ti].label if ti < len(self.soldier.tasks) else "finish"
        shots = getattr(self.bullets, "shots_fired", 0)
        hits = getattr(self.bullets, "hits", 0)
        lines = [f"t = {t:6.1f} s   ({self.speed:g}x speed)", f"task: {cur}",
                 f"mode: {self.soldier.router.status_summary()}"[:70], f"shots {shots}  hits {hits}"]
        img = draw_overlay(img, "GNDM Training Complex - G1 general soldier", lines,
                           footer="zero qfrc_applied / xfrc_applied", badge=banner)
        self.proc.stdin.write(np.ascontiguousarray(img[:, :, :3]).tobytes())
        self.frames += 1

    def step(self, d, steps: int) -> None:
        if steps % self.every == 0:
            self._frame(d)

    def close(self, d, steps: int, reason: str) -> None:
        for _ in range(int(2.5 * 30)):  # hold the final frame with the outcome
            self._frame(d, banner=reason[:60])
        self.proc.stdin.close()
        self.proc.wait()
        self.r.close()
        print(f"[run_training_complex] recorded {self.frames} frames -> MP4", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="RouteSoldier on the Training Complex (zero cheat forces) + SPEC metrics.")
    ap.add_argument("--seed", type=int, default=0, help="Seed for projectile spread and spawn jitter")
    ap.add_argument("--spawn-jitter", type=float, default=0.0,
                    help="Perturb the spawn by U(-j, j) m in x/y and U(-j, j) rad yaw (seeded by --seed; max 0.25)")
    ap.add_argument("--mover-seed", type=int, default=None,
                    help="Randomise moving-target phase/amplitude/speed (sim/training_complex_movers.py) with this seed")
    ap.add_argument("--max-steps", type=int, default=300000, help="Physics step budget (dt = 5 ms -> 1500 s)")
    ap.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG,
                    help="StairPolicyRouter YAML (default: v1 unified; v2: sim/configs/gndm_unified_v2_policy_config.yaml)")
    ap.add_argument("--route", type=Path, default=DEFAULT_ROUTE_JSON)
    ap.add_argument("--telemetry-out", type=Path, default=None, help="Write the full metric JSON here")
    ap.add_argument("--perception", choices=("truth", "lidar"), default="truth",
                    help="Terrain height scan: truth = perfect mj_ray casts (all scores before this flag); lidar = the "
                         "simulated LiDAR map only. Robot pose, velocity, doors, crate and targets stay ground truth")
    ap.add_argument("--lidar-walls", choices=("reject", "raw"), default="reject",
                    help="--perception lidar: reject = drop wall / door returns and stale cells from the ground map "
                         "(LiDAR returns only); raw = the unfiltered map")
    ap.add_argument("--spawn", default="start", help="Spawn site (spawn_<name>); non-start spawns need --start-wp")
    ap.add_argument("--spawn-pose", default=None,
                    help="SEGMENT EVAL: override the spawn pose as 'x,y,z,yaw' (z = floor height)")
    ap.add_argument("--start-wp", default=None,
                    help="SEGMENT EVAL: begin the plan at the first task starting at this waypoint (never 'completed')")
    ap.add_argument("--continue-on-fail", action="store_true",
                    help="Keep going after a failed task where possible (failure is still reported; never 'completed')")
    ap.add_argument("--weapon", default=None,
                    help="In-hand primary from sim/assets/ (e.g. xm29_oicw); default m4a1. Loads sim/weapons/configs/<id>.yaml")
    ap.add_argument("--fc-log", default=None,
                    help="Write a fire-control engagement log (JSONL: per-tick aim / rangefinder / truth, shots, outcomes)")
    ap.add_argument("--use-localizer", action="store_true",
                    help="Drive RouteSoldierPolicy._pose() from the sensor-only 360-deg LiDAR + IMU + FK SensorLocalizer")
    ap.add_argument("--fire-mode", default=None, choices=["primary", "alt", "alt_first"],
                    help="Weapon action: primary, alt (second action, e.g. the XM29 20 mm grenade module) or alt_first")
    ap.add_argument("--rifle-collision", action="store_true",
                    help="Give the M4A1 capsule collision proxies (sim/rifle_collision.py); default: visual-only rifle")
    ap.add_argument("--no-recover-falls", dest="recover_falls", action="store_false",
                    help="End the run at the first fall (default: the router's get-up skill stands the robot back up "
                         "and the run continues; falls are still counted and the run never scores as fall-free)")
    ap.add_argument("--getup-timeout", type=float, default=25.0, help="End the run if the robot is down this long")
    ap.add_argument("--debug-every", type=float, default=0.0, help="Print executive state every N sim seconds")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--integrator", choices=("implicitfast", "euler"), default="implicitfast",
                    help="MuJoCo integrator (implicitfast = mjlab training default; euler = the scene XML default)")
    ap.add_argument("--pd", choices=("implicit", "explicit"), default="implicit",
                    help="joint PD damping: implicit = kd as MuJoCo joint damping (stable, like mjlab's position "
                         "actuators); explicit = GR00T's Python -kd*dq torque (diverged: BADQACC hip-yaw oscillation)")
    ap.add_argument("--record", type=Path, default=None, help="Write an MP4 (H.264) of the run here (chase camera + HUD)")
    ap.add_argument("--record-fps", type=int, default=30)
    ap.add_argument("--record-speed", type=float, default=2.0, help="Playback speed-up (sim seconds per video second)")
    ap.add_argument("--record-size", default="960x540")
    return ap


def run(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    from sim.runners.run_paintball_sim import SCENE_FILES, _resolve_spawn, create_paintball_runtime

    log = (lambda _m: None) if args.quiet else (lambda s: print(s, flush=True))
    route = json.loads(Path(args.route).read_text(encoding="utf-8"))
    sx, sy, sz, syaw = _resolve_spawn("training-complex", SCENE_FILES["training-complex"], args.spawn)
    if args.spawn_pose:
        sx, sy, sz, syaw = (float(v) for v in args.spawn_pose.split(","))
    jitter = float(np.clip(args.spawn_jitter, 0.0, 0.25))
    dx = dy = dyaw = 0.0
    if jitter > 0.0:
        dx, dy, dyaw = (float(v) for v in np.random.default_rng(args.seed).uniform(-jitter, jitter, size=3))
        log(f"[run_training_complex] spawn jitter dx={dx:+.3f} dy={dy:+.3f} dyaw={dyaw:+.3f} (seed {args.seed})")
    # robot model the stack's policies were trained on (`course_model: train`); GNDM_COURSE_MODEL overrides
    _cm = (_yaml_mod.safe_load(Path(args.policy_config).read_text(encoding="utf-8")) or {}).get("course_model")
    if _cm and "GNDM_COURSE_MODEL" not in os.environ:
        os.environ["GNDM_COURSE_MODEL"] = str(_cm)
    weapon_cfg_path = None
    if args.weapon:
        weapon_cfg_path = REPO_ROOT / "sim" / "weapons" / "configs" / f"{args.weapon}.yaml"
        if not weapon_cfg_path.exists():
            raise SystemExit(f"no course config for weapon '{args.weapon}': run `python -m sim.weapons.build_course_configs "
                             f"{args.weapon}`")
    log(f"[run_training_complex] weapon: {args.weapon or 'm4a1 (sim/configs/rifle_config.yaml)'}")
    log(f"[run_training_complex] robot model: {os.environ.get('GNDM_COURSE_MODEL', 'legacy')}")
    rt = create_paintball_runtime(scene="training-complex", spawn=args.spawn,
                                  spawn_override=(sx + dx, sy + dy, sz, syaw + dyaw), no_band=True, with_rifle=True,
                                  headless=True, stair_config=args.policy_config, enable_telemetry=True,
                                  rifle_collision=args.rifle_collision,
                                  **({"rifle_config": weapon_cfg_path} if weapon_cfg_path else {}))
    sim_env, router, offhand, bullets, tel = rt["sim_env"], rt["stair_router"], rt["offhand"], rt["bullets"], rt["telemetry"]
    m, d = sim_env.mj_model, sim_env.mj_data
    if os.environ.get("GNDM_NO_FOREGRIP", "0") == "1":  # diagnostic: release the left-hand/handguard weld
        _eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_handguard")
        if _eq >= 0:
            d.eq_active[_eq] = 0
            print("[run_training_complex] left-hand handguard weld disabled (GNDM_NO_FOREGRIP)")
    # Physics must match training: mjlab trains with the implicitfast integrator (the scene XML leaves MuJoCo's
    # explicit Euler default, which diverged -- BADQACC -- in hard contacts: crate push, door kick, get-up).
    m.opt.integrator = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
                        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[args.integrator]
    router.implicit_damping = args.pd == "implicit"
    router.terrain_perception = args.perception
    if args.perception == "lidar":  # the runtime does not attach the LiDAR to the router in headless runs
        lidar = rt["lidar_3d"]
        if lidar is None or not lidar.available:
            raise SystemExit("--perception lidar: the runtime has no LiDAR sensor")
        lidar.clear_map()
        lidar.reject_walls = args.lidar_walls == "reject"
        lidar.scan(d)
        router.attach_lidar_sensor(lidar)
    log(f"[run_training_complex] terrain perception: {args.perception}")
    movers = []
    if args.mover_seed is not None:
        from sim.training_complex_movers import randomize_moving_targets

        movers = randomize_moving_targets(m, d, seed=args.mover_seed)
        mujoco.mj_forward(m, d)
    dt = float(m.opt.timestep)
    import yaml as _yaml

    exec_kw = (_yaml.safe_load(Path(args.policy_config).read_text(encoding="utf-8")) or {}).get("route_executive") or {}
    if args.weapon:
        # weapon hold geometry (sim/weapons/configs/<id>.yaml `executive:`) wins over the stack's M4A1 values
        exec_kw = {**exec_kw, **(rt["rifle_cfg"].get("executive") or {})}
    if args.fire_mode:
        exec_kw = {**exec_kw, "fire_mode": args.fire_mode}
    soldier = RouteSoldierPolicy(m, router, offhand, bullets, sim_dt=dt, route=route, log=log,
                                 start_wp=args.start_wp, continue_on_fail=args.continue_on_fail,
                                 cfg=RouteSoldierConfig(**exec_kw) if exec_kw else None)
    if args.weapon:
        soldier.attach_weapon(args.weapon, rt["rifle_cfg"]["firing"])
    from sim.fire_control.sensors import FireControlSensors

    soldier.fc_sensors = FireControlSensors(m)
    if args.use_localizer:
        from sim.sensors.localizer import HumanoidSensorDriver, OccupancyMap2D, SensorLocalizer
        occ_map = OccupancyMap2D.from_mujoco_model(
            m, d, res_m=0.12, margin_m=1.0, z_min=float(sz) + 0.35, z_max=float(sz) + 2.4,
            exclude_bodies=soldier.robot_bodies,
        )
        soldier.sensor_driver = HumanoidSensorDriver(
            m, n_azimuth=48, elevation_deg=(-45.0, -30.0, -15.0, -4.0, -0.5, 2.5, 8.0),
            max_range_m=30.0, gyro_noise_std=0.005, accel_noise_std=0.06, range_noise_std=0.025,
            mag_noise_deg=1.5, seed=args.seed + 77,
        )
        soldier.localizer = SensorLocalizer(occ_map, initial_pose=(sx + dx, sy + dy, syaw + dyaw))
        log(f"[run_training_complex] SensorLocalizer hooked (map={occ_map.nx}x{occ_map.ny} @ {occ_map.res} m)")
    if args.fc_log:
        from sim.fire_control.recorder import EngagementRecorder

        soldier.fc_recorder = EngagementRecorder(args.fc_log)
    metrics = CourseMetrics(m, route, soldier, router, offhand, tel, (sx + dx, sy + dy))
    log(f"[run_training_complex] dt={dt} config={Path(args.policy_config).name} kick={router.has_kick_skill} "
        f"athletic={router.athletic_policy is not None} sprint_vx={soldier.sprint_vx} tasks={len(soldier.tasks)}")
    dbg = max(1, int(round(args.debug_every / dt))) if args.debug_every > 0 else 0
    rec = _Recorder(args, m, bullets, soldier, metrics) if args.record else None
    exit_code, reason = EXIT_INCOMPLETE, "step budget exhausted"
    t_wall = time.time()
    steps = 0
    t_prev = float(d.time)
    diag = _DivergenceDiag(m, sim_env) if os.environ.get("GNDM_DIAG", "0") == "1" else None
    if diag is not None:
        diag.router = router
    if diag is not None:
        print(f"[diag] integrator={int(m.opt.integrator)} stepped_model_is_m={sim_env.mj_model is m} "
            f"dt={m.opt.timestep} iterations={m.opt.iterations} solver={int(m.opt.solver)} cone={int(m.opt.cone)}", flush=True)
    for steps in range(1, int(args.max_steps) + 1):
        soldier.step(d)
        sim_env.sim_step()
        metrics.step(d)
        if rec is not None:
            rec.step(d, steps)
        if dbg and steps % dbg == 0:
            log(soldier.debug_line(d))
        t_now = float(d.time)
        diverged = t_now + 1e-9 < t_prev or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
        if diag is not None:
            diag.step(steps, d, soldier.stage)
            if diverged:
                diag.dump(lambda x: print(x, flush=True))
        t_prev = t_now
        if diverged:
            # MuJoCo auto-resets mjData on divergence (state + time back to the model defaults): everything after
            # that point is meaningless, so stop instead of silently continuing from a teleported robot.
            exit_code, reason = EXIT_STALL, (f"physics diverged (MuJoCo auto-reset: BADQACC or sim time went backwards) during "
                                             f"'{soldier.stage}' at step {steps}")
            break
        if tel.max_abs_qfrc_applied > 0.0 or tel.max_abs_xfrc_applied > 0.0:
            exit_code, reason = EXIT_CHEAT, "cheat external force detected"
            break
        if metrics.fell and not args.recover_falls:
            exit_code, reason = EXIT_FELL, f"robot fell: {metrics.fall_reason}"
            break
        if metrics.down and metrics.down_t > args.getup_timeout:
            exit_code, reason = EXIT_FELL, (f"robot fell and did not get back up within {args.getup_timeout:.0f} s: "
                                            f"{metrics.fall_events[-1]['reason']}")
            break
        if soldier.failed:
            exit_code, reason = EXIT_STALL, soldier.fail_reason
            break
        if soldier.done:
            for _ in range(100):
                soldier.step(d)
                sim_env.sim_step()
                metrics.step(d)
            exit_code, reason = EXIT_OK, "route complete"
            break
    if rec is not None:
        rec.close(d, steps, reason)
    wall = time.time() - t_wall
    mt = metrics.finalize(d)
    names = [w["name"] for w in route["waypoints"]]
    stations_skipped = [s for s in route["stations"] if s not in soldier.station_log or
                        soldier.station_log[s].get("t_done") is None]
    failed_tasks = [t for t in soldier.task_results if not t["ok"]]
    cheat = exit_code == EXIT_CHEAT
    if exit_code == EXIT_OK and (args.start_wp or args.spawn != "start"):
        exit_code, reason = EXIT_INCOMPLETE, "segment evaluation (partial start) never counts as completion"
    FINISH_WP = route["waypoints"][-1]["name"]
    if exit_code == EXIT_OK and (failed_tasks or stations_skipped or FINISH_WP not in mt["waypoints"]["capture_t"]):
        exit_code, reason = EXIT_INCOMPLETE, (f"finished with failed tasks {[t['label'] for t in failed_tasks]} / "
                                              f"skipped stations {stations_skipped} / finish not captured")
    completed = exit_code == EXIT_OK
    last_cap = max((names.index(w) for w in mt["waypoints"]["capture_t"]), default=0)
    frac = (last_cap / (len(names) - 1)) if not completed else 1.0
    score = composite_score(mt, completed=completed, fell=metrics.fell, cheat=cheat, stations_skipped=stations_skipped,
                            route_len=float(route["primary_length_m"]), elapsed=float(d.time), frac_route=frac)
    summary = {
        "completed": completed,
        "exit_code": exit_code,
        "exit_reason": reason,
        "seed": args.seed,
        "spawn": args.spawn,
        "spawn_jitter": jitter,
        "spawn_offset": [round(dx, 4), round(dy, 4), round(dyaw, 4)],
        "mover_seed": args.mover_seed,
        "movers": movers,
        "policy_config": str(Path(args.policy_config)),
        "start_wp": args.start_wp,
        "perception": router.perception_summary(),
        "sim_time_s": round(float(d.time), 2),
        "wall_time_s": round(wall, 1),
        "route_fraction": round(frac, 3),
        "last_waypoint": names[last_cap] if mt["waypoints"]["capture_t"] else None,
        "stations_skipped": stations_skipped,
        "failed_tasks": failed_tasks,
        "score": score,
        "metrics": mt,
        "executive": soldier.summary(),
        "weapon": soldier.weapon_summary(),
        "fire_control_log": (str(soldier.fc_recorder.path) if soldier.fc_recorder is not None else None),
        "telemetry": {k: v for k, v in tel.summary().items() if k not in ("target_hit_names",)},
    }
    if soldier.fc_recorder is not None:
        soldier.fc_recorder.close()
    try:
        rt["sim"].close()
    except Exception:
        pass
    return exit_code, summary


def main() -> int:
    args = build_parser().parse_args()
    exit_code, s = run(args)
    if args.telemetry_out is not None:
        out = Path(args.telemetry_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(s, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                       encoding="utf-8")
    mt = s["metrics"]
    res = {
        "completed": s["completed"], "exit_reason": s["exit_reason"], "perception": s["perception"], "seed": s["seed"], "mover_seed": s["mover_seed"],
        "score": s["score"]["score"], "raw_score": s["score"]["raw_score"], "blocks": s["score"]["blocks"],
        "route_fraction": s["route_fraction"], "last_waypoint": s["last_waypoint"],
        "sim_time_s": s["sim_time_s"], "course_time": mt["speed"]["course_time"],
        "sprint_time_30m": mt["speed"]["sprint_time_30m"],
        "hit_rate": mt["accuracy"]["hit_rate"], "plates_hit": f"{mt['accuracy']['plates_hit']}/{mt['accuracy']['plates_total']}",
        "stations": {k: v["plates_hit"] for k, v in mt["accuracy"]["stations"].items() if v["reached"]},
        "doors": {k: round(v["door_max_angle_rad"], 2) for k, v in mt["manipulation"]["doors"].items()},
        "crate_err_m": (mt["manipulation"]["crate"] or {}).get("crate_final_err_m"),
        "fell": mt["stability"]["fell"], "falls": mt["stability"]["falls"], "falls_recovered": mt["stability"]["falls_recovered"], "min_pelvis_height_m": mt["stability"]["min_pelvis_height_m"],
        "torso_tilt_rms_deg": mt["stability"]["torso_tilt_rms_deg"],
        "max_abs_qfrc_applied": mt["integrity"]["max_abs_qfrc_applied"],
        "max_abs_xfrc_applied": mt["integrity"]["max_abs_xfrc_applied"],
        "stations_skipped": s["stations_skipped"], "wall_time_s": s["wall_time_s"],
    }
    print("[run_training_complex] RESULT " + json.dumps(res, default=str), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
