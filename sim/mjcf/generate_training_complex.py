#!/usr/bin/env python3
"""GNDM "Training Complex": a non-linear, 3-level General Soldier training/evaluation course.

Writes `sim/mjcf/scenes/training_complex.xml` plus a machine-readable route manifest
`sim/mjcf/scenes/training_complex_route.json` (waypoints, segments, stations, targets, spawns).

Levels:  L1 ground z = 0.0 | L2 deck z = 3.0 | L3 roof z = 6.0  (+ mezzanine z = 1.5, switchback landing z = 4.5)

Top view (x east, y north; numbers in metres):

    y=24  [N-landing L2]--S3 stairs down-->[mezz 1.5]---- 8 deg ramp down ----> (33,23) --> FINISH (36,16)
          ^ 15 deg ramp down from L3 (x=11.5, y 10->21.2)
    y=19        beam end -> stones -> rubble -> (29,17.4)
    y=12   beam (x=16.5, northbound)                    | S1 straight stairs (x=29, y 16->10) up to L2
    y=10  +=====================+=====================+
          | GROUND west room    | GROUND east room    |   L2 deck covers x 10..30, y -4..10
          | C2 window (kneel... | crate -> bay        |<- D1 hand door (x=30, y=3)   C1 crouch station (34,-4) ->
          |  ...stand) -> west  |<- D2 kick (x=20,y=7)|                              targets east 6..25 m
    y=-4  +=====================+=====================+     ^ zig-zag lane (x 31.3..36.7, y -20..-6)
                    12 deg ramp branch (x=28, y -18.1 -> -4) up to L2 (wp_alt_*)
    y=-22 START (0,-22) ======== 30 m sprint lane ========> (30,-22) --> (34,-20.5)

  L2: S1 top (29,10) -> C3 elevated parapet (29.3,1) firing east -> D3 hand door into L2 room (x=20, y=6)
      -> C4 CQB targets in room -> D4 kick door out (y=2, x=14) -> corridor -> switchback S2:
      flight A west (3.0->4.5) -> landing (C5, firing west) -> flight B east (4.5->6.0) -> top landing -> L3.
  L3: C6 kneel behind 0.55 m parapet firing west (20-25 m) -> 15 deg ramp down north -> N-landing (L2 height)
      -> S3 stairs down to mezzanine -> 8 deg ramp down -> finish.

Conventions reused from generate_scenes.py / generate_santa_clara.py (so OffhandManipulator, kick logic,
BulletSystem and run_paintball_sim spawn fallback work unchanged):
  * hand doors  `door_hand_*`  (ArenaBuilder.add_hinged_door, `door_handle_<door>_pos|neg` sites)
  * kick doors  `door_kick_*`  (ArenaBuilder.add_kick_door, pure-contact spring latch, opens toward left(u))
  * crate       `movable_crate_*` (slide x/y joints)
  * targets     geoms `target_plate_<station>_<nn>` (moving: `target_plate_<station>_mv_<nn>`)
  * spawns      `<site name="spawn_<name>" pos="x y floor_z" euler="0 0 yaw">`
  * waypoints   `wp_00 .. wp_NN` (primary route, ordered), `wp_alt_*` (12 deg ramp branch)
  * stations    `station_<id>` sites (euler yaw = firing / work direction)

No <actuator> block is emitted on purpose: run_paintball_sim.compose_g1_arena_xml merges arena actuators BEFORE
the robot's, which would shift the robot's ctrl indices. Moving targets are therefore passive, frictionless,
undamped spring-mass sliders (contype=0) that oscillate deterministically from t = 0 (no applied forces).

Usage:
    python sim/mjcf/generate_training_complex.py [--seed 42] [--output-dir sim/mjcf/scenes]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_scenes import ArenaBuilder, _fmt, _yaw_pitch_quat  # noqa: E402

Z1, Z2, Z3 = 0.0, 3.0, 6.0
ZMEZZ, ZLAND = 1.5, 4.5
DECK_T = 0.20
WALL_H = 2.80          # storey wall height (deck underside at +2.80)
RISER, TREAD = 0.15, 0.30
GROUND_WALL_T = 0.22

# Muzzle heights above the standing floor used for line-of-sight design checks (G1 + M4A1, approx.)
MUZZLE_H = {"stand": 1.20, "crouch": 1.00, "kneel": 0.85}


class TrainingComplexBuilder(ArenaBuilder):
    def __init__(self, seed: int) -> None:
        super().__init__("training_complex", seed=seed)
        vis = self.root.find("visual")
        vis.find("map").set("zfar", "60")
        for name, rgba in [
            ("mat_l2", "0.40 0.46 0.52 1"),
            ("mat_l3", "0.47 0.42 0.52 1"),
            ("mat_mezz", "0.52 0.47 0.38 1"),
            ("mat_lane", "0.30 0.32 0.34 1"),
            ("mat_beam", "0.15 0.55 0.75 1"),
            ("mat_stone", "0.50 0.48 0.44 1"),
            ("mat_rubble", "0.42 0.38 0.32 1"),
            ("mat_target", "0.88 0.16 0.12 1"),
            ("mat_target_mv", "0.95 0.45 0.05 1"),
            ("mat_gate", "0.10 0.80 0.30 0.55"),
            ("mat_marker", "0.95 0.95 0.95 1"),
        ]:
            ET.SubElement(self.asset, "material", name=name, rgba=rgba, roughness="0.8")
        self.route: dict = {"waypoints": [], "alt_waypoints": [], "segments": [], "stations": {}, "spawns": {},
                            "doors": {}, "crates": {}, "precision": {}}
        self.counts: dict[str, int] = {}

    # ------------------------------------------------------------------ small helpers
    def nc(self, g: ET.Element) -> ET.Element:
        g.set("contype", "0")
        g.set("conaffinity", "0")
        return g

    def count(self, k: str, n: int = 1) -> None:
        self.counts[k] = self.counts.get(k, 0) + n

    def slab(self, name: str, x0: float, x1: float, y0: float, y1: float, z_top: float, thick: float,
             material: str, friction: str | None = "1.0 0.005 0.0001") -> ET.Element:
        return self.add_box(name, (0.5 * (x0 + x1), 0.5 * (y0 + y1), z_top - thick / 2.0),
                            (0.5 * (x1 - x0), 0.5 * (y1 - y0), thick / 2.0), material, friction=friction)

    def column(self, x: float, y: float, z0: float, z1: float, r: float = 0.12) -> None:
        self.add_box(self._next_id("column"), (x, y, 0.5 * (z0 + z1)), (r, r, 0.5 * (z1 - z0)), "mat_steel")

    def rail(self, p0, p1, z0: float, height: float = 1.0, prefix: str = "rail") -> None:
        self.add_guardrail(p0, p1, z0=z0, height=height, prefix=prefix)
        self.count("rail_segment")

    def sloped_rail(self, p0, z0: float, p1, z1: float, height: float = 1.0, prefix: str = "srail") -> None:
        """Rail following a slope (ramp edge): top + mid bars + posts every ~2 m."""
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        run = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        pitch = math.atan2(z1 - z0, run)
        q = _yaw_pitch_quat(yaw, pitch)
        L = math.hypot(run, z1 - z0)
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        for off, mat in ((height - 0.03, "mat_hazard"), (0.50, "mat_steel")):
            self.add_box(self._next_id(f"{prefix}_bar"), (mx, my, 0.5 * (z0 + z1) + off), (L / 2.0, 0.025, 0.025),
                         mat, quat=q)
        n = max(2, int(round(run / 2.0)) + 1)
        for i in range(n):
            f = i / (n - 1)
            px, py, pz = p0[0] + dx * f, p0[1] + dy * f, z0 + (z1 - z0) * f
            self.add_box(self._next_id(f"{prefix}_post"), (px, py, pz + height / 2.0), (0.03, 0.03, height / 2.0),
                         "mat_steel", euler=(0.0, 0.0, yaw))
        self.count("rail_segment")

    def flight(self, start_xy, direction, z_bottom: float, z_top: float, width: float, z_base: float,
               prefix: str, rails: tuple = (True, True)) -> tuple[float, float]:
        """Straight stair flight ascending along `direction` from start_xy (riser 0.15, tread 0.30).

        Each step is a solid column down to z_base (no toe-snag voids). Returns top-edge xy.
        rails = (left, right) w.r.t. +perp(dir): True (just outside the flight), "inset" (5 cm inside the tread edge,
        used where an adjacent lower flight shares the boundary) or False (side bounded by a wall / higher flight)."""
        ux, uy = direction
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        px, py = -uy, ux
        yaw = math.atan2(uy, ux)
        rise = z_top - z_bottom
        nsteps = max(1, int(round(rise / RISER)))
        r = rise / nsteps
        for i in range(nsteps):
            top = z_bottom + (i + 1) * r
            s = (i + 0.5) * TREAD
            self.add_box(self._next_id(f"{prefix}_step"), (start_xy[0] + ux * s, start_xy[1] + uy * s, 0.5 * (top + z_base)),
                         (TREAD / 2.0 + 0.004, width / 2.0, 0.5 * (top - z_base)), "mat_stair", euler=(0.0, 0.0, yaw),
                         friction="1.0 0.005 0.0001")
            self.count("stair_step")
        run = nsteps * TREAD
        end = (start_xy[0] + ux * run, start_xy[1] + uy * run)
        for side, on in zip((-1.0, 1.0), rails):
            if not on:
                continue
            lat = side * (width / 2.0 + (-0.05 if on == "inset" else 0.05))
            a = (start_xy[0] + px * lat, start_xy[1] + py * lat)
            b = (end[0] + px * lat, end[1] + py * lat)
            self.sloped_rail(a, z_bottom, b, z_top, height=0.95, prefix=f"{prefix}_hrail")
        return end

    def ramp(self, start_xy, end_xy, z0: float, z1: float, width: float, prefix: str) -> None:
        """Flush walkable ramp slab with ground piers, low curbs and sloped guardrails on both sides."""
        dx, dy = end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]
        run = math.hypot(dx, dy)
        ux, uy = dx / run, dy / run
        px, py = -uy, ux
        yaw = math.atan2(dy, dx)
        pitch = math.atan2(z1 - z0, run)
        q = _yaw_pitch_quat(yaw, pitch)
        L = math.hypot(run, z1 - z0)
        t = 0.18
        mx = 0.5 * (start_xy[0] + end_xy[0]) + ux * math.sin(pitch) * t / 2.0
        my = 0.5 * (start_xy[1] + end_xy[1]) + uy * math.sin(pitch) * t / 2.0
        mz = 0.5 * (z0 + z1) - math.cos(pitch) * t / 2.0
        self.add_box(f"{prefix}_deck", (mx, my, mz), (L / 2.0, width / 2.0, t / 2.0), "mat_ramp", quat=q,
                     friction="1.0 0.005 0.0001")
        # piers to the ground
        n = max(1, int(run // 3.0))
        for i in range(1, n + 1):
            f = i / (n + 0.6)
            zt = z0 + (z1 - z0) * f - 0.20
            if zt < 0.4:
                continue
            for side in (-1.0, 1.0):
                lat = side * (width / 2.0 - 0.15)
                self.column(start_xy[0] + dx * f + px * lat, start_xy[1] + dy * f + py * lat, 0.0, zt, r=0.09)
        for side in (-1.0, 1.0):
            lat = side * (width / 2.0 + 0.05)
            a = (start_xy[0] + px * lat, start_xy[1] + py * lat)
            b = (end_xy[0] + px * lat, end_xy[1] + py * lat)
            self.sloped_rail(a, z0, b, z1, height=1.0, prefix=f"{prefix}_rail")
        self.count("ramp")

    def door_wall(self, p0, p1, z0: float, height: float, center_dist: float, kind: str, name: str | None,
                  prefix: str, extra_openings: list[dict] | None = None, thickness: float = GROUND_WALL_T) -> None:
        """Wall p0->p1 with a 1.6 m doorway (+ physical hand/kick door). Kick doors open toward left(u)."""
        ops = [{"center_dist": center_dist, "width": 1.6, "z_bottom": 0.0, "z_top": 2.15, "kind": "door",
                "hinged": False}] + list(extra_openings or [])
        self.add_wall_segment(p0, p1, z0=z0, height=height, thickness=thickness, material="mat_wall_ext",
                              prefix=prefix, openings=ops)
        if kind == "open" or name is None:
            return
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        yaw = math.atan2(uy, ux)
        s0 = max(0.2, center_dist - 0.8)
        hinge = (p0[0] + ux * (s0 + 0.06), p0[1] + uy * (s0 + 0.06), z0)
        if kind == "kick":
            self.add_kick_door(hinge_pos=hinge, yaw=yaw, width=1.44, height=2.04, exact_name=name)
        else:
            self.add_hinged_door(hinge_pos=hinge, yaw=yaw, width=1.50, height=2.06, exact_name=name)
        self.count(f"{kind}_door")
        c = (p0[0] + ux * center_dist, p0[1] + uy * center_dist)
        self.route["doors"][name] = {"kind": kind, "hinge": [round(v, 3) for v in hinge], "center": [round(c[0], 3), round(c[1], 3), z0],
                                     "open_dir": [round(-uy, 3), round(ux, 3)], "floor_z": z0}

    # ------------------------------------------------------------------ semantic sites
    def spawn(self, name: str, x: float, y: float, z: float, yaw: float) -> None:
        ET.SubElement(self.worldbody, "site", name=f"spawn_{name}", type="cylinder", pos=_fmt((x, y, z)),
                      euler=_fmt((0.0, 0.0, yaw)), size="0.40 0.005", rgba="0.20 0.85 0.30 0.45")
        self.route["spawns"][name] = [x, y, z, round(yaw, 4)]

    def wp(self, x: float, y: float, z: float, tag: str, alt: bool = False) -> str:
        lst = self.route["alt_waypoints" if alt else "waypoints"]
        x, y, z = round(x, 3), round(y, 3), round(z, 3)
        name = f"wp_alt_{len(lst):02d}" if alt else f"wp_{len(lst):02d}"
        rgba = (0.95, 0.55, 0.15, 0.7) if alt else (0.15, 0.75, 0.95, 0.7)
        self.add_site(name, (x, y, z + 0.02), rgba, size=0.18)
        lst.append({"name": name, "pos": [x, y, z], "tag": tag})
        return name

    def station(self, sid: str, x: float, y: float, z: float, yaw: float, stance: str, cover: str) -> None:
        ET.SubElement(self.worldbody, "site", name=f"station_{sid}", type="box", pos=_fmt((x, y, z + 0.01)),
                      euler=_fmt((0.0, 0.0, yaw)), size="0.35 0.35 0.005", rgba="0.95 0.85 0.10 0.6")
        self.route["stations"][sid] = {"pos": [x, y, z], "yaw": round(yaw, 4), "stance": stance, "cover": cover,
                                       "muzzle_z": z + MUZZLE_H[stance], "targets": []}

    def target(self, sid: str, idx: int, x: float, y: float, zc: float, face_yaw: float, half: float = 0.28,
               ground_z: float = 0.0) -> None:
        name = f"target_plate_{sid}_{idx:02d}"
        self.add_box(name, (x, y, zc), (0.03, half, half), "mat_target", euler=(0.0, 0.0, face_yaw))
        self.add_box(f"target_stand_{sid}_{idx:02d}", (x + 0.08 * math.cos(face_yaw + math.pi), y + 0.08 * math.sin(face_yaw + math.pi),
                     0.5 * (ground_z + zc - half)), (0.04, 0.05, 0.5 * (zc - half - ground_z)), "mat_steel",
                     euler=(0.0, 0.0, face_yaw))
        self.count("target_static")
        self._register_target(sid, name, (x, y, zc), half, moving=None)

    def moving_target(self, sid: str, idx: int, x: float, y_min: float, y_max: float, zc: float, face_yaw: float,
                      speed: float = 1.0, mass: float = 2.0, half: float = 0.28) -> None:
        """Passive undamped spring slider along world y: oscillates y_min <-> y_max, peak speed `speed` m/s."""
        name = f"target_plate_{sid}_mv_{idx:02d}"
        amp = 0.5 * (y_max - y_min)
        omega = speed / amp
        k = mass * omega * omega
        # static, non-colliding track + end posts
        self.nc(self.add_box(f"target_track_{sid}_mv_{idx:02d}", (x + 0.12, 0.5 * (y_min + y_max), zc - half - 0.05),
                             (0.03, amp + half + 0.2, 0.03), "mat_steel"))
        for yy in (y_min - half - 0.2, y_max + half + 0.2):
            self.add_box(self._next_id(f"target_trackpost_{sid}"), (x + 0.12, yy, 0.5 * (zc - half - 0.05)),
                         (0.04, 0.04, 0.5 * (zc - half - 0.05)), "mat_steel")
        body = ET.SubElement(self.worldbody, "body", name=f"target_mover_{sid}_mv_{idx:02d}", pos=_fmt((x, y_min, zc)))
        ET.SubElement(body, "joint", name=f"target_mover_{sid}_mv_{idx:02d}_slide", type="slide", axis="0 1 0",
                      stiffness=f"{k:.5f}", springref=f"{amp:.4f}", damping="0",
                      limited="false")
        ET.SubElement(body, "geom", name=name, type="box", size=_fmt((0.03, half, half)), euler=_fmt((0.0, 0.0, face_yaw)),
                      material="mat_target_mv", mass=f"{mass:.3f}", contype="0", conaffinity="0")
        self.count("target_moving")
        self._register_target(sid, name, (x, 0.5 * (y_min + y_max), zc), half,
                              moving={"axis": [0, 1, 0], "y_range": [y_min, y_max], "period_s": round(2 * math.pi / omega, 3),
                                      "peak_speed_mps": speed, "joint": f"target_mover_{sid}_mv_{idx:02d}_slide",
                                      "equilibrium_q": round(amp, 4), "max_amplitude_m": round(amp, 4),
                                      "mass_kg": mass, "stiffness": round(k, 5),
                                      "default_start": "q=0 (y_min) at rest -> full-amplitude oscillation",
                                      "randomize": "sim/training_complex_movers.py::randomize_moving_targets"})

    def _register_target(self, sid, name, c, half, moving) -> None:
        st = self.route["stations"][sid]
        sx, sy = st["pos"][0], st["pos"][1]
        rng = math.hypot(c[0] - sx, c[1] - sy)
        st["targets"].append({"geom": name, "center": [round(v, 3) for v in c], "half": half,
                              "range_m": round(rng, 2), "height_rel_muzzle_m": round(c[2] - st["muzzle_z"], 2),
                              "moving": moving})

    def write_all(self, xml_path: Path) -> None:
        self.write(xml_path)
        txt = xml_path.read_text().replace("generate_scenes.py", "generate_training_complex.py")
        xml_path.write_text(txt)


def build(seed: int = 42) -> TrainingComplexBuilder:
    b = TrainingComplexBuilder(seed)
    rng = b.rng
    b.add_lighting(extent=45.0)
    b.root.find("statistic").set("center", "22 0 3")

    ET.SubElement(b.worldbody, "geom", name="floor", type="plane", pos="21 -2 0", size="42 28 0.05",
                  material="mat_turf", friction="0.9 0.005 0.0001")

    # =====================================================================================
    # A. START + 30 m SPRINT LANE (y = -22, x 0 -> 30)
    # =====================================================================================
    b.spawn("start", 0.0, -22.0, Z1, 0.0)
    b.nc(b.add_box("sprint_lane_surface", (15.0, -22.0, 0.002), (16.5, 1.45, 0.002), "mat_lane"))
    for sy in (-23.6, -20.4):
        b.add_box(f"sprint_curb_{'s' if sy < -22 else 'n'}", (14.5, sy, 0.10), (16.5, 0.08, 0.10), "mat_barrier")
    for gx, tag in ((0.0, "start"), (30.0, "end")):
        for sy in (-23.85, -20.15):
            b.add_box(f"sprint_gate_{tag}_post_{'s' if sy < -22 else 'n'}", (gx, sy, 1.1), (0.06, 0.06, 1.1), "mat_hazard")
        b.nc(b.add_box(f"sprint_gate_{tag}_beam", (gx, -22.0, 2.25), (0.06, 1.9, 0.06), "mat_hazard"))
        b.nc(b.add_box(f"sprint_gate_{tag}_line", (gx, -22.0, 0.004), (0.05, 1.45, 0.002), "mat_marker"))
        b.add_site(f"gate_sprint_{tag}", (gx, -22.0, 0.02), (0.1, 0.9, 0.3, 0.6), size=0.12)
    for sx in range(5, 30, 5):
        b.nc(b.add_box(f"sprint_mark_{sx:02d}", (float(sx), -22.0, 0.003), (0.03, 1.40, 0.002), "mat_marker"))
    b.wp(0.0, -22.0, Z1, "start")
    b.wp(30.0, -22.0, Z1, "sprint_end")
    b.route["segments"].append({"id": "sprint", "type": "sprint", "from": "wp_00", "to": "wp_01", "length_m": 30.0,
                                "gates": ["gate_sprint_start", "gate_sprint_end"]})

    # =====================================================================================
    # B. ZIG-ZAG SLALOM LANE (x 31.3..36.7, y -21 -> -6), left 90 deg turn from sprint
    # =====================================================================================
    b.wp(34.0, -20.6, Z1, "turn_left_90")
    b.add_box("zig_curb_w", (31.3, -12.6, 0.10), (0.08, 6.4, 0.10), "mat_barrier")
    b.add_box("zig_curb_e", (36.7, -14.1, 0.10), (0.08, 8.0, 0.10), "mat_barrier")
    zig = []
    for i, py in enumerate((-17.5, -14.5, -11.5, -8.5)):
        b.add_cylinder(f"zig_pylon_{i + 1:02d}", (34.0, py, 0.55), 0.18, 0.55, "mat_barrel_orange")
        b.nc(b.add_box(f"zig_pylon_band_{i + 1:02d}", (34.0, py, 0.9), (0.19, 0.19, 0.06), "mat_marker"))
        wx = 32.7 if i % 2 == 0 else 35.3
        zig.append(b.wp(wx, py, Z1, "zigzag"))
    b.route["segments"].append({"id": "zigzag", "type": "zigzag", "from": "wp_02", "to": zig[-1], "pylons": 4,
                                "lateral_offset_m": 1.3, "pitch_m": 3.0})

    # B2. CROUCH TUNNEL into C1 (x 33.3..34.7, y -7.0..-5.6): 1.22 m ceiling, standing head height ~1.3 m, so the
    # soldier crouch-walks through it (COMBAT stance_height = crouch) straight into the crouch station.
    TUN_Y0, TUN_Y1, TUN_H = -7.0, -5.6, 1.22
    tyc, tyh = (TUN_Y0 + TUN_Y1) / 2, (TUN_Y1 - TUN_Y0) / 2
    for xw, side in ((33.25, "w"), (34.75, "e")):
        b.add_box(f"crouch_tunnel_wall_{side}", (xw, tyc, TUN_H / 2), (0.05, tyh, TUN_H / 2), "mat_barrier")
    b.add_box("crouch_tunnel_roof", (34.0, tyc, TUN_H + 0.04), (0.80, tyh, 0.04), "mat_hazard")
    b.wp(34.0, -7.6, Z1, "crouch_tunnel_in")
    b.route["segments"].append({"id": "crouch_tunnel", "type": "crouch_tunnel", "y": [TUN_Y0, TUN_Y1],
                                "ceiling_m": TUN_H, "width_m": 1.4})

    # =====================================================================================
    # C. STATION C1 - ground, CROUCH behind 0.70 m low cover, firing east 6..25 m (+ moving)
    # =====================================================================================
    b.station("c1", 34.0, -4.0, Z1, 0.0, "crouch", "low wall 0.70 m @ x=35.0")
    b.add_box("cover_c1_low", (35.0, -4.0, 0.35), (0.15, 1.5, 0.35), "mat_sandbag")
    b.wp(34.0, -4.0, Z1, "station_c1")
    for i, (tx, ty, tz) in enumerate([(40.0, -6.0, 0.60), (46.0, -2.0, 1.60), (52.0, -6.0, 0.45), (59.0, -3.5, 2.20)], 1):
        b.target("c1", i, tx, ty, tz, math.atan2(-4.0 - ty, 34.0 - tx))
    b.moving_target("c1", 1, 49.0, -10.0, -7.0, 1.10, math.pi, speed=0.9)
    b.add_wall_segment((62.0, -10.0), (62.0, 8.5), height=4.0, thickness=0.5, material="mat_wall_ext", prefix="backstop_east")

    # =====================================================================================
    # D. GROUND KILL HOUSE under the L2 deck (x 10..30, y -4..10), walls 2.8 m
    # =====================================================================================
    # C1b. STRAFE LANE (x 33.5, y -4 -> 3): leave C1 sideways, rifle held east on the C1 range (face=0 rad);
    # lane markers + side posts. The executive strafes it when "strafe" is in route_executive.strafe_seg_types.
    for k, ly in enumerate((-2.0, 0.0, 2.0)):
        b.nc(b.add_box(f"strafe_lane_mark_{k + 1:02d}", (33.6, ly, 0.003), (0.55, 0.03, 0.002), "mat_marker"))
    b.nc(b.add_box("strafe_lane_surface", (33.6, -0.5, 0.002), (0.6, 3.3, 0.002), "mat_lane"))
    b.wp(33.5, 3.0, Z1, "strafe_end:face=0.0")
    b.route["segments"].append({"id": "strafe", "type": "strafe", "from": "station_c1", "length_m": 7.0,
                                "face_yaw": 0.0})
    # east wall with D1 hand door (y = 3), entered heading west
    b.door_wall((30.0, -4.0), (30.0, 10.0), Z1, WALL_H, 7.0, "hand", "door_hand_tc_g1", "kh_east_wall",
                extra_openings=[{"center_dist": 11.5, "width": 1.4, "z_bottom": 0.95, "z_top": 1.85, "kind": "window"}])
    b.wp(31.3, 3.0, Z1, "hand_door_approach:door_hand_tc_g1")
    b.wp(28.3, 3.0, Z1, "hand_door_exit:door_hand_tc_g1")
    # pushable crate + target bay (push west ~3.5 m)
    crate = b.add_movable_crate((26.6, 3.0), z0=Z1, size=(0.38, 0.52, 0.42), mass=6.0, exact_name="movable_crate_tc_01",
                                damping=8.5, friction="0.14 0.005 0.0001")
    for j in b.worldbody.find(f"body[@name='{crate}']").findall("joint"):
        j.set("range", "-4.2 4.2")
    b.nc(b.add_box("crate_bay_outline", (23.0, 3.0, 0.003), (0.55, 0.70, 0.002), "mat_hazard"))
    b.add_site("crate_goal_tc_01", (23.0, 3.0, 0.02), (0.95, 0.7, 0.1, 0.6), size=0.15)
    b.route["crates"]["movable_crate_tc_01"] = {"start": [26.6, 3.0], "goal": [23.0, 3.0], "goal_tol_m": 0.5}
    b.wp(27.6, 3.0, Z1, "crate_push:movable_crate_tc_01")
    b.wp(24.2, 7.0, Z1, "turn")
    # partition with D2 kick door (y = 7), heading west -> opens west
    b.door_wall((20.0, -4.0), (20.0, 10.0), Z1, WALL_H, 11.0, "kick", "door_kick_tc_g1", "kh_partition")
    b.wp(21.3, 7.0, Z1, "kick_door_approach:door_kick_tc_g1")
    b.wp(18.3, 7.0, Z1, "kick_door_exit:door_kick_tc_g1")
    # west wall with firing window for C2 (y = -1.5, sill 0.95)
    b.add_wall_segment((10.0, -4.0), (10.0, 10.0), z0=Z1, height=WALL_H, thickness=GROUND_WALL_T, material="mat_wall_ext",
                       prefix="kh_west_wall",
                       openings=[{"center_dist": 2.5, "width": 2.4, "z_bottom": 0.95, "z_top": 1.95, "kind": "window"}])
    b.add_wall_segment((10.0, -4.0), (30.0, -4.0), z0=Z1, height=WALL_H, thickness=GROUND_WALL_T, material="mat_wall_ext",
                       prefix="kh_south_wall",
                       openings=[{"center_dist": 4.0, "width": 1.4, "z_bottom": 0.95, "z_top": 1.85, "kind": "window"},
                                 {"center_dist": 15.0, "width": 1.4, "z_bottom": 0.95, "z_top": 1.85, "kind": "window"}])
    b.door_wall((10.0, 10.0), (30.0, 10.0), Z1, WALL_H, 6.5, "open", None, "kh_north_wall")

    # C2: ground, STAND at window (sill 0.95 m), firing west 9..21 m
    b.station("c2", 11.4, -1.5, Z1, math.pi, "stand", "window sill 0.95 m (x=10 wall)")
    b.wp(11.4, -1.5, Z1, "station_c2")
    for i, (tx, ty, tz) in enumerate([(2.0, -1.6, 0.55), (-4.0, 0.5, 1.80), (-9.0, -3.5, 0.50)], 1):
        b.target("c2", i, tx, ty, tz, math.atan2(-1.5 - ty, 11.4 - tx))
    b.add_wall_segment((-15.0, -12.0), (-15.0, 12.5), height=6.0, thickness=0.5, material="mat_wall_ext", prefix="backstop_west")

    b.wp(16.5, 8.6, Z1, "doorway_approach")
    b.wp(16.5, 10.9, Z1, "doorway_exit")

    # =====================================================================================
    # E. PRECISION YARD (north): narrow beam -> stepping stones -> rubble
    # The beam + stepping stones are OFF by default (general soldier first; balance skills are trained later):
    # in their place a CQB hurdle lane (north leg) and firing station C7 (east leg). --precision-yard restores them.
    # =====================================================================================
    hb = 0.15
    if PRECISION_YARD:
        b.add_box("beam_platform_start", (16.5, 11.9, hb / 2), (0.6, 0.5, hb / 2), "mat_stair", friction="1.0 0.005 0.0001")
        b.add_box("beam_01_wide", (16.5, 14.4, hb / 2), (0.15, 2.0, hb / 2), "mat_beam", friction="1.0 0.005 0.0001")
        b.add_box("beam_01_narrow", (16.5, 17.4, hb / 2), (0.10, 1.0, hb / 2), "mat_beam", friction="1.0 0.005 0.0001")
        b.add_box("beam_platform_end", (16.5, 18.9, hb / 2), (0.6, 0.5, hb / 2), "mat_stair", friction="1.0 0.005 0.0001")
        b.add_site("beam_01_start", (16.5, 12.4, hb + 0.01), (0.2, 0.6, 0.95, 0.8), size=0.05, site_type="sphere")
        b.add_site("beam_01_end", (16.5, 18.4, hb + 0.01), (0.2, 0.6, 0.95, 0.8), size=0.05, site_type="sphere")
        b.wp(16.5, 11.9, hb, "beam_start")
        b.wp(16.5, 18.9, hb, "beam_end")
        b.route["precision"]["beam_01"] = {"axis_from": [16.5, 12.4], "axis_to": [16.5, 18.4], "top_z": hb,
                                           "width_m": [[12.4, 16.4, 0.30], [16.4, 18.4, 0.20]]}
        b.route["segments"].append({"id": "beam", "type": "beam", "length_m": 6.0, "width_m": "0.30 then 0.20"})
    else:
        # CQB hurdle lane: 1.4 m corridor (1.2 m walls) with two low barrier hurdles (0.12, 0.15 m; the blind COMBAT gait stalls at 0.22 m)
        for xw, side in ((15.8, "w"), (17.2, "e")):
            b.add_box(f"cqb_lane_wall_{side}", (xw, 15.4, 0.6), (0.06, 3.0, 0.6), "mat_barrier")
        for k, (yh, hh) in enumerate(((14.2, 0.12), (16.6, 0.15)), 1):
            b.add_box(f"lane_hurdle_{k:02d}", (16.5, yh, hh / 2), (0.64, 0.05, hh / 2), "mat_hazard")
        b.wp(16.5, 11.9, Z1, "hurdle_lane")
        b.wp(16.5, 18.9, Z1, "hurdle_lane_end")
        b.route["segments"].append({"id": "hurdle_lane", "type": "hurdles", "length_m": 7.0, "corridor_m": 1.4,
                                    "hurdle_h_m": [0.12, 0.15]})

    stones = []
    sx = 17.75
    for i in range(7):  # rng is drawn either way, so the rest of the course is identical with or without the yard
        sxy = (sx, 18.9 + rng.uniform(-0.16, 0.16))
        top = round(rng.uniform(0.08, 0.20), 3)
        half = 0.19 if i % 3 else 0.21
        if PRECISION_YARD:
            b.add_box(f"stone_{i + 1:02d}", (sxy[0], sxy[1], top / 2), (half, half, top / 2), "mat_stone",
                      friction="1.0 0.005 0.0001")
            b.add_site(f"stone_site_{i + 1:02d}", (sxy[0], sxy[1], top + 0.005), (0.95, 0.95, 0.2, 0.8), size=0.04,
                       site_type="sphere")
            stones.append({"name": f"stone_{i + 1:02d}", "center": [round(sxy[0], 3), round(sxy[1], 3)], "top_z": top,
                           "half": half})
        sx += 0.58
    if PRECISION_YARD:
        b.route["precision"]["stones"] = stones
        b.wp(22.0, 18.9, Z1, "stones_end")
        b.route["segments"].append({"id": "stones", "type": "stepping_stones", "count": len(stones), "pitch_m": 0.58})
    else:
        # STATION C7: crouch behind 0.70 m low cover, engaging south into the open yard (6..9 m)
        b.station("c7", 20.0, 18.9, Z1, -math.pi / 2, "crouch", "low wall 0.70 m @ y=18.2")
        b.add_box("cover_c7_low", (20.0, 18.2, 0.35), (1.2, 0.15, 0.35), "mat_sandbag")
        b.wp(20.0, 18.9, Z1, "station_c7")
        for i, (tx, ty, tz) in enumerate([(18.5, 12.8, 0.60), (20.6, 12.0, 1.40), (22.2, 13.6, 0.45)], 1):
            b.target("c7", i, tx, ty, tz, math.atan2(18.9 - ty, 20.0 - tx))
        b.wp(22.0, 18.9, Z1, "rubble_start")

    rub = []
    for ix in range(6):
        for iy in range(4):
            cx, cy = 22.75 + ix * 0.62, 17.95 + iy * 0.62
            h = rng.uniform(0.025, 0.085)
            g = b.add_box(f"rubble_{ix}_{iy}", (cx, cy, h / 2 - 0.01), (0.30, 0.30, h / 2 + 0.01), "mat_rubble",
                          euler=(rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), rng.uniform(0, 1.5)),
                          friction="0.9 0.005 0.0001")
            rub.append(round(h, 3))
    b.route["precision"]["rubble"] = {"x": [22.45, 26.15], "y": [17.65, 20.15], "h_max_m": max(rub)}
    b.wp(26.8, 18.9, Z1, "rubble_end")
    b.route["segments"].append({"id": "rubble", "type": "uneven", "cells": len(rub)})

    # =====================================================================================
    # F. S1: straight stair flight ground -> L2 (x = 29, southbound y 16 -> 10, 20 x 0.15 / 0.30)
    # =====================================================================================
    b.wp(29.0, 17.4, Z1, "stairs_up_bottom:S1")
    b.flight((29.0, 16.0), (0.0, -1.0), Z1, Z2, 1.6, Z1, "s1")
    b.wp(29.0, 9.4, Z2, "stairs_up_top:S1")
    b.route["segments"].append({"id": "S1", "type": "stairs_up", "steps": 20, "riser_m": RISER, "tread_m": TREAD,
                                "rise_m": 3.0, "dir": "south"})

    # =====================================================================================
    # G. L2 DECK (x 10..30, y -4..10, top 3.0) + L2 room (x 10..20, y 2..10) + L3 roof
    # =====================================================================================
    b.slab("deck_l2", 10.0 - 0.11, 30.0 + 0.11, -4.0 - 0.11, 10.0 + 0.11, Z2, DECK_T, "mat_l2")
    # L2 perimeter rails
    b.rail((20.1, 10.0), (28.1, 10.0), Z2, prefix="rail_l2_n")
    b.rail((10.0, -4.0), (26.98, -4.0), Z2, prefix="rail_l2_s1")
    b.rail((29.02, -4.0), (30.0, -4.0), Z2, prefix="rail_l2_s2")
    b.rail((10.0, -4.0), (10.0, 1.9), Z2, prefix="rail_l2_w")
    b.rail((30.0, -4.0), (30.0, -0.6), Z2, prefix="rail_l2_e1")
    b.rail((30.0, 3.6), (30.0, 10.0), Z2, prefix="rail_l2_e2")
    # C3 elevated parapet on east edge (solid, 0.80 m)
    b.add_box("cover_c3_parapet", (29.92, 1.5, Z2 + 0.40), (0.08, 2.1, 0.40), "mat_barrier")
    b.station("c3", 29.3, 1.5, Z2, 0.0, "stand", "parapet 0.80 m (L2 east edge)")
    b.wp(29.3, 1.5, Z2, "station_c3")
    for i, (tx, ty, tz) in enumerate([(40.0, 3.0, 0.50), (43.0, 5.5, 1.20), (51.0, 1.0, 2.40)], 1):
        b.target("c3", i, tx, ty, tz, math.atan2(1.5 - ty, 29.3 - tx))
    b.moving_target("c3", 1, 47.0, 2.0, 6.5, 1.00, math.pi, speed=1.1)

    # L2 room walls (z 3 -> 5.8)
    b.add_wall_segment((10.0, 2.0), (10.0, 10.0), z0=Z2, height=WALL_H, thickness=GROUND_WALL_T, material="mat_wall_ext",
                       prefix="l2_west_wall")
    b.add_wall_segment((10.0, 10.0), (20.0, 10.0), z0=Z2, height=WALL_H, thickness=GROUND_WALL_T, material="mat_wall_ext",
                       prefix="l2_north_wall",
                       openings=[{"center_dist": 3.0, "width": 1.4, "z_bottom": 0.95, "z_top": 1.85, "kind": "window"}])
    b.wp(23.0, 6.0, Z2, "turn")
    b.door_wall((20.0, 2.0), (20.0, 10.0), Z2, WALL_H, 4.0, "hand", "door_hand_tc_l2", "l2_east_wall")
    b.wp(21.4, 6.0, Z2, "hand_door_approach:door_hand_tc_l2")
    b.wp(18.3, 6.0, Z2, "hand_door_exit:door_hand_tc_l2")
    # C4: CQB inside L2 room, firing west 5..7 m, high/low
    b.station("c4", 17.6, 6.0, Z2, math.pi, "stand", "none (CQB)")
    b.wp(17.6, 6.0, Z2, "station_c4")
    for i, (tx, ty, tz) in enumerate([(12.0, 8.4, Z2 + 1.55), (11.5, 4.3, Z2 + 0.45), (12.6, 6.0, Z2 + 1.05)], 1):
        b.target("c4", i, tx, ty, tz, math.atan2(6.0 - ty, 17.6 - tx), half=0.22, ground_z=Z2)
    # D4 kick door in room south wall (x = 14), heading south -> wall drawn east->west so left(u) = -y
    b.door_wall((20.0, 2.0), (10.0, 2.0), Z2, WALL_H, 6.0, "kick", "door_kick_tc_l2", "l2_south_wall")
    b.wp(14.0, 3.35, Z2, "kick_door_approach:door_kick_tc_l2")
    b.wp(13.9, -0.2, Z2, "kick_door_exit:door_kick_tc_l2")
    b.wp(20.25, -0.3, Z2, "turn")

    # =====================================================================================
    # H. S2 switchback to L3: flight A west (3.0->4.5), landing (C5), flight B east (4.5->6.0)
    # =====================================================================================
    b.wp(20.25, -3.0, Z2, "stairs_up_bottom:S2A")
    b.flight((19.5, -3.0), (-1.0, 0.0), Z2, ZLAND, 1.2, Z2, "s2a", rails=(False, True))
    b.slab("landing_s2", 14.6, 16.5 + 0.004, -3.6, -1.2, ZLAND, ZLAND - Z2, "mat_stair")
    b.add_box("cover_c5_parapet", (14.68, -2.4, ZLAND + 0.30), (0.08, 1.2, 0.30), "mat_barrier")
    b.rail((14.6, -3.65), (16.5, -3.65), ZLAND, height=0.95, prefix="rail_landing_s")
    b.rail((14.6, -1.15), (16.45, -1.15), ZLAND, height=0.95, prefix="rail_landing_n")
    b.station("c5", 15.3, -2.4, ZLAND, math.pi, "stand", "landing parapet 0.60 m")
    b.wp(15.3, -2.4, ZLAND, "station_c5:landing")
    for i, (tx, ty, tz) in enumerate([(-2.0, -8.0, 1.50), (-6.0, -6.0, 2.50)], 1):
        b.target("c5", i, tx, ty, tz, math.atan2(-2.4 - ty, 15.3 - tx))
    b.moving_target("c5", 1, -3.0, -10.0, -6.5, 1.80, 0.0, speed=0.8)
    b.wp(16.2, -1.8, ZLAND, "stairs_up_bottom:S2B")
    b.flight((16.5, -1.8), (1.0, 0.0), ZLAND, Z3, 1.2, Z2, "s2b", rails=("inset", True))
    # top landing joining L3
    b.slab("landing_s2_top", 19.5 - 0.004, 21.0, -2.4, 2.05, Z3, DECK_T, "mat_l3")
    b.column(20.92, -2.3, Z2, Z3 - DECK_T, r=0.07)
    b.rail((21.0, -2.4), (21.0, 2.0), Z3, prefix="rail_top_e")
    b.rail((19.5, -2.4), (21.0, -2.4), Z3, prefix="rail_top_s")
    b.rail((19.5, -1.25), (19.5, 2.0), Z3, prefix="rail_top_w")
    b.wp(20.25, -1.8, Z3, "stairs_up_top:S2B")
    b.route["segments"].append({"id": "S2", "type": "switchback_up", "steps": [10, 10], "riser_m": RISER,
                                "tread_m": TREAD, "landing_z": ZLAND, "turn_deg": 180})

    # L3 roof deck
    b.slab("deck_l3", 10.0 - 0.11, 21.0, 2.0 - 0.11, 10.0 + 0.11, Z3, DECK_T, "mat_l3")
    b.column(20.85, 9.85, Z2, Z3 - DECK_T, r=0.09)
    b.column(20.85, 2.15, Z2, Z3 - DECK_T, r=0.09)
    b.rail((10.0, 2.0), (10.0, 4.6), Z3, prefix="rail_l3_w1")
    b.rail((10.0, 9.6), (10.0, 10.0), Z3, prefix="rail_l3_w2")
    b.rail((10.0, 10.0), (10.45, 10.0), Z3, prefix="rail_l3_n0")
    b.add_box("cover_c6_parapet", (10.08, 7.1, Z3 + 0.275), (0.08, 2.5, 0.275), "mat_barrier")
    b.rail((10.0, 2.0), (19.5, 2.0), Z3, prefix="rail_l3_s")
    b.rail((21.0, 2.0), (21.0, 10.0), Z3, prefix="rail_l3_e")
    b.rail((12.6, 10.0), (21.0, 10.0), Z3, prefix="rail_l3_n")
    b.wp(20.25, 3.0, Z3, "turn")
    # C6: L3 KNEEL behind 0.55 m parapet, firing west 19..25 m (+ moving)
    b.station("c6", 10.7, 7.0, Z3, math.pi, "kneel", "roof parapet 0.55 m")
    b.wp(10.7, 7.0, Z3, "station_c6")
    for i, (tx, ty, tz) in enumerate([(-8.0, 8.5, 3.5), (-13.0, 3.0, 4.0)], 1):
        b.target("c6", i, tx, ty, tz, math.atan2(7.0 - ty, 10.7 - tx))
    b.moving_target("c6", 1, -10.0, 5.0, 9.5, 3.00, 0.0, speed=1.0)

    # =====================================================================================
    # I. DESCENT: 15 deg ramp L3 -> N-landing (z 3), S3 stairs down -> mezzanine (1.5), 8 deg ramp -> ground
    # =====================================================================================
    b.wp(11.5, 9.3, Z3, "ramp_down_top:R15")
    r15_run = (Z3 - Z2) / math.tan(math.radians(15.0))
    b.ramp((11.5, 10.0), (11.5, 10.0 + r15_run), Z3, Z2, 2.0, "ramp15")
    y_nl = 10.0 + r15_run
    b.slab("deck_north_landing", 9.5, 15.5 + 0.004, y_nl - 0.004, 24.6, Z2, DECK_T, "mat_l2")
    for cx, cy in ((9.65, y_nl + 0.15), (9.65, 24.45), (15.35, 24.45), (15.35, y_nl + 0.15)):
        b.column(cx, cy, 0.0, Z2 - DECK_T)
    b.rail((9.5, y_nl), (10.4, y_nl), Z2, prefix="rail_nl_s1")
    b.rail((12.6, y_nl), (15.5, y_nl), Z2, prefix="rail_nl_s2")
    b.rail((9.5, y_nl), (9.5, 24.6), Z2, prefix="rail_nl_w")
    b.rail((9.5, 24.6), (15.5, 24.6), Z2, prefix="rail_nl_n")
    b.rail((15.5, y_nl), (15.5, 22.2), Z2, prefix="rail_nl_e1")
    b.rail((15.5, 23.8), (15.5, 24.6), Z2, prefix="rail_nl_e2")
    b.wp(11.5, y_nl + 0.6, Z2, "ramp_down_bottom:R15")
    b.route["segments"].append({"id": "R15", "type": "ramp_down", "deg": 15.0, "rise_m": 3.0, "run_m": round(r15_run, 2)})

    b.wp(15.0, 23.0, Z2, "stairs_down_top:S3")
    b.flight((18.5, 23.0), (-1.0, 0.0), ZMEZZ, Z2, 1.6, 0.0, "s3")
    b.slab("deck_mezz", 18.5 - 0.004, 22.5, 21.6, 24.4, ZMEZZ, ZMEZZ, "mat_mezz")
    b.rail((18.5, 21.6), (22.5, 21.6), ZMEZZ, prefix="rail_mz_s")
    b.rail((18.5, 21.6), (18.5, 22.2), ZMEZZ, prefix="rail_mz_w1")
    b.rail((18.5, 23.8), (18.5, 24.4), ZMEZZ, prefix="rail_mz_w2")
    b.rail((18.5, 24.4), (22.5, 24.4), ZMEZZ, prefix="rail_mz_n")
    b.rail((22.5, 21.6), (22.5, 21.98), ZMEZZ, prefix="rail_mz_e1")
    b.rail((22.5, 24.02), (22.5, 24.4), ZMEZZ, prefix="rail_mz_e2")
    b.wp(19.0, 23.0, ZMEZZ, "stairs_down_bottom:S3")
    b.route["segments"].append({"id": "S3", "type": "stairs_down", "steps": 10, "riser_m": RISER, "tread_m": TREAD,
                                "rise_m": 1.5})
    b.wp(22.2, 23.0, ZMEZZ, "ramp_down_top:R8")
    r8_run = ZMEZZ / math.tan(math.radians(8.0))
    b.ramp((22.5, 23.0), (22.5 + r8_run, 23.0), ZMEZZ, Z1, 2.0, "ramp8")
    b.wp(22.5 + r8_run + 0.6, 23.0, Z1, "ramp_down_bottom:R8")
    b.route["segments"].append({"id": "R8", "type": "ramp_down", "deg": 8.0, "rise_m": 1.5, "run_m": round(r8_run, 2)})
    b.nc(b.add_box("finish_pad", (36.0, 16.0, 0.003), (1.2, 1.2, 0.002), "mat_hazard"))  # decal: a 2 cm collidable slab snagged the feet
    b.wp(36.0, 16.0, Z1, "finish")

    # =====================================================================================
    # J. BRANCH: 12 deg ramp ground -> L2 south edge (skips the kill house / precision yard)
    # =====================================================================================
    r12_run = Z2 / math.tan(math.radians(12.0))
    b.ramp((28.0, -4.0 - r12_run), (28.0, -4.0), Z1, Z2, 2.0, "ramp12")
    b.wp(28.0, -4.0 - r12_run - 0.8, Z1, "branch_from:wp_01;ramp_up_bottom:R12", alt=True)
    b.wp(28.0, -3.3, Z2, "ramp_up_top:R12", alt=True)
    b.wp(29.3, 1.5, Z2, "merge_to:station_c3", alt=True)
    b.route["segments"].append({"id": "R12", "type": "ramp_up", "deg": 12.0, "rise_m": 3.0, "run_m": round(r12_run, 2),
                                "branch": True})

    # spawns per floor / zone
    b.spawn("sprint_end", 31.0, -22.0, Z1, math.pi / 2)
    b.spawn("range", 34.0, -4.0, Z1, 0.0)
    b.spawn("killhouse", 25.0, 6.5, Z1, math.pi)
    b.spawn("yard", 16.5, 10.9, Z1, math.pi / 2)
    b.spawn("stairs", 29.0, 17.4, Z1, -math.pi / 2)
    b.spawn("l2", 26.0, 6.0, Z2, math.pi)
    b.spawn("l2_room", 17.0, 7.5, Z2, math.pi)
    b.spawn("landing", 15.4, -2.4, ZLAND, math.pi)
    b.spawn("l3", 15.0, 6.0, Z3, math.pi)
    b.spawn("north_landing", 12.5, 23.0, Z2, 0.0)
    b.spawn("mezz", 20.5, 23.0, ZMEZZ, 0.0)
    b.spawn("ramp12", 28.0, -19.0, Z1, math.pi / 2)
    b.spawn("finish", 36.0, 16.0, Z1, -math.pi / 2)
    return b


PRECISION_YARD = False  # beam + stepping stones (see section E); set by --precision-yard


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision-yard", action="store_true", help="include the beam + stepping stones (off by default)")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "scenes")
    args = ap.parse_args()
    global PRECISION_YARD
    PRECISION_YARD = args.precision_yard
    b = build(args.seed)
    out = args.output_dir / "training_complex.xml"
    b.write_all(out)
    wps = b.route["waypoints"]
    length = sum(math.dist(wps[i]["pos"], wps[i + 1]["pos"]) for i in range(len(wps) - 1))
    b.route["primary_length_m"] = round(length, 1)
    b.route["counts"] = b.counts
    b.route["levels"] = {"L1": Z1, "mezz": ZMEZZ, "L2": Z2, "landing": ZLAND, "L3": Z3}
    (args.output_dir / "training_complex_route.json").write_text(json.dumps(b.route, indent=1))
    print(f"[OK] {out}  waypoints={len(wps)} alt={len(b.route['alt_waypoints'])} route~{length:.0f} m counts={b.counts}")


if __name__ == "__main__":
    main()
