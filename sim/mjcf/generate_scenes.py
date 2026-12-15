#!/usr/bin/env python3
"""Procedural MuJoCo (MJCF) paintball & combat obstacle course scene generator.

Generates three arena archetypes in `sim/mjcf/scenes/`:
  1. `paintball_flat.xml`
       Strictly single-level (z = 0) flat CQB/speedball paintball arena with
       walls, doorways, shoot-through windows, slatted fences, crates, barrels,
       jersey barriers, and inflatable-style bunkers. No stairs or inclines.
  2. `paintball_two_level.xml`
       Two-level tactical paintball compound with a ground floor (z = 0),
       elevated second-story fort & flank lookout decks (z = 2.4 m), connected
       by humanoid-traversable stairs (0.15 m rise x 0.32 m tread) and gentle
       walkable inclines/ramps (~14 deg), surrounded by procedurally sculpted
       MuJoCo heightfield terrain (berms, mounds, trenches), windows, fences,
       and cover obstacles.
  3. `combat_obstacle_course.xml`
       Sequential Combat Obstacle Course for evaluating the General Soldier
       Policy: Stage 1 combat firing targets, Stage 2 physical hand-pushed door
       (`door_hand_01`), Stage 3 hurdle + movable crate + 2-tier climb crate,
       Stage 4 pure-contact latched kick-breach door (`door_kick_01`), and
       Stage 5 ramp/stairs up to an elevated finish platform with final targets.

Usage:
    python sim/mjcf/generate_scenes.py
    python sim/mjcf/generate_scenes.py --scene course
    python sim/mjcf/generate_scenes.py --seed 123 --output-dir sim/mjcf/scenes
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Helpers for clean MJCF construction
# ---------------------------------------------------------------------------


def _fmt(vals: Iterable[float]) -> str:
    return " ".join(f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) > 1e-7 else "0" for v in vals)


def _yaw_pitch_quat(yaw: float, pitch: float) -> tuple[float, float, float, float]:
    """Return unit quaternion (w, x, y, z) for R_z(yaw) @ R_y(-pitch).

    Rotates local +X to (cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), +sin(pitch)),
    so positive `pitch` always tilts the +X end UP regardless of `yaw`.
    """
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(-pitch * 0.5), math.sin(-pitch * 0.5)
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + "  " * level
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = indent
        for child in elem:
            _indent_xml(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = indent
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = indent


class ArenaBuilder:
    """Composable MJCF builder with humanoid-scaled architectural primitives."""

    def __init__(self, model_name: str, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self._id_counter = 0

        self.root = ET.Element("mujoco", model=model_name)
        ET.SubElement(self.root, "compiler", angle="radian", coordinate="local")
        ET.SubElement(self.root, "option", timestep="0.002", gravity="0 0 -9.81")

        default = ET.SubElement(self.root, "default")
        ET.SubElement(default, "geom", friction="0.8 0.005 0.0001", condim="3")

        visual = ET.SubElement(self.root, "visual")
        ET.SubElement(visual, "headlight", diffuse="0.55 0.55 0.55", ambient="0.32 0.32 0.32", specular="0.1 0.1 0.1")
        ET.SubElement(visual, "rgba", haze="0.18 0.24 0.30 1")
        ET.SubElement(visual, "global", azimuth="-135", elevation="-28", offwidth="1920", offheight="1080")
        ET.SubElement(visual, "quality", shadowsize="4096")
        ET.SubElement(visual, "map", zfar="120")

        self.asset = ET.SubElement(self.root, "asset")
        self.worldbody = ET.SubElement(self.root, "worldbody")
        self._add_standard_assets()

    def _next_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter:04d}"

    def _add_standard_assets(self) -> None:
        # Skybox & procedural textures
        ET.SubElement(
            self.asset,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1="0.45 0.65 0.85",
            rgb2="0.12 0.18 0.25",
            width="512",
            height="3072",
        )
        ET.SubElement(
            self.asset,
            "texture",
            type="2d",
            name="tex_turf",
            builtin="checker",
            mark="edge",
            rgb1="0.24 0.36 0.22",
            rgb2="0.20 0.31 0.18",
            markrgb="0.30 0.42 0.27",
            width="256",
            height="256",
        )
        ET.SubElement(
            self.asset,
            "texture",
            type="2d",
            name="tex_concrete",
            builtin="checker",
            rgb1="0.56 0.57 0.58",
            rgb2="0.52 0.53 0.54",
            width="256",
            height="256",
        )
        ET.SubElement(
            self.asset,
            "texture",
            type="2d",
            name="tex_wood",
            builtin="flat",
            rgb1="0.58 0.43 0.27",
            width="64",
            height="64",
        )
        ET.SubElement(
            self.asset,
            "texture",
            type="2d",
            name="tex_terrain",
            builtin="checker",
            rgb1="0.38 0.34 0.24",
            rgb2="0.30 0.35 0.21",
            width="256",
            height="256",
        )

        # Materials
        materials = [
            ("mat_turf", {"texture": "tex_turf", "texuniform": "true", "texrepeat": "0.5 0.5", "reflectance": "0.05"}),
            ("mat_concrete", {"texture": "tex_concrete", "texuniform": "true", "texrepeat": "0.5 0.5", "reflectance": "0.05"}),
            ("mat_terrain", {"texture": "tex_terrain", "texuniform": "true", "texrepeat": "0.35 0.35", "reflectance": "0.03"}),
            ("mat_wall_ext", {"rgba": "0.62 0.60 0.56 1", "roughness": "0.85"}),
            ("mat_wall_int", {"rgba": "0.72 0.69 0.63 1", "roughness": "0.85"}),
            ("mat_deck", {"rgba": "0.42 0.44 0.47 1", "roughness": "0.7"}),
            ("mat_stair", {"rgba": "0.48 0.50 0.53 1", "roughness": "0.75"}),
            ("mat_ramp", {"rgba": "0.45 0.47 0.42 1", "roughness": "0.8"}),
            ("mat_wood", {"rgba": "0.60 0.44 0.26 1", "roughness": "0.85"}),
            ("mat_crate", {"rgba": "0.55 0.39 0.22 1", "roughness": "0.85"}),
            ("mat_steel", {"rgba": "0.24 0.27 0.30 1", "metallic": "0.4", "roughness": "0.5"}),
            ("mat_fence_post", {"rgba": "0.22 0.24 0.26 1", "metallic": "0.3", "roughness": "0.5"}),
            ("mat_fence_slat", {"rgba": "0.34 0.37 0.40 1", "roughness": "0.6"}),
            ("mat_window_frame", {"rgba": "0.20 0.22 0.25 1", "roughness": "0.5"}),
            ("mat_barrier", {"rgba": "0.66 0.66 0.64 1", "roughness": "0.9"}),
            ("mat_hazard", {"rgba": "0.88 0.70 0.12 1", "roughness": "0.6"}),
            ("mat_bunker_red", {"rgba": "0.78 0.20 0.18 1", "roughness": "0.45"}),
            ("mat_bunker_blue", {"rgba": "0.18 0.38 0.78 1", "roughness": "0.45"}),
            ("mat_bunker_dark", {"rgba": "0.22 0.24 0.28 1", "roughness": "0.5"}),
            ("mat_barrel_orange", {"rgba": "0.85 0.42 0.10 1", "roughness": "0.55"}),
            ("mat_barrel_olive", {"rgba": "0.30 0.38 0.24 1", "roughness": "0.65"}),
            ("mat_sandbag", {"rgba": "0.65 0.58 0.43 1", "roughness": "0.95"}),
        ]
        for name, attrs in materials:
            ET.SubElement(self.asset, "material", name=name, **attrs)

    def add_lighting(self, extent: float) -> None:
        ET.SubElement(self.root, "statistic", center="0 0 1.2", extent=f"{extent:.1f}")
        ET.SubElement(
            self.worldbody,
            "light",
            name="sun_key",
            pos="18 -14 28",
            dir="-0.45 0.35 -0.82",
            directional="true",
            diffuse="0.85 0.82 0.76",
            specular="0.25 0.25 0.25",
            castshadow="true",
        )
        ET.SubElement(
            self.worldbody,
            "light",
            name="sky_fill",
            pos="-16 16 20",
            dir="0.4 -0.4 -0.8",
            directional="true",
            diffuse="0.30 0.34 0.42",
            specular="0.05 0.05 0.05",
            castshadow="false",
        )

    def add_box(
        self,
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        material: str,
        euler: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
        friction: str | None = None,
    ) -> ET.Element:
        attrs = {
            "name": name,
            "type": "box",
            "pos": _fmt(pos),
            "size": _fmt(size),
            "material": material,
        }
        if quat is not None:
            attrs["quat"] = _fmt(quat)
        elif euler is not None:
            attrs["euler"] = _fmt(euler)
        if friction is not None:
            attrs["friction"] = friction
        return ET.SubElement(self.worldbody, "geom", **attrs)

    def add_cylinder(
        self,
        name: str,
        pos: tuple[float, float, float],
        radius: float,
        half_height: float,
        material: str,
        euler: tuple[float, float, float] | None = None,
    ) -> ET.Element:
        attrs = {
            "name": name,
            "type": "cylinder",
            "pos": _fmt(pos),
            "size": _fmt((radius, half_height)),
            "material": material,
        }
        if euler is not None:
            attrs["euler"] = _fmt(euler)
        return ET.SubElement(self.worldbody, "geom", **attrs)

    def add_site(
        self,
        name: str,
        pos: tuple[float, float, float],
        rgba: tuple[float, float, float, float],
        size: float = 0.25,
        site_type: str = "cylinder",
    ) -> ET.Element:
        size_str = _fmt((size, 0.02)) if site_type == "cylinder" else _fmt((size,))
        return ET.SubElement(
            self.worldbody,
            "site",
            name=name,
            type=site_type,
            pos=_fmt(pos),
            size=size_str,
            rgba=_fmt(rgba),
        )

    # ------------------------------------------------------------------
    # Architectural primitives (walls, windows, doorways, fences, cover)
    # ------------------------------------------------------------------

    def add_wall_segment(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        z0: float = 0.0,
        height: float = 2.4,
        thickness: float = 0.22,
        material: str = "mat_wall_ext",
        prefix: str = "wall",
        openings: list[dict] | None = None,
    ) -> None:
        """Build a wall between p0 and p1 with optional doorways and shoot-through windows.

        Each opening dict has:
          - center_frac (0..1) or center_dist (meters from p0)
          - width (meters)
          - z_bottom (0.0 for doorway, ~0.9 for window)
          - z_top (~2.1 for doorway, ~1.85 for window)
          - kind: "window" | "door"
        """
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1e-4:
            return
        ux, uy = dx / length, dy / length
        yaw = math.atan2(dy, dx)

        parsed_openings = []
        for op in openings or []:
            c = op["center_dist"] if "center_dist" in op else op["center_frac"] * length
            w = op["width"]
            s0 = max(0.2, c - w / 2.0)
            s1 = min(length - 0.2, c + w / 2.0)
            if s1 - s0 > 0.25:
                parsed_openings.append(
                    {
                        "s0": s0,
                        "s1": s1,
                        "zb": max(0.0, op.get("z_bottom", 0.0)),
                        "zt": min(height, op.get("z_top", height)),
                        "kind": op.get("kind", "window"),
                        "hinged": bool(op.get("hinged", False)),
                    }
                )
        parsed_openings.sort(key=lambda o: o["s0"])

        def _place_piece(s_start: float, s_end: float, z_bot: float, z_top: float, mat: str, tag: str) -> None:
            seg_len = s_end - s_start
            seg_h = z_top - z_bot
            if seg_len <= 0.02 or seg_h <= 0.02:
                return
            sm = 0.5 * (s_start + s_end)
            cx = p0[0] + ux * sm
            cy = p0[1] + uy * sm
            cz = z0 + 0.5 * (z_bot + z_top)
            self.add_box(
                self._next_id(tag),
                (cx, cy, cz),
                (seg_len / 2.0, thickness / 2.0, seg_h / 2.0),
                mat,
                euler=(0.0, 0.0, yaw),
            )

        cursor = 0.0
        for op in parsed_openings:
            # Solid wall pillar before opening
            if op["s0"] > cursor:
                _place_piece(cursor, op["s0"], 0.0, height, material, prefix)

            # Sill below opening (for windows)
            if op["zb"] > 0.02:
                _place_piece(op["s0"], op["s1"], 0.0, op["zb"], material, f"{prefix}_sill")
                # Window sill trim ledge
                sm = 0.5 * (op["s0"] + op["s1"])
                self.add_box(
                    self._next_id("window_sill_trim"),
                    (p0[0] + ux * sm, p0[1] + uy * sm, z0 + op["zb"] + 0.025),
                    ((op["s1"] - op["s0"]) / 2.0 + 0.03, thickness / 2.0 + 0.04, 0.025),
                    "mat_window_frame",
                    euler=(0.0, 0.0, yaw),
                )

            # Lintel above opening
            if op["zt"] < height - 0.02:
                _place_piece(op["s0"], op["s1"], op["zt"], height, material, f"{prefix}_lintel")

            # Side jamb trim for windows & doors + optional physical hinged door!
            if op["kind"] == "window":
                for s_edge in (op["s0"], op["s1"]):
                    cx = p0[0] + ux * s_edge
                    cy = p0[1] + uy * s_edge
                    self.add_box(
                        self._next_id("window_jamb"),
                        (cx, cy, z0 + 0.5 * (op["zb"] + op["zt"])),
                        (0.03, thickness / 2.0 + 0.025, 0.5 * (op["zt"] - op["zb"])),
                        "mat_window_frame",
                        euler=(0.0, 0.0, yaw),
                    )
            elif op["kind"] == "door" and op.get("hinged", False):
                door_w = max(0.75, (op["s1"] - op["s0"]) - 0.08)
                door_h = max(1.75, (op["zt"] - op["zb"]) - 0.06)
                hx_p = p0[0] + ux * (op["s0"] + 0.04)
                hy_p = p0[1] + uy * (op["s0"] + 0.04)
                self.add_hinged_door(
                    hinge_pos=(hx_p, hy_p, z0 + op["zb"]),
                    yaw=yaw,
                    width=door_w,
                    height=door_h,
                    prefix=f"{prefix}_door",
                )
            cursor = op["s1"]

        # Final solid wall piece
        if cursor < length:
            _place_piece(cursor, length, 0.0, height, material, prefix)

    def add_hinged_door(
        self,
        hinge_pos: tuple[float, float, float],
        yaw: float,
        width: float = 1.40,
        height: float = 2.02,
        prefix: str = "door",
        exact_name: str | None = None,
    ) -> str:
        """Add a physical hinged door with collidable handles/pushplate & tuned dynamics."""
        door_tag = exact_name if exact_name else self._next_id(prefix)
        body = ET.SubElement(
            self.worldbody,
            "body",
            name=door_tag,
            pos=_fmt(hinge_pos),
            euler=_fmt((0.0, 0.0, yaw)),
        )
        ET.SubElement(
            body,
            "joint",
            name=f"{door_tag}_hinge",
            type="hinge",
            pos="0 0 0",
            axis="0 0 1",
            limited="true",
            range="-2.15 2.15",
            damping="0.45",
            frictionloss="0.08",
            armature="0.04",
        )
        # Main wooden tactical door panel (4 cm bottom clearance so it swings freely without scraping)
        panel_hz = max(0.50, (height - 0.02) * 0.5)
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_panel",
            type="box",
            pos=_fmt((width * 0.5, 0.0, 0.04 + panel_hz)),
            size=_fmt((width * 0.5 - 0.01, 0.026, panel_hz)),
            mass="2.5",
            material="mat_wood",
            contype="1",
            conaffinity="1",
        )
        # Collidable steel kickplate + mid-height pushplate + double-sided lever handles
        hx = width - 0.16
        hz = 0.96
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_kickplate",
            type="box",
            pos=_fmt((width * 0.5, 0.0, 0.18)),
            size=_fmt((width * 0.46, 0.030, 0.10)),
            mass="0.12",
            material="mat_steel",
            contype="1",
            conaffinity="1",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_pushplate",
            type="box",
            pos=_fmt((width * 0.68, 0.0, 1.00)),
            size=_fmt((width * 0.24, 0.032, 0.18)),
            mass="0.12",
            material="mat_steel",
            contype="1",
            conaffinity="1",
        )
        for side_tag, sy in (("pos", 0.075), ("neg", -0.075)):
            ET.SubElement(
                body,
                "geom",
                name=f"{door_tag}_handle_{side_tag}",
                type="box",
                pos=_fmt((hx, sy, hz)),
                size="0.075 0.018 0.018",
                mass="0.06",
                material="mat_hazard",
                contype="1",
                conaffinity="1",
            )
            ET.SubElement(
                body,
                "site",
                name=f"door_handle_{door_tag}_{side_tag}",
                pos=_fmt((hx, sy * 1.15, hz)),
                size="0.03",
                rgba="0.95 0.78 0.15 0.55",
            )
        return door_tag

    def add_kick_door(
        self,
        hinge_pos: tuple[float, float, float],
        yaw: float,
        width: float = 1.44,
        height: float = 2.04,
        prefix: str = "door_kick",
        exact_name: str | None = None,
    ) -> str:
        """Add a physical foot-kicked breaching door with pure-contact spring bevel-detent latch.

        Uses ONLY MuJoCo joint/contact physics (zero qfrc_applied, zero xfrc_applied):
        light nudges (< ~15 N) are held closed by the bevel ball-detent latch near q = 0,
        while a genuine foot kick against the collidable kickplate (F_peak >= 30 N)
        compresses the spring latch bolt past the jamb catch and swings the door open.
        """
        door_tag = exact_name if exact_name else self._next_id(prefix)
        ux, uy = math.cos(yaw), math.sin(yaw)
        nx, ny = -uy, ux

        def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (
                hinge_pos[0] + ux * lx + nx * ly,
                hinge_pos[1] + uy * lx + ny * ly,
                hinge_pos[2] + lz,
            )

        # Static jamb doorstop (-Y_local) & bevel catch (+Y_local) in worldbody
        stop_pos = _to_world(width - 0.04, -0.062, 1.00)
        self.add_box(
            f"{door_tag}_stop",
            stop_pos,
            (0.06, 0.022, 0.15),
            "mat_steel",
            euler=(0.0, 0.0, yaw),
        )
        c_p0 = _to_world(width + 0.022, 0.038, 0.94)
        c_p1 = _to_world(width + 0.022, 0.038, 1.06)
        ET.SubElement(
            self.worldbody,
            "geom",
            name=f"{door_tag}_latch_catch",
            type="capsule",
            fromto=_fmt((*c_p0, *c_p1)),
            size="0.018",
            material="mat_bunker_red",
            friction="0.30 0.005 0.0001",
            contype="1",
            conaffinity="1",
        )

        body = ET.SubElement(
            self.worldbody,
            "body",
            name=door_tag,
            pos=_fmt(hinge_pos),
            euler=_fmt((0.0, 0.0, yaw)),
        )
        ET.SubElement(
            body,
            "joint",
            name=f"{door_tag}_hinge",
            type="hinge",
            pos="0 0 0",
            axis="0 0 1",
            limited="true",
            range="-0.04 2.15",
            damping="0.16",
            frictionloss="0.04",
            armature="0.03",
        )
        # Main tactical breach door panel (5 cm hinge-side clearance so door swings cleanly past jamb)
        panel_hx = max(0.35, (width - 0.06) * 0.5)
        panel_hz = max(0.50, (height - 0.02) * 0.5)
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_panel",
            type="box",
            pos=_fmt((0.05 + panel_hx, 0.0, 0.04 + panel_hz)),
            size=_fmt((panel_hx, 0.026, panel_hz)),
            mass="2.2",
            material="mat_bunker_dark",
            contype="1",
            conaffinity="1",
        )
        # High-visibility collidable steel/hazard kickplate spanning z in [0.11, 0.45] m
        kp_hx = max(0.30, (width - 0.14) * 0.5)
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_kickplate",
            type="box",
            pos=_fmt((0.09 + kp_hx, 0.0, 0.28)),
            size=_fmt((kp_hx, 0.032, 0.17)),
            mass="0.25",
            material="mat_hazard",
            contype="1",
            conaffinity="1",
        )
        # Red breach target stripe across upper door panel (visual cue only)
        ET.SubElement(
            body,
            "geom",
            name=f"{door_tag}_breach_stripe",
            type="box",
            pos=_fmt((0.09 + kp_hx, 0.0, 1.32)),
            size=_fmt((kp_hx * 0.85, 0.029, 0.08)),
            mass="0.02",
            material="mat_bunker_red",
            contype="0",
            conaffinity="0",
        )
        # Spring-loaded bevel/ball-detent latch bolt retracting along local -X
        latch_body = ET.SubElement(
            body,
            "body",
            name=f"{door_tag}_latch",
            pos=_fmt((width, 0.0, 1.00)),
        )
        ET.SubElement(
            latch_body,
            "joint",
            name=f"{door_tag}_latch_slide",
            type="slide",
            axis="-1 0 0",
            limited="true",
            range="0 0.035",
            stiffness="2600",
            damping="12",
            springref="0",
        )
        ET.SubElement(
            latch_body,
            "geom",
            name=f"{door_tag}_latch_bolt",
            type="sphere",
            pos="0 0 0",
            size="0.018",
            mass="0.05",
            material="mat_hazard",
            friction="0.30 0.005 0.0001",
            contype="1",
            conaffinity="1",
        )
        # Kick target zone site (deliberately NOT named door_handle_* so OffhandManipulator won't hand-grab it)
        ET.SubElement(
            body,
            "site",
            name=f"kick_zone_{door_tag}",
            pos=_fmt((width * 0.58, -0.04, 0.28)),
            size="0.06",
            rgba="0.95 0.25 0.15 0.70",
        )
        return door_tag

    def add_jump_hurdle(
        self,
        center_xy: tuple[float, float],
        z0: float = 0.0,
        yaw: float = 0.0,
        width: float = 2.4,
        height: float = 0.44,
        prefix: str = "hurdle",
    ) -> None:
        """Add an athletic tactical hurdle barrier (~0.44 m on Unitree G1) with high-vis top rail."""
        cx, cy = center_xy
        top_h = 0.05
        base_h = max(0.08, height - top_h)
        # Concrete jersey-style hurdle base + high-vis yellow top rail
        self.add_box(
            self._next_id(f"{prefix}_base"),
            (cx, cy, z0 + base_h * 0.5),
            (0.11, width * 0.5, base_h * 0.5),
            "mat_barrier",
            euler=(0.0, 0.0, yaw),
        )
        self.add_box(
            self._next_id(f"{prefix}_top"),
            (cx, cy, z0 + base_h + top_h * 0.5),
            (0.11, width * 0.5, top_h * 0.5),
            "mat_hazard",
            euler=(0.0, 0.0, yaw),
        )

    def add_climb_crate_stack(
        self,
        center_xy: tuple[float, float],
        z0: float = 0.0,
        yaw: float = 0.0,
        step_h: float = 0.40,
        prefix: str = "climb_crate",
    ) -> None:
        """Add a 2-tier climbable tactical crate stack (Tier 1 = step_h, Tier 2 = 2*step_h sniper perch!)."""
        cx, cy = center_xy
        ux, uy = math.cos(yaw), math.sin(yaw)
        # Tier 1 front step-up crate (depth 1.40 m, width 2.40 m, height = step_h)
        t1_cx, t1_cy = cx - ux * 0.70, cy - uy * 0.70
        self.add_box(
            self._next_id(f"{prefix}_tier1"),
            (t1_cx, t1_cy, z0 + step_h * 0.5),
            (0.70, 1.20, step_h * 0.5),
            "mat_crate",
            euler=(0.0, 0.0, yaw),
            friction="1.05 0.005 0.0001",
        )
        # Tier 2 elevated sniper crate (depth 1.40 m, width 2.40 m, height = 2*step_h)
        t2_cx, t2_cy = cx + ux * 0.70, cy + uy * 0.70
        self.add_box(
            self._next_id(f"{prefix}_tier2"),
            (t2_cx, t2_cy, z0 + step_h),
            (0.70, 1.20, step_h),
            "mat_barrel_olive",
            euler=(0.0, 0.0, yaw),
            friction="1.05 0.005 0.0001",
        )

    def add_movable_crate(
        self,
        center_xy: tuple[float, float],
        z0: float = 0.0,
        size: tuple[float, float, float] = (0.38, 0.52, 0.42),
        mass: float = 6.5,
        prefix: str = "movable_crate",
        exact_name: str | None = None,
        damping: float = 10.0,
        friction: str = "0.16 0.005 0.0001",
    ) -> str:
        """Add a physical 2D-sliding tactical cover crate that G1 can push with BOTH hands (rifle slung!)."""
        cx, cy = center_xy
        hx, hy, hz = size
        tag = exact_name if exact_name else self._next_id(prefix)
        body = ET.SubElement(
            self.worldbody,
            "body",
            name=tag,
            pos=_fmt((cx, cy, z0 + hz)),
        )
        ET.SubElement(
            body,
            "inertial",
            pos="0 0 0",
            mass=f"{mass:.2f}",
            diaginertia=f"{mass * 0.14:.4f} {mass * 0.14:.4f} {mass * 0.14:.4f}",
        )
        ET.SubElement(
            body,
            "joint",
            name=f"{tag}_slide_x",
            type="slide",
            axis="1 0 0",
            limited="true",
            range="-3.5 3.5",
            damping=f"{damping:.2f}",
        )
        ET.SubElement(
            body,
            "joint",
            name=f"{tag}_slide_y",
            type="slide",
            axis="0 1 0",
            limited="true",
            range="-3.5 3.5",
            damping=f"{damping:.2f}",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{tag}_box",
            type="box",
            pos="0 0 0",
            size=_fmt((hx, hy, hz)),
            material="mat_barrel_orange",
            friction=friction,
        )
        # Visual dark grip stripe around mid-height indicating pushable cover
        ET.SubElement(
            body,
            "geom",
            name=f"{tag}_trim",
            type="box",
            pos="0 0 0.06",
            size=_fmt((hx + 0.008, hy + 0.008, 0.05)),
            material="mat_bunker_dark",
            contype="0",
            conaffinity="0",
        )
        return tag

    def add_fence(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        z0: float = 0.0,
        height: float = 1.9,
        post_spacing: float = 2.2,
        slat_spacing: float = 0.32,
        prefix: str = "fence",
    ) -> None:
        """Build a see-through slatted / chainlink-style tactical fence with posts & rails."""
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 0.2:
            return
        ux, uy = dx / length, dy / length
        yaw = math.atan2(dy, dx)

        # Posts
        n_posts = max(2, int(round(length / post_spacing)) + 1)
        for i in range(n_posts):
            s = length * i / (n_posts - 1)
            self.add_box(
                self._next_id(f"{prefix}_post"),
                (p0[0] + ux * s, p0[1] + uy * s, z0 + height / 2.0),
                (0.055, 0.055, height / 2.0),
                "mat_fence_post",
                euler=(0.0, 0.0, yaw),
            )

        # Horizontal rails (bottom, middle, top)
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        for frac in (0.12, 0.52, 0.94):
            self.add_box(
                self._next_id(f"{prefix}_rail"),
                (mx, my, z0 + height * frac),
                (length / 2.0, 0.03, 0.035),
                "mat_fence_post",
                euler=(0.0, 0.0, yaw),
            )

        # Vertical see-through pickets/slats
        n_slats = max(2, int(length / slat_spacing))
        for i in range(1, n_slats):
            s = length * i / n_slats
            self.add_box(
                self._next_id(f"{prefix}_slat"),
                (p0[0] + ux * s, p0[1] + uy * s, z0 + height * 0.52),
                (0.018, 0.018, height * 0.44),
                "mat_fence_slat",
                euler=(0.0, 0.0, yaw),
            )

    def add_guardrail(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        z0: float,
        height: float = 1.0,
        prefix: str = "rail",
    ) -> None:
        """Waist-high safety/peeking railing for upper decks and catwalks."""
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 0.2:
            return
        ux, uy = dx / length, dy / length
        yaw = math.atan2(dy, dx)

        n_posts = max(2, int(round(length / 1.8)) + 1)
        for i in range(n_posts):
            s = length * i / (n_posts - 1)
            self.add_box(
                self._next_id(f"{prefix}_post"),
                (p0[0] + ux * s, p0[1] + uy * s, z0 + height / 2.0),
                (0.035, 0.035, height / 2.0),
                "mat_steel",
                euler=(0.0, 0.0, yaw),
            )
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        for z_off in (0.12, 0.52, height - 0.03):
            self.add_box(
                self._next_id(f"{prefix}_bar"),
                (mx, my, z0 + z_off),
                (length / 2.0, 0.025, 0.025),
                "mat_hazard" if z_off > height - 0.1 else "mat_steel",
                euler=(0.0, 0.0, yaw),
            )

    def add_stairs(
        self,
        start_xy: tuple[float, float],
        direction: tuple[float, float],
        z_bottom: float,
        z_top: float,
        width: float = 1.8,
        step_rise: float = 0.15,
        step_tread: float = 0.32,
        prefix: str = "stair",
    ) -> tuple[float, float]:
        """Build humanoid-traversable stairs from z_bottom to z_top with side rails.

        Returns the (x, y) coordinates at the top landing edge.
        """
        dlen = math.hypot(direction[0], direction[1])
        ux, uy = direction[0] / dlen, direction[1] / dlen
        px, py = -uy, ux  # perpendicular left vector
        yaw = math.atan2(uy, ux)

        total_rise = z_top - z_bottom
        n_steps = max(2, int(round(total_rise / step_rise)))
        actual_rise = total_rise / n_steps
        total_run = n_steps * step_tread

        for i in range(n_steps):
            step_top = z_bottom + (i + 1) * actual_rise
            # Solid step column down to z_bottom so humanoid feet cannot snag underneath
            step_h = step_top - z_bottom
            s_center = (i + 0.5) * step_tread
            cx = start_xy[0] + ux * s_center
            cy = start_xy[1] + uy * s_center
            self.add_box(
                self._next_id(f"{prefix}_step"),
                (cx, cy, z_bottom + step_h / 2.0),
                (step_tread / 2.0 + 0.005, width / 2.0, step_h / 2.0),
                "mat_stair",
                euler=(0.0, 0.0, yaw),
                friction="1.0 0.005 0.0001",
            )

        # Angled side handrails (use world-yaw then local-pitch quaternion so any heading works)
        slope_angle = math.atan2(total_rise, total_run)
        slope_quat = _yaw_pitch_quat(yaw, slope_angle)
        rail_len = math.hypot(total_run, total_rise)
        mid_s = total_run / 2.0
        mid_z = z_bottom + total_rise / 2.0 + 0.85
        for side in (-1.0, 1.0):
            lat = side * (width / 2.0 + 0.04)
            rx = start_xy[0] + ux * mid_s + px * lat
            ry = start_xy[1] + uy * mid_s + py * lat
            self.add_box(
                self._next_id(f"{prefix}_handrail"),
                (rx, ry, mid_z),
                (rail_len / 2.0, 0.03, 0.03),
                "mat_hazard",
                quat=slope_quat,
            )
            # Support posts at bottom, middle, top
            for frac in (0.05, 0.5, 0.95):
                ps = total_run * frac
                pz_base = z_bottom + total_rise * frac
                self.add_box(
                    self._next_id(f"{prefix}_railpost"),
                    (start_xy[0] + ux * ps + px * lat, start_xy[1] + uy * ps + py * lat, pz_base + 0.425),
                    (0.03, 0.03, 0.425),
                    "mat_steel",
                    euler=(0.0, 0.0, yaw),
                )

        return (start_xy[0] + ux * total_run, start_xy[1] + uy * total_run)

    def add_ramp(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        z_bottom: float,
        z_top: float,
        width: float = 1.8,
        thickness: float = 0.16,
        prefix: str = "ramp",
        with_curbs: bool = True,
    ) -> None:
        """Build a smooth walkable incline ramp with flush top surface & optional safety curbs."""
        dx = end_xy[0] - start_xy[0]
        dy = end_xy[1] - start_xy[1]
        run = math.hypot(dx, dy)
        rise = z_top - z_bottom
        ux, uy = dx / run, dy / run
        px, py = -uy, ux
        yaw = math.atan2(dy, dx)
        pitch = math.atan2(rise, run)
        slope_quat = _yaw_pitch_quat(yaw, pitch)
        slope_len = math.hypot(run, rise)

        # Shift slab center downward along its surface normal (-sin(pitch)*u, cos(pitch))
        # so the top plane connects (start_xy, z_bottom) -> (end_xy, z_top) flush.
        mid_x = 0.5 * (start_xy[0] + end_xy[0]) + ux * math.sin(pitch) * (thickness / 2.0)
        mid_y = 0.5 * (start_xy[1] + end_xy[1]) + uy * math.sin(pitch) * (thickness / 2.0)
        mid_z = 0.5 * (z_bottom + z_top) - math.cos(pitch) * (thickness / 2.0)

        self.add_box(
            self._next_id(f"{prefix}_deck"),
            (mid_x, mid_y, mid_z),
            (slope_len / 2.0, width / 2.0, thickness / 2.0),
            "mat_ramp",
            quat=slope_quat,
            friction="1.0 0.005 0.0001",
        )

        # Support piers under elevated half of ramp
        for frac in (0.45, 0.85):
            px_s = start_xy[0] + dx * frac
            py_s = start_xy[1] + dy * frac
            col_h = z_bottom + rise * frac - thickness
            if col_h > 0.2:
                for side in (-1.0, 1.0):
                    lat = side * (width / 2.0 - 0.12)
                    self.add_box(
                        self._next_id(f"{prefix}_pier"),
                        (px_s + px * lat, py_s + py * lat, z_bottom + col_h / 2.0),
                        (0.10, 0.10, col_h / 2.0),
                        "mat_steel",
                        euler=(0.0, 0.0, yaw),
                    )

        if with_curbs:
            curb_h = 0.12
            for side in (-1.0, 1.0):
                lat = side * (width / 2.0 + 0.04)
                cx = 0.5 * (start_xy[0] + end_xy[0]) + px * lat - ux * math.sin(pitch) * (curb_h / 2.0)
                cy = 0.5 * (start_xy[1] + end_xy[1]) + py * lat - uy * math.sin(pitch) * (curb_h / 2.0)
                cz = 0.5 * (z_bottom + z_top) + math.cos(pitch) * (curb_h / 2.0)
                self.add_box(
                    self._next_id(f"{prefix}_curb"),
                    (cx, cy, cz),
                    (slope_len / 2.0, 0.04, curb_h / 2.0),
                    "mat_hazard",
                    quat=slope_quat,
                )

    def add_cover_obstacle(
        self,
        kind: str,
        pos_xy: tuple[float, float],
        z0: float = 0.0,
        yaw: float = 0.0,
        team_hint: str = "neutral",
    ) -> None:
        """Place a paintball cover obstacle scaled for humanoid crouch/stand peeking."""
        x, y = pos_xy
        bunker_mat = {
            "red": "mat_bunker_red",
            "blue": "mat_bunker_blue",
            "neutral": "mat_bunker_dark",
        }.get(team_hint, "mat_bunker_dark")

        if kind == "crate_stack":
            self.add_box(self._next_id("cover_crate"), (x, y, z0 + 0.45), (0.48, 0.48, 0.45), "mat_crate", euler=(0, 0, yaw))
            # Offset smaller crate on top for peeking notch
            ox = 0.25 * math.cos(yaw)
            oy = 0.25 * math.sin(yaw)
            self.add_box(
                self._next_id("cover_crate_top"),
                (x + ox, y + oy, z0 + 1.22),
                (0.34, 0.34, 0.32),
                "mat_wood",
                euler=(0, 0, yaw + 0.2),
            )
        elif kind == "barrel_cluster":
            offsets = [(0.0, 0.0), (0.64, 0.14), (0.28, -0.58)]
            mats = ["mat_barrel_orange", "mat_barrel_olive", "mat_steel"]
            for (dx, dy), mat in zip(offsets, mats):
                rx = dx * math.cos(yaw) - dy * math.sin(yaw)
                ry = dx * math.sin(yaw) + dy * math.cos(yaw)
                self.add_cylinder(self._next_id("cover_barrel"), (x + rx, y + ry, z0 + 0.46), 0.29, 0.46, mat)
        elif kind == "jersey_barrier":
            # Two-tier concrete jersey barrier (wide base + narrower chest-high top)
            self.add_box(self._next_id("cover_barrier_base"), (x, y, z0 + 0.22), (1.25, 0.32, 0.22), "mat_barrier", euler=(0, 0, yaw))
            self.add_box(self._next_id("cover_barrier_top"), (x, y, z0 + 0.68), (1.22, 0.17, 0.24), "mat_barrier", euler=(0, 0, yaw))
        elif kind == "bunker_can":
            # Tall speedball standing cylinder bunker
            self.add_cylinder(self._next_id("cover_can"), (x, y, z0 + 0.95), 0.58, 0.95, bunker_mat)
        elif kind == "bunker_snake":
            # Long low crouch/crawl speedball snake beam
            self.add_box(self._next_id("cover_snake"), (x, y, z0 + 0.40), (1.65, 0.42, 0.40), bunker_mat, euler=(0, 0, yaw))
        elif kind == "bunker_temple":
            # Full-height wide tactical speedball temple block
            self.add_box(self._next_id("cover_temple"), (x, y, z0 + 0.95), (0.85, 0.65, 0.95), bunker_mat, euler=(0, 0, yaw))
        elif kind == "l_wall":
            # L-shaped plywood barricade with low peek wing
            c, s = math.cos(yaw), math.sin(yaw)
            self.add_box(self._next_id("cover_lwall_main"), (x, y, z0 + 0.95), (1.15, 0.10, 0.95), "mat_wood", euler=(0, 0, yaw))
            wx = x + c * 1.05 - s * 0.65
            wy = y + s * 1.05 + c * 0.65
            self.add_box(self._next_id("cover_lwall_wing"), (wx, wy, z0 + 0.58), (0.10, 0.70, 0.58), "mat_wood", euler=(0, 0, yaw))
        elif kind == "sandbag_wall":
            self.add_box(self._next_id("cover_sandbag_low"), (x, y, z0 + 0.30), (1.35, 0.35, 0.30), "mat_sandbag", euler=(0, 0, yaw))
            self.add_box(self._next_id("cover_sandbag_mid"), (x, y, z0 + 0.75), (1.15, 0.25, 0.20), "mat_sandbag", euler=(0, 0, yaw))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _indent_xml(self.root)
        tree = ET.ElementTree(self.root)
        header = (
            f'<?xml version="1.0" encoding="utf-8"?>\n'
            f'<!-- Procedurally generated by sim/mjcf/generate_scenes.py (seed={self.seed}) -->\n'
        )
        xml_body = ET.tostring(self.root, encoding="unicode")
        path.write_text(header + xml_body + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Scene 1: Flat Single-Level Paintball Arena (NO stairs, NO inclines)
# ---------------------------------------------------------------------------


@dataclass
class FlatArenaConfig:
    half_x: float = 16.0
    half_y: float = 11.0
    wall_height: float = 2.45
    symmetric: bool = True
    n_random_cover_pairs: int = 8


def generate_flat_arena(out_path: Path, seed: int = 42, cfg: FlatArenaConfig | None = None) -> None:
    cfg = cfg or FlatArenaConfig()
    b = ArenaBuilder("paintball_flat_arena", seed=seed)
    b.add_lighting(extent=max(cfg.half_x, cfg.half_y) * 1.4)

    hx, hy = cfg.half_x, cfg.half_y

    # Strictly flat level-0 ground plane (turf field)
    ET.SubElement(
        b.worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 0",
        size=f"{hx + 4:.1f} {hy + 4:.1f} 0.05",
        material="mat_turf",
        friction="0.9 0.005 0.0001",
    )

    # Perimeter: low concrete base + tall see-through safety fence around the whole arena
    perimeter = [
        ((-hx, -hy), (hx, -hy)),
        ((hx, -hy), (hx, hy)),
        ((hx, hy), (-hx, hy)),
        ((-hx, hy), (-hx, -hy)),
    ]
    for p0, p1 in perimeter:
        b.add_wall_segment(p0, p1, z0=0.0, height=0.55, thickness=0.25, material="mat_barrier", prefix="perim_base")
        b.add_fence(p0, p1, z0=0.55, height=2.15, post_spacing=2.5, slat_spacing=0.36, prefix="perim_fence")

    # Team spawn base walls (Red on -X, Blue on +X) with breach doorways & peeking windows
    for side, team, mat in [(-1.0, "red", "mat_bunker_red"), (1.0, "blue", "mat_bunker_blue")]:
        x_base = side * (hx - 3.6)
        # Forward spawn bunker wall with central doorway and two side peeking windows
        b.add_wall_segment(
            (x_base, -4.2),
            (x_base, 4.2),
            z0=0.0,
            height=cfg.wall_height,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=f"spawn_{team}_wall",
            openings=[
                {"center_frac": 0.22, "width": 1.35, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
                {"center_frac": 0.50, "width": 1.65, "z_bottom": 0.0, "z_top": 2.15, "kind": "door"},
                {"center_frac": 0.78, "width": 1.35, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
            ],
        )
        # Team color header beam above spawn wall
        b.add_box(
            b._next_id(f"banner_{team}"),
            (x_base, 0.0, cfg.wall_height + 0.14),
            (0.14, 4.2, 0.14),
            mat,
        )
        # Spawn sites behind base wall (4 humanoid spawn pads per team)
        rgba = (0.9, 0.2, 0.2, 0.6) if team == "red" else (0.2, 0.45, 0.95, 0.6)
        for idx, sy in enumerate((-3.0, -1.0, 1.0, 3.0)):
            b.add_site(f"spawn_{team}_{idx}", (side * (hx - 1.6), sy, 0.02), rgba, size=0.35)
        b.add_site(f"flag_{team}", (side * (hx - 2.4), 0.0, 0.05), rgba, size=0.45)

    # Center objective site
    b.add_site("flag_center", (0.0, 0.0, 0.05), (0.95, 0.85, 0.15, 0.75), size=0.50)

    # Central CQB Killhouse (single-level walled structure with doorways + windows on all 4 sides)
    kh_x, kh_y = 3.6, 3.2
    # Concrete floor pad (ultra-thin 1cm slab with bevel-free flat surface at z=0.005)
    b.add_box("killhouse_floor_pad", (0.0, 0.0, 0.004), (kh_x, kh_y, 0.004), "mat_concrete")
    # West & East walls: wide breach doorway + shoot-through window
    for sx, tag in [(-kh_x, "kh_west"), (kh_x, "kh_east")]:
        b.add_wall_segment(
            (sx, -kh_y),
            (sx, kh_y),
            z0=0.0,
            height=cfg.wall_height,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=tag,
            openings=[
                {"center_frac": 0.28, "width": 1.35, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
                {"center_frac": 0.72, "width": 1.55, "z_bottom": 0.0, "z_top": 2.15, "kind": "door", "hinged": True},
            ],
        )
    # North & South walls: two windows + central doorway
    for sy, tag in [(-kh_y, "kh_south"), (kh_y, "kh_north")]:
        b.add_wall_segment(
            (-kh_x, sy),
            (kh_x, sy),
            z0=0.0,
            height=cfg.wall_height,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=tag,
            openings=[
                {"center_frac": 0.22, "width": 1.25, "z_bottom": 0.92, "z_top": 1.85, "kind": "window"},
                {"center_frac": 0.50, "width": 1.50, "z_bottom": 0.0, "z_top": 2.15, "kind": "door"},
                {"center_frac": 0.78, "width": 1.25, "z_bottom": 0.92, "z_top": 1.85, "kind": "window"},
            ],
        )
    # Interior CQB diagonal partition walls (low & mid cover inside killhouse)
    b.add_box(b._next_id("kh_int_wall"), (-1.4, -0.7, 0.65), (0.95, 0.11, 0.65), "mat_wall_int", euler=(0, 0, 0.45))
    b.add_box(b._next_id("kh_int_wall"), (1.4, 0.7, 0.65), (0.95, 0.11, 0.65), "mat_wall_int", euler=(0, 0, 0.45))

    # Pure-RL athletic hurdles (46 cm) + 2-tier climbable crate perches (42/84 cm) + 2-handed pushable cover crates
    b.add_jump_hurdle((-9.2, -2.5), z0=0.0, yaw=0.0, width=2.4, height=0.46, prefix="lane_hurdle_w")
    b.add_jump_hurdle((9.2, 2.5), z0=0.0, yaw=0.0, width=2.4, height=0.46, prefix="lane_hurdle_e")
    b.add_climb_crate_stack((-8.8, 3.2), z0=0.0, yaw=0.0, step_h=0.40, prefix="climb_crate_w")
    b.add_climb_crate_stack((8.8, -3.2), z0=0.0, yaw=math.pi, step_h=0.40, prefix="climb_crate_e")
    b.add_movable_crate((-10.0, 0.0), z0=0.0, prefix="movable_crate_w")
    b.add_movable_crate((10.0, 0.0), z0=0.0, prefix="movable_crate_e")

    # Mid-field flank shoot-walls with windows + tactical see-through divider fences
    for side in (-1.0, 1.0):
        # North flank windowed bunker wall
        b.add_wall_segment(
            (side * 6.8, 5.2),
            (side * 10.2, 6.4),
            z0=0.0,
            height=2.25,
            thickness=0.20,
            material="mat_wall_ext",
            prefix="flank_wall_n",
            openings=[{"center_frac": 0.5, "width": 1.35, "z_bottom": 0.90, "z_top": 1.82, "kind": "window"}],
        )
        # South flank slatted tactical fence (lets humanoids spot movement while blocking passage)
        b.add_fence(
            (side * 6.2, -5.8),
            (side * 10.0, -5.8),
            z0=0.0,
            height=1.75,
            post_spacing=1.9,
            slat_spacing=0.28,
            prefix="tactical_fence_s",
        )
        # North-side lane divider fence closer to center
        b.add_fence(
            (side * 4.8, 7.6),
            (side * 4.8, 10.6),
            z0=0.0,
            height=1.80,
            post_spacing=1.5,
            slat_spacing=0.28,
            prefix="lane_fence_n",
        )

    # Snake lane (classic speedball low cover row along South flank y ≈ -8.6)
    for sx in (-9.5, -5.0, 0.0, 5.0, 9.5):
        team = "red" if sx < -1.0 else ("blue" if sx > 1.0 else "neutral")
        b.add_cover_obstacle("bunker_snake", (sx, -8.5), z0=0.0, yaw=0.0, team_hint=team)

    # Procedurally sampled tactical cover obstacles with collision-free spacing
    placed: list[tuple[float, float, float]] = [
        # Reserve exclusion circles around spawn zones, killhouse, flank walls/fences, snake lane
        (0.0, 0.0, 4.9),
        (-hx + 2.0, 0.0, 4.8),
        (hx - 2.0, 0.0, 4.8),
        (-8.5, 5.8, 2.3),
        (8.5, 5.8, 2.3),
        (-8.1, -5.8, 2.1),
        (8.1, -5.8, 2.1),
    ]
    cover_kinds = [
        "crate_stack",
        "barrel_cluster",
        "jersey_barrier",
        "bunker_can",
        "bunker_temple",
        "l_wall",
        "sandbag_wall",
    ]

    attempts = 0
    pairs_placed = 0
    while pairs_placed < cfg.n_random_cover_pairs and attempts < 400:
        attempts += 1
        x = b.rng.uniform(2.5, hx - 5.2)
        y = b.rng.uniform(-hy + 2.2, hy - 2.2)
        # Avoid blocking snake lane directly
        if y < -7.2:
            continue
        radius = 2.05
        # Check clearance against already placed items and mirrored twin
        ok = True
        candidates = [(x, y), (-x, -y)] if cfg.symmetric else [(x, y)]
        for cx, cy in candidates:
            for px, py, pr in placed:
                if math.hypot(cx - px, cy - py) < (radius + pr):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        kind = b.rng.choice(cover_kinds)
        yaw = b.rng.uniform(-math.pi, math.pi)
        if cfg.symmetric:
            b.add_cover_obstacle(kind, (-x, -y), z0=0.0, yaw=yaw, team_hint="red")
            b.add_cover_obstacle(kind, (x, y), z0=0.0, yaw=yaw + math.pi, team_hint="blue")
            placed.append((-x, -y, radius))
            placed.append((x, y, radius))
        else:
            team = "red" if x < 0 else "blue"
            b.add_cover_obstacle(kind, (x, y), z0=0.0, yaw=yaw, team_hint=team)
            placed.append((x, y, radius))
        pairs_placed += 1

    b.write(out_path)


# ---------------------------------------------------------------------------
# Scene 2: Two-Level Paintball Arena (Stairs, Inclines, Terrain, Windows, Fences)
# ---------------------------------------------------------------------------


def _generate_terrain_heightfield(
    png_path: Path,
    seed: int,
    half_x: float,
    half_y: float,
    max_height: float = 1.35,
    res: int = 160,
) -> None:
    """Generate a smooth 2D tactical terrain heightfield PNG with flattened flat-zones.

    Flattened to z = 0 around:
      - Central two-story fort + stairs + catwalk footprint
      - West & East spawn compounds
      - Ramp landings
    Sculpted berms, rolling hills, and tactical cover mounds on North/South outdoor flanks.
    """
    rng = np.random.default_rng(seed + 999)
    xs = np.linspace(-half_x, half_x, res)
    ys = np.linspace(-half_y, half_y, res)
    X, Y = np.meshgrid(xs, ys)

    # Smooth multi-frequency rolling hills
    h = np.zeros_like(X, dtype=np.float64)
    for freq_x, freq_y, amp in [(0.18, 0.22, 0.45), (0.35, 0.30, 0.25), (0.55, 0.48, 0.12)]:
        px = rng.uniform(0, 2 * np.pi)
        py = rng.uniform(0, 2 * np.pi)
        # Enforce 180-deg rotational symmetry (X, Y) <-> (-X, -Y) so terrain is fair for both teams
        h += amp * (np.cos(freq_x * X + freq_y * Y + px) + np.cos(-freq_x * X - freq_y * Y + px)) * 0.5
        h += amp * 0.5 * (np.cos(freq_x * X - freq_y * Y + py) + np.cos(-freq_x * X + freq_y * Y + py)) * 0.5

    # Shift to non-negative [0, 1]
    h = (h - h.min()) / max(h.max() - h.min(), 1e-6)

    # Add sculpted tactical earthen berms on the outer North/South flanks (y ≈ ±10.5)
    for bx, by, sx, sy, bh in [
        (-8.5, 10.6, 3.6, 2.0, 0.85),
        (8.5, -10.6, 3.6, 2.0, 0.85),
        (0.0, 11.4, 4.2, 1.8, 0.95),
        (0.0, -11.4, 4.2, 1.8, 0.95),
        (-11.5, -9.8, 3.0, 2.1, 0.72),
        (11.5, 9.8, 3.0, 2.1, 0.72),
    ]:
        h += bh * np.exp(-(((X - bx) / sx) ** 2 + ((Y - by) / sy) ** 2))

    # Smooth mask = 0 inside flat structural zones, smoothly ramping to 1 on outdoor terrain flanks
    def _rect_flatten_mask(
        cx: float, cy: float, rx: float, ry: float, blend: float = 2.2
    ) -> np.ndarray:
        dx = np.maximum(np.abs(X - cx) - rx, 0.0)
        dy = np.maximum(np.abs(Y - cy) - ry, 0.0)
        dist = np.hypot(dx, dy)
        t = np.clip(dist / blend, 0.0, 1.0)
        # Smoothstep
        return t * t * (3.0 - 2.0 * t)

    mask = np.ones_like(X, dtype=np.float64)
    # Central fort + stairs + flank decks + ramps corridor (|x| <= 14.5, |y| <= 7.2)
    mask *= _rect_flatten_mask(0.0, 0.0, 13.8, 6.8, blend=2.4)
    # West & East spawn yards
    mask *= _rect_flatten_mask(-half_x + 3.0, 0.0, 3.5, 7.5, blend=2.2)
    mask *= _rect_flatten_mask(half_x - 3.0, 0.0, 3.5, 7.5, blend=2.2)
    # Keep perimeter wall strip flat so perimeter fences sit flush on z = 0
    edge_dist = np.minimum(half_x - np.abs(X), half_y - np.abs(Y))
    edge_t = np.clip((edge_dist - 0.8) / 1.8, 0.0, 1.0)
    mask *= edge_t * edge_t * (3.0 - 2.0 * edge_t)

    h = h * mask
    if h.max() > 1e-6:
        h = h / h.max()  # normalize to [0, 1]; MuJoCo scales by max_height

    # MuJoCo reads PNG rows top-to-bottom where row 0 is +Y (flip vertically so Y matches world)
    img_u8 = np.clip(np.round(np.flipud(h) * 255.0), 0, 255).astype(np.uint8)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8, mode="L").save(png_path)
    return xs, ys, (img_u8[::-1].astype(np.float64) / 255.0) * max_height


def _sample_height(xs: np.ndarray, ys: np.ndarray, z_grid: np.ndarray, x: float, y: float) -> float:
    ix = int(np.clip(np.searchsorted(xs, x), 0, len(xs) - 1))
    iy = int(np.clip(np.searchsorted(ys, y), 0, len(ys) - 1))
    return float(z_grid[iy, ix])


@dataclass
class TwoLevelArenaConfig:
    half_x: float = 20.0
    half_y: float = 14.0
    upper_z: float = 2.40
    deck_thickness: float = 0.18
    terrain_max_height: float = 1.25
    n_random_ground_cover_pairs: int = 7


def generate_two_level_arena(
    out_path: Path,
    seed: int = 42,
    cfg: TwoLevelArenaConfig | None = None,
) -> None:
    cfg = cfg or TwoLevelArenaConfig()
    b = ArenaBuilder("paintball_two_level_arena", seed=seed)
    b.add_lighting(extent=max(cfg.half_x, cfg.half_y) * 1.45)

    hx, hy = cfg.half_x, cfg.half_y
    uz = cfg.upper_z
    dt = cfg.deck_thickness

    # Generate & attach procedural terrain heightfield
    hfield_rel = Path("assets") / "terrain_two_level.png"
    hfield_abs = out_path.parent / hfield_rel
    hf_xs, hf_ys, hf_z = _generate_terrain_heightfield(
        hfield_abs, seed=seed, half_x=hx, half_y=hy, max_height=cfg.terrain_max_height
    )

    ET.SubElement(
        b.asset,
        "hfield",
        name="outdoor_terrain_hf",
        file=str(hfield_rel).replace("\\", "/"),
        size=_fmt((hx, hy, cfg.terrain_max_height, 0.25)),
    )

    # Flat reference ground plane at z = 0 + sculpted terrain hfield slightly below flat floor (-0.004)
    # so flat zones remain perfectly level concrete/turf while hills/berms rise cleanly above z = 0!
    ET.SubElement(
        b.worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 0",
        size=f"{hx + 4:.1f} {hy + 4:.1f} 0.05",
        material="mat_turf",
        friction="0.9 0.005 0.0001",
    )
    ET.SubElement(
        b.worldbody,
        "geom",
        name="terrain_hfield",
        type="hfield",
        hfield="outdoor_terrain_hf",
        pos="0 0 -0.004",
        material="mat_terrain",
        friction="0.95 0.005 0.0001",
    )

    # Perimeter containment base + tall safety fence
    perimeter = [
        ((-hx, -hy), (hx, -hy)),
        ((hx, -hy), (hx, hy)),
        ((hx, hy), (-hx, hy)),
        ((-hx, hy), (-hx, -hy)),
    ]
    for p0, p1 in perimeter:
        b.add_wall_segment(p0, p1, z0=0.0, height=0.55, thickness=0.25, material="mat_barrier", prefix="perim_base")
        b.add_fence(p0, p1, z0=0.55, height=2.25, post_spacing=2.6, slat_spacing=0.38, prefix="perim_fence")

    # ------------------------------------------------------------------
    # Team spawn compounds (West = Red, East = Blue)
    # ------------------------------------------------------------------
    for side, team, mat in [(-1.0, "red", "mat_bunker_red"), (1.0, "blue", "mat_bunker_blue")]:
        x_base = side * (hx - 4.0)
        b.add_wall_segment(
            (x_base, -4.8),
            (x_base, 4.8),
            z0=0.0,
            height=2.45,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=f"spawn_{team}_wall",
            openings=[
                {"center_frac": 0.20, "width": 1.35, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
                {"center_frac": 0.50, "width": 1.80, "z_bottom": 0.0, "z_top": 2.15, "kind": "door"},
                {"center_frac": 0.80, "width": 1.35, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
            ],
        )
        # Side tactical fences flanking spawn compound
        b.add_fence((x_base, 4.8), (side * (hx - 0.4), 6.2), z0=0.0, height=1.85, prefix=f"spawn_{team}_fence_n")
        b.add_fence((x_base, -4.8), (side * (hx - 0.4), -6.2), z0=0.0, height=1.85, prefix=f"spawn_{team}_fence_s")
        b.add_box(b._next_id(f"banner_{team}"), (x_base, 0.0, 2.59), (0.14, 4.8, 0.14), mat)

        rgba = (0.9, 0.2, 0.2, 0.6) if team == "red" else (0.2, 0.45, 0.95, 0.6)
        for idx, sy in enumerate((-3.2, -1.1, 1.1, 3.2)):
            b.add_site(f"spawn_{team}_{idx}", (side * (hx - 1.8), sy, 0.02), rgba, size=0.35)
        b.add_site(f"flag_{team}", (side * (hx - 2.8), 0.0, 0.05), rgba, size=0.45)

    # ------------------------------------------------------------------
    # Central Two-Story Paintball Fortress (x ∈ [-5.0, 5.0], y ∈ [-3.6, 3.6])
    # ------------------------------------------------------------------
    fx, fy = 5.0, 3.6
    # Ground floor concrete pad
    b.add_box("fort_floor_l0", (0.0, 0.0, 0.004), (fx, fy, 0.004), "mat_concrete")

    # Ground floor (Level 0) fortress walls with doors & peeking windows
    for sx, tag in [(-fx, "fort_l0_west"), (fx, "fort_l0_east")]:
        b.add_wall_segment(
            (sx, -fy),
            (sx, fy),
            z0=0.0,
            height=uz - dt,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=tag,
            openings=[
                {"center_frac": 0.25, "width": 1.30, "z_bottom": 0.88, "z_top": 1.78, "kind": "window"},
                {"center_frac": 0.68, "width": 1.65, "z_bottom": 0.0, "z_top": 2.08, "kind": "door", "hinged": True},
            ],
        )
    for sy, tag in [(-fy, "fort_l0_south"), (fy, "fort_l0_north")]:
        b.add_wall_segment(
            (-fx, sy),
            (fx, sy),
            z0=0.0,
            height=uz - dt,
            thickness=0.22,
            material="mat_wall_ext",
            prefix=tag,
            openings=[
                {"center_frac": 0.20, "width": 1.35, "z_bottom": 0.88, "z_top": 1.78, "kind": "window"},
                {"center_frac": 0.50, "width": 1.75, "z_bottom": 0.0, "z_top": 2.08, "kind": "door"},
                {"center_frac": 0.80, "width": 1.35, "z_bottom": 0.88, "z_top": 1.78, "kind": "window"},
            ],
        )

    # Interior ground-floor pillars & cover
    for px in (-2.0, 2.0):
        b.add_box(b._next_id("fort_l0_pillar"), (px, 0.0, (uz - dt) / 2.0), (0.22, 0.22, (uz - dt) / 2.0), "mat_steel")
    b.add_cover_obstacle("crate_stack", (-0.2, 1.3), z0=0.0, yaw=0.2)
    b.add_cover_obstacle("barrel_cluster", (0.4, -1.3), z0=0.0, yaw=-0.4)
    b.add_site("flag_center_l0", (0.0, 0.0, 0.05), (0.95, 0.85, 0.15, 0.75), size=0.45)

    # Pure-RL athletic hurdles (46 cm) + 2-tier climbable crate perches (42/84 cm) + 2-handed pushable cover crates
    b.add_jump_hurdle((-11.8, -1.8), z0=0.0, yaw=0.0, width=2.4, height=0.46, prefix="fort_hurdle_w")
    b.add_jump_hurdle((11.8, 1.8), z0=0.0, yaw=0.0, width=2.4, height=0.46, prefix="fort_hurdle_e")
    b.add_climb_crate_stack((-11.6, 2.4), z0=0.0, yaw=0.0, step_h=0.42, prefix="fort_climb_crate_w")
    b.add_climb_crate_stack((11.6, -2.4), z0=0.0, yaw=math.pi, step_h=0.42, prefix="fort_climb_crate_e")
    b.add_movable_crate((-14.2, 0.2), z0=0.0, prefix="movable_crate_fort_w")
    b.add_movable_crate((14.2, -0.2), z0=0.0, prefix="movable_crate_fort_e")

    # Upper deck (Level 1, top surface at z = uz = 2.40 m)
    b.add_box(
        "deck_fort_l1",
        (0.0, 0.0, uz - dt / 2.0),
        (fx + 0.1, fy + 0.1, dt / 2.0),
        "mat_deck",
        friction="0.95 0.005 0.0001",
    )
    b.add_site("flag_center_l1", (0.0, 0.0, uz + 0.03), (0.95, 0.65, 0.10, 0.85), size=0.50)

    # Upper deck (Level 1) windowed parapet walls overlooking the arena:
    # - North wall (y = +fy): leave opening at x ∈ [-4.8, -2.8] for North-West stair top landing!
    b.add_wall_segment(
        (-2.8, fy),
        (fx, fy),
        z0=uz,
        height=1.95,
        thickness=0.18,
        material="mat_wall_int",
        prefix="fort_l1_north",
        openings=[
            {"center_frac": 0.28, "width": 1.45, "z_bottom": 0.88, "z_top": 1.72, "kind": "window"},
            {"center_frac": 0.74, "width": 1.45, "z_bottom": 0.88, "z_top": 1.72, "kind": "window"},
        ],
    )
    # - South wall (y = -fy): leave opening at x ∈ [2.8, 4.8] for South-East stair top landing!
    b.add_wall_segment(
        (-fx, -fy),
        (2.8, -fy),
        z0=uz,
        height=1.95,
        thickness=0.18,
        material="mat_wall_int",
        prefix="fort_l1_south",
        openings=[
            {"center_frac": 0.26, "width": 1.45, "z_bottom": 0.88, "z_top": 1.72, "kind": "window"},
            {"center_frac": 0.72, "width": 1.45, "z_bottom": 0.88, "z_top": 1.72, "kind": "window"},
        ],
    )
    # - West & East upper walls: central walkway opening to catwalk bridges (y ∈ [-1.05, 1.05]) + flanking windows
    for sx, tag in [(-fx, "fort_l1_west"), (fx, "fort_l1_east")]:
        b.add_wall_segment(
            (sx, -fy),
            (sx, -1.05),
            z0=uz,
            height=1.85,
            thickness=0.18,
            material="mat_wall_int",
            prefix=f"{tag}_s",
            openings=[{"center_frac": 0.5, "width": 1.15, "z_bottom": 0.85, "z_top": 1.65, "kind": "window"}],
        )
        b.add_wall_segment(
            (sx, 1.05),
            (sx, fy),
            z0=uz,
            height=1.85,
            thickness=0.18,
            material="mat_wall_int",
            prefix=f"{tag}_n",
            openings=[{"center_frac": 0.5, "width": 1.15, "z_bottom": 0.85, "z_top": 1.65, "kind": "window"}],
        )

    # Upper deck tactical cover (sandbags + crates so humanoids can duel on Level 1!)
    b.add_cover_obstacle("sandbag_wall", (-1.8, 0.9), z0=uz, yaw=0.3)
    b.add_cover_obstacle("sandbag_wall", (1.8, -0.9), z0=uz, yaw=0.3)
    b.add_cover_obstacle("bunker_can", (0.0, 2.0), z0=uz, yaw=0.0, team_hint="neutral")
    b.add_cover_obstacle("bunker_can", (0.0, -2.0), z0=uz, yaw=0.0, team_hint="neutral")

    # ------------------------------------------------------------------
    # Two Full Humanoid Staircases connecting Level 0 <-> Level 1 (z: 0 -> 2.40 m)
    # 16 steps x 0.15 m rise x 0.32 m tread = 5.12 m horizontal run
    # ------------------------------------------------------------------
    # Stair 1 (North-West flank): starts at x = -8.92, ascends +X to x = -3.80 along y = +4.65,
    # then connects via a landing deck (x ∈ [-4.8, -2.8], y ∈ [3.6, 5.6]) directly into the L1 North opening!
    stair_run = 16 * 0.32  # 5.12 m
    b.add_stairs(
        start_xy=(-4.8 - stair_run, 4.60),
        direction=(1.0, 0.0),
        z_bottom=0.0,
        z_top=uz,
        width=1.80,
        step_rise=0.15,
        step_tread=0.32,
        prefix="stair_nw",
    )
    # NW stair top landing connecting flush to fort L1 north opening
    b.add_box("deck_landing_nw", (-3.80, 4.60, uz - dt / 2.0), (1.05, 1.02, dt / 2.0), "mat_deck", friction="0.95 0.005 0.0001")
    b.add_guardrail((-4.80, 5.58), (-2.78, 5.58), z0=uz, height=1.0, prefix="rail_land_nw_n")
    b.add_guardrail((-2.78, 3.60), (-2.78, 5.58), z0=uz, height=1.0, prefix="rail_land_nw_e")
    for cx in (-4.70, -2.90):
        b.add_box(b._next_id("pier_nw"), (cx, 5.45, (uz - dt) / 2.0), (0.11, 0.11, (uz - dt) / 2.0), "mat_steel")

    # Stair 2 (South-East flank, symmetric): starts at x = +9.92, ascends -X to x = +4.80 along y = -4.60
    b.add_stairs(
        start_xy=(4.8 + stair_run, -4.60),
        direction=(-1.0, 0.0),
        z_bottom=0.0,
        z_top=uz,
        width=1.80,
        step_rise=0.15,
        step_tread=0.32,
        prefix="stair_se",
    )
    b.add_box("deck_landing_se", (3.80, -4.60, uz - dt / 2.0), (1.05, 1.02, dt / 2.0), "mat_deck", friction="0.95 0.005 0.0001")
    b.add_guardrail((2.78, -5.58), (4.80, -5.58), z0=uz, height=1.0, prefix="rail_land_se_s")
    b.add_guardrail((2.78, -5.58), (2.78, -3.60), z0=uz, height=1.0, prefix="rail_land_se_w")
    for cx in (2.90, 4.70):
        b.add_box(b._next_id("pier_se"), (cx, -5.45, (uz - dt) / 2.0), (0.11, 0.11, (uz - dt) / 2.0), "mat_steel")

    # ------------------------------------------------------------------
    # Elevated Catwalk Bridges + Flank Sniper Towers + Walkable Ramps (Inclines)
    # ------------------------------------------------------------------
    for side, team, ramp_y_dir in [(-1.0, "red", -1.0), (1.0, "blue", 1.0)]:
        # Catwalk bridge from fort (|x|=5.0) to flank tower (|x|=8.6), width 2.1 m (y ∈ [-1.05, 1.05])
        cat_cx = side * 6.80
        b.add_box(
            f"deck_catwalk_{team}",
            (cat_cx, 0.0, uz - dt / 2.0),
            (1.85, 1.05, dt / 2.0),
            "mat_deck",
            friction="0.95 0.005 0.0001",
        )
        b.add_guardrail((side * 5.05, 1.00), (side * 8.55, 1.00), z0=uz, height=1.0, prefix=f"rail_cat_{team}_n")
        b.add_guardrail((side * 5.05, -1.00), (side * 8.55, -1.00), z0=uz, height=1.0, prefix=f"rail_cat_{team}_s")

        # Flank elevated tower deck (|x| ∈ [8.6, 12.2], y ∈ [-1.8, 1.8])
        tow_cx = side * 10.40
        b.add_box(
            f"deck_tower_{team}",
            (tow_cx, 0.0, uz - dt / 2.0),
            (1.80, 1.80, dt / 2.0),
            "mat_deck",
            friction="0.95 0.005 0.0001",
        )
        # 4 steel support columns under tower
        for dx_c in (-1.6, 1.6):
            for dy_c in (-1.6, 1.6):
                b.add_box(
                    b._next_id(f"tower_{team}_col"),
                    (tow_cx + dx_c, dy_c, (uz - dt) / 2.0),
                    (0.13, 0.13, (uz - dt) / 2.0),
                    "mat_steel",
                )
        # Tower outer windowed firing wall facing the team spawn
        b.add_wall_segment(
            (side * 12.10, -1.75),
            (side * 12.10, 1.75),
            z0=uz,
            height=1.85,
            thickness=0.16,
            material="mat_wall_int",
            prefix=f"tower_{team}_wall",
            openings=[{"center_frac": 0.5, "width": 1.50, "z_bottom": 0.85, "z_top": 1.65, "kind": "window"}],
        )
        # Guardrail on the non-ramp side of the tower
        non_ramp_y = -ramp_y_dir * 1.75
        b.add_guardrail((side * 8.65, non_ramp_y), (side * 12.05, non_ramp_y), z0=uz, height=1.0, prefix=f"rail_tow_{team}")
        # Low sandbag cover on tower deck
        b.add_cover_obstacle("sandbag_wall", (tow_cx, non_ramp_y * 0.5), z0=uz, yaw=0.0)

        # Gentle walkable incline ramp (~14.0 deg, run = 9.6 m, rise = 2.40 m) connecting ground -> tower!
        # Runs along +/-Y from |y| = 1.8 + 9.6 = 11.4? Wait: keep inside flat corridor by running along Y or X!
        # Better geometry: ramp starts at ground near (side * 10.4, ramp_y_dir * 10.8) and climbs to (side * 10.4, ramp_y_dir * 1.8)!
        # Run = 9.0 m, rise = 2.40 m -> angle = atan(2.4 / 9.0) = 14.9 deg (smooth & walkable, lands flush at tower edge!).
        # Wait: let's check terrain at x = ±10.4, y = ±6..10.8 — let's run the ramp along X or keep it on the flat apron!
        # Running from (side * 12.2, ramp_y_dir * 1.8)? Wait: x=±12.2..16 is spawn area. Running from (side * 10.4, ramp_y_dir * 6.8) -> wait:
        # Even cleaner: run a 2-segment switchback OR a 9.2m ramp parallel to X at y = ramp_y_dir * 5.2?
        # Let's check exact coordinates:
        # Tower edge on ramp side is at y = ramp_y_dir * 1.80, x ∈ [8.6, 12.2] (for blue: +1, for red: -1).
        # If ramp runs along Y from (side * 10.4, ramp_y_dir * 10.2) to (side * 10.4, ramp_y_dir * 1.8):
        # run = 8.4 m, rise = 2.40 m -> angle = 15.9 deg! Let's make sure the terrain heightfield flattens the ramp footprint
        # OR even better: connect a gentle 9.2m ramp along X from (side * 1.2, ramp_y_dir * 5.2)? No, that blocks stairs on the opposite side.
        # Actually, for Red (side=-1), stairs are on North (+Y); ramp is on South (-Y)!
        # For Blue (side=+1), stairs are on South (-Y); ramp is on North (+Y)!
        # And along y = ramp_y_dir * 4.7, x from (side * 2.0) to (side * 11.2) is COMPLETELY CLEAR of the fort (|y|<=3.6) AND COMPLETELY INSIDE the flat corridor (|y|<=6.8)!!
        # Let's double check that!
        #   Red ramp (South, y = -4.8): starts at ground x = -1.6, y = -4.8 -> climbs -X (run = 8.8 m, angle = 15.2 deg) to x = -10.4, y = -4.8 (z = 2.40 m),
        #     connected via a short 1.9 m wide bridge deck (x = -10.4, y ∈ [-5.7, -1.8]) straight into the Red tower!
        #   Blue ramp (North, y = +4.8): starts at ground x = +1.6, y = +4.8 -> climbs +X (run = 8.8 m, angle = 15.2 deg) to x = +10.4, y = +4.8 (z = 2.40 m),
        #     connected via a short bridge deck (x = +10.4, y ∈ [1.8, 5.7]) straight into the Blue tower!
        # Zero overlap with stairs (NW stair is x ∈ [-9.9, -2.8], y = +4.6; SE stair is x ∈ [2.8, 9.9], y = -4.6)!!
        ramp_y = ramp_y_dir * 4.80
        ramp_start_x = side * 0.80
        ramp_end_x = side * 9.60  # run = 8.80 m, rise = 2.40 m => 15.25 deg
        b.add_ramp(
            start_xy=(ramp_start_x, ramp_y),
            end_xy=(ramp_end_x, ramp_y),
            z_bottom=0.0,
            z_top=uz,
            width=1.80,
            thickness=dt,
            prefix=f"ramp_{team}",
            with_curbs=True,
        )
        # Landing deck connecting top of ramp (side * 9.60, ramp_y) flush into tower (side * 10.4, ramp_y_dir * 1.8)
        b.add_box(
            f"deck_rampland_{team}",
            (side * 10.50, ramp_y_dir * 3.75, uz - dt / 2.0),
            (0.95, 1.98, dt / 2.0),
            "mat_deck",
            friction="0.95 0.005 0.0001",
        )
        # Guardrails on outer edges of ramp landing
        b.add_guardrail(
            (side * 11.42, ramp_y_dir * 1.80),
            (side * 11.42, ramp_y_dir * 5.70),
            z0=uz,
            height=1.0,
            prefix=f"rail_rland_{team}_out",
        )
        b.add_guardrail(
            (side * 9.58, ramp_y_dir * 5.70),
            (side * 11.42, ramp_y_dir * 5.70),
            z0=uz,
            height=1.0,
            prefix=f"rail_rland_{team}_end",
        )
        for dy_p in (3.6, 5.5):
            b.add_box(
                b._next_id(f"pier_rland_{team}"),
                (side * 11.25, ramp_y_dir * dy_p, (uz - dt) / 2.0),
                (0.11, 0.11, (uz - dt) / 2.0),
                "mat_steel",
            )

    # ------------------------------------------------------------------
    # Tactical Fences & Windowed Flank Walls along the outdoor terrain edges
    # ------------------------------------------------------------------
    for side in (-1.0, 1.0):
        # Slatted divider fences separating terrain flank lanes from spawn yards (on flat apron)
        b.add_fence(
            (side * 14.6, side * 5.8),
            (side * 14.6, side * 9.8),
            z0=0.0,
            height=1.80,
            post_spacing=2.0,
            slat_spacing=0.30,
            prefix="terrain_fence",
        )
        # Outdoor flank bunker wall with shooting window overlooking the hilly terrain
        b.add_wall_segment(
            (side * 5.2, side * 7.8),
            (side * 8.8, side * 7.8),
            z0=0.0,
            height=2.15,
            thickness=0.20,
            material="mat_wall_ext",
            prefix="flank_terrain_wall",
            openings=[{"center_frac": 0.5, "width": 1.35, "z_bottom": 0.90, "z_top": 1.75, "kind": "window"}],
        )

    # ------------------------------------------------------------------
    # Procedural Ground-Level Paintball Cover Obstacles (collision-free)
    # ------------------------------------------------------------------
    placed: list[tuple[float, float, float]] = [
        (0.0, 0.0, 6.4),       # central fort
        (-hx + 2.4, 0.0, 5.6), # red spawn
        (hx - 2.4, 0.0, 5.6),  # blue spawn
        (-10.4, 0.0, 2.8),     # red tower
        (10.4, 0.0, 2.8),      # blue tower
        (-6.8, 4.6, 3.8),      # NW stairs
        (6.8, -4.6, 3.8),      # SE stairs
        (-5.6, -4.8, 4.8),     # red ramp
        (5.6, 4.8, 4.8),       # blue ramp
        (-10.5, -3.8, 2.4),    # red ramp landing
        (10.5, 3.8, 2.4),      # blue ramp landing
        (7.0, 7.8, 2.4),       # flank wall
        (-7.0, -7.8, 2.4),     # flank wall
        (14.6, 7.8, 2.6),      # terrain fence
        (-14.6, -7.8, 2.6),    # terrain fence
    ]
    cover_kinds = [
        "crate_stack",
        "barrel_cluster",
        "jersey_barrier",
        "bunker_can",
        "bunker_snake",
        "l_wall",
        "sandbag_wall",
    ]
    attempts = 0
    pairs_placed = 0
    while pairs_placed < cfg.n_random_ground_cover_pairs and attempts < 400:
        attempts += 1
        x = b.rng.uniform(2.0, hx - 5.2)
        y = b.rng.uniform(-hy + 2.6, hy - 2.6)
        # Keep cover off steep terrain peaks (only allow flat or gentle slopes z < 0.35 m)
        z_pos = _sample_height(hf_xs, hf_ys, hf_z, x, y)
        z_neg = _sample_height(hf_xs, hf_ys, hf_z, -x, -y)
        if max(z_pos, z_neg) > 0.35:
            continue
        radius = 2.0
        ok = True
        for cx, cy in [(x, y), (-x, -y)]:
            for px, py, pr in placed:
                if math.hypot(cx - px, cy - py) < (radius + pr):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        kind = b.rng.choice(cover_kinds)
        yaw = b.rng.uniform(-math.pi, math.pi)
        # Seat slightly into terrain (-0.02 m) so edges never float on gentle slopes
        b.add_cover_obstacle(kind, (-x, -y), z0=max(0.0, z_neg - 0.02), yaw=yaw, team_hint="red")
        b.add_cover_obstacle(kind, (x, y), z0=max(0.0, z_pos - 0.02), yaw=yaw + math.pi, team_hint="blue")
        placed.append((-x, -y, radius))
        placed.append((x, y, radius))
        pairs_placed += 1

    b.write(out_path)


# ---------------------------------------------------------------------------
# Scene 3: Combat Obstacle Course (Physical Doors, Obstacles & Combat Targets)
# ---------------------------------------------------------------------------


def generate_combat_obstacle_course(out_path: Path, seed: int = 42) -> None:
    """Build the sequential Combat Obstacle Course MJCF for General Soldier Policy evaluation.

    Course layout along +X (center lane y = 0, corridor y in [-3.4, +3.4]):
      Stage 1 (x in [-3.5, 9.0]):   `wp_start` combat firing bay + `target_plate_start_*`
      Stage 2 (x = 9.0):            `wp_hand_door` -> `door_hand_01` -> `wp_after_hand_door`
      Stage 3 (x in [12.0, 25.5]):  `wp_obstacles` -> hurdle + `movable_crate_course_01` + 2-tier climb crate
      Stage 4 (x = 28.0):           `wp_kick_door` -> `door_kick_01` (pure-contact latch) -> `wp_after_kick_door`
      Stage 5 (x in [31.2, 47.0]):  12.5 deg ramp + 0.15x0.34 m stairs -> elevated finish deck (`wp_finish`)
                                    + `target_plate_finish_*`
    """
    b = ArenaBuilder("combat_obstacle_course", seed=seed)
    b.add_lighting(extent=32.0)

    # Extra directional key light focused along the +X obstacle corridor for crisp GIF shadows
    ET.SubElement(
        b.worldbody,
        "light",
        name="course_fill",
        pos="24 8 22",
        dir="-0.15 -0.35 -0.92",
        directional="true",
        diffuse="0.35 0.37 0.40",
        specular="0.10 0.10 0.10",
        castshadow="false",
    )

    # Level-0 ground plane (strictly z = 0.0 across the entire course)
    ET.SubElement(
        b.worldbody,
        "geom",
        name="floor",
        type="plane",
        pos="22 0 0",
        size="34 10 0.05",
        material="mat_turf",
        friction="0.9 0.005 0.0001",
    )

    # Non-colliding visual lane markings along the center corridor
    for seg_i, sx in enumerate(range(0, 32, 4)):
        g = b.add_box(
            f"lane_stripe_{seg_i:02d}",
            (float(sx) + 1.0, 0.0, 0.001),
            (0.95, 0.08, 0.001),
            "mat_hazard",
        )
        g.set("contype", "0")
        g.set("conaffinity", "0")

    # Corridor perimeter curbs + see-through slatted fences (y = +/- 3.4, x in [-3.5, 47.0])
    x_min, x_max, y_lim = -3.5, 47.0, 3.4
    for sy in (-y_lim, y_lim):
        b.add_wall_segment((x_min, sy), (x_max, sy), z0=0.0, height=0.45, thickness=0.22, material="mat_barrier", prefix="course_curb")
        b.add_fence((x_min, sy), (x_max, sy), z0=0.45, height=1.85, post_spacing=2.5, slat_spacing=0.38, prefix="course_fence")

    # Rear safety wall (x = -3.5) & downrange backstop wall (x = 47.0)
    b.add_wall_segment((x_min, -y_lim), (x_min, y_lim), z0=0.0, height=2.45, thickness=0.24, material="mat_wall_ext", prefix="course_rear_wall")
    b.add_wall_segment((x_max, -y_lim), (x_max, y_lim), z0=0.0, height=3.20, thickness=0.26, material="mat_wall_ext", prefix="course_backstop_wall")

    # ------------------------------------------------------------------
    # Stage 1: Combat Start & Firing Range (`wp_start`, `target_plate_start_*`)
    # ------------------------------------------------------------------
    b.add_site("spawn_course", (0.0, 0.0, 0.02), (0.20, 0.85, 0.30, 0.70), size=0.38)
    b.add_site("wp_start", (0.0, 0.0, 0.02), (0.15, 0.95, 0.25, 0.80), size=0.30)

    # Low tactical side firing cover (leaves central y in [-1.1, +1.1] corridor completely clear)
    for tag, sy in (("n", 2.05), ("s", -2.05)):
        b.add_box(f"stage1_cover_base_{tag}", (1.60, sy, 0.24), (0.28, 0.80, 0.24), "mat_sandbag")
        b.add_box(f"stage1_cover_top_{tag}", (1.60, sy, 0.58), (0.22, 0.70, 0.12), "mat_sandbag")

    # Stage 1 combat targets at ~6.2 m range (z = 1.15 m rifle height, lateral +/-1.65 m)
    for idx, ty in enumerate((1.65, -1.65), start=1):
        b.add_box(
            f"target_plate_start_{idx:02d}",
            (6.20, ty, 1.15),
            (0.03, 0.30, 0.30),
            "mat_bunker_red",
        )
        b.add_box(
            f"target_stand_start_{idx:02d}",
            (6.28, ty, 0.58),
            (0.04, 0.05, 0.58),
            "mat_steel",
        )

    # ------------------------------------------------------------------
    # Stage 2: Physical Hand-Pushed Door (`wp_hand_door` -> `door_hand_01` -> `wp_after_hand_door`)
    # ------------------------------------------------------------------
    b.add_site("wp_hand_door", (7.75, 0.0, 0.02), (0.20, 0.65, 0.95, 0.80), size=0.28)
    b.add_wall_segment(
        (9.0, y_lim),
        (9.0, -y_lim),
        z0=0.0,
        height=2.45,
        thickness=0.22,
        material="mat_wall_ext",
        prefix="stage2_wall",
        openings=[
            {"center_dist": 1.30, "width": 1.15, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
            {"center_dist": 3.40, "width": 1.60, "z_bottom": 0.0, "z_top": 2.15, "kind": "door", "hinged": False},
            {"center_dist": 5.50, "width": 1.15, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
        ],
    )
    b.add_hinged_door(
        hinge_pos=(9.0, 0.75, 0.0),
        yaw=-math.pi / 2.0,
        width=1.50,
        height=2.06,
        exact_name="door_hand_01",
    )
    b.add_site("wp_after_hand_door", (10.90, 0.0, 0.02), (0.20, 0.85, 0.95, 0.80), size=0.28)

    # ------------------------------------------------------------------
    # Stage 3: Athletic Traversal & Movable Crate (`wp_obstacles`)
    # ------------------------------------------------------------------
    b.add_site("wp_obstacles", (12.40, 0.0, 0.02), (0.95, 0.75, 0.15, 0.80), size=0.28)

    # 3a. Low athletic hurdle (0.36 m tall, 2.60 m wide lane)
    b.add_jump_hurdle((14.20, 0.0), z0=0.0, yaw=0.0, width=2.60, height=0.36, prefix="course_hurdle")

    # 3b. Movable tactical crate (`movable_crate_course_01`, 6.0 kg, clear push lane)
    b.add_movable_crate(
        (17.20, 0.0),
        z0=0.0,
        size=(0.38, 0.52, 0.42),
        mass=6.0,
        exact_name="movable_crate_course_01",
        damping=8.5,
        friction="0.14 0.005 0.0001",
    )

    # 3c. 2-tier climb crate (0.38 m / 0.76 m) with 0.38 m descent step so G1 traverses sequentially without drop-fall
    b.add_box(
        "course_climb_crate_tier1",
        (21.80, 0.0, 0.19),
        (0.70, 1.20, 0.19),
        "mat_crate",
        friction="1.05 0.005 0.0001",
    )
    b.add_box(
        "course_climb_crate_tier2",
        (23.20, 0.0, 0.38),
        (0.70, 1.20, 0.38),
        "mat_barrel_olive",
        friction="1.05 0.005 0.0001",
    )
    b.add_box(
        "course_climb_crate_stepdown",
        (24.45, 0.0, 0.19),
        (0.55, 1.20, 0.19),
        "mat_crate",
        friction="1.05 0.005 0.0001",
    )

    # ------------------------------------------------------------------
    # Stage 4: Foot-Kicked Breaching Door (`wp_kick_door` -> `door_kick_01` -> `wp_after_kick_door`)
    # ------------------------------------------------------------------
    b.add_site("wp_kick_door", (26.75, 0.0, 0.02), (0.95, 0.35, 0.15, 0.80), size=0.28)
    b.add_wall_segment(
        (28.0, y_lim),
        (28.0, -y_lim),
        z0=0.0,
        height=2.45,
        thickness=0.22,
        material="mat_wall_ext",
        prefix="stage4_wall",
        openings=[
            {"center_dist": 1.30, "width": 1.15, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
            {"center_dist": 3.40, "width": 1.60, "z_bottom": 0.0, "z_top": 2.15, "kind": "door", "hinged": False},
            {"center_dist": 5.50, "width": 1.15, "z_bottom": 0.90, "z_top": 1.85, "kind": "window"},
        ],
    )
    b.add_kick_door(
        hinge_pos=(28.0, 0.74, 0.0),
        yaw=-math.pi / 2.0,
        width=1.44,
        height=2.04,
        exact_name="door_kick_01",
    )
    b.add_site("wp_after_kick_door", (29.90, 0.0, 0.02), (0.95, 0.55, 0.20, 0.80), size=0.28)

    # ------------------------------------------------------------------
    # Stage 5: Ramp & Stairs -> Elevated Combat Finish (`wp_finish`, `target_plate_finish_*`)
    # ------------------------------------------------------------------
    finish_z = 1.20
    deck_thick = 0.16

    # Centered gentle 12.5 deg ramp (run = 5.40 m, rise = 1.20 m)
    b.add_ramp(
        start_xy=(31.20, 0.0),
        end_xy=(36.60, 0.0),
        z_bottom=0.0,
        z_top=finish_z,
        width=2.40,
        thickness=deck_thick,
        prefix="course_ramp",
        with_curbs=True,
    )
    # Parallel staircase alongside ramp (8 steps x 0.15 m rise x 0.34 m tread = 2.72 m run)
    b.add_stairs(
        start_xy=(33.88, 2.25),
        direction=(1.0, 0.0),
        z_bottom=0.0,
        z_top=finish_z,
        width=1.60,
        step_rise=0.15,
        step_tread=0.34,
        prefix="course_stair",
    )

    # Elevated finish platform (x in [36.60, 41.60], y in [-3.20, +3.20], top at z = 1.20 m)
    b.add_box(
        "deck_course_finish",
        (39.10, 0.0, finish_z - deck_thick * 0.5),
        (2.50, 3.20, deck_thick * 0.5),
        "mat_deck",
        friction="0.95 0.005 0.0001",
    )
    for px in (36.85, 41.35):
        for py in (-2.95, 2.95):
            b.add_box(
                b._next_id("finish_pier"),
                (px, py, (finish_z - deck_thick) * 0.5),
                (0.12, 0.12, (finish_z - deck_thick) * 0.5),
                "mat_steel",
            )
    # Side guardrails on finish deck + front waist-high corner sandbags leaving central firing line clear
    b.add_guardrail((36.65, 3.12), (41.55, 3.12), z0=finish_z, height=0.95, prefix="rail_finish_n")
    b.add_guardrail((36.65, -3.12), (41.55, -3.12), z0=finish_z, height=0.95, prefix="rail_finish_s")
    for tag, sy in (("n", 2.05), ("s", -2.05)):
        b.add_box(f"finish_cover_{tag}", (41.25, sy, finish_z + 0.25), (0.24, 0.75, 0.25), "mat_sandbag")

    b.add_site("wp_finish", (38.60, 0.0, finish_z + 0.02), (0.20, 0.95, 0.55, 0.85), size=0.38)

    # Final elevated combat target array at x = 45.0 m (z = finish_z + 1.15 = 2.35 m)
    for idx, ty in enumerate((-1.60, 0.0, 1.60), start=1):
        b.add_box(
            f"target_plate_finish_{idx:02d}",
            (45.00, ty, finish_z + 1.15),
            (0.03, 0.30, 0.30),
            "mat_bunker_red",
        )
        b.add_box(
            f"target_stand_finish_{idx:02d}",
            (45.08, ty, (finish_z + 1.15) * 0.5),
            (0.04, 0.05, (finish_z + 1.15) * 0.5),
            "mat_steel",
        )

    # Stiff contact impedance on the course's interactive objects (door leaves, push/kick plates, movable crate)
    # so 300-400 N foot strikes / two-hand shoves do not sink > 1 cm into them (MuJoCo soft-contact default
    # solimp 0.9/0.95 lets a kick toe penetrate ~2 cm). priority=1 makes these geoms' contact parameters govern
    # their contacts (no mixing), so friction is set to the 0.9 that max-mixing with the floor / robot
    # hand & toe colliders produced before. Latch bolt/catch detent geoms are deliberately untouched.
    for g in b.worldbody.iter("geom"):
        gname = g.get("name", "")
        is_door_leaf = gname.startswith(("door_kick_", "door_hand_")) and gname.endswith(("_panel", "_kickplate", "_pushplate"))
        is_crate = gname.startswith("movable_crate") and gname.endswith("_box")
        if is_door_leaf or is_crate:
            g.set("solimp", "0.97 0.995 0.001")
            g.set("priority", "1")
            g.set("friction", "0.9 0.005 0.0001")

    b.write(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Procedurally generate MuJoCo MJCF paintball & course scenes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for procedural cover & terrain (default: 42)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "scenes",
        help="Directory where MJCF scenes and assets are written (default: sim/mjcf/scenes)",
    )
    parser.add_argument(
        "--scene",
        default="all",
        choices=["all", "flat", "two-level", "two_level", "combat_obstacle_course", "course"],
        help="Which scene(s) to generate (default: all)",
    )
    parser.add_argument(
        "--asymmetric",
        action="store_true",
        help="Disable mirror symmetry on random cover in the flat arena",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = args.scene
    if scene in ("all", "flat"):
        flat_path = out_dir / "paintball_flat.xml"
        generate_flat_arena(flat_path, seed=args.seed, cfg=FlatArenaConfig(symmetric=not args.asymmetric))
        print(f"[OK] Generated single-level flat paintball arena: {flat_path}")

    if scene in ("all", "two-level", "two_level"):
        two_level_path = out_dir / "paintball_two_level.xml"
        generate_two_level_arena(two_level_path, seed=args.seed)
        print(f"[OK] Generated two-level paintball arena (stairs + ramps + terrain): {two_level_path}")

    if scene in ("all", "combat_obstacle_course", "course"):
        course_path = out_dir / "combat_obstacle_course.xml"
        generate_combat_obstacle_course(course_path, seed=args.seed)
        print(f"[OK] Generated combat obstacle course: {course_path}")


if __name__ == "__main__":
    main()
