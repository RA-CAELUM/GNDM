#!/usr/bin/env python3
"""Generate the FCS & Gyro-Stabilization Proving Ground MuJoCo scene with concentric bullseye targets.

Inspired by tank gunnery stabilization proving grounds (static zeroing, firing on the move
while walking/sprinting, broadside/side-fire traverse, washboard uneven bumps, and crouch-move
vs lateral moving bullseye).

Outputs:
  sim/mjcf/scenes/bullseye_target.png
  sim/mjcf/scenes/fcs_stabilization_course.xml
  sim/mjcf/scenes/fcs_stabilization_course.json   (target centers, normals, ring radii, lanes)

Usage:
  python sim/mjcf/generate_fcs_course.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENES_DIR = REPO_ROOT / "sim" / "mjcf" / "scenes"

# Concentric bullseye board: 0.80 m x 0.80 m (half-extent = 0.40 m)
BOARD_HALF_M = 0.40
# Ring radii in meters (X-ring, 10, 9, 8, 7, 6)
RING_RADII_M = [0.04, 0.09, 0.16, 0.23, 0.31, 0.38]


def generate_bullseye_texture(out_png: Path, size: int = 512) -> None:
    """Create a crisp high-contrast concentric bullseye PNG texture."""
    img = Image.new("RGB", (size, size), (242, 240, 232))
    dr = ImageDraw.Draw(img)
    cx = cy = size // 2
    scale = (size * 0.5) / BOARD_HALF_M

    # Outer frame
    dr.rectangle([2, 2, size - 3, size - 3], outline=(40, 40, 44), width=5)

    # Rings from outside in
    rings = [
        (0.38, (238, 236, 228), (45, 45, 50)),   # 6-ring (off-white)
        (0.31, (40, 44, 52),    (220, 220, 220)),# 7-ring (dark slate)
        (0.23, (46, 118, 196),  (235, 245, 255)),# 8-ring (blue)
        (0.16, (214, 48, 42),   (255, 230, 230)),# 9-ring (red)
        (0.09, (245, 198, 40),  (30, 25, 15)),   # 10-ring (gold)
        (0.04, (255, 245, 120), (180, 30, 20)),  # X-ring (bright center)
    ]
    for r_m, fill, outline in rings:
        r_px = int(round(r_m * scale))
        dr.ellipse([cx - r_px, cy - r_px, cx + r_px, cy + r_px], fill=fill, outline=outline, width=3)

    # Subtle alignment crosshairs
    dr.line([(cx, 12), (cx, size - 12)], fill=(90, 90, 95), width=1)
    dr.line([(12, cy), (size - 12, cy)], fill=(90, 90, 95), width=1)
    dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(200, 20, 20))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def _bullseye_geom_xml(
    name: str,
    pos: tuple[float, float, float],
    facing: str,
    *,
    moving: bool = False,
) -> str:
    """Create a bullseye target stand + facing bullseye face (`target_plate_bullseye_*`).

    facing:
      '-x' : face normal points toward -X (board lies in YZ plane)
      '+y' : face normal points toward +Y (board lies in XZ plane)
      '-y' : face normal points toward -Y (board lies in XZ plane)
    """
    x, y, z = pos
    h = BOARD_HALF_M
    post_h = max(0.2, (z - h) * 0.5)
    post_z = post_h

    if facing == "-x":
        # Box thin along X; texcoord maps nicely on X-faces
        bsize = f"0.03 {h:.3f} {h:.3f}"
        back_off = (0.04, 0.0, 0.0)
        stand_size = "0.05 0.05"
    elif facing == "+y":
        bsize = f"{h:.3f} 0.03 {h:.3f}"
        back_off = (0.0, -0.04, 0.0)
        stand_size = "0.05 0.05"
    else:  # '-y'
        bsize = f"{h:.3f} 0.03 {h:.3f}"
        back_off = (0.0, 0.04, 0.0)
        stand_size = "0.05 0.05"

    if not moving:
        return f"""    <!-- Bullseye {name} (facing {facing}) -->
    <geom name="stand_{name}" type="box" pos="{x + back_off[0]:.3f} {y + back_off[1]:.3f} {post_z:.3f}" size="{stand_size} {post_h:.3f}" material="mat_steel" />
    <geom name="back_{name}" type="box" pos="{x + back_off[0]:.3f} {y + back_off[1]:.3f} {z:.3f}" size="{bsize}" material="mat_steel" />
    <geom name="{name}" type="box" pos="{x:.3f} {y:.3f} {z:.3f}" size="{bsize}" material="mat_bullseye" />"""

    # Moving bullseye on a passive spring-slider along Y (oscillates +/-2.2 m, ~0.85 m/s peak)
    return f"""    <!-- Moving Bullseye {name} (passive spring slider along Y) -->
    <body name="body_{name}" pos="{x:.3f} {y:.3f} {z:.3f}">
      <joint name="joint_{name}_slide" type="slide" axis="0 1 0" range="-2.6 2.6" stiffness="0.55" damping="0.0" springref="0.0" />
      <inertial pos="0 0 0" mass="2.5" diaginertia="0.2 0.2 0.2" />
      <geom name="back_{name}" type="box" pos="{back_off[0]:.3f} {back_off[1]:.3f} 0" size="{bsize}" material="mat_steel" />
      <geom name="{name}" type="box" pos="0 0 0" size="{bsize}" material="mat_bullseye" />
    </body>"""


def generate_fcs_course() -> dict:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    tex_png = SCENES_DIR / "bullseye_target.png"
    generate_bullseye_texture(tex_png)

    # Targets with exact metadata for accuracy/precision (MPI, CEP50, R95, ring score)
    # Local 2D axes on each bullseye board:
    #   u_axis = board right (as seen by shooter), v_axis = board up (+Z), normal = toward shooter
    targets = [
        {
            "name": "target_plate_bullseye_01",
            "lane": "static_stand",
            "pos": [15.5, 0.0, 1.15],
            "facing": "-x",
            "normal": [-1.0, 0.0, 0.0],
            "u_axis": [0.0, -1.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": False,
        },
        {
            "name": "target_plate_bullseye_02",
            "lane": "walk_fwd",
            "pos": [22.5, 2.6, 1.15],
            "facing": "-x",
            "normal": [-1.0, 0.0, 0.0],
            "u_axis": [0.0, -1.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": False,
        },
        {
            "name": "target_plate_bullseye_03",
            "lane": "walk_side_fire",
            "pos": [24.0, -10.0, 1.15],
            "facing": "+y",
            "normal": [0.0, 1.0, 0.0],
            "u_axis": [-1.0, 0.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": False,
        },
        {
            "name": "target_plate_bullseye_04",
            "lane": "sprint_side_fire",
            "pos": [45.0, 8.5, 1.18],
            "facing": "-y",
            "normal": [0.0, -1.0, 0.0],
            "u_axis": [1.0, 0.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": False,
        },
        {
            "name": "target_plate_bullseye_05",
            "lane": "bumps_fotm",
            "pos": [50.0, -10.0, 1.15],
            "facing": "+y",
            "normal": [0.0, 1.0, 0.0],
            "u_axis": [-1.0, 0.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": False,
        },
        {
            "name": "target_plate_bullseye_06_mv",
            "lane": "crouch_moving",
            "pos": [68.0, 0.0, 1.05],
            "facing": "-x",
            "normal": [-1.0, 0.0, 0.0],
            "u_axis": [0.0, -1.0, 0.0],
            "v_axis": [0.0, 0.0, 1.0],
            "moving": True,
            "joint": "joint_target_plate_bullseye_06_mv_slide",
            "init_q": 2.0,
        },
    ]

    # Washboard uneven bumps along x in [43.5 .. 54.5], y in [-1.8, +1.8]
    # Alternating slight roll/pitch slabs (2.8 - 5.0 cm high) like a tank stabilization track
    bump_lines = []
    for i in range(10):
        bx = 43.8 + i * 1.15
        by = 0.25 if (i % 2 == 0) else -0.25
        bh = 0.016 + 0.008 * (i % 3)  # half-height -> 3.2 to 4.8 cm tall
        roll = 0.025 if (i % 2 == 0) else -0.025
        pitch = 0.020 if (i % 3 == 0) else -0.015
        bump_lines.append(
            f'    <geom name="washboard_{i:02d}" type="box" pos="{bx:.2f} {by:.2f} {bh:.3f}" '
            f'euler="{roll:.3f} {pitch:.3f} 0" size="0.42 1.85 {bh:.3f}" material="mat_bump" />'
        )

    # Distance marker pillars along north/south perimeter (also great LiDAR landmarks!)
    marker_lines = []
    for mx in range(0, 72, 10):
        marker_lines.append(
            f'    <geom name="pillar_n_{mx}" type="cylinder" pos="{mx:.1f} 13.0 1.2" size="0.45 1.2" material="mat_pillar" />'
        )
        marker_lines.append(
            f'    <geom name="pillar_s_{mx}" type="cylinder" pos="{mx + 4:.1f} -13.0 1.2" size="0.45 1.2" material="mat_pillar" />'
        )

    target_xml = "\n".join(
        _bullseye_geom_xml(t["name"], tuple(t["pos"]), t["facing"], moving=bool(t["moving"]))
        for t in targets
    )

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<mujoco model="gndm_fcs_stabilization_course">
  <compiler angle="radian" coordinate="local" />
  <option timestep="0.005" gravity="0 0 -9.81" />
  <default><geom friction="0.85 0.005 0.0001" condim="3" /></default>
  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.12 0.12 0.12" />
    <global offwidth="1920" offheight="1080" />
    <quality shadowsize="4096" />
    <map zfar="220" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.45 0.65 0.85" rgb2="0.12 0.18 0.25" width="512" height="3072" />
    <texture type="2d" name="tex_ground" builtin="checker" mark="edge" rgb1="0.31 0.35 0.31" rgb2="0.27 0.31 0.27" markrgb="0.48 0.52 0.48" width="256" height="256" />
    <texture type="2d" name="tex_bullseye" file="{tex_png.resolve()}" />
    <material name="mat_ground" texture="tex_ground" texuniform="true" texrepeat="1 1" reflectance="0.04" />
    <material name="mat_lane" rgba="0.22 0.25 0.28 1" />
    <material name="mat_berm" rgba="0.46 0.43 0.37 1" />
    <material name="mat_bump" rgba="0.58 0.50 0.34 1" />
    <material name="mat_steel" rgba="0.24 0.26 0.29 1" />
    <material name="mat_pillar" rgba="0.70 0.40 0.24 1" />
    <material name="mat_bullseye" texture="tex_bullseye" texuniform="false" reflectance="0.08" />
  </asset>
  <worldbody>
    <light name="sun" pos="30 -15 35" dir="-0.2 0.25 -1" directional="true" diffuse="0.80 0.80 0.78" castshadow="true" />
    <geom name="floor" type="plane" size="120 60 0.1" material="mat_ground" />

    <!-- Proving ground driving lane stripe (visual-only thin strip) -->
    <geom name="lane_center" type="box" pos="34.0 0.0 0.002" size="34.0 2.0 0.002" contype="0" conaffinity="0" material="mat_lane" />

    <!-- Perimeter berms / backstops (82 m x 30 m proving ground) -->
    <geom name="berm_w" type="box" pos="-6.0 0.0 1.4" size="0.4 15.4 1.4" material="mat_berm" />
    <geom name="berm_e" type="box" pos="74.0 0.0 1.6" size="0.4 15.4 1.6" material="mat_berm" />
    <geom name="berm_n" type="box" pos="34.0 15.0 1.4" size="40.4 0.4 1.4" material="mat_berm" />
    <geom name="berm_s" type="box" pos="34.0 -15.0 1.4" size="40.4 0.4 1.4" material="mat_berm" />

    <!-- Distance marker pillars -->
{chr(10).join(marker_lines)}

    <!-- Washboard uneven stabilization track (x = 43.8 .. 54.2 m) -->
{chr(10).join(bump_lines)}

    <!-- Concentric bullseye targets -->
{target_xml}
  </worldbody>
</mujoco>
"""
    out_xml = SCENES_DIR / "fcs_stabilization_course.xml"
    out_xml.write_text(xml, encoding="utf-8")

    meta = {
        "scene_xml": str(out_xml),
        "board_half_m": BOARD_HALF_M,
        "ring_radii_m": RING_RADII_M,
        "targets": targets,
    }
    out_json = SCENES_DIR / "fcs_stabilization_course.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {out_xml}, {tex_png}, and {out_json} ({len(targets)} bullseye targets)")
    return meta


if __name__ == "__main__":
    generate_fcs_course()
