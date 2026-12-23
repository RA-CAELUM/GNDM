"""Weapon props for manipulation training, built from the per-weapon folders in sim/assets/<id>/.

Each folder holds specs.yaml (G1-scaled mass, centre of mass, inertia, landmarks; frame origin = main grip, +X toward
the muzzle, +Z up) and the converted OBJ parts. The prop is one rigid body with explicit inertia from the specs; every
OBJ part is both a visual geom and a collision geom (MuJoCo collides meshes through their convex hulls, so each
low-poly part becomes one convex piece).
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import mujoco
import yaml

_REPO = Path(__file__).resolve().parents[3]
WEAPON_DIR = _REPO / "sim" / "assets"


def weapon_specs(wid: str) -> dict:
  return yaml.safe_load((WEAPON_DIR / wid / "specs.yaml").read_text())


def get_weapon_spec(wid: str, body_name: str = "weapon", lying_on_side: bool = True,
                    friction: tuple[float, float, float] = (1.0, 0.01, 0.001)) -> mujoco.MjSpec:
  """Free-floating weapon prop. lying_on_side rotates the geometry 90 deg about +X so the body's upright frame is
  the weapon lying flat on its left side (a yaw-only spawn then drops it in a stable pose)."""
  s = weapon_specs(wid)
  p = s["physics"]
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=body_name)
  body.add_freejoint(name=f"{body_name}_joint")
  q = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0) if lying_on_side else (1.0, 0.0, 0.0, 0.0)
  com = p["center_of_mass_m"]
  if lying_on_side:  # rotate the CoM / inertia axes with the geometry (90 deg about X: y -> z, z -> -y)
    com = [com[0], -com[2], com[1]]
    I = p["diag_inertia_kgm2"]
    inertia = [I[0], I[2], I[1]]
  else:
    inertia = p["diag_inertia_kgm2"]
  body.explicitinertial = True
  body.mass = float(p["mass_kg"])
  body.ipos = com
  body.inertia = inertia
  parts = sorted(glob.glob(str(WEAPON_DIR / wid / f"{wid}_part_*.obj")))
  if not parts:
    raise FileNotFoundError(f"no OBJ parts for weapon {wid}")
  for i, f in enumerate(parts):
    mesh = spec.add_mesh(name=f"{body_name}_m{i}", file=f)
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=f"{body_name}_vis{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, quat=q,
                  contype=0, conaffinity=0, group=2, density=0.0, rgba=(0.18, 0.18, 0.2, 1.0))
    body.add_geom(name=f"{body_name}_col{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, quat=q,
                  group=3, density=0.0, condim=4, friction=friction, rgba=(0.5, 0.5, 0.5, 0.0))
  return spec


def lying_half_thickness(wid: str) -> float:
  """Half of the weapon's Y extent (its thickness when lying on its side)."""
  p = weapon_specs(wid)["physics"]
  return 0.5 * (p["bbox_max_m"][1] - p["bbox_min_m"][1])


def lying_min_z(wid: str) -> float:
  """Lowest point (body frame) when lying on its side: the rotated -Y extent."""
  p = weapon_specs(wid)["physics"]
  return -p["bbox_max_m"][1]


# ---------------------------------------------------------------------------------------------------------------------
# Box-magazine weapons: separate gun + magazine with box-decomposed collision (sim/assets/build_magwells.py)
#
# MuJoCo collides meshes through their convex hulls, so a receiver's hull fills its own magwell. These builders keep
# the original meshes as visuals only and collide with boxes: the gun's voxel boxes have the well carved out, wall and
# stop boxes line the well, and the magazine is two boxes. Collision bits: robot / table / floor = 1 / 1; gun boxes
# (contype 4, conaffinity 1) touch the hand but not the magazine; walls (8 / 1) touch both; magazine (2 / 9).
# ---------------------------------------------------------------------------------------------------------------------

MAG_WEAPONS = ("m4a1", "sig_mcx_spear", "gd_rm277", "glock_17", "glock_34")


def magwell(wid: str) -> dict:
  return yaml.safe_load((WEAPON_DIR / wid / "magwell.yaml").read_text())


def _mat2quat(R) -> tuple[float, float, float, float]:
  import numpy as np
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
  return tuple(float(x) for x in q)


def magazine_mass(wid: str) -> float:
  """G1-scaled loaded magazine mass (kg): rifles 0.25, pistols 0.12."""
  return 0.12 if weapon_specs(wid).get("category") == "pistol" else 0.25


def magazine_bottom_c(wid: str) -> float:
  """Lowest point of the magazine along its own axis (magazine frame, origin at the seat; negative)."""
  return min(b["center"][2] - b["half"][2] for b in magwell(wid)["magazine_boxes"])


def magazine_grasp_c(wid: str) -> float:
  """Axial coordinate of the grasp point: middle of the part that stays outside the well when seated."""
  mw = magwell(wid)
  return 0.5 * (-mw["well_depth_m"] + magazine_bottom_c(wid))


def get_gun_mount_spec(wid: str, body_name: str = "gun") -> mujoco.MjSpec:
  """Fixed gun (no joint; mjlab mocap-wraps it) in the weapon frame: original meshes as visuals (magazine parts
  removed), box collision with the magwell carved out, wall + stop boxes, and a 'seat' site (magazine frame when
  seated: origin at the top of the seated magazine, z = insertion axis)."""
  import numpy as np
  mw = magwell(wid)
  seat = np.array(mw["seat_m"]); R = np.array(mw["frame_R"]); qR = _mat2quat(R)
  skip = set(mw["magazine_parts"]) | set(mw["exclude_parts"])
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=body_name)
  body.explicitinertial = True; body.mass = float(weapon_specs(wid)["physics"]["mass_kg"]); body.inertia = (0.01,) * 3
  parts = sorted(glob.glob(str(WEAPON_DIR / wid / f"{wid}_part_*.obj")))
  for i, f in enumerate(parts):
    if i in skip:
      continue
    m = spec.add_mesh(name=f"{body_name}_m{i}", file=f)
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=f"{body_name}_vis{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m.name, contype=0,
                  conaffinity=0, group=2, density=0.0, rgba=(0.18, 0.18, 0.2, 1.0))
  for k, b in enumerate(mw["gun_boxes"]):
    body.add_geom(name=f"{body_name}_box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=b["center"], size=b["half"],
                  contype=4, conaffinity=1, condim=4, group=3, density=0.0, friction=(1.0, 0.01, 0.001),
                  rgba=(0.35, 0.6, 0.9, 0.0))
  for w in mw["magwell_walls"]:
    body.add_geom(name=f"{body_name}_{w['name']}", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=tuple(seat + R @ np.array(w["center"])), quat=qR, size=w["half"], contype=8, conaffinity=1,
                  condim=3, group=3, density=0.0, friction=(0.3, 0.005, 0.0001), rgba=(1.0, 0.55, 0.1, 0.0))
  body.add_site(name="seat", pos=tuple(seat), quat=qR, size=(0.004,) * 3)
  return spec


def get_magazine_spec(wid: str, body_name: str = "magazine") -> mujoco.MjSpec:
  """Free magazine whose body frame is the magazine frame (origin = seat point when seated, z = insertion axis).
  Original mesh parts as visuals, two collision boxes; a 'grip' site at the middle of the part outside the well."""
  import numpy as np
  mw = magwell(wid)
  seat = np.array(mw["seat_m"]); R = np.array(mw["frame_R"])
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name=body_name)
  body.add_freejoint(name=f"{body_name}_joint")
  parts = sorted(glob.glob(str(WEAPON_DIR / wid / f"{wid}_part_*.obj")))
  for i in mw["magazine_parts"]:
    m = spec.add_mesh(name=f"{body_name}_m{i}", file=parts[i])
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(name=f"{body_name}_vis{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m.name,
                  pos=tuple(-(R.T @ seat)), quat=_mat2quat(R.T), contype=0, conaffinity=0, group=2, density=0.0,
                  rgba=(0.25, 0.25, 0.27, 1.0))
  boxes = mw["magazine_boxes"]
  for k, b in enumerate(boxes):
    body.add_geom(name=f"{body_name}_box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=b["center"], size=b["half"],
                  contype=2, conaffinity=9, condim=4, group=3, density=0.0, friction=(1.0, 0.01, 0.001),
                  rgba=(0.2, 0.9, 0.3, 0.0))
  # explicit inertia: solid box over the magazine's extent
  lo = np.min([np.array(b["center"]) - b["half"] for b in boxes], 0); hi = np.max([np.array(b["center"]) + b["half"]
                                                                                for b in boxes], 0)
  ext = hi - lo; mass = magazine_mass(wid)
  body.explicitinertial = True; body.mass = mass; body.ipos = tuple(0.5 * (lo + hi))
  body.inertia = tuple(mass / 12.0 * (ext[[1, 0, 0]] ** 2 + ext[[2, 2, 1]] ** 2))
  body.add_site(name="grip", pos=(boxes[0]["center"][0], boxes[0]["center"][1], magazine_grasp_c(wid)),
                size=(0.004,) * 3)
  return spec
