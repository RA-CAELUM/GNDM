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
