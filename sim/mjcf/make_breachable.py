"""Turn chosen walls of a generated scene into breachable masonry for destruction footage.

Every box geom of the world body whose name starts with one of the given prefixes is replaced by a staggered grid of
pre-cut chunks (about 0.5 m x 0.4 m, full wall thickness). Each chunk is a free body named `dst_brick_<n>`, held in
place by a weld to the world (`dst_brick_<n>_weld`) with its weight carried by gravity compensation; `sim/destructibles.py` releases the weld when the chunk's
damage runs out or when it loses its support, and from then on MuJoCo simulates it like any other rigid body.

The output is a separate scene: hundreds of welded bodies are fine for offline footage on the CPU, but too heavy for
GPU training, which keeps using the plain scene.

  python sim/mjcf/make_breachable.py [--src sim/mjcf/scenes/ops_compound.xml] \
      [--out sim/mjcf/scenes/ops_compound_breach.xml] [--walls B_f0_south B_f1_south T_f0_north ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "sim/mjcf/scenes"
DEFAULT_WALLS = ["B_f0_south", "B_f1_south", "T_f0_north", "T_f1_north", "D_f0_north"]
CHUNK_L, CHUNK_H, GAP = 0.5, 0.4, 0.004
DENSITY = 1800.0   # kg/m^3, hollow-block masonry


def _cuts(length: float, size: float, offset: float) -> list[float]:
  """Cut positions along [0, length] every `size`, shifted by `offset` (running bond), no sliver below size/3."""
  xs = [0.0]
  x = offset if offset > 1e-6 else size
  while x < length - size / 3:
    if x > size / 3:
      xs.append(x)
    x += size
  xs.append(length)
  return xs


def make_breachable(src: Path, out: Path, walls: list[str]) -> int:
  spec = mujoco.MjSpec.from_file(str(src))
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  victims = [g for g in spec.worldbody.geoms
             if g.type == mujoco.mjtGeom.mjGEOM_BOX and g.name and any(g.name.startswith(w + "_") for w in walls)]
  n = 0
  for g in victims:
    gid = model.geom(g.name).id
    c, R, (hl, ht, hh) = data.geom_xpos[gid].copy(), data.geom_xmat[gid].reshape(3, 3).copy(), model.geom_size[gid]
    if hl < ht:   # make the local x axis the long horizontal one
      R = R @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float); hl, ht = ht, hl
    material = g.material
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.reshape(-1))
    spec.delete(g)
    zs = _cuts(2 * hh, CHUNK_H, 0.0)
    for row in range(len(zs) - 1):
      xs = _cuts(2 * hl, CHUNK_L, CHUNK_L / 2 if row % 2 else 0.0)
      for col in range(len(xs) - 1):
        lx = (xs[col] + xs[col + 1]) / 2 - hl; lz = (zs[row] + zs[row + 1]) / 2 - hh
        sx = (xs[col + 1] - xs[col]) / 2 - GAP / 2; sz = (zs[row + 1] - zs[row]) / 2 - GAP / 2
        if sx < 0.03 or sz < 0.03:
          continue
        name = f"dst_brick_{n:04d}"
        # gravcomp: an intact chunk is carried by the wall, not hanging on its (soft) weld; released chunks get
        # body_gravcomp = 0 from sim/destructibles.py and fall under full gravity
        b = spec.worldbody.add_body(name=name, pos=c + R @ np.array([lx, 0.0, lz]), quat=q, gravcomp=1.0)
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(sx, ht, sz), material=material,
                   mass=DENSITY * 8 * sx * ht * sz, friction=(0.9, 0.005, 0.0001))
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name=f"{name}_weld",
                          name1=name, solref=(0.004, 1.0), solimp=(0.99, 0.999, 0.001, 0.5, 2),
                          data=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0])   # relpose from qpos0
        n += 1
  # Clean overlaps: trim (window jambs, sill ledges) cut by a chunk is removed; a chunk that runs into structure
  # (a perpendicular wall at a corner, a slab) goes back to being a static block.
  for _ in range(3):
    m2 = spec.compile(); d2 = mujoco.MjData(m2); mujoco.mj_forward(m2, d2)
    trim, frozen = set(), set()
    for i in range(d2.ncon):
      c = d2.contact[i]
      if c.dist > -1e-4:
        continue
      for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
        ba, bb = m2.geom_bodyid[ga], m2.geom_bodyid[gb]
        if m2.body(ba).name.startswith("dst_brick_") and bb == 0:
          if np.prod(m2.geom_size[gb]) < 0.01:
            trim.add(m2.geom(gb).name)
          else:
            frozen.add(m2.body(ba).name)
      if m2.body(m2.geom_bodyid[c.geom1]).name.startswith("dst_brick_") and \
         m2.body(m2.geom_bodyid[c.geom2]).name.startswith("dst_brick_"):
        frozen.add(m2.body(m2.geom_bodyid[c.geom1]).name)
    if not trim and not frozen:
      break
    for g in list(spec.worldbody.geoms):
      if g.name in trim:
        spec.delete(g)
    for bname in frozen:
      bid = m2.body(bname).id; gid = m2.body_geomadr[bid]
      b = spec.body(bname)
      spec.worldbody.add_geom(name=bname.replace("dst_brick_", "brick_static_"), type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=m2.geom_size[gid], pos=d2.xpos[bid], quat=d2.xquat[bid],
                              material=b.geoms[0].material)
      spec.delete(spec.equality(f"{bname}_weld")); spec.delete(b)
      n -= 1
  spec.compile()
  out.write_text(spec.to_xml())
  return n


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", default=str(SCENES / "ops_compound.xml"))
  ap.add_argument("--out", default=str(SCENES / "ops_compound_breach.xml"))
  ap.add_argument("--walls", nargs="+", default=DEFAULT_WALLS)
  a = ap.parse_args()
  n = make_breachable(Path(a.src), Path(a.out), a.walls)
  print(f"wrote {a.out}: {n} breachable chunks in {', '.join(a.walls)}")


if __name__ == "__main__":
  main()
