"""Render overview stills of the Ops Compound (README / paper figures).

  MUJOCO_GL=egl python sim/mjcf/render_ops_compound.py OUT_DIR [--xml sim/mjcf/scenes/ops_compound.xml]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import PIL.Image

VIEWS = {  # name: (lookat, distance, azimuth, elevation)
  "aerial": ((0, 0, 0), 105, 225, -48),
  "top": ((0, 0, 0), 95, 270, -89),
  "hq_b": ((-1, 15, 4), 26, 240, -22),
  "tower_t": ((17.5, 17, 6), 22, 300, -18),
  "warehouse_c": ((-10, -20, 2), 30, 160, -30),
  "underpass": ((34, -10, 1.5), 20, 200, -20),
  "courtyard": ((2, -7, 0.5), 22, 250, -30),
}


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--xml", default="sim/mjcf/scenes/ops_compound.xml")
  ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
  a = ap.parse_args()
  m = mujoco.MjModel.from_xml_path(a.xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width); m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
  m.vis.map.zfar = 400
  r = mujoco.Renderer(m, a.height, a.width); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
  for name, (look, dist, az, el) in VIEWS.items():
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = dist; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam); PIL.Image.fromarray(r.render()).save(out / f"{name}.png")
  print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
  main()
