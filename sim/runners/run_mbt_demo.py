"""Unmanned MBT test footage in the Ops Compound.

The tank drives in through the west gate on the road with its main gun stabilised on HQ B, while a hostile quadrotor
circles overhead and the roof gun pod tracks it. It then stops and pivots 90 deg on the spot: the turret counter-
rotates and the gun stays on target. Insets: gunner sight (9 deg), gun pod camera. Everything moves through
actuators only (tracks, sprockets, servos); xfrc_applied / qfrc_applied stay zero.

  MUJOCO_GL=egl python sim/runners/run_mbt_demo.py out.mp4 [--seconds 32] [--fps 30]
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim.drones import QuadController, add_quadrotor  # noqa: E402
from sim.mbt import MBTController, add_mbt  # noqa: E402

SCENE = ROOT / "sim/mjcf/scenes/ops_compound.xml"
GUN_TARGET = np.array([0.75, 9.9, 4.4])     # HQ B, first-floor window, south face


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=36.0)
  ap.add_argument("--fps", type=int, default=30); ap.add_argument("--width", type=int, default=1280)
  ap.add_argument("--height", type=int, default=720)
  a = ap.parse_args()

  spec = mujoco.MjSpec.from_file(str(SCENE))
  add_mbt(spec, "mbt1", pos=(-66.0, 1.5, 0.0))
  add_quadrotor(spec, "hostile", pos=(-20.0, 20.0, 0.15))
  m = spec.compile(); d = mujoco.MjData(m)
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width); m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
  tank = MBTController(m, "mbt1"); uav = QuadController(m, "hostile")
  uav.goto((-30.0, 12.0, 22.0))
  tank.follow([(-50, 1.5), (-35, 0.5), (-24, 0.0)], speed=5.0)
  tank.aim_at(GUN_TARGET); tank.aim_sight((17.5, 18.0, 12.5))
  hull = m.body("mbt1/hull").id; hb = m.body("hostile/x2").id
  opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
  r = mujoco.Renderer(m, a.height, a.width); rs = mujoco.Renderer(m, 200, 320)
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                         f"{a.width}x{a.height}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-crf", "19", a.out], stdin=subprocess.PIPE)
  t_go = 1e9
  dt = m.opt.timestep; n_sub = max(1, round(1 / a.fps / dt)); k = 0
  cam = mujoco.MjvCamera(); events = set()
  for frame in range(int(a.seconds * a.fps)):
    for _ in range(n_sub):
      t = k * dt
      if t > 4.0 and "orbit" not in events:
        uav.orbit((-24.0, 4.0), 18.0, 20.0, omega=0.22); events.add("orbit")
      if t > 3.0:
        tank.aim_pod(d.xpos[hb])
      if t > 17.0 and "pivot" not in events and not tank.path:
        tank.drive(0.0, 0.32); events.add("pivot")
      if t > 22.5 and "back" not in events and "pivot" in events:
        tank.drive(0.0, -0.32); events.add("back")
      if "back" in events and "go" not in events:
        _, Rh = tank.pose(d)
        if math.atan2(Rh[1, 0], Rh[0, 0]) < math.radians(1.5):
          tank.drive(3.0, 0.0); events.add("go"); t_go = t
      if "go" in events and "halt" not in events and t > t_go + 5.0:
        tank.drive(0.0, 0.0); events.add("halt")
      tank.step(d); uav.step(d); mujoco.mj_step(m, d); k += 1
    t = k * dt; p, R = tank.pose(d); heading = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    # shots: tracking side shot, low front three-quarter, high orbit during the pivot, chase
    cam.lookat[:] = p + [0, 0, 1.0]
    if t < 9:
      cam.distance, cam.azimuth, cam.elevation = 14.0, heading + 95, -8
    elif t < 16:
      cam.distance, cam.azimuth, cam.elevation = 12.0, heading + 215, -6
    elif t < 28:
      cam.distance, cam.azimuth, cam.elevation = 20.0, 200 + 4 * (t - 16), -38
    else:
      cam.distance, cam.azimuth, cam.elevation = 17.0, heading + 150, -24
    r.update_scene(d, cam, opt); im = Image.fromarray(r.render())
    for i, (camname, label) in enumerate((("mbt1/cam_gunner", "GUNNER SIGHT 9 deg"), ("mbt1/cam_pod", "GUN POD EO/IR"))):
      rs.update_scene(d, camname, opt); inset = Image.fromarray(rs.render())
      dr_i = ImageDraw.Draw(inset); dr_i.line([(150, 100), (170, 100)], fill=(255, 60, 40)); dr_i.line([(160, 90), (160, 110)], fill=(255, 60, 40))
      dr_i.text((5, 4), label, fill=(255, 255, 255))
      x0 = a.width - 320 - 12; y0 = 12 + i * 212; im.paste(inset, (x0, y0))
      ImageDraw.Draw(im).rectangle([x0 - 1, y0 - 1, x0 + 320, y0 + 200], outline=(255, 255, 255))
    sen = tank.sensors(d); v = float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.body_jntadr[hull]]:][:2]))
    hud = (f"UMBT unmanned MBT test   t={t:5.1f}s   speed {v:4.1f} m/s   heading {heading:5.0f}   "
           f"turret {math.degrees(sen['enc_turret_yaw'][0]):5.0f}   gun {math.degrees(sen['enc_gun_pitch'][0]):4.1f}   "
           f"LRF {sen['laser_range'][0]:5.1f} m   pod {math.degrees(sen['enc_pod_pitch'][0]):4.0f} el")
    ImageDraw.Draw(im).text((12, 10), hud, fill=(255, 255, 255))
    susp = " ".join(f"{x:+.2f}" for x in [sen[f"susp_l{i}"][0] for i in range(6)])
    ImageDraw.Draw(im).text((12, 26), f"suspension L (rad): {susp}", fill=(230, 230, 230))
    ff.stdin.write(im.tobytes())
  ff.stdin.close(); ff.wait()
  # how well the stabiliser held the gun on target at the end
  gid = m.body("mbt1/gun").id; Rg = d.xmat[gid].reshape(3, 3); to_t = GUN_TARGET - d.xpos[gid]
  err = math.degrees(math.acos(np.clip(Rg[:, 0] @ to_t / np.linalg.norm(to_t), -1, 1)))
  print(f"final pos {p.round(2)}, heading {heading:.0f} deg, gun-to-target error {err:.2f} deg, "
        f"max |xfrc| {np.abs(d.xfrc_applied).max():.1f}, max |qfrc| {np.abs(d.qfrc_applied).max():.1f}")


if __name__ == "__main__":
  main()
