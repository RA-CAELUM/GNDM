"""Breach footage in the Ops Compound: RPG and grenade strikes on pre-cut masonry walls, watched by a Skydio X2.

Scene: sim/mjcf/scenes/ops_compound_breach.xml (make_breachable.py). Destruction only releases welds; debris is
pushed by the blast's contact shock (kinematic spheres) and then falls under gravity; xfrc_applied / qfrc_applied
stay zero. A drone orbits overhead and its gimbal feed is shown picture-in-picture.

  MUJOCO_GL=egl python sim/runners/run_breach_demo.py out.mp4 [--fps 30] [--width 1280 --height 720]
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
from sim.destructibles import BlastRig, DestructionSystem, add_blast_rig  # noqa: E402
from sim.drones import QuadController, add_quadrotor, gimbal_pose  # noqa: E402

SCENE = ROOT / "sim/mjcf/scenes/ops_compound_breach.xml"

# (time s, kind, launch point, impact point); grenades are dropped at the impact point
STRIKES = [
  (2.0, "rpg", (-4.0, -6.0, 1.6), (-4.0, 9.85, 1.3)),     # HQ B, ground floor, south wall
  (6.5, "rpg", (-1.0, -6.0, 2.0), (-1.0, 9.85, 4.0)),     # HQ B, first floor
  (11.0, "grenade", None, (16.0, 20.5, 0.15)),            # tower T, against the north wall
  (14.5, "rpg", (16.0, 34.0, 2.5), (16.0, 20.15, 3.6)),   # tower T, first floor north wall
]
# shots: (start s, camera position, look-at)
SHOTS = [
  (0.0, (-9.0, -5.5, 3.2), (-2.5, 10.0, 2.6)),
  (10.0, (23.0, 31.0, 4.0), (16.0, 20.0, 2.6)),
]


class Particles:
  """Screen-space blast effects (fire, smoke, dust): 3D particles drawn as soft sprites over the render, hidden
  where the depth buffer says a wall is in front. Visual only; they never touch the physics."""

  def __init__(self, seed=0):
    self.rng = np.random.default_rng(seed); self.p = []
    yy, xx = np.mgrid[-32:32, -32:32] / 32.0
    self.sprite = np.exp(-3.0 * (xx ** 2 + yy ** 2)).astype(np.float32)

  def spawn(self, c, kind, outward):
    c = np.asarray(c, float); o = np.zeros(3) if outward is None else np.asarray(outward, float)
    big = kind == "rpg"
    def rnd_dir():
      v = self.rng.normal(size=3); v /= np.linalg.norm(v); v[2] = abs(v[2]) * 0.8 + 0.1; return v + 1.2 * o
    for _ in range(40 if big else 25):     # fireball
      self.p.append(dict(x=c.copy(), v=rnd_dir() * self.rng.uniform(4, 11), t=0.0, life=self.rng.uniform(0.25, 0.6),
                         s0=0.35, s1=self.rng.uniform(1.0, 1.8) * (1.2 if big else 0.9), kind="fire"))
    for _ in range(45 if big else 30):     # smoke
      self.p.append(dict(x=c + self.rng.normal(0, 0.3, 3), v=rnd_dir() * self.rng.uniform(0.8, 3.0), t=0.0,
                         life=self.rng.uniform(3.5, 7.0), s0=0.6, s1=self.rng.uniform(2.5, 4.0), kind="smoke",
                         g=self.rng.uniform(0.28, 0.45)))
    for _ in range(30):                    # dust along the ground
      v = self.rng.normal(size=3); v[2] = 0.15; v /= np.linalg.norm(v)
      self.p.append(dict(x=np.array([c[0], c[1], 0.3]) + self.rng.normal(0, 0.4, 3) * [1, 1, 0], v=v * self.rng.uniform(2, 5),
                         t=0.0, life=self.rng.uniform(2.0, 4.5), s0=0.5, s1=self.rng.uniform(1.8, 3.0), kind="dust"))

  def step(self, dt):
    for q in self.p:
      q["t"] += dt; q["x"] = q["x"] + q["v"] * dt; q["v"] = q["v"] * math.exp(-2.5 * dt)
      if q["kind"] == "smoke":
        q["v"][2] += 0.35 * dt
    self.p = [q for q in self.p if q["t"] < q["life"]]

  def draw(self, rgb, depth, cam_pos, R, fovy):
    """R: columns right, up, back (camera looks along -back)."""
    H, W = depth.shape; f = (H / 2) / math.tan(math.radians(fovy) / 2)
    out = rgb.astype(np.float32) / 255.0
    items = []
    for q in self.p:
      rel = R.T @ (q["x"] - cam_pos); z = -rel[2]
      if z < 0.5:
        continue
      items.append((z, q, W / 2 + f * rel[0] / z, H / 2 - f * rel[1] / z))
    for z, q, u, v in sorted(items, key=lambda it: -it[0]):
      a = q["t"] / q["life"]; size = q["s0"] + (q["s1"] - q["s0"]) * (1 - (1 - a) ** 2)
      rad = int(min(400, f * size / z));
      if rad < 2:
        continue
      if q["kind"] == "fire":
        heat = 1 - a; col = np.array([1.0, 0.42 + 0.4 * heat, 0.08 + 0.25 * heat ** 3]); alpha = 0.45 * (1 - a) ** 0.7
      elif q["kind"] == "smoke":
        col = np.full(3, q["g"]) * [1, 0.98, 0.95]; alpha = 0.33 * min(1, q["t"] / 0.3) * (1 - a)
      else:
        col = np.array([0.55, 0.5, 0.42]); alpha = 0.28 * (1 - a)
      x0, x1, y0, y1 = int(u) - rad, int(u) + rad, int(v) - rad, int(v) + rad
      cx0, cx1, cy0, cy1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
      if cx0 >= cx1 or cy0 >= cy1:
        continue
      spr = np.asarray(Image.fromarray(self.sprite).resize((x1 - x0, y1 - y0), Image.BILINEAR))
      spr = spr[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] * alpha
      spr = spr * (depth[cy0:cy1, cx0:cx1] > z - size * 0.5)          # hidden behind nearer geometry
      reg = out[cy0:cy1, cx0:cx1]
      if q["kind"] == "fire":
        reg += spr[..., None] * col                                    # additive glow
      else:
        reg[:] = reg * (1 - spr[..., None]) + spr[..., None] * col
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def cam_frame(pos, look):
  fwd = np.asarray(look, float) - np.asarray(pos, float); fwd /= np.linalg.norm(fwd)
  right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
  return np.stack([right, up, -fwd], 1)


def add_rocket(spec):
  b = spec.worldbody.add_body(name="rocket", mocap=True, pos=(0, 0, -400))
  b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.05, 0.35, 0), quat=(0.7071, 0, 0.7071, 0),
             rgba=(0.25, 0.27, 0.2, 1), contype=0, conaffinity=0)
  b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.12, 0, 0), pos=(-0.45, 0, 0), rgba=(1, 0.75, 0.3, 0.9),
             contype=0, conaffinity=0)


def free_cam(pos, look):
  cam = mujoco.MjvCamera(); v = np.asarray(look, float) - np.asarray(pos, float); dist = np.linalg.norm(v)
  cam.lookat[:] = look; cam.distance = dist
  cam.azimuth = math.degrees(math.atan2(v[1], v[0])); cam.elevation = math.degrees(math.asin(v[2] / dist))
  return cam


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--fps", type=int, default=30)
  ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
  ap.add_argument("--seconds", type=float, default=20.0)
  a = ap.parse_args()

  if not SCENE.exists():
    from sim.mjcf.make_breachable import DEFAULT_WALLS, make_breachable
    make_breachable(ROOT / "sim/mjcf/scenes/ops_compound.xml", SCENE, DEFAULT_WALLS)
  spec = mujoco.MjSpec.from_file(str(SCENE))
  add_blast_rig(spec, n_fx=0); add_rocket(spec)
  add_quadrotor(spec, "uav1", pos=(-20.0, 0.0, 0.15))
  m = spec.compile(); d = mujoco.MjData(m)
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width); m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
  dest = DestructionSystem.from_model(m); rig = BlastRig(m)
  uav = QuadController(m, "uav1"); uav.goto((-12.0, 0.0, 24.0))
  rocket = m.body_mocapid[m.body("rocket").id]
  r = mujoco.Renderer(m, a.height, a.width); rd = mujoco.Renderer(m, a.height, a.width); rd.enable_depth_rendering()
  rp = mujoco.Renderer(m, 216, 384); rpd = mujoco.Renderer(m, 216, 384); rpd.enable_depth_rendering()
  fx = Particles()
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                         f"{a.width}x{a.height}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-crf", "18", a.out], stdin=subprocess.PIPE)
  dt = m.opt.timestep; t = 0.0; fired = set(); log = []
  blast_times = [s[0] for s in STRIKES]
  orbit_set = False
  while t < a.seconds:
    slow = any(0.0 <= t - bt < 1.2 for bt in blast_times)
    frame_dt = 1.0 / a.fps / (3.0 if slow else 1.0)
    t_next = t + frame_dt
    while t < t_next:
      if not orbit_set and t > 6.0:
        uav.orbit((6.0, 15.0), 26.0, 26.0, omega=0.12); orbit_set = True
      for i, (ts, kind, launch, hit) in enumerate(STRIKES):
        if kind == "rpg" and launch is not None and ts - 0.35 <= t < ts:   # rocket in flight (~0.35 s)
          f = (t - (ts - 0.35)) / 0.35; L, H = np.array(launch), np.array(hit)
          d.mocap_pos[rocket] = L + (H - L) * f
          v = H - L; yaw = math.atan2(v[1], v[0]); pitch = -math.atan2(v[2], np.linalg.norm(v[:2]))
          q = np.zeros(4); mujoco.mju_euler2Quat(q, np.array([0.0, pitch, yaw]), "xyz"); d.mocap_quat[rocket] = q
        if i not in fired and t >= ts:
          fired.add(i); d.mocap_pos[rocket] = (0, 0, -400); mujoco.mj_kinematics(m, d)
          direction = None if launch is None else np.array(hit) - np.array(launch)
          res = dest.explode(d, hit, kind, rig=rig, direction=direction)
          fx.spawn(hit, kind, None if direction is None else -np.asarray(direction) / np.linalg.norm(direction))
          log.append((round(t, 2), kind, res))
      uav.step(d); rig.step(d, dt); mujoco.mj_step(m, d); dest.step(d, dt); t += dt
    shot = [s for s in SHOTS if s[0] <= t][-1]
    k = t - shot[0]; pos = np.array(shot[1]) + np.array([0.18 * k, -0.05 * k, 0.03 * k])   # slow dolly
    fx.step(frame_dt)
    fov = m.vis.global_.fovy
    cam = free_cam(pos, shot[2]); r.update_scene(d, cam); rd.update_scene(d, cam)
    im = Image.fromarray(fx.draw(r.render(), rd.render(), pos, cam_frame(pos, shot[2]), fov))
    gp, gR = gimbal_pose(m, d, "uav1"); fwd = -gR[:, 2]
    pc = free_cam(gp, gp + fwd); rp.update_scene(d, pc); rpd.update_scene(d, pc)
    pip = Image.fromarray(fx.draw(rp.render(), rpd.render(), gp, cam_frame(gp, gp + fwd), fov))
    im.paste(pip, (a.width - 384 - 16, 16)); dr = ImageDraw.Draw(im)
    dr.rectangle([a.width - 384 - 17, 15, a.width - 15, 16 + 216], outline=(255, 255, 255))
    dr.text((a.width - 384 - 10, 20), "Skydio X2 gimbal", fill=(255, 255, 255))
    dr.text((14, 12), f"Ops Compound breach  t={t:5.2f}s" + ("   3x slow motion" if slow else ""), fill=(255, 255, 255))
    ff.stdin.write(im.tobytes())
  ff.stdin.close(); ff.wait()
  s = dest.summary()["destructibles"].get("brick", {})
  print("strikes", log)
  print(f"bricks destroyed {s.get('destroyed')} / {s.get('total')}; "
        f"max |xfrc_applied| {np.abs(d.xfrc_applied).max():.1f}, max |qfrc_applied| {np.abs(d.qfrc_applied).max():.1f}")


if __name__ == "__main__":
  main()
