"""Ops Compound ISR demo: two Skydio X2 scouts map OPFOR positions for the commander's common operating picture.

The drones take off from the west base pad and fly only through their rotor actuators. uav1 circles headquarters B,
uav2 sweeps the south lot and then watches tower T. OPFOR are scripted placeholder figures (mocap bodies without
collision); some sit behind windows, one on the tower roof, two patrol the courtyard, one hides in the ISR-denied
underpass. Every 0.2 s each drone camera runs the detection model (frustum, range, line of sight) and the COP fuses
the reports into tracks.

Output: a 2x2 MP4 (chase camera on uav1 | uav1 forward feed with detection boxes | uav2 forward feed | COP).

  MUJOCO_GL=egl python sim/runners/run_ops_compound_demo.py out.mp4 [--seconds 60] [--fps 20]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim.drones import QuadController, add_quadrotor, gimbal_pose  # noqa: E402
from sim.isr import COP, DetectionModel, Target, camera_ground_footprint  # noqa: E402

XML = ROOT / "sim/mjcf/scenes/ops_compound.xml"
SEM = ROOT / "sim/mjcf/data/ops_compound_semantic.json"
PW, PH = 640, 360

# OPFOR placeholders: id -> list of waypoints (feet position); one waypoint = static
OPFOR = {
  "r_B_window": [(0.75, 19.0, 6.0)],
  "r_T_roof": [(17.0, 18.6, 12.0)],
  "r_court_1": [(-3.0, -7.0, 0.0), (8.0, -7.0, 0.0)],
  "r_court_2": [(2.0, -10.0, 0.0), (2.0, -4.0, 0.0)],
  "r_C_bay": [(-18.0, -21.5, 0.0)],
  "r_underpass": [(34.0, -10.0, 0.0)],
  "r_A_inside": [(-24.0, 12.5, 0.0)],
  "r_east_yard": [(36.0, 15.0, 0.0), (36.0, 28.0, 0.0)],
}


def add_opfor(spec: mujoco.MjSpec):
  for name, wps in OPFOR.items():
    b = spec.worldbody.add_body(name=name, mocap=True, pos=wps[0])
    kw = dict(contype=0, conaffinity=0, rgba=(0.75, 0.15, 0.12, 1))
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.2, 0.55, 0), pos=(0, 0, 0.85), **kw)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.13, 0, 0), pos=(0, 0, 1.62), **kw)


def opfor_pos(wps, t, speed=1.2):
  if len(wps) == 1:
    return np.array(wps[0], float)
  a, b = np.array(wps[0], float), np.array(wps[1], float)
  L = np.linalg.norm(b - a); s = (t * speed) % (2 * L); s = s if s < L else 2 * L - s
  return a + (b - a) * s / L


FOVY = 70.0


def project(pose, p):
  cp, R = pose; rel = R.T @ (p - cp)
  depth = -rel[2]
  if depth < 0.5:
    return None
  ty = math.tan(math.radians(FOVY) / 2); tx = ty * PW / PH
  u = PW / 2 + rel[0] / depth / tx * PW / 2; v = PH / 2 - rel[1] / depth / ty * PH / 2
  h = 1.8 / depth / (2 * ty) * PH
  return u, v, h


def feed(r, m, d, uav, label, hits):
  """Render the stabilised gimbal view (free camera placed on the gimbal pose) and draw the detection boxes."""
  pose = gimbal_pose(m, d, uav); cp, R = pose; fwd = -R[:, 2]
  cam = mujoco.MjvCamera(); cam.distance = 1.0; cam.lookat[:] = cp + fwd
  cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0])); cam.elevation = math.degrees(math.asin(fwd[2]))
  r.update_scene(d, cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
  for tgt_pos, conf in hits:
    pr = project(pose, tgt_pos)
    if pr is None:
      continue
    u, v, h = pr; h = max(h, 8); w = h * 0.45
    dr.rectangle([u - w, v - h * 0.55, u + w, v + h * 0.45], outline=(255, 60, 40), width=2)
    dr.text((u - w, v - h * 0.55 - 11), f"OPFOR {conf:.2f}", fill=(255, 80, 60))
  dr.text((6, 4), label, fill=(255, 255, 255))
  return im


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=60.0)
  ap.add_argument("--fps", type=int, default=20)
  a = ap.parse_args()

  sem = json.loads(SEM.read_text())
  spec = mujoco.MjSpec.from_file(str(XML))
  add_quadrotor(spec, "uav1", pos=(-55.0, -9.0, 0.15)); add_quadrotor(spec, "uav2", pos=(-53.0, -9.0, 0.15))
  add_opfor(spec)
  m = spec.compile(); d = mujoco.MjData(m)
  m.vis.global_.fovy = FOVY; m.vis.map.znear = 0.002
  mocap = {n: m.body_mocapid[m.body(n).id] for n in OPFOR}
  u1, u2 = QuadController(m, "uav1"), QuadController(m, "uav2")
  u1.goto((-55, -9, 22)); u2.goto((-53, -9, 28))
  plan = [(6.0, lambda: u1.path([(-30, 0, 22), (-12, 0, 22)], speed=8)),
          (16.0, lambda: u1.orbit((-1, 15), 20.0, 20.0, omega=0.18)),
          (7.0, lambda: u2.path([(-35, -25, 28), (-10, -30, 28), (15, -20, 28), (20, -2, 28)], speed=9)),
          (30.0, lambda: u2.orbit((17.5, 17.0), 22.0, 26.0, omega=0.15))]
  gim = lambda u: (lambda dd: gimbal_pose(m, dd, u))
  sensors = [DetectionModel(m, f"{u}/{c}", f"{u}/x2", max_range=70.0, denied_zones=sem["denied_zones"], seed=i,
                            pose_fn=gim(u) if c == "cam_fwd" else None)
             for i, (u, c) in enumerate([("uav1", "cam_fwd"), ("uav1", "cam_down"), ("uav2", "cam_fwd"),
                                         ("uav2", "cam_down")])]
  cop = COP(SEM)
  targets = [Target(n, "red", body=n) for n in OPFOR]
  r = mujoco.Renderer(m, PH, PW)
  chase = mujoco.MjvCamera()
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                         f"{2 * PW}x{2 * PH}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-crf", "20", a.out], stdin=subprocess.PIPE)
  dt = m.opt.timestep; n_sub = max(1, round(1 / a.fps / dt)); det_every = max(1, round(0.2 / dt))
  last_hits = {"uav1/cam_fwd": [], "uav2/cam_fwd": []}
  k = 0; seen = set()
  for frame in range(int(a.seconds * a.fps)):
    for _ in range(n_sub):
      t = k * dt
      for tp, fn in list(plan):
        if t >= tp:
          fn(); plan.remove((tp, fn))
      for n, wps in OPFOR.items():
        d.mocap_pos[mocap[n]] = opfor_pos(wps, t)
      u1.step(d); u2.step(d); mujoco.mj_step(m, d); k += 1
      if k % det_every == 0:
        reps = []
        for s in sensors:
          rs = s.sense(d, targets, t); reps += rs
          if s.camera in last_hits:
            last_hits[s.camera] = [(d.xpos[m.body(x.target).id] + [0, 0, 0.9], x.conf) for x in rs]
        seen |= {x.target for x in reps}
        cop.update(reps, t)
    for name, c in (("uav1", u1), ("uav2", u2)):
      p, R, v, _ = c.state(d)
      cop.drones[name] = {"pos": p.tolist(), "alt": float(p[2]), "batt": 100 * c.battery_wh / 66.0,
                          "fov": [tuple(x) for x in camera_ground_footprint(d, m, f"{name}/cam_fwd",
                                                                           pose=gimbal_pose(m, d, name))]}
    p1, R1, _, _ = u1.state(d)
    chase.lookat[:] = p1; chase.distance = 3.2; chase.elevation = -15
    chase.azimuth = math.degrees(math.atan2(R1[1, 0], R1[0, 0])) + 25
    r.update_scene(d, chase); a_im = Image.fromarray(r.render())
    ImageDraw.Draw(a_im).text((6, 4), f"Skydio X2 uav1  t={k * dt:5.1f}s  alt {p1[2]:.0f} m", fill=(255, 255, 255))
    b_im = feed(r, m, d, "uav1", "uav1 gimbal EO/IR", last_hits["uav1/cam_fwd"])
    c_im = feed(r, m, d, "uav2", "uav2 gimbal EO/IR", last_hits["uav2/cam_fwd"])
    cop_raw = cop.render(size=PW); sc = min(PW / cop_raw.width, PH / cop_raw.height)
    cop_raw = cop_raw.resize((int(cop_raw.width * sc), int(cop_raw.height * sc)))
    cop_im = Image.new("RGB", (PW, PH), (24, 28, 26)); cop_im.paste(cop_raw, ((PW - cop_raw.width) // 2, 0))
    canvas = Image.new("RGB", (2 * PW, 2 * PH))
    for im, xy in ((a_im, (0, 0)), (b_im, (PW, 0)), (c_im, (0, PH)), (cop_im, (PW, PH))):
      canvas.paste(im, xy)
    ff.stdin.write(canvas.tobytes())
  ff.stdin.close(); ff.wait()
  print(f"tracks {len(cop.tracks)}  OPFOR seen {sorted(seen)}  missed {sorted(set(OPFOR) - seen)}")
  print(f"max |xfrc_applied| {np.abs(d.xfrc_applied).max():.1f}  max |qfrc_applied| {np.abs(d.qfrc_applied).max():.1f}")
  json.dump(cop.to_dict(), open(Path(a.out).with_suffix(".cop.json"), "w"), indent=1)


if __name__ == "__main__":
  main()
