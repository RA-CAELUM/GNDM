"""Magwell demo + check: original meshes as visuals, box decomposition as collision (from build_magwells.py).

Test rig, no robot: the gun sits on an actuated hinge about its muzzle axis. Phases:
  1. gun inverted (magwell up), magazine dropped above the well under gravity -> slides down the walls and seats
  2. latch: when the magazine is within tolerance of the seat, a weld (the magazine catch) engages
  3. rig rotates the gun upright -> the latch holds the magazine in
  4. release pressed -> weld off, magazine drops out under gravity
Run B drops a misaligned magazine (lateral offset + tilt) that must NOT seat.

Renders visual (left) and collision (right) side by side to an MP4. Usage:
  python magwell_demo.py OUT.mp4 m4a1 glock_17 ...
"""
import glob
import os
import subprocess
import sys

import mujoco
import numpy as np
import PIL.Image
import PIL.ImageDraw
import yaml

A = os.path.dirname(os.path.abspath(__file__))
W, H = 480, 360
GUN_C, WALL_C, MAG_C = (0.35, 0.6, 0.9, 1), (1.0, 0.55, 0.1, 1), (0.2, 0.9, 0.3, 1)


def _mat2quat(R):
  q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1)); return q


def build_model(wid, offset=(0, 0, 0), tilt_deg=0.0):
  mw = yaml.safe_load(open(f"{A}/{wid}/magwell.yaml"))
  seat = np.array(mw["seat_m"]); R = np.array(mw["frame_R"]); qR = _mat2quat(R)
  files = sorted(glob.glob(f"{A}/{wid}/{wid}_part_*.obj"))
  mag_ids, ex = set(mw["magazine_parts"]), set(mw["exclude_parts"])

  s = mujoco.MjSpec(); s.option.timestep = 0.002
  s.visual.global_.offwidth, s.visual.global_.offheight = 2 * W, H
  s.worldbody.add_light(pos=(0, -1, 1.5), dir=(0, 1, -1.2)); s.worldbody.add_light(pos=(0, 1, 1.5), dir=(0, -1, -1.2))
  s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(1, 1, 0.01), rgba=(0.25, 0.25, 0.28, 1))
  stand = s.worldbody.add_body(name="rig", pos=(0, 0, 0.30))
  stand.add_joint(name="rig", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(1, 0, 0), damping=2.0)
  stand.mass = 1.0; stand.inertia = (0.01, 0.01, 0.01); stand.explicitinertial = True
  # tilt the gun about y so its insertion axis is vertical in the rig (pistol grips rake ~15 deg)
  th = np.arctan2(R[0, 2], R[2, 2])
  rig = stand.add_body(name="gun", quat=(np.cos(-th / 2), 0, np.sin(-th / 2), 0))
  rig.mass = 0.5; rig.inertia = (0.001, 0.001, 0.001); rig.explicitinertial = True
  s.add_actuator(name="rig", target="rig", trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[200] + [0] * 9,
                 biasprm=[0, -200, -20] + [0] * 7, biastype=mujoco.mjtBias.mjBIAS_AFFINE)
  for i, f in enumerate(files):
    if i in ex:
      continue
    s.add_mesh(name=f"m{i}", file=f, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
  for i, f in enumerate(files):
    if i in ex or i in mag_ids:
      continue
    rig.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", group=2, contype=0, conaffinity=0, density=0,
                 rgba=(0.55, 0.55, 0.6, 1))
  for b in mw["gun_boxes"]:
    rig.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=b["center"], size=b["half"], group=3, contype=4, conaffinity=1,
                 density=0, rgba=GUN_C)
  for w in mw["magwell_walls"]:
    rig.add_geom(name=w["name"], type=mujoco.mjtGeom.mjGEOM_BOX, pos=seat + R @ np.array(w["center"]), quat=qR,
                 size=w["half"], group=3, contype=8, conaffinity=1, density=0, friction=(0.3, 0.005, 0.0001),
                 rgba=WALL_C)
  rig.add_site(name="seat", pos=seat, quat=qR, size=(0.004,) * 3)

  # magazine body frame = magazine frame (origin at seat, z = insertion axis); start outside the well, inverted gun
  depth = mw["well_depth_m"]
  ti = np.radians(tilt_deg)
  q_tilt = np.array([np.cos(ti / 2), np.sin(ti / 2), 0, 0])
  mag = s.worldbody.add_body(name="mag")
  mag.add_freejoint(name="mag")
  # visual: OBJ vertices are in the weapon frame -> place by the inverse magazine pose
  for i in sorted(mag_ids):
    mag.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", group=2, contype=0, conaffinity=0, density=0,
                 pos=-(R.T @ seat), quat=_mat2quat(R.T), rgba=(0.3, 0.3, 0.33, 1))
  for b in mw["magazine_boxes"]:
    mag.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=b["center"], size=b["half"], group=3, contype=2, conaffinity=9,
                 density=900, friction=(0.3, 0.005, 0.0001), rgba=MAG_C)
  # the magazine catch: weld gun <- magazine at the seated pose, off until the magazine is seated
  eq = s.add_equality(name="latch", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="gun",
                      name2="mag", active=False)
  eq.data[0:3] = [0, 0, 0]; eq.data[3:6] = seat; eq.data[6:10] = qR; eq.data[10] = 1.0
  eq.solref = (0.004, 1.0)
  s.worldbody.add_camera(name="side", pos=(0.05, -0.75, 0.42), xyaxes=(1, 0, 0, 0, 0.25, 0.97), fovy=40)
  m = s.compile(); d = mujoco.MjData(m)

  # inverted start: rig at pi; magazine above the well along the (now downward) insertion axis
  d.qpos[0] = np.pi; d.ctrl[0] = np.pi; mujoco.mj_forward(m, d)
  sid = m.site("seat").id; sp = d.site_xpos[sid].copy(); sR = d.site_xmat[sid].reshape(3, 3).copy()
  start = sp - sR[:, 2] * (depth + 0.04) + sR @ np.asarray(offset)
  qm = _mat2quat(sR); qq = np.zeros(4); mujoco.mju_mulQuat(qq, qm, q_tilt)
  ja = m.jnt_qposadr[m.joint("mag").id]; d.qpos[ja:ja + 3] = start; d.qpos[ja + 3:ja + 7] = qq
  mujoco.mj_forward(m, d)
  return m, d, mw


def seated_error(m, d):
  """(axial gap, lateral offset, angle deg) of the magazine relative to the seat frame."""
  sid = m.site("seat").id; sp = d.site_xpos[sid]; sR = d.site_xmat[sid].reshape(3, 3)
  bid = m.body("mag").id; e = sR.T @ (d.xpos[bid] - sp)
  Rm = d.xmat[bid].reshape(3, 3); c = np.clip((np.trace(sR.T @ Rm) - 1) / 2, -1, 1)
  return -e[2], float(np.hypot(e[0], e[1])), float(np.degrees(np.arccos(c)))


def run(wid, writer, label, offset=(0, 0, 0), tilt=0.0, seconds=5.0):
  m, d, mw = build_model(wid, offset, tilt)
  r = mujoco.Renderer(m, H, W); opt_v = mujoco.MjvOption(); opt_c = mujoco.MjvOption()
  opt_v.geomgroup[:] = [1, 0, 1, 0, 0, 0]; opt_c.geomgroup[:] = [1, 0, 0, 1, 0, 0]
  eid = m.equality("latch").id; latched_t = None; released = False; log = []
  steps = int(seconds / m.opt.timestep); every = int(1 / 30 / m.opt.timestep)
  for k in range(steps):
    t = k * m.opt.timestep
    gap, lat, ang = seated_error(m, d)
    if latched_t is None and gap < 0.003 and lat < 0.003 and ang < 5:
      d.eq_active[eid] = 1; latched_t = t
    if latched_t is not None and t > latched_t + 0.5:
      d.ctrl[0] = 0.0                                          # rig turns the gun upright
    if latched_t is not None and not released and t > latched_t + 2.3:
      d.eq_active[eid] = 0; released = True                    # magazine release pressed
    mujoco.mj_step(m, d)
    if k % every == 0:
      state = "RELEASED" if released else ("LATCHED" if latched_t is not None else "inserting")
      frames = []
      for opt, name in ((opt_v, "visual: original mesh"), (opt_c, "collision: boxes")):
        r.update_scene(d, camera="side", scene_option=opt); im = PIL.Image.fromarray(r.render().copy())
        dr = PIL.ImageDraw.Draw(im); dr.text((6, 6), f"{wid}  {label}", fill=(255, 255, 255))
        dr.text((6, 20), name, fill=(255, 255, 255))
        dr.text((6, H - 34), f"{state}  gap {gap*1000:5.1f} mm  lateral {lat*1000:4.1f} mm  angle {ang:4.1f} deg",
                fill=(255, 255, 120))
        frames.append(np.asarray(im))
      writer.stdin.write(np.concatenate(frames, 1).tobytes())
    log.append((t, gap, lat, ang))
  g = min(x[1] for x in log)
  print(f"{wid:14s} {label:22s} latched={'%.2fs' % latched_t if latched_t is not None else 'no':6s} "
        f"min gap {g*1000:6.1f} mm  max contacts now {d.ncon}")
  return latched_t


if __name__ == "__main__":
  out = sys.argv[1]; wids = sys.argv[2:] or ["m4a1", "glock_17"]
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2*W}x{H}",
                         "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "22", out],
                        stdin=subprocess.PIPE)
  for w in wids:
    run(w, ff, "aligned")
    half = yaml.safe_load(open(f"{A}/{w}/magwell.yaml"))["magazine_boxes"][0]["half"]
    run(w, ff, "misaligned 1/3 width", offset=(half[0] * 0.66, 0, 0), tilt=8.0, seconds=2.5)
  ff.stdin.close(); ff.wait()
