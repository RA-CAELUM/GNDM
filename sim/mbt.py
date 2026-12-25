"""Unmanned main battle tank (UMBT) for MuJoCo: tracked hull with torsion-bar suspension, a crewless turret, and the
sensor suite a remotely operated / autonomous tank needs.

Running gear (per side)
  6 road wheels   paired discs on trailing swing arms; each arm is a hinge with a torsion spring (stiffness +
                  springref preload so the hull rides at its design height) and a damper; the wheels roll freely
  drive           rear sprocket plus the road wheels, all speed servos on the same track speed (skid steering =
                  different left / right track speeds); torque reaches the track through wheel-on-shoe friction
                  under about 45 kN per wheel, which does not slip or skip the way a 2-3 tooth mesh did
  idler           front, on a sliding tensioner with a spring that keeps the track tight
  3 return rollers carry the top run
  track           a real closed chain of ~90 rigid shoes per side: a free root shoe and nested hinge pins, closed by
                  a `connect` constraint. Each shoe has a guide horn that runs between the paired wheel discs, so the
                  track cannot walk off. Wheels touch only the track; the track touches the ground.
Turret         hinge yaw servo (360 deg); gun on a pitch servo (-9 .. +20 deg) with a coaxial machine gun; both
               stabilised by MBTController. Roof gun pod (remote weapon station, twin guns, -17 .. +75 deg) for
               drones and infantry, aimed independently.
Sensors        driver camera, 4 situational-awareness cameras (hull corners, 100 deg), gunner sight (narrow, coaxial
               with the gun) + laser rangefinder, independent commander sight on its own yaw / pitch head, remote
               gun pod with its own camera and rangefinder, a 3 x 60 beam lidar on a mast, 4 active-protection radar panels,
               4 laser warning receivers, IMU (accelerometer, gyro, attitude), GNSS (frame position), sprocket / turret
               / gun encoders and the 12 suspension arm angles.

The vehicle moves only through its actuators: no applied forces.

  spec = mujoco.MjSpec.from_file("sim/mjcf/scenes/ops_compound.xml")
  add_mbt(spec, "mbt1", pos=(-64, 2, 0), yaw=0)
  m = spec.compile(); d = mujoco.MjData(m)
  tank = MBTController(m, "mbt1"); tank.drive(4.0, 0.0); tank.aim_at((0, 15, 4))
  while ...: tank.step(d); mujoco.mj_step(m, d)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

G = mujoco.mjtGeom
# --------------------------------------------------------------------------------------------- dimensions (metres)
TRACK_Y = 1.49                   # track centreline from the hull centreline
SHOE_W, SHOE_T, PITCH = 0.62, 0.06, 0.16
WHEEL_X = [2.35, 1.40, 0.45, -0.50, -1.45, -2.40]
WHEEL_R = 0.33
SPROCKET = (-3.25, 0.42, 0.36)   # x, z, radius
IDLER = (3.25, 0.40, 0.32)
ROLLERS = [(-1.7, 0.64, 0.11), (0.0, 0.64, 0.11), (1.7, 0.64, 0.11)]
DISC_OFF, DISC_HW = 0.17, 0.13   # wheel discs at +-0.17 from the track centre, half width 0.13 -> 0.08 m horn gap
ARM = np.array([-0.45, 0.0, -0.18])   # pivot -> axle (trailing arm)
MASS_HULL, MASS_TURRET, MASS_GUN = 39000.0, 8500.0, 2600.0
MASS_WHEEL, MASS_ARM, MASS_SHOE = 160.0, 90.0, 26.0
K_TORSION, C_TORSION = 2.6e5, 1.4e4
GROUND_Z = WHEEL_R + SHOE_T      # hull frame origin (axle height) above the ground

# collision bits: world 1/1, hull + turret 8/1, wheels 4/2, track 2/1  ->  wheels touch only the track, the track
# touches the world (and robots), the hull and turret touch the world, nothing on the tank touches itself
CT_HULL, CA_HULL, CT_WHEEL, CA_WHEEL, CT_TRACK, CA_TRACK = 8, 1, 4, 2, 2, 1


def _quat_y(a):
  return (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)


def _quat_z(a):
  return (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))


def _mat2quat(R):
  q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1)); return q


def _track_path(n_hint: int | None = None, sprocket=None):
  """Closed belt around the running gear (x-z plane): convex hull of the wheel circles grown by half a shoe,
  resampled at the shoe pitch. Returns positions (N, 2) and unit tangents (N, 2) in travel order (bottom run
  front -> rear), with an integer N so the chain closes."""
  circles = [(x, 0.0, WHEEL_R) for x in WHEEL_X] + [sprocket or SPROCKET, IDLER] + ROLLERS
  pts = []
  for cx, cz, r in circles:
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    pts.append(np.stack([cx + (r + SHOE_T / 2) * np.cos(a), cz + (r + SHOE_T / 2) * np.sin(a)], 1))
  pts = np.concatenate(pts)
  # monotone-chain convex hull
  P = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
  def half(seq):
    h = []
    for p in seq:
      while len(h) >= 2 and np.cross(h[-1] - h[-2], p - h[-2]) <= 0:
        h.pop()
      h.append(p)
    return h
  hull = np.array(half(P)[:-1] + half(P[::-1])[:-1])          # counter-clockwise in (x, z)
  hull = hull[::-1]                                             # clockwise: bottom run goes front -> rear
  seg = np.linalg.norm(np.roll(hull, -1, 0) - hull, axis=1); L = seg.sum()
  n = n_hint or int(round(L / PITCH)); step = L / n
  start = int(np.argmin(np.abs(hull[:, 0] - WHEEL_X[0]) + 10 * (hull[:, 1] > 0)))   # under the front road wheel
  hull = np.roll(hull, -start, 0); seg = np.roll(seg, -start)
  cum = np.concatenate([[0], np.cumsum(seg)])
  out, tan = [], []
  for k in range(n):
    s = k * step; i = min(np.searchsorted(cum, s, side="right") - 1, len(hull) - 1)
    a, b = hull[i], hull[(i + 1) % len(hull)]; f = (s - cum[i]) / max(seg[i], 1e-9)
    out.append(a + (b - a) * f)
  out = np.array(out)
  for k in range(n):
    t = out[(k + 1) % n] - out[k - 1]; tan.append(t / np.linalg.norm(t))
  return out, np.array(tan), step


def _sprocket_geometry():
  """Sprocket radius for which a whole number of track pitches fits its pitch circle (so the teeth mesh), the tooth
  count, and the angle (in the sprocket frame) of one shoe pin on the initial wrap, to phase the teeth."""
  r = SPROCKET[2]
  for _ in range(6):
    _, _, step = _track_path(sprocket=(SPROCKET[0], SPROCKET[1], r))
    n = round(2 * math.pi * (r + SHOE_T / 2) / step)
    r = n * step / (2 * math.pi) - SHOE_T / 2
  sp = (SPROCKET[0], SPROCKET[1], r)
  path, tan, step = _track_path(sprocket=sp)
  d = np.linalg.norm(path - np.array(sp[:2]), axis=1)
  k = int(np.argmin(np.abs(d - (r + SHOE_T / 2))))
  pin = path[k] - tan[k] * step / 2
  return sp, n, math.atan2(pin[1] - sp[1], pin[0] - sp[0])


def _actuator(spec, name, joint, kind, gain, damp=0.0, frc=None, ctrl=None):
  a = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
  a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
  a.gainprm[0] = gain
  a.biasprm[:3] = (0.0, -gain, -damp) if kind == "position" else (0.0, 0.0, -gain)
  if frc is not None:
    a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE; a.forcerange = (-frc, frc)
  if ctrl is not None:
    a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE; a.ctrlrange = ctrl
  return a


def build_mbt() -> mujoco.MjSpec:
  """The tank as a standalone spec (attach it with add_mbt)."""
  s = mujoco.MjSpec()
  s.modelname = "umbt"
  s.compiler.degree = False      # joint ranges / spring references below are in radians
  for name, rgba in {"paint": (0.37, 0.39, 0.31, 1), "paint_dark": (0.27, 0.29, 0.23, 1), "steel": (0.30, 0.30, 0.31, 1),
                     "rubber": (0.09, 0.09, 0.09, 1), "track": (0.16, 0.15, 0.14, 1), "glass": (0.1, 0.25, 0.35, 1),
                     "sensor": (0.12, 0.13, 0.12, 1), "radar": (0.32, 0.34, 0.28, 1)}.items():
    s.add_material(name=name, rgba=rgba, specular=0.2, shininess=0.2)

  # ------------------------------------------------------------------ hull
  hull = s.worldbody.add_body(name="hull", pos=(0, 0, GROUND_Z))
  hull.add_freejoint(name="root")
  kw = dict(contype=CT_HULL, conaffinity=CA_HULL, material="paint")
  lower = [(x, y, z) for y in (-1.08, 1.08) for (x, z) in
           [(-3.30, 0.10), (-3.50, 0.88), (3.05, 0.10), (3.70, 0.62), (3.70, 0.88)]]
  upper = [(x, y, z) for y in (-1.82, 1.82) for (x, z) in
           [(-3.62, 0.88), (-3.62, 1.38), (2.55, 1.45), (3.80, 0.98), (3.62, 0.88)]]
  for nm, v in (("hull_lower", lower), ("hull_upper", upper)):
    s.add_mesh(name=nm, uservert=np.array(v, float).reshape(-1).tolist())
  hull.add_geom(name="hull_lower", type=G.mjGEOM_MESH, meshname="hull_lower", mass=MASS_HULL * 0.6, **kw)
  hull.add_geom(name="hull_upper", type=G.mjGEOM_MESH, meshname="hull_upper", mass=MASS_HULL * 0.4, **kw)
  for sgn in (-1, 1):   # side skirts over the upper run
    hull.add_geom(type=G.mjGEOM_BOX, size=(3.3, 0.025, 0.28), pos=(0.15, sgn * 1.84, 0.66), mass=400,
                  material="paint_dark", contype=CT_HULL, conaffinity=CA_HULL)
  hull.add_geom(type=G.mjGEOM_CYLINDER, size=(1.15, 0.04, 0), pos=(-0.4, 0, 1.47), mass=1, material="steel",
                contype=0, conaffinity=0)   # turret ring
  hull.add_site(name="imu", pos=(0, 0, 0.6))
  hull.add_site(name="gnss", pos=(-3.0, 0.9, 1.5))
  # driver + situational-awareness cameras (MuJoCo cameras look along -z with +y up)
  def look(yaw, pitch_down):
    R_look = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float).T    # -z -> +x, +y -> +z
    c, sn = math.cos(math.radians(pitch_down)), math.sin(math.radians(pitch_down))
    Ry = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
    cz, sz = math.cos(yaw), math.sin(yaw); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return _mat2quat(Rz @ Ry @ R_look)
  hull.add_camera(name="cam_driver", pos=(3.55, 0.0, 1.05), quat=look(0.0, 6.0), fovy=75.0)
  for nm, (x, y, yaw) in {"cam_sa_front": (3.6, -1.75, 0.0), "cam_sa_rear": (-3.6, 1.75, math.pi),
                          "cam_sa_left": (0.6, 1.85, math.pi / 2), "cam_sa_right": (-0.6, -1.85, -math.pi / 2)}.items():
    hull.add_camera(name=nm, pos=(x, y, 1.42), quat=look(yaw, 12.0), fovy=100.0)
  # Laser warning receivers mounted flush on the hull upper-deck corners (front deck z=1.45 at x=2.55, rear deck z=1.38 at x=-3.45)
  for nm, (x, y, z) in {"lwr_fl": (2.55, 1.65, 1.46), "lwr_fr": (2.55, -1.65, 1.46),
                        "lwr_rl": (-3.45, 1.65, 1.39), "lwr_rr": (-3.45, -1.65, 1.39)}.items():
    hull.add_site(name=nm, pos=(x, y, z), size=(0.05, 0, 0), rgba=(0.9, 0.8, 0.1, 1))
    hull.add_geom(type=G.mjGEOM_CYLINDER, size=(0.05, 0.03, 0), pos=(x, y, z + 0.02), material="sensor",
                  contype=0, conaffinity=0, mass=1)

  # ------------------------------------------------------------------ running gear
  for side, sy in (("l", 1.0), ("r", -1.0)):
    yc = sy * TRACK_Y
    disc = lambda b, r, nm, mass, mat="rubber": [b.add_geom(name=f"{nm}_{k}", type=G.mjGEOM_CYLINDER,
                                                             size=(r, DISC_HW, 0), quat=(0.7071, 0.7071, 0, 0),
                                                             pos=(0, o, 0), mass=mass / 2, material=mat,
                                                             contype=CT_WHEEL, conaffinity=CA_WHEEL,
                                                             friction=(1.1, 0.005, 0.0001))
                                                 for k, o in enumerate((-DISC_OFF, DISC_OFF))]
    for i, x in enumerate(WHEEL_X):
      piv = np.array([x, yc, 0.0]) - ARM
      arm = hull.add_body(name=f"arm_{side}{i}", pos=piv)
      arm.add_joint(name=f"susp_{side}{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), range=(-0.35, 0.30),
                    stiffness=K_TORSION, springref=-ARM_LEVER * (MASS_TOTAL * 9.81 / 12) / K_TORSION,
                    damping=C_TORSION, armature=2.0)
      arm.add_geom(type=G.mjGEOM_CAPSULE, fromto=(0, -sy * 0.33, 0, *(ARM + [0, -sy * 0.33, 0])), size=(0.06, 0, 0),
                   mass=MASS_ARM, material="steel", contype=0, conaffinity=0)
      wh = arm.add_body(name=f"wheel_{side}{i}", pos=ARM)
      wh.add_joint(name=f"wheel_{side}{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), damping=5.0, armature=5.0)
      disc(wh, WHEEL_R, f"wheel_{side}{i}", MASS_WHEEL)
      wh.add_geom(type=G.mjGEOM_CYLINDER, size=(0.16, 0.31, 0), quat=(0.7071, 0.7071, 0, 0), material="steel",
                  contype=0, conaffinity=0, mass=1)   # hub (visual)
    spr, n_teeth, phase = _sprocket_geometry()
    sp = hull.add_body(name=f"sprocket_{side}", pos=(spr[0], yc, spr[1]))
    sp.add_joint(name=f"sprocket_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), armature=40.0, damping=50.0)
    disc(sp, spr[2], f"sprocket_{side}", 400.0, "steel")
    idl = hull.add_body(name=f"idler_{side}", pos=(IDLER[0], yc, IDLER[1]))
    idl.add_joint(name=f"tension_{side}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0), range=(-0.03, 0.14),
                  stiffness=4.0e6, springref=0.08, damping=6.0e4)          # hydraulic tensioner keeps belt taut at high speed
    idl.add_geom(type=G.mjGEOM_BOX, size=(0.12, 0.05, 0.06), pos=(0, -sy * 0.36, 0), material="steel",
                 contype=0, conaffinity=0, mass=60)          # tensioner bracket
    rot = idl.add_body(name=f"idler_wheel_{side}")
    rot.add_joint(name=f"idler_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), damping=5.0)
    disc(rot, IDLER[2], f"idler_{side}", 300.0, "steel")
    for j, (rx, rz, rr) in enumerate(ROLLERS):
      rb = hull.add_body(name=f"roller_{side}{j}", pos=(rx, yc, rz))
      rb.add_joint(name=f"roller_{side}{j}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), damping=2.0)
      disc(rb, rr, f"roller_{side}{j}", 40.0)

    # ---- track: free root shoe + nested hinge pins, closed with a connect constraint
    path, tan, step = _track_path(sprocket=_sprocket_geometry()[0])
    n = len(path)
    poses = []
    for k in range(n):
      tx, tz = tan[k]; xb = np.array([tx, 0.0, tz]); yb = np.array([0.0, 1.0, 0.0]); zb = np.cross(xb, yb)
      poses.append((np.array([path[k][0], yc, path[k][1] + GROUND_Z]), np.stack([xb, yb, zb], 1)))
    parent = s.worldbody
    for k, (p, R) in enumerate(poses):
      if k == 0:
        pos, quat = p, _mat2quat(R)
      else:
        pp, PR = poses[k - 1]; pos = PR.T @ (p - pp); quat = _mat2quat(PR.T @ R)
      shoe = parent.add_body(name=f"shoe_{side}{k:03d}", pos=pos, quat=quat)
      if k == 0:
        shoe.add_freejoint(name=f"track_{side}_root")
      else:
        shoe.add_joint(name=f"pin_{side}{k:03d}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0),
                       pos=(-step / 2, 0, 0), range=(-0.10, 0.78), damping=30.0, armature=2.0)
      tk = dict(contype=CT_TRACK, conaffinity=CA_TRACK, friction=(0.7, 0.005, 0.0001), material="track")
      # z points out of the belt (to the ground on the bottom run)
      shoe.add_geom(type=G.mjGEOM_BOX, size=(step / 2 - 0.006, SHOE_W / 2, SHOE_T / 2), mass=MASS_SHOE * 0.8, **tk)
      shoe.add_geom(type=G.mjGEOM_BOX, size=(0.025, SHOE_W / 2 - 0.02, 0.012), pos=(0, 0, SHOE_T / 2 + 0.010),
                    mass=MASS_SHOE * 0.1, **tk)                                   # grouser
      shoe.add_geom(type=G.mjGEOM_BOX, size=(0.025, 0.028, 0.075), pos=(0, 0, -SHOE_T / 2 - 0.07),
                    mass=MASS_SHOE * 0.1, contype=CT_TRACK, conaffinity=CA_TRACK, material="steel")  # guide horn (touches wheels, not other horns)
      parent = shoe
    s.add_equality(name=f"track_{side}_close", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                   name1=f"shoe_{side}{n - 1:03d}", name2=f"shoe_{side}000", data=[step / 2, 0, 0] + [0] * 9,
                   solref=(0.004, 1.0))

  # ------------------------------------------------------------------ turret (crewless) and gun
  tur = hull.add_body(name="turret", pos=(-0.4, 0, 1.47))
  tur.add_joint(name="turret_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=2.0e4, armature=500.0)
  tv = [(x, y, z) for (x, y, z) in
        [(1.95, 0, 0), (1.45, 1.15, 0), (1.45, -1.15, 0), (-1.55, 1.45, 0), (-1.55, -1.45, 0), (-2.35, 1.25, 0),
         (-2.35, -1.25, 0), (1.70, 0, 0.50), (1.25, 1.02, 0.66), (1.25, -1.02, 0.66), (-1.65, 1.35, 0.68),
         (-1.65, -1.35, 0.68), (-2.35, 1.18, 0.62), (-2.35, -1.18, 0.62)]]
  s.add_mesh(name="turret", uservert=np.array(tv, float).reshape(-1).tolist())
  tur.add_geom(name="turret", type=G.mjGEOM_MESH, meshname="turret", mass=MASS_TURRET, **kw)
  for sgn in (-1, 1):   # smoke dischargers and APS radar panels
    for j in range(3):
      tur.add_geom(type=G.mjGEOM_CYLINDER, size=(0.045, 0.12, 0), pos=(0.9 - 0.13 * j, sgn * 1.18, 0.5),
                   quat=_mat2quat(np.array([[1, 0, 0], [0, 0, -sgn], [0, sgn, 0]], float) @ np.eye(3)),
                   material="steel", contype=0, conaffinity=0, mass=2)
  for nm, (x, y, yaw) in {"aps_front_l": (1.2, 0.95, 0.5), "aps_front_r": (1.2, -0.95, -0.5),
                          "aps_rear_l": (-1.9, 1.15, 2.5), "aps_rear_r": (-1.9, -1.15, -2.5)}.items():
    tur.add_geom(type=G.mjGEOM_BOX, size=(0.04, 0.22, 0.16), pos=(x, y, 0.82), quat=_quat_z(yaw), material="radar",
                 contype=0, conaffinity=0, mass=20)
    tur.add_site(name=nm, pos=(x, y, 0.82), quat=_quat_z(yaw))
  gun = tur.add_body(name="gun", pos=(1.75, 0, 0.36))
  gun.add_joint(name="gun_pitch", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, -1, 0), range=(-0.157, 0.35),
                damping=6.0e3, armature=200.0)
  gk = dict(contype=CT_HULL, conaffinity=CA_HULL, material="paint")
  gun.add_geom(type=G.mjGEOM_BOX, size=(0.28, 0.48, 0.27), pos=(0.05, 0, 0), mass=900, **gk)        # mantlet
  gun.add_geom(type=G.mjGEOM_BOX, size=(0.6, 0.3, 0.2), pos=(-0.75, 0, 0), mass=1100, material="steel",
               contype=0, conaffinity=0)                                                          # breech
  gun.add_geom(type=G.mjGEOM_CYLINDER, fromto=(0.3, 0, 0, 5.6, 0, 0), size=(0.075, 0, 0), mass=500, **gk)
  gun.add_geom(type=G.mjGEOM_CYLINDER, fromto=(2.9, 0, 0, 3.5, 0, 0), size=(0.115, 0, 0), mass=60, **gk)
  gun.add_geom(type=G.mjGEOM_CYLINDER, fromto=(5.45, 0, 0, 5.7, 0, 0), size=(0.09, 0, 0), mass=40, material="steel",
               contype=CT_HULL, conaffinity=CA_HULL)
  gun.add_site(name="muzzle", pos=(5.7, 0, 0))
  gun.add_geom(type=G.mjGEOM_BOX, size=(0.16, 0.12, 0.1), pos=(0.1, -0.62, 0.22), material="sensor",
               contype=0, conaffinity=0, mass=30)                                                 # gunner sight head
  gun.add_geom(type=G.mjGEOM_BOX, size=(0.01, 0.09, 0.07), pos=(0.265, -0.62, 0.22), material="glass",
               contype=0, conaffinity=0, mass=1)
  gun.add_camera(name="cam_gunner", pos=(0.28, -0.62, 0.22), quat=look(0.0, 0.0), fovy=9.0)
  gun.add_camera(name="cam_gunner_wide", pos=(0.28, -0.62, 0.22), quat=look(0.0, 0.0), fovy=38.0)
  gun.add_site(name="laser_rangefinder", pos=(0.28, -0.62, 0.22), quat=_quat_y(math.pi / 2))     # site z -> +x

  # commander's independent panoramic sight
  cs = tur.add_body(name="cmdr_sight", pos=(-0.6, 0.78, 0.68))
  cs.add_joint(name="cmdr_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=40.0, armature=2.0)
  cs.add_geom(type=G.mjGEOM_CYLINDER, size=(0.12, 0.12, 0), pos=(0, 0, 0.12), material="sensor",
              contype=0, conaffinity=0, mass=40)
  ch = cs.add_body(name="cmdr_head", pos=(0, 0, 0.34))
  ch.add_joint(name="cmdr_pitch", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, -1, 0), range=(-0.35, 0.9),
               damping=20.0, armature=1.0)
  ch.add_geom(type=G.mjGEOM_BOX, size=(0.16, 0.17, 0.12), material="sensor", contype=0, conaffinity=0, mass=30)
  ch.add_geom(type=G.mjGEOM_BOX, size=(0.01, 0.13, 0.08), pos=(0.165, 0, 0), material="glass",
              contype=0, conaffinity=0, mass=1)
  ch.add_camera(name="cam_commander", pos=(0.18, 0, 0), quat=look(0.0, 0.0), fovy=24.0)

  # coaxial machine gun (on the mantlet, aims with the main gun)
  gun.add_geom(type=G.mjGEOM_BOX, size=(0.25, 0.07, 0.07), pos=(-0.05, 0.36, -0.1), material="paint_dark",
               contype=0, conaffinity=0, mass=15)
  gun.add_geom(type=G.mjGEOM_CYLINDER, fromto=(0.2, 0.36, -0.1, 0.62, 0.36, -0.1), size=(0.018, 0, 0),
               material="steel", contype=0, conaffinity=0, mass=3)
  gun.add_site(name="coax_muzzle", pos=(0.62, 0.36, -0.1))

  # roof gun pod: remote weapon station against drones and infantry (twin guns, own EO/IR sight, -17 .. +75 deg)
  pod = tur.add_body(name="pod", pos=(-0.85, -0.72, 0.68))
  pod.add_joint(name="pod_yaw", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=80.0, armature=4.0)
  pod.add_geom(type=G.mjGEOM_CYLINDER, size=(0.26, 0.09, 0), pos=(0, 0, 0.09), material="paint_dark",
               contype=0, conaffinity=0, mass=90)
  pod.add_geom(type=G.mjGEOM_BOX, size=(0.06, 0.2, 0.16), pos=(-0.05, 0.0, 0.32), material="paint_dark",
               contype=0, conaffinity=0, mass=20)                                         # trunnion yoke
  cr = pod.add_body(name="pod_cradle", pos=(0, 0, 0.42))
  cr.add_joint(name="pod_pitch", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, -1, 0), range=(-0.3, 1.31),
               damping=40.0, armature=2.0)
  cr.add_geom(type=G.mjGEOM_BOX, size=(0.36, 0.16, 0.13), material="paint", contype=0, conaffinity=0, mass=70)
  for k, yo in enumerate((-0.07, 0.07)):
    cr.add_geom(type=G.mjGEOM_CYLINDER, fromto=(0.34, yo, 0.02, 1.35, yo, 0.02), size=(0.022, 0, 0),
                material="steel", contype=0, conaffinity=0, mass=8)
    cr.add_site(name=f"pod_muzzle{k}", pos=(1.35, yo, 0.02))
  cr.add_geom(type=G.mjGEOM_BOX, size=(0.11, 0.08, 0.08), pos=(0.12, 0.25, 0.04), material="sensor",
              contype=0, conaffinity=0, mass=8)
  cr.add_geom(type=G.mjGEOM_BOX, size=(0.005, 0.06, 0.06), pos=(0.235, 0.25, 0.04), material="glass",
              contype=0, conaffinity=0, mass=1)
  cr.add_camera(name="cam_pod", pos=(0.24, 0.25, 0.04), quat=look(0.0, 0.0), fovy=28.0)
  cr.add_site(name="pod_rangefinder", pos=(0.24, 0.25, 0.04), quat=_quat_y(math.pi / 2))

  # lidar mast: 3 elevation rings x 60 azimuths, rangefinders along each site's +z
  mast = tur.add_body(name="lidar_mast", pos=(-2.05, 0.0, 0.62))
  mast.add_geom(type=G.mjGEOM_CYLINDER, size=(0.05, 0.3, 0), pos=(0, 0, 0.3), material="steel",
                contype=0, conaffinity=0, mass=15)
  mast.add_geom(type=G.mjGEOM_CYLINDER, size=(0.11, 0.07, 0), pos=(0, 0, 0.66), material="sensor",
                contype=0, conaffinity=0, mass=6)
  for ei, el in enumerate((0.0, -4.0, -10.0)):
    for ai in range(60):
      az = 2 * math.pi * ai / 60; e = math.radians(el)
      zdir = np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
      xdir = np.cross([0, 0, 1.0], zdir); xdir /= np.linalg.norm(xdir); ydir = np.cross(zdir, xdir)
      mast.add_site(name=f"lidar_{ei}_{ai:02d}", pos=(0, 0, 0.66) + 0.12 * zdir,
                    quat=_mat2quat(np.stack([xdir, ydir, zdir], 1)))
  for sgn in (-1, 1):   # radio whips
    tur.add_geom(type=G.mjGEOM_CAPSULE, fromto=(-2.2, sgn * 1.0, 0.6, -2.3, sgn * 1.05, 2.4), size=(0.008, 0, 0),
                 material="paint_dark", contype=0, conaffinity=0, mass=1)

  # ------------------------------------------------------------------ actuators and sensors
  for side in ("l", "r"):
    # final drive: the sprocket plus the road wheels, all speed-servoed to the same track speed, so the tractive
    # load is shared over 6 loaded wheel contacts instead of the 2-3 shoes on the sprocket
    _actuator(s, f"drive_{side}", f"sprocket_{side}", "velocity", 2.0e5, frc=8.0e4, ctrl=(-60.0, 60.0))
    for i in range(len(WHEEL_X)):
      _actuator(s, f"drive_{side}{i}", f"wheel_{side}{i}", "velocity", 5.0e4, frc=2.5e4, ctrl=(-60.0, 60.0))
  _actuator(s, "turret", "turret_yaw", "position", 4.0e5, damp=1.2e5, frc=1.2e5)
  _actuator(s, "gun", "gun_pitch", "position", 2.0e5, damp=2.0e4, frc=6.0e4, ctrl=(-0.157, 0.35))
  _actuator(s, "cmdr_yaw", "cmdr_yaw", "position", 2.0e3, damp=150.0, frc=800.0)
  _actuator(s, "cmdr_pitch", "cmdr_pitch", "position", 1.0e3, damp=60.0, frc=400.0, ctrl=(-0.35, 0.9))
  _actuator(s, "pod_yaw", "pod_yaw", "position", 6.0e3, damp=350.0, frc=2500.0)
  _actuator(s, "pod_pitch", "pod_pitch", "position", 3.0e3, damp=180.0, frc=1200.0, ctrl=(-0.3, 1.31))
  S = mujoco.mjtSensor; O = mujoco.mjtObj
  def sensor(name, typ, objtype=None, objname=None):
    kw_ = {"name": name, "type": typ}
    if objtype is not None:
      kw_["objtype"], kw_["objname"] = objtype, objname
    sn = s.add_sensor(**kw_)
    if typ == S.mjSENS_RANGEFINDER:
      sn.intprm[0] = 1          # MuJoCo 4 rangefinder data spec: distance only
  sensor("imu_acc", S.mjSENS_ACCELEROMETER, O.mjOBJ_SITE, "imu")
  sensor("imu_gyro", S.mjSENS_GYRO, O.mjOBJ_SITE, "imu")
  sensor("imu_quat", S.mjSENS_FRAMEQUAT, O.mjOBJ_SITE, "imu")
  sensor("gnss_pos", S.mjSENS_FRAMEPOS, O.mjOBJ_SITE, "gnss")
  sensor("gnss_vel", S.mjSENS_VELOCIMETER, O.mjOBJ_SITE, "imu")
  sensor("laser_range", S.mjSENS_RANGEFINDER, O.mjOBJ_SITE, "laser_rangefinder")
  sensor("pod_range", S.mjSENS_RANGEFINDER, O.mjOBJ_SITE, "pod_rangefinder")
  for j in ("sprocket_l", "sprocket_r"):
    sensor(f"enc_{j}", S.mjSENS_JOINTVEL, O.mjOBJ_JOINT, j)
  for j in ("turret_yaw", "gun_pitch", "cmdr_yaw", "cmdr_pitch", "pod_yaw", "pod_pitch"):
    sensor(f"enc_{j}", S.mjSENS_JOINTPOS, O.mjOBJ_JOINT, j)
  for side in ("l", "r"):
    for i in range(len(WHEEL_X)):
      sensor(f"susp_{side}{i}", S.mjSENS_JOINTPOS, O.mjOBJ_JOINT, f"susp_{side}{i}")
  for ei in range(3):
    for ai in range(60):
      sensor(f"lidar_{ei}_{ai:02d}", S.mjSENS_RANGEFINDER, O.mjOBJ_SITE, f"lidar_{ei}_{ai:02d}")
  return s


ARM_LEVER = float(-ARM[0])
MASS_TOTAL = MASS_HULL + MASS_TURRET + MASS_GUN + 12 * (MASS_WHEEL + MASS_ARM) + 2 * 92 * MASS_SHOE + 1400


def export_xml(path) -> None:
  """Write the tank as a standalone MJCF (with a ground plane and light) for viewing: python -m mujoco.viewer."""
  s = build_mbt()
  s.worldbody.add_geom(type=G.mjGEOM_PLANE, size=(30, 30, 0.1), rgba=(0.45, 0.43, 0.38, 1))
  s.worldbody.add_light(pos=(0, 0, 30), dir=(0.3, 0.2, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  from pathlib import Path
  Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_text(s.to_xml())


def add_mbt(spec: mujoco.MjSpec, name: str, pos=(0.0, 0.0, 0.0), yaw: float = 0.0) -> None:
  """Attach an unmanned MBT as `name/`; pos is the ground point under the hull centre."""
  tank = build_mbt()
  tank.option.timestep = spec.option.timestep
  frame = spec.worldbody.add_frame(pos=(pos[0], pos[1], pos[2] + 0.02), quat=_quat_z(yaw))
  spec.attach(tank, prefix=f"{name}/", frame=frame)


@dataclass
class MBTController:
  """Skid-steer drive (v, yaw rate) or waypoint following, plus a stabilised turret / gun that holds a world aim
  point while the hull moves, and the commander sight / RWS slewed to their own points."""
  model: mujoco.MjModel
  name: str
  v_cmd: float = 0.0
  w_cmd: float = 0.0
  aim: np.ndarray | None = None
  cmdr_aim: np.ndarray | None = None
  pod_aim: np.ndarray | None = None
  path: list = field(default_factory=list)
  speed: float = 5.0
  lookahead: float = 6.0

  def __post_init__(self):
    m, n = self.model, self.name
    self.hull = m.body(f"{n}/hull").id
    self.act = {k: m.actuator(f"{n}/{k}").id for k in
                ("drive_l", "drive_r", "turret", "gun", "cmdr_yaw", "cmdr_pitch", "pod_yaw", "pod_pitch")}
    self.jq = {k: m.jnt_qposadr[m.joint(f"{n}/{k}").id] for k in ("turret_yaw", "gun_pitch")}
    self.turret = m.body(f"{n}/turret").id; self.gun = m.body(f"{n}/gun").id
    self.cmdr = m.body(f"{n}/cmdr_sight").id; self.pod = m.body(f"{n}/pod").id
    self.jq.update({k: m.jnt_qposadr[m.joint(f"{n}/{k}").id] for k in ("cmdr_yaw", "pod_yaw")})
    self.r_drive = _sprocket_geometry()[0][2] + SHOE_T / 2
    self.wheel_act = {sd: [m.actuator(f"{n}/drive_{sd}{i}").id for i in range(len(WHEEL_X))] for sd in "lr"}

  def drive(self, v: float, w: float = 0.0):
    self.v_cmd, self.w_cmd, self.path = v, w, []
    self._w_int = 0.0      # new command: drop the yaw-rate integrator's windup

  def follow(self, points, speed: float = 5.0):
    self.path = [np.asarray(p, float)[:2] for p in points]; self.speed = speed

  def aim_at(self, p):
    """Main gun (and coax): stabilised on a world point."""
    self.aim = None if p is None else np.asarray(p, float)

  def aim_pod(self, p):
    """Roof gun pod: tracks a world point (drone or infantry), up to +75 deg elevation."""
    self.pod_aim = None if p is None else np.asarray(p, float)

  def aim_sight(self, p):
    """Commander's independent sight: watches a world point while the gun is busy elsewhere."""
    self.cmdr_aim = None if p is None else np.asarray(p, float)

  def pose(self, d):
    return d.xpos[self.hull].copy(), d.xmat[self.hull].reshape(3, 3).copy()

  def sensors(self, d) -> dict:
    """Named sensor readings (lidar as a 3 x 60 array, -1 = no return)."""
    m = self.model; out = {}
    for i in range(m.nsensor):
      nm = m.sensor(i).name
      if nm.startswith(self.name + "/"):
        a, k = m.sensor_adr[i], m.sensor_dim[i]; out[nm[len(self.name) + 1:]] = d.sensordata[a:a + k].copy()
    out["lidar"] = np.array([[out.pop(f"lidar_{e}_{a:02d}")[0] for a in range(60)] for e in range(3)])
    return out

  def _point(self, d, body, target, yaw_act, pitch_act, base=None):
    """Joint targets that point a yaw-over-pitch mount on `body` at a world point (relative to its parent)."""
    m = self.model
    parent = m.body_parentid[body] if base is None else base
    Rp = d.xmat[parent].reshape(3, 3); rel = Rp.T @ (target - d.xpos[body])
    yaw = math.atan2(rel[1], rel[0]); pitch = math.atan2(rel[2], math.hypot(rel[0], rel[1]))
    return yaw, pitch

  def step(self, d):
    m = self.model
    p, R = self.pose(d)
    if self.path:   # pure pursuit along the waypoints
      while len(self.path) > 1 and np.linalg.norm(self.path[0] - p[:2]) < self.lookahead:
        self.path.pop(0)
      tgt = self.path[0]; rel = R[:2, :2].T @ (tgt - p[:2]); dist = np.linalg.norm(tgt - p[:2])
      curv = 2 * rel[1] / max(rel @ rel, 1e-6)
      v_stop = math.sqrt(2 * 1.2 * max(dist - 0.5, 0.0)) if len(self.path) == 1 else self.speed   # brake at 1.2 m/s^2
      v = min(self.speed, v_stop) * (1.0 if rel[0] > -1 else 0.2)
      if len(self.path) == 1 and dist < 1.0:
        v, curv = 0.0, 0.0; self.path = []
      w = float(np.clip(v * curv, -0.6, 0.6)) if rel[0] > -1 else 0.5 * np.sign(rel[1] or 1)
      self.v_cmd, self.w_cmd = v, w
    # acceleration limits (about 1.2 m/s^2 and 0.5 rad/s^2), like a real drivetrain
    dt = self.model.opt.timestep
    self._v = getattr(self, "_v", 0.0); self._w = getattr(self, "_w", 0.0)
    self._v += float(np.clip(self.v_cmd - self._v, -1.5 * dt, 1.2 * dt))
    self._w += float(np.clip(self.w_cmd - self._w, -0.5 * dt, 0.5 * dt))
    # skid steering: track speeds from (v, w), with a yaw-rate loop on the hull gyro to make up for track slip
    half = TRACK_Y
    w_meas = float((R.T @ d.cvel[self.hull][:3])[2])
    self._w_int = float(np.clip(getattr(self, "_w_int", 0.0) + (self._w - w_meas) * dt, -1, 1))
    w_eff = self._w + 1.5 * (self._w - w_meas) + 1.0 * self._w_int
    for sd, vt in (("l", self._v - w_eff * half), ("r", self._v + w_eff * half)):
      d.ctrl[self.act[f"drive_{sd}"]] = vt / self.r_drive
      d.ctrl[self.wheel_act[sd]] = vt / WHEEL_R
    if self.aim is not None:   # stabilised main gun: joint targets recomputed every step from the world aim point
      Rh = R; rel = Rh.T @ (self.aim - d.xpos[self.turret])
      yaw = math.atan2(rel[1], rel[0]); q0 = d.qpos[self.jq["turret_yaw"]]
      yaw = q0 + (yaw - q0 + math.pi) % (2 * math.pi) - math.pi
      Rt = d.xmat[self.turret].reshape(3, 3); rg = Rt.T @ (self.aim - d.xpos[self.gun])
      w_hull = float((R.T @ d.cvel[self.hull][:3])[2])
      d.ctrl[self.act["turret"]] = yaw - 0.3 * w_hull     # kv/kp of the turret servo: cancels its lag while the hull turns
      d.ctrl[self.act["gun"]] = float(np.clip(math.atan2(rg[2], math.hypot(rg[0], rg[1])), -0.157, 0.35))
    for key, body, tgt in (("cmdr", self.cmdr, self.cmdr_aim), ("pod", self.pod, self.pod_aim)):
      if tgt is not None:
        Rt = d.xmat[self.turret].reshape(3, 3); rel = Rt.T @ (tgt - d.xpos[body] - Rt @ [0, 0, 0.42])
        yaw = math.atan2(rel[1], rel[0]); q0 = d.qpos[self.jq[f"{key}_yaw"]]
        d.ctrl[self.act[f"{key}_yaw"]] = q0 + (yaw - q0 + math.pi) % (2 * math.pi) - math.pi
        d.ctrl[self.act[f"{key}_pitch"]] = math.atan2(rel[2], math.hypot(rel[0], rel[1]))
