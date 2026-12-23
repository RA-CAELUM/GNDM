"""Skydio X2 scout drones for MuJoCo: model builder, flight controller and scout behaviours.

The airframe is the Skydio X2 model from MuJoCo Menagerie (sim/assets/skydio_x2, Apache-2.0, provided by Skydio):
1.325 kg, four rotors, each a `motor` on a rotor site whose gear (0 0 1 0 0 +-0.0201) gives thrust along the rotor
axis plus the rotor's reaction torque, 0-13 N per rotor. The drone flies only through those four actuators. No applied
forces (`xfrc_applied` / `qfrc_applied`) are used, the same rule as the humanoids.

Sensors per drone: the Menagerie IMU (gyro, accelerometer, attitude), a gimballed forward camera (pitched down 25 deg)
and a nadir camera. Battery is modelled in the controller (energy drawn from rotor thrust, momentum theory).

  spec = mujoco.MjSpec.from_file("sim/mjcf/scenes/ops_compound.xml")
  add_quadrotor(spec, "uav1", pos=(-54, -9, 0.15))
  model = spec.compile(); data = mujoco.MjData(model)
  ctl = QuadController(model, "uav1"); ctl.goto((-40, 0, 25))
  while ...: ctl.step(data); mujoco.mj_step(model, data)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pathlib import Path

import mujoco
import numpy as np

X2_XML = Path(__file__).resolve().parent / "assets" / "skydio_x2" / "x2.xml"   # MuJoCo Menagerie, Apache-2.0
BATTERY_WH = 66.0       # X2-class pack; hover endurance ~35 min
HOVER_W_PER_KG = 85.0


def add_quadrotor(spec: mujoco.MjSpec, name: str, pos=(0.0, 0.0, 0.2), yaw: float = 0.0) -> None:
  """Attach a Skydio X2 (MuJoCo Menagerie model: 1.325 kg, four 13 N rotors with reaction torque) as `name/`, and
  add a gimballed forward camera, a nadir camera and a frame for the controller."""
  x2 = mujoco.MjSpec.from_file(str(X2_XML))
  x2.option.timestep = spec.option.timestep          # the scene owns the physics options
  x2.option.density, x2.option.viscosity = spec.option.density, spec.option.viscosity
  frame = spec.worldbody.add_frame(pos=pos, quat=(math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
  spec.attach(x2, prefix=f"{name}/", frame=frame)
  body = spec.body(f"{name}/x2")
  body.add_camera(name=f"{name}/cam_fwd", pos=(0.18, 0, 0.0), fovy=70.0, quat=_cam_quat(pitch_down_deg=25.0))
  body.add_camera(name=f"{name}/cam_down", pos=(0.0, 0, -0.01), fovy=80.0, quat=(1.0, 0.0, 0.0, 0.0))


def gimbal_pose(m: mujoco.MjModel, d: mujoco.MjData, name: str, pitch_down_deg: float = 25.0, offset: float = 0.18):
  """World pose (position, 3x3 rotation with columns = camera x, y, z; MuJoCo cameras look along -z) of a 2-axis
  stabilised gimbal camera: it follows the drone's heading but ignores roll and pitch, like the X2's gimbal."""
  bid = m.body(f"{name}/x2").id
  Rb = d.xmat[bid].reshape(3, 3); yaw = math.atan2(Rb[1, 0], Rb[0, 0]); pd = math.radians(pitch_down_deg)
  fwd = np.array([math.cos(yaw) * math.cos(pd), math.sin(yaw) * math.cos(pd), -math.sin(pd)])
  right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
  up = np.cross(-fwd, right)
  return d.xpos[bid] + Rb @ np.array([offset, 0.0, 0.0]), np.stack([right, up, -fwd], 1)


def _cam_quat(pitch_down_deg: float):
  """MuJoCo cameras look along -z with +y up. Forward camera: look along body +x, tilted down."""
  # camera -z (view) -> body +x, camera +y (up) -> body +z, then pitch down
  p = math.radians(pitch_down_deg)
  R_look = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float).T   # columns: cam x, y, z in body frame
  c, s = math.cos(p), math.sin(p)
  Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])                         # pitch nose-down about body y
  R = Ry @ R_look
  q = np.zeros(4); mujoco.mju_mat2Quat(q, R.reshape(-1)); return tuple(q)


@dataclass
class QuadController:
  """Cascaded position -> attitude -> rate controller with an x-configuration mixer.

  goto(p, yaw)            fly to a point and hold
  orbit(c, r, alt, w)     circle a point (scouting a building)
  path(points, speed)     follow waypoints at a cruise speed
  land(pad_xyz)           descend onto a pad
  """
  model: mujoco.MjModel
  name: str
  kp_pos: float = 1.6
  kd_pos: float = 2.2
  max_tilt: float = math.radians(30)
  max_speed: float = 8.0
  kp_att: float = 7.0
  kd_att: float = 0.9
  kp_yaw: float = 2.0
  kd_yaw: float = 0.4
  battery_wh: float = BATTERY_WH
  mode: str = "hold"
  target: np.ndarray = field(default_factory=lambda: np.zeros(3))
  yaw_target: float = 0.0
  _wp: list = field(default_factory=list)
  _orbit: tuple | None = None
  _t: float = 0.0

  def __post_init__(self):
    m = self.model
    self.bid = m.body(f"{self.name}/x2").id
    jid = m.body_jntadr[self.bid]
    self.qadr, self.vadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    self.act = np.array([m.actuator(f"{self.name}/thrust{i}").id for i in range(1, 5)])
    self.t_max = float(m.actuator_ctrlrange[self.act[0], 1])
    self.mass = float(m.body_subtreemass[self.bid])
    self.I = m.body_inertia[self.bid].copy()
    self.g = -m.opt.gravity[2]
    # mixer from the model: rotor i at r_i (from the CoM) thrusting along body z, reaction torque gear[5] * f
    com = m.body_ipos[self.bid]
    M = np.zeros((4, 4))
    for i, a in enumerate(self.act):
      r = m.site_pos[m.actuator_trnid[a, 0]] - com
      M[:, i] = [1.0, r[1], -r[0], m.actuator_gear[a, 5]]
    self.Minv = np.linalg.inv(M)

  # --------------------------------------------------------------------- commands
  def goto(self, p, yaw: float | None = None):
    self.mode = "hold"; self.target = np.asarray(p, float); self._wp = []; self._orbit = None
    if yaw is not None:
      self.yaw_target = yaw

  def path(self, points, speed: float = 6.0):
    self.mode = "path"; self._wp = [np.asarray(p, float) for p in points]; self._speed = speed; self._orbit = None

  def orbit(self, center, radius: float, alt: float, omega: float = 0.25):
    self.mode = "orbit"; self._orbit = (np.asarray(center, float), radius, alt, omega); self._wp = []

  def land(self, pad):
    self.mode = "land"; self.target = np.asarray(pad, float) + np.array([0, 0, 0.12]); self._wp = []

  # --------------------------------------------------------------------- state
  def state(self, d: mujoco.MjData):
    p = d.qpos[self.qadr:self.qadr + 3].copy(); q = d.qpos[self.qadr + 3:self.qadr + 7].copy()
    v = d.qvel[self.vadr:self.vadr + 3].copy(); w = d.qvel[self.vadr + 3:self.vadr + 6].copy()   # w in body frame
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return p, R.reshape(3, 3), v, w

  # --------------------------------------------------------------------- control
  def step(self, d: mujoco.MjData) -> np.ndarray:
    dt = self.model.opt.timestep; self._t += dt
    p, R, v, w = self.state(d)
    vel_ff = np.zeros(3)
    if self.mode == "path" and self._wp:
      tgt = self._wp[0]; delta = tgt - p; dist = np.linalg.norm(delta)
      if dist < 1.0 and len(self._wp) > 1:
        self._wp.pop(0); tgt = self._wp[0]; delta = tgt - p; dist = np.linalg.norm(delta)
      vel_ff = delta / max(dist, 1e-6) * min(self._speed, dist)
      last = len(self._wp) == 1
      vel_ff = vel_ff * (min(1.0, dist / 6.0) if last else 1.0)     # ease into the final waypoint
      self.target = tgt if dist < 3.0 else p + vel_ff * 0.5
      self.yaw_target = math.atan2(delta[1], delta[0]) if np.linalg.norm(delta[:2]) > 4.0 else self.yaw_target
    elif self.mode == "orbit" and self._orbit is not None:
      c, r, alt, om = self._orbit
      a = om * self._t
      self.target = np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), alt])
      vel_ff = np.array([-r * om * math.sin(a), r * om * math.cos(a), 0.0])
      self.yaw_target = math.atan2(c[1] - self.target[1], c[0] - self.target[0])   # camera on the target
    elif self.mode == "land":
      if p[2] - self.target[2] > 0.3:
        self.target = np.array([self.target[0], self.target[1], self.target[2]])
        vel_ff = np.array([0, 0, -max(0.4, min(1.5, 0.5 * (p[2] - self.target[2])))])

    # position loop -> desired acceleration -> thrust vector
    e = self.target - p
    v_des = self.kp_pos * e + vel_ff
    vmax = min(self.max_speed, getattr(self, "_speed", self.max_speed)) if self.mode == "path" else self.max_speed
    sp = np.linalg.norm(v_des)
    if sp > vmax:
      v_des *= vmax / sp
    a_des = self.kd_pos * (v_des - v) + np.array([0, 0, self.g])
    tilt_lim = math.tan(self.max_tilt)
    a_xy = a_des[:2]; n = np.linalg.norm(a_xy)
    if n > tilt_lim * a_des[2]:
      a_des[:2] *= tilt_lim * a_des[2] / n
    a_des[2] = max(a_des[2], 0.3 * self.g)
    thrust = self.mass * float(a_des @ R[:, 2])
    # desired attitude: z_b along a_des, heading yaw_target
    zb = a_des / np.linalg.norm(a_des)
    xc = np.array([math.cos(self.yaw_target), math.sin(self.yaw_target), 0.0])
    yb = np.cross(zb, xc); yb /= np.linalg.norm(yb); xb = np.cross(yb, zb)
    Rd = np.stack([xb, yb, zb], 1)
    eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
    tau = self.I * (-self.kp_att * eR * np.array([1, 1, self.kp_yaw / self.kp_att])
                    - self.kd_att * w * np.array([1, 1, self.kd_yaw / self.kd_att])) * 40.0
    f = self.Minv @ np.array([thrust, *tau])
    f = np.clip(f, 0.0, self.t_max)
    d.ctrl[self.act] = f
    # battery: electrical power scales with thrust^1.5 (momentum theory), normalised to the hover figure
    hover_f = self.mass * self.g / 4
    p_el = HOVER_W_PER_KG * self.mass * float(np.mean((f / hover_f) ** 1.5))
    self.battery_wh = max(0.0, self.battery_wh - p_el * dt / 3600.0)
    return f


def _vee(S):
  return np.array([S[2, 1], S[0, 2], S[1, 0]])
