"""GNDM-MagInsert-Inspire-G1-v0: seat a magazine in a mounted weapon with the G1 right arm + Inspire hand.

First reload skill. The weapon sits in a fixed mount above the table, muzzle to the robot's left, magwell facing down.
Its magazine stands upright on the table. The robot grasps the magazine with its fingers, lifts it under the gun,
lines it up with the well and pushes it in until the catch latches.

Collision is the box decomposition from sim/assets/build_magwells.py (original meshes are visuals only), so the
magazine only enters a well it is lined up with (1.0-1.5 mm clearance per side). The catch is a weld between gun and
magazine at the seated pose, switched on by a per-step event once the magazine is within 3 mm / 5 deg of the seat:
part of the weapon, not a force on the robot.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from gndm_train.assets.weapons import (get_gun_mount_spec, get_magazine_spec, magazine_bottom_c, magazine_grasp_c,
                                       magwell, _mat2quat)
from gndm_train.tasks.g1_dex_grasp_env_cfg import (TABLE_TOP_Z, _HANDS, _grasp_sensors, _contact_found,
                                                   gndm_dex_grasp_env_cfg, gndm_dex_grasp_ppo_runner_cfg)

SEAT_WORLD = (0.40, -0.14, TABLE_TOP_Z + 0.30)   # where the seat point sits (env frame); gun yawed +90 deg
GUN_YAW = math.pi / 2
MAG_SPAWN_X = (0.27, 0.34)                        # in front of the gun's footprint (the gun lies along y at x ~0.40)
MAG_SPAWN_Y = (-0.30, -0.10)


# ------------------------------------------------------------------------------------------------ geometry helpers

def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.stack([
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


class _MagGeom:
  """Per-env magazine-vs-seat state, cached once per env step."""

  def __init__(self, env, wid: str):
    mw = magwell(wid)
    dev = env.device
    self.seat_p = torch.tensor(mw["seat_m"], device=dev, dtype=torch.float32)
    self.seat_R = torch.tensor(mw["frame_R"], device=dev, dtype=torch.float32)
    self.depth = float(mw["well_depth_m"])
    b0 = mw["magazine_boxes"][0]["center"]
    self.grip_local = torch.tensor([b0[0], b0[1], magazine_grasp_c(wid)], device=dev, dtype=torch.float32)
    self.step = -1

  def update(self, env):
    if self.step == env.common_step_counter:
      return self
    self.step = env.common_step_counter
    gun, mag = env.scene["gun"].data, env.scene["magazine"].data
    Rg = _quat_to_mat(gun.root_link_quat_w); Rm = _quat_to_mat(mag.root_link_quat_w)
    self.Rs = Rg @ self.seat_R                                          # seat frame in world
    self.ps = gun.root_link_pos_w + (Rg @ self.seat_p.unsqueeze(-1)).squeeze(-1)
    self.pm = mag.root_link_pos_w; self.Rm = Rm
    e = (self.Rs.transpose(-1, -2) @ (self.pm - self.ps).unsqueeze(-1)).squeeze(-1)
    self.gap = -e[:, 2]                                                 # 0 when seated, > 0 below the seat
    self.lateral = e[:, :2].norm(dim=-1)
    self.cos_axis = (self.Rs[:, :, 2] * Rm[:, :, 2]).sum(-1)            # insertion axes aligned -> 1
    tr = (self.Rs.transpose(-1, -2) @ Rm).diagonal(dim1=-2, dim2=-1).sum(-1)
    self.angle = torch.acos(((tr - 1) / 2).clamp(-1, 1))
    self.mouth = self.ps - self.Rs[:, :, 2] * self.depth                # well entrance on the axis
    self.grip_w = self.pm + (Rm @ self.grip_local.unsqueeze(-1)).squeeze(-1)
    return self


def _geom(env, wid: str) -> _MagGeom:
  g = getattr(env, "_gndm_mag_geom", None)
  if g is None:
    g = env._gndm_mag_geom = _MagGeom(env, wid)
  return g.update(env)


def _latched(env) -> torch.Tensor:
  eid = getattr(env, "_gndm_latch_id", None)
  if eid is None:
    eid = env._gndm_latch_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, "mag_latch")
  return env.sim.data.eq_active[:, eid].bool()


# ------------------------------------------------------------------------------------------------ events

def latch_step(env, env_ids, wid: str, gap_tol: float = 0.003, lat_tol: float = 0.003, ang_tol_deg: float = 5.0):
  """The magazine catch: engage the gun<-magazine weld once the magazine is seated within tolerance."""
  g = _geom(env, wid)
  seated = (g.gap < gap_tol) & (g.gap > -0.004) & (g.lateral < lat_tol) & (g.angle < math.radians(ang_tol_deg))
  eid = env._gndm_latch_id if hasattr(env, "_gndm_latch_id") else (_latched(env), env._gndm_latch_id)[1]
  ea = env.sim.data.eq_active
  ea[:, eid] = ea[:, eid] | seated.to(ea.dtype)


def latch_reset(env, env_ids):
  _latched(env)
  if env_ids is None:
    env.sim.data.eq_active[:, env._gndm_latch_id] = False
  else:
    env.sim.data.eq_active[env_ids, env._gndm_latch_id] = False


# ------------------------------------------------------------------------------------------------ observations

def obs_ee_to_grip(env, wid: str, site: str = "grasp_site") -> torch.Tensor:
  robot = env.scene["robot"]
  sid = robot.find_sites(site)[0][0]
  return _geom(env, wid).grip_w - robot.data.site_pos_w[:, sid]


def obs_mag_to_mouth(env, wid: str) -> torch.Tensor:
  g = _geom(env, wid)
  return g.mouth - g.pm


def obs_axes(env, wid: str) -> torch.Tensor:
  g = _geom(env, wid)
  return torch.cat([g.Rm[:, :, 2], g.Rm[:, :, 0], g.Rs[:, :, 2]], -1)


def obs_seat_state(env, wid: str) -> torch.Tensor:
  g = _geom(env, wid)
  return torch.stack([g.gap, g.lateral, g.angle, _latched(env).float()], -1)


# ------------------------------------------------------------------------------------------------ rewards

def r_reach(env, wid: str, site: str = "grasp_site", std: float = 0.15) -> torch.Tensor:
  d = obs_ee_to_grip(env, wid, site).norm(dim=-1)
  return 1.0 - torch.tanh(d / std)


def _grasped(env) -> torch.Tensor:
  return (_contact_found(env, "thumb_obj") & _contact_found(env, "fingers_obj")).float()


def r_lift(env, wid: str, rest_z: float, full: float = 0.12) -> torch.Tensor:
  g = _geom(env, wid)
  return ((g.pm[:, 2] - rest_z) / full).clamp(0, 1) * _grasped(env)


def r_approach(env, wid: str, std: float = 0.08) -> torch.Tensor:
  """Grasped magazine top toward the well mouth (or held in the well)."""
  g = _geom(env, wid)
  d = (g.mouth - g.pm).norm(dim=-1)
  inside = (g.gap < g.depth) & (g.lateral < 0.01)
  return torch.where(inside, torch.ones_like(d), 1.0 - torch.tanh(d / std)) * _grasped(env)


def _lifted(env, wid: str, rest_z: float, min_lift: float = 0.03) -> torch.Tensor:
  return (_geom(env, wid).pm[:, 2] > rest_z + min_lift).float()


def r_align(env, wid: str, rest_z: float, near: float = 0.10) -> torch.Tensor:
  """Insertion axes lined up (cos 0.9 -> 0, 1 -> 1) while the lifted magazine is near the mouth.

  Lift-gated: v0b learned to slide the magazine under the gun on the table and collect align there (the mouth is
  only ~8 cm above a standing magazine), so it never lifted. Off to the side above the seat no longer counts either.
  """
  g = _geom(env, wid)
  close = ((g.mouth - g.pm).norm(dim=-1) < near) | ((g.gap < g.depth) & (g.lateral < 0.02))
  return ((g.cos_axis - 0.9) / 0.1).clamp(0, 1) * close.float() * _grasped(env) * _lifted(env, wid, rest_z)


def r_funnel(env, wid: str, rest_z: float, lat_scale: float = 0.03) -> torch.Tensor:
  """Dense insertion shaping: height progress from the table to the seat, weighted by centring on the well axis."""
  g = _geom(env, wid)
  climb = ((g.pm[:, 2] - rest_z) / (g.ps[:, 2] - rest_z).clamp(min=0.05)).clamp(0, 1)
  centred = torch.exp(-g.lateral / lat_scale)                         # 0.37 at 3 cm, 0.72 at 1 cm
  upright = ((g.cos_axis - 0.9) / 0.1).clamp(0, 1)
  return climb * centred * upright * _grasped(env)


def r_insert(env, wid: str) -> torch.Tensor:
  """Insertion depth 0..1 while inside the well footprint."""
  g = _geom(env, wid)
  prog = ((g.depth + 0.01 - g.gap) / (g.depth + 0.01)).clamp(0, 1)
  return prog * (g.lateral < 0.006).float()


def r_seated(env) -> torch.Tensor:
  return _latched(env).float()


def mag_dropped(env, min_z: float = TABLE_TOP_Z - 0.08) -> torch.Tensor:
  return env.scene["magazine"].data.root_link_pos_w[:, 2] < min_z


def mag_success(env) -> torch.Tensor:
  return _latched(env)


# ------------------------------------------------------------------------------------------------ config

def _gun_pose(wid: str):
  mw = magwell(wid)
  c, s = math.cos(GUN_YAW), math.sin(GUN_YAW)
  Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
  pos = np.array(SEAT_WORLD) - Rz @ np.array(mw["seat_m"])
  return tuple(float(x) for x in pos), (math.cos(GUN_YAW / 2), 0.0, 0.0, math.sin(GUN_YAW / 2))


def _add_latch(wid: str):
  mw = magwell(wid)

  def fn(spec: mujoco.MjSpec):
    eq = spec.add_equality(name="mag_latch", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                           name1="gun/gun", name2="magazine/magazine", active=False)
    eq.data[0:3] = [0, 0, 0]; eq.data[3:6] = mw["seat_m"]; eq.data[6:10] = _mat2quat(mw["frame_R"]); eq.data[10] = 1.0
    eq.solref = (0.01, 1.0)
  return fn


def gndm_mag_insert_env_cfg(wid: str = "m4a1", play: bool = False, hand: str = "inspire") -> ManagerBasedRlEnvCfg:
  cfg = gndm_dex_grasp_env_cfg(play=play, hand=hand)
  gpos, grot = _gun_pose(wid)
  z_mag = TABLE_TOP_Z - magazine_bottom_c(wid) + 0.002
  cfg.scene.entities.pop("block")
  cfg.scene.entities["gun"] = EntityCfg(spec_fn=lambda: get_gun_mount_spec(wid),
                                        init_state=EntityCfg.InitialStateCfg(pos=gpos, rot=grot))
  cfg.scene.entities["magazine"] = EntityCfg(
    spec_fn=lambda: get_magazine_spec(wid),
    init_state=EntityCfg.InitialStateCfg(pos=(sum(MAG_SPAWN_X) / 2, sum(MAG_SPAWN_Y) / 2, z_mag)))
  cfg.scene.spec_fn = _add_latch(wid)
  cfg.commands = {}

  reset = cfg.events["reset_table"].func
  cfg.events["reset_magazine"] = EventTermCfg(func=reset, mode="reset", params={
    "pose_range": {"x": (MAG_SPAWN_X[0] - sum(MAG_SPAWN_X) / 2, MAG_SPAWN_X[1] - sum(MAG_SPAWN_X) / 2),
                   "y": (MAG_SPAWN_Y[0] - sum(MAG_SPAWN_Y) / 2, MAG_SPAWN_Y[1] - sum(MAG_SPAWN_Y) / 2),
                   "yaw": (-math.pi, math.pi)},
    "velocity_range": {}, "asset_cfg": SceneEntityCfg("magazine")})
  cfg.events["reset_gun"] = EventTermCfg(func=reset, mode="reset", params={
    "pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("gun")})
  cfg.events["latch_reset"] = EventTermCfg(func=latch_reset, mode="reset")
  cfg.events["latch"] = EventTermCfg(func=latch_step, mode="step", params={"wid": wid})
  cfg.events["block_mass"].params["asset_cfg"] = SceneEntityCfg("magazine", body_names=("magazine",))
  m0 = float(get_magazine_spec(wid).compile().body_mass[1])
  cfg.events["block_mass"].params["ranges"] = (0.8 * m0, 1.2 * m0)

  W = {"wid": wid}
  obs = cfg.observations["actor"].terms
  for k in ("ee_to_cube", "cube_to_goal"):
    obs.pop(k)
  obs["ee_to_grip"] = ObservationTermCfg(func=obs_ee_to_grip, params=W)
  obs["mag_to_mouth"] = ObservationTermCfg(func=obs_mag_to_mouth, params=W)
  obs["axes"] = ObservationTermCfg(func=obs_axes, params=W)
  obs["seat_state"] = ObservationTermCfg(func=obs_seat_state, params=W)
  cfg.observations["critic"].terms = {**obs}

  for k in ("lift", "lift_precise", "opposed_grasp", "fingertip_touch", "grasped_lift"):
    cfg.rewards.pop(k, None)
  cfg.scene.sensors = _grasp_sensors("magazine", "magazine", hand)
  from gndm_train.tasks.g1_dex_grasp_env_cfg import fingertip_touch, opposed_grasp
  G = {"thumb_sensor": "thumb_obj", "finger_sensor": "fingers_obj"}
  cfg.rewards["reach"] = RewardTermCfg(func=r_reach, weight=1.0, params=W)
  cfg.rewards["fingertip_touch"] = RewardTermCfg(func=fingertip_touch, weight=0.5, params=G)
  cfg.rewards["opposed_grasp"] = RewardTermCfg(func=opposed_grasp, weight=1.0, params=G)
  R = {**W, "rest_z": z_mag}
  cfg.rewards["lift"] = RewardTermCfg(func=r_lift, weight=3.0, params={**R, "full": 0.08})   # mouth is ~8 cm up
  cfg.rewards["approach"] = RewardTermCfg(func=r_approach, weight=2.0, params=W)
  cfg.rewards["align"] = RewardTermCfg(func=r_align, weight=2.0, params=R)
  cfg.rewards["funnel"] = RewardTermCfg(func=r_funnel, weight=4.0, params=R)
  cfg.rewards["insert"] = RewardTermCfg(func=r_insert, weight=4.0, params=W)
  cfg.rewards["seated"] = RewardTermCfg(func=r_seated, weight=8.0)

  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "mag_dropped": TerminationTermCfg(func=mag_dropped),
  }
  from mjlab.managers.metrics_manager import MetricsTermCfg
  cfg.metrics = {"seated": MetricsTermCfg(func=lambda env: mag_success(env).float(), reduce="last"),
                 "grasped": MetricsTermCfg(func=lambda env: _grasped(env))}
  cfg.episode_length_s = 12.0
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 2000
  if play:
    cfg.episode_length_s = int(1e9)
  return cfg


def gndm_mag_insert_ppo_runner_cfg():
  rl = gndm_dex_grasp_ppo_runner_cfg()
  rl.experiment_name = "gndm_g1_mag_insert"
  rl.max_iterations = 6000
  return rl
