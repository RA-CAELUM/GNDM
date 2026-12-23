"""Draw from the robot's own loadout: magazines from pouches, the pistol from its holster.

The G1 wears no plate carrier, so the loadout is modelled as rigid pouch / holster shells fixed to its links:

  rifle magazines   three pouches across the front of the torso (torso_link); the left (support) hand draws
  pistol magazine   one pouch on the left hip / upper thigh (left_hip_pitch_link); the left hand draws
  pistol            a holster on the right hip / upper thigh (right_hip_pitch_link), muzzle down; the right hand draws

Why the hip and not mid-thigh: with the legs straight and the torso upright, the Inspire grasp point reaches down to
z ~0.55 m, and the thigh spans z 0.35-0.54 m, so a drop-leg rig would be out of reach. High-ride mounts at z ~0.6-0.7
are within ~2 cm of the arm's workspace.

The drawn item is a free body. A weld between the pouch's link and the item holds it while stowed: retention, like a
pouch flap or a holster's friction lock. It is equipment, not a force on the robot. The weld switches off only on a
physical event: an opposed thumb + finger grasp on the item (for the pistol, also with the hand at the grip). The
item then has to be pulled out of the shell, which is open only at the top. Rewards are staged: reach, grasp,
release, extraction progress, then carrying the item to a ready pose in front of the chest and holding it there.
"""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import torch

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.spec_config import CollisionCfg

from gndm_train.assets.g1_inspire_arm import BODY_LINKS, get_g1_inspire_arm_spec, side_names
from gndm_train.assets.weapons import (get_magazine_spec, get_weapon_spec, magazine_mass, magwell, weapon_specs)
from gndm_train.tasks.g1_dex_grasp_env_cfg import (_INSPIRE_ACTION_SCALE, _INSPIRE_ACTUATORS, _contact_found,
                                                   fingertip_touch, gndm_dex_grasp_env_cfg, gndm_dex_grasp_ppo_runner_cfg,
                                                   opposed_grasp)

RIFLE_MAG_WEAPONS = ("m4a1", "sig_mcx_spear", "gd_rm277")
PISTOL_WEAPONS = ("glock_17", "glock_34")

WALL, CLEAR = 0.004, 0.002                 # shell wall thickness, clearance per side
COVER = 0.55                               # fraction of a magazine's length inside its pouch
CHEST_X, CHEST_Z_TOP = 0.075, 1.02         # torso front surface (x) at the pouches; magazine tops
SLOT_GAP = 0.008                           # between neighbouring chest pouches
HIP_Y = 0.165                              # hip / upper-thigh side surface (|y|) at z 0.55-0.65
PISTOL_MAG_TOP_Z = 0.70
PISTOL_GRIP_Z = 0.68                       # holstered pistol's grip origin
READY = {"rifle_mag": (0.32, 0.02, 0.95), "pistol_mag": (0.30, -0.02, 0.98), "pistol": (0.30, -0.10, 1.00)}


def _quat(R) -> tuple:
  q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return tuple(float(x) for x in q)


def _rot_z(a):
  c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rot_y(a):
  c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _mag_extent(wid):
  B = magwell(wid)["magazine_boxes"]
  lo = np.min([np.array(b["center"]) - b["half"] for b in B], 0)
  hi = np.max([np.array(b["center"]) + b["half"] for b in B], 0)
  return lo, hi


def loadout(item: str, wid: str) -> dict:
  """World-frame stowed pose of the drawn item, its mount link, the shell boxes (item frame) and the reward points.

  item: "rifle_mag" | "pistol_mag" | "pistol". Item frames: magazines use their magazine frame (origin at the top,
  +z = insertion axis, the magazine below); the pistol uses the weapon frame (origin at the grip, +x muzzle, +z up).
  """
  if item in ("rifle_mag", "pistol_mag"):
    lo, hi = _mag_extent(wid); L = -lo[2]
    if item == "rifle_mag":   # broad side out from the chest: magazine x (front-back) runs along the body's y
      R = _rot_z(math.pi / 2); half_t = 0.5 * (hi[1] - lo[1]); cy = 0.5 * (hi[1] + lo[1])
      pitch = (hi[0] - lo[0]) + 2 * (WALL + CLEAR) + SLOT_GAP     # three pouches across the front, live one left
      slots = (pitch, 0.0, -pitch)
      pos = np.array([CHEST_X + WALL + CLEAR + half_t - cy, slots[0], CHEST_Z_TOP]); mount = "torso_link"
    else:                     # flat side against the left hip, front-back along x
      R = np.eye(3); half_t = 0.5 * (hi[1] - lo[1]); cy = 0.5 * (hi[1] + lo[1])
      pos = np.array([0.0, HIP_Y + WALL + CLEAR + half_t - cy, PISTOL_MAG_TOP_Z]); mount = "left_hip_pitch_link"
      slots = (pos[1],)
    z0, z1 = lo[2] - WALL, lo[2] + COVER * L
    bx = (lo[0] - CLEAR - WALL, hi[0] + CLEAR + WALL); by = (lo[1] - CLEAR - WALL, hi[1] + CLEAR + WALL)
    boxes = [  # (center, half) in the item frame: four walls and a floor
      ((bx[0] + WALL / 2, 0.5 * sum(by), 0.5 * (z0 + z1)), (WALL / 2, 0.5 * (by[1] - by[0]), 0.5 * (z1 - z0))),
      ((bx[1] - WALL / 2, 0.5 * sum(by), 0.5 * (z0 + z1)), (WALL / 2, 0.5 * (by[1] - by[0]), 0.5 * (z1 - z0))),
      ((0.5 * sum(bx), by[0] + WALL / 2, 0.5 * (z0 + z1)), (0.5 * (bx[1] - bx[0]), WALL / 2, 0.5 * (z1 - z0))),
      ((0.5 * sum(bx), by[1] - WALL / 2, 0.5 * (z0 + z1)), (0.5 * (bx[1] - bx[0]), WALL / 2, 0.5 * (z1 - z0))),
      ((0.5 * sum(bx), 0.5 * sum(by), z0 + WALL / 2), (0.5 * (bx[1] - bx[0]), 0.5 * (by[1] - by[0]), WALL / 2)),
    ]
    grip = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), -0.25 * (1 - COVER) * L * 2])  # exposed part
    return {"item": item, "wid": wid, "R": R, "pos": pos, "mount": mount, "boxes": boxes, "grip": grip,
            "extract": COVER * L + 0.01, "axis_local": np.array([0, 0, 1.0]), "ready_axis": np.array([0, 0, 1.0]),
            "ready": np.array(READY[item]), "side": "left", "mass": magazine_mass(wid), "slots": slots}
  # pistol: muzzle down, grip pointing back, slide top forward, its left side against the right hip
  p = weapon_specs(wid)["physics"]; lo, hi = np.array(p["bbox_min_m"]), np.array(p["bbox_max_m"])
  R = _rot_y(math.pi / 2)
  half_t = 0.5 * (hi[1] - lo[1])
  pos = np.array([0.0, -(HIP_Y + WALL + CLEAR + half_t), PISTOL_GRIP_Z])
  x0, x1 = 0.035, hi[0] + CLEAR            # weapon x covered (forward of the grip to past the muzzle)
  zt = hi[2] + CLEAR                       # slide top
  zb = lo[2] - CLEAR                       # below the trigger guard
  yb = (lo[1] - CLEAR - WALL, hi[1] + CLEAR + WALL)
  boxes = [
    ((0.5 * (x0 + x1), yb[0] + WALL / 2, 0.5 * (zb + zt)), (0.5 * (x1 - x0), WALL / 2, 0.5 * (zt - zb))),   # sides
    ((0.5 * (x0 + x1), yb[1] - WALL / 2, 0.5 * (zb + zt)), (0.5 * (x1 - x0), WALL / 2, 0.5 * (zt - zb))),
    ((0.5 * (x0 + x1), 0.0, zt + WALL / 2), (0.5 * (x1 - x0), 0.5 * (yb[1] - yb[0]), WALL / 2)),           # front
    ((x1 + WALL / 2, 0.0, 0.5 * (zb + zt)), (WALL / 2, 0.5 * (yb[1] - yb[0]), 0.5 * (zt - zb + 2 * WALL))),  # floor
    ((0.5 * (x0 + x1), 0.0, zb - WALL / 2), (0.5 * (x1 - x0), 0.5 * (yb[1] - yb[0]), WALL / 2)),           # back
  ]
  return {"item": "pistol", "wid": wid, "R": R, "pos": pos, "mount": "right_hip_pitch_link", "boxes": boxes,
          "grip": np.array([-0.005, 0.0, 0.0]), "extract": x1 - x0 + 0.01, "axis_local": np.array([1.0, 0, 0]),
          "ready_axis": np.array([1.0, 0, 0]), "ready": np.array(READY["pistol"]), "side": "right",
          "mass": float(p["mass_kg"])}


def _robot_spec_fn(lo: dict):
  """Robot spec with the shells (and, for rifle magazines, two more stowed dummy magazines) on their links."""
  def fn():
    spec = get_g1_inspire_arm_spec(lo["side"], body_collision=True)
    m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    def place(body_name, p_w, R_w):
      b = m.body(body_name); Rb = d.xmat[b.id].reshape(3, 3); pb = d.xpos[b.id]
      return Rb.T @ (p_w - pb), Rb.T @ R_w
    shells = [(lo["pos"], lo["R"])]
    if lo["item"] == "rifle_mag":
      shells += [(np.array([lo["pos"][0], y, lo["pos"][2]]), lo["R"]) for y in lo["slots"][1:]]
    for si, (p_item, R_item) in enumerate(shells):
      for k, (c, h) in enumerate(lo["boxes"]):
        pl, Rl = place(lo["mount"], p_item + R_item @ np.array(c), R_item)
        spec.body(lo["mount"]).add_geom(name=f"shell{si}_{k}_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=tuple(pl), quat=_quat(Rl), size=tuple(h), rgba=(0.24, 0.27, 0.18, 1.0),
                                        friction=(0.5, 0.005, 0.0001), density=0.0)
      if si > 0:   # spare magazines: visual props fixed in their pouches
        lo_m, hi_m = _mag_extent(lo["wid"]); c = 0.5 * (lo_m + hi_m); h = 0.5 * (hi_m - lo_m)
        pl, Rl = place(lo["mount"], p_item + R_item @ c, R_item)
        spec.body(lo["mount"]).add_geom(name=f"spare_mag{si}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=tuple(pl),
                                        quat=_quat(Rl), size=tuple(h), contype=0, conaffinity=0, density=0.0,
                                        rgba=(0.2, 0.2, 0.22, 1.0))
    return spec
  return fn


def _retention(lo: dict):
  """Scene hook: the stowed item's weld to its pouch link (active at reset, released by the release event)."""
  def fn(spec: mujoco.MjSpec):
    m = get_g1_inspire_arm_spec(lo["side"]).compile(); d = mujoco.MjData(m); mujoco.mj_kinematics(m, d)
    b = m.body(lo["mount"]); Rb = d.xmat[b.id].reshape(3, 3); pb = d.xpos[b.id]
    eq = spec.add_equality(name="retention", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                           name1=f"robot/{lo['mount']}", name2=f"item/{_item_body(lo)}", active=True)
    eq.data[0:3] = [0, 0, 0]; eq.data[3:6] = Rb.T @ (lo["pos"] - pb); eq.data[6:10] = _quat(Rb.T @ lo["R"])
    eq.data[10] = 1.0
    eq.solref = (0.01, 1.0)
  return fn


def _item_body(lo):
  return "magazine" if lo["item"] != "pistol" else "weapon"


# ---------------------------------------------------------------------------------------------- state / rewards

class _ItemState:
  def __init__(self, env, lo: dict):
    dev = env.device
    self.lo = lo
    self.grip_l = torch.tensor(lo["grip"], device=dev, dtype=torch.float32)
    self.axis_l = torch.tensor(lo["axis_local"], device=dev, dtype=torch.float32)
    self.ready_axis = torch.tensor(lo["ready_axis"], device=dev, dtype=torch.float32)
    self.stow_z = float(lo["pos"][2]); self.extract = float(lo["extract"])
    self.ready_l = torch.tensor(lo["ready"], device=dev, dtype=torch.float32)
    self.step = -1

  def update(self, env):
    if self.step == env.common_step_counter:
      return self
    self.step = env.common_step_counter
    it = env.scene["item"].data
    from gndm_train.tasks.g1_mag_insert_env_cfg import _quat_to_mat
    R = _quat_to_mat(it.root_link_quat_w); self.p = it.root_link_pos_w
    origin = env.scene.env_origins
    self.p_l = self.p - origin
    self.grip_w = self.p + (R @ self.grip_l.unsqueeze(-1)).squeeze(-1)
    self.axis_w = (R @ self.axis_l.unsqueeze(-1)).squeeze(-1)
    self.ready_w = origin + self.ready_l
    self.rise = self.p_l[:, 2] - self.stow_z
    self.out = (self.rise / self.extract).clamp(0, 1)
    return self


def _st(env, lo) -> _ItemState:
  s = getattr(env, "_gndm_item_state", None)
  if s is None:
    s = env._gndm_item_state = _ItemState(env, lo)
  return s.update(env)


def _eq_id(env) -> int:
  eid = getattr(env, "_gndm_retention_id", None)
  if eid is None:
    eid = env._gndm_retention_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, "retention")
  return eid


def _held(env) -> torch.Tensor:
  return env.sim.data.eq_active[:, _eq_id(env)].bool()


def _grasped(env) -> torch.Tensor:
  return (_contact_found(env, "thumb_obj") & _contact_found(env, "fingers_obj")).float()


def _hand_at_grip(env, lo, tol: float) -> torch.Tensor:
  robot = env.scene["robot"]; sid = robot.find_sites("grasp_site")[0][0]
  return (robot.data.site_pos_w[:, sid] - _st(env, lo).grip_w).norm(dim=-1) < tol


def release_step(env, env_ids, lo: dict, grip_tol: float = 0.05):
  """Pouch / holster retention lets go of an item that is gripped: opposed grasp (+ hand at the pistol's grip)."""
  ok = _grasped(env).bool()
  if lo["item"] == "pistol":
    ok = ok & _hand_at_grip(env, lo, grip_tol)
  ea = env.sim.data.eq_active; eid = _eq_id(env)
  ea[:, eid] = (ea[:, eid].bool() & ~ok).to(ea.dtype)


def retention_reset(env, env_ids):
  eid = _eq_id(env)
  if env_ids is None:
    env.sim.data.eq_active[:, eid] = True
  else:
    env.sim.data.eq_active[env_ids, eid] = True


def obs_hand_to_grip(env, lo):
  robot = env.scene["robot"]; sid = robot.find_sites("grasp_site")[0][0]
  return _st(env, lo).grip_w - robot.data.site_pos_w[:, sid]


def obs_item_to_ready(env, lo):
  s = _st(env, lo); return s.ready_w - s.grip_w


def obs_item_state(env, lo):
  s = _st(env, lo)
  return torch.cat([s.axis_w, torch.stack([s.out, _held(env).float(), _grasped(env)], -1)], -1)


def r_reach(env, lo, std: float = 0.12):
  return 1.0 - torch.tanh(obs_hand_to_grip(env, lo).norm(dim=-1) / std)


def r_released(env, lo):
  return (~_held(env)).float() * _grasped(env)


def r_extract(env, lo):
  return _st(env, lo).out * _grasped(env) * (~_held(env)).float()


def _clear(env, lo):
  return (_st(env, lo).out >= 1.0).float() * (~_held(env)).float()


def r_ready(env, lo, std: float = 0.12):
  s = _st(env, lo); d = (s.ready_w - s.grip_w).norm(dim=-1)
  return (1.0 - torch.tanh(d / std)) * _grasped(env) * _clear(env, lo)


def r_ready_pose(env, lo, near: float = 0.06):
  """Ready orientation (magazine feed lips up / pistol muzzle forward), paid near the ready point."""
  s = _st(env, lo); d = (s.ready_w - s.grip_w).norm(dim=-1)
  cos = (s.axis_w * s.ready_axis).sum(-1)
  return ((cos - 0.7) / 0.3).clamp(0, 1) * (d < near).float() * _grasped(env) * _clear(env, lo)


def r_hold(env, lo):
  s = _st(env, lo); d = (s.ready_w - s.grip_w).norm(dim=-1)
  cos = (s.axis_w * s.ready_axis).sum(-1)
  return ((d < 0.03) & (cos > 0.95)).float() * _grasped(env) * _clear(env, lo)


def item_dropped(env, lo):
  s = _st(env, lo)
  return (s.p_l[:, 2] < 0.35) | ((~_held(env)) & (_grasped(env) < 0.5) & (s.rise < -0.05))


def item_success(env, lo):
  return r_hold(env, lo) > 0.5


# ---------------------------------------------------------------------------------------------- config

def _side_regex(expr: str, side: str) -> str:
  return expr if side == "right" else expr.replace("right_", "left_").replace("R_", "L_")


def gndm_loadout_draw_env_cfg(item: str, wid: str, play: bool = False) -> ManagerBasedRlEnvCfg:
  lo = loadout(item, wid)
  side = lo["side"]; n = side_names(side)
  cfg = gndm_dex_grasp_env_cfg(play=play, hand="inspire")
  pre_arm, pre_hand = n["prefix"]

  # robot: the drawing arm + hand, its body collidable for the hand, shells on the links
  hand_pat = rf"({pre_hand}.*|{pre_arm}wrist_.*)_collision\d*"
  arm_pat = rf"{pre_arm}(shoulder|elbow)_.*_collision\d*"
  body_pat = r"(" + "|".join(BODY_LINKS) + r")_collision\d*"
  shell_pat = r"shell\d+_\d+_collision"
  coll = CollisionCfg(geom_names_expr=(hand_pat, arm_pat, body_pat, shell_pat),
                      contype={body_pat: 2, ".*": 1}, conaffinity={hand_pat: 3, body_pat: 0, ".*": 1},
                      condim={shell_pat: 3, body_pat: 3, ".*": 4}, priority={hand_pat: 1, ".*": 0},
                      friction={hand_pat: (1.0, 0.01, 0.001), ".*": (0.5, 0.005, 0.0001)})
  acts = tuple(dataclasses.replace(a, target_names_expr=tuple(_side_regex(e, side) for e in a.target_names_expr))
               for a in _INSPIRE_ACTUATORS)
  init = {".*": 0.0, f"{pre_arm}shoulder_pitch_joint": 0.2, f"{pre_arm}elbow_joint": 0.6}
  cfg.scene.entities = {
    "robot": EntityCfg(spec_fn=_robot_spec_fn(lo), init_state=EntityCfg.InitialStateCfg(joint_pos=init),
                       collisions=(coll,),
                       articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.95)),
  }
  q = _quat(lo["R"])
  if item == "pistol":
    item_spec = lambda: get_weapon_spec(wid, body_name="weapon", lying_on_side=False)
  else:
    item_spec = lambda: get_magazine_spec(wid, body_name="magazine")
  cfg.scene.entities["item"] = EntityCfg(spec_fn=item_spec,
                                         init_state=EntityCfg.InitialStateCfg(pos=tuple(lo["pos"]), rot=q))
  cfg.scene.spec_fn = _retention(lo)
  cfg.commands = {}
  act_joints = tuple(n["arm"]) + tuple(n["hand"])
  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.actuator_names = act_joints
  act.scale = {_side_regex(k, side): v for k, v in _INSPIRE_ACTION_SCALE.items()}

  # events
  base_reset = cfg.events["reset_base"].func
  for k in ("reset_table", "block_mass"):
    cfg.events.pop(k, None)
  cfg.events["reset_item"] = EventTermCfg(func=base_reset, mode="reset", params={
    "pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("item")})
  cfg.events["retention_reset"] = EventTermCfg(func=retention_reset, mode="reset")
  cfg.events["release"] = EventTermCfg(func=release_step, mode="step", params={"lo": lo})
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*",))
  tips = _side_regex(r"R_(thumb_distal|index_intermediate|middle_intermediate|ring_intermediate|pinky_intermediate)"
                     r"_collision\d*", side)
  for k in ("fingertip_friction_slide", "fingertip_friction_spin", "fingertip_friction_roll"):
    if k in cfg.events:
      cfg.events[k].params["asset_cfg"] = SceneEntityCfg("robot", geom_names=tips)
  item_body = _item_body(lo)
  from mjlab.envs.mdp.dr import body_mass
  cfg.events["item_mass"] = EventTermCfg(mode="startup", func=body_mass, params={
    "asset_cfg": SceneEntityCfg("item", body_names=(item_body,)), "operation": "abs", "distribution": "uniform",
    "ranges": (0.8 * lo["mass"], 1.2 * lo["mass"])})

  # observations
  P = {"lo": lo}
  obs = cfg.observations["actor"].terms
  for k in ("ee_to_cube", "cube_to_goal"):
    obs.pop(k, None)
  obs["hand_to_grip"] = ObservationTermCfg(func=obs_hand_to_grip, params=P)
  obs["item_to_ready"] = ObservationTermCfg(func=obs_item_to_ready, params=P)
  obs["item_state"] = ObservationTermCfg(func=obs_item_state, params=P)
  cfg.observations["critic"].terms = {**obs}

  # rewards
  for k in ("lift", "lift_precise", "opposed_grasp", "fingertip_touch", "grasped_lift"):
    cfg.rewards.pop(k, None)
  for k in ("joint_pos_limits", "joint_vel_hinge"):
    if k in cfg.rewards:
      cfg.rewards[k].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=act_joints)
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  thumb = _side_regex(r"R_thumb_distal", side); fingers = _side_regex(r"R_(index|middle)_intermediate", side)
  mk = lambda name, pat: ContactSensorCfg(name=name, primary=ContactMatch(mode="body", pattern=pat, entity="robot"),
                                          secondary=ContactMatch(mode="body", pattern=item_body, entity="item"),
                                          fields=("found", "pos"), reduce="maxforce", num_slots=1)
  cfg.scene.sensors = (mk("thumb_obj", thumb), mk("fingers_obj", fingers))
  G = {"thumb_sensor": "thumb_obj", "finger_sensor": "fingers_obj"}
  cfg.rewards["reach"] = RewardTermCfg(func=r_reach, weight=1.0, params={**P, "std": 0.30})   # hand starts 0.3-0.45 m away
  cfg.rewards["reach_fine"] = RewardTermCfg(func=r_reach, weight=1.0, params={**P, "std": 0.05})
  cfg.rewards["fingertip_touch"] = RewardTermCfg(func=fingertip_touch, weight=0.5, params=G)
  cfg.rewards["opposed_grasp"] = RewardTermCfg(func=opposed_grasp, weight=1.0, params=G)
  cfg.rewards["released"] = RewardTermCfg(func=r_released, weight=1.0, params=P)
  cfg.rewards["extract"] = RewardTermCfg(func=r_extract, weight=3.0, params=P)
  cfg.rewards["ready"] = RewardTermCfg(func=r_ready, weight=3.0, params=P)
  cfg.rewards["ready_pose"] = RewardTermCfg(func=r_ready_pose, weight=2.0, params=P)
  cfg.rewards["hold"] = RewardTermCfg(func=r_hold, weight=5.0, params=P)

  cfg.terminations = {
    "time_out": cfg.terminations["time_out"],
    "item_dropped": TerminationTermCfg(func=item_dropped, params=P),
  }
  from mjlab.managers.metrics_manager import MetricsTermCfg
  cfg.metrics = {"ready": MetricsTermCfg(func=lambda env: item_success(env, lo).float(), reduce="last"),
                 "released": MetricsTermCfg(func=lambda env: (~_held(env)).float(), reduce="last"),
                 "grasped": MetricsTermCfg(func=lambda env: _grasped(env))}
  cfg.episode_length_s = 8.0
  cfg.sim.nconmax = 200
  cfg.sim.njmax = 2400
  cfg.viewer.body_name = "torso_link"
  if play:
    cfg.episode_length_s = int(1e9)
  return cfg


def gndm_loadout_draw_ppo_runner_cfg(item: str):
  rl = gndm_dex_grasp_ppo_runner_cfg()
  rl.experiment_name = "gndm_g1_holster_draw" if item == "pistol" else "gndm_g1_mag_draw"
  rl.max_iterations = 2500
  return rl


DRAW_TASKS = (
  [(f"GNDM-MagDraw-{w}-Inspire-G1-v0", "rifle_mag", w) for w in RIFLE_MAG_WEAPONS]
  + [(f"GNDM-MagDraw-{w}-Inspire-G1-v0", "pistol_mag", w) for w in PISTOL_WEAPONS]
  + [(f"GNDM-HolsterDraw-{w}-Inspire-G1-v0", "pistol", w) for w in PISTOL_WEAPONS]
)
