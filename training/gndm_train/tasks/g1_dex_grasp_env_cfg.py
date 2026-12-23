"""GNDM-DexGrasp-G1-v0: dexterous grasp-and-lift with the G1's real right arm and stock Dex3-1 hand (fixed torso).

Phase 1 of the manipulation track (toward magazine handling / reloading): the robot reaches a block on a table,
grasps it with the 3-finger hand and carries it to a commanded 3-D target. Built on mjlab's lift-cube task
(staged reach -> bring reward, PPO). The arm is the real G1 7-DOF chain with Unitree joint limits and torque limits;
no floating hand, no assist forces.
"""

from __future__ import annotations

import mujoco
import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.tasks.manipulation.mdp import LiftingCommandCfg
from mjlab.utils.spec_config import CollisionCfg

from gndm_train.assets.g1_dex3_arm import RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS, get_g1_dex3_arm_spec

TABLE_TOP_Z = 0.70
TABLE_CENTER = (0.40, -0.15)
TABLE_HALF = (0.20, 0.30, 0.02)
BLOCK_HALF = (0.025, 0.025, 0.035)  # 5 x 5 x 7 cm block (phase 1a; a magazine-shaped object comes next)

# Arm gains follow the G1 training actuators (shoulder/elbow 40, wrist 20 N m/rad); the hand uses light gains sized to
# the Dex3 motor limits (1.4-2.45 N m).
_ACTUATORS = (
  BuiltinPositionActuatorCfg(target_names_expr=(r"right_(shoulder_.*|elbow)_joint",), stiffness=40.0, damping=2.0,
                             effort_limit=25.0, armature=0.006),
  BuiltinPositionActuatorCfg(target_names_expr=(r"right_wrist_roll_joint",), stiffness=20.0, damping=1.0,
                             effort_limit=25.0, armature=0.004),
  BuiltinPositionActuatorCfg(target_names_expr=(r"right_wrist_(pitch|yaw)_joint",), stiffness=20.0, damping=1.0,
                             effort_limit=5.0, armature=0.003),
  BuiltinPositionActuatorCfg(target_names_expr=(r"right_hand_thumb_0_joint",), stiffness=4.0, damping=0.1,
                             effort_limit=2.45, armature=0.0005),
  BuiltinPositionActuatorCfg(target_names_expr=(r"right_hand_(thumb_[12]|middle_.|index_.)_joint",), stiffness=3.0,
                             damping=0.08, effort_limit=1.4, armature=0.0005),
)
_ACTION_SCALE = {
  r"right_(shoulder_.*|elbow)_joint": 0.5,
  r"right_wrist_.*_joint": 0.5,
  r"right_hand_.*_joint": 0.8,
}
_HAND_COLLISION = CollisionCfg(
  geom_names_expr=(r"right_.*_collision\d*",),
  contype=1, conaffinity=1, condim=4, priority=1, friction=(1.0, 0.01, 0.001),
)


# 5-finger Inspire RH56DFQ (the hand the course robot shows): 6 motors, URDF effort limit 1 N m per joint
_INSPIRE_ACTUATORS = _ACTUATORS[:3] + (
  BuiltinPositionActuatorCfg(target_names_expr=(r"R_thumb_proximal_(yaw|pitch)_joint",), stiffness=3.0, damping=0.08,
                             effort_limit=1.0, armature=0.0005),
  BuiltinPositionActuatorCfg(target_names_expr=(r"R_(index|middle|ring|pinky)_proximal_joint",), stiffness=3.0,
                             damping=0.08, effort_limit=1.0, armature=0.0005),
)
_INSPIRE_ACTION_SCALE = {
  r"right_(shoulder_.*|elbow)_joint": 0.5,
  r"right_wrist_.*_joint": 0.5,
  r"R_.*_joint": 0.6,
}
_HANDS = {
  "dex3": dict(thumb=r"right_hand_thumb_2_link", fingers=r"right_hand_(index|middle)_1_link",
               tips=r"right_hand_(thumb_2|middle_1|index_1)_link_collision\d*",
               all_tips=r"right_hand_(thumb_2|index_1|middle_1)_link"),
  "inspire": dict(thumb=r"R_thumb_distal", fingers=r"R_(index|middle)_intermediate",
                  tips=r"R_(thumb_distal|index_intermediate|middle_intermediate|ring_intermediate|pinky_intermediate)_collision\d*",
                  all_tips=r"R_(thumb_distal|index_intermediate|middle_intermediate)"),
}


def _robot_cfg(hand: str) -> tuple[EntityCfg, tuple[str, ...]]:
  init = {".*": 0.0, "right_shoulder_pitch_joint": -0.4, "right_elbow_joint": 0.9, "right_shoulder_roll_joint": -0.1}
  if hand == "inspire":
    from gndm_train.assets.g1_inspire_arm import INSPIRE_ACTUATED, get_g1_inspire_arm_spec
    coll = CollisionCfg(geom_names_expr=(r"(right_|R_).*_collision\d*",), contype=1, conaffinity=1, condim=4,
                        priority=1, friction=(1.0, 0.01, 0.001))
    return EntityCfg(spec_fn=get_g1_inspire_arm_spec, init_state=EntityCfg.InitialStateCfg(joint_pos=init),
                     collisions=(coll,), articulation=EntityArticulationInfoCfg(
                       actuators=_INSPIRE_ACTUATORS, soft_joint_pos_limit_factor=0.95)), \
      tuple(RIGHT_ARM_JOINTS + INSPIRE_ACTUATED)
  return EntityCfg(spec_fn=get_g1_dex3_arm_spec, init_state=EntityCfg.InitialStateCfg(joint_pos=init),
                   collisions=(_HAND_COLLISION,), articulation=EntityArticulationInfoCfg(
                     actuators=_ACTUATORS, soft_joint_pos_limit_factor=0.95)), tuple(RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS)


def _table_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="table", pos=(TABLE_CENTER[0], TABLE_CENTER[1], TABLE_TOP_Z - TABLE_HALF[2]))
  b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=TABLE_HALF, rgba=(0.45, 0.36, 0.28, 1.0),
             friction=(0.8, 0.005, 0.0001))
  return spec


def _block_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  b = spec.worldbody.add_body(name="block")
  b.add_freejoint(name="block_joint")
  b.add_geom(name="block_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=BLOCK_HALF, mass=0.12,
             rgba=(0.85, 0.35, 0.15, 1.0), condim=4, friction=(1.0, 0.01, 0.001))
  return spec


def block_dropped(env, object_name: str = "block", min_z: float = TABLE_TOP_Z - 0.08) -> torch.Tensor:
  return env.scene[object_name].data.root_link_pos_w[:, 2] < min_z


def _contact_found(env, sensor_name: str) -> torch.Tensor:
  f = env.scene[sensor_name].data.found
  return f.reshape(env.num_envs, -1).gt(0).any(-1) if f is not None else torch.zeros(env.num_envs, dtype=torch.bool,
                                                                                      device=env.device)


def opposed_grasp(env, thumb_sensor: str, finger_sensor: str) -> torch.Tensor:
  """1 when the thumb tip AND at least one of the index / middle tips touch the object (an opposed grasp)."""
  return (_contact_found(env, thumb_sensor) & _contact_found(env, finger_sensor)).float()


def fingertip_touch(env, thumb_sensor: str, finger_sensor: str) -> torch.Tensor:
  """Partial credit on the way to an opposed grasp: 0.5 for the thumb tip touching, 0.5 for an index/middle tip."""
  return 0.5 * _contact_found(env, thumb_sensor).float() + 0.5 * _contact_found(env, finger_sensor).float()


def grasped_lift(env, object_name: str, thumb_sensor: str, finger_sensor: str, rest_z: float,
                 full_lift: float = 0.10) -> torch.Tensor:
  """Height gained above the object's resting height (0..1 at full_lift), paid only while grasped."""
  z = env.scene[object_name].data.root_link_pos_w[:, 2]
  up = ((z - rest_z) / full_lift).clamp(0.0, 1.0)
  return up * opposed_grasp(env, thumb_sensor, finger_sensor)


def _grasp_sensors(object_entity: str, object_body: str, hand: str = "dex3"):
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  def mk(name, pattern):
    return ContactSensorCfg(name=name, primary=ContactMatch(mode="body", pattern=pattern, entity="robot"),
                            secondary=ContactMatch(mode="body", pattern=object_body, entity=object_entity),
                            fields=("found", "pos"), reduce="maxforce", num_slots=1)
  h = _HANDS[hand]
  return (mk("thumb_obj", h["thumb"]), mk("fingers_obj", h["fingers"]))


def _add_grasp_rewards(cfg, object_entity: str, object_body: str, rest_z: float, hand: str = "dex3") -> None:
  from mjlab.managers.reward_manager import RewardTermCfg

  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + _grasp_sensors(object_entity, object_body, hand)
  cfg.rewards["lift"].params["reaching_std"] = 0.08
  cfg.rewards["lift"].params["bringing_std"] = 0.15
  cfg.rewards["opposed_grasp"] = RewardTermCfg(func=opposed_grasp, weight=1.0,
                                               params={"thumb_sensor": "thumb_obj", "finger_sensor": "fingers_obj"})
  cfg.rewards["fingertip_touch"] = RewardTermCfg(func=fingertip_touch, weight=0.5,
                                                 params={"thumb_sensor": "thumb_obj", "finger_sensor": "fingers_obj"})
  cfg.rewards["grasped_lift"] = RewardTermCfg(func=grasped_lift, weight=3.0, params={
    "object_name": object_entity, "thumb_sensor": "thumb_obj", "finger_sensor": "fingers_obj", "rest_z": rest_z})


def gndm_dex_grasp_env_cfg(play: bool = False, hand: str = "dex3") -> ManagerBasedRlEnvCfg:
  cfg = make_lift_cube_env_cfg()
  robot, act_joints = _robot_cfg(hand)
  cfg.scene.entities = {"robot": robot, "table": EntityCfg(spec_fn=_table_spec), "block": EntityCfg(spec_fn=_block_spec)}
  cfg.scene.env_spacing = 2.0
  cfg.scene.sensors = ()

  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.actuator_names = act_joints
  act.scale = _INSPIRE_ACTION_SCALE if hand == "inspire" else _ACTION_SCALE

  cfg.commands["block_target"] = cfg.commands.pop("lift_height")
  cmd = cfg.commands["block_target"]
  assert isinstance(cmd, LiftingCommandCfg)
  cmd.entity_name = "block"
  cmd.difficulty = "dynamic"
  cmd.object_pose_range = LiftingCommandCfg.ObjectPoseRangeCfg(
    x=(0.28, 0.45), y=(-0.32, -0.02), z=(TABLE_TOP_Z + BLOCK_HALF[2] + 0.003,) * 2, yaw=(-3.14, 3.14))
  cmd.target_position_range = LiftingCommandCfg.TargetPositionRangeCfg(
    x=(0.28, 0.45), y=(-0.32, -0.02), z=(TABLE_TOP_Z + 0.12, TABLE_TOP_Z + 0.30))

  obs = cfg.observations["actor"].terms
  obs["ee_to_cube"].params.update({"object_name": "block", "asset_cfg": SceneEntityCfg("robot", site_names=("grasp_site",))})
  obs["cube_to_goal"].params.update({"object_name": "block", "command_name": "block_target"})
  cfg.observations["critic"].terms = {**obs}
  for k in ("lift", "lift_precise"):
    cfg.rewards[k].params.update({"object_name": "block", "command_name": "block_target"})
  cfg.rewards["lift"].params["asset_cfg"] = SceneEntityCfg("robot", site_names=("grasp_site",))
  for k in ("joint_pos_limits", "joint_vel_hinge"):
    cfg.rewards[k].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=act_joints)
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*",))
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
  tips = _HANDS[hand]["tips"]
  for k in ("fingertip_friction_slide", "fingertip_friction_spin", "fingertip_friction_roll"):
    cfg.events[k].params["asset_cfg"] = SceneEntityCfg("robot", geom_names=tips)
  # fixed-base entities are mocap-wrapped and sit at the world origin until a reset event places them per env
  cfg.events["reset_table"] = EventTermCfg(
    func=cfg.events["reset_base"].func, mode="reset",
    params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("table")})
  cfg.events["block_mass"] = EventTermCfg(
    mode="startup", func=__import__("mjlab.envs.mdp.dr", fromlist=["body_mass"]).body_mass,
    params={"asset_cfg": SceneEntityCfg("block", body_names=("block",)), "operation": "abs",
            "distribution": "uniform", "ranges": (0.05, 0.30)})

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=cfg.terminations["time_out"].func, time_out=True),
    "block_dropped": TerminationTermCfg(func=block_dropped, params={"object_name": "block"}),
  }
  _add_grasp_rewards(cfg, "block", "block", rest_z=TABLE_TOP_Z + BLOCK_HALF[2], hand=hand)
  cfg.sim.nconmax = 120
  cfg.sim.njmax = 1500
  cfg.viewer.entity_name = "robot"
  cfg.viewer.body_name = "torso_link"

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    cmd.resampling_time_range = (5.0, 5.0)
  return cfg


def gndm_dex_grasp_ppo_runner_cfg():
  from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg

  rl = yam_lift_cube_ppo_runner_cfg()
  rl.experiment_name = "gndm_g1_dex_grasp"
  rl.save_interval = 250
  rl.max_iterations = 4000
  return rl


# ---------------------------------------------------------------------------------------------------------------------
# Weapon grasp (phase 1b): pick a weapon up BY ITS GRIP with finger contacts on the gun itself
# ---------------------------------------------------------------------------------------------------------------------

def fingertip_grip_contact(env, sensor_name: str, object_name: str = "weapon", grip_radius: float = 0.04) -> torch.Tensor:
  """Mean over the three Dex3 fingertip links of: in contact with the weapon x closeness of that contact to the main
  grip (the weapon frame origin), exp(-(d / grip_radius)^2). Rewards a real grip on the handle, not on the slide."""
  sensor = env.scene[sensor_name]
  found = sensor.data.found
  pos = sensor.data.pos
  if found is None or pos is None:
    return torch.zeros(env.num_envs, device=env.device)
  grip = env.scene[object_name].data.root_link_pos_w  # [B, 3]
  f = found.reshape(env.num_envs, -1).float().clamp(max=1.0)  # [B, P]
  p = pos.reshape(env.num_envs, f.shape[1], 3)
  d = (p - grip.unsqueeze(1)).norm(dim=-1)
  return (f * torch.exp(-(d / grip_radius) ** 2)).mean(-1)


def gndm_dex_weapon_grasp_env_cfg(wid: str = "sig_sauer_m17", play: bool = False, hand: str = "dex3") -> ManagerBasedRlEnvCfg:
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactMatch, ContactSensorCfg

  from gndm_train.assets.weapons import get_weapon_spec, lying_min_z

  cfg = gndm_dex_grasp_env_cfg(play=play, hand=hand)
  cfg.scene.entities.pop("block")
  cfg.scene.entities["weapon"] = EntityCfg(spec_fn=lambda: get_weapon_spec(wid))
  cmd = cfg.commands["block_target"]
  cmd.entity_name = "weapon"
  z0 = TABLE_TOP_Z - lying_min_z(wid) + 0.003
  cmd.object_pose_range = LiftingCommandCfg.ObjectPoseRangeCfg(x=(0.30, 0.42), y=(-0.30, -0.05), z=(z0, z0),
                                                               yaw=(-3.14, 3.14))
  for t in ("ee_to_cube", "cube_to_goal"):
    cfg.observations["actor"].terms[t].params["object_name"] = "weapon"
  cfg.observations["critic"].terms = {**cfg.observations["actor"].terms}
  for k in ("lift", "lift_precise"):
    cfg.rewards[k].params["object_name"] = "weapon"
  cfg.events["block_mass"].params["asset_cfg"] = SceneEntityCfg("weapon", body_names=("weapon",))
  from gndm_train.assets.weapons import weapon_specs
  m0 = float(weapon_specs(wid)["physics"]["mass_kg"])
  cfg.events["block_mass"].params["ranges"] = (0.8 * m0, 1.2 * m0)
  cfg.terminations["block_dropped"].params["object_name"] = "weapon"

  for k in ("opposed_grasp", "grasped_lift", "fingertip_touch"):
    cfg.rewards.pop(k)
  cfg.scene.sensors = ()
  _add_grasp_rewards(cfg, "weapon", "weapon", rest_z=z0 - 0.003, hand=hand)
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
    name="fingertip_weapon",
    primary=ContactMatch(mode="body", pattern=_HANDS[hand]["all_tips"], entity="robot"),
    secondary=ContactMatch(mode="body", pattern="weapon", entity="weapon"),
    fields=("found", "pos"), reduce="maxforce", num_slots=1,
  ),)
  cfg.rewards["grip_contact"] = RewardTermCfg(func=fingertip_grip_contact, weight=1.0,
                                              params={"sensor_name": "fingertip_weapon", "object_name": "weapon"})
  return cfg
