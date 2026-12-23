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


def gndm_dex_grasp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_lift_cube_env_cfg()
  robot = EntityCfg(
    spec_fn=get_g1_dex3_arm_spec,
    init_state=EntityCfg.InitialStateCfg(joint_pos={
      ".*": 0.0, "right_shoulder_pitch_joint": -0.4, "right_elbow_joint": 0.9, "right_shoulder_roll_joint": -0.1,
    }),
    collisions=(_HAND_COLLISION,),
    articulation=EntityArticulationInfoCfg(actuators=_ACTUATORS, soft_joint_pos_limit_factor=0.95),
  )
  cfg.scene.entities = {"robot": robot, "table": EntityCfg(spec_fn=_table_spec), "block": EntityCfg(spec_fn=_block_spec)}
  cfg.scene.env_spacing = 2.0
  cfg.scene.sensors = ()

  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.actuator_names = tuple(RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS)
  act.scale = _ACTION_SCALE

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
    cfg.rewards[k].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS)
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(".*",))
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
  tips = r"right_hand_(thumb_2|middle_1|index_1)_link_collision"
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
