"""GET-UP (fall recovery) skill (`GNDM-GetUp-G1-v0`).

29-DOF whole-body Unitree G1 task with the same actuator limits, PD gains and action scales as the GENERAL athletic
and KICK policies, so the router can hand over without a torque discontinuity. Every episode starts with the robot
dropped in a random orientation (on its back, front or side, joints randomly offset); it must stand up and then hold
a calm two-foot stance. Recovery uses only joint torques and ground contact: zero `qfrc_applied` / `xfrc_applied`
in training and in deployment, no assist forces of any kind.

Observation (actor, 99-D): base_lin_vel(3) base_ang_vel(3) projected_gravity(3) joint_pos(29) joint_vel(29)
actions(29) twist_command(3, held at zero). Action: 29 joint position offsets.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gndm_train.mdp.getup_rewards import (
    getup_head_height,
    getup_height,
    getup_joint_vel_l2,
    getup_stand_still,
    getup_upright,
    getup_violent_base,
)
from gndm_train.tasks.g1_athletic_env_cfg import _configure_athletic_29dof_actuators


def gndm_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_env_cfg(play=play)
    _configure_athletic_29dof_actuators(cfg)

    a = cfg.actions["joint_pos"]
    assert isinstance(a, JointPositionActionCfg)
    a.actuator_names = (".*",)
    a.scale = {
        r".*_hip_.*": 0.25,
        r".*_knee_joint": 0.25,
        r".*_ankle_.*": 0.25,
        r"waist_.*": 0.25,
        r".*_shoulder_.*": 0.35,
        r".*_elbow_joint": 0.35,
        r".*_wrist_.*": 0.15,
    }
    cfg.episode_length_s = 8.0

    tw = cfg.commands["twist"]
    assert isinstance(tw, UniformVelocityCommandCfg)
    tw.rel_standing_envs = 1.0
    tw.rel_heading_envs = 0.0
    tw.heading_command = False
    tw.ranges.lin_vel_x = (0.0, 0.0)
    tw.ranges.lin_vel_y = (0.0, 0.0)
    tw.ranges.ang_vel_z = (0.0, 0.0)
    tw.ranges.heading = None
    cfg.curriculum.pop("command_vel", None)

    # Fallen starts: any roll, pitch within +-90 deg (back / front / sides), dropped from near standing height
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.35, 0.0),
        "roll": (-math.pi, math.pi),
        "pitch": (-math.pi / 2, math.pi / 2),
        "yaw": (-math.pi, math.pi),
    }
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.35, 0.35)
    cfg.events.pop("push_robot", None)

    # Rewards: progress (height, torso height, upright) -> calm stand; smoothness / safety penalties
    for name in (
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "soft_landing",
        "pose",
        "upright",
    ):
        cfg.rewards.pop(name, None)
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.rewards["body_ang_vel"].weight = -0.01
    cfg.rewards["angular_momentum"].weight = -0.005
    cfg.rewards["self_collisions"].weight = -0.1
    cfg.rewards["dof_pos_limits"].weight = -1.0
    cfg.rewards["getup_height"] = RewardTermCfg(func=getup_height, weight=3.0)
    cfg.rewards["getup_head_height"] = RewardTermCfg(func=getup_head_height, weight=2.0)
    cfg.rewards["getup_upright"] = RewardTermCfg(func=getup_upright, weight=2.0)
    cfg.rewards["getup_stand_still"] = RewardTermCfg(func=getup_stand_still, weight=6.0)
    cfg.rewards["getup_joint_vel"] = RewardTermCfg(func=getup_joint_vel_l2, weight=-5e-4)
    cfg.rewards["getup_violent_base"] = RewardTermCfg(func=getup_violent_base, weight=-1.0)

    # No fall termination (the robot starts fallen); episodes end on time-out only
    cfg.terminations.pop("fell_over", None)
    return cfg
