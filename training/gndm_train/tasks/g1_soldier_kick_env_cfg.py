"""General Soldier physical foot-kick breaching skill (`GNDM-Soldier-Kick-G1-v0`).

29-DOF whole-body Unitree G1 task (same Unitree actuator limits, PD gains and action scales as
the `GENERAL` athletic policy, so the GNDM `StairPolicyRouter` can hand control over without
any torque discontinuity). G1 stands calmly; at a random trigger time a 1.0 s kick window
opens and the policy must chamber the right knee, balance on the left foot, drive the right
toe explosively through a world-fixed strike point (the breaching door kickplate at
deployment), retract and recover a two-foot stance.

Observation (actor, 104-D):
    base_lin_vel(3) base_ang_vel(3) projected_gravity(3) joint_pos(29) joint_vel(29)
    actions(29) twist_command(3, held at zero) kick_command(5)
Action: 29 joint position offsets (scale 0.25 legs/waist, 0.35 arms, 0.15 wrists).

The kick produces force on the door ONLY through MuJoCo contact between the robot's foot
collision geometry and the door: zero `qfrc_applied`, zero `xfrc_applied`.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gndm_train.mdp.kick_command import KickBreachCommandCfg, kick_breach_command_obs
from gndm_train.mdp.kick_rewards import (
    kick_action_rate_masked,
    kick_chamber_lift,
    kick_single_support,
    kick_heading_hold,
    kick_home_position,
    kick_masked_pose,
    kick_pelvis_height,
    kick_stance_feet_down,
    kick_strike_speed,
    kick_support_foot_planted,
    kick_toe_reach,
)
from gndm_train.tasks.g1_athletic_env_cfg import _configure_athletic_29dof_actuators


def gndm_soldier_kick_env_cfg(play: bool = False, robust: bool = False) -> ManagerBasedRlEnvCfg:
    """Physical right-foot breaching kick env (`obs=104 -> act=29`).

    `robust=True` is the stage-2 fine-tune used for deployment on the course: straight front kick
    (pelvis heading hold), stronger stance-keeping, longer reach band (0.50-0.75 m) so the soldier can
    stand clear of the door, shorter pre-kick wait and non-zero initial base velocity (the skill is
    entered straight out of locomotion).
    """
    cfg = unitree_g1_flat_env_cfg(play=play)
    _configure_athletic_29dof_actuators(cfg)

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.actuator_names = (".*",)
    joint_pos_action.scale = {
        r".*_hip_.*": 0.25,
        r".*_knee_joint": 0.25,
        r".*_ankle_.*": 0.25,
        r"waist_.*": 0.25,
        r".*_shoulder_.*": 0.35,
        r".*_elbow_joint": 0.35,
        r".*_wrist_.*": 0.15,
    }

    cfg.episode_length_s = 4.5 if not play else cfg.episode_length_s

    # 1. Commands: stand still (zero twist) + random-time kick window
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 1.0
    twist_cmd.rel_heading_envs = 0.0
    twist_cmd.heading_command = False
    twist_cmd.ranges.lin_vel_x = (0.0, 0.0)
    twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
    twist_cmd.ranges.ang_vel_z = (0.0, 0.0)
    twist_cmd.ranges.heading = None
    cfg.curriculum.pop("command_vel", None)
    cfg.commands["kick"] = KickBreachCommandCfg(
        trigger_time_range=((0.3, 1.5) if robust else (0.6, 1.8)) if not play else (1.0, 1.0),
        kick_duration_s=1.0,
        target_x_range=(0.50, 0.75) if robust else (0.50, 0.68),
    )

    # 2. Observations: append the 5-D kick command to actor & critic
    for group in ("actor", "critic"):
        cfg.observations[group].terms["kick_command"] = ObservationTermCfg(
            func=kick_breach_command_obs,
            params={"command_name": "kick"},
        )

    # 3. Events: mild pushes only (single-leg strike) + slung rifle / hand payload DR
    if "push_robot" in cfg.events:
        cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
        cfg.events["push_robot"].params["velocity_range"] = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "z": (-0.1, 0.1),
            "roll": (-0.2, 0.2),
            "pitch": (-0.2, 0.2),
            "yaw": (-0.3, 0.3),
        }
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (0.0, 0.02),
        "yaw": (-3.14, 3.14),
    }
    if robust:
        cfg.events["reset_base"].params["velocity_range"] = {
            "x": (-0.25, 0.25),
            "y": (-0.15, 0.15),
            "yaw": (-0.30, 0.30),
        }
    if not play:
        cfg.events["slung_rifle_torso_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": cfg.rewards["upright"].params["asset_cfg"],  # torso_link
                "operation": "add",
                "ranges": (0.90, 2.30),
            },
        )

    # 4. Rewards
    for name in ("air_time", "foot_clearance", "foot_swing_height", "foot_slip", "pose", "action_rate_l2"):
        cfg.rewards.pop(name, None)
    cfg.rewards["track_linear_velocity"].weight = 1.5
    cfg.rewards["track_angular_velocity"].weight = 1.0
    cfg.rewards["upright"].weight = 1.5
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.01

    cfg.rewards["kick_pose"] = RewardTermCfg(func=kick_masked_pose, weight=1.0, params={"command_name": "kick", "kick_relax": 1.0})
    cfg.rewards["kick_action_rate"] = RewardTermCfg(func=kick_action_rate_masked, weight=-0.05, params={"command_name": "kick"})
    cfg.rewards["kick_toe_reach_fine"] = RewardTermCfg(
        func=kick_toe_reach,
        weight=14.0,
        params={"command_name": "kick", "std": 0.10, "phase_lo": 0.30, "phase_hi": 0.70},
    )
    cfg.rewards["kick_toe_reach_coarse"] = RewardTermCfg(
        func=kick_toe_reach,
        weight=8.0,
        params={"command_name": "kick", "std": 0.45, "phase_lo": 0.15, "phase_hi": 0.80},
    )
    cfg.rewards["kick_strike_speed"] = RewardTermCfg(func=kick_strike_speed, weight=2.0, params={"command_name": "kick"})
    cfg.rewards["kick_chamber_lift"] = RewardTermCfg(func=kick_chamber_lift, weight=8.0, params={"command_name": "kick"})
    cfg.rewards["kick_single_support"] = RewardTermCfg(
        func=kick_single_support,
        weight=4.0,
        params={"command_name": "kick", "sensor_name": "feet_ground_contact"},
    )
    cfg.rewards["kick_support_planted"] = RewardTermCfg(
        func=kick_support_foot_planted,
        weight=1.5,
        params={"command_name": "kick", "sensor_name": "feet_ground_contact"},
    )
    cfg.rewards["kick_stance_feet_down"] = RewardTermCfg(
        func=kick_stance_feet_down,
        weight=1.0,
        params={"command_name": "kick", "sensor_name": "feet_ground_contact"},
    )
    cfg.rewards["kick_home_position"] = RewardTermCfg(func=kick_home_position, weight=-3.0, params={"command_name": "kick"})
    cfg.rewards["kick_pelvis_height"] = RewardTermCfg(func=kick_pelvis_height, weight=1.0, params={"command_name": "kick"})
    if robust:
        cfg.rewards["kick_home_position"].weight = -8.0
        cfg.rewards["kick_heading_hold"] = RewardTermCfg(func=kick_heading_hold, weight=-3.0, params={"command_name": "kick"})

    # 5. Terminations: fall = tilt > 50 deg or pelvis below 0.45 m
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(50.0)
    cfg.terminations["pelvis_low"] = TerminationTermCfg(
        func=envs_mdp.root_height_below_minimum,
        params={"minimum_height": 0.45},
    )
    return cfg
