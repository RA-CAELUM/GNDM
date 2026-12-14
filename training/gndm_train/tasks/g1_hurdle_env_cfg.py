"""Dedicated 100%-pure-actuator RL Hurdling task v2 (`GNDM-Hurdle-G1-v0`) for Unitree G1 + M4A1.

Shares the EXACT `292 -> 12` observation & action layout of `GNDM-Paintball-Decoupled-G1-v0` so:
  1. It warm-starts cleanly from our verified `model_14000.pt` unified checkpoint (iter 0
     already walks, sprints, holds the 1.5 kg M4A1, and balances on real Unitree leg motors!).
  2. Its exported ONNX (`policies/checkpoints/gndm_hurdle/policy.onnx`) plugs straight into
     `StairPolicyRouter` with zero obs mismatch and ZERO external forces on the robot!
  3. Uses `always_jump_mode=True` (`jump_cmd=1.0` constantly) so takeoff timing comes 100%
     from `terrain_scan` vision — zero fragile button-timing sensitivity when pressing Space!
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg

from gndm_train.mdp.hurdle_rewards import (
    hurdle_alive_bonus,
    hurdle_athletic_clearance,
    hurdle_flat_speed_overshoot_penalty,
    hurdle_foot_clip_penalty,
    hurdle_landing_stability,
    hurdle_masked_action_rate_l2,
    hurdle_masked_stance_height,
    hurdle_shin_contact_penalty,
)
from gndm_train.tasks.g1_paintball_env_cfg import gndm_paintball_decoupled_env_cfg
from gndm_train.terrains import HurdleCourseTerrainCfg


def gndm_hurdle_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Dedicated perceptive pure-RL hurdling env (`0.14 -> 0.48 m` hurdles, 12-DOF leg torques)."""
    cfg = gndm_paintball_decoupled_env_cfg(play=play)

    # 1. 85% realistic hurdle courses (0.14 -> 0.48 m, 2.2-3.0 m runway spacing) + 15% flat runway
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        sub = cfg.scene.terrain.terrain_generator.sub_terrains
        flat_cfg = sub.get("flat")
        sub.clear()
        sub["hurdle_course"] = HurdleCourseTerrainCfg(
            proportion=0.85,
            hurdle_height_range=(0.14, 0.48),
            hurdle_thickness=0.22,
            hurdle_spacing_range=(2.20, 3.00),
            platform_width_range=(1.10, 2.20),
            border_width=0.45,
        )
        if flat_cfg is not None:
            flat_cfg.proportion = 0.15
            sub["flat"] = flat_cfg

    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"].params["promotion_fraction"] = 0.55

    # Tighten height_scan noise from ±10 cm to ±3 cm so takeoff edge & hurdle height are razor-sharp
    if not play and "height_scan" in cfg.observations["actor"].terms:
        cfg.observations["actor"].terms["height_scan"].noise = UniformNoiseCfg(
            operation="add", n_min=-0.03, n_max=0.03
        )

    # 2. Forward hurdle approach speeds spanning slow walk (0.55), walk (0.85), & sprint (1.55 m/s)
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (0.55, 1.55)
    twist_cmd.ranges.lin_vel_y = (-0.25, 0.25)
    twist_cmd.ranges.ang_vel_z = (-0.45, 0.45)
    if "command_vel" in cfg.curriculum:
        cfg.curriculum["command_vel"].params["velocity_stages"] = [
            {"step": 0, "lin_vel_x": (0.55, 1.55), "ang_vel_z": (-0.45, 0.45)},
        ]

    # 3. Always standing + holding M4A1 + constant jump_cmd=1.0 (purely vision-timed takeoff!)
    rifle_cmd = cfg.commands["rifle_aim"]
    rifle_cmd.rel_standing_height_envs = 1.0
    rifle_cmd.rel_kneel_envs = 0.0
    rifle_cmd.lean_prob = 0.0
    rifle_cmd.rifle_hold_prob = 0.95
    rifle_cmd.offhand_reach_prob = 0.05
    rifle_cmd.enable_jump_pulses = False
    rifle_cmd.always_jump_mode = True

    # 4. Knee/shin/hip barrier-strike contact sensor
    shin_contact_cfg = ContactSensorCfg(
        name="shin_hurdle_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r"(left_knee_link|right_knee_link|left_hip_pitch_link|right_hip_pitch_link)",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [shin_contact_cfg])

    # 5. Balanced pure-RL hurdling rewards: crisp flat gait + controlled athletic arc + rock-solid landings!
    cfg.rewards["track_linear_velocity"].weight = 7.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.35
    cfg.rewards["track_angular_velocity"].weight = 4.0
    cfg.rewards["upright"].weight = 2.50
    cfg.rewards["body_ang_vel"].weight = -0.25
    cfg.rewards["angular_momentum"].weight = -0.04
    cfg.rewards["pose"].weight = 0.18
    cfg.rewards["foot_clearance"].weight = -0.15
    cfg.rewards["foot_swing_height"].weight = -0.15
    cfg.rewards["air_time"].weight = 0.55

    cfg.rewards["alive"] = RewardTermCfg(func=hurdle_alive_bonus, weight=2.2)
    cfg.rewards["flat_speed_overshoot"] = RewardTermCfg(
        func=hurdle_flat_speed_overshoot_penalty,
        weight=-1.2,
        params={"command_name": "twist", "terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=hurdle_masked_action_rate_l2,
        weight=-0.10,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["track_stance_height"] = RewardTermCfg(
        func=hurdle_masked_stance_height,
        weight=2.4,
        params={"std": 0.08, "terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards.pop("track_kneel_pose", None)
    cfg.rewards.pop("kneel_ground_contact", None)
    cfg.rewards.pop("track_cover_lean", None)
    cfg.rewards["jump_barrier_clearance"] = RewardTermCfg(
        func=hurdle_athletic_clearance,
        weight=16.0,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["hurdle_landing_stability"] = RewardTermCfg(
        func=hurdle_landing_stability,
        weight=4.5,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["hurdle_foot_clip"] = RewardTermCfg(
        func=hurdle_foot_clip_penalty,
        weight=-5.0,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["hurdle_shin_contact"] = RewardTermCfg(
        func=hurdle_shin_contact_penalty,
        weight=-8.0,
        params={"sensor_name": "shin_hurdle_contact"},
    )
    return cfg
