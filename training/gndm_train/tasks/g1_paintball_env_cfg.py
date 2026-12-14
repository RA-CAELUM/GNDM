"""Unified Perceptive Paintball Loco-Manipulation tasks for Unitree G1 (mjlab / MuJoCo-Warp).

Registers two ready-to-train tasks built on `mjlab`'s official `unitree_g1_rough_env_cfg`:

1. `GNDM-Paintball-Decoupled-G1-v0` (RECOMMENDED):
   - Action space: 12 lower-body leg DOFs only (RL learns stairs, ramps, flat, sprint,
     crouch height, aiming COM compensation, and M4A1 recoil absorption in ONE policy).
   - Upper body (17 DOFs: waist + both arms): driven directly every step by analytical
     C-clamp rifle-aiming targets (`RifleAimStanceCommand` -> `apply_upper_body_aim_targets`),
     matching live mouse aiming in `gameplay_viewer.py` 1-to-1 with sub-millimeter precision.

2. `GNDM-Paintball-Rough-G1-v0` (Full 29-DOF whole-body RL):
   - Action space: all 29 body DOFs; rewarded for simultaneously climbing rough terrain /
     stairs, tracking stance height, tracking the 17-DOF rifle-aiming pose, and absorbing recoil.
"""

from __future__ import annotations

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from gndm_train.mdp import (
    RifleAimStanceCommandCfg,
    action_rate_l2_jump_masked,
    aim_pitch_yaw_command,
    apply_rifle_recoil_impulse,
    apply_upper_body_aim_targets,
    cover_lean_command,
    jump_barrier_clearance,
    jump_command,
    kneel_ground_contact,
    randomize_rifle_payload_mass,
    reset_some_envs_to_kneel,
    rifle_barrel_stability,
    stance_height_command,
    track_cover_lean,
    track_kneel_pose,
    track_stance_height,
    track_upper_body_rifle_pose,
    track_yaw_velocity,
    upper_body_target_rel,
    yaw_rate_error_l2,
)
from gndm_train.terrains import BarrierHurdleTerrainCfg, LinearStairsTerrainCfg

LEG_12_ACTUATOR_PATTERNS: tuple[str, ...] = (
    r".*_hip_pitch_joint",
    r".*_hip_roll_joint",
    r".*_hip_yaw_joint",
    r".*_knee_joint",
    r".*_ankle_pitch_joint",
    r".*_ankle_roll_joint",
)

_TASKS_REGISTERED = False


def _upgrade_leg_actuators_for_stairs(cfg: ManagerBasedRlEnvCfg) -> None:
    """Replace mjlab's soft kp=40 leg actuators with Unitree's stair-capable PD gains.

    Matches unitree_rl_lab / g1_29dof_with_hand.xml (hip=100/2.5, knee=150/4.0, ankle=40/2.0,
    armature=0.01) so a 37.7 kg G1 has ample torque to lift onto 15–20 cm risers & 15–20 deg
    ramps with near-zero sim2sim gain gap!
    """
    robot_cfg = cfg.scene.entities["robot"]
    new_acts = []
    for act in robot_cfg.articulation.actuators:
        exprs = tuple(act.target_names_expr)
        # Keep non-leg actuators (arms, wrists, waist) intact; split out waist_yaw from hips
        non_leg = tuple(e for e in exprs if not any(w in e for w in ("hip_", "knee", "ankle_")))
        if non_leg:
            new_acts.append(
                BuiltinPositionActuatorCfg(
                    target_names_expr=non_leg,
                    stiffness=act.stiffness,
                    damping=act.damping,
                    effort_limit=act.effort_limit,
                    armature=act.armature,
                )
            )
    # Add crisp stair-capable Unitree leg actuators with physically well-damped inertia
    new_acts.extend(
        [
            BuiltinPositionActuatorCfg(
                target_names_expr=(r".*_hip_pitch_joint", r".*_hip_yaw_joint"),
                stiffness=100.0,
                damping=3.5,
                effort_limit=88.0,
                armature=0.012,
            ),
            BuiltinPositionActuatorCfg(
                target_names_expr=(r".*_hip_roll_joint",),
                stiffness=100.0,
                damping=4.5,
                effort_limit=139.0,
                armature=0.020,
            ),
            BuiltinPositionActuatorCfg(
                target_names_expr=(r".*_knee_joint",),
                stiffness=150.0,
                damping=4.5,
                effort_limit=139.0,
                armature=0.020,
            ),
            BuiltinPositionActuatorCfg(
                target_names_expr=(r".*_ankle_pitch_joint", r".*_ankle_roll_joint"),
                stiffness=40.0,
                damping=2.0,
                effort_limit=50.0,
                armature=0.010,
            ),
        ]
    )
    robot_cfg.articulation.actuators = tuple(new_acts)


def _configure_shared_paintball_mdp(cfg: ManagerBasedRlEnvCfg, *, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Apply GNDM's shared rough-terrain + linear-stairs + rifle-aiming + crouch + recoil curriculum."""
    _upgrade_leg_actuators_for_stairs(cfg)

    # 0. Terrain curriculum: 26% straight linear arena-twin stairs, 18% 4-way inverted pyramid stairs,
    #    12% downhill stairs, 14% barrier hurdles (0.10->0.38 m jumps), 12% uphill ramps, 10% downhill ramps, 8% flat!
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        sub = cfg.scene.terrain.terrain_generator.sub_terrains
        sub["linear_stairs_up"] = LinearStairsTerrainCfg(
            proportion=0.26,
            step_height_range=(0.04, 0.20),
            step_width=0.32,
            platform_width=1.40,
            border_width=0.50,
        )
        sub["barrier_hurdles"] = BarrierHurdleTerrainCfg(
            proportion=0.20,
            hurdle_height_range=(0.10, 0.38),
            hurdle_thickness=0.22,
            hurdle_spacing=2.00,
            platform_width=1.40,
            border_width=0.50,
        )
        if "pyramid_stairs_inv" in sub:
            sub["pyramid_stairs_inv"].proportion = 0.18
            sub["pyramid_stairs_inv"].step_height_range = (0.04, 0.20)
            sub["pyramid_stairs_inv"].step_width = 0.30
            sub["pyramid_stairs_inv"].platform_width = 1.60
        if "pyramid_stairs" in sub:
            sub["pyramid_stairs"].proportion = 0.10
            sub["pyramid_stairs"].step_height_range = (0.04, 0.20)
            sub["pyramid_stairs"].step_width = 0.30
            sub["pyramid_stairs"].platform_width = 1.60
        if "hf_pyramid_slope_inv" in sub:
            sub["hf_pyramid_slope_inv"].proportion = 0.12
            sub["hf_pyramid_slope_inv"].slope_range = (0.0, 0.36)  # up to ~20 deg uphill ramp
            sub["hf_pyramid_slope_inv"].platform_width = 1.60
        if "hf_pyramid_slope" in sub:
            sub["hf_pyramid_slope"].proportion = 0.08
            sub["hf_pyramid_slope"].slope_range = (0.0, 0.36)
            sub["hf_pyramid_slope"].platform_width = 1.60
        if "flat" in sub:
            sub["flat"].proportion = 0.06
        sub.pop("random_rough", None)
        sub.pop("wave_terrain", None)

    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"].params["promotion_fraction"] = 0.65

    # 1. Tactical velocity ranges (crisp walking/climbing up to 1.5 m/s sprint & 0.9 rad/s turns)
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.6, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.45, 0.45)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)
    if "command_vel" in cfg.curriculum:
        cfg.curriculum["command_vel"].params["velocity_stages"] = [
            {"step": 0, "lin_vel_x": (-0.6, 1.0), "ang_vel_z": (-0.7, 0.7)},
            {"step": 36_000, "lin_vel_x": (-0.8, 1.4), "ang_vel_z": (-0.85, 0.85)},
            {"step": 72_000, "lin_vel_x": (-0.9, 1.6), "ang_vel_z": (-0.95, 0.95)},
        ]

    # 2. Add tactical stance-height + one-knee kneel + bimanual rifle aiming command generator
    #    (50% stand for stairs/ramps/sprint, 28% crouch-walk, 22% right-knee-down tactical kneel!)
    cfg.commands["rifle_aim"] = RifleAimStanceCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 6.0),
        height_range=(0.50, 0.74),
        rel_standing_height_envs=0.50,
        rel_kneel_envs=0.22,
        nominal_stand_height=0.74,
        kneel_cmd_height=0.38,
        kneel_target_pelvis_height=0.483,
        aim_pitch_range=(-0.48, 0.42),
        aim_yaw_range=(-0.52, 0.52),
        rifle_hold_prob=0.88,
    )

    # Add right-knee ground contact sensor so RL gets crisp reward for planting the knee flush on terrain
    knee_contact_cfg = ContactSensorCfg(
        name="right_knee_ground_contact",
        primary=ContactMatch(mode="body", pattern="right_knee_link", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [knee_contact_cfg])

    # 3. Expose stance height + upper-body aim targets + cover lean & barrier jump to BOTH actor and critic
    extra_obs = {
        "stance_height_cmd": ObservationTermCfg(
            func=stance_height_command,
            params={"command_name": "rifle_aim"},
        ),
        "aim_pitch_yaw_cmd": ObservationTermCfg(
            func=aim_pitch_yaw_command,
            params={"command_name": "rifle_aim"},
        ),
        "upper_body_target": ObservationTermCfg(
            func=upper_body_target_rel,
            params={"command_name": "rifle_aim"},
        ),
        "lean_cmd": ObservationTermCfg(
            func=cover_lean_command,
            params={"command_name": "rifle_aim"},
        ),
        "jump_cmd": ObservationTermCfg(
            func=jump_command,
            params={"command_name": "rifle_aim"},
        ),
    }
    cfg.observations["actor"].terms.update(extra_obs)
    cfg.observations["critic"].terms.update(extra_obs)

    # 4. Domain randomization centered on GNDM's 37.67 kg Dex3/Inspire+M4A1 G1 (including asymmetric 1.5 kg rifle!)
    if not play:
        cfg.events["rifle_recoil"] = EventTermCfg(
            func=apply_rifle_recoil_impulse,
            mode="interval",
            interval_range_s=(1.5, 3.5),
            params={
                "kick_back_vel_range": (0.02, 0.09),
                "pitch_up_angvel_range": (0.03, 0.14),
                "yaw_jitter_angvel_range": (-0.08, 0.08),
                "burst_prob": 0.55,
            },
        )
        cfg.events["rifle_payload_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "operation": "add",
                "ranges": (1.5, 4.5),  # +1.5..4.5 kg torso + 0.5..2.0 kg right wrist -> centers 37.7 kg GNDM G1!
            },
        )
        cfg.events["m4a1_hand_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("right_wrist_yaw_link",)),
                "operation": "add",
                "ranges": (0.5, 2.0),  # Direct 1.5 kg M4A1 asymmetric hand payload DR
            },
        )
        cfg.events["leg_damping_dr"] = EventTermCfg(
            func=dr.dof_damping,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_12_ACTUATOR_PATTERNS),
                "operation": "abs",
                "ranges": (0.0, 0.08),
            },
        )
        cfg.events["leg_friction_dr"] = EventTermCfg(
            func=dr.dof_frictionloss,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_12_ACTUATOR_PATTERNS),
                "operation": "abs",
                "ranges": (0.0, 0.25),
            },
        )
    else:
        cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 128)

    # 5. Balanced rewards: strong linear + dual-scale torso/pelvis yaw tracking + stair foot lift + crisp crouch!
    cfg.rewards["track_linear_velocity"].weight = 4.5
    cfg.rewards["track_linear_velocity"].params["std"] = 0.45
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=track_yaw_velocity,
        weight=4.5,
        params={"std_fine": 0.35, "std_coarse": 0.90, "command_name": "twist", "body_name": "torso_link"},
    )
    cfg.rewards["yaw_rate_error_l2"] = RewardTermCfg(
        func=yaw_rate_error_l2,
        weight=-0.50,
        params={"command_name": "twist", "body_name": "torso_link", "max_err_sq": 4.0},
    )
    cfg.rewards["upright"].weight = 0.65
    cfg.rewards["pose"].weight = 0.15
    cfg.rewards["body_ang_vel"].weight = -0.08
    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=action_rate_l2_jump_masked,
        weight=-0.10,
        params={"command_name": "rifle_aim"},
    )

    # Rhythmic stepping + gentle swing-height target so high hurdle tucks aren't suppressed
    cfg.rewards["air_time"].weight = 0.80
    cfg.rewards["air_time"].params["threshold_min"] = 0.10
    cfg.rewards["air_time"].params["threshold_max"] = 0.45
    cfg.rewards["air_time"].params["command_threshold"] = 0.15
    cfg.rewards["foot_clearance"].weight = -0.20
    cfg.rewards["foot_clearance"].params["target_height"] = 0.12
    cfg.rewards["foot_swing_height"].weight = -0.20
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.15

    cfg.rewards["track_stance_height"] = RewardTermCfg(
        func=track_stance_height,
        weight=2.20,
        params={"std": 0.08, "command_name": "rifle_aim"},
    )
    cfg.rewards["track_kneel_pose"] = RewardTermCfg(
        func=track_kneel_pose,
        weight=10.0,
        params={"std_fine": 0.35, "std_coarse": 0.90, "command_name": "rifle_aim"},
    )
    cfg.rewards["kneel_ground_contact"] = RewardTermCfg(
        func=kneel_ground_contact,
        weight=4.5,
        params={
            "command_name": "rifle_aim",
            "knee_sensor_name": "right_knee_ground_contact",
            "feet_sensor_name": "feet_ground_contact",
            "terrain_sensor_name": "terrain_scan",
        },
    )
    cfg.rewards["track_cover_lean"] = RewardTermCfg(
        func=track_cover_lean,
        weight=6.5,
        params={"target_shift_m": 0.13, "std": 0.06, "command_name": "rifle_aim"},
    )
    cfg.rewards["jump_barrier_clearance"] = RewardTermCfg(
        func=jump_barrier_clearance,
        weight=24.0,
        params={"command_name": "rifle_aim", "terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["rifle_barrel_stability"] = RewardTermCfg(
        func=rifle_barrel_stability,
        weight=-0.10,
        params={"body_name": "torso_link"},
    )

    # Only penalize default-pose deviation on legs (filter std dicts to leg keys so regex matching stays exact)
    leg_keywords = ("hip_", "knee", "ankle_")
    pose_params = cfg.rewards["pose"].params
    pose_params["asset_cfg"].joint_names = LEG_12_ACTUATOR_PATTERNS
    for std_key in ("std_walking", "std_running"):
        if isinstance(pose_params.get(std_key), dict):
            pose_params[std_key] = {
                k: v for k, v in pose_params[std_key].items() if any(w in k for w in leg_keywords)
            }

    return cfg


def gndm_paintball_decoupled_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """RECOMMENDED: Co-trained 12-DOF perceptive leg RL + direct 17-DOF rifle-aiming upper body."""
    cfg = unitree_g1_rough_env_cfg(play=play)
    cfg = _configure_shared_paintball_mdp(cfg, play=play)

    # Restrict RL policy actions strictly to the 12 leg actuators with Unitree's 0.25 rad scale
    # (matches our upgraded kp=[100,100,100,150,40,40] stair-capable leg gains!)
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.actuator_names = LEG_12_ACTUATOR_PATTERNS
    joint_pos_action.scale = 0.25

    # Drive the 17 upper-body actuators directly with the analytical C-clamp rifle aiming target
    # every control step (interval_range_s=(0.0, 0.0) fires each env step in mjlab)
    cfg.events["drive_upper_body_aim"] = EventTermCfg(
        func=apply_upper_body_aim_targets,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"command_name": "rifle_aim"},
    )

    return cfg


def gndm_paintball_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Full 29-DOF whole-body RL trained on rough terrain + stairs + crouch + rifle aiming + recoil."""
    cfg = unitree_g1_rough_env_cfg(play=play)
    cfg = _configure_shared_paintball_mdp(cfg, play=play)

    # Reward full-body RL for holding the 17-DOF C-clamp rifle aiming pose
    cfg.rewards["track_upper_body_rifle"] = RewardTermCfg(
        func=track_upper_body_rifle_pose,
        weight=2.5,
        params={"std": 0.22, "command_name": "rifle_aim"},
    )

    return cfg


def gndm_paintball_ppo_runner_cfg(experiment_name: str = "gndm_g1_paintball") -> RslRlOnPolicyRunnerCfg:
    """RSL-RL PPO runner config (tuned for single-GPU RTX 5070 or cloud L40S/A100)."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.004,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=5_000,
    )


def register_gndm_tasks() -> None:
    """Register GNDM unified paintball tasks into `mjlab`'s global task registry."""
    global _TASKS_REGISTERED
    if _TASKS_REGISTERED:
        return

    register_mjlab_task(
        task_id="GNDM-Paintball-Decoupled-G1-v0",
        env_cfg=gndm_paintball_decoupled_env_cfg(play=False),
        play_env_cfg=gndm_paintball_decoupled_env_cfg(play=True),
        rl_cfg=gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled"),
        runner_cls=VelocityOnPolicyRunner,
    )
    register_mjlab_task(
        task_id="GNDM-Paintball-Rough-G1-v0",
        env_cfg=gndm_paintball_rough_env_cfg(play=False),
        play_env_cfg=gndm_paintball_rough_env_cfg(play=True),
        rl_cfg=gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_rough"),
        runner_cls=VelocityOnPolicyRunner,
    )
    from gndm_train.tasks.g1_hurdle_env_cfg import gndm_hurdle_env_cfg
    from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_env_cfg

    hurdle_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_hurdle")
    hurdle_rl_cfg.algorithm.entropy_coef = 0.0025
    hurdle_rl_cfg.save_interval = 250
    register_mjlab_task(
        task_id="GNDM-Hurdle-G1-v0",
        env_cfg=gndm_hurdle_env_cfg(play=False),
        play_env_cfg=gndm_hurdle_env_cfg(play=True),
        rl_cfg=hurdle_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    athletic_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_athletic")
    athletic_rl_cfg.algorithm.entropy_coef = 0.003
    athletic_rl_cfg.save_interval = 250
    athletic_rl_cfg.max_iterations = 4_500
    register_mjlab_task(
        task_id="GNDM-Athletic-G1-v0",
        env_cfg=gndm_athletic_env_cfg(play=False),
        play_env_cfg=gndm_athletic_env_cfg(play=True),
        rl_cfg=athletic_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    # General Soldier physical foot-kick breaching skill (29-DOF, warm-started from GENERAL athletic)
    from gndm_train.tasks.g1_soldier_kick_env_cfg import gndm_soldier_kick_env_cfg

    kick_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_soldier_kick")
    kick_rl_cfg.algorithm.entropy_coef = 0.004
    kick_rl_cfg.algorithm.learning_rate = 3.0e-4
    kick_rl_cfg.save_interval = 100
    kick_rl_cfg.max_iterations = 3_000
    register_mjlab_task(
        task_id="GNDM-Soldier-Kick-G1-v0",
        env_cfg=gndm_soldier_kick_env_cfg(play=False),
        play_env_cfg=gndm_soldier_kick_env_cfg(play=True),
        rl_cfg=kick_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
    # Stage-2 robust fine-tune of the kick (straight front kick, entered from locomotion; resume from stage 1)
    kick_robust_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_soldier_kick")
    kick_robust_rl_cfg.algorithm.entropy_coef = 0.003
    kick_robust_rl_cfg.algorithm.learning_rate = 2.0e-4
    kick_robust_rl_cfg.save_interval = 100
    kick_robust_rl_cfg.max_iterations = 1_200
    register_mjlab_task(
        task_id="GNDM-Soldier-Kick-Robust-G1-v0",
        env_cfg=gndm_soldier_kick_env_cfg(play=False, robust=True),
        play_env_cfg=gndm_soldier_kick_env_cfg(play=True, robust=True),
        rl_cfg=kick_robust_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
    _TASKS_REGISTERED = True
