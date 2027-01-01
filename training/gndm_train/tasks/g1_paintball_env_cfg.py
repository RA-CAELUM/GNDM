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
    CROUCH_V2_LEG_12_POSE,
    KNEEL_V2_LEG_12_POSE,
    crouch_knee_contact,
    crouch_posture,
    kneel_torso_upright,
    sprint_progress,
    stance_posture_masked_factory,
    track_lin_vel_adaptive,
    still_when_commanded,
    idle_feet_planted,
    idle_yaw_hold,
    turn_place_pelvis_yaw_track,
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


def gndm_paintball_decoupled_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """v2 COMBAT policy: distinct planted-feet CROUCH (+ crouch-run) vs one-knee KNEEL, and a ~4 m/s SPRINT.

    Same 292-D observation / 12-D action layout as v0 (warm-starts from the deployed v0 checkpoint), but:
      * stance_height_cmd semantics: 0.74 stand | 0.54..0.66 crouch (feet planted, torso pitched forward)
        | 0.38 kneel code (right shank on the ground, pelvis 0.43 m, upright torso)
      * sprint mode on flat/slope terrain with an adaptive speed curriculum (2.2 -> 4.3 m/s cap)
      * crouch-run mode (0.8..2.1 m/s), deployment-matched 3.5 m/s^2 command slew
    """
    cfg = gndm_paintball_decoupled_env_cfg(play=play)

    # Terrain mix: more flat ground for high-speed running, fewer barrier hurdles.
    # NOTE: mjlab's `replace(ROUGH_TERRAINS_CFG)` shares ONE `sub_terrains` dict between every task built in
    # this process (later hurdle/athletic registrations rewrite it in place). Deep-copy so v2 keeps its own mix.
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        import copy

        cfg.scene.terrain.terrain_generator = copy.deepcopy(cfg.scene.terrain.terrain_generator)
        sub = cfg.scene.terrain.terrain_generator.sub_terrains
        if "flat" in sub:
            sub["flat"].proportion = 0.22
        if "barrier_hurdles" in sub:
            sub["barrier_hurdles"].proportion = 0.08

    # Base walking ranges stay at the v0 final stage; high speeds come from rifle_aim sprint mode
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.9, 1.6)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.95, 0.95)
    cfg.curriculum.pop("command_vel", None)

    aim = cfg.commands["rifle_aim"]
    assert isinstance(aim, RifleAimStanceCommandCfg)
    aim.v2_modes = True
    aim.rel_standing_height_envs = 0.46
    aim.rel_kneel_envs = 0.20
    aim.crouch_height_range = (0.54, 0.66)
    aim.kneel_cmd_height = 0.38
    aim.kneel_target_pelvis_height = 0.43
    aim.kneel_rsi_pose = KNEEL_V2_LEG_12_POSE
    aim.kneel_rsi_root_drop = 0.345
    aim.kneel_rsi_prob = 0.30  # most kneels must be entered dynamically (from walk / crouch / strafe)
    aim.crouch_rsi_pose = CROUCH_V2_LEG_12_POSE
    aim.crouch_rsi_root_drop = 0.205
    aim.sprint_prob = 0.75
    aim.crouch_run_prob = 0.60
    aim.sprint_curriculum_up = 0.15
    aim.sprint_curriculum_rel_err_up = 0.15
    aim.sprint_curriculum_fall_max = 0.30  # (env-wide fall share is ~0.5 incl. stairs/hurdles; sprint envs judged relative)
    aim.sprint_curriculum_rel_err_down = 0.35
    aim.sprint_curriculum_fall_max = 0.42  # sprint envs must not fall more than the env-wide baseline (~0.36)
    aim.sprint_curriculum_override_path = "/workspace/training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/curriculum_override.json"
    # Fix round 1 (reviewer): aim-induced body spin / creep at saturated aim, in kneel and while turning in place,
    # crouch-run zig-zags. Deployment aim limits are pitch +-0.62 / yaw +-0.52 -> train slightly beyond them.
    aim.aim_pitch_range = (-0.64, 0.50)
    aim.aim_yaw_range = (-0.55, 0.55)
    aim.aim_extreme_prob = 0.35
    aim.turn_in_place_prob = 0.45
    aim.aim_extreme_prob_static = 0.6
    aim.mode_heading_jitter_crouch_run = 0.75
    aim.mode_heading_jitter_sprint = 0.35
    twist_cmd.rel_standing_envs = 0.30

    # Left shank/knee ground contact (crouch must keep BOTH knees off the ground)
    lk_cfg = ContactSensorCfg(
        name="left_knee_ground_contact",
        primary=ContactMatch(mode="body", pattern="left_knee_link", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [lk_cfg])

    # Rewards
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
        func=track_lin_vel_adaptive,
        weight=4.5,
        params={"std": 0.45, "std_per_mps": 0.10, "command_name": "twist", "std_idle": 0.12},
    )
    cfg.rewards["sprint_progress"] = RewardTermCfg(
        func=sprint_progress, weight=1.5, params={"command_name": "rifle_aim", "twist_command_name": "twist"}
    )
    cfg.rewards["still_when_commanded"] = RewardTermCfg(
        func=still_when_commanded,
        weight=-5.0,
        params={"command_name": "rifle_aim", "twist_command_name": "twist", "kneel_scale": 4.0, "l1": True},
    )
    cfg.rewards["idle_yaw_hold"] = RewardTermCfg(func=idle_yaw_hold, weight=2.0, params={"twist_command_name": "twist"})
    cfg.rewards["idle_feet_planted"] = RewardTermCfg(
        func=idle_feet_planted, weight=-1.0, params={"command_name": "rifle_aim", "twist_command_name": "twist"}
    )
    # Fix round 2: turn-in-place under saturated aim must pivot the base, not just the waist
    cfg.rewards["turn_place_pelvis_yaw_track"] = RewardTermCfg(
        func=turn_place_pelvis_yaw_track, weight=3.0, params={"command_name": "rifle_aim", "twist_command_name": "twist"}
    )
    cfg.rewards["track_stance_height"].params.update({"kneel_threshold": 0.45, "kneel_pelvis_height": 0.43, "std": 0.06})
    cfg.rewards["track_stance_height"].weight = 3.0
    cfg.rewards["track_kneel_pose"].params["ref_pose"] = KNEEL_V2_LEG_12_POSE
    cfg.rewards["kneel_torso_upright"] = RewardTermCfg(
        func=kneel_torso_upright, weight=4.0, params={"command_name": "rifle_aim", "target_pitch": 0.08, "std": 0.15}
    )
    cfg.rewards["crouch_posture"] = RewardTermCfg(
        func=crouch_posture,
        weight=3.0,
        params={"command_name": "rifle_aim", "twist_command_name": "twist", "ref_pose": CROUCH_V2_LEG_12_POSE},
    )
    cfg.rewards["crouch_knee_contact"] = RewardTermCfg(
        func=crouch_knee_contact, weight=-3.0, params={"command_name": "rifle_aim"}
    )
    # Default-pose regularizer only for standing envs (it fought the deep crouch / kneel in v0)
    pose_cfg = cfg.rewards["pose"]
    cfg.rewards["pose"] = RewardTermCfg(
        func=stance_posture_masked_factory(),
        weight=pose_cfg.weight,
        params={**pose_cfg.params, "stance_command_name": "rifle_aim", "stand_min_height": 0.70},
    )
    return cfg


def gndm_paintball_decoupled_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """v3 COMBAT policy: v2 + distinct GAITS (walk / run / tactical shooting walk, phase-clock contact schedule) +
    terrain-adaptive FIRING STANCES (still aiming on the course-matched stairs / switchback / slopes) + precision.

    Observation = v2's 292-D + gait clock (5-D: one-hot walk/run/tactical, sin/cos phase) = 297-D (warm start: the
    new first-layer columns are zero, so the warm-started policy starts out exactly as v2).
    """
    import copy

    from gndm_train.mdp.gait_command import GaitClockCommandCfg, gait_clock_obs
    from gndm_train.mdp.gait_rewards import (
        aim_platform_precision,
        aim_stance_width,
        aim_support_centering,
        gait_contact_schedule,
        tactical_walk_smoothness,
    )
    from gndm_train.terrains.training_complex_terrains import (
        TcRampTerrainCfg,
        TcStraightStairsTerrainCfg,
        TcSwitchbackStairsTerrainCfg,
    )

    cfg = gndm_paintball_decoupled_v2_env_cfg(play=play)

    # Terrain: v2 mix + the Training Complex flights / switchback / ramps (firing stances on stairs & inclines)
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
        cfg.scene.terrain.terrain_generator = gen
        sub = gen.sub_terrains
        for c in sub.values():
            c.proportion *= 0.70
        sub["tc_stairs_up"] = TcStraightStairsTerrainCfg(proportion=0.08, num_steps=20)
        sub["tc_stairs_down"] = TcStraightStairsTerrainCfg(proportion=0.06, num_steps=10, descend=True)
        sub["tc_switchback"] = TcSwitchbackStairsTerrainCfg(proportion=0.06)
        sub["tc_ramp_up"] = TcRampTerrainCfg(proportion=0.05, mode="up")
        sub["tc_ramp_down"] = TcRampTerrainCfg(proportion=0.05, mode="down")
        gen.size = (12.0, 12.0)
        for c in sub.values():
            c.size = gen.size
        gen.num_cols = len(sub)

    cfg.commands["gait"] = GaitClockCommandCfg(resampling_time_range=(4.0, 8.0))
    gait_obs = {"gait_clock": ObservationTermCfg(func=gait_clock_obs, params={"command_name": "gait"})}
    cfg.observations["actor"].terms.update(gait_obs)
    cfg.observations["critic"].terms.update(gait_obs)

    # Gaits
    cfg.rewards["gait_contact_schedule"] = RewardTermCfg(func=gait_contact_schedule, weight=1.2)
    cfg.rewards["tactical_walk_smoothness"] = RewardTermCfg(func=tactical_walk_smoothness, weight=-2.0)
    # The generic air-time term rewards long swings at every speed: the clock now sets step timing
    cfg.rewards["air_time"].weight = 0.30
    # Firing stances / precision (still aiming: stand, crouch, kneel; on flat, stairs and slopes)
    cfg.rewards["aim_platform_precision"] = RewardTermCfg(func=aim_platform_precision, weight=2.0)
    cfg.rewards["aim_support_centering"] = RewardTermCfg(func=aim_support_centering, weight=1.0)
    cfg.rewards["aim_stance_width"] = RewardTermCfg(func=aim_stance_width, weight=0.5)
    cfg.rewards["rifle_barrel_stability"].weight = -0.25
    # Stability
    cfg.rewards["upright"].weight = 0.85
    return cfg


def gndm_multiweapon_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Multi-weapon COMBAT v0: fine-tune of COMBAT v4 (same 297-D observation, resumes from v4_riflecol) across every
    weapon hold in sim/weapons/configs/*_pose.yaml (pistols two-handed, SMGs, rifles, LMG, shotgun, snipers, launchers).

      * arm hold: each held-rifle resample keeps the M4A1 C-clamp with prob 0.35, else one of the 16 solved holds
        (the policy observes the arm joints, so an unseen hold made the v4 legs fall within 1 s on the course);
      * payload: right-hand mass 0.3..3.0 kg (pistol 0.44 kg .. M200 2.8 kg) on top of the torso payload DR;
      * recoil: kick ranges widened to cover pistol to sniper / shotgun / recoilless launcher impulses
        (sim/weapons recoil_scale 0.35..2.5 of the M4A1).
    """
    import glob as _glob

    cfg = gndm_paintball_decoupled_v4_env_cfg(play=play)
    aim = cfg.commands["rifle_aim"]
    from pathlib import Path as _P

    poses = sorted(_glob.glob(str(_P(__file__).resolve().parents[3] / "sim" / "weapons" / "configs" / "*_pose.yaml")))
    if not poses:
        raise FileNotFoundError("no weapon holds: run `python -m sim.weapons.build_course_configs` first")
    aim.weapon_pose_yamls = tuple(poses)
    aim.weapon_base_prob = 0.35
    if not play:
        if "m4a1_hand_mass" in cfg.events:
            cfg.events["m4a1_hand_mass"].params["ranges"] = (0.3, 3.0)
        rec = cfg.events.get("rifle_recoil")
        if rec is not None:
            rec.params["kick_back_vel_range"] = (0.02, 0.20)
            rec.params["pitch_up_angvel_range"] = (0.03, 0.30)
            rec.params["yaw_jitter_angvel_range"] = (-0.12, 0.12)
    return cfg


def gndm_multiweapon_stride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Multi-weapon COMBAT, stride fix: fine-tune of multi-weapon v0b against the shuffle.

    Measured on the course (GNDM_GAIT_DBG): each foot touched down twice per gait-clock cycle (~0.34 s per foot under
    a 1.5 Hz tactical clock), ~10-14 cm steps, ~7 cm foot lift, 0.5 m/s achieved for 0.7-0.9 m/s commanded. Fixes:
      * gait_stance_lift: every foot off the ground inside its clock stance window is penalised;
      * gait_contact_schedule 1.2 -> 3.0 (follow the clock);
      * air_time: only swings >= 0.20 s pay (was 0.10 s, which paid for taps).
    """
    from gndm_train.mdp.gait_rewards import gait_stance_lift

    cfg = gndm_multiweapon_env_cfg(play=play)
    cfg.rewards["gait_stance_lift"] = RewardTermCfg(func=gait_stance_lift, weight=-1.0)
    cfg.rewards["gait_contact_schedule"].weight = 3.0
    cfg.rewards["air_time"].params["threshold_min"] = 0.20
    return cfg


def gndm_multiweapon_stride_v1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stride fix v1 (resumes stride v0): the v0 gait terms slowed the sprint (2.4 -> 2.0 m/s for ~3.4 commanded), so
    the stance-lift penalty and the extra clock weight apply to the walk / tactical clocks only; the run clock keeps the
    v4 schedule weight (1.2)."""
    from gndm_train.mdp.gait_command import GAIT_TACTICAL, GAIT_WALK
    from gndm_train.mdp.gait_rewards import gait_contact_schedule_masked, gait_stance_lift

    walkish = (GAIT_WALK, GAIT_TACTICAL)
    cfg = gndm_multiweapon_env_cfg(play=play)
    cfg.rewards["gait_stance_lift"] = RewardTermCfg(func=gait_stance_lift, weight=-1.0, params={"gait_ids": walkish})
    cfg.rewards["gait_contact_schedule_walk"] = RewardTermCfg(
        func=gait_contact_schedule_masked, weight=1.8, params={"gait_ids": walkish})
    cfg.rewards["air_time"].params["threshold_min"] = 0.20
    return cfg


def gndm_multiweapon_stride_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stride fix v2 (resumes stride v1, which still put down ~3-4 steps/s of ~16 cm at 0.5 m/s): stronger
    one-swing-per-cycle penalty, a step-length reward, and half the tactical anti-bob penalty (bobbing is what a real
    stride costs, and that penalty made shuffling the cheapest tactical walk). Walk / tactical clocks only."""
    from gndm_train.mdp.gait_command import GAIT_TACTICAL, GAIT_WALK
    from gndm_train.mdp.gait_rewards import gait_step_length

    walkish = (GAIT_WALK, GAIT_TACTICAL)
    cfg = gndm_multiweapon_stride_v1_env_cfg(play=play)
    cfg.rewards["gait_stance_lift"].weight = -2.5
    cfg.rewards["gait_step_length"] = RewardTermCfg(func=gait_step_length, weight=1.5, params={"gait_ids": walkish})
    cfg.rewards["tactical_walk_smoothness"].weight = -1.0
    return cfg


def gndm_multiweapon_stride_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stride fix v3 (resumes stride v2: one swing per foot per cycle, but ~0.5 m/s walked for ~0.6 commanded, so
    ~16-18 cm steps): adds tight walk / tactical forward-speed tracking."""
    from gndm_train.mdp.gait_command import GAIT_TACTICAL, GAIT_WALK
    from gndm_train.mdp.gait_rewards import gait_walk_speed_tracking

    cfg = gndm_multiweapon_stride_v2_env_cfg(play=play)
    cfg.rewards["gait_walk_speed_tracking"] = RewardTermCfg(
        func=gait_walk_speed_tracking, weight=2.0, params={"gait_ids": (GAIT_WALK, GAIT_TACTICAL)})
    return cfg


def gndm_multiweapon_stride_v4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stride fix v4 (resumes stride v2): v3's rewards, but the step-length and tight walk-speed terms only on flat /
    gentle-slope terrain (v3 took ~21 cm steps on flat but stalled at the foot of stair flight S2A on the course), and
    run-gait speed tracking to keep the sprint (v3: 1.94 m/s on the sprint leg, v2 2.27, v1 2.42)."""
    from gndm_train.mdp.gait_command import GAIT_RUN
    from gndm_train.mdp.gait_rewards import gait_walk_speed_tracking

    cfg = gndm_multiweapon_stride_v3_env_cfg(play=play)
    cfg.rewards["gait_step_length"].params["flat_only"] = True
    cfg.rewards["gait_walk_speed_tracking"].params["flat_only"] = True
    cfg.rewards["gait_run_speed_tracking"] = RewardTermCfg(
        func=gait_walk_speed_tracking, weight=1.0, params={"gait_ids": (GAIT_RUN,), "std": 0.5, "flat_only": True})
    return cfg


def gndm_multiweapon_stride_v5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stride fix v5 (resumes stride v3, which has ~21 cm steps): v4's flat-only mask starved the stride terms (flat
    is mostly sprinting), so the step-length, walk-speed and run-speed terms are off on stair terrains only."""
    cfg = gndm_multiweapon_stride_v4_env_cfg(play=play)
    for k in ("gait_step_length", "gait_walk_speed_tracking", "gait_run_speed_tracking"):
        cfg.rewards[k].params["flat_only"] = False
        cfg.rewards[k].params["off_stairs"] = True
    return cfg


def gndm_multiweapon_fast_strafe_v6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Fast & smooth athletic strafing v6 (resumes mw_stride_v5 directly; identical 297-D obs space):
    * Expands lateral velocity range to +/-1.35 m/s (vs +/-0.50 m/s) across 35% strafe/diagonal/circle-strafe envs
    * Dedicated tight lateral velocity tracking (track_lin_vel_y, weight=3.5, std=0.15)
    * Low-bob roll/pitch & vertical stability while strafing (strafe_low_bob_stability)
    * Anti-scissor stance-width clearance (strafe_stance_width_clearance) so feet never clip ankles at 1.2+ m/s
    * Lateral-joint action smoothness penalty on hip_roll/hip_yaw/ankle_roll (strafe_lateral_smoothness)"""
    import dataclasses
    from gndm_train.mdp.turn_command import TurnInPlaceVelocityCommandCfg
    from gndm_train.mdp.tactical_rewards import (
        track_lin_vel_y,
        strafe_low_bob_stability,
        strafe_stance_width_clearance,
        strafe_lateral_smoothness,
    )

    cfg = gndm_multiweapon_stride_v5_env_cfg(play=play)
    tw = cfg.commands["twist"]
    base_kw = {f.name: getattr(tw, f.name) for f in dataclasses.fields(UniformVelocityCommandCfg)}
    tw_fast = TurnInPlaceVelocityCommandCfg(
        **base_kw,
        rel_pivot_envs=0.0,
        rel_creep_envs=0.0,
        rel_slow_envs=0.0,
        rel_strafe_envs=0.35,
        strafe_vy=(0.35, 1.35),
        strafe_vx=(-0.50, 0.70),
        strafe_wz=0.45,
        strafe_right_frac=0.55,
    )
    tw_fast.ranges.lin_vel_y = (-1.35, 1.35)
    cfg.commands["twist"] = tw_fast

    cfg.rewards["track_lateral_velocity"] = RewardTermCfg(
        func=track_lin_vel_y, weight=3.5, params={"std": 0.15, "min_cmd": 0.10}
    )
    cfg.rewards["strafe_low_bob"] = RewardTermCfg(
        func=strafe_low_bob_stability, weight=1.2, params={"min_lat_cmd": 0.25, "ang_vel_std": 0.28, "vert_vel_std": 0.20}
    )
    cfg.rewards["strafe_stance_width"] = RewardTermCfg(
        func=strafe_stance_width_clearance, weight=0.8, params={"min_lat_cmd": 0.25, "min_width": 0.20, "target_width": 0.28, "std": 0.08}
    )
    cfg.rewards["strafe_lat_smooth"] = RewardTermCfg(
        func=strafe_lateral_smoothness, weight=-0.04, params={"min_lat_cmd": 0.20}
    )
    return cfg


def gndm_multiweapon_apex_v7_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Apex G1 speed + maneuverability + FCS-suspension v7 (resumes mw_fast_strafe_v6 directly; 297-D obs):
    * Targets >3.3 m/s Unitree G1 record: lin_vel_x (-1.2, 4.0) m/s, lin_vel_y (-1.4, 1.4) m/s, ang_vel_z (-1.6, 1.6) rad/s
    * Stronger lateral tracking (weight=5.0, std=0.14) + explicit strafe_yaw_hold (eliminates right-strafe yaw drift)
    * Full-envelope low-bob stability (sprint_aim_low_bob_stability + strafe_low_bob_stability) so the legs act as
      active suspension for the 500 Hz FCS at 3.5+ m/s sprint and 1.2+ m/s strafe."""
    from gndm_train.mdp.tactical_rewards import sprint_aim_low_bob_stability, strafe_yaw_hold

    cfg = gndm_multiweapon_fast_strafe_v6_env_cfg(play=play)
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (-1.2, 4.0)
    tw.ranges.lin_vel_y = (-1.4, 1.4)
    tw.ranges.ang_vel_z = (-1.6, 1.6)
    tw.rel_strafe_envs = 0.35
    tw.strafe_vy = (0.45, 1.40)
    tw.strafe_vx = (-0.60, 0.90)
    tw.strafe_wz = 0.65
    tw.strafe_right_frac = 0.58

    cfg.rewards["track_lateral_velocity"].weight = 5.0
    cfg.rewards["track_lateral_velocity"].params["std"] = 0.14
    cfg.rewards["strafe_yaw_hold"] = RewardTermCfg(
        func=strafe_yaw_hold, weight=1.5, params={"min_lat_cmd": 0.25, "max_wz_cmd": 0.08, "wz_std": 0.18}
    )
    cfg.rewards["sprint_aim_low_bob"] = RewardTermCfg(
        func=sprint_aim_low_bob_stability, weight=1.5, params={"min_fwd_cmd": 1.2, "ang_vel_std": 0.30, "vert_vel_std": 0.22}
    )
    return cfg


def gndm_g1_plus_agile_v8_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Agile G1+ Omnidirectional Combat WBC v8 (resumes mw_apex_v7 directly; 297-D obs):
    * Tuned for G1+ (2-DOF neck gimbal + 24-DOF Inspire hands + 0.52 kg freejoint Magnum) via
      heavier torso/upper-body payload randomization (+0.8..+2.2 kg).
    * Eliminates tank-like movement: 50% strafe-drill envs (vy up to 1.4 m/s, backpedal -1.0 m/s),
      snappy yaw pivots (ang_vel_z +-2.2 rad/s), and boosted low-bob active suspension so the
      freejoint Magnum stays locked (>200 N) during fast lateral cuts and long-range shots."""
    cfg = gndm_multiweapon_apex_v7_env_cfg(play=play)
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (-1.1, 3.2)
    tw.ranges.lin_vel_y = (-1.4, 1.4)
    tw.ranges.ang_vel_z = (-2.2, 2.2)
    tw.rel_strafe_envs = 0.50
    tw.strafe_vy = (0.55, 1.40)
    tw.strafe_vx = (-1.00, 0.90)
    tw.strafe_wz = 1.20
    tw.strafe_right_frac = 0.52

    cfg.rewards["track_lateral_velocity"].weight = 6.5
    cfg.rewards["track_lateral_velocity"].params["std"] = 0.14
    cfg.rewards["strafe_yaw_hold"].weight = 2.2
    cfg.rewards["sprint_aim_low_bob"].weight = 2.5
    cfg.rewards["sprint_aim_low_bob"].params["min_fwd_cmd"] = 0.65

    # Account for G1+ 2-DOF neck gimbal + 24-DOF Inspire hands + 0.52 kg Magnum inertia
    if "rifle_payload_mass" in cfg.events and "ranges" in cfg.events["rifle_payload_mass"].params:
        cfg.events["rifle_payload_mass"].params["ranges"] = (0.8, 2.2)
    return cfg


def gndm_g1_plus_kimodo_amp_v9_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Kimodo-G1 Human-Mocap-Prior Continuous Omnidirectional WBC v9 (resumes g1_plus_agile_v8; 297-D obs):
    * Pulls the 12-leg continuous `(vx, vy, wz)` policy directly onto the native Kimodo-G1 human
      locomotion manifold (`kimodo_human_gait_style`, weight=3.5) -> natural athletic human stride,
      bent-knee stance, and zero pure-RL floppiness without needing a physical mocap studio!
    * Preserves full G1+ Inspire-hand + Magnum payload DR (+0.8..+2.2 kg) & low-bob suspension."""
    from gndm_train.mdp.kimodo_gait_style import kimodo_human_gait_style

    cfg = gndm_g1_plus_agile_v8_env_cfg(play=play)
    cfg.rewards["kimodo_human_gait_style"] = RewardTermCfg(
        func=kimodo_human_gait_style, weight=3.5, params={"sigma": 0.65}
    )
    cfg.rewards["sprint_aim_low_bob"].weight = 3.2
    return cfg


def gndm_g1_plus_kimodo_amp_v10_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Anti-Cheat Dynamic Kimodo-G1 AMP Continuous Omnidirectional WBC v10 (resumes v9; 297-D obs):
    * Replaces static 12-leg Chamfer with 28-D dynamic `(linvel_b, pz, q_leg, dq_leg)` matching
      across 20+ native Kimodo-G1 clips (including agile sprint, 90° cuts, fast strafe, backpedal,
      crouch-walk) gated by actual command-velocity compliance -> impossible to farm static poses!
    * Tightens action smoothness & low-bob aim suspension for crisp, non-floppy CQB locomotion."""
    from gndm_train.mdp.kimodo_gait_style import kimodo_dynamic_amp_style

    cfg = gndm_g1_plus_agile_v8_env_cfg(play=play)
    cfg.rewards["kimodo_dynamic_amp_style"] = RewardTermCfg(
        func=kimodo_dynamic_amp_style, weight=5.0, params={"sigma": 1.45}
    )
    cfg.rewards["sprint_aim_low_bob"].weight = 3.6
    cfg.rewards["action_rate_l2"].weight = -0.08
    return cfg


def gndm_paintball_decoupled_v4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """v4 COMBAT: Same 297-D observation as v3 (resumes from v3 directly; no real-firearm collision proxies)."""
    return gndm_paintball_decoupled_v3_env_cfg(play=play)


def _stair_paths(cfg: ManagerBasedRlEnvCfg) -> dict[str, list[list[tuple[float, float]]]]:
    """Waypoint paths (relative to each stair sub-terrain's spawn origin) for StairPathVelocityCommandCfg."""
    from gndm_train.terrains.linear_stairs import LinearStairsTerrainCfg
    from gndm_train.terrains.training_complex_terrains import TcStraightStairsTerrainCfg, TcSwitchbackStairsTerrainCfg

    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None:
        return {}
    sx, sy = float(gen.size[0]), float(gen.size[1])
    out: dict[str, list[list[tuple[float, float]]]] = {}
    for name, c in gen.sub_terrains.items():
        if isinstance(c, TcStraightStairsTerrainCfg):
            n = int(max(2, min(c.num_steps, (sx - 2.0 * c.pad_length) // c.tread)))
            run = n * c.tread
            if c.descend:
                top_len = sx - c.pad_length - run
                ox = 0.5 * c.pad_length if c.descend_spawn_back < 0.0 else max(0.4, top_len - c.descend_spawn_back)
                end = sx - 0.5 * c.pad_length
            else:
                ox = 0.5 * c.pad_length
                end = min(sx - 0.5, c.pad_length + run + 1.0)
            out[name] = [[(end - ox, 0.0)]]
        elif isinstance(c, TcSwitchbackStairsTerrainCfg):
            run = c.steps_per_flight * c.tread
            x0 = max(0.4, 0.5 * (sx - (c.pad_length + run + c.landing_depth)))
            ox = x0 + 0.5 * c.pad_length
            xa = x0 + c.pad_length
            x_land = xa + run
            xl = x_land + 0.5 * c.landing_depth - ox
            w = c.flight_width
            x_top = (x_land - run - 0.9) - ox
            out[name] = [[(xl, 0.0), (xl, w), (x_top, w)]]
        elif isinstance(c, LinearStairsTerrainCfg):
            reach = 0.5 * sx - 0.8
            out[name] = [[(reach, 0.0)], [(-reach, 0.0)]]
    return out


def gndm_stair_soldier_env_cfg(play: bool = False, path_follow: bool = False) -> ManagerBasedRlEnvCfg:
    """Stair Soldier v0: a FROM-SCRATCH stair specialist with the COMBAT interface (297-D obs, 12 leg DOFs; same
    router slot as unified v4, swapped in on stair legs).

    Why (laptop course analysis 2026-12-22): every deployed walker leans on a torso-only `upright` reward, so the
    policies learned a posterior pelvic tilt (pelvis -10..-23 deg, hips nearly straight, waist folded forward:
    "crotch out"), worst on stairs; fine-tunes cannot unlearn it. This task:
      * terrain: the Training Complex flights (20-step up, 10-step down, switchbacks; riser 0.15 / tread 0.30) plus
        generic stairs and a little flat ground -- no hurdles / ramps / sprint;
      * both rifle cases: ~55% rifle HELD (C-clamp aim pose, aim pitch/yaw over the full range while climbing and
        descending, recoil kicks = shooting on the stairs), ~45% rifle SLUNG (neutral ready arms, rifle_hold_flag 0,
        torso COM shifted back for the rifle on the back);
      * posture: a level-PELVIS reward next to the torso one and a 4x stronger standing leg-posture term;
      * no kneel / jump / cover-lean / sprint modes.
    """
    import copy

    from gndm_train.terrains.training_complex_terrains import TcStraightStairsTerrainCfg, TcSwitchbackStairsTerrainCfg

    cfg = gndm_paintball_decoupled_v4_env_cfg(play=play)

    # Terrain: stairs only (+10% flat to start and stop on)
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
        cfg.scene.terrain.terrain_generator = gen
        old = gen.sub_terrains
        sub = {
            "tc_stairs_up": TcStraightStairsTerrainCfg(proportion=0.25, num_steps=20),
            "tc_stairs_down": TcStraightStairsTerrainCfg(proportion=0.22, num_steps=10, descend=True,
                                                         descend_spawn_back=1.2 if path_follow else -1.0),
            "tc_switchback": TcSwitchbackStairsTerrainCfg(proportion=0.15),
        }
        for k, prop in (("linear_stairs_up", 0.10), ("pyramid_stairs_inv", 0.09), ("pyramid_stairs", 0.09), ("flat", 0.10)):
            if k in old:
                sub[k] = old[k]
                sub[k].proportion = prop
        if "linear_stairs_up" in sub:
            sub["linear_stairs_up"].step_height_range = (0.08, 0.18)
        for k in ("pyramid_stairs_inv", "pyramid_stairs"):
            if k in sub:
                sub[k].step_height_range = (0.06, 0.18)
        gen.sub_terrains = sub
        for c in sub.values():
            c.size = gen.size
        gen.num_cols = len(sub)

    # Commands: walking speeds for stairs; stand / light crouch only; rifle held vs slung; aim while moving
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.4, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.3, 0.3)
    twist_cmd.ranges.ang_vel_z = (-0.6, 0.6)
    twist_cmd.rel_standing_envs = 0.10
    cfg.curriculum.pop("command_vel", None)

    # v1 (2026-12-23): path-following twist on the stair patches (the deployed router drives the specialist straight up
    # / down a flight and around the landing; random spawn yaw + random headings left v0 walking around the pads) and a
    # path-progress terrain curriculum (the distance rule never promoted the folded switchback path).
    if path_follow:
        from dataclasses import fields as _fields

        from gndm_train.mdp.stair_path_command import StairPathVelocityCommandCfg, terrain_levels_path

        paths = _stair_paths(cfg)
        base = {f.name: getattr(twist_cmd, f.name) for f in _fields(twist_cmd) if f.init}
        cfg.commands["twist"] = StairPathVelocityCommandCfg(**base, paths=paths, path_prob=0.85, path_speed=(0.5, 0.9))
        if "terrain_levels" in cfg.curriculum:
            cfg.curriculum["terrain_levels"].func = terrain_levels_path
            cfg.curriculum["terrain_levels"].params = {"command_name": "twist"}
        cfg.episode_length_s = 30.0  # the switchback path is ~10.7 m with two 90 deg turns
        rb = cfg.events.get("reset_base")
        if rb is not None and "yaw" in rb.params.get("pose_range", {}):
            rb.params["pose_range"]["yaw"] = (-1.0, 1.0)  # roughly facing the flight; the path command turns the rest
            # the switchback's first flight is a 1.2 m walled corridor: +-0.5 m spawn noise put robots against the walls
            rb.params["pose_range"]["x"] = (-0.25, 0.25)
            rb.params["pose_range"]["y"] = (-0.25, 0.25)
        # v1b (2026-12-23): the switchback was the one terrain still stuck (level ~0.5): spawn more robots there
        if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
            st = cfg.scene.terrain.terrain_generator.sub_terrains
            for k, prop in (("tc_stairs_up", 0.22), ("tc_stairs_down", 0.20), ("tc_switchback", 0.30),
                            ("linear_stairs_up", 0.08), ("flat", 0.08)):
                if k in st:
                    st[k].proportion = prop

    aim = cfg.commands["rifle_aim"]
    assert isinstance(aim, RifleAimStanceCommandCfg)
    aim.rel_standing_height_envs = 0.90  # rest: light crouch-walk
    aim.rel_kneel_envs = 0.0
    aim.crouch_height_range = (0.62, 0.68)
    aim.sprint_prob = 0.0
    aim.crouch_run_prob = 0.0
    aim.rifle_hold_prob = 0.55
    aim.lean_prob = 0.05
    aim.enable_jump_pulses = False
    aim.offhand_reach_prob = 0.10
    aim.aim_extreme_prob = 0.25
    aim.turn_in_place_prob = 0.15

    if not play:
        # slung rifle hangs on the back: let the torso COM sit up to 7 cm behind nominal (was +-2.5 cm)
        com = cfg.events.get("base_com")
        if com is not None and isinstance(com.params.get("ranges"), dict) and 0 in com.params["ranges"]:
            com.params["ranges"][0] = (-0.07, 0.025)

    # Rewards: level pelvis + leg posture (no crotch-out), steady barrel while stepping; drop unused modes
    up = cfg.rewards["upright"]
    # tight tolerance: mjlab's upright std (0.45 rad) still paid 88% for the 9-13 deg posterior tilt (iteration-3000
    # course check); std 0.12 rad pays ~30% at 9 deg
    cfg.rewards["pelvis_upright"] = RewardTermCfg(
        func=up.func, weight=2.0,
        params={**up.params, "std": 0.12, "asset_cfg": SceneEntityCfg("robot", body_names=("pelvis",))},
    )
    cfg.rewards["pose"].weight = 0.6
    cfg.rewards["rifle_barrel_stability"].weight = -0.5
    for k in ("track_kneel_pose", "kneel_ground_contact", "track_cover_lean", "jump_barrier_clearance",
              "sprint_progress", "kneel_torso_upright", "crouch_knee_contact"):
        if k in cfg.rewards:
            cfg.rewards[k].weight = 0.0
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

    # Env cfg factories share (and edit in place) module-level terrain-generator objects, so a task built later would
    # silently change the terrain of every task registered before it. Snapshot each cfg when it is registered.
    import copy as _copy

    _register = globals()["register_mjlab_task"]

    def register_mjlab_task(**kw):
        kw["env_cfg"] = _copy.deepcopy(kw["env_cfg"])
        kw["play_env_cfg"] = _copy.deepcopy(kw["play_env_cfg"])
        return _register(**kw)

    register_mjlab_task(
        task_id="GNDM-Paintball-Decoupled-G1-v0",
        env_cfg=gndm_paintball_decoupled_env_cfg(play=False),
        play_env_cfg=gndm_paintball_decoupled_env_cfg(play=True),
        rl_cfg=gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled"),
        runner_cls=VelocityOnPolicyRunner,
    )
    # v2 COMBAT: distinct crouch vs kneel + ~4 m/s sprint (fine-tuned from the deployed v0 checkpoint)
    v2_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled_v2")
    v2_rl_cfg.algorithm.learning_rate = 5.0e-4
    v2_rl_cfg.algorithm.entropy_coef = 0.003
    v2_rl_cfg.save_interval = 100
    v2_rl_cfg.max_iterations = 3_000
    register_mjlab_task(
        task_id="GNDM-Paintball-Decoupled-G1-v2",
        env_cfg=gndm_paintball_decoupled_v2_env_cfg(play=False),
        play_env_cfg=gndm_paintball_decoupled_v2_env_cfg(play=True),
        rl_cfg=v2_rl_cfg,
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

    v3_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled_v3")
    v3_rl_cfg.algorithm.entropy_coef = 0.004
    v3_rl_cfg.algorithm.learning_rate = 3.0e-4
    v3_rl_cfg.save_interval = 200
    v3_rl_cfg.max_iterations = 4_000
    register_mjlab_task(
        task_id="GNDM-Paintball-Decoupled-G1-v3",
        env_cfg=gndm_paintball_decoupled_v3_env_cfg(play=False),
        play_env_cfg=gndm_paintball_decoupled_v3_env_cfg(play=True),
        rl_cfg=v3_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    v4_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled_v3")
    v4_rl_cfg.algorithm.entropy_coef = 0.004
    v4_rl_cfg.algorithm.learning_rate = 3.0e-4
    v4_rl_cfg.save_interval = 200
    v4_rl_cfg.max_iterations = 2_000
    register_mjlab_task(
        task_id="GNDM-Paintball-Decoupled-G1-v4",
        env_cfg=gndm_paintball_decoupled_v4_env_cfg(play=False),
        play_env_cfg=gndm_paintball_decoupled_v4_env_cfg(play=True),
        rl_cfg=v4_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    # Multi-weapon COMBAT v0: v4 fine-tuned across all weapon holds / payloads / recoil (laptop, resumes v4_riflecol)
    mw_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_paintball_decoupled_v3")
    mw_rl_cfg.algorithm.entropy_coef = 0.003
    mw_rl_cfg.algorithm.learning_rate = 2.0e-4
    mw_rl_cfg.save_interval = 100
    mw_rl_cfg.max_iterations = 3_000
    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeapon-G1-v0",
        env_cfg=gndm_multiweapon_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    # Multi-weapon COMBAT stride fix: one swing per foot per clock cycle (laptop, resumes multi-weapon v0b)
    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v0",
        env_cfg=gndm_multiweapon_stride_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v1",
        env_cfg=gndm_multiweapon_stride_v1_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_v1_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v2",
        env_cfg=gndm_multiweapon_stride_v2_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_v2_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v3",
        env_cfg=gndm_multiweapon_stride_v3_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_v3_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v4",
        env_cfg=gndm_multiweapon_stride_v4_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_v4_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-MultiWeaponStride-G1-v5",
        env_cfg=gndm_multiweapon_stride_v5_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_stride_v5_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-FastStrafe-G1-v6",
        env_cfg=gndm_multiweapon_fast_strafe_v6_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_fast_strafe_v6_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-ApexG1-v7",
        env_cfg=gndm_multiweapon_apex_v7_env_cfg(play=False),
        play_env_cfg=gndm_multiweapon_apex_v7_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-G1PlusAgile-v8",
        env_cfg=gndm_g1_plus_agile_v8_env_cfg(play=False),
        play_env_cfg=gndm_g1_plus_agile_v8_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-G1PlusKimodoAMP-v9",
        env_cfg=gndm_g1_plus_kimodo_amp_v9_env_cfg(play=False),
        play_env_cfg=gndm_g1_plus_kimodo_amp_v9_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    register_mjlab_task(
        task_id="GNDM-Combat-G1PlusKimodoAMP-v10",
        env_cfg=gndm_g1_plus_kimodo_amp_v10_env_cfg(play=False),
        play_env_cfg=gndm_g1_plus_kimodo_amp_v10_env_cfg(play=True),
        rl_cfg=mw_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    # Stair Soldier v0: from-scratch stair specialist (rifle held + aiming / slung), COMBAT interface
    stair_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_stair_soldier")
    stair_rl_cfg.save_interval = 500
    stair_rl_cfg.max_iterations = 10_000
    register_mjlab_task(
        task_id="GNDM-StairSoldier-G1-v0",
        env_cfg=gndm_stair_soldier_env_cfg(play=False),
        play_env_cfg=gndm_stair_soldier_env_cfg(play=True),
        rl_cfg=stair_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
    # Dex grasp v0: G1 right arm + stock Dex3-1 hand, fixed torso, grasp a block and carry it to a 3-D target
    from gndm_train.tasks.g1_dex_grasp_env_cfg import gndm_dex_grasp_env_cfg, gndm_dex_grasp_ppo_runner_cfg
    from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner

    register_mjlab_task(
        task_id="GNDM-DexGrasp-G1-v0",
        env_cfg=gndm_dex_grasp_env_cfg(play=False),
        play_env_cfg=gndm_dex_grasp_env_cfg(play=True),
        rl_cfg=gndm_dex_grasp_ppo_runner_cfg(),
        runner_cls=ManipulationOnPolicyRunner,
    )

    # Inspire (5-finger) variants -- the hand the course robot shows, now with working joints
    register_mjlab_task(
        task_id="GNDM-DexGrasp-Inspire-G1-v0",
        env_cfg=gndm_dex_grasp_env_cfg(play=False, hand="inspire"),
        play_env_cfg=gndm_dex_grasp_env_cfg(play=True, hand="inspire"),
        rl_cfg=gndm_dex_grasp_ppo_runner_cfg(),
        runner_cls=ManipulationOnPolicyRunner,
    )

    # Dex weapon grasp v0: same arm + hand, pick the M17 pistol up by its grip (fingertip-on-grip contact reward)
    # (weapon assets live in sim/assets/<id>; skip the task where they are not checked out, e.g. on a cloud VM)
    from gndm_train.assets.weapons import WEAPON_DIR
    from gndm_train.tasks.g1_dex_grasp_env_cfg import gndm_dex_weapon_grasp_env_cfg

    if (WEAPON_DIR / "sig_sauer_m17" / "specs.yaml").exists():
        pistol_rl = gndm_dex_grasp_ppo_runner_cfg()
        pistol_rl.experiment_name = "gndm_g1_dex_pistol"
        register_mjlab_task(
            task_id="GNDM-DexPistolGrasp-G1-v0",
            env_cfg=gndm_dex_weapon_grasp_env_cfg("sig_sauer_m17", play=False),
            play_env_cfg=gndm_dex_weapon_grasp_env_cfg("sig_sauer_m17", play=True),
            rl_cfg=pistol_rl,
            runner_cls=ManipulationOnPolicyRunner,
        )

    # Magazine insertion (first reload skill): Inspire hand seats a magazine in a mounted weapon (box-decomposed
    # magwell collision + latch). Rifle first (M4A1), pistol variant (Glock 17).
    if (WEAPON_DIR / "m4a1" / "magwell.yaml").exists():
        from gndm_train.tasks.g1_mag_insert_env_cfg import gndm_mag_insert_env_cfg, gndm_mag_insert_ppo_runner_cfg

        from gndm_train.tasks.g1_loadout_draw_env_cfg import (DRAW_TASKS, gndm_loadout_draw_env_cfg,
                                                              gndm_loadout_draw_ppo_runner_cfg)

        # draw from the loadout: rifle mags from chest pouches, pistol mags from the left hip, pistol from the right hip
        for task_id, item, wid in DRAW_TASKS:
            register_mjlab_task(
                task_id=task_id,
                env_cfg=gndm_loadout_draw_env_cfg(item, wid, play=False),
                play_env_cfg=gndm_loadout_draw_env_cfg(item, wid, play=True),
                rl_cfg=gndm_loadout_draw_ppo_runner_cfg(item),
                runner_cls=ManipulationOnPolicyRunner,
            )

        for task_id, wid in (("GNDM-MagInsert-Inspire-G1-v0", "m4a1"), ("GNDM-MagInsert-Pistol-Inspire-G1-v0", "glock_17")):
            rl = gndm_mag_insert_ppo_runner_cfg()
            if wid != "m4a1":
                rl.experiment_name = "gndm_g1_mag_insert_pistol"
            register_mjlab_task(
                task_id=task_id,
                env_cfg=gndm_mag_insert_env_cfg(wid, play=False),
                play_env_cfg=gndm_mag_insert_env_cfg(wid, play=True),
                rl_cfg=rl,
                runner_cls=ManipulationOnPolicyRunner,
            )

    # Stair Soldier v1: v0 + path-following twist on the stair patches + path-progress curriculum (resumes v0b)
    register_mjlab_task(
        task_id="GNDM-StairSoldier-G1-v1",
        env_cfg=gndm_stair_soldier_env_cfg(play=False, path_follow=True),
        play_env_cfg=gndm_stair_soldier_env_cfg(play=True, path_follow=True),
        rl_cfg=stair_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    # GENERAL athletic v1: stair / switchback fine-tune of the deployed v0 athletic policy (warm start)
    from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_stairs_env_cfg

    athletic_stairs_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_athletic_stairs")
    athletic_stairs_rl_cfg.algorithm.entropy_coef = 0.003
    athletic_stairs_rl_cfg.algorithm.learning_rate = 3e-4
    athletic_stairs_rl_cfg.save_interval = 200
    athletic_stairs_rl_cfg.max_iterations = 3_000
    register_mjlab_task(
        task_id="GNDM-Athletic-Stairs-G1-v1",
        env_cfg=gndm_athletic_stairs_env_cfg(play=False),
        play_env_cfg=gndm_athletic_stairs_env_cfg(play=True),
        rl_cfg=athletic_stairs_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_stairs_v2_env_cfg

    athletic_stairs_v2_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_athletic_stairs")
    athletic_stairs_v2_rl_cfg.algorithm.entropy_coef = 0.003
    athletic_stairs_v2_rl_cfg.algorithm.learning_rate = 3e-4
    athletic_stairs_v2_rl_cfg.save_interval = 200
    athletic_stairs_v2_rl_cfg.max_iterations = 2_000
    register_mjlab_task(
        task_id="GNDM-Athletic-Stairs-G1-v2",
        env_cfg=gndm_athletic_stairs_v2_env_cfg(play=False),
        play_env_cfg=gndm_athletic_stairs_v2_env_cfg(play=True),
        rl_cfg=athletic_stairs_v2_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_posture_env_cfg

    athletic_posture_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_athletic_stairs")
    athletic_posture_rl_cfg.algorithm.entropy_coef = 0.003
    athletic_posture_rl_cfg.algorithm.learning_rate = 3e-4
    athletic_posture_rl_cfg.save_interval = 200
    athletic_posture_rl_cfg.max_iterations = 2_000
    register_mjlab_task(
        task_id="GNDM-Athletic-Posture-G1-v3",
        env_cfg=gndm_athletic_posture_env_cfg(play=False),
        play_env_cfg=gndm_athletic_posture_env_cfg(play=True),
        rl_cfg=athletic_posture_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )

    from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_rifle_col_env_cfg

    athletic_rc_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_athletic_stairs")
    athletic_rc_rl_cfg.algorithm.entropy_coef = 0.003
    athletic_rc_rl_cfg.algorithm.learning_rate = 3e-4
    athletic_rc_rl_cfg.save_interval = 200
    athletic_rc_rl_cfg.max_iterations = 1_500
    register_mjlab_task(
        task_id="GNDM-Athletic-RifleCol-G1-v4",
        env_cfg=gndm_athletic_rifle_col_env_cfg(play=False),
        play_env_cfg=gndm_athletic_rifle_col_env_cfg(play=True),
        rl_cfg=athletic_rc_rl_cfg,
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
    # GET-UP fall-recovery skill (29-DOF, same actuators as GENERAL/KICK; trained from scratch, no assist forces)
    from gndm_train.tasks.g1_getup_env_cfg import gndm_getup_env_cfg

    getup_rl_cfg = gndm_paintball_ppo_runner_cfg("gndm_g1_getup")
    getup_rl_cfg.algorithm.entropy_coef = 0.005
    getup_rl_cfg.algorithm.learning_rate = 5.0e-4
    getup_rl_cfg.save_interval = 200
    getup_rl_cfg.max_iterations = 4_000
    register_mjlab_task(
        task_id="GNDM-GetUp-G1-v0",
        env_cfg=gndm_getup_env_cfg(play=False),
        play_env_cfg=gndm_getup_env_cfg(play=True),
        rl_cfg=getup_rl_cfg,
        runner_cls=VelocityOnPolicyRunner,
    )
    # Robustness + skills queue (training cases 1-15): COMBAT v5/v6, GENERAL v5, GetUp v1, PalmPush v0, Kick v2
    from gndm_train.tasks.g1_robust_env_cfg import register_robust_tasks

    register_robust_tasks(register_mjlab_task, gndm_paintball_ppo_runner_cfg, VelocityOnPolicyRunner)
    # General motion tracker over the whole AMASS -> G1 motion library (datasets/motion_lib)
    from gndm_train.tasks.g1_motion_library_cfg import register_motion_library_tasks

    register_motion_library_tasks(register_mjlab_task)
    # Stage-2 1-Hand Glock 17 Parkour motion tracker (MimicNow Thompson + pistol mass DR)
    from gndm_train.tasks.g1_parkour_1h_cfg import register_parkour_1h_tasks

    register_parkour_1h_tasks(register_mjlab_task)
    # Part-2 Perceptive Terrain Parkour (Elevated Gap Jumps + Box Climbs + High Hurdles)
    from gndm_train.tasks.g1_parkour_terrain_cfg import register_parkour_terrain_tasks

    register_parkour_terrain_tasks(register_mjlab_task)

    from gndm_train.tasks.g1_frontflip_cfg import register_frontflip_tasks

    register_frontflip_tasks(register_mjlab_task)

    from gndm_train.tasks.g1_fast_dodge_cfg import register_fast_dodge_tasks

    register_fast_dodge_tasks(register_mjlab_task)
    _TASKS_REGISTERED = True
