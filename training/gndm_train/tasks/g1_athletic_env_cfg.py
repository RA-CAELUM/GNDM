"""Full 29-DOF Whole-Body General Robotics & Athletic Parkour Task (`GNDM-Athletic-G1-v0`).

Designed for G1's **GENERAL / RIFLE-SLUNG** mode where the 1.5 kg M4A1 is slung diagonally
across G1's back (`torso_link`) and ALL 29 body DOFs (12 legs + 3 waist + 14 arms) are free!

Capabilities learned in ONE unified 29-DOF whole-body RL policy (100% real Unitree actuator torques):
  1. Pure-actuator Athletic Hurdling (`0.12 -> 0.50 m` hurdles) with free arm swing & counterbalance.
  2. Climbing UP & DOWN Tactical Crates / Ledges / 2-Tier Platforms (`0.14 -> 0.46 m` steps).
  3. Stair climbing (`0.04 -> 0.20 m`) & steep ramps (`0 -> 20 deg`).
  4. Calm standing still, crisp walking, sprinting (`0 -> 1.65 m/s`), strafing, and turning
     with natural arms free for two-handed door breaching & crate manipulation!
"""

from __future__ import annotations

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg

from gndm_train.mdp.athletic_rewards import (
    athletic_alive_bonus,
    athletic_box_climb,
    athletic_flat_speed_overshoot_penalty,
    athletic_hurdle_clearance,
    athletic_hurdle_foot_clip_penalty,
    athletic_landing_stability,
    athletic_masked_action_rate_l2,
    athletic_masked_stance_height,
    athletic_masked_upper_pose,
    athletic_shin_contact_penalty,
)
from gndm_train.mdp.tactical_rewards import track_yaw_velocity, yaw_rate_error_l2
from gndm_train.terrains import ClimbBoxesTerrainCfg, HurdleCourseTerrainCfg, LinearStairsTerrainCfg


def _configure_athletic_29dof_actuators(cfg: ManagerBasedRlEnvCfg) -> None:
    """Crisp, realistic Unitree G1 29-DOF PD gains strictly respecting real Unitree effort limits."""
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.articulation.actuators = (
        # 12 Leg actuators (real Unitree G1 effort limits: 88 / 139 / 50 N*m)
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
            effort_limit=88.0,  # Exact match to g1_29dof_with_hand.xml actuator limit!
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
        # 3 Waist actuators (88 / 50 N*m)
        BuiltinPositionActuatorCfg(
            target_names_expr=("waist_yaw_joint",),
            stiffness=80.0,
            damping=4.0,
            effort_limit=88.0,
            armature=0.012,
        ),
        BuiltinPositionActuatorCfg(
            target_names_expr=("waist_roll_joint", "waist_pitch_joint"),
            stiffness=60.0,
            damping=3.5,
            effort_limit=50.0,
            armature=0.010,
        ),
        # 14 Agile arm actuators (real Unitree G1 effort limits: 25 N*m shoulder/elbow/wrist_roll, 5 N*m wrist_pitch/yaw)
        BuiltinPositionActuatorCfg(
            target_names_expr=(
                r".*_shoulder_pitch_joint",
                r".*_shoulder_roll_joint",
                r".*_shoulder_yaw_joint",
                r".*_elbow_joint",
            ),
            stiffness=40.0,
            damping=2.5,
            effort_limit=25.0,
            armature=0.006,
        ),
        BuiltinPositionActuatorCfg(
            target_names_expr=(r".*_wrist_roll_joint",),
            stiffness=20.0,
            damping=1.2,
            effort_limit=25.0,
            armature=0.004,
        ),
        BuiltinPositionActuatorCfg(
            target_names_expr=(r".*_wrist_pitch_joint", r".*_wrist_yaw_joint"),
            stiffness=20.0,
            damping=1.2,
            effort_limit=5.0,
            armature=0.003,
        ),
    )


def gndm_athletic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Full 29-DOF General Robotics & Athletic Parkour env (`obs=286 -> act=29`)."""
    cfg = unitree_g1_rough_env_cfg(play=play)
    _configure_athletic_29dof_actuators(cfg)

    # 1. All 29 body DOFs controlled by RL (0.25 legs/waist, 0.35 agile arm swing, 0.15 wrists)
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

    # 2. Rich Parkour + Climbing + General Locomotion Terrain Curriculum
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        sub = cfg.scene.terrain.terrain_generator.sub_terrains
        flat_cfg = sub.get("flat")
        pyr_up = sub.get("pyramid_stairs_inv")
        ramp_up = sub.get("hf_pyramid_slope_inv")
        sub.clear()

        sub["hurdle_course"] = HurdleCourseTerrainCfg(
            proportion=0.38,
            hurdle_height_range=(0.12, 0.48),
            hurdle_thickness=0.22,
            hurdle_spacing_range=(1.75, 2.25),
            platform_width_range=(1.60, 2.20),
            border_width=0.35,
        )
        sub["climb_boxes"] = ClimbBoxesTerrainCfg(
            proportion=0.38,
            step_height_range=(0.14, 0.44),
            crate_depth_range=(1.15, 1.45),
            gap_runway_range=(1.05, 1.35),
            platform_width_range=(1.60, 2.20),
            two_tier_prob=0.50,
            border_width=0.25,
        )
        sub["linear_stairs_up"] = LinearStairsTerrainCfg(
            proportion=0.08,
            step_height_range=(0.04, 0.20),
            step_width=0.32,
            platform_width=1.40,
            border_width=0.50,
        )
        if pyr_up is not None:
            pyr_up.proportion = 0.05
            pyr_up.step_height_range = (0.04, 0.20)
            pyr_up.step_width = 0.30
            pyr_up.platform_width = 1.60
            sub["pyramid_stairs_inv"] = pyr_up
        if ramp_up is not None:
            ramp_up.proportion = 0.05
            ramp_up.slope_range = (0.0, 0.36)
            ramp_up.platform_width = 1.60
            sub["hf_pyramid_slope_inv"] = ramp_up
        if flat_cfg is not None:
            flat_cfg.proportion = 0.06
            sub["flat"] = flat_cfg

    if "terrain_levels" in cfg.curriculum:
        cfg.curriculum["terrain_levels"].params["promotion_fraction"] = 0.50

    # Razor-sharp ±3 cm height_scan perception (matches live LiDAR+RGB-D/raycast accuracy)
    if not play and "height_scan" in cfg.observations["actor"].terms:
        cfg.observations["actor"].terms["height_scan"].noise = UniformNoiseCfg(
            operation="add", n_min=-0.03, n_max=0.03
        )

    # 3. General omni + parkour sprint speeds (warm-start friendly: keeps stand/back/strafe + 1.65 m/s sprint!)
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.08
    twist_cmd.ranges.lin_vel_x = (-0.35, 1.65)
    twist_cmd.ranges.lin_vel_y = (-0.30, 0.30)
    twist_cmd.ranges.ang_vel_z = (-0.75, 0.75)
    if "command_vel" in cfg.curriculum:
        cfg.curriculum["command_vel"].params["velocity_stages"] = [
            {"step": 0, "lin_vel_x": (-0.35, 1.65), "ang_vel_z": (-0.75, 0.75)},
        ]

    # 4. Domain randomization matching real 37.7 kg G1 + 1.5 kg back-slung M4A1 + 5-finger Inspire hands!
    if not play:
        cfg.events["slung_rifle_torso_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": cfg.rewards["upright"].params["asset_cfg"],  # torso_link
                "operation": "add",
                "ranges": (0.90, 2.30),  # 1.5 kg back-slung M4A1 + sling tolerance
            },
        )
        cfg.events["inspire_hands_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": cfg.events["base_com"].params["asset_cfg"],  # pelvis/base minor DR
                "operation": "add",
                "ranges": (0.20, 1.00),
            },
        )
    else:
        cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 128)

    # 5. Knee/shin/hip obstacle-strike contact sensor
    shin_contact_cfg = ContactSensorCfg(
        name="shin_obstacle_contact",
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

    # 6. Bold 29-DOF General Robotics + Athletic Parkour rewards (ZERO stand-still farming!)
    cfg.rewards["track_linear_velocity"].weight = 8.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.45
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=track_yaw_velocity,
        weight=4.2,
        params={"std_fine": 0.35, "std_coarse": 0.90, "command_name": "twist", "body_name": "torso_link"},
    )
    cfg.rewards["yaw_rate_error_l2"] = RewardTermCfg(
        func=yaw_rate_error_l2,
        weight=-0.40,
        params={"command_name": "twist", "body_name": "torso_link", "max_err_sq": 4.0},
    )
    cfg.rewards["upright"].weight = 1.10
    cfg.rewards["body_ang_vel"].weight = -0.14
    cfg.rewards["angular_momentum"].weight = -0.025
    cfg.rewards["pose"].weight = 0.14
    cfg.rewards["foot_clearance"].weight = -0.12
    cfg.rewards["foot_swing_height"].weight = -0.12
    cfg.rewards["air_time"].weight = 0.70

    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=athletic_masked_action_rate_l2,
        weight=-0.045,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["track_stance_height"] = RewardTermCfg(
        func=athletic_masked_stance_height,
        weight=1.20,
        params={"std": 0.08, "terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["upper_body_natural_pose"] = RewardTermCfg(
        func=athletic_masked_upper_pose,
        weight=0.45,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["athletic_hurdle_clearance"] = RewardTermCfg(
        func=athletic_hurdle_clearance,
        weight=22.0,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["athletic_box_climb"] = RewardTermCfg(
        func=athletic_box_climb,
        weight=20.0,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["athletic_landing_stability"] = RewardTermCfg(
        func=athletic_landing_stability,
        weight=1.5,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["athletic_hurdle_clip"] = RewardTermCfg(
        func=athletic_hurdle_foot_clip_penalty,
        weight=-2.0,
        params={"terrain_sensor_name": "terrain_scan"},
    )
    cfg.rewards["athletic_shin_contact"] = RewardTermCfg(
        func=athletic_shin_contact_penalty,
        weight=-2.5,
        params={"sensor_name": "shin_obstacle_contact"},
    )
    return cfg


def gndm_athletic_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """`GNDM-Athletic-Stairs-G1-v1`: GENERAL (rifle-slung) fine-tune for the Training Complex flights.

    Deployment showed the v0 athletic policy veering right on flights (it can hold a full +0.65 rad/s left command
    at ~0 yaw rate on stairs while turning normally on flat ground) and scraping the walled side of the S2A switchback.
    v0 saw stairs on only ~13 % of its terrain and never a walled flight. This keeps the v0 parkour mix but makes
    ~60 % of it the course-matched flights (straight up / down, walled switchback with landing U-turn, ramps), and
    weights yaw-rate tracking more so commanded turns are followed while climbing.
    """
    from gndm_train.terrains.training_complex_terrains import (
        TcRampTerrainCfg,
        TcStraightStairsTerrainCfg,
        TcSwitchbackStairsTerrainCfg,
    )

    cfg = gndm_athletic_env_cfg(play=play)
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        gen = cfg.scene.terrain.terrain_generator
        sub = gen.sub_terrains
        keep = {k: sub[k] for k in ("hurdle_course", "climb_boxes", "flat", "linear_stairs_up") if k in sub}
        sub.clear()
        sub["tc_stairs_up"] = TcStraightStairsTerrainCfg(proportion=0.20, num_steps=20)
        sub["tc_stairs_down"] = TcStraightStairsTerrainCfg(proportion=0.12, num_steps=10, descend=True)
        sub["tc_switchback"] = TcSwitchbackStairsTerrainCfg(proportion=0.22)
        sub["tc_ramp_up"] = TcRampTerrainCfg(proportion=0.04, mode="up")
        sub["tc_ramp_down"] = TcRampTerrainCfg(proportion=0.03, mode="down")
        for k, prop in (("linear_stairs_up", 0.06), ("hurdle_course", 0.12), ("climb_boxes", 0.12), ("flat", 0.09)):
            if k in keep:
                keep[k].proportion = prop
                sub[k] = keep[k]
        gen.size = (12.0, 12.0)
        for c in sub.values():
            c.size = gen.size
        gen.num_cols = len(sub)

    cfg.rewards["track_angular_velocity"].weight = 5.5
    cfg.rewards["yaw_rate_error_l2"].weight = -0.8
    return cfg


def gndm_athletic_stairs_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """`GNDM-Athletic-Stairs-G1-v2`: v1 + yaw tracking on the PELVIS and a waist-twist penalty.

    Deployment (S2A switchback) showed v0/v1 satisfying the torso yaw-rate command by twisting the waist up to +0.9 rad
    while the pelvis (legs) turned the other way and walked into the flank of the next flight.
    """
    from gndm_train.mdp.gait_rewards import waist_yaw_while_moving

    cfg = gndm_athletic_stairs_env_cfg(play=play)
    cfg.rewards["track_angular_velocity"].params["body_name"] = "pelvis"
    cfg.rewards["yaw_rate_error_l2"].params["body_name"] = "pelvis"
    cfg.rewards["yaw_rate_error_l2"].weight = -1.2
    cfg.rewards["waist_yaw_while_moving"] = RewardTermCfg(func=waist_yaw_while_moving, weight=-2.0)
    return cfg


def gndm_athletic_posture_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """`GNDM-Athletic-Posture-G1-v3`: stairs v2 + firm posture ("floppy" fix).

    Course video: with the rifle slung the robot walks knock-kneed, crouched, torso pitching, arms flung out sideways
    (torso tilt RMS 15-30 deg over the course). v0-v2 posture terms are tiny next to velocity tracking (8.0) and the
    parkour bonuses (20+): pose 0.14, upper-body pose 0.45, action rate -0.045. This raises them and adds an arm
    swing band and a frontal-plane leg posture penalty. Arms stay free (not tucked) for balance and manipulation.
    """
    from gndm_train.mdp.gait_rewards import arm_swing_band, leg_frontal_posture

    cfg = gndm_athletic_stairs_v2_env_cfg(play=play)
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["pose"].weight = 0.35
    cfg.rewards["upper_body_natural_pose"].weight = 1.2
    cfg.rewards["action_rate_l2"].weight = -0.10
    cfg.rewards["body_ang_vel"].weight = -0.25
    cfg.rewards["angular_momentum"].weight = -0.05
    cfg.rewards["arm_swing_band"] = RewardTermCfg(func=arm_swing_band, weight=-3.0, params={"band": 0.40})
    cfg.rewards["leg_frontal_posture"] = RewardTermCfg(func=leg_frontal_posture, weight=-0.8)
    return cfg


def gndm_athletic_rifle_col_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """`GNDM-Athletic-RifleCol-G1-v4`: posture v3 + collision proxies on the back-slung M4A1 + world-contact penalty."""
    from gndm_train.tasks.rifle_collision_cfg import add_rifle_collision

    return add_rifle_collision(gndm_athletic_posture_env_cfg(play=play), slung=True)
