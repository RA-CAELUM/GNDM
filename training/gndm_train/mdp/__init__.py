"""Custom MDP terms for GNDM Unitree G1 paintball loco-manipulation."""

from .rifle_aim_command import (
    RifleAimStanceCommand,
    RifleAimStanceCommandCfg,
)
from .tactical_events import (
    apply_rifle_recoil_impulse,
    apply_upper_body_aim_targets,
    randomize_rifle_payload_mass,
    reset_some_envs_to_kneel,
)
from .tactical_observations import (
    aim_pitch_yaw_command,
    cover_lean_command,
    jump_command,
    stance_height_command,
    upper_body_target_rel,
)
from .tactical_rewards import (
    action_rate_l2_jump_masked,
    jump_barrier_clearance,
    kneel_ground_contact,
    rifle_barrel_stability,
    track_cover_lean,
    track_kneel_pose,
    track_stance_height,
    track_upper_body_rifle_pose,
    track_yaw_velocity,
    yaw_rate_error_l2,
)

__all__ = [
    "RifleAimStanceCommand",
    "RifleAimStanceCommandCfg",
    "apply_rifle_recoil_impulse",
    "apply_upper_body_aim_targets",
    "randomize_rifle_payload_mass",
    "reset_some_envs_to_kneel",
    "aim_pitch_yaw_command",
    "cover_lean_command",
    "jump_command",
    "stance_height_command",
    "upper_body_target_rel",
    "action_rate_l2_jump_masked",
    "jump_barrier_clearance",
    "kneel_ground_contact",
    "rifle_barrel_stability",
    "track_cover_lean",
    "track_kneel_pose",
    "track_stance_height",
    "track_upper_body_rifle_pose",
    "track_yaw_velocity",
    "yaw_rate_error_l2",
]
