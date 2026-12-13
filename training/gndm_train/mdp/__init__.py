"""Custom MDP terms for GNDM Unitree G1 paintball loco-manipulation."""

from .rifle_aim_command import (
    RifleAimStanceCommand,
    RifleAimStanceCommandCfg,
)
from .tactical_events import (
    apply_rifle_recoil_impulse,
    apply_upper_body_aim_targets,
    randomize_rifle_payload_mass,
)
from .tactical_observations import (
    aim_pitch_yaw_command,
    stance_height_command,
    upper_body_target_rel,
)
from .tactical_rewards import (
    rifle_barrel_stability,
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
    "aim_pitch_yaw_command",
    "stance_height_command",
    "upper_body_target_rel",
    "rifle_barrel_stability",
    "track_stance_height",
    "track_upper_body_rifle_pose",
    "track_yaw_velocity",
    "yaw_rate_error_l2",
]
