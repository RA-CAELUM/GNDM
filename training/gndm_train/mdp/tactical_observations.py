"""Custom tactical observation terms for GNDM unified G1 training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def stance_height_command(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Target pelvis height above local terrain `(num_envs, 1)`."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    return cmd[:, 0:1]


def aim_pitch_yaw_command(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Commanded `[aim_pitch, aim_yaw, rifle_hold]` `(num_envs, 3)`."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    return cmd[:, 1:4]


def upper_body_target_rel(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Commanded 17-DOF upper-body joint targets relative to robot default pose `(num_envs, 17)`.

    Exposing this to a decoupled 12-DOF lower-body policy lets G1's legs anticipate
    upcoming upper-body COM shifts during rapid aiming and weapon transitions.
    """
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."
    return term.upper_target_17 - term.default_upper_17.unsqueeze(0)


def cover_lean_command(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Commanded lateral cover lean/peek `[-1, +1]` (`+1` = LEFT, `-1` = RIGHT) `(num_envs, 1)`."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."
    return term.lean_cmd


def jump_command(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Commanded barrier jump pulse `{0.0, 1.0}` `(num_envs, 1)`."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."
    return term.jump_cmd
