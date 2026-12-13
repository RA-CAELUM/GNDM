"""Custom tactical rewards: terrain-relative stance height, rifle pose tracking, barrel stability."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.raycast_sensor import RayCastSensor

from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_stance_height(
    env: ManagerBasedRlEnv,
    std: float = 0.08,
    command_name: str = "rifle_aim",
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward tracking commanded pelvis height above local terrain (works on flat, ramps, & stairs)."""
    robot: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    target_h = cmd[:, 0]

    pelvis_z = robot.data.root_link_pos_w[:, 2]
    # Use the center downward ray of `terrain_scan` (attached to pelvis) for exact local ground Z
    if terrain_sensor_name in env.scene.sensors:
        sensor = env.scene[terrain_sensor_name]
        assert isinstance(sensor, RayCastSensor)
        hits_z = sensor.data.hit_pos_w[:, :, 2]  # (num_envs, num_rays)
        center_idx = hits_z.shape[1] // 2
        ground_z = hits_z[:, center_idx]
    else:
        ground_z = torch.zeros_like(pelvis_z)

    rel_h = pelvis_z - ground_z
    err_sq = torch.square(rel_h - target_h)
    return torch.exp(-err_sq / (std * std))


def track_upper_body_rifle_pose(
    env: ManagerBasedRlEnv,
    std: float = 0.25,
    command_name: str = "rifle_aim",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward tracking the 17-DOF commanded C-clamp rifle aiming pose (for full 29-DOF RL)."""
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."

    q_upper = robot.data.joint_pos[:, term.upper_joint_ids]
    err_sq = torch.mean(torch.square(q_upper - term.upper_target_17), dim=1)
    return torch.exp(-err_sq / (std * std))


def track_yaw_velocity(
    env: ManagerBasedRlEnv,
    std_fine: float = 0.35,
    std_coarse: float = 0.90,
    command_name: str = "twist",
    body_name: str = "torso_link",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dual-scale pure yaw-rate tracking on torso + pelvis (immune to hip-block jitter).

    G1's 3.8 kg pelvis experiences high-frequency yaw oscillation during stair stepping while
    the 19.2 kg torso carries the true heading rate (and rifle sightline). Blending a dual-scale
    torso yaw kernel (70%) with a broad pelvis yaw kernel (30%) gives strong, non-saturating
    closed-loop yaw-rate gradients so the policy walks dead-straight and turns crisply under
    asymmetric rifle mass and stair impacts.
    """
    robot: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    cmd_wz = command[:, 2]

    pelvis_wz = robot.data.root_link_ang_vel_b[:, 2]
    err_pelvis_sq = torch.square(cmd_wz - pelvis_wz)
    r_pelvis = torch.exp(-err_pelvis_sq / (std_coarse * std_coarse))

    body_ids, _ = robot.find_bodies([body_name])
    if body_ids:
        torso_wz = robot.data.body_link_ang_vel_w[:, body_ids[0], 2]
        err_torso_sq = torch.square(cmd_wz - torso_wz)
        r_torso = 0.5 * torch.exp(-err_torso_sq / (std_fine * std_fine)) + 0.5 * torch.exp(
            -err_torso_sq / (std_coarse * std_coarse)
        )
        return 0.70 * r_torso + 0.30 * r_pelvis
    return 0.5 * torch.exp(-err_pelvis_sq / (std_fine * std_fine)) + 0.5 * r_pelvis


def yaw_rate_error_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    body_name: str = "torso_link",
    max_err_sq: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Direct clamped L2 yaw-rate error penalty (non-saturating gradient for large yaw drift)."""
    robot: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    body_ids, _ = robot.find_bodies([body_name])
    actual_wz = (
        robot.data.body_link_ang_vel_w[:, body_ids[0], 2]
        if body_ids
        else robot.data.root_link_ang_vel_b[:, 2]
    )
    return torch.clamp(torch.square(command[:, 2] - actual_wz), max=max_err_sq)


def rifle_barrel_stability(
    env: ManagerBasedRlEnv,
    body_name: str = "torso_link",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize excessive torso roll & erratic pitch angular velocity while aiming/climbing."""
    robot: Entity = env.scene[asset_cfg.name]
    body_ids, _ = robot.find_bodies([body_name])
    if body_ids:
        ang_vel = robot.data.body_link_ang_vel_w[:, body_ids[0], :]
    else:
        ang_vel = robot.data.root_link_ang_vel_b
    # Penalize roll & pitch jitter (keep sight picture steady during stair climb!)
    return torch.sum(torch.square(ang_vel[:, :2]), dim=1)
