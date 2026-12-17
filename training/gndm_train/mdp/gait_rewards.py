"""COMBAT v3 rewards: periodic gait schedule, tactical-walk smoothness, terrain-adaptive firing-stance precision.

All terms read the `gait` command (`GaitClockCommand`) and/or the twist command.
  * gait_contact_schedule       +  per-foot stance/swing agreement with the phase clock (moving envs)
  * tactical_walk_smoothness    -  pelvis vertical speed + roll/pitch rate while walking in the TACTICAL gait
  * aim_platform_precision      +  still-aiming envs: low pelvis angular + linear velocity (tight groups)
  * aim_support_centering       +  still-aiming envs: pelvis over the feet midpoint (on stairs the feet end up
                                   staggered on different treads; on slopes the torso has to stay plumb)
  * aim_stance_width            +  still-aiming envs: lateral foot spacing near a braced shooting width
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .gait_command import GAIT_TACTICAL, GaitClockCommand
from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def _still(env: ManagerBasedRlEnv, twist_command_name: str = "twist", deadband: float = 0.05) -> torch.Tensor:
    cmd = env.command_manager.get_command(twist_command_name)
    return (torch.norm(cmd[:, :2], dim=1) < deadband) & (torch.abs(cmd[:, 2]) < deadband)


def _still_on_feet(env: ManagerBasedRlEnv, twist_command_name: str = "twist") -> torch.Tensor:
    still = _still(env, twist_command_name)
    term = env.command_manager.get_term("rifle_aim")
    if isinstance(term, RifleAimStanceCommand):
        still = still & (~term.is_kneel)
    return still


def _foot_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor | None:
    if sensor_name not in env.scene.sensors:
        return None
    found = env.scene[sensor_name].data.found
    if found is None:
        return None
    return (found.reshape(env.num_envs, -1)[:, :2] > 0).float()


def gait_contact_schedule(
    env: ManagerBasedRlEnv, command_name: str = "gait", sensor_name: str = "feet_ground_contact"
) -> torch.Tensor:
    """Fraction of feet whose contact state matches the clock (left foot phase phi, right phi + 0.5), in [-1, 1]."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    c = _foot_contacts(env, sensor_name)
    if c is None:
        return torch.zeros(env.num_envs, device=env.device)
    ph = torch.stack([term.phase, torch.remainder(term.phase + 0.5, 1.0)], dim=1)
    want_stance = (ph < term.duty.unsqueeze(1)).float()
    match = 1.0 - torch.abs(want_stance - c)  # 1 match, 0 mismatch
    return term.moving().float() * (2.0 * match.mean(dim=1) - 1.0)


def tactical_walk_smoothness(env: ManagerBasedRlEnv, command_name: str = "gait") -> torch.Tensor:
    """Penalty (negative weight): pelvis vertical speed^2 + roll/pitch rate^2 in the moving TACTICAL gait."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    robot = env.scene["robot"]
    vz = robot.data.root_link_lin_vel_w[:, 2]
    w = robot.data.root_link_ang_vel_b[:, :2]
    act = ((term.gait == GAIT_TACTICAL) & term.moving()).float()
    return act * (vz.square() + 0.25 * w.square().sum(dim=1))


def aim_platform_precision(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", std: float = 0.25
) -> torch.Tensor:
    """Still-aiming envs: exp(-(|w_pelvis|^2 + 4 |v_pelvis|^2) / std^2). The rifle is carried by the torso, so a quiet
    pelvis is what makes shots group tightly (recoil events keep perturbing it)."""
    robot = env.scene["robot"]
    w = robot.data.root_link_ang_vel_b
    v = robot.data.root_link_lin_vel_b
    e = w.square().sum(dim=1) + 4.0 * v.square().sum(dim=1)
    return _still(env, twist_command_name).float() * torch.exp(-e / (std * std))


def aim_support_centering(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", std: float = 0.06
) -> torch.Tensor:
    """Still-aiming envs: pelvis (xy) over the midpoint of the two feet. On stairs / slopes the feet sit at different
    heights, so the policy has to stagger them and lean the torso to keep the centre of mass over the support."""
    robot = env.scene["robot"]
    fids, _ = robot.find_bodies(_FEET, preserve_order=True)
    fp = robot.data.body_link_pos_w[:, fids, :2]
    mid = fp.mean(dim=1)
    d2 = (robot.data.root_link_pos_w[:, :2] - mid).square().sum(dim=1)
    return _still_on_feet(env, twist_command_name).float() * torch.exp(-d2 / (std * std))


def aim_stance_width(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", target: float = 0.26, std: float = 0.06
) -> torch.Tensor:
    """Still-aiming envs: lateral (body-frame y) foot spacing near a braced shooting width (~shoulder width)."""
    robot = env.scene["robot"]
    fids, _ = robot.find_bodies(_FEET, preserve_order=True)
    fp = robot.data.body_link_pos_w[:, fids, :2]
    d = fp[:, 0] - fp[:, 1]
    # project onto the pelvis lateral axis (yaw-only)
    q = robot.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    lat = -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
    return _still_on_feet(env, twist_command_name).float() * torch.exp(-((lat.abs() - target) ** 2) / (std * std))


def waist_yaw_while_moving(env: ManagerBasedRlEnv, twist_command_name: str = "twist") -> torch.Tensor:
    """Penalty (negative weight): waist-yaw angle^2 while moving. A 29-DOF policy can 'track' a torso yaw-rate command
    by twisting the waist while the legs (pelvis) walk off course; deployment steers by the pelvis heading."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(["waist_yaw_joint"])
    q = robot.data.joint_pos[:, jids[0]] - robot.data.default_joint_pos[:, jids[0]]
    cmd = env.command_manager.get_command(twist_command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) > 0.15) | (torch.abs(cmd[:, 2]) > 0.2)
    return moving.float() * q.square()


_ARM_JOINTS = [
    f"{s}_{j}_joint" for s in ("left", "right")
    for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]


def arm_swing_band(env: ManagerBasedRlEnv, band: float = 0.40) -> torch.Tensor:
    """Penalty (negative weight): arm joints beyond +-`band` rad of the ready pose, squared. Arms stay free to counter-
    swing and catch balance inside the band (not tucked, still manipulation-ready); flailing / outstretched arms cost."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(_ARM_JOINTS, preserve_order=True)
    dq = (robot.data.joint_pos[:, jids] - robot.data.default_joint_pos[:, jids]).abs()
    return torch.clamp(dq - band, min=0.0).square().sum(dim=1)


def leg_frontal_posture(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalty (negative weight): hip roll^2 + hip yaw^2 (knock-knees / splayed, twisting legs). Real humanoid gaits keep
    the legs in the sagittal plane and steer with small hip-yaw steps."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(
        ["left_hip_roll_joint", "right_hip_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint"], preserve_order=True
    )
    d = robot.data.joint_pos[:, jids] - robot.data.default_joint_pos[:, jids]
    return d.square().sum(dim=1)


def rifle_world_contact(env: ManagerBasedRlEnv, sensor_name: str = "rifle_world_contact") -> torch.Tensor:
    """Penalty (negative weight): 1 while the rifle collision proxies touch the world (muzzle in a wall / door frame,
    slung stock scraping a rail)."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene[sensor_name].data.found
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (found.reshape(env.num_envs, -1) > 0).any(dim=1).float()
