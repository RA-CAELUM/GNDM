"""Reward terms for the GET-UP (fall recovery) skill (`GNDM-GetUp-G1-v0`).

The robot starts lying in a random fallen pose (back / front / side) and must stand up using only its own joint
torques and ground contact. No assist forces in training or deployment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.contact_sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")

STAND_PELVIS_Z = 0.74


def _upright(asset: Entity) -> torch.Tensor:
    """1 when the base z-axis points up, 0 when upside down."""
    return torch.clamp(0.5 * (1.0 - asset.data.projected_gravity_b[:, 2]), 0.0, 1.0)


def _is_standing(asset: Entity, min_z: float = 0.66, min_up: float = 0.93) -> torch.Tensor:
    return (asset.data.root_link_pos_w[:, 2] > min_z) & (_upright(asset) > min_up)


def getup_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Dense progress: pelvis height relative to the standing height (0..1)."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.clamp(asset.data.root_link_pos_w[:, 2] / STAND_PELVIS_Z, 0.0, 1.0)


def getup_head_height(
    env: ManagerBasedRlEnv, body_name: str = "torso_link", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Dense progress on the torso (upper body) height: rewards sitting / kneeling up before standing."""
    asset: Entity = env.scene[asset_cfg.name]
    ids, _ = asset.find_bodies([body_name])
    z = asset.data.body_link_pos_w[:, ids[0], 2]
    return torch.clamp(z / 1.05, 0.0, 1.0)


def getup_upright(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return _upright(asset) ** 2


def getup_stand_still(
    env: ManagerBasedRlEnv, sensor_name: str = "feet_ground_contact", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Bonus once standing: both feet down, low base velocity, near the default pose."""
    asset: Entity = env.scene[asset_cfg.name]
    standing = _is_standing(asset).float()
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    feet = (found > 0).float().mean(dim=-1) if found is not None else torch.ones_like(standing)
    v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    w = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
    dq = asset.data.joint_pos - asset.data.default_joint_pos
    pose = torch.exp(-torch.sum(torch.square(dq), dim=1) / 2.0)
    return standing * (0.4 + 0.3 * feet + 0.15 * torch.exp(-(v * v + w * w) / 0.1) + 0.15 * pose)


def getup_joint_vel_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.clamp(torch.sum(torch.square(asset.data.joint_vel), dim=1), max=400.0)


def getup_violent_base(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Penalise flinging the body (base speed above 2 m/s / spin above 4 rad/s): safe, controlled recovery."""
    asset: Entity = env.scene[asset_cfg.name]
    v = torch.norm(asset.data.root_link_lin_vel_w, dim=1)
    w = torch.norm(asset.data.root_link_ang_vel_w, dim=1)
    return torch.relu(v - 2.0) + 0.5 * torch.relu(w - 4.0)
