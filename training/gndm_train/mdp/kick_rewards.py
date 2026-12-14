"""Rewards for the General Soldier physical foot-kick breaching skill (`GNDM-Soldier-Kick-G1-v0`).

All terms only shape the policy's actuator position targets: there are NO external
forces (`qfrc_applied` / `xfrc_applied`) anywhere in training or deployment.

Kick window phases (normalized `kick_phase` in [0, 1]):
  0.00 - 0.35  chamber: shift weight onto the left (support) foot and lift the right knee
  0.30 - 0.70  strike : drive the right-foot toe fast through the world-fixed target point
  0.70 - 1.00  retract: bring the right foot back down under the hips
  outside      stand  : calm two-foot stance, hold position and heading
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor.contact_sensor import ContactSensor

from gndm_train.mdp.kick_command import KickBreachCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _kick(env: ManagerBasedRlEnv, command_name: str) -> KickBreachCommand:
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, KickBreachCommand)
    return term


def _window(term: KickBreachCommand, lo: float, hi: float) -> torch.Tensor:
    ph = term.phase
    return ((term.active > 0.5) & (ph >= lo) & (ph <= hi)).float()


def kick_toe_reach(env: ManagerBasedRlEnv, command_name: str, std: float, phase_lo: float, phase_hi: float) -> torch.Tensor:
    """exp(-d^2/std^2) between the right toe and the world-fixed kick target during the strike phase."""
    term = _kick(env, command_name)
    d2 = torch.sum(torch.square(term.toe_pos_w() - term.target_w), dim=1)
    return _window(term, phase_lo, phase_hi) * torch.exp(-d2 / (std * std))


def kick_strike_speed(env: ManagerBasedRlEnv, command_name: str, max_speed: float = 3.0) -> torch.Tensor:
    """Reward toe velocity toward the target (snappy impulse) while the toe is near the target line."""
    term = _kick(env, command_name)
    rel = term.target_w - term.toe_pos_w()
    dist = torch.linalg.norm(rel, dim=1, keepdim=True).clamp_min(1e-4)
    v_toward = torch.sum(term.toe_vel_w() * (rel / dist), dim=1)
    near = torch.exp(-torch.square(dist.squeeze(1)) / (0.30 * 0.30))
    return _window(term, 0.25, 0.62) * torch.clamp(v_toward, 0.0, max_speed) * near


def kick_chamber_lift(
    env: ManagerBasedRlEnv,
    command_name: str,
    lift_target: float = 0.25,
    phase_lo: float = 0.05,
    phase_hi: float = 0.80,
) -> torch.Tensor:
    """Reward lifting the kicking toe off the floor (knee chamber + strike height) inside the kick window."""
    term = _kick(env, command_name)
    toe_z = term.toe_pos_w()[:, 2]
    return _window(term, phase_lo, phase_hi) * torch.clamp((toe_z - 0.04) / lift_target, 0.0, 1.0)


def kick_single_support(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
    """Reward true single-leg support (left foot down, right foot airborne) during chamber + strike."""
    term = _kick(env, command_name)
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    left = (found[:, 0] > 0).float()
    right = (found[:, 1] > 0).float()
    return _window(term, 0.10, 0.70) * left * (1.0 - right)


def kick_support_foot_planted(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
    """Reward keeping the support (left) foot in ground contact during the whole kick window."""
    term = _kick(env, command_name)
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    left_contact = (found[:, 0] > 0).float()
    return (term.active > 0.5).float() * left_contact


def kick_stance_feet_down(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
    """Reward a calm two-foot stance outside the kick window (before the trigger and after retraction)."""
    term = _kick(env, command_name)
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    both = ((found[:, 0] > 0) & (found[:, 1] > 0)).float()
    outside = 1.0 - term.active
    return outside * both


def kick_home_position(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Squared pelvis xy drift from the reset position (penalty: stay planted in front of the door)."""
    term = _kick(env, command_name)
    root_xy = term.robot.data.root_link_pos_w[:, :2]
    return torch.clamp(torch.sum(torch.square(root_xy - term.home_xy), dim=1), max=1.0)


def kick_heading_hold(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Squared pelvis yaw deviation from the reset heading (penalty: straight front kick, no body twist)."""
    term = _kick(env, command_name)
    q = term.robot.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    err = torch.atan2(torch.sin(yaw - term.home_yaw), torch.cos(yaw - term.home_yaw))
    return torch.clamp(torch.square(err), max=2.0)


def kick_pelvis_height(env: ManagerBasedRlEnv, command_name: str, target: float = 0.76, std: float = 0.08) -> torch.Tensor:
    """Keep the pelvis at nominal height (no deep squat / collapse), tolerant during the strike."""
    term = _kick(env, command_name)
    z = term.robot.data.root_link_pos_w[:, 2]
    std_eff = std + 0.06 * term.active
    return torch.exp(-torch.square(z - target) / torch.square(std_eff))


_POSE_STD_BY_KEY = (
    ("hip_pitch", 0.25),
    ("hip_roll", 0.12),
    ("hip_yaw", 0.12),
    ("knee", 0.30),
    ("ankle_pitch", 0.20),
    ("ankle_roll", 0.10),
    ("waist_yaw", 0.15),
    ("waist_roll", 0.08),
    ("waist_pitch", 0.10),
    ("shoulder", 0.30),
    ("elbow", 0.30),
    ("wrist", 0.40),
)


def kick_masked_pose(env: ManagerBasedRlEnv, command_name: str, kick_relax: float = 0.85) -> torch.Tensor:
    """Natural default posture reward; relaxed by `kick_relax` inside the kick window."""
    term = _kick(env, command_name)
    robot: Entity = term.robot
    if not hasattr(term, "_pose_std"):
        names = robot.joint_names
        stds = []
        for n in names:
            s = 0.3
            for key, val in _POSE_STD_BY_KEY:
                if key in n:
                    s = val
                    break
            stds.append(s)
        term._pose_std = torch.tensor(stds, dtype=torch.float32, device=env.device)  # type: ignore[attr-defined]
    err = (robot.data.joint_pos - robot.data.default_joint_pos) / term._pose_std  # type: ignore[attr-defined]
    r = torch.exp(-torch.mean(torch.square(err), dim=1))
    return r * (1.0 - kick_relax * term.active)


def kick_action_rate_masked(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Action-rate L2 penalty, relaxed 80% inside the (explosive) kick window."""
    term = _kick(env, command_name)
    am = env.action_manager
    ar = torch.sum(torch.square(am.action - am.prev_action), dim=1)
    return ar * (1.0 - 0.8 * term.active)
