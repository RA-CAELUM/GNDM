"""Command generator for unified tactical stance height + bimanual rifle aiming.

Samples per-environment commands every few seconds:
  - `target_height`   : pelvis height above local terrain [0.46, 0.78] m (crouch <-> stand/sprint)
  - `aim_pitch`       : vertical rifle pitch offset [-0.50, +0.45] rad (neg = aim UP)
  - `aim_yaw`         : horizontal torso yaw twist [-0.55, +0.55] rad (pos = LEFT)
  - `rifle_hold_flag` : 1.0 = C-clamp rifle pose from `rifle_stance_pose.yaml`, 0.0 = neutral arms

Also computes the resulting 17-DOF upper-body joint targets (`waist_yaw/roll/pitch` +
both 7-DOF arms) so both decoupled lower-body policies (observing commanded upper targets)
and full 29-DOF policies (rewarded for tracking them) share one exact source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import yaml

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RIFLE_POSE_YAML = REPO_ROOT / "sim" / "configs" / "rifle_stance_pose.yaml"

UPPER_17_JOINT_NAMES: tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def _load_rifle_upper_17(pose_yaml_path: Path) -> list[float]:
    if not pose_yaml_path.exists():
        return [0.0] * 17
    data = yaml.safe_load(pose_yaml_path.read_text(encoding="utf-8")) or {}
    angles = data.get("joint_angles", {})
    return [float(angles.get(name, 0.0)) for name in UPPER_17_JOINT_NAMES]


@dataclass(kw_only=True)
class RifleAimStanceCommandCfg(CommandTermCfg):
    """Configuration for per-env tactical crouch height & rifle aiming commands."""

    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (2.5, 6.0)
    rifle_pose_yaml: str = str(DEFAULT_RIFLE_POSE_YAML)

    # Stance height curriculum above local terrain (m): ~0.46 crouch, ~0.75 stand
    height_range: tuple[float, float] = (0.48, 0.76)
    rel_standing_height_envs: float = 0.65  # 65% nominal standing (~0.75m), 35% crouching/low
    nominal_stand_height: float = 0.75

    # Upper-body aiming ranges (rad)
    aim_pitch_range: tuple[float, float] = (-0.50, 0.45)  # neg = aim UP, pos = aim DOWN
    aim_yaw_range: tuple[float, float] = (-0.55, 0.55)    # pos = LEFT, neg = RIGHT
    aim_shoulder_ratio: float = 0.72
    aim_waist_pitch_ratio: float = 0.28
    max_waist_pitch_rad: float = 0.22

    # Probability an env holds the C-clamp rifle stance (vs neutral arms for recovery)
    rifle_hold_prob: float = 0.85

    def build(self, env: ManagerBasedRlEnv) -> RifleAimStanceCommand:
        return RifleAimStanceCommand(self, env)


class RifleAimStanceCommand(CommandTerm):
    """Samples tactical stance height + rifle aim pitch/yaw and builds 17-DOF upper targets."""

    cfg: RifleAimStanceCommandCfg

    def __init__(self, cfg: RifleAimStanceCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]

        # Resolve indices of the 17 upper-body joints inside the robot entity
        joint_ids, _ = self.robot.find_joints(list(UPPER_17_JOINT_NAMES), preserve_order=True)
        self.upper_joint_ids = torch.tensor(joint_ids, dtype=torch.long, device=self.device)

        # Base C-clamp rifle pose from sim/configs/rifle_stance_pose.yaml
        base_rifle = _load_rifle_upper_17(Path(cfg.rifle_pose_yaml))
        self.base_rifle_17 = torch.tensor(base_rifle, dtype=torch.float32, device=self.device)
        self.default_upper_17 = self.robot.data.default_joint_pos[0, self.upper_joint_ids].clone()

        # Compact 4-D command tensor exposed via `self.command`:
        #   [target_height, aim_pitch, aim_yaw, rifle_hold_flag]
        self._cmd_4 = torch.zeros(self.num_envs, 4, dtype=torch.float32, device=self.device)
        self._cmd_4[:, 0] = cfg.nominal_stand_height
        self._cmd_4[:, 3] = 1.0

        # Derived 17-DOF upper-body target positions (updated whenever command resamples)
        self.upper_target_17 = self.base_rifle_17.unsqueeze(0).repeat(self.num_envs, 1)

        self.metrics["mean_target_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_yaw"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Returns `(num_envs, 4)` tensor: `[target_height, aim_pitch, aim_yaw, rifle_hold]`."""
        return self._cmd_4

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return

        # 1. Sample stance height (65% nominal standing, 35% crouching/low-stance)
        is_stand = torch.rand(n, device=self.device) < self.cfg.rel_standing_height_envs
        h_lo, h_hi = self.cfg.height_range
        h_rand = h_lo + (h_hi - h_lo) * torch.rand(n, device=self.device)
        target_h = torch.where(
            is_stand,
            torch.full((n,), self.cfg.nominal_stand_height, device=self.device),
            h_rand,
        )

        # 2. Sample vertical pitch & horizontal yaw aim angles
        p_lo, p_hi = self.cfg.aim_pitch_range
        y_lo, y_hi = self.cfg.aim_yaw_range
        aim_p = p_lo + (p_hi - p_lo) * torch.rand(n, device=self.device)
        aim_y = y_lo + (y_hi - y_lo) * torch.rand(n, device=self.device)

        # 3. Sample rifle hold flag
        hold = (torch.rand(n, device=self.device) < self.cfg.rifle_hold_prob).float()

        self._cmd_4[env_ids, 0] = target_h
        self._cmd_4[env_ids, 1] = aim_p * hold
        self._cmd_4[env_ids, 2] = aim_y * hold
        self._cmd_4[env_ids, 3] = hold

        # 4. Build 17-DOF upper-body joint targets matching runtime gameplay aiming
        base = torch.where(
            hold.unsqueeze(-1) > 0.5,
            self.base_rifle_17.unsqueeze(0).expand(n, -1),
            self.default_upper_17.unsqueeze(0).expand(n, -1),
        ).clone()

        # Apply horizontal aim -> waist_yaw (index 0)
        base[:, 0] = torch.clamp(base[:, 0] + aim_y * hold, -0.65, 0.65)
        # Keep waist_roll = 0 (index 1) for upright balance
        base[:, 1] = 0.0
        # Split vertical aim across waist_pitch (index 2) + coordinated L/R shoulder_pitch (3, 10)
        wp = torch.clamp(
            self.cfg.aim_waist_pitch_ratio * aim_p * hold,
            -self.cfg.max_waist_pitch_rad,
            self.cfg.max_waist_pitch_rad,
        )
        sh = self.cfg.aim_shoulder_ratio * aim_p * hold
        base[:, 2] = base[:, 2] + wp
        base[:, 3] = torch.clamp(base[:, 3] + sh, -2.2, 0.7)   # left_shoulder_pitch
        base[:, 10] = torch.clamp(base[:, 10] + sh, -2.2, 0.7)  # right_shoulder_pitch

        self.upper_target_17[env_ids] = base

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        pass

    def _update_metrics(self) -> None:
        self.metrics["mean_target_height"][:] = self._cmd_4[:, 0]
        self.metrics["mean_abs_aim_pitch"][:] = torch.abs(self._cmd_4[:, 1])
        self.metrics["mean_abs_aim_yaw"][:] = torch.abs(self._cmd_4[:, 2])
