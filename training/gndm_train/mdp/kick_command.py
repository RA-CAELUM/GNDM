"""Physical foot-kick breaching command for the General Soldier Kick skill (`GNDM-Soldier-Kick-G1-v0`).

Every episode G1 starts in a calm standing stance. At a random trigger time the command
switches on a `kick_duration_s` strike window and exposes a kick target point (in the pelvis
yaw-aligned frame) that the right-foot toe must physically drive through:

    command = [kick_active, kick_phase, target_x_b, target_y_b, target_z]

  - `kick_active`  : 1.0 inside the strike window, else 0.0
  - `kick_phase`   : normalized strike progress in [0, 1] (0 before the window, 1 after it)
  - `target_*_b`   : target point relative to the pelvis in the yaw-aligned base frame (m)
  - `target_z`     : absolute target height above the floor (m)

The target is fixed in the WORLD frame at the trigger instant (like a real door kickplate),
so its base-frame coordinates evolve as the pelvis moves. At deployment time the GNDM
runtime feeds the real `door_kick_*_kickplate` point through the exact same interface.
Only actuator position targets are produced by the policy (zero external forces).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


KICK_COMMAND_DIM = 5


@dataclass(kw_only=True)
class KickBreachCommandCfg(CommandTermCfg):
    """Configuration for the physical right-foot breaching kick command."""

    entity_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # resampled only on reset
    trigger_time_range: tuple[float, float] = (0.6, 1.8)
    kick_duration_s: float = 1.0
    # Kick target (kickplate strike point) relative to pelvis yaw frame; z is absolute height above floor
    target_x_range: tuple[float, float] = (0.50, 0.68)
    target_y_range: tuple[float, float] = (-0.26, -0.06)
    target_z_range: tuple[float, float] = (0.22, 0.38)
    kick_body_name: str = "right_ankle_roll_link"
    support_body_name: str = "left_ankle_roll_link"
    toe_offset: tuple[float, float, float] = (0.13, 0.0, -0.02)

    def build(self, env: ManagerBasedRlEnv) -> KickBreachCommand:
        return KickBreachCommand(self, env)


class KickBreachCommand(CommandTerm):
    """Per-env random-time breaching kick with a world-fixed strike target."""

    cfg: KickBreachCommandCfg

    def __init__(self, cfg: KickBreachCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        body_ids, _ = self.robot.find_bodies([cfg.kick_body_name, cfg.support_body_name], preserve_order=True)
        self.kick_body_id = int(body_ids[0])
        self.support_body_id = int(body_ids[1])
        self.toe_offset = torch.tensor(cfg.toe_offset, dtype=torch.float32, device=self.device)

        n = self.num_envs
        self.t = torch.zeros(n, device=self.device)
        self.t_trig = torch.ones(n, device=self.device)
        self.target_b0 = torch.zeros(n, 3, device=self.device)
        self.target_w = torch.zeros(n, 3, device=self.device)
        self.target_fixed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.home_xy = torch.zeros(n, 2, device=self.device)
        self.home_yaw = torch.zeros(n, device=self.device)
        self._cmd = torch.zeros(n, KICK_COMMAND_DIM, device=self.device)

        self.metrics["toe_target_dist"] = torch.zeros(n, device=self.device)
        self.metrics["min_strike_dist"] = torch.ones(n, device=self.device)

    # ------------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        return self._cmd

    @property
    def phase(self) -> torch.Tensor:
        return torch.clamp((self.t - self.t_trig) / self.cfg.kick_duration_s, 0.0, 1.0)

    @property
    def active(self) -> torch.Tensor:
        return ((self.t >= self.t_trig) & (self.t < self.t_trig + self.cfg.kick_duration_s)).float()

    def toe_pos_w(self) -> torch.Tensor:
        pos = self.robot.data.body_link_pos_w[:, self.kick_body_id]
        quat = self.robot.data.body_link_quat_w[:, self.kick_body_id]
        return pos + quat_apply(quat, self.toe_offset.expand(pos.shape[0], 3))

    def toe_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.kick_body_id]

    def target_in_base(self) -> torch.Tensor:
        """Target expressed in the pelvis yaw frame (x, y) plus absolute target z."""
        root_pos = self.robot.data.root_link_pos_w
        q_yaw = yaw_quat(self.robot.data.root_link_quat_w)
        q_inv = q_yaw.clone()
        q_inv[:, 1:] = -q_inv[:, 1:]
        rel = self.target_w - root_pos
        rel_b = quat_apply(q_inv, rel)
        out = rel_b.clone()
        out[:, 2] = self.target_w[:, 2]
        # Before the world target is fixed, preview the sampled base-frame target
        pre = ~self.target_fixed
        if torch.any(pre):
            out[pre] = self.target_b0[pre]
        return out

    # ------------------------------------------------------------------
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        k = len(env_ids)
        if k == 0:
            return
        dev = self.device
        self.t[env_ids] = 0.0
        self.t_trig[env_ids] = torch.empty(k, device=dev).uniform_(*self.cfg.trigger_time_range)
        self.target_b0[env_ids, 0] = torch.empty(k, device=dev).uniform_(*self.cfg.target_x_range)
        self.target_b0[env_ids, 1] = torch.empty(k, device=dev).uniform_(*self.cfg.target_y_range)
        self.target_b0[env_ids, 2] = torch.empty(k, device=dev).uniform_(*self.cfg.target_z_range)
        self.target_fixed[env_ids] = False
        self.home_xy[env_ids] = self.robot.data.root_link_pos_w[env_ids, :2]
        q = self.robot.data.root_link_quat_w[env_ids]
        self.home_yaw[env_ids] = torch.atan2(
            2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2)
        )
        self.metrics["min_strike_dist"][env_ids] = 1.0

    def _fix_targets(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        root_pos = self.robot.data.root_link_pos_w[env_ids]
        q_yaw = yaw_quat(self.robot.data.root_link_quat_w[env_ids])
        off = self.target_b0[env_ids].clone()
        off[:, 2] = 0.0
        tw = root_pos + quat_apply(q_yaw, off)
        tw[:, 2] = self.target_b0[env_ids, 2]
        self.target_w[env_ids] = tw
        self.target_fixed[env_ids] = True

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.t += self._env.step_dt
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids
        to_fix = ids[(self.t[ids] >= self.t_trig[ids]) & (~self.target_fixed[ids])]
        self._fix_targets(to_fix)
        # Keep world targets valid for preview envs as well (used by rewards only once fixed)
        tgt = self.target_in_base()
        self._cmd[:, 0] = self.active
        self._cmd[:, 1] = self.phase
        self._cmd[:, 2:5] = tgt

    def _update_metrics(self) -> None:
        d = torch.linalg.norm(self.toe_pos_w() - self.target_w, dim=1)
        d = torch.where(self.target_fixed, d, torch.ones_like(d))
        self.metrics["toe_target_dist"] = d
        striking = self.active > 0.5
        self.metrics["min_strike_dist"] = torch.where(
            striking, torch.minimum(self.metrics["min_strike_dist"], d), self.metrics["min_strike_dist"]
        )


def kick_breach_command_obs(env: ManagerBasedRlEnv, command_name: str = "kick") -> torch.Tensor:
    """Observation term exposing the 5-D kick command."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, KickBreachCommand)
    return term.command
