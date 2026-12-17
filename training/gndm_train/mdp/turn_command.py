"""Velocity command with explicit in-place turns and slow creep-and-turn samples.

The uniform twist sampler almost never produces |vx| ~ 0 with |wz| > 0, so the GENERAL policy learned to
turn only while walking: in deployment an in-place yaw command (kick-door re-squaring) produced no rotation.
This subclass re-labels a fraction of resampled envs as
  * pivot envs: vx, vy ~ 0, |wz| in [wz_min, wz_max] with random sign;
  * creep envs: vx in creep_vx, vy ~ 0, wz as above (slow approach while squaring up);
  * slow envs: vx in slow_vx, vy ~ 0, |wz| <= slow_wz (steady slow walking, optionally turning: COMBAT v3+ stood still at 0.3-0.4 m/s,
    the course's step-up / beam / stones speeds).
Both are body-frame commands (heading / world / standing / forward flags cleared for those envs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    cfg: "TurnInPlaceVelocityCommandCfg"

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        n = len(env_ids)
        if n == 0:
            return
        c = self.cfg
        u = torch.rand(n, device=self.device)
        pivot = u < c.rel_pivot_envs
        creep = (u >= c.rel_pivot_envs) & (u < c.rel_pivot_envs + c.rel_creep_envs)
        lo = c.rel_pivot_envs + c.rel_creep_envs
        slow = (u >= lo) & (u < lo + c.rel_slow_envs)
        lo2 = lo + c.rel_slow_envs
        strafe = (u >= lo2) & (u < lo2 + c.rel_strafe_envs)
        self._apply_strafe(env_ids[strafe])
        sel = pivot | creep | slow
        ids = env_ids[sel]
        if len(ids) == 0:
            return
        m = len(ids)
        mag = torch.empty(m, device=self.device).uniform_(c.wz_min, c.wz_max)
        sign = torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
        vx = torch.empty(m, device=self.device).uniform_(*c.creep_vx)
        vx = torch.where(pivot[sel], torch.zeros_like(vx), vx)
        wz = mag * sign
        sl = slow[sel]
        if sl.any():
            k = int(sl.sum())
            vx[sl] = torch.empty(k, device=self.device).uniform_(*c.slow_vx)
            wz[sl] = torch.empty(k, device=self.device).uniform_(-c.slow_wz, c.slow_wz)
        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_b[ids, 2] = wz
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_forward_env[ids] = False
        if self.cfg.heading_command:
            self.is_heading_env[ids] = False
        self.vel_command_w[ids] = self.vel_command_b[ids]


    def _apply_strafe(self, ids: torch.Tensor) -> None:
        """Strafe envs: mostly-lateral velocity while HOLDING the current heading (heading controller, or wz = 0 when
        the command has no heading mode). COMBAT v4-v6 strafed 10-25 % of a 0.5 m/s lateral command and yawed away."""
        m = len(ids)
        if m == 0:
            return
        c = self.cfg
        vy = torch.empty(m, device=self.device).uniform_(*c.strafe_vy)
        vy = vy * torch.where(torch.rand(m, device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, 0] = torch.empty(m, device=self.device).uniform_(*c.strafe_vx)
        self.vel_command_b[ids, 1] = vy
        self.vel_command_b[ids, 2] = 0.0
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_forward_env[ids] = False
        if self.cfg.heading_command:
            self.is_heading_env[ids] = True
            self.heading_target[ids] = self.robot.data.heading_w[ids]
        self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_pivot_envs: float = 0.12
    rel_creep_envs: float = 0.10
    wz_min: float = 0.25
    wz_max: float = 0.75
    creep_vx: tuple[float, float] = (0.10, 0.30)
    rel_slow_envs: float = 0.0
    slow_vx: tuple[float, float] = (0.20, 0.50)
    slow_wz: float = 0.15
    rel_strafe_envs: float = 0.0
    strafe_vy: tuple[float, float] = (0.25, 0.60)
    strafe_vx: tuple[float, float] = (-0.30, 0.30)

    def build(self, env: "ManagerBasedRlEnv") -> TurnInPlaceVelocityCommand:
        return TurnInPlaceVelocityCommand(self, env)
