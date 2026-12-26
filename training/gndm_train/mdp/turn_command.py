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
        lo3 = lo2 + c.rel_strafe_envs
        line = (u >= lo3) & (u < lo3 + c.rel_line_envs)
        lo4 = lo3 + c.rel_line_envs
        back = (u >= lo4) & (u < lo4 + c.rel_back_envs)
        self._apply_strafe(env_ids[strafe])
        self._apply_line(env_ids[line])
        self._apply_back(env_ids[back])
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
        """Strafe envs: lateral + diagonal + optional circle-strafe velocity while holding heading (or turning
        smoothly when `strafe_wz > 0` on 30 % of strafe envs)."""
        m = len(ids)
        if m == 0:
            return
        c = self.cfg
        vy = torch.empty(m, device=self.device).uniform_(*c.strafe_vy)
        # body +y is left: strafe_right_frac of the strafe envs go right (vy < 0)
        vy = vy * torch.where(torch.rand(m, device=self.device) < c.strafe_right_frac, -1.0, 1.0)
        self.vel_command_b[ids, 0] = torch.empty(m, device=self.device).uniform_(*c.strafe_vx)
        self.vel_command_b[ids, 1] = vy
        if c.strafe_wz > 0.0:
            circle = torch.rand(m, device=self.device) < 0.30
            wz = torch.where(
                circle,
                torch.empty(m, device=self.device).uniform_(-c.strafe_wz, c.strafe_wz),
                torch.zeros(m, device=self.device),
            )
            self.vel_command_b[ids, 2] = wz
        else:
            circle = torch.zeros(m, dtype=torch.bool, device=self.device)
            self.vel_command_b[ids, 2] = 0.0
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_forward_env[ids] = False
        if self.cfg.heading_command:
            self.is_heading_env[ids] = ~circle
            self.heading_target[ids] = self.robot.data.heading_w[ids]
        self.vel_command_w[ids] = self.vel_command_b[ids]


    def _apply_line(self, ids: torch.Tensor) -> None:
        """Line envs: walk forward while holding a fixed WORLD heading (line_heading + jitter) through the heading
        controller. The straight training flights run along world +X, so on stairs this is "climb straight up the
        flight": in the course the GENERAL policy swung right on S1 against a saturated left yaw command and ground
        along the handrail. Robots spawned with another yaw first have to turn onto the line (on the stairs too)."""
        m = len(ids)
        if m == 0 or not self.cfg.heading_command:
            return
        c = self.cfg
        self.vel_command_b[ids, 0] = torch.empty(m, device=self.device).uniform_(*c.line_vx)
        self.vel_command_b[ids, 1] = torch.empty(m, device=self.device).uniform_(-c.line_vy, c.line_vy)
        self.vel_command_b[ids, 2] = 0.0
        self.is_standing_env[ids] = False
        self.is_world_env[ids] = False
        self.is_forward_env[ids] = False
        self.is_heading_env[ids] = True
        jit = torch.empty(m, device=self.device).uniform_(-c.line_heading_jitter, c.line_heading_jitter)
        self.heading_target[ids] = c.line_heading + jit
        self.vel_command_w[ids] = self.vel_command_b[ids]


    def _apply_back(self, ids: torch.Tensor) -> None:
        """Back envs: walk straight backward while HOLDING the current heading (wz = 0 without a heading mode).
        The uniform range reached only -0.35 m/s and rarely sampled it: at the course kick doors GENERAL could not
        back away from the door under -0.34 m/s, turned in place and pushed the door open with its arms."""
        m = len(ids)
        if m == 0:
            return
        c = self.cfg
        self.vel_command_b[ids, 0] = torch.empty(m, device=self.device).uniform_(*c.back_vx)
        self.vel_command_b[ids, 1] = torch.empty(m, device=self.device).uniform_(-c.back_vy, c.back_vy)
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
    strafe_wz: float = 0.0
    strafe_right_frac: float = 0.5
    rel_line_envs: float = 0.0
    line_heading: float = 0.0          # world yaw (rad); the straight training flights run along +X
    line_heading_jitter: float = 0.15
    line_vx: tuple[float, float] = (0.30, 0.90)
    line_vy: float = 0.10
    rel_back_envs: float = 0.0
    back_vx: tuple[float, float] = (-0.45, -0.15)
    back_vy: float = 0.05

    def build(self, env: "ManagerBasedRlEnv") -> TurnInPlaceVelocityCommand:
        return TurnInPlaceVelocityCommand(self, env)
