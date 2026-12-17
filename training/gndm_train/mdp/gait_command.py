"""Gait-style command + phase clock for the COMBAT v3 policy (walk / run / tactical shooting walk).

Real humanoids (Cassie, Digit, H1/G1 research stacks) get distinct gaits from a *periodic reference*: a phase clock
`phi in [0, 1)` advanced at a gait-specific step frequency, and a contact schedule per foot (stance while the
foot's phase is below the duty factor). Rewarding agreement with that schedule gives:

  * WALK      ~1.8 Hz, duty 0.60 -> double-support phases, no flight
  * RUN       ~2.7 Hz, duty 0.38 -> a flight phase (both feet off the ground) between steps
  * TACTICAL  ~1.5 Hz, duty 0.68 -> long double support, low bob: the rolling "shooting walk" that keeps the
              muzzle steady while moving and aiming

The gait is derived each step from the rest of the command state (sprint / crouch-run -> RUN), with TACTICAL drawn
for a share of the slower moving envs. The observation is `[one_hot(3) | sin(2 pi phi) | cos(2 pi phi)]` (5-D).
Deployment (StairPolicyRouter) runs the same clock at the same frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

GAIT_WALK, GAIT_RUN, GAIT_TACTICAL = 0, 1, 2
GAIT_FREQ_HZ = (1.8, 2.7, 1.5)
GAIT_DUTY = (0.60, 0.38, 0.68)


@dataclass(kw_only=True)
class GaitClockCommandCfg(CommandTermCfg):
    rifle_command_name: str = "rifle_aim"
    twist_command_name: str = "twist"
    tactical_prob: float = 0.40          # share of moving, standing-height, non-sprint envs that use the TACTICAL gait
    tactical_max_speed: float = 1.2      # m/s: TACTICAL is a walking gait
    run_speed: float = 1.45              # |vx cmd| above this -> RUN (as well as sprint / crouch-run modes)
    freq_jitter: float = 0.08            # +- relative frequency DR per env (robust to the deployment clock)

    def build(self, env: ManagerBasedRlEnv) -> "GaitClockCommand":
        return GaitClockCommand(self, env)


class GaitClockCommand(CommandTerm):
    cfg: GaitClockCommandCfg

    def __init__(self, cfg: GaitClockCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.phase = torch.rand(n, device=dev)
        self.gait = torch.zeros(n, dtype=torch.long, device=dev)
        self.want_tactical = torch.zeros(n, dtype=torch.bool, device=dev)
        self.freq_scale = torch.ones(n, device=dev)
        self._obs = torch.zeros(n, 5, device=dev)
        self._freq = torch.tensor(GAIT_FREQ_HZ, device=dev)
        self.duty_table = torch.tensor(GAIT_DUTY, device=dev)
        self.metrics["gait_run_share"] = torch.zeros(n, device=dev)
        self.metrics["gait_tactical_share"] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self._obs

    @property
    def duty(self) -> torch.Tensor:
        return self.duty_table[self.gait]

    def moving(self) -> torch.Tensor:
        cmd = self._env.command_manager.get_command(self.cfg.twist_command_name)
        return (torch.norm(cmd[:, :2], dim=1) > 0.15) | (torch.abs(cmd[:, 2]) > 0.3)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        self.want_tactical[env_ids] = torch.rand(n, device=self.device) < self.cfg.tactical_prob
        j = self.cfg.freq_jitter
        self.freq_scale[env_ids] = 1.0 + (2.0 * torch.rand(n, device=self.device) - 1.0) * j

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        cmd = self._env.command_manager.get_command(self.cfg.twist_command_name)
        aim = self._env.command_manager.get_term(self.cfg.rifle_command_name)
        vx = torch.abs(cmd[:, 0])
        run = vx > self.cfg.run_speed
        standing_h = torch.ones_like(run)
        if isinstance(aim, RifleAimStanceCommand):
            run = run | aim.is_sprint | aim.is_crouch_run
            standing_h = (aim.command[:, 0] > 0.70) & (~aim.is_kneel)
        tactical = self.want_tactical & (~run) & standing_h & (vx <= self.cfg.tactical_max_speed)
        gait = torch.full_like(self.gait, GAIT_WALK)
        gait = torch.where(tactical, torch.full_like(gait, GAIT_TACTICAL), gait)
        gait = torch.where(run, torch.full_like(gait, GAIT_RUN), gait)
        self.gait = gait
        if env_ids is None:
            dt = float(self._env.step_dt)
            self.phase = torch.remainder(self.phase + dt * self._freq[gait] * self.freq_scale, 1.0)
        else:
            self.phase[env_ids] = torch.rand(len(env_ids), device=self.device)
        self._obs[:, :3] = torch.nn.functional.one_hot(gait, 3).float()
        self._obs[:, 3] = torch.sin(2.0 * math.pi * self.phase)
        self._obs[:, 4] = torch.cos(2.0 * math.pi * self.phase)

    def _update_metrics(self) -> None:
        self.metrics["gait_run_share"] = (self.gait == GAIT_RUN).float()
        self.metrics["gait_tactical_share"] = (self.gait == GAIT_TACTICAL).float()


def gait_clock_obs(env: ManagerBasedRlEnv, command_name: str = "gait") -> torch.Tensor:
    """`(num_envs, 5)`: gait one-hot (walk, run, tactical) + sin/cos of the phase clock."""
    return env.command_manager.get_command(command_name)
