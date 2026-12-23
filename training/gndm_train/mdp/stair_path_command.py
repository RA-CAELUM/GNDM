"""Path-following twist command + path-progress terrain curriculum for stair specialists.

Why (StairSoldier v0 analysis 2026-12-23): with mjlab's UniformVelocityCommand the robot spawns at a random yaw and
gets random headings, so on a stair patch it mostly walks around the pads (|dz| ~0.07 m per episode on the hardest
rows), and the distance-based curriculum promotes it anyway -- the switchback (a folded path) can never promote. The
deployed router, by contrast, always drives the specialist straight up / down a flight and around the landing.

This command keeps the UniformVelocityCommand interface (same 3-D body-frame twist observation) but, on stair terrain
types, makes a fraction of episodes follow a per-terrain waypoint path (relative to the env origin = the sub-terrain
spawn point): heading control steers toward the current waypoint, lin_vel_x is a forward walking speed, and the
robot stops at the last waypoint. `terrain_levels_path` then promotes / demotes those episodes by path progress
(fraction of the path length covered), and every other episode by mjlab's distance rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class StairPathVelocityCommand(UniformVelocityCommand):
  cfg: "StairPathVelocityCommandCfg"

  def __init__(self, cfg: "StairPathVelocityCommandCfg", env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator if terrain is not None else None
    names = list(gen.sub_terrains.keys()) if (gen is not None and gen.curriculum) else []
    self._names = names
    T = max(len(names), 1)
    A = max([len(cfg.paths.get(n, [])) for n in names] + [1])
    K = max([len(p) for n in names for p in cfg.paths.get(n, [])] + [1])
    wp = torch.zeros(T, A, K, 2, device=self.device)
    n_wp = torch.ones(T, A, dtype=torch.long, device=self.device)
    n_alt = torch.zeros(T, dtype=torch.long, device=self.device)
    for t, n in enumerate(names):
      alts = cfg.paths.get(n, [])
      n_alt[t] = len(alts)
      for a, path in enumerate(alts):
        n_wp[t, a] = len(path)
        for k, p in enumerate(path):
          wp[t, a, k] = torch.tensor(p[:2], device=self.device)
    self._wp, self._n_wp, self._n_alt = wp, n_wp, n_alt
    n = self.num_envs
    self.is_path_env = torch.zeros(n, dtype=torch.bool, device=self.device)
    self.path_alt = torch.zeros(n, dtype=torch.long, device=self.device)
    self.path_idx = torch.zeros(n, dtype=torch.long, device=self.device)
    self.path_progress = torch.zeros(n, device=self.device)
    self._path_len = torch.ones(n, device=self.device)
    self._path_speed = torch.zeros(n, device=self.device)

  # -- helpers -------------------------------------------------------------------------------------------------
  def _types(self) -> torch.Tensor:
    terrain = self._env.scene.terrain
    if terrain is None or not self._names:
      return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    return terrain.terrain_types.long().clamp(0, len(self._names) - 1)

  def _origins_xy(self) -> torch.Tensor:
    terrain = self._env.scene.terrain
    if terrain is None or terrain.env_origins is None:
      return self._env.scene.env_origins[:, :2]
    return terrain.env_origins[:, :2]

  def _path_points(self, ids: torch.Tensor) -> torch.Tensor:
    """World-frame waypoints [len(ids), K, 2] of each env's chosen path."""
    t = self._types()[ids]
    return self._wp[t, self.path_alt[ids]] + self._origins_xy()[ids].unsqueeze(1)

  def _apply_path(self, ids: torch.Tensor) -> None:
    if len(ids) == 0:
      return
    self.vel_command_b[ids, 0] = self._path_speed[ids]
    self.vel_command_b[ids, 1] = torch.empty(len(ids), device=self.device).uniform_(
      -self.cfg.path_lateral_jitter, self.cfg.path_lateral_jitter)
    self.is_heading_env[ids] = True
    self.is_standing_env[ids] = False
    self.is_forward_env[ids] = False
    self.is_world_env[ids] = False

  # -- command term overrides --------------------------------------------------------------------------------
  def reset(self, env_ids):
    extras = super().reset(env_ids)
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self.num_envs, device=self.device)
    t = self._types()[env_ids]
    has = self._n_alt[t] > 0
    pick = has & (torch.rand(len(env_ids), device=self.device) < self.cfg.path_prob)
    self.is_path_env[env_ids] = pick
    alt = (torch.rand(len(env_ids), device=self.device) * self._n_alt[t].clamp(min=1)).long()
    self.path_alt[env_ids] = torch.minimum(alt, (self._n_alt[t] - 1).clamp(min=0))
    self.path_idx[env_ids] = 0
    self.path_progress[env_ids] = 0.0
    self._path_speed[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.path_speed)
    # path length from the env origin through every waypoint
    pts = self._path_points(env_ids)
    o = self._origins_xy()[env_ids].unsqueeze(1)
    seg = torch.cat([o, pts], dim=1).diff(dim=1).norm(dim=-1)  # [N, K]
    K = pts.shape[1]
    nwp = self._n_wp[t, self.path_alt[env_ids]]
    mask = torch.arange(K, device=self.device).unsqueeze(0) < nwp.unsqueeze(1)
    self._path_len[env_ids] = (seg * mask).sum(-1).clamp(min=0.5)
    self._apply_path(env_ids[pick])
    return extras

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self._apply_path(env_ids[self.is_path_env[env_ids]])

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    ids = self.is_path_env.nonzero().squeeze(-1)
    if len(ids) > 0:
      t = self._types()[ids]
      alt = self.path_alt[ids]
      nwp = self._n_wp[t, alt]
      pts = self._path_points(ids)  # [N, K, 2]
      pos = self.robot.data.root_link_pos_w[ids, :2]
      k = self.path_idx[ids].clamp(max=pts.shape[1] - 1)
      cur = pts[torch.arange(len(ids), device=self.device), k]
      d = (cur - pos).norm(dim=-1)
      adv = (d < self.cfg.reach_radius) & (self.path_idx[ids] < nwp)
      self.path_idx[ids] = self.path_idx[ids] + adv.long()
      k = self.path_idx[ids].clamp(max=pts.shape[1] - 1)
      done = self.path_idx[ids] >= nwp
      k = torch.minimum(k, nwp - 1)
      cur = pts[torch.arange(len(ids), device=self.device), k]
      dvec = cur - pos
      self.heading_target[ids] = torch.atan2(dvec[:, 1], dvec[:, 0])
      # progress = covered path length / total (completed segments + the part of the current one already walked)
      o = self._origins_xy()[ids].unsqueeze(1)
      seg = torch.cat([o, pts], dim=1).diff(dim=1).norm(dim=-1)
      K = pts.shape[1]
      ar = torch.arange(K, device=self.device).unsqueeze(0)
      before = (seg * (ar < k.unsqueeze(1))).sum(-1)
      cur_seg = seg[torch.arange(len(ids), device=self.device), k]
      part = (cur_seg - dvec.norm(dim=-1)).clamp(min=0.0)
      prog = torch.where(done, torch.ones_like(before), (before + part) / self._path_len[ids])
      self.path_progress[ids] = torch.maximum(self.path_progress[ids], prog.clamp(0.0, 1.0))
      # slow down (turn in place) while facing away from the waypoint: at full speed a 90 deg turn at the switchback
      # landing circles (radius v / w_max ~ 1.2 m) into the landing end wall; stop at the end of the path
      err = torch.atan2(torch.sin(self.heading_target[ids] - self.robot.data.heading_w[ids]),
                        torch.cos(self.heading_target[ids] - self.robot.data.heading_w[ids]))
      scale = ((torch.cos(err) - self.cfg.turn_slow_cos) / (1.0 - self.cfg.turn_slow_cos)).clamp(0.0, 1.0)
      self.vel_command_b[ids, 0] = torch.where(done, torch.zeros_like(prog), self._path_speed[ids] * scale)
      self.vel_command_b[ids, 1] = torch.where(done, torch.zeros_like(prog), self.vel_command_b[ids, 1])
    super()._update_command(env_ids)
    if len(ids) > 0:
      done_ids = ids[self.path_idx[ids] >= self._n_wp[self._types()[ids], self.path_alt[ids]]]
      self.vel_command_b[done_ids, 2] = 0.0


@dataclass(kw_only=True)
class StairPathVelocityCommandCfg(UniformVelocityCommandCfg):
  # terrain-type name -> list of alternative paths; each path a list of (x, y) waypoints relative to the env origin
  paths: dict[str, list[list[tuple[float, float]]]] = field(default_factory=dict)
  path_prob: float = 0.85
  path_speed: tuple[float, float] = (0.35, 0.9)
  path_lateral_jitter: float = 0.08
  reach_radius: float = 0.45
  # forward speed scale = clamp((cos(heading error) - turn_slow_cos) / (1 - turn_slow_cos), 0, 1)
  turn_slow_cos: float = 0.5

  def build(self, env: "ManagerBasedRlEnv") -> StairPathVelocityCommand:
    return StairPathVelocityCommand(self, env)


def terrain_levels_path(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                        promote_progress: float = 0.85, demote_progress: float = 0.4,
                        promotion_fraction: float = 0.8, min_commanded_distance: float = 1.0) -> dict[str, torch.Tensor]:
  """Path episodes: promote at >= promote_progress of the path, demote below demote_progress. Other episodes on
  path-capable (stair) terrains keep their level; episodes on the remaining terrains use mjlab's distance rule."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  gen = terrain.cfg.terrain_generator
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, StairPathVelocityCommand)
  asset = env.scene["robot"]

  distance = torch.norm(asset.data.root_link_pos_w[env_ids, :2] - cmd.episode_start_pos_w[env_ids], dim=1)
  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded = torch.norm(cmd.commanded_displacement_w[env_ids], dim=1) + torch.norm(
    cmd.command[env_ids, :2], dim=1) * time_left.clamp(min=0.0)
  up_v = (distance > torch.clamp(commanded * promotion_fraction, max=gen.size[0] / 2)) & (commanded >= min_commanded_distance)
  down_v = (distance < commanded * 0.5) & ~up_v

  path = cmd.is_path_env[env_ids]
  prog = cmd.path_progress[env_ids]
  t = cmd._types()[env_ids]
  path_capable = cmd._n_alt[t] > 0
  up_p = prog >= promote_progress
  down_p = (prog < demote_progress) & ~up_p
  move_up = torch.where(path, up_p, torch.where(path_capable, torch.zeros_like(up_v), up_v))
  move_down = torch.where(path, down_p, torch.where(path_capable, torch.zeros_like(down_v), down_v))
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  out: dict[str, torch.Tensor] = {"mean": levels.mean(), "max": levels.max()}
  types = terrain.terrain_types
  for i, name in enumerate(gen.sub_terrains.keys()):
    m = types == i
    if m.any():
      out[name] = levels[m].mean()
  if path.any():
    out["path_progress"] = prog[path].mean()
  return out
