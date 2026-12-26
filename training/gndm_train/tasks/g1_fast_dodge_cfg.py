"""Unitree G1 High-Speed Projectile Dodge RL Task (`GNDM-FastDodge-G1-v0`).

Trains a 29-DOF Unitree G1 to dodge ballistic projectiles across a 5-stage speed curriculum:
  Stage 0: 20 fps ( 6.10 m/s)  |  launch dist 4.2-5.0 m
  Stage 1: 25 fps ( 7.62 m/s)  |  launch dist 5.0-6.0 m
  Stage 2: 30 fps ( 9.14 m/s)  |  launch dist 5.6-6.8 m
  Stage 3: 35 fps (10.67 m/s)  |  launch dist 6.2-7.5 m
  Stage 4: 40 fps (12.19 m/s)  |  launch dist 6.8-8.2 m

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Uses exact 3D swept-segment collision detection against pelvis/torso/shoulders so fast
40 fps projectiles (0.24 m per 20 ms tick) can never tunnel through the robot.
Auto-advances curriculum stages whenever rolling dodge rate exceeds 0.80, and can also be
pinned to any fixed speed via `GNDM_DODGE_FIXED_FPS` for per-tier evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

SPEED_TIERS_FPS = (20.0, 30.0, 40.0, 45.0, 50.0)
LAUNCH_DIST_RANGES = (
    (4.0, 4.8),
    (5.4, 6.5),
    (6.8, 8.0),
    (7.6, 9.0),
    (8.4, 10.0),
)
FPS_TO_MPS = 0.3048
PROJ_RADIUS = 0.0095   # Exact Nerf Mega dart radius (19 mm diameter, 95 mm length)
BODY_HIT_RADIUS = 0.21  # Torso/pelvis/shoulder half-width -> total swept hit dist = 0.2195 m


class ProjectileDodgeCommand(CommandTerm):
    """Ballistic projectile generator + 3D swept hit detector + 20->40 fps auto-curriculum."""

    cfg: ProjectileDodgeCommandCfg

    def __init__(self, cfg: ProjectileDodgeCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        N = self.num_envs
        dev = self.device

        # Target body indices for swept-segment collision
        body_names = ("pelvis", "torso_link", "left_shoulder_roll_link", "right_shoulder_roll_link")
        ids, _ = self.robot.find_bodies(body_names)
        self.hit_body_ids = torch.tensor(ids, dtype=torch.long, device=dev)

        self.active = torch.zeros(N, dtype=torch.bool, device=dev)
        self.pos_w = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        self.prev_pos_w = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        self.vel_w = torch.zeros((N, 3), dtype=torch.float32, device=dev)
        self.cooldown = torch.zeros(N, dtype=torch.float32, device=dev)
        self.flight_t = torch.zeros(N, dtype=torch.float32, device=dev)

        self.just_hit = torch.zeros(N, dtype=torch.bool, device=dev)
        self.just_dodged = torch.zeros(N, dtype=torch.bool, device=dev)
        self.pred_miss_dist = torch.ones(N, dtype=torch.float32, device=dev)
        self.tti = torch.ones(N, dtype=torch.float32, device=dev)
        self._cmd_buf = torch.zeros((N, 10), dtype=torch.float32, device=dev)

        # Curriculum state
        fixed_fps = os.environ.get("GNDM_DODGE_FIXED_FPS", "").strip()
        self.fixed_fps = float(fixed_fps) if fixed_fps else None
        self.stage = 0
        self.rolling_dodged = 0.0
        self.rolling_total = 0.0
        self.stage_steps = 0

        self.metrics["dodge_rate"] = torch.zeros(N, dtype=torch.float32, device=dev)
        self.metrics["speed_fps"] = torch.full((N,), SPEED_TIERS_FPS[0], dtype=torch.float32, device=dev)
        self.metrics["stage"] = torch.zeros(N, dtype=torch.float32, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self._cmd_buf

    def _current_speed_and_dist(self) -> tuple[float, float, float]:
        if self.fixed_fps is not None:
            spd = self.fixed_fps * FPS_TO_MPS
            return spd, max(3.5, spd * 0.56), max(4.5, spd * 0.68)
        fps = SPEED_TIERS_FPS[self.stage]
        dmin, dmax = LAUNCH_DIST_RANGES[self.stage]
        return fps * FPS_TO_MPS, dmin, dmax

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.active[env_ids] = False
        self.just_hit[env_ids] = False
        self.just_dodged[env_ids] = False
        self.flight_t[env_ids] = 0.0
        self.pos_w[env_ids] = torch.tensor([0.0, 0.0, -20.0], device=self.device)
        self.prev_pos_w[env_ids] = self.pos_w[env_ids]
        self.vel_w[env_ids] = 0.0
        self.cooldown[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(0.6, 1.4)

    def _launch_for(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        spd, dmin, dmax = self._current_speed_and_dist()

        # Pelvis world pos & yaw
        root_pos = self.robot.data.root_link_pos_w[env_ids]
        root_quat = self.robot.data.root_link_quat_w[env_ids]  # wxyz
        w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        angle = yaw + torch.empty(n, device=dev).uniform_(-0.38, 0.38)
        dist = torch.empty(n, device=dev).uniform_(dmin, dmax)
        # +/- 5% speed jitter around current tier
        shot_spd = spd * torch.empty(n, device=dev).uniform_(0.95, 1.05)

        start = root_pos.clone()
        start[:, 0] += dist * torch.cos(angle)
        start[:, 1] += dist * torch.sin(angle)
        start[:, 2] = root_pos[:, 2] + torch.empty(n, device=dev).uniform_(-0.15, 0.35)

        # Aim straight at pelvis/torso/head (z = 0.60..1.18 m) so ducking alone can't dodge mid/low shots
        target = root_pos.clone()
        target[:, 0] += torch.empty(n, device=dev).uniform_(-0.05, 0.05)
        target[:, 1] += torch.empty(n, device=dev).uniform_(-0.10, 0.10)
        target[:, 2] = torch.empty(n, device=dev).uniform_(0.60, 1.18)

        tof = dist / shot_spd
        vel = (target - start) / tof.unsqueeze(-1)
        vel[:, 2] += 0.5 * 9.81 * tof  # exact ballistic gravity compensation

        self.pos_w[env_ids] = start
        self.prev_pos_w[env_ids] = start
        self.vel_w[env_ids] = vel
        self.active[env_ids] = True
        self.flight_t[env_ids] = 0.0

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        dt = float(self._env.step_dt)
        if env_ids is None:
            self.just_hit[:] = False
            self.just_dodged[:] = False

            # Count down cooldown and launch new projectiles
            idle = ~self.active
            self.cooldown[idle] -= dt
            ready = idle & (self.cooldown <= 0.0)
            if ready.any():
                self._launch_for(torch.nonzero(ready, as_tuple=False).squeeze(-1))

            # Advance active ballistic projectiles under gravity
            act = self.active.clone()
            if act.any():
                self.prev_pos_w[act] = self.pos_w[act]
                self.vel_w[act, 2] -= 9.81 * dt
                self.pos_w[act] += self.vel_w[act] * dt
                self.flight_t[act] += dt

                # Exact 3D swept-segment distance from [prev_pos_w, pos_w] to each hit body!
                a = self.prev_pos_w[act].unsqueeze(1)  # (M, 1, 3)
                b = self.pos_w[act].unsqueeze(1)       # (M, 1, 3)
                ab = b - a                             # (M, 1, 3)
                ab2 = (ab * ab).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                body_p = self.robot.data.body_link_pos_w[act][:, self.hit_body_ids, :]  # (M, K, 3)
                t_seg = (((body_p - a) * ab).sum(dim=-1, keepdim=True) / ab2).clamp(0.0, 1.0)
                closest = a + t_seg * ab
                min_dist = torch.linalg.norm(body_p - closest, dim=-1).min(dim=-1).values  # (M,)
                hit_mask = min_dist < (PROJ_RADIUS + BODY_HIT_RADIUS)

                act_ids = torch.nonzero(act, as_tuple=False).squeeze(-1)
                if hit_mask.any():
                    hit_ids = act_ids[hit_mask]
                    self.just_hit[hit_ids] = True
                    self.active[hit_ids] = False
                    self.cooldown[hit_ids] = 1.0

                # Check if projectile passed behind robot cleanly without hitting
                root_pos = self.robot.data.root_link_pos_w[act]
                root_quat = self.robot.data.root_link_quat_w[act]
                rel_p_b = quat_apply_inverse(root_quat, self.pos_w[act] - root_pos)
                passed = (~hit_mask) & ((rel_p_b[:, 0] < -0.35) | (self.pos_w[act, 2] < 0.08) | (self.flight_t[act] > 1.2))
                if passed.any():
                    pass_ids = act_ids[passed]
                    self.just_dodged[pass_ids] = True
                    self.active[pass_ids] = False
                    self.cooldown[pass_ids] = torch.empty(len(pass_ids), device=self.device).uniform_(0.7, 1.4)

                # Update rolling dodge rate & auto-advance curriculum 20 -> 25 -> 30 -> 35 -> 40 fps!
                n_h = float(hit_mask.sum().item())
                n_d = float(passed.sum().item())
                if (n_h + n_d) > 0:
                    self.rolling_dodged = 0.96 * self.rolling_dodged + n_d
                    self.rolling_total = 0.96 * self.rolling_total + (n_h + n_d)
                self.stage_steps += 1
                if (
                    self.fixed_fps is None
                    and self.stage < len(SPEED_TIERS_FPS) - 1
                    and self.stage_steps >= 600
                    and self.rolling_total > 100.0
                    and (self.rolling_dodged / max(self.rolling_total, 1e-6)) >= 0.82
                ):
                    self.stage += 1
                    self.stage_steps = 0
                    self.rolling_dodged *= 0.25
                    self.rolling_total *= 0.25

        # Compute 10-dim body-frame observation & predicted miss distance for dense reward
        root_pos = self.robot.data.root_link_pos_w
        root_quat = self.robot.data.root_link_quat_w
        rel_p_b = quat_apply_inverse(root_quat, self.pos_w - root_pos)
        rel_v_b = quat_apply_inverse(root_quat, self.vel_w)

        # Time-to-impact along body -X (approaching when rel_p_b.x > 0 and rel_v_b.x < -0.5)
        approaching = self.active & (rel_p_b[:, 0] > -0.1) & (rel_v_b[:, 0] < -0.5)
        tti_raw = torch.where(approaching, rel_p_b[:, 0] / (-rel_v_b[:, 0]).clamp_min(0.5), torch.ones_like(rel_p_b[:, 0]) * 1.5)
        self.tti = tti_raw.clamp(0.0, 1.5)

        # Predicted impact offset in torso YZ plane at x=0 (with gravity drop)
        pred_y = rel_p_b[:, 1] + rel_v_b[:, 1] * self.tti
        pred_z = (rel_p_b[:, 2] + rel_v_b[:, 2] * self.tti - 0.5 * 9.81 * self.tti * self.tti) - 0.25
        miss_yz = torch.sqrt(pred_y * pred_y + pred_z * pred_z + 1e-6)
        self.pred_miss_dist = torch.where(approaching, miss_yz, torch.ones_like(miss_yz))

        vis = approaching.float().unsqueeze(-1)
        self._cmd_buf[:, 0:1] = vis
        self._cmd_buf[:, 1:4] = (rel_p_b / 8.0).clamp(-2.0, 2.0) * vis
        self._cmd_buf[:, 4:7] = (rel_v_b / 15.0).clamp(-2.0, 2.0) * vis
        self._cmd_buf[:, 7:8] = pred_y.clamp(-2.0, 2.0).unsqueeze(-1) * vis
        self._cmd_buf[:, 8:9] = pred_z.clamp(-2.0, 2.0).unsqueeze(-1) * vis
        self._cmd_buf[:, 9:10] = (self.tti / 1.0).clamp(0.0, 1.5).unsqueeze(-1) * vis

    def _update_metrics(self) -> None:
        rate = self.rolling_dodged / max(self.rolling_total, 1e-6) if self.rolling_total > 1.0 else 0.0
        cur_fps = self.fixed_fps if self.fixed_fps is not None else SPEED_TIERS_FPS[self.stage]
        self.metrics["dodge_rate"][:] = rate
        self.metrics["speed_fps"][:] = cur_fps
        self.metrics["stage"][:] = float(self.stage)


@dataclass(kw_only=True)
class ProjectileDodgeCommandCfg(CommandTermCfg):
    entity_name: str = "robot"

    def build(self, env: ManagerBasedRlEnv) -> ProjectileDodgeCommand:
        return ProjectileDodgeCommand(self, env)


def dodge_clearance_reward(env: ManagerBasedRlEnv, command_name: str = "projectile") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, ProjectileDodgeCommand)
    inc = cmd.active & (cmd.tti < 0.80)
    # Dense reward for moving torso/head out of predicted Nerf Mega dart path (saturates at 0.50m)
    score = (cmd.pred_miss_dist / 0.50).clamp(0.0, 1.0)
    return torch.where(inc, score, torch.zeros_like(score))


def dodge_success_bonus(env: ManagerBasedRlEnv, command_name: str = "projectile") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, ProjectileDodgeCommand)
    return cmd.just_dodged.float()


def dodge_hit_penalty(env: ManagerBasedRlEnv, command_name: str = "projectile") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, ProjectileDodgeCommand)
    return cmd.just_hit.float()


def station_keep_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    disp = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2], dim=-1)
    # Tight area compliance: crisp sidestep/lean dodge & return within 1.0 m station!
    return torch.exp(-2.5 * (disp - 0.35).clamp_min(0.0) ** 2)


def out_of_area_termination(env: ManagerBasedRlEnv, max_disp: float = 1.8, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    disp = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2], dim=-1)
    return disp > max_disp


def stand_height_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Keep pelvis at athletic standing height (~0.74 m), preventing sitting/crouching exploits."""
    robot = env.scene[asset_cfg.name]
    pz = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.exp(-18.0 * (pz - 0.74) ** 2)


def default_pose_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Soft return to athletic standing joint pose between dodges."""
    robot = env.scene[asset_cfg.name]
    err = torch.sum((robot.data.joint_pos - robot.data.default_joint_pos) ** 2, dim=-1)
    return torch.exp(-0.25 * err)


def base_height_low_termination(env: ManagerBasedRlEnv, min_height: float = 0.50, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate immediately if pelvis drops below 0.50 m (forbids sitting/kneeling/falling)."""
    robot = env.scene[asset_cfg.name]
    pz = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return pz < min_height


def projectile_hit_termination(env: ManagerBasedRlEnv, command_name: str = "projectile") -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, ProjectileDodgeCommand)
    return cmd.just_hit


def gndm_fast_dodge_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.episode_length_s = 12.0

    # Replace velocity twist command with ballistic projectile dodge command
    cfg.commands.clear()
    cfg.curriculum.clear()
    cfg.commands["projectile"] = ProjectileDodgeCommandCfg(
        resampling_time_range=(999.0, 999.0),
        entity_name="robot",
    )

    # Update actor & critic command observation to read "projectile" (10-dim)
    for grp in ("actor", "critic"):
        if grp in cfg.observations and "command" in cfg.observations[grp].terms:
            cfg.observations[grp].terms["command"].params["command_name"] = "projectile"

    # Remove all velocity-tracking rewards that referenced "twist"
    for k in list(cfg.rewards.keys()):
        if k in ("track_linear_velocity", "track_angular_velocity", "pose", "air_time", "foot_clearance", "foot_swing_height", "foot_slip", "soft_landing") or cfg.rewards[k].params.get("command_name") == "twist":
            cfg.rewards.pop(k, None)

    # Add dodge + area-compliance rewards
    cfg.rewards["dodge_clearance"] = RewardTermCfg(
        func=dodge_clearance_reward, weight=5.0, params={"command_name": "projectile"}
    )
    cfg.rewards["dodge_success"] = RewardTermCfg(
        func=dodge_success_bonus, weight=25.0, params={"command_name": "projectile"}
    )
    cfg.rewards["dodge_hit"] = RewardTermCfg(
        func=dodge_hit_penalty, weight=-25.0, params={"command_name": "projectile"}
    )
    cfg.rewards["station_keep"] = RewardTermCfg(
        func=station_keep_reward, weight=2.5, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    cfg.rewards["stand_height"] = RewardTermCfg(
        func=stand_height_reward, weight=2.5, params={"asset_cfg": SceneEntityCfg("robot")}
    )
    cfg.rewards["default_pose"] = RewardTermCfg(
        func=default_pose_reward, weight=1.0, params={"asset_cfg": SceneEntityCfg("robot")}
    )

    # Terminate immediately on projectile hit, pelvis < 0.50m, or leaving 1.8m area
    cfg.terminations["projectile_hit"] = TerminationTermCfg(
        func=projectile_hit_termination, params={"command_name": "projectile"}
    )
    cfg.terminations["base_height_low"] = TerminationTermCfg(
        func=base_height_low_termination, params={"min_height": 0.50, "asset_cfg": SceneEntityCfg("robot")}
    )
    cfg.terminations["out_of_area"] = TerminationTermCfg(
        func=out_of_area_termination, params={"max_disp": 1.8, "asset_cfg": SceneEntityCfg("robot")}
    )
    return cfg


def gndm_fast_dodge_ppo_runner_cfg():
    rl = unitree_g1_ppo_runner_cfg()
    rl.experiment_name = "gndm_g1_fast_dodge"
    rl.logger = "tensorboard"
    rl.save_interval = 300
    rl.max_iterations = 2400
    return rl


def register_fast_dodge_tasks(register) -> None:
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    register(
        task_id="GNDM-FastDodge-G1-v0",
        env_cfg=gndm_fast_dodge_env_cfg(play=False),
        play_env_cfg=gndm_fast_dodge_env_cfg(play=True),
        rl_cfg=gndm_fast_dodge_ppo_runner_cfg(),
        runner_cls=VelocityOnPolicyRunner,
    )
