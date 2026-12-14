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

    # Stance height curriculum above local terrain (m):
    #   0.74 m       -> nominal standing / walk / sprint / stairs / ramps
    #   0.50..0.72 m -> tactical crouch-walk (symmetric, mobile)
    #   0.38 m       -> one-knee tactical kneel (right knee planted on ground, stationary aiming)
    height_range: tuple[float, float] = (0.50, 0.74)
    rel_standing_height_envs: float = 0.50  # 50% standing, ~28% crouch-walk, ~22% one-knee kneel
    rel_kneel_envs: float = 0.22
    nominal_stand_height: float = 0.74
    kneel_cmd_height: float = 0.38
    kneel_target_pelvis_height: float = 0.483
    twist_command_name: str = "twist"

    # Upper-body aiming ranges (rad)
    aim_pitch_range: tuple[float, float] = (-0.50, 0.45)  # neg = aim UP, pos = aim DOWN
    aim_yaw_range: tuple[float, float] = (-0.55, 0.55)    # pos = LEFT, neg = RIGHT
    aim_shoulder_ratio: float = 0.72
    aim_waist_pitch_ratio: float = 0.28
    max_waist_pitch_rad: float = 0.22

    # Probability an env holds the C-clamp rifle stance (vs neutral arms for recovery)
    rifle_hold_prob: float = 0.85

    # Cover lean/peek behind obstacles (+1.0 = lean LEFT / -0.24 waist_roll, -1.0 = lean RIGHT / +0.24)
    lean_prob: float = 0.28
    max_lean_waist_roll_rad: float = 0.24

    # Barrier-jump pulses: auto-triggers right before hurdles in terrain_scan + periodic flat jumps
    enable_jump_pulses: bool = True
    always_jump_mode: bool = False  # If True, holds jump_cmd=1.0 constantly (for perceptive hurdling specialist!)
    jump_pulse_duration_s: float = 0.65
    jump_cooldown_range_s: tuple[float, float] = (2.2, 4.6)
    hurdle_jump_refractory_s: float = 1.15
    terrain_sensor_name: str = "terrain_scan"

    # Off-hand (left arm) door-opening / object-manipulation balance DR
    offhand_reach_prob: float = 0.22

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
        self.is_kneel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Cover lean command [-1, +1] (+1 = lean LEFT +Y, -1 = lean RIGHT -Y) & jump pulse [0, 1]
        self._base_height = torch.full((self.num_envs,), cfg.nominal_stand_height, dtype=torch.float32, device=self.device)
        self._base_lean = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.lean_cmd = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
        self.jump_cmd = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
        self._jump_active_rem = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._jump_refractory = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        c_lo, c_hi = cfg.jump_cooldown_range_s
        self._jump_cooldown = c_lo + (c_hi - c_lo) * torch.rand(self.num_envs, device=self.device)
        # Precompute 17x11 terrain_scan ray index masks for hurdle detection (ridge at +0.3..+0.6m, floor past +0.8m)
        self._mid_front_idx = torch.tensor(
            [iy * 17 + ix for iy in range(3, 8) for ix in (11, 12, 13, 14)], dtype=torch.long, device=self.device
        )
        self._far_front_idx = torch.tensor(
            [iy * 17 + 16 for iy in range(3, 8)], dtype=torch.long, device=self.device
        )
        self._under_idx = torch.tensor(
            [iy * 17 + ix for iy in range(4, 7) for ix in (7, 8, 9)], dtype=torch.long, device=self.device
        )

        self.metrics["mean_target_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["kneel_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["lean_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["jump_fraction"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Returns `(num_envs, 4)` tensor: `[target_height, aim_pitch, aim_yaw, rifle_hold]`."""
        return self._cmd_4

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return

        # 1. Sample stance mode: stand | crouch-walk | one-knee tactical kneel
        u = torch.rand(n, device=self.device)
        is_stand = u < self.cfg.rel_standing_height_envs
        is_kneel = (u >= self.cfg.rel_standing_height_envs) & (
            u < (self.cfg.rel_standing_height_envs + self.cfg.rel_kneel_envs)
        )
        h_lo, h_hi = self.cfg.height_range
        h_rand = h_lo + (h_hi - h_lo) * torch.rand(n, device=self.device)
        target_h = torch.where(
            is_stand,
            torch.full((n,), self.cfg.nominal_stand_height, device=self.device),
            torch.where(
                is_kneel,
                torch.full((n,), self.cfg.kneel_cmd_height, device=self.device),
                h_rand,
            ),
        )
        self.is_kneel[env_ids] = is_kneel

        # 2. Sample vertical pitch & horizontal yaw aim angles
        p_lo, p_hi = self.cfg.aim_pitch_range
        y_lo, y_hi = self.cfg.aim_yaw_range
        aim_p = p_lo + (p_hi - p_lo) * torch.rand(n, device=self.device)
        aim_y = y_lo + (y_hi - y_lo) * torch.rand(n, device=self.device)

        # 3. Sample rifle hold flag (always hold rifle while kneeling!)
        hold = ((torch.rand(n, device=self.device) < self.cfg.rifle_hold_prob) | is_kneel).float()

        self._base_height[env_ids] = target_h
        self._cmd_4[env_ids, 0] = target_h
        self._cmd_4[env_ids, 1] = aim_p * hold
        self._cmd_4[env_ids, 2] = aim_y * hold
        self._cmd_4[env_ids, 3] = hold

        # 3b. Sample tactical cover lean/peek command [-1, +1] (+1 = lean LEFT, -1 = lean RIGHT)
        want_lean = torch.rand(n, device=self.device) < self.cfg.lean_prob
        # Mix 60% full digital ±1.0 lean (matches Z/X hold) + 40% continuous [-1, 1] lean
        sign_lean = torch.where(torch.rand(n, device=self.device) < 0.5, torch.ones(n, device=self.device), -torch.ones(n, device=self.device))
        mag_lean = torch.where(torch.rand(n, device=self.device) < 0.60, torch.ones(n, device=self.device), 0.35 + 0.65 * torch.rand(n, device=self.device))
        lean_val = torch.where(want_lean, sign_lean * mag_lean, torch.zeros(n, device=self.device))
        self._base_lean[env_ids] = lean_val
        self.lean_cmd[env_ids, 0] = lean_val

        # 4. Build 17-DOF upper-body joint targets matching runtime gameplay aiming
        base = torch.where(
            hold.unsqueeze(-1) > 0.5,
            self.base_rifle_17.unsqueeze(0).expand(n, -1),
            self.default_upper_17.unsqueeze(0).expand(n, -1),
        ).clone()

        # Apply horizontal aim -> waist_yaw (index 0)
        base[:, 0] = torch.clamp(base[:, 0] + aim_y * hold, -0.65, 0.65)
        # Apply cover lean -> waist_roll (index 1): +lean = LEFT (+Y) -> negative waist_roll (-0.32 rad)
        base[:, 1] = -self.cfg.max_lean_waist_roll_rad * lean_val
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

        # 5. Off-hand left-arm reach DR (~14% of envs extend left arm as if opening doors/pushing objects!)
        want_offhand = (torch.rand(n, device=self.device) < self.cfg.offhand_reach_prob) & (hold > 0.5)
        if torch.any(want_offhand):
            m_off = int(want_offhand.sum().item())
            l_reach = torch.zeros(m_off, 7, device=self.device)
            l_reach[:, 0] = -1.55 + 1.00 * torch.rand(m_off, device=self.device)  # left_shoulder_pitch (forward/up)
            l_reach[:, 1] = 0.05 + 0.70 * torch.rand(m_off, device=self.device)   # left_shoulder_roll (outward)
            l_reach[:, 2] = -0.40 + 1.00 * torch.rand(m_off, device=self.device)  # left_shoulder_yaw
            l_reach[:, 3] = 0.05 + 0.60 * torch.rand(m_off, device=self.device)   # left_elbow (extended)
            base[want_offhand, 3:10] = l_reach

        self.upper_target_17[env_ids] = base

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        del env_ids
        dt = float(self._env.step_dt)

        # Advance barrier-synchronized + periodic jump pulses on non-kneeling envs
        if self.cfg.always_jump_mode:
            self.jump_cmd[:, 0] = (~self.is_kneel).float()
        elif self.cfg.enable_jump_pulses:
            was_jumping = self._jump_active_rem > 0.0
            self._jump_active_rem = torch.clamp(self._jump_active_rem - dt, min=0.0)
            self._jump_refractory = torch.clamp(self._jump_refractory - dt, min=0.0)
            not_jumping = self._jump_active_rem <= 0.0
            eligible = not_jumping & (~self.is_kneel)
            self._jump_cooldown = torch.where(eligible, self._jump_cooldown - dt, self._jump_cooldown)
            timer_trigger = eligible & (self._jump_cooldown <= 0.0)

            # Auto-detect approaching hurdles in terrain_scan (ridge > +11 cm at x=+0.3..0.6 m, flat floor past x=+0.8 m)
            hurdle_trigger = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if self.cfg.terrain_sensor_name in self._env.scene.sensors:
                ts = self._env.scene[self.cfg.terrain_sensor_name]
                hits_z = ts.data.hit_pos_w[:, :, 2]  # (N, 187)
                if hits_z.shape[1] == 187:
                    floor_z = torch.median(hits_z[:, self._under_idx], dim=1).values
                    ridge_h = torch.max(hits_z[:, self._mid_front_idx], dim=1).values - floor_z
                    far_h = torch.min(hits_z[:, self._far_front_idx], dim=1).values - floor_z
                    hurdle_ahead = (ridge_h > 0.09) & (ridge_h < 0.55) & (far_h < 0.06)
                    hurdle_trigger = eligible & (self._jump_refractory <= 0.0) & hurdle_ahead

            trigger = timer_trigger | hurdle_trigger
            if torch.any(trigger):
                self._jump_active_rem = torch.where(
                    trigger,
                    torch.full_like(self._jump_active_rem, self.cfg.jump_pulse_duration_s),
                    self._jump_active_rem,
                )
                self._jump_refractory = torch.where(
                    trigger,
                    torch.full_like(self._jump_refractory, self.cfg.jump_pulse_duration_s + self.cfg.hurdle_jump_refractory_s),
                    self._jump_refractory,
                )
                c_lo, c_hi = self.cfg.jump_cooldown_range_s
                new_cd = c_lo + (c_hi - c_lo) * torch.rand(self.num_envs, device=self.device)
                self._jump_cooldown = torch.where(trigger, new_cd, self._jump_cooldown)

            # Cancel jump immediately if env switched to kneel
            self._jump_active_rem = torch.where(self.is_kneel, torch.zeros_like(self._jump_active_rem), self._jump_active_rem)
            is_jump = self._jump_active_rem > 0.0
            self.jump_cmd[:, 0] = is_jump.float()

            # During jump pulse, force nominal standing height & neutral waist_roll for clean takeoff;
            # restore base height & base lean when jump finishes
            changed = is_jump | was_jumping
            if torch.any(changed):
                self._cmd_4[:, 0] = torch.where(
                    is_jump,
                    torch.full_like(self._base_height, self.cfg.nominal_stand_height),
                    self._base_height,
                )
                eff_lean = torch.where(is_jump, torch.zeros_like(self._base_lean), self._base_lean)
                self.lean_cmd[:, 0] = eff_lean
                self.upper_target_17[:, 1] = -self.cfg.max_lean_waist_roll_rad * eff_lean

        # Keep twist velocity zeroed on kneeling envs so gait/foot-swing terms auto-mute
        # and G1 focuses cleanly on planting the right knee while aiming & firing!
        if torch.any(self.is_kneel) and self.cfg.twist_command_name in self._env.command_manager.active_terms:
            twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
            if hasattr(twist, "vel_command_b"):
                twist.vel_command_b.masked_fill_(self.is_kneel.unsqueeze(-1), 0.0)

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        """Resample commands & apply Reference State Initialization (RSI) on ~60% of kneeling resets."""
        extras = super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]
        else:
            ids = env_ids
        if len(ids) == 0:
            return extras

        # Reset jump timers on newly-reset envs so episodes never start mid-jump
        self._jump_active_rem[ids] = 0.0
        self._jump_refractory[ids] = 0.35
        self.jump_cmd[ids, 0] = 1.0 if self.cfg.always_jump_mode else 0.0
        c_lo, c_hi = self.cfg.jump_cooldown_range_s
        self._jump_cooldown[ids] = 0.6 + (c_hi - 0.6) * torch.rand(len(ids), device=self.device)

        # Zero twist velocity on all freshly-reset kneeling envs
        kneel_reset_ids = ids[self.is_kneel[ids]]
        if len(kneel_reset_ids) == 0:
            return extras
        if self.cfg.twist_command_name in self._env.command_manager.active_terms:
            twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
            if hasattr(twist, "vel_command_b"):
                twist.vel_command_b[kneel_reset_ids] = 0.0

        # 60% of kneeling resets spawn directly in the exact 3-point ground-flush kneel (RSI),
        # while 40% start standing so PPO practices BOTH Drop-to-Kneel AND Hold/Stand-Up!
        rsi_mask = torch.rand(len(kneel_reset_ids), device=self.device) < 0.60
        k_ids = kneel_reset_ids[rsi_mask]
        m = len(k_ids)
        if m == 0:
            return extras

        from .tactical_rewards import KNEEL_LEG_12_POSE

        free_adr = self.robot.indexing.free_joint_q_adr
        root_pose = self._env.sim.data.qpos[k_ids][:, free_adr].clone()
        root_pose[:, 2] -= 0.275
        self.robot.write_root_link_pose_to_sim(root_pose, env_ids=k_ids)
        self.robot.write_root_link_velocity_to_sim(torch.zeros(m, 6, device=self.device), env_ids=k_ids)

        j_adr = self.robot.indexing.joint_q_adr
        q_full = self._env.sim.data.qpos[k_ids][:, j_adr].clone()
        if not hasattr(self.robot, "_gndm_kneel_rsi_12"):
            self.robot._gndm_kneel_rsi_12 = torch.tensor(  # type: ignore[attr-defined]
                KNEEL_LEG_12_POSE, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        noise = (torch.rand(m, 12, device=self.device) - 0.5) * 0.06
        q_full[:, :12] = self.robot._gndm_kneel_rsi_12 + noise  # type: ignore[attr-defined]
        q_full[:, self.upper_joint_ids] = self.upper_target_17[k_ids]
        self.robot.write_joint_state_to_sim(q_full, torch.zeros_like(q_full), env_ids=k_ids)
        return extras

    def _update_metrics(self) -> None:
        self.metrics["mean_target_height"][:] = self._cmd_4[:, 0]
        self.metrics["mean_abs_aim_pitch"][:] = torch.abs(self._cmd_4[:, 1])
        self.metrics["mean_abs_aim_yaw"][:] = torch.abs(self._cmd_4[:, 2])
        self.metrics["kneel_fraction"][:] = self.is_kneel.float()
        self.metrics["lean_fraction"][:] = (torch.abs(self.lean_cmd[:, 0]) > 0.1).float()
        self.metrics["jump_fraction"][:] = self.jump_cmd[:, 0]
