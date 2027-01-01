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
DEFAULT_RIFLE_POSE_YAML = REPO_ROOT / "sim" / "weapons" / "configs" / "halo_ce_magnum_2h_pose.yaml"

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
    # Multi-weapon holds: extra upper-body poses (sim/weapons/configs/<id>_pose.yaml, `joint_angles:`). On every
    # resample a held-rifle env keeps the base pose with prob `weapon_base_prob`, else takes a random one of these.
    weapon_pose_yamls: tuple[str, ...] = ()
    weapon_base_prob: float = 1.0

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

    # ---- v2 (GNDM-Paintball-Decoupled-G1-v2) extensions. All default OFF so v0 behaviour is unchanged. ----
    # Distinct CROUCH (feet planted, ~0.57 m pelvis, torso pitched forward, can crouch-RUN) vs one-knee
    # KNEEL (right shank on the ground, ~0.43 m pelvis), plus a high-speed SPRINT mode up to ~4 m/s.
    v2_modes: bool = False
    crouch_height_range: tuple[float, float] = (0.54, 0.66)
    stand_min_height: float = 0.70  # cmd >= this -> "standing" posture class
    # Sprint mode (standing envs on sprint-safe terrain types): forward command up to an adaptive max
    sprint_prob: float = 0.40
    sprint_min_speed: float = 1.8
    sprint_max_init: float = 2.2
    sprint_max_cap: float = 4.3
    sprint_curriculum_up: float = 0.10
    sprint_curriculum_down: float = 0.05
    sprint_curriculum_rel_err_up: float = 0.14
    sprint_curriculum_rel_err_down: float = 0.30
    sprint_curriculum_fall_max: float = 0.08
    sprint_curriculum_interval_steps: int = 2400
    # Optional JSON file re-read at every curriculum check for live tuning without restarting training:
    #   {"rel_err_up": .., "rel_err_down": .., "fall_max": .., "up": .., "sprint_max": .., "cap": ..}
    sprint_curriculum_override_path: str | None = None
    sprint_terrain_types: tuple[str, ...] = ("flat", "hf_pyramid_slope", "hf_pyramid_slope_inv")
    sprint_heading_gain: float = 1.2
    sprint_max_yaw_rate: float = 1.0
    sprint_tuck_shoulder: float = 0.14
    sprint_tuck_elbow: float = 0.10
    # Crouch-run mode (crouch envs on sprint-safe terrain): fast tactical crouch-run
    crouch_run_prob: float = 0.45
    crouch_run_speed_range: tuple[float, float] = (0.8, 2.1)
    # Remaining crouch envs: share holding a STATIC crouch (aim, feet planted) / pure crouch STRAFE
    crouch_static_prob: float = 0.35
    crouch_strafe_prob: float = 0.20
    crouch_strafe_speed_range: tuple[float, float] = (0.25, 0.5)
    # Torso pitched forward while crouched: extra waist_pitch scaled by crouch depth, shoulders compensate
    crouch_waist_pitch_rad: float = 0.12
    # Deployment-matched command slew (router `cmd_slew_rate`) applied to commanded vx/vy (m/s^2)
    cmd_slew_rate: float = 3.5
    # Reference State Initialization
    kneel_rsi_pose: tuple[float, ...] | None = None
    kneel_rsi_root_drop: float = 0.275
    kneel_rsi_prob: float = 0.60
    crouch_rsi_pose: tuple[float, ...] | None = None
    crouch_rsi_prob: float = 0.35
    crouch_rsi_root_drop: float = 0.18
    # v2 fix round: aim extremes, turn-in-place under aim, zig-zag heading in crouch-run / sprint
    aim_extreme_prob: float = 0.0           # share of samples snapped near the aim limits
    aim_extreme_prob_static: float = 0.0    # same, for idle-ish envs (stand non-sprint / static crouch / turn / kneel)
    aim_extreme_pitch: tuple[float, float] = (-0.64, 0.50)
    aim_extreme_yaw: float = 0.53
    turn_in_place_prob: float = 0.0         # standing / static-crouch envs: vx=vy=0, |wz| in turn_in_place_wz
    turn_in_place_wz: tuple[float, float] = (0.25, 0.95)
    mode_heading_jitter_crouch_run: float = 0.0  # max |heading offset| (rad) re-drawn every mode_heading_period_s
    mode_heading_jitter_sprint: float = 0.0
    mode_heading_period_s: tuple[float, float] = (1.2, 3.0)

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
        lib = [base_rifle] + [_load_rifle_upper_17(Path(p)) for p in cfg.weapon_pose_yamls]
        self.weapon_pose_lib = torch.tensor(lib, dtype=torch.float32, device=self.device)  # [W, 17], row 0 = base
        self.weapon_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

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

        # v2 mode state
        self.is_sprint = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.is_crouch_run = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._mode_speed = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._fixed_vel = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.is_fixed_vel = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._mode_heading = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._mode_base_heading = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._mode_head_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.is_turn_place = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._turn_wz = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._vel_cur = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self._vel_raw = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self._vel_written = torch.full((self.num_envs, 2), float("nan"), dtype=torch.float32, device=self.device)
        self.sprint_max = float(cfg.sprint_max_init)
        self._sp_err_sum = 0.0
        self._sp_err_n = 0.0
        self._sp_falls = 0.0
        self._sp_resets = 0.0
        self._sp_steps = 0
        self._sprint_type_ids: torch.Tensor | None = None
        if cfg.v2_modes:
            terrain = getattr(env.scene, "terrain", None)
            tgen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
            if terrain is not None and tgen is not None and getattr(terrain, "terrain_types", None) is not None:
                names = list(tgen.sub_terrains.keys())
                ids = [i for i, n in enumerate(names) if n in cfg.sprint_terrain_types]
                self._sprint_type_ids = torch.tensor(ids, dtype=torch.long, device=self.device)

        self.metrics["mean_target_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mean_abs_aim_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["kneel_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["lean_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["jump_fraction"] = torch.zeros(self.num_envs, device=self.device)
        if cfg.v2_modes:
            self.metrics["sprint_fraction"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics["crouch_run_fraction"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics["sprint_max"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics["sprint_cmd_speed"] = torch.zeros(self.num_envs, device=self.device)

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
        h_lo, h_hi = self.cfg.crouch_height_range if self.cfg.v2_modes else self.cfg.height_range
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
        def _extreme_aims() -> tuple[torch.Tensor, torch.Tensor]:
            ep_lo, ep_hi = self.cfg.aim_extreme_pitch
            up_ = ep_lo + 0.14 * torch.rand(n, device=self.device)
            dn_ = ep_hi - 0.12 * torch.rand(n, device=self.device)
            any_ = ep_lo + (ep_hi - ep_lo) * torch.rand(n, device=self.device)
            r_ = torch.rand(n, device=self.device)
            p_ = torch.where(r_ < 0.4, up_, torch.where(r_ < 0.7, dn_, any_))
            sg_ = torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)
            y_ = sg_ * (self.cfg.aim_extreme_yaw - 0.10 * torch.rand(n, device=self.device))
            return p_, y_

        if self.cfg.aim_extreme_prob > 0.0:
            ext = torch.rand(n, device=self.device) < self.cfg.aim_extreme_prob
            ep_lo, ep_hi = self.cfg.aim_extreme_pitch
            # pitch: 40% near the UP limit, 30% near the DOWN limit, 30% anywhere in the extended range
            up = ep_lo + 0.14 * torch.rand(n, device=self.device)
            dn = ep_hi - 0.12 * torch.rand(n, device=self.device)
            anyp = ep_lo + (ep_hi - ep_lo) * torch.rand(n, device=self.device)
            r = torch.rand(n, device=self.device)
            ext_p = torch.where(r < 0.4, up, torch.where(r < 0.7, dn, anyp))
            sgn = torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)
            ext_y = sgn * (self.cfg.aim_extreme_yaw - 0.10 * torch.rand(n, device=self.device))
            ext_y = torch.where(torch.rand(n, device=self.device) < 0.2, aim_y, ext_y)
            aim_p = torch.where(ext, ext_p, aim_p)
            aim_y = torch.where(ext, ext_y, aim_y)

        # 2b. v2: sprint (standing) / crouch-run (crouch) modes on sprint-safe terrain types
        sprint_m = torch.zeros(n, dtype=torch.bool, device=self.device)
        crun_m = torch.zeros(n, dtype=torch.bool, device=self.device)
        if self.cfg.v2_modes:
            safe = torch.ones(n, dtype=torch.bool, device=self.device)
            if self._sprint_type_ids is not None:
                tt = self._env.scene.terrain.terrain_types[env_ids]
                safe = torch.isin(tt, self._sprint_type_ids)
            is_crouch = (~is_stand) & (~is_kneel)
            sprint_m = is_stand & safe & (torch.rand(n, device=self.device) < self.cfg.sprint_prob)
            crun_m = is_crouch & safe & (torch.rand(n, device=self.device) < self.cfg.crouch_run_prob)
            # Sprint speed: 50% from the curriculum frontier band, 50% uniform over [min, max]
            smax = max(self.sprint_max, self.cfg.sprint_min_speed + 0.1)
            frontier = torch.rand(n, device=self.device) < 0.5
            lo = torch.where(frontier, torch.full((n,), max(self.cfg.sprint_min_speed, smax - 0.6), device=self.device),
                             torch.full((n,), self.cfg.sprint_min_speed, device=self.device))
            sp = lo + (smax - lo) * torch.rand(n, device=self.device)
            c_lo, c_hi = self.cfg.crouch_run_speed_range
            cs = c_lo + (c_hi - c_lo) * torch.rand(n, device=self.device)
            self._mode_speed[env_ids] = torch.where(sprint_m, sp, torch.where(crun_m, cs, torch.zeros_like(sp)))
            # Align the dash with the terrain column (world +-x) so sprints stay on sprint-safe tiles
            hd = self.robot.data.heading_w[env_ids]
            base = torch.where(torch.cos(hd) >= 0.0, torch.zeros_like(hd), torch.full_like(hd, torch.pi))
            self._mode_heading[env_ids] = base + (torch.rand(n, device=self.device) - 0.5) * 0.6
            self._mode_base_heading[env_ids] = base
            p_lo, p_hi = self.cfg.mode_heading_period_s
            self._mode_head_timer[env_ids] = p_lo + (p_hi - p_lo) * torch.rand(n, device=self.device)
        self.is_sprint[env_ids] = sprint_m
        self.is_crouch_run[env_ids] = crun_m
        if self.cfg.v2_modes:
            # Static crouch (aim with planted feet) / pure lateral crouch strafe for the remaining crouch envs
            u2 = torch.rand(n, device=self.device)
            rest = (~is_stand) & (~is_kneel) & (~crun_m)
            c_static = rest & (u2 < self.cfg.crouch_static_prob)
            c_strafe = rest & (u2 >= self.cfg.crouch_static_prob) & (u2 < self.cfg.crouch_static_prob + self.cfg.crouch_strafe_prob)
            s_lo, s_hi = self.cfg.crouch_strafe_speed_range
            vy = (s_lo + (s_hi - s_lo) * torch.rand(n, device=self.device)) * torch.where(
                torch.rand(n, device=self.device) < 0.5, 1.0, -1.0
            )
            fv = torch.zeros(n, 2, device=self.device)
            fv[:, 1] = torch.where(c_strafe, vy, torch.zeros_like(vy))
            # Turn-in-place (aiming while pivoting): standing non-sprint envs + static crouch envs
            tp = ((is_stand & (~sprint_m)) | c_static) & (torch.rand(n, device=self.device) < self.cfg.turn_in_place_prob)
            w_lo, w_hi = self.cfg.turn_in_place_wz
            wz = (w_lo + (w_hi - w_lo) * torch.rand(n, device=self.device)) * torch.where(
                torch.rand(n, device=self.device) < 0.5, 1.0, -1.0
            )
            fv[tp] = 0.0
            self._fixed_vel[env_ids] = fv
            self.is_fixed_vel[env_ids] = c_static | c_strafe | tp
            self.is_turn_place[env_ids] = tp
            if self.cfg.aim_extreme_prob_static > 0.0:
                static = (is_stand & (~sprint_m)) | c_static | is_kneel
                ext_s = static & (torch.rand(n, device=self.device) < self.cfg.aim_extreme_prob_static)
                ps, ys = _extreme_aims()
                aim_p = torch.where(ext_s, ps, aim_p)
                aim_y = torch.where(ext_s, ys, aim_y)
            self._turn_wz[env_ids] = torch.where(tp, wz, torch.zeros_like(wz))

        # 3. Sample rifle hold flag (always hold rifle while kneeling!)
        hold = ((torch.rand(n, device=self.device) < self.cfg.rifle_hold_prob) | is_kneel).float()
        if self.cfg.v2_modes:
            hold = torch.where(sprint_m | crun_m, torch.ones_like(hold), hold)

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
        if self.weapon_pose_lib.shape[0] > 1:
            nw = self.weapon_pose_lib.shape[0] - 1
            alt = torch.randint(1, nw + 1, (n,), device=self.device)
            keep = torch.rand(n, device=self.device) < self.cfg.weapon_base_prob
            self.weapon_idx[env_ids] = torch.where(keep, torch.zeros_like(alt), alt)
        rifle_rows = self.weapon_pose_lib[self.weapon_idx[env_ids]]
        base = torch.where(
            hold.unsqueeze(-1) > 0.5,
            rifle_rows,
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
        if self.cfg.v2_modes:
            # Crouch: torso pitched forward via waist_pitch (scaled by crouch depth), shoulders keep barrel level
            depth = torch.clamp(
                (self.cfg.nominal_stand_height - target_h) / max(self.cfg.nominal_stand_height - 0.57, 1e-3), 0.0, 1.0
            ) * (~is_kneel).float() * hold
            cw = self.cfg.crouch_waist_pitch_rad * depth
            base[:, 2] = base[:, 2] + cw
            sh = sh - cw
            # Sprint low-ready tuck (matches StairPolicyRouter sprint tuck)
            tuck = sprint_m.float() * hold
            sh = sh + self.cfg.sprint_tuck_shoulder * tuck
            base[:, 6] = base[:, 6] + self.cfg.sprint_tuck_elbow * tuck
            base[:, 13] = base[:, 13] + self.cfg.sprint_tuck_elbow * tuck
        base[:, 3] = torch.clamp(base[:, 3] + sh, -2.2, 0.7)   # left_shoulder_pitch
        base[:, 10] = torch.clamp(base[:, 10] + sh, -2.2, 0.7)  # right_shoulder_pitch

        # 5. Off-hand left-arm reach DR (~14% of envs extend left arm as if opening doors/pushing objects!)
        want_offhand = (torch.rand(n, device=self.device) < self.cfg.offhand_reach_prob) & (hold > 0.5) & (~sprint_m)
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
            if self.cfg.v2_modes:
                # No random flat-ground jump pulses mid-sprint / crouch-run (Space is never auto-pressed in game)
                timer_trigger = timer_trigger & (~(self.is_sprint | self.is_crouch_run))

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

        if self.cfg.v2_modes and self.cfg.twist_command_name in self._env.command_manager.active_terms:
            self._update_v2_velocity(dt)

        # Keep twist velocity zeroed on kneeling envs so gait/foot-swing terms auto-mute
        # and G1 focuses cleanly on planting the right knee while aiming & firing!
        if torch.any(self.is_kneel) and self.cfg.twist_command_name in self._env.command_manager.active_terms:
            twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
            if hasattr(twist, "vel_command_b"):
                twist.vel_command_b.masked_fill_(self.is_kneel.unsqueeze(-1), 0.0)

    def _update_v2_velocity(self, dt: float) -> None:
        """Override twist vx/vy for sprint & crouch-run modes; slew-limit all commanded vx/vy like deployment."""
        twist = self._env.command_manager.get_term(self.cfg.twist_command_name)
        if not hasattr(twist, "vel_command_b"):
            return
        cmd = twist.vel_command_b
        cur_xy = cmd[:, :2]
        # Detect fresh samples written by the twist term since our last write -> remember as raw targets
        fresh = torch.isnan(self._vel_written) | (cur_xy != self._vel_written)
        self._vel_raw = torch.where(fresh, cur_xy, self._vel_raw)
        mode = self.is_sprint | self.is_crouch_run
        desired = self._vel_raw.clone()
        desired[:, 0] = torch.where(mode, self._mode_speed, desired[:, 0])
        desired[:, 1] = torch.where(mode, torch.zeros_like(desired[:, 1]), desired[:, 1])
        desired = torch.where(self.is_fixed_vel.unsqueeze(-1), self._fixed_vel, desired)
        desired = torch.where(self.is_kneel.unsqueeze(-1), torch.zeros_like(desired), desired)
        step = self.cfg.cmd_slew_rate * dt
        self._vel_cur = self._vel_cur + torch.clamp(desired - self._vel_cur, -step, step)
        cmd[:, :2] = self._vel_cur
        self._vel_written = self._vel_cur.clone()
        if torch.any(self.is_turn_place):
            cmd[:, 2] = torch.where(self.is_turn_place, self._turn_wz, cmd[:, 2])
        jit_c, jit_s = self.cfg.mode_heading_jitter_crouch_run, self.cfg.mode_heading_jitter_sprint
        if (jit_c > 0.0 or jit_s > 0.0) and torch.any(mode):
            # zig-zag: re-draw the dash heading around the terrain-aligned axis every 1.2-3 s
            self._mode_head_timer = self._mode_head_timer - dt
            due = mode & (self._mode_head_timer <= 0.0)
            if torch.any(due):
                lim = torch.where(self.is_crouch_run, torch.full_like(self._mode_heading, jit_c),
                                  torch.full_like(self._mode_heading, jit_s))
                off = (2.0 * torch.rand_like(self._mode_heading) - 1.0) * lim
                self._mode_heading = torch.where(due, self._mode_base_heading + off, self._mode_heading)
                p_lo, p_hi = self.cfg.mode_heading_period_s
                self._mode_head_timer = torch.where(
                    due, p_lo + (p_hi - p_lo) * torch.rand_like(self._mode_head_timer), self._mode_head_timer
                )
        if torch.any(mode):
            hd = self.robot.data.heading_w
            err = torch.atan2(torch.sin(self._mode_heading - hd), torch.cos(self._mode_heading - hd))
            wz = torch.clamp(self.cfg.sprint_heading_gain * err, -self.cfg.sprint_max_yaw_rate, self.cfg.sprint_max_yaw_rate)
            cmd[:, 2] = torch.where(mode, wz, cmd[:, 2])

        # Adaptive sprint-speed curriculum (tracking error of settled sprint envs + sprint fall rate)
        settled = self.is_sprint & (torch.abs(self._vel_cur[:, 0] - self._mode_speed) < 0.05) & (self._mode_speed > 0.5)
        if torch.any(settled):
            hd_now = self.robot.data.heading_w
            h_err = torch.atan2(torch.sin(self._mode_heading - hd_now), torch.cos(self._mode_heading - hd_now))
            settled = settled & (torch.abs(h_err) < 0.3)  # judge straight-line running only (not mid-turn)
        if torch.any(settled):
            vx = self.robot.data.root_link_lin_vel_b[:, 0]
            # Speed SHORTFALL only (overshoot does not block the curriculum)
            rel = torch.clamp(self._mode_speed - vx, min=0.0) / torch.clamp(self._mode_speed, min=0.5)
            self._sp_err_sum += float(rel[settled].sum().item())
            self._sp_err_n += float(settled.sum().item())
        self._sp_steps += 1
        if self._sp_steps >= self.cfg.sprint_curriculum_interval_steps and self._sp_err_n > 100:
            mean_err = self._sp_err_sum / self._sp_err_n
            fall_rate = self._sp_falls / max(self._sp_resets, 1.0)
            ov: dict = {}
            if self.cfg.sprint_curriculum_override_path:
                try:
                    import json
                    from pathlib import Path as _P

                    _p = _P(self.cfg.sprint_curriculum_override_path)
                    if _p.exists():
                        ov = json.loads(_p.read_text())
                except Exception as exc:  # noqa: BLE001
                    print(f"[GNDM-v2] curriculum override read failed: {exc}", flush=True)
            err_up = float(ov.get("rel_err_up", self.cfg.sprint_curriculum_rel_err_up))
            err_dn = float(ov.get("rel_err_down", self.cfg.sprint_curriculum_rel_err_down))
            fall_max = float(ov.get("fall_max", self.cfg.sprint_curriculum_fall_max))
            up = float(ov.get("up", self.cfg.sprint_curriculum_up))
            cap = float(ov.get("cap", self.cfg.sprint_max_cap))
            if "sprint_max" in ov and abs(float(ov["sprint_max"]) - getattr(self, "_ov_forced", -1.0)) > 1e-6:
                self._ov_forced = float(ov["sprint_max"])
                self.sprint_max = self._ov_forced
            if mean_err < err_up and fall_rate < fall_max:
                self.sprint_max = min(cap, self.sprint_max + up)
            elif mean_err > err_dn or fall_rate > min(0.9, 1.7 * fall_max):
                self.sprint_max = max(self.cfg.sprint_max_init, self.sprint_max - self.cfg.sprint_curriculum_down)
            print(
                f"[GNDM-v2] sprint curriculum: rel_err={mean_err:.3f} sprint_fall_rate={fall_rate:.3f} "
                f"-> sprint_max={self.sprint_max:.2f} m/s",
                flush=True,
            )
            self._sp_err_sum = self._sp_err_n = self._sp_falls = self._sp_resets = 0.0
            self._sp_steps = 0

    def _write_rsi_pose(self, ids: torch.Tensor, pose12: tuple[float, ...], root_drop: float, attr: str) -> None:
        m = len(ids)
        if m == 0:
            return
        free_adr = self.robot.indexing.free_joint_q_adr
        root_pose = self._env.sim.data.qpos[ids][:, free_adr].clone()
        root_pose[:, 2] -= root_drop
        self.robot.write_root_link_pose_to_sim(root_pose, env_ids=ids)
        self.robot.write_root_link_velocity_to_sim(torch.zeros(m, 6, device=self.device), env_ids=ids)
        j_adr = self.robot.indexing.joint_q_adr
        q_full = self._env.sim.data.qpos[ids][:, j_adr].clone()
        if not hasattr(self.robot, attr):
            setattr(self.robot, attr, torch.tensor(pose12, dtype=torch.float32, device=self.device).unsqueeze(0))
        noise = (torch.rand(m, 12, device=self.device) - 0.5) * 0.06
        q_full[:, :12] = getattr(self.robot, attr) + noise
        q_full[:, self.upper_joint_ids] = self.upper_target_17[ids]
        self.robot.write_joint_state_to_sim(q_full, torch.zeros_like(q_full), env_ids=ids)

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

        if self.cfg.v2_modes:
            # Sprint fall bookkeeping for the adaptive curriculum (terminated = fell, not time-out)
            tm = getattr(self._env, "termination_manager", None)
            if tm is not None and self._env.common_step_counter > 0:
                sp_ids = ids[self.is_sprint[ids]]
                if len(sp_ids) > 0:
                    self._sp_resets += float(len(sp_ids))
                    self._sp_falls += float(tm.terminated[sp_ids].float().sum().item())
            self._vel_cur[ids] = 0.0
            self._vel_written[ids] = float("nan")
            # Crouch RSI: some crouch resets spawn directly in the planted-feet crouch
            if self.cfg.crouch_rsi_pose is not None:
                is_cr = (~self.is_kneel[ids]) & (self._base_height[ids] < self.cfg.stand_min_height)
                cr_ids = ids[is_cr & (torch.rand(len(ids), device=self.device) < self.cfg.crouch_rsi_prob)]
                self._write_rsi_pose(cr_ids, self.cfg.crouch_rsi_pose, self.cfg.crouch_rsi_root_drop, "_gndm_crouch_rsi_12")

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
        rsi_mask = torch.rand(len(kneel_reset_ids), device=self.device) < self.cfg.kneel_rsi_prob
        k_ids = kneel_reset_ids[rsi_mask]
        m = len(k_ids)
        if m == 0:
            return extras
        if self.cfg.kneel_rsi_pose is not None:
            self._write_rsi_pose(k_ids, self.cfg.kneel_rsi_pose, self.cfg.kneel_rsi_root_drop, "_gndm_kneel_rsi_v2_12")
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
        if self.cfg.v2_modes:
            self.metrics["sprint_fraction"][:] = self.is_sprint.float()
            self.metrics["crouch_run_fraction"][:] = self.is_crouch_run.float()
            self.metrics["sprint_max"][:] = self.sprint_max
            self.metrics["sprint_cmd_speed"][:] = self._mode_speed * self.is_sprint.float()
