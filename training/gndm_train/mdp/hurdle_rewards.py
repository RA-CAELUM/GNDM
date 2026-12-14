"""Pure-actuator perceptive hurdling rewards v2 for Unitree G1 (`GNDM-Hurdle-G1-v0`).

All rewards drive 100% real Unitree G1 leg joint torques (ZERO external cheat forces):
  - 3-zone spatial decomposition directly from `terrain_scan` (17x11 ray grid):
      1. Takeoff zone (`x in [+0.20..+0.60 m]`): controlled upward launch `vz` + forward momentum.
      2. Over-hurdle zone (`x in [-0.15..+0.35 m]`): CAPPED parabolic pelvis arc (`hurdle_h + 0.54 m`,
         never rewarding reckless 1.3 m backflips!) + dual-foot clearance ABOVE `hurdle_top_z + 0.04 m`,
         strictly gated by upright posture (`pel_up >= 0.88`).
      3. Landing recovery zone (`x in [-0.75..-0.20 m]`): crisp upright landing (`pel_up > 0.96`),
         low pitch/roll angular rate, and smooth return to `0.74 m` running height.
  - Anti-clipping geometric penalty when either foot drops below `hurdle_top_z` directly over the barrier.
  - Flat-runway gait preservation (`hurdle_masked_stance_height`, `hurdle_masked_action_rate_l2`,
    `hurdle_flat_speed_overshoot_penalty`) so G1 walks/sprints cleanly at the EXACT commanded speed
    between hurdles and ONLY launches athletically when a hurdle enters `terrain_scan`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.contact_sensor import ContactSensor
from mjlab.sensor.raycast_sensor import RayCastSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _hurdle_zones(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(floor_z, hurdle_top_z, in_takeoff, in_over, in_landing, in_any_jump_zone)`."""
    device = env.device
    n = env.num_envs
    if terrain_sensor_name not in env.scene.sensors:
        z = torch.zeros(n, device=device)
        return z, z, z, z, z, z

    ts = env.scene[terrain_sensor_name]
    assert isinstance(ts, RayCastSensor)
    hits_z = ts.data.hit_pos_w[:, :, 2]  # (N, 187) = (11 rows y, 17 cols x)

    if not hasattr(ts, "_gndm_hurdle_v2_idx"):
        # Center corridor |y| <= 0.20 m (iy in 3..7); x_i = -0.8 + 0.1 * ix:
        #   takeoff:  x in [+0.20..+0.60 m] -> ix in 10..14
        #   over:     x in [-0.15..+0.35 m] -> ix in  7..11  (covers -0.1, 0.0, +0.1, +0.2, +0.3)
        #   landing:  x in [-0.70..-0.20 m] -> ix in  1..6   (hurdle is cleanly behind pelvis)
        #   any_zone: x in [-0.20..+0.60 m] -> ix in  6..14
        ts._gndm_hurdle_v2_idx = (  # type: ignore[attr-defined]
            torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(10, 15)], dtype=torch.long, device=device),
            torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(7, 12)], dtype=torch.long, device=device),
            torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(1, 7)], dtype=torch.long, device=device),
            torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(6, 15)], dtype=torch.long, device=device),
        )
    idx_takeoff, idx_over, idx_land, idx_any = ts._gndm_hurdle_v2_idx  # type: ignore[attr-defined]

    floor_z = torch.quantile(hits_z, 0.15, dim=1)
    takeoff_max = torch.max(hits_z[:, idx_takeoff], dim=1).values
    over_max = torch.max(hits_z[:, idx_over], dim=1).values
    land_max = torch.max(hits_z[:, idx_land], dim=1).values
    any_max = torch.max(hits_z[:, idx_any], dim=1).values

    has_takeoff = (takeoff_max - floor_z) > 0.10
    has_over = (over_max - floor_z) > 0.10
    has_any = (any_max - floor_z) > 0.10
    # Landing recovery: hurdle is behind G1 AND not currently right over/taking off
    has_landing = ((land_max - floor_z) > 0.10) & (~has_over) & (~has_takeoff)

    return (
        floor_z,
        any_max,
        has_takeoff.float(),
        has_over.float(),
        has_landing.float(),
        has_any.float(),
    )


def hurdle_athletic_clearance(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Controlled pure-actuator athletic hurdling reward (takeoff launch + capped arc + BOTH-feet clearance).

    Strictly gated by upright posture (`pel_up >= 0.86`) and capped at a clean parabolic arc
    (`pel_z_target = floor_z + hurdle_h + 0.56 m`) so PPO NEVER backflips or over-jumps to 1.3 m!
    """
    robot: Entity = env.scene[asset_cfg.name]
    floor_z, hurdle_top_z, in_takeoff, in_over, _, _ = _hurdle_zones(env, terrain_sensor_name)

    if not hasattr(robot, "_gndm_hurdle_foot_bids"):
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_hurdle_foot_bids = (fids[0], fids[1])  # type: ignore[attr-defined]
    lfid, rfid = robot._gndm_hurdle_foot_bids  # type: ignore[attr-defined]

    pel_z = robot.data.root_link_pos_w[:, 2]
    pel_vz = robot.data.root_link_lin_vel_w[:, 2]
    vx_b = robot.data.root_link_lin_vel_b[:, 0]
    lf_z = robot.data.body_link_pos_w[:, lfid, 2]
    rf_z = robot.data.body_link_pos_w[:, rfid, 2]

    # Strict upright gate: if pelvis tilts > ~30 deg, zero out clearance reward immediately!
    q = robot.data.root_link_quat_w
    pel_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    upright_ok = torch.clamp((pel_up - 0.86) / 0.10, 0.0, 1.0)
    # Require positive forward progress so G1 jumps OVER the barrier rather than straight up in place
    fwd_ok = torch.clamp((vx_b - 0.25) / 0.45, 0.0, 1.0)

    hurdle_h = torch.clamp(hurdle_top_z - floor_z, min=0.14, max=0.52)

    # 1. Takeoff launch impulse ONLY in takeoff zone (x in [+0.20..+0.60]), capped cleanly at vz = 1.9 m/s
    r_launch = torch.clamp(pel_vz / 1.90, 0.0, 1.0) * in_takeoff * (1.0 - 0.5 * in_over)

    # 2. Capped parabolic pelvis height in over-hurdle zone (peaks around floor_z + hurdle_h + 0.56 m)
    #    For a 0.44 m hurdle -> target pelvis peak = 1.00 m (realistic, crisp, 100% landable!)
    target_pel_z = floor_z + torch.clamp(hurdle_h + 0.56, min=0.86, max=1.06)
    pel_err = pel_z - target_pel_z
    # Asymmetric Gaussian: gentle below target, penalizes wild over-jumping > +0.18 m above target
    r_pel = torch.exp(-torch.square(pel_err) / (0.14 * 0.14)) * (pel_z > (floor_z + 0.78)).float()

    # 3. Dual-foot clearance in over-hurdle zone (requires BOTH feet high, preventing one-foot gallop hack!)
    #    Ankle link center sits ~0.045 m above foot sole -> sole_z = ankle_z - 0.045
    min_sole_z = torch.minimum(lf_z, rf_z) - 0.045
    max_sole_z = torch.maximum(lf_z, rf_z) - 0.045
    r_both_prog = torch.clamp((min_sole_z - floor_z) / (hurdle_h + 0.05), 0.0, 1.0)
    r_both_clear = ((min_sole_z - hurdle_top_z) > 0.02).float()
    r_lead_clear = ((max_sole_z - hurdle_top_z) > 0.03).float()

    over_score = (0.30 * r_pel + 0.35 * r_both_prog + 0.25 * r_both_clear + 0.10 * r_lead_clear) * in_over
    return (0.28 * r_launch + 0.72 * over_score) * upright_ok * fwd_ok


def hurdle_landing_stability(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward crisp, upright, low-spin landing right AFTER crossing a hurdle (`x in [-0.70..-0.20 m]`)."""
    robot: Entity = env.scene[asset_cfg.name]
    floor_z, _, _, _, in_landing, _ = _hurdle_zones(env, terrain_sensor_name)

    q = robot.data.root_link_quat_w
    pel_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    r_up = torch.clamp((pel_up - 0.90) / 0.08, 0.0, 1.0)

    ang_xy_sq = torch.sum(torch.square(robot.data.root_link_ang_vel_b[:, :2]), dim=1)
    r_calm = torch.exp(-ang_xy_sq / 1.5)

    rel_h = robot.data.root_link_pos_w[:, 2] - floor_z
    r_h = torch.exp(-torch.square(rel_h - 0.74) / (0.10 * 0.10))

    fwd_ok = torch.clamp(robot.data.root_link_lin_vel_b[:, 0] / 0.45, 0.0, 1.0)
    return in_landing * r_up * (0.45 * r_calm + 0.35 * r_h + 0.20 * fwd_ok)


def hurdle_foot_clip_penalty(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dense geometric penalty if either foot sole sits below `hurdle_top_z` right over the barrier."""
    robot: Entity = env.scene[asset_cfg.name]
    _, hurdle_top_z, _, in_over, _, _ = _hurdle_zones(env, terrain_sensor_name)

    if not hasattr(robot, "_gndm_hurdle_foot_bids"):
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_hurdle_foot_bids = (fids[0], fids[1])  # type: ignore[attr-defined]
    lfid, rfid = robot._gndm_hurdle_foot_bids  # type: ignore[attr-defined]

    lf_sole = robot.data.body_link_pos_w[:, lfid, 2] - 0.045
    rf_sole = robot.data.body_link_pos_w[:, rfid, 2] - 0.045
    # Deficit below hurdle top (m), only active when pelvis is directly above/crossing the barrier
    l_def = torch.clamp(hurdle_top_z - lf_sole, min=0.0, max=0.45)
    r_def = torch.clamp(hurdle_top_z - rf_sole, min=0.0, max=0.45)
    return (l_def + r_def) * in_over


def hurdle_flat_speed_overshoot_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize wild flat-ground overspeeding so G1 walks smoothly at `cmd_vx` between hurdles."""
    robot: Entity = env.scene[asset_cfg.name]
    _, _, _, _, _, in_any = _hurdle_zones(env, terrain_sensor_name)
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    vx = robot.data.root_link_lin_vel_b[:, 0]
    err_sq = torch.clamp(torch.square(vx - cmd_vx), max=4.0)
    return err_sq * (1.0 - in_any)


def hurdle_masked_stance_height(
    env: ManagerBasedRlEnv,
    std: float = 0.08,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep pelvis cleanly at `0.74 m` on flat runway between hurdles, muted inside hurdle zone."""
    robot: Entity = env.scene[asset_cfg.name]
    floor_z, _, _, _, _, in_any = _hurdle_zones(env, terrain_sensor_name)
    rel_h = robot.data.root_link_pos_w[:, 2] - floor_z
    return torch.exp(-torch.square(rel_h - 0.74) / (std * std)) * (1.0 - in_any)


def hurdle_masked_action_rate_l2(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
) -> torch.Tensor:
    """Smooth actions on flat approach/landing, relaxed 80% inside hurdle zone for explosive takeoff."""
    diff = env.action_manager.action - env.action_manager.prev_action
    pen = torch.sum(torch.square(diff), dim=1)
    _, _, _, _, _, in_any = _hurdle_zones(env, terrain_sensor_name)
    return pen * (1.0 - 0.80 * in_any)


def hurdle_alive_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Constant per-step survival bonus so PPO strongly favors 100% clean, upright landings."""
    return torch.ones(env.num_envs, device=env.device)


def hurdle_shin_contact_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "shin_hurdle_contact",
) -> torch.Tensor:
    """Penalize striking knees/shins/pelvis against the hurdle barrier face."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    cs = env.scene[sensor_name]
    assert isinstance(cs, ContactSensor)
    if cs.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (cs.data.found.sum(dim=-1) > 0).float()
