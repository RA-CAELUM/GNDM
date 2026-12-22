"""Whole-body 29-DOF pure-actuator athletic parkour & general robotics rewards (`GNDM-Athletic-G1-v0`).

Drives 100% real Unitree G1 leg + waist + arm actuator torques (ZERO external forces) for
the back-slung-rifle General Robotics & Parkour mode:
  - Vision-driven terrain classifier directly from `terrain_scan` (17x11 ray grid):
      1. **Hurdle** (raised ridge in `x in [-0.2..+0.6]` dropping back down at `x=+0.7..+0.8`):
         Takeoff launch + capped parabolic pelvis arc (`hurdle_h + 0.56 m`) + dual-foot clearance
         above `hurdle_top_z + 0.02 m`, upright-gated (`pel_up >= 0.86`).
      2. **Climbable Box / Ledge / High Step** (step-up `> 0.16 m` staying raised at `x=+0.7..+0.8`):
         Lead-foot lift above immediate ledge top + pelvis elevation onto the platform + trail-foot
         mount + forward climb progress, upright-gated (`pel_up >= 0.84`).
      3. **Landing / Drop Recovery** (hurdle just behind G1 or dropping off a crate):
         Crisp upright recovery (`pel_up > 0.95`), low pitch/roll angular rate, smooth `0.74 m` height.
  - Natural 29-DOF humanoid arm/waist posture on flat ground & standing still, relaxed 85%
    inside hurdle/climb zones so both arms swing dynamically for momentum & counter-balance!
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


def _classify_parkour_zones(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
) -> dict[str, torch.Tensor]:
    """Classify local terrain directly from `terrain_scan` into hurdle, climb-up, landing, and flat."""
    device = env.device
    n = env.num_envs
    if terrain_sensor_name not in env.scene.sensors:
        z = torch.zeros(n, device=device)
        return {
            "under_z": z,
            "base_floor_z": z,
            "hurdle_top_z": z,
            "ledge_top_z": z,
            "hurdle_takeoff": z,
            "hurdle_over": z,
            "hurdle_any": z,
            "climb_up": z,
            "landing": z,
            "in_parkour": z,
        }

    ts = env.scene[terrain_sensor_name]
    assert isinstance(ts, RayCastSensor)
    hits_z = ts.data.hit_pos_w[:, :, 2]  # (N, 187) = (11 rows y, 17 cols x)

    if not hasattr(ts, "_gndm_athletic_idx"):
        # Center corridor |y| <= 0.20 m (iy in 3..7); x_i = -0.8 + 0.1 * ix:
        ts._gndm_athletic_idx = {  # type: ignore[attr-defined]
            "under": torch.tensor([iy * 17 + ix for iy in range(4, 7) for ix in (6, 7, 8)], dtype=torch.long, device=device),
            "rear": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(0, 5)], dtype=torch.long, device=device),
            "far_front": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in (15, 16)], dtype=torch.long, device=device),
            "takeoff": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(10, 15)], dtype=torch.long, device=device),
            "over": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(7, 12)], dtype=torch.long, device=device),
            "any_h": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(6, 15)], dtype=torch.long, device=device),
            "land": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(1, 7)], dtype=torch.long, device=device),
            "near_ledge": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(9, 13)], dtype=torch.long, device=device),
            "front_all": torch.tensor([iy * 17 + ix for iy in range(3, 8) for ix in range(9, 15)], dtype=torch.long, device=device),
        }
    idx = ts._gndm_athletic_idx  # type: ignore[attr-defined]

    under_z = torch.median(hits_z[:, idx["under"]], dim=1).values
    rear_z = torch.quantile(hits_z[:, idx["rear"]], 0.25, dim=1)
    far_front_z = torch.median(hits_z[:, idx["far_front"]], dim=1).values
    base_floor_z = torch.minimum(under_z, rear_z)

    takeoff_max = torch.max(hits_z[:, idx["takeoff"]], dim=1).values
    over_max = torch.max(hits_z[:, idx["over"]], dim=1).values
    any_h_max = torch.max(hits_z[:, idx["any_h"]], dim=1).values
    land_max = torch.max(hits_z[:, idx["land"]], dim=1).values
    near_ledge_max = torch.max(hits_z[:, idx["near_ledge"]], dim=1).values
    front_max = torch.max(hits_z[:, idx["front_all"]], dim=1).values

    # 1. Hurdle: raised ridge (> +8 cm above floor) that DROPS back down past it (far_front < peak - 8 cm)
    drops_behind = far_front_z < (any_h_max - 0.08)
    h_takeoff = ((takeoff_max - base_floor_z) > 0.08) & drops_behind
    h_over = ((over_max - base_floor_z) > 0.08) & drops_behind
    h_any = ((any_h_max - base_floor_z) > 0.08) & drops_behind

    # 2. Climbable box/ledge: rises > +9 cm ahead of under_z AND stays elevated at far_front_z!
    climb_up = ((front_max - under_z) > 0.09) & ((far_front_z - under_z) > 0.08) & (~h_any)
    ledge_top_z = torch.maximum(near_ledge_max, torch.minimum(front_max, under_z + 0.50))

    # 3. Landing/drop recovery: hurdle cleanly behind G1 OR sharp drop-off > 18 cm
    land_after_hurdle = ((land_max - under_z) > 0.09) & (~h_over) & (~h_takeoff) & (~climb_up)
    drop_off_crate = ((under_z - far_front_z) > 0.18) & (~h_any) & (~climb_up)
    landing = land_after_hurdle | drop_off_crate

    in_parkour = h_any | climb_up

    return {
        "under_z": under_z,
        "base_floor_z": base_floor_z,
        "hurdle_top_z": any_h_max,
        "ledge_top_z": ledge_top_z,
        "hurdle_takeoff": h_takeoff.float(),
        "hurdle_over": h_over.float(),
        "hurdle_any": h_any.float(),
        "climb_up": climb_up.float(),
        "landing": landing.float(),
        "in_parkour": in_parkour.float(),
    }


def _foot_sole_z(robot: Entity) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(robot, "_gndm_athletic_foot_bids"):
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_athletic_foot_bids = (fids[0], fids[1])  # type: ignore[attr-defined]
    lfid, rfid = robot._gndm_athletic_foot_bids  # type: ignore[attr-defined]
    return (
        robot.data.body_link_pos_w[:, lfid, 2] - 0.045,
        robot.data.body_link_pos_w[:, rfid, 2] - 0.045,
    )


def athletic_hurdle_clearance(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Controlled pure-actuator 29-DOF hurdling reward (takeoff + capped arc + BOTH-feet clearance)."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)

    pel_z = robot.data.root_link_pos_w[:, 2]
    pel_vz = robot.data.root_link_lin_vel_w[:, 2]
    vx_b = robot.data.root_link_lin_vel_b[:, 0]
    lf_sole, rf_sole = _foot_sole_z(robot)

    q = robot.data.root_link_quat_w
    pel_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    upright_ok = torch.clamp((pel_up - 0.76) / 0.18, 0.0, 1.0)
    # Never zero out gradient at low speed — give 25% base gradient so G1 learns to attack hurdles boldly!
    fwd_ok = 0.25 + 0.75 * torch.clamp(vx_b / 0.65, 0.0, 1.0)

    floor_z = z["base_floor_z"]
    hurdle_top_z = z["hurdle_top_z"]
    hurdle_h = torch.clamp(hurdle_top_z - floor_z, min=0.12, max=0.52)

    # 1. Takeoff launch impulse in takeoff zone (x in [+0.20..+0.60])
    r_launch = torch.clamp(pel_vz / 1.90, 0.0, 1.0) * z["hurdle_takeoff"] * (1.0 - 0.4 * z["hurdle_over"])

    # 2. Capped parabolic pelvis peak over the hurdle (`floor_z + hurdle_h + 0.54 m`)
    target_pel_z = floor_z + torch.clamp(hurdle_h + 0.54, min=0.84, max=1.06)
    r_pel = torch.exp(-torch.square(pel_z - target_pel_z) / (0.16 * 0.16)) * torch.clamp((pel_z - floor_z - 0.73) / 0.10, 0.0, 1.0)

    # 3. Lead + Dual-foot clearance above hurdle top
    min_sole = torch.minimum(lf_sole, rf_sole)
    max_sole = torch.maximum(lf_sole, rf_sole)
    r_lead_prog = torch.clamp((max_sole - floor_z) / (hurdle_h + 0.05), 0.0, 1.0)
    r_both_prog = torch.clamp((min_sole - floor_z) / (hurdle_h + 0.04), 0.0, 1.0)
    r_both_clear = ((min_sole - hurdle_top_z) > 0.02).float()

    over_score = (0.25 * r_pel + 0.25 * r_lead_prog + 0.30 * r_both_prog + 0.20 * r_both_clear) * z["hurdle_over"]
    return (0.25 * r_launch + 0.75 * over_score) * upright_ok * fwd_ok


def athletic_box_climb(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward climbing cleanly UP onto elevated boxes, tactical crates, ledges, & high steps."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)
    climb_mask = z["climb_up"]

    pel_z = robot.data.root_link_pos_w[:, 2]
    vx_b = robot.data.root_link_lin_vel_b[:, 0]
    lf_sole, rf_sole = _foot_sole_z(robot)

    q = robot.data.root_link_quat_w
    pel_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    upright_ok = torch.clamp((pel_up - 0.75) / 0.18, 0.0, 1.0)
    # Give 30% base gradient even when standing right at the box face so G1 immediately steps up!
    fwd_ok = 0.30 + 0.70 * torch.clamp(vx_b / 0.50, 0.0, 1.0)

    under_z = z["under_z"]
    ledge_z = z["ledge_top_z"]
    step_h = torch.clamp(ledge_z - under_z, min=0.10, max=0.50)

    # 1. Lead-foot elevation above immediate crate/ledge top (`ledge_z + 0.04 m`)
    max_sole = torch.maximum(lf_sole, rf_sole)
    r_lead_prog = torch.clamp((max_sole - under_z) / (step_h + 0.04), 0.0, 1.0)
    r_lead_on = ((max_sole - ledge_z) > -0.01).float()

    # 2. Pelvis elevation smoothly rising toward standing height on top of the crate (`ledge_z + 0.72 m`)
    r_pel_climb = torch.clamp((pel_z - (under_z + 0.72)) / step_h, 0.0, 1.0)

    # 3. Trail-foot follow-through up onto the crate
    min_sole = torch.minimum(lf_sole, rf_sole)
    r_trail = torch.clamp((min_sole - under_z) / (step_h + 0.02), 0.0, 1.0)

    return climb_mask * upright_ok * fwd_ok * (0.30 * r_lead_prog + 0.25 * r_lead_on + 0.25 * r_pel_climb + 0.20 * r_trail)


def athletic_landing_stability(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward crisp, upright, low-spin recovery ONLY while actively moving forward after a hurdle/drop."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)

    # CRITICAL: Require active forward motion (vx > 0.45 m/s) so G1 can NEVER farm this standing still on spawn!
    moving_fwd = torch.clamp((robot.data.root_link_lin_vel_b[:, 0] - 0.35) / 0.35, 0.0, 1.0)

    q = robot.data.root_link_quat_w
    pel_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    r_up = torch.clamp((pel_up - 0.90) / 0.08, 0.0, 1.0)

    ang_xy_sq = torch.sum(torch.square(robot.data.root_link_ang_vel_b[:, :2]), dim=1)
    r_calm = torch.exp(-ang_xy_sq / 1.5)

    rel_h = robot.data.root_link_pos_w[:, 2] - z["under_z"]
    r_h = torch.exp(-torch.square(rel_h - 0.74) / (0.11 * 0.11))

    return z["landing"] * moving_fwd * r_up * (0.50 * r_calm + 0.50 * r_h)


def athletic_hurdle_foot_clip_penalty(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dense geometric penalty if either foot sole sits below `hurdle_top_z` right over a hurdle."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)
    lf_sole, rf_sole = _foot_sole_z(robot)
    top_z = z["hurdle_top_z"]
    l_def = torch.clamp(top_z - lf_sole, min=0.0, max=0.45)
    r_def = torch.clamp(top_z - rf_sole, min=0.0, max=0.45)
    return (l_def + r_def) * z["hurdle_over"]


def athletic_flat_speed_overshoot_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep flat-ground walk/sprint/stop speed faithful to `cmd_vx` outside parkour obstacles."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)
    cmd_vx = env.command_manager.get_command(command_name)[:, 0]
    vx = robot.data.root_link_lin_vel_b[:, 0]
    err_sq = torch.clamp(torch.square(vx - cmd_vx), max=4.0)
    return err_sq * (1.0 - z["in_parkour"])


def athletic_masked_stance_height(
    env: ManagerBasedRlEnv,
    std: float = 0.08,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep pelvis smoothly at `0.74 m` above local floor on flat/stairs, muted during hurdle/climb."""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)
    rel_h = robot.data.root_link_pos_w[:, 2] - z["under_z"]
    return torch.exp(-torch.square(rel_h - 0.74) / (std * std)) * (1.0 - z["in_parkour"])


def athletic_masked_upper_pose(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Keep arms/waist naturally relaxed on flat ground while giving 85% freedom during hurdles & climbs!"""
    robot: Entity = env.scene[asset_cfg.name]
    z = _classify_parkour_zones(env, terrain_sensor_name)
    if not hasattr(robot, "_gndm_athletic_upper_ids"):
        jids, _ = robot.find_joints(
            [
                "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
                "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
                "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
            ],
            preserve_order=True,
        )
        robot._gndm_athletic_upper_ids = torch.tensor(jids, dtype=torch.long, device=env.device)  # type: ignore[attr-defined]
    uids = robot._gndm_athletic_upper_ids  # type: ignore[attr-defined]
    q_err = robot.data.joint_pos[:, uids] - robot.data.default_joint_pos[:, uids]
    # Natural relaxed humanoid pose score (1.0 at default, smoothly decays with deviation)
    r_pose = torch.exp(-torch.mean(torch.square(q_err), dim=1) / (0.38 * 0.38))
    return r_pose * (1.0 - 0.85 * z["in_parkour"])


def athletic_masked_action_rate_l2(
    env: ManagerBasedRlEnv,
    terrain_sensor_name: str = "terrain_scan",
) -> torch.Tensor:
    """Smooth 29-DOF actions on flat ground, relaxed 80% inside hurdles/climbs for agile parkour."""
    diff = env.action_manager.action - env.action_manager.prev_action
    pen = torch.sum(torch.square(diff), dim=1)
    z = _classify_parkour_zones(env, terrain_sensor_name)
    return pen * (1.0 - 0.80 * z["in_parkour"])


def athletic_alive_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Per-step survival bonus so 29-DOF parkour prioritizes 100% clean, upright landings."""
    return torch.ones(env.num_envs, device=env.device)


def athletic_shin_contact_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "shin_obstacle_contact",
) -> torch.Tensor:
    """Penalize striking knees/shins/hips/torso against hurdles or box edges."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    cs = env.scene[sensor_name]
    assert isinstance(cs, ContactSensor)
    if cs.data.found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (cs.data.found.sum(dim=-1) > 0).float()


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str = "feet_ground_contact", ratio: float = 2.0,
                 min_force: float = 20.0) -> torch.Tensor:
  """Number of feet hitting something sideways (legged_gym "stumble"): horizontal contact force > ratio x vertical
  and > min_force N. On stairs this is the toe / shin striking a riser or nosing instead of landing on the tread
  (course v12: 133 stair-edge scuffs, toe clearance -2.6 cm)."""
  sensor = env.scene[sensor_name]
  f = sensor.data.force  # [B, feet, 3]
  fxy = torch.norm(f[..., :2], dim=-1)
  fz = torch.abs(f[..., 2])
  return ((fxy > ratio * fz) & (fxy > min_force)).float().sum(dim=-1)
