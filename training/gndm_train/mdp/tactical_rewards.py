"""Custom tactical rewards: terrain-relative stance height, rifle pose tracking, barrel stability."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.contact_sensor import ContactSensor
from mjlab.sensor.raycast_sensor import RayCastSensor

from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Exact 3-point ground-flush tactical one-knee kneeling pose for Unitree G1 (solved to 2.4 mm):
#   Left leg planted forward (vertical shin, flat sole at x=+0.37 m, z=0)
#   Right leg kneeling (right knee planted at x=-0.13 m, z=0; right toe at x=-0.39 m, z=0)
#   Upright pelvis at z = 0.483 m
KNEEL_LEG_12_POSE: tuple[float, ...] = (
    -1.50, 0.04, 0.00, 1.50, 0.00, -0.04,   # left: hip_p, hip_r, hip_y, knee, ank_p, ank_r
    +0.15, -0.04, 0.00, 1.55, -0.13, +0.04, # right: hip_p, hip_r, hip_y, knee, ank_p, ank_r
)


def track_stance_height(
    env: ManagerBasedRlEnv,
    std: float = 0.08,
    command_name: str = "rifle_aim",
    terrain_sensor_name: str = "terrain_scan",
    kneel_threshold: float = 0.43,
    kneel_pelvis_height: float = 0.483,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward tracking commanded pelvis height above local terrain (stand, crouch, & kneel)."""
    robot: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    raw_h = cmd[:, 0]
    # When kneel code (<= 0.43, i.e. 0.38 m) is active, target the exact 0.483 m 3-point kneel height
    target_h = torch.where(raw_h <= kneel_threshold, torch.full_like(raw_h, kneel_pelvis_height), raw_h)

    pelvis_z = robot.data.root_link_pos_w[:, 2]
    # Use the center downward ray of `terrain_scan` (attached to pelvis) for exact local ground Z
    if terrain_sensor_name in env.scene.sensors:
        sensor = env.scene[terrain_sensor_name]
        assert isinstance(sensor, RayCastSensor)
        hits_z = sensor.data.hit_pos_w[:, :, 2]  # (num_envs, num_rays)
        center_idx = hits_z.shape[1] // 2
        ground_z = hits_z[:, center_idx]
    else:
        ground_z = torch.zeros_like(pelvis_z)

    rel_h = pelvis_z - ground_z
    err_sq = torch.square(rel_h - target_h)
    r = torch.exp(-err_sq / (std * std))
    # Mute stance-height tracking during barrier jump pulses so standing height never fights takeoff!
    term = env.command_manager.get_term(command_name)
    if isinstance(term, RifleAimStanceCommand):
        r = r * (1.0 - term.jump_cmd[:, 0])
    return r


def track_kneel_pose(
    env: ManagerBasedRlEnv,
    std_fine: float = 0.35,
    std_coarse: float = 0.90,
    command_name: str = "rifle_aim",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward the asymmetric 3-point right-knee-down tactical kneeling pose when kneeling is commanded.

    Uses a strict hip-pitch asymmetry gate `clamp((right_hip_pitch - left_hip_pitch) / 1.4, 0, 1)`
    so a symmetric deep squat (`Rhp == Lhp`) receives ZERO reward and PPO gets an unstoppable
    linear gradient pulling the right leg back (+0.15 rad) and left leg forward (-1.50 rad).
    """
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    is_kneel = term.is_kneel.float()
    if not hasattr(robot, "_gndm_kneel_pose_12"):
        robot._gndm_kneel_pose_12 = torch.tensor(  # type: ignore[attr-defined]
            KNEEL_LEG_12_POSE, dtype=torch.float32, device=env.device
        ).unsqueeze(0)
    q_legs = robot.data.joint_pos[:, :12]
    # Strict asymmetry factor: 0.0 for symmetric squat (Rhp == Lhp), 1.0 for true one-knee kneel (Rhp - Lhp >= 1.4 rad)
    asym = torch.clamp((q_legs[:, 6] - q_legs[:, 0]) / 1.40, 0.0, 1.0)
    mse = torch.mean(torch.square(q_legs - robot._gndm_kneel_pose_12), dim=1)  # type: ignore[attr-defined]
    pose_match = 0.55 * torch.exp(-mse / (std_fine * std_fine)) + 0.45 * torch.exp(-mse / (std_coarse * std_coarse))
    # 35% pure linear asymmetry ramp (always has gradient out of squat!) + 65% gated exact 12-DOF match
    return (0.35 * asym + 0.65 * asym * pose_match) * is_kneel


def kneel_ground_contact(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    knee_sensor_name: str = "right_knee_ground_contact",
    feet_sensor_name: str = "feet_ground_contact",
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Continuous knee-to-ground lowering gradient + right-knee & left-foot contact bonus."""
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    is_kneel = term.is_kneel.float()

    # Smooth continuous gradient pulling right_knee_link down toward local terrain z + 0.06 m
    if not hasattr(robot, "_gndm_rknee_bid"):
        bids, _ = robot.find_bodies(["right_knee_link"])
        robot._gndm_rknee_bid = bids[0] if bids else -1  # type: ignore[attr-defined]
    rk_bid: int = robot._gndm_rknee_bid  # type: ignore[attr-defined]
    if rk_bid >= 0:
        rk_z = robot.data.body_link_pos_w[:, rk_bid, 2]
        if terrain_sensor_name in env.scene.sensors:
            ts = env.scene[terrain_sensor_name]
            assert isinstance(ts, RayCastSensor)
            hits_z = ts.data.hit_pos_w[:, :, 2]
            ground_z = hits_z[:, hits_z.shape[1] // 2]
        else:
            ground_z = torch.zeros_like(rk_z)
        knee_clearance = torch.clamp(rk_z - ground_z - 0.06, min=0.0)
        r_knee_low = torch.exp(-torch.square(knee_clearance) / (0.14 * 0.14))
    else:
        r_knee_low = torch.zeros(env.num_envs, device=env.device)

    knee_hit = torch.zeros(env.num_envs, device=env.device)
    if knee_sensor_name in env.scene.sensors:
        ks = env.scene[knee_sensor_name]
        assert isinstance(ks, ContactSensor)
        if ks.data.found is not None:
            knee_hit = (ks.data.found.sum(dim=-1) > 0).float()

    lfoot_hit = torch.zeros(env.num_envs, device=env.device)
    if feet_sensor_name in env.scene.sensors:
        fs = env.scene[feet_sensor_name]
        assert isinstance(fs, ContactSensor)
        if fs.data.found is not None:
            lfoot_hit = (fs.data.found[:, 0] > 0).float()

    # Gate knee height/contact by right-knee lower than left-knee (prevents symmetric squat gaming!)
    if not hasattr(robot, "_gndm_lknee_bid"):
        lbids, _ = robot.find_bodies(["left_knee_link"])
        robot._gndm_lknee_bid = lbids[0] if lbids else -1  # type: ignore[attr-defined]
    lk_bid: int = robot._gndm_lknee_bid  # type: ignore[attr-defined]
    if rk_bid >= 0 and lk_bid >= 0:
        lk_z = robot.data.body_link_pos_w[:, lk_bid, 2]
        rk_z_now = robot.data.body_link_pos_w[:, rk_bid, 2]
        # 0.0 if knees are same height (squat); 1.0 when right knee is >= 0.16 m lower than left knee!
        knee_asym = torch.clamp((lk_z - rk_z_now) / 0.16, 0.0, 1.0)
    else:
        knee_asym = torch.ones(env.num_envs, device=env.device)

    # 35% asymmetric knee drop + 45% right-knee contact + 20% tripod bonus
    return (0.35 * r_knee_low * knee_asym + 0.45 * knee_hit + 0.20 * (knee_hit * lfoot_hit)) * is_kneel


def track_upper_body_rifle_pose(
    env: ManagerBasedRlEnv,
    std: float = 0.25,
    command_name: str = "rifle_aim",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward tracking the 17-DOF commanded C-clamp rifle aiming pose (for full 29-DOF RL)."""
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."

    q_upper = robot.data.joint_pos[:, term.upper_joint_ids]
    err_sq = torch.mean(torch.square(q_upper - term.upper_target_17), dim=1)
    return torch.exp(-err_sq / (std * std))


def track_yaw_velocity(
    env: ManagerBasedRlEnv,
    std_fine: float = 0.35,
    std_coarse: float = 0.90,
    command_name: str = "twist",
    body_name: str = "torso_link",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dual-scale pure yaw-rate tracking on torso + pelvis (immune to hip-block jitter).

    G1's 3.8 kg pelvis experiences high-frequency yaw oscillation during stair stepping while
    the 19.2 kg torso carries the true heading rate (and rifle sightline). Blending a dual-scale
    torso yaw kernel (70%) with a broad pelvis yaw kernel (30%) gives strong, non-saturating
    closed-loop yaw-rate gradients so the policy walks dead-straight and turns crisply under
    asymmetric rifle mass and stair impacts.
    """
    robot: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    cmd_wz = command[:, 2]

    pelvis_wz = robot.data.root_link_ang_vel_b[:, 2]
    err_pelvis_sq = torch.square(cmd_wz - pelvis_wz)
    r_pelvis = torch.exp(-err_pelvis_sq / (std_coarse * std_coarse))

    body_ids, _ = robot.find_bodies([body_name])
    if body_ids:
        torso_wz = robot.data.body_link_ang_vel_w[:, body_ids[0], 2]
        err_torso_sq = torch.square(cmd_wz - torso_wz)
        r_torso = 0.5 * torch.exp(-err_torso_sq / (std_fine * std_fine)) + 0.5 * torch.exp(
            -err_torso_sq / (std_coarse * std_coarse)
        )
        return 0.70 * r_torso + 0.30 * r_pelvis
    return 0.5 * torch.exp(-err_pelvis_sq / (std_fine * std_fine)) + 0.5 * r_pelvis


def yaw_rate_error_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    body_name: str = "torso_link",
    max_err_sq: float = 4.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Direct clamped L2 yaw-rate error penalty (non-saturating gradient for large yaw drift)."""
    robot: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    body_ids, _ = robot.find_bodies([body_name])
    actual_wz = (
        robot.data.body_link_ang_vel_w[:, body_ids[0], 2]
        if body_ids
        else robot.data.root_link_ang_vel_b[:, 2]
    )
    return torch.clamp(torch.square(command[:, 2] - actual_wz), max=max_err_sq)


def rifle_barrel_stability(
    env: ManagerBasedRlEnv,
    body_name: str = "torso_link",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize excessive torso roll & erratic pitch angular velocity while aiming/climbing."""
    robot: Entity = env.scene[asset_cfg.name]
    body_ids, _ = robot.find_bodies([body_name])
    if body_ids:
        ang_vel = robot.data.body_link_ang_vel_w[:, body_ids[0], :]
    else:
        ang_vel = robot.data.root_link_ang_vel_b
    # Penalize roll & pitch jitter (keep sight picture steady during stair climb!)
    return torch.sum(torch.square(ang_vel[:, :2]), dim=1)


def track_cover_lean(
    env: ManagerBasedRlEnv,
    target_shift_m: float = 0.13,
    std: float = 0.06,
    command_name: str = "rifle_aim",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward rock-solid lateral weight-shift & torso peek around cover (`+lean` = LEFT +Y, `-lean` = RIGHT -Y).

    Strictly gated by pelvis uprightness (`up >= 0.92`) and directional sign so G1 learns to brace
    its outside foot cleanly and peek ~13 cm laterally without ever tipping over!
    """
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    lean = term.lean_cmd[:, 0]
    active = ((torch.abs(lean) > 0.10) & (term.jump_cmd[:, 0] < 0.5)).float()

    if not hasattr(robot, "_gndm_lean_body_ids"):
        tids, _ = robot.find_bodies(["torso_link"])
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_lean_body_ids = (  # type: ignore[attr-defined]
            tids[0] if tids else 0,
            fids[0] if len(fids) > 0 else 0,
            fids[1] if len(fids) > 1 else 0,
        )
    tid, lfid, rfid = robot._gndm_lean_body_ids  # type: ignore[attr-defined]

    torso_xy = robot.data.body_link_pos_w[:, tid, :2]
    feet_mid_xy = 0.5 * (robot.data.body_link_pos_w[:, lfid, :2] + robot.data.body_link_pos_w[:, rfid, :2])
    rel_xy = torso_xy - feet_mid_xy

    # Pelvis local +Y (LEFT) horizontal axis & uprightness from quaternion (w, x, y, z)
    q = robot.data.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    left_x = 2.0 * (x * y - w * z)
    left_y = 1.0 - 2.0 * (x * x + z * z)
    inv_n = torch.rsqrt(torch.clamp(left_x * left_x + left_y * left_y, min=1e-6))
    lat_shift = rel_xy[:, 0] * (left_x * inv_n) + rel_xy[:, 1] * (left_y * inv_n)

    # Strict uprightness gate: 0.0 if pelvis tilts >23 deg (up < 0.92), 1.0 when rock-solid upright (up >= 0.98)
    pelvis_up = 1.0 - 2.0 * (x * x + y * y)
    upright_gate = torch.clamp((pelvis_up - 0.92) / 0.06, 0.0, 1.0)

    target_lat = target_shift_m * lean
    dir_gate = torch.clamp((lat_shift * torch.sign(lean)) / 0.05, 0.0, 1.0)
    match = torch.exp(-torch.square(lat_shift - target_lat) / (std * std))
    return (0.30 * dir_gate + 0.70 * dir_gate * match) * upright_gate * active


def jump_barrier_clearance(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    terrain_sensor_name: str = "terrain_scan",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward explosive two-foot vertical takeoff + high mid-air tuck over barriers when `jump_cmd == 1`.

    Includes an explicit binary dual-foot airborne flight term (`both feet > 14 cm off floor`) so PPO
    cannot cheat with a single-leg step and MUST launch BOTH feet cleanly over 0.34 m paintball hurdles!
    """
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    is_jump = term.jump_cmd[:, 0]

    if not hasattr(robot, "_gndm_foot_bids"):
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_foot_bids = (fids[0], fids[1])  # type: ignore[attr-defined]
    lfid, rfid = robot._gndm_foot_bids  # type: ignore[attr-defined]

    pelvis_z = robot.data.root_link_pos_w[:, 2]
    pelvis_vz = robot.data.root_link_lin_vel_w[:, 2]
    lf_z = robot.data.body_link_pos_w[:, lfid, 2]
    rf_z = robot.data.body_link_pos_w[:, rfid, 2]

    q = robot.data.root_link_quat_w
    pelvis_up = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
    upright_ok = torch.clamp((pelvis_up - 0.78) / 0.14, 0.0, 1.0)

    # 15th-percentile ray hit Z gives the exact flat floor height even directly over a 0.38 m hurdle!
    if terrain_sensor_name in env.scene.sensors:
        ts = env.scene[terrain_sensor_name]
        assert isinstance(ts, RayCastSensor)
        hits_z = ts.data.hit_pos_w[:, :, 2]
        ground_z = torch.quantile(hits_z, 0.15, dim=1)
    else:
        ground_z = torch.zeros_like(pelvis_z)

    # 1. Takeoff upward velocity impulse
    r_vz = torch.clamp(pelvis_vz / 1.60, 0.0, 1.0)
    # 2. Pelvis elevation above normal standing (0.78 m -> 1.04 m)
    r_pel = torch.clamp((pelvis_z - ground_z - 0.78) / 0.26, 0.0, 1.0)
    # 3. Dual-foot tuck clearance (BOTH feet lifted up to 0.43 m off floor!)
    lf_h = lf_z - ground_z
    rf_h = rf_z - ground_z
    min_foot_h = torch.minimum(lf_h, rf_h) - 0.05
    r_feet = torch.clamp(min_foot_h / 0.38, 0.0, 1.0)
    # 4. Explicit binary true-airborne bonus (BOTH feet simultaneously > 14 cm off ground!)
    r_air = ((lf_h > 0.14) & (rf_h > 0.14)).float()

    return (0.15 * r_vz + 0.25 * r_pel + 0.35 * r_feet + 0.25 * r_air) * upright_ok * is_jump


def action_rate_l2_jump_masked(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
) -> torch.Tensor:
    """Standard L2 action-rate smoothness penalty, muted 85% during jump pulses for explosive takeoff."""
    diff = env.action_manager.action - env.action_manager.prev_action
    pen = torch.sum(torch.square(diff), dim=1)
    term = env.command_manager.get_term(command_name)
    if isinstance(term, RifleAimStanceCommand):
        pen = pen * (1.0 - 0.85 * term.jump_cmd[:, 0])
    return pen
