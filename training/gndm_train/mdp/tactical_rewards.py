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
    ref_pose: tuple[float, ...] | None = None,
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
            ref_pose if ref_pose is not None else KNEEL_LEG_12_POSE, dtype=torch.float32, device=env.device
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


# ==================================================================================================
# v2 (GNDM-Paintball-Decoupled-G1-v2): distinct CROUCH vs KNEEL, high-speed SPRINT
# ==================================================================================================
# Low one-knee firing kneel solved by FK on the deployment G1+M4A1 model (pelvis 0.43 m upright):
#   left shin vertical with flat sole forward, right thigh ~39 deg back, right shank on the ground.
KNEEL_V2_LEG_12_POSE: tuple[float, ...] = (
    -1.646, 0.00, 0.00, 1.659, -0.014, 0.00,
    +0.678, 0.00, 0.00, 0.995, +0.40, 0.00,
)
# Symmetric planted-feet tactical crouch (pelvis 0.57 m, pelvis pitched ~13 deg forward, knees clear).
CROUCH_V2_LEG_12_POSE: tuple[float, ...] = (
    -1.29, 0.00, 0.00, 1.68, -0.59, 0.00,
    -1.29, 0.00, 0.00, 1.68, -0.59, 0.00,
)


def _body_pitch(robot: Entity, body_name: str) -> torch.Tensor:
    """Forward pitch (+ = nose down) of a body from its world quaternion (w, x, y, z)."""
    key = f"_gndm_bid_{body_name}"
    if not hasattr(robot, key):
        ids, _ = robot.find_bodies([body_name])
        setattr(robot, key, ids[0] if ids else 0)
    q = robot.data.body_link_quat_w[:, getattr(robot, key), :]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # R[2,0] = 2(xz - wy), R[2,2] = 1 - 2(x^2 + y^2); pitch = atan2(-R20, R22)
    r20 = 2.0 * (x * z - w * y)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.atan2(-r20, r22)


def _crouch_mask(env: ManagerBasedRlEnv, command_name: str, stand_min_height: float) -> tuple[torch.Tensor, torch.Tensor]:
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    h = term.command[:, 0]
    crouch = (h < stand_min_height) & (~term.is_kneel) & (term.jump_cmd[:, 0] < 0.5)
    depth = torch.clamp((term.cfg.nominal_stand_height - h) / max(term.cfg.nominal_stand_height - 0.57, 1e-3), 0.0, 1.0)
    return crouch.float(), depth


def _contact_found(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    if sensor_name in env.scene.sensors:
        s = env.scene[sensor_name]
        assert isinstance(s, ContactSensor)
        if s.data.found is not None:
            return (s.data.found.reshape(env.num_envs, -1).sum(dim=-1) > 0).float()
    return torch.zeros(env.num_envs, device=env.device)


def crouch_posture(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    twist_command_name: str = "twist",
    ref_pose: tuple[float, ...] = CROUCH_V2_LEG_12_POSE,
    pose_std: float = 0.45,
    torso_pitch_base: float = 0.06,
    torso_pitch_per_depth: float = 0.26,
    torso_pitch_std: float = 0.14,
    stand_min_height: float = 0.70,
    feet_sensor_name: str = "feet_ground_contact",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tactical CROUCH shaping: symmetric bent-knee pose + planted feet when static, torso pitched forward."""
    robot: Entity = env.scene[asset_cfg.name]
    crouch, depth = _crouch_mask(env, command_name, stand_min_height)
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    speed = torch.norm(cmd[:, :2], dim=1)
    static = (speed < 0.25).float()
    if not hasattr(robot, "_gndm_crouch_pose_12"):
        robot._gndm_crouch_pose_12 = torch.tensor(ref_pose, dtype=torch.float32, device=env.device).unsqueeze(0)  # type: ignore[attr-defined]
    q = robot.data.joint_pos[:, :12]
    mse = torch.mean(torch.square(q - robot._gndm_crouch_pose_12), dim=1)  # type: ignore[attr-defined]
    r_pose = torch.exp(-mse / (pose_std * pose_std))
    # Symmetry of hip pitch / knee when static (a crouch is NOT a one-knee kneel)
    sym = torch.exp(-(torch.square(q[:, 0] - q[:, 6]) + torch.square(q[:, 3] - q[:, 9])) / (0.25 * 0.25))
    tp = _body_pitch(robot, "torso_link")
    tgt = torso_pitch_base + torso_pitch_per_depth * depth
    r_torso = torch.exp(-torch.square(tp - tgt) / (torso_pitch_std * torso_pitch_std))
    feet = torch.zeros(env.num_envs, device=env.device)
    if feet_sensor_name in env.scene.sensors:
        fs = env.scene[feet_sensor_name]
        assert isinstance(fs, ContactSensor)
        if fs.data.found is not None:
            feet = (fs.data.found > 0).float().mean(dim=-1)
    r = static * (0.35 * r_pose + 0.20 * sym + 0.20 * feet) + 0.25 * r_torso
    return r * crouch


def crouch_knee_contact(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    knee_sensor_names: tuple[str, ...] = ("right_knee_ground_contact", "left_knee_ground_contact"),
    stand_min_height: float = 0.70,
) -> torch.Tensor:
    """1.0 when a shank/knee touches the ground while CROUCH (or STAND) is commanded (use a negative weight)."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    not_kneel = (~term.is_kneel).float()
    hit = torch.zeros(env.num_envs, device=env.device)
    for n in knee_sensor_names:
        hit = torch.maximum(hit, _contact_found(env, n))
    return hit * not_kneel


def kneel_torso_upright(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    target_pitch: float = 0.08,
    std: float = 0.15,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Upright firing torso while kneeling (stable aiming / recoil absorption)."""
    robot: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    tp = _body_pitch(robot, "torso_link")
    return torch.exp(-torch.square(tp - target_pitch) / (std * std)) * term.is_kneel.float()


def track_lin_vel_adaptive(
    env: ManagerBasedRlEnv,
    std: float = 0.45,
    std_per_mps: float = 0.10,
    command_name: str = "twist",
    std_idle: float | None = None,
    idle_deadband: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Linear-velocity tracking whose tolerance widens with commanded speed (sprints up to ~4 m/s).

    std_idle: tighter tolerance when the commanded vx/vy is ~0 (standing still / kneeling must not creep)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    actual = asset.data.root_link_lin_vel_b
    xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    z_error = torch.square(actual[:, 2])
    s = std + std_per_mps * torch.norm(command[:, :2], dim=1)
    if std_idle is not None:
        s = torch.where(torch.norm(command[:, :2], dim=1) < idle_deadband, torch.full_like(s, std_idle), s)
    return torch.exp(-(xy_error + z_error) / (s * s))


def sprint_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    twist_command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Dense forward-speed ratio clamp(v_x / cmd_x, 0, 1) for sprint / crouch-run envs (non-saturating gradient)."""
    asset: Entity = env.scene[asset_cfg.name]
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    vx = asset.data.root_link_lin_vel_b[:, 0]
    cx = torch.clamp(cmd[:, 0], min=0.5)
    ratio = torch.clamp(vx / cx, 0.0, 1.1)
    ratio = torch.where(ratio > 1.0, 2.0 - ratio, ratio)  # gentle cap: overshoot is not rewarded
    mode = (term.is_sprint | term.is_crouch_run).float()
    return ratio * mode


def stance_posture_masked_factory():
    """Return a `variable_posture` subclass that only applies to standing (non-crouch, non-kneel) envs."""
    from mjlab.tasks.velocity.mdp.rewards import variable_posture

    class StandingPostureMasked(variable_posture):  # type: ignore[misc, valid-type]
        def __call__(self, env, *args, stance_command_name: str = "rifle_aim", stand_min_height: float = 0.70, **kwargs):
            r = super().__call__(env, *args, **kwargs)
            term = env.command_manager.get_term(stance_command_name)
            if isinstance(term, RifleAimStanceCommand):
                stand = ((term.command[:, 0] >= stand_min_height) & (~term.is_kneel)) | (term.jump_cmd[:, 0] > 0.5)
                r = r * stand.float()
            return r

    return StandingPostureMasked


def still_when_commanded(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    twist_command_name: str = "twist",
    lin_deadband: float = 0.05,
    yaw_deadband: float = 0.05,
    kneel_scale: float = 2.0,
    yaw_weight: float = 0.6,
    l1: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalty (positive value, use a negative weight) on base creep / spin when the command asks to stay put.

    l1=True adds |v| / |wz| terms (strong gradient for the slow 0.1-0.2 m/s creep that an L2 term ignores).

    * linear part: |v_xy|^2 on envs whose commanded vx/vy is ~0 (idle, static crouch, turn-in-place, kneel)
    * yaw part: wz^2 on envs whose commanded yaw rate is also ~0
    Kneeling envs are scaled by `kneel_scale` (the knee must not slide / pivot while aiming + absorbing recoil).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    v = asset.data.root_link_lin_vel_b
    w = asset.data.root_link_ang_vel_b
    lin_idle = torch.norm(cmd[:, :2], dim=1) < lin_deadband
    yaw_idle = lin_idle & (torch.abs(cmd[:, 2]) < yaw_deadband)
    pen = lin_idle.float() * torch.sum(torch.square(v[:, :2]), dim=1) + yaw_weight * yaw_idle.float() * torch.square(w[:, 2])
    if l1:
        pen = pen + lin_idle.float() * torch.norm(v[:, :2], dim=1) + yaw_weight * yaw_idle.float() * torch.abs(w[:, 2])
    term = env.command_manager.get_term(command_name)
    if isinstance(term, RifleAimStanceCommand):
        pen = pen * torch.where(term.is_kneel, kneel_scale, 1.0)
    return torch.clamp(pen, max=4.0)


def idle_feet_planted(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    twist_command_name: str = "twist",
    sensor_name: str = "feet_ground_contact",
    deadband: float = 0.05,
) -> torch.Tensor:
    """Penalty (use a negative weight): number of feet in the air while commanded to stand still (stand / crouch,
    xy AND yaw command ~0). Stepping in place is what makes an idle robot creep and pivot."""
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    idle = (torch.norm(cmd[:, :2], dim=1) < deadband) & (torch.abs(cmd[:, 2]) < deadband)
    term = env.command_manager.get_term(command_name)
    if isinstance(term, RifleAimStanceCommand):
        idle = idle & (~term.is_kneel)
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    s = env.scene[sensor_name]
    found = s.data.found
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    f = (found.reshape(env.num_envs, -1) > 0).float()
    airborne = f.shape[1] - f.sum(dim=1)
    return idle.float() * airborne


def idle_yaw_hold(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    std: float = 0.12,
    deadband: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Bonus exp(-wz^2/std^2) on envs whose whole twist command is ~0 (idle / static crouch / kneel)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    idle = (torch.norm(cmd[:, :2], dim=1) < deadband) & (torch.abs(cmd[:, 2]) < deadband)
    wz = asset.data.root_link_ang_vel_b[:, 2]
    return idle.float() * torch.exp(-torch.square(wz) / (std * std))


def turn_place_pelvis_yaw_track(
    env: ManagerBasedRlEnv,
    command_name: str = "rifle_aim",
    twist_command_name: str = "twist",
    std: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Turn-in-place envs: reward the PELVIS (feet/base) yaw rate tracking the command.

    `track_yaw_velocity` is 70% torso-weighted, so under saturated aim yaw the policy could satisfy it partly by
    waist twist while the base barely pivots (deployment: +-0.5 rad/s turn command -> ~0 rad/s heading change).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand)
    wz = asset.data.root_link_ang_vel_b[:, 2]
    r = torch.exp(-torch.square(cmd[:, 2] - wz) / (std * std))
    return term.is_turn_place.float() * r


def track_lin_vel_y(
    env: ManagerBasedRlEnv,
    std: float = 0.15,
    min_cmd: float = 0.1,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Tight lateral-velocity tracking, only where a lateral command is given (|vy_cmd| >= min_cmd): the shared xy
    tracking tolerance (std .45 + .1/mps) paid 37 % of full reward for standing still under a 0.5 m/s strafe."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    err = torch.square(command[:, 1] - asset.data.root_link_lin_vel_b[:, 1])
    active = (torch.abs(command[:, 1]) >= min_cmd).float()
    return active * torch.exp(-err / (std * std))


def sprint_aim_low_bob_stability(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    min_fwd_cmd: float = 0.8,
    ang_vel_std: float = 0.35,
    vert_vel_std: float = 0.25,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Low-bob high-speed aiming stability reward for COMBAT sprint policies.

    Active when forward velocity command >= `min_fwd_cmd`. Rewards minimal pelvis/torso
    roll+pitch angular velocity (wx, wy) and vertical bob (vz) so an active weapon
    micro-gimbal stays well inside its ±8 deg stroke while sprinting at 2.5+ m/s.
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    active = (cmd[:, 0] >= min_fwd_cmd).float()
    ang_rp_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)
    vz_sq = torch.square(asset.data.root_link_lin_vel_b[:, 2])
    r_ang = torch.exp(-ang_rp_sq / (ang_vel_std * ang_vel_std))
    r_bob = torch.exp(-vz_sq / (vert_vel_std * vert_vel_std))
    return active * 0.5 * (r_ang + r_bob)


def strafe_low_bob_stability(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    min_lat_cmd: float = 0.25,
    ang_vel_std: float = 0.28,
    vert_vel_std: float = 0.20,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Suppress pelvis roll/pitch wobble and vertical bob during fast lateral/diagonal strafing."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    active = (torch.abs(cmd[:, 1]) >= min_lat_cmd).float()
    ang_rp_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)
    vz_sq = torch.square(asset.data.root_link_lin_vel_b[:, 2])
    r_ang = torch.exp(-ang_rp_sq / (ang_vel_std * ang_vel_std))
    r_bob = torch.exp(-vz_sq / (vert_vel_std * vert_vel_std))
    return active * 0.5 * (r_ang + r_bob)


def strafe_stance_width_clearance(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    min_lat_cmd: float = 0.25,
    min_width: float = 0.20,
    target_width: float = 0.28,
    std: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")),
) -> torch.Tensor:
    """Keep feet laterally separated (no scissoring / ankle clipping) during fast athletic side-shuffles."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    active = (torch.abs(cmd[:, 1]) >= min_lat_cmd).float()
    # Transform left - right foot delta into pelvis body frame y-axis
    if isinstance(asset_cfg.body_ids, slice):
        ids, _ = asset.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"))
        l_id, r_id = int(ids[0]), int(ids[1])
    else:
        l_id, r_id = int(asset_cfg.body_ids[0]), int(asset_cfg.body_ids[1])
    p_l = asset.data.body_link_pos_w[:, l_id]
    p_r = asset.data.body_link_pos_w[:, r_id]
    dp_w = p_l - p_r
    q = asset.data.root_link_quat_w  # (N, 4) wxyz
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # Body +y unit vector in world frame
    by_x = 2.0 * (qx * qy - qw * qz)
    by_y = 1.0 - 2.0 * (qx * qx + qz * qz)
    by_z = 2.0 * (qy * qz + qw * qx)
    lat_sep = dp_w[:, 0] * by_x + dp_w[:, 1] * by_y + dp_w[:, 2] * by_z
    # Reward clean positive lateral separation centered on target_width, penalize < min_width
    r_sep = torch.exp(-torch.square(lat_sep - target_width) / (std * std))
    scissor_pen = torch.clamp(min_width - lat_sep, min=0.0) * 4.0
    return active * (r_sep - scissor_pen)


def strafe_lateral_smoothness(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    min_lat_cmd: float = 0.20,
) -> torch.Tensor:
    """Penalize high-frequency action jitter on lateral-dominant leg DOFs (hip_roll, hip_yaw, ankle_roll) while strafing."""
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    active = (torch.abs(cmd[:, 1]) >= min_lat_cmd).float()
    act = env.action_manager.action
    prev = env.action_manager.prev_action
    # 12-DOF leg action order: [L_hip_p, L_hip_r, L_hip_y, L_knee, L_ank_p, L_ank_r, R_hip_p, R_hip_r, R_hip_y, R_knee, R_ank_p, R_ank_r]
    lat_idx = (1, 2, 5, 7, 8, 11)
    diff = act[:, lat_idx] - prev[:, lat_idx]
    return active * torch.sum(torch.square(diff), dim=1)


def strafe_yaw_hold(
    env: ManagerBasedRlEnv,
    twist_command_name: str = "twist",
    min_lat_cmd: float = 0.25,
    max_wz_cmd: float = 0.08,
    wz_std: float = 0.18,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward zero yaw-rate drift while strafing straight (|vy_cmd| >= min_lat_cmd and |wz_cmd| <= max_wz_cmd)."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(twist_command_name)
    assert cmd is not None
    active = ((torch.abs(cmd[:, 1]) >= min_lat_cmd) & (torch.abs(cmd[:, 2]) <= max_wz_cmd)).float()
    wz_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2])
    return active * torch.exp(-wz_sq / (wz_std * wz_std))
