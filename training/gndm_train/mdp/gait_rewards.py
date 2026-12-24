"""COMBAT v3 rewards: periodic gait schedule, tactical-walk smoothness, terrain-adaptive firing-stance precision.

All terms read the `gait` command (`GaitClockCommand`) and/or the twist command.
  * gait_contact_schedule       +  per-foot stance/swing agreement with the phase clock (moving envs)
  * tactical_walk_smoothness    -  pelvis vertical speed + roll/pitch rate while walking in the TACTICAL gait
  * aim_platform_precision      +  still-aiming envs: low pelvis angular + linear velocity (tight groups)
  * aim_support_centering       +  still-aiming envs: pelvis over the feet midpoint (on stairs the feet end up
                                   staggered on different treads; on slopes the torso has to stay plumb)
  * aim_stance_width            +  still-aiming envs: lateral foot spacing near a braced shooting width
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .gait_command import GAIT_TACTICAL, GaitClockCommand
from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def _still(env: ManagerBasedRlEnv, twist_command_name: str = "twist", deadband: float = 0.05) -> torch.Tensor:
    cmd = env.command_manager.get_command(twist_command_name)
    return (torch.norm(cmd[:, :2], dim=1) < deadband) & (torch.abs(cmd[:, 2]) < deadband)


def _still_on_feet(env: ManagerBasedRlEnv, twist_command_name: str = "twist") -> torch.Tensor:
    still = _still(env, twist_command_name)
    term = env.command_manager.get_term("rifle_aim")
    if isinstance(term, RifleAimStanceCommand):
        still = still & (~term.is_kneel)
    return still


def _foot_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor | None:
    if sensor_name not in env.scene.sensors:
        return None
    found = env.scene[sensor_name].data.found
    if found is None:
        return None
    return (found.reshape(env.num_envs, -1)[:, :2] > 0).float()


def gait_contact_schedule(
    env: ManagerBasedRlEnv, command_name: str = "gait", sensor_name: str = "feet_ground_contact"
) -> torch.Tensor:
    """Fraction of feet whose contact state matches the clock (left foot phase phi, right phi + 0.5), in [-1, 1]."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    c = _foot_contacts(env, sensor_name)
    if c is None:
        return torch.zeros(env.num_envs, device=env.device)
    ph = torch.stack([term.phase, torch.remainder(term.phase + 0.5, 1.0)], dim=1)
    want_stance = (ph < term.duty.unsqueeze(1)).float()
    match = 1.0 - torch.abs(want_stance - c)  # 1 match, 0 mismatch
    return term.moving().float() * (2.0 * match.mean(dim=1) - 1.0)


def gait_stance_lift(
    env: ManagerBasedRlEnv, command_name: str = "gait", sensor_name: str = "feet_ground_contact",
    gait_ids: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Penalty (negative weight): number of feet off the ground while the clock says stance (moving envs), in [0, 2].

    gait_contact_schedule scores the stance/swing agreement symmetrically, so a quick extra tap in the middle of a
    stance costs little: COMBAT v4 learned to put each foot down twice per clock cycle (short, shuffling steps). This
    makes every mid-stance lift cost the full weight, so one swing per foot per cycle is the cheap gait.
    `gait_ids` limits it to those clock gaits (None = all).
    """
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    c = _foot_contacts(env, sensor_name)
    if c is None:
        return torch.zeros(env.num_envs, device=env.device)
    ph = torch.stack([term.phase, torch.remainder(term.phase + 0.5, 1.0)], dim=1)
    want_stance = (ph < term.duty.unsqueeze(1)).float()
    act = term.moving().float() * _gait_mask(term, gait_ids)
    return act * (want_stance * (1.0 - c)).sum(dim=1)


def gait_contact_schedule_masked(
    env: ManagerBasedRlEnv, command_name: str = "gait", sensor_name: str = "feet_ground_contact",
    gait_ids: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """gait_contact_schedule limited to the clock gaits in `gait_ids` (None = all): extra clock weight for some gaits."""
    term = env.command_manager.get_term(command_name)
    return gait_contact_schedule(env, command_name, sensor_name) * _gait_mask(term, gait_ids)


def gait_step_length(
    env: ManagerBasedRlEnv, command_name: str = "gait", twist_command_name: str = "twist",
    gait_ids: tuple[int, ...] | None = None, min_target: float = 0.12, max_target: float = 0.35,
    flat_only: bool = False, off_stairs: bool = False,
) -> torch.Tensor:
    """Reward in [0, 1]: fore-aft foot split along the heading, relative to the step length the command needs at the
    clock's step rate (|vx| / (2 f), clamped to [min_target, max_target] m), while walking forward in `gait_ids`.

    A walker at speed v and cadence 2f (steps / s) splits its feet by ~v / (2 f) at every touchdown; a shuffler keeps
    them together and steps more often. Dense and capped at the target, so overstriding earns nothing extra.
    """
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    robot = env.scene["robot"]
    if not hasattr(robot, "_gndm_gait_foot_bids"):
        fids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        robot._gndm_gait_foot_bids = (fids[0], fids[1])  # type: ignore[attr-defined]
    lf, rf = robot._gndm_gait_foot_bids  # type: ignore[attr-defined]
    pos = robot.data.body_link_pos_w
    d = pos[:, lf, :2] - pos[:, rf, :2]
    q = robot.data.root_link_quat_w  # w, x, y, z
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    split = torch.abs(d[:, 0] * torch.cos(yaw) + d[:, 1] * torch.sin(yaw))
    cmd = env.command_manager.get_command(twist_command_name)
    vx = torch.abs(cmd[:, 0])
    freq = term._freq[term.gait] * term.freq_scale
    target = torch.clamp(vx / (2.0 * freq), min_target, max_target)
    walking = (vx > 0.25).float() * _gait_mask(term, gait_ids)
    if flat_only:
        walking = walking * _flat_mask(env)
    if off_stairs:
        walking = walking * _off_stairs_mask(env)
    return walking * torch.clamp(split / target, max=1.0)


def gait_walk_speed_tracking(
    env: ManagerBasedRlEnv, command_name: str = "gait", twist_command_name: str = "twist",
    gait_ids: tuple[int, ...] | None = None, std: float = 0.12, flat_only: bool = False, off_stairs: bool = False,
) -> torch.Tensor:
    """Reward in [0, 1]: tight forward-speed tracking (body frame) while walking forward in `gait_ids`.

    The generic tracking term (std 0.45 m/s) barely notices a 0.1-0.15 m/s shortfall, and stride v2 walked at
    ~0.5 m/s for ~0.6 commanded: with one step per foot per clock cycle that caps the step at ~18 cm.
    """
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    robot = env.scene["robot"]
    vx = robot.data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command(twist_command_name)
    walking = (torch.abs(cmd[:, 0]) > 0.25).float() * _gait_mask(term, gait_ids)
    if flat_only:
        walking = walking * _flat_mask(env)
    if off_stairs:
        walking = walking * _off_stairs_mask(env)
    return walking * torch.exp(-torch.square(cmd[:, 0] - vx) / (std * std))


_FLAT_TERRAINS = ("flat", "hf_pyramid_slope", "hf_pyramid_slope_inv")


def _flat_mask(env: ManagerBasedRlEnv, names: tuple[str, ...] = _FLAT_TERRAINS) -> torch.Tensor:
    """1 for envs on flat / gentle-slope sub-terrains, 0 on stairs, steps, rough ground (1 everywhere without types)."""
    terrain = getattr(env.scene, "terrain", None)
    tgen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is None or tgen is None or getattr(terrain, "terrain_types", None) is None:
        return torch.ones(env.num_envs, device=env.device)
    if not hasattr(env, "_gndm_flat_type_ids"):
        ids = [i for i, n in enumerate(tgen.sub_terrains.keys()) if n in names]
        env._gndm_flat_type_ids = torch.tensor(ids, dtype=torch.long, device=env.device)  # type: ignore[attr-defined]
    return torch.isin(terrain.terrain_types, env._gndm_flat_type_ids).float()  # type: ignore[attr-defined]


def _off_stairs_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
    """1 for envs on any sub-terrain without stairs (flat, slopes, ramps, hurdles), 0 on stair terrains."""
    terrain = getattr(env.scene, "terrain", None)
    tgen = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if terrain is None or tgen is None or getattr(terrain, "terrain_types", None) is None:
        return torch.ones(env.num_envs, device=env.device)
    if not hasattr(env, "_gndm_offstair_type_ids"):
        ids = [i for i, n in enumerate(tgen.sub_terrains.keys()) if "stair" not in n and "switchback" not in n]
        env._gndm_offstair_type_ids = torch.tensor(ids, dtype=torch.long, device=env.device)  # type: ignore[attr-defined]
    return torch.isin(terrain.terrain_types, env._gndm_offstair_type_ids).float()  # type: ignore[attr-defined]


def _gait_mask(term: GaitClockCommand, gait_ids: tuple[int, ...] | None) -> torch.Tensor:
    if gait_ids is None:
        return torch.ones_like(term.phase)
    m = torch.zeros_like(term.phase)
    for g in gait_ids:
        m = m + (term.gait == g).float()
    return m.clamp(max=1.0)


def tactical_walk_smoothness(env: ManagerBasedRlEnv, command_name: str = "gait") -> torch.Tensor:
    """Penalty (negative weight): pelvis vertical speed^2 + roll/pitch rate^2 in the moving TACTICAL gait."""
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, GaitClockCommand)
    robot = env.scene["robot"]
    vz = robot.data.root_link_lin_vel_w[:, 2]
    w = robot.data.root_link_ang_vel_b[:, :2]
    act = ((term.gait == GAIT_TACTICAL) & term.moving()).float()
    return act * (vz.square() + 0.25 * w.square().sum(dim=1))


def aim_platform_precision(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", std: float = 0.25
) -> torch.Tensor:
    """Still-aiming envs: exp(-(|w_pelvis|^2 + 4 |v_pelvis|^2) / std^2). The rifle is carried by the torso, so a quiet
    pelvis is what makes shots group tightly (recoil events keep perturbing it)."""
    robot = env.scene["robot"]
    w = robot.data.root_link_ang_vel_b
    v = robot.data.root_link_lin_vel_b
    e = w.square().sum(dim=1) + 4.0 * v.square().sum(dim=1)
    return _still(env, twist_command_name).float() * torch.exp(-e / (std * std))


def aim_support_centering(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", std: float = 0.06
) -> torch.Tensor:
    """Still-aiming envs: pelvis (xy) over the midpoint of the two feet. On stairs / slopes the feet sit at different
    heights, so the policy has to stagger them and lean the torso to keep the centre of mass over the support."""
    robot = env.scene["robot"]
    fids, _ = robot.find_bodies(_FEET, preserve_order=True)
    fp = robot.data.body_link_pos_w[:, fids, :2]
    mid = fp.mean(dim=1)
    d2 = (robot.data.root_link_pos_w[:, :2] - mid).square().sum(dim=1)
    return _still_on_feet(env, twist_command_name).float() * torch.exp(-d2 / (std * std))


def aim_stance_width(
    env: ManagerBasedRlEnv, twist_command_name: str = "twist", target: float = 0.26, std: float = 0.06
) -> torch.Tensor:
    """Still-aiming envs: lateral (body-frame y) foot spacing near a braced shooting width (~shoulder width)."""
    robot = env.scene["robot"]
    fids, _ = robot.find_bodies(_FEET, preserve_order=True)
    fp = robot.data.body_link_pos_w[:, fids, :2]
    d = fp[:, 0] - fp[:, 1]
    # project onto the pelvis lateral axis (yaw-only)
    q = robot.data.root_link_quat_w
    yaw = torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    lat = -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
    return _still_on_feet(env, twist_command_name).float() * torch.exp(-((lat.abs() - target) ** 2) / (std * std))


def waist_yaw_while_moving(env: ManagerBasedRlEnv, twist_command_name: str = "twist") -> torch.Tensor:
    """Penalty (negative weight): waist-yaw angle^2 while moving. A 29-DOF policy can 'track' a torso yaw-rate command
    by twisting the waist while the legs (pelvis) walk off course; deployment steers by the pelvis heading."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(["waist_yaw_joint"])
    q = robot.data.joint_pos[:, jids[0]] - robot.data.default_joint_pos[:, jids[0]]
    cmd = env.command_manager.get_command(twist_command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) > 0.15) | (torch.abs(cmd[:, 2]) > 0.2)
    return moving.float() * q.square()


_ARM_JOINTS = [
    f"{s}_{j}_joint" for s in ("left", "right")
    for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]


def arm_swing_band(env: ManagerBasedRlEnv, band: float = 0.40) -> torch.Tensor:
    """Penalty (negative weight): arm joints beyond +-`band` rad of the ready pose, squared. Arms stay free to counter-
    swing and catch balance inside the band (not tucked, still manipulation-ready); flailing / outstretched arms cost."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(_ARM_JOINTS, preserve_order=True)
    dq = (robot.data.joint_pos[:, jids] - robot.data.default_joint_pos[:, jids]).abs()
    return torch.clamp(dq - band, min=0.0).square().sum(dim=1)


def leg_frontal_posture(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalty (negative weight): hip roll^2 + hip yaw^2 (knock-knees / splayed, twisting legs). Real humanoid gaits keep
    the legs in the sagittal plane and steer with small hip-yaw steps."""
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(
        ["left_hip_roll_joint", "right_hip_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint"], preserve_order=True
    )
    d = robot.data.joint_pos[:, jids] - robot.data.default_joint_pos[:, jids]
    return d.square().sum(dim=1)


def rifle_world_contact(env: ManagerBasedRlEnv, sensor_name: str = "rifle_world_contact") -> torch.Tensor:
    """Penalty (negative weight): 1 while the rifle collision proxies touch the world (muzzle in a wall / door frame,
    slung stock scraping a rail)."""
    if sensor_name not in env.scene.sensors:
        return torch.zeros(env.num_envs, device=env.device)
    found = env.scene[sensor_name].data.found
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    return (found.reshape(env.num_envs, -1) > 0).any(dim=1).float()
