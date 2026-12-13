"""Custom tactical events: M4A1 recoil impulses, payload mass randomization, decoupled upper-body drive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .rifle_aim_command import RifleAimStanceCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_TORSO_ASSET_CFG = SceneEntityCfg("robot", body_names=("torso_link",))


def apply_rifle_recoil_impulse(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    *,
    kick_back_vel_range: tuple[float, float] = (0.04, 0.22),
    pitch_up_angvel_range: tuple[float, float] = (0.05, 0.35),
    yaw_jitter_angvel_range: tuple[float, float] = (-0.15, 0.15),
    burst_prob: float = 0.65,
    asset_cfg: SceneEntityCfg = _TORSO_ASSET_CFG,
) -> None:
    """Inject realistic M4A1 single-shot / burst recoil impulses into G1's base velocity.

    Applies backward linear velocity kick (-X in body heading) + upward pitch & slight
    yaw angular-velocity perturbation so the policy learns to absorb gunshot recoil
    mid-stride on 15 cm stairs, ramps, and while crouching!
    """
    ids = resolve_env_ids(env, env_ids)
    n = len(ids)
    if n == 0:
        return

    fire_mask = torch.rand(n, device=env.device) < burst_prob
    fire_ids = ids[fire_mask]
    m = len(fire_ids)
    if m == 0:
        return

    robot: Entity = env.scene[asset_cfg.name]
    root_vel = robot.data.root_link_vel_w[fire_ids].clone()  # (m, 6): [vx, vy, vz, wx, wy, wz]
    root_quat = robot.data.root_link_quat_w[fire_ids]        # (m, 4): [w, x, y, z]

    # Compute robot world heading forward unit vector from quaternion
    w, x, y, z = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    fwd_x = 1.0 - 2.0 * (y * y + z * z)
    fwd_y = 2.0 * (x * y + w * z)
    norm = torch.clamp(torch.sqrt(fwd_x * fwd_x + fwd_y * fwd_y), min=1e-6)
    fwd_x = fwd_x / norm
    fwd_y = fwd_y / norm

    kb_lo, kb_hi = kick_back_vel_range
    pu_lo, pu_hi = pitch_up_angvel_range
    yj_lo, yj_hi = yaw_jitter_angvel_range

    kick_back = kb_lo + (kb_hi - kb_lo) * torch.rand(m, device=env.device)
    pitch_up = pu_lo + (pu_hi - pu_lo) * torch.rand(m, device=env.device)
    yaw_jit = yj_lo + (yj_hi - yj_lo) * torch.rand(m, device=env.device)

    # Apply backward kick along -fwd_xy + slight pitch-up (-wy in body / right axis) + yaw jitter
    root_vel[:, 0] -= kick_back * fwd_x
    root_vel[:, 1] -= kick_back * fwd_y
    root_vel[:, 4] -= pitch_up
    root_vel[:, 5] += yaw_jit

    robot.write_root_link_velocity_to_sim(root_vel, env_ids=fire_ids)


def randomize_rifle_payload_mass(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    *,
    mass_range_kg: tuple[float, float] = (0.0, 3.2),
    body_name: str = "torso_link",
) -> None:
    """Domain-randomize extra mass (0–3.2 kg) on torso/hands to cover lightweight sim & real rifles."""
    ids = resolve_env_ids(env, env_ids)
    if len(ids) == 0:
        return

    robot: Entity = env.scene["robot"]
    body_ids, _ = robot.find_bodies([body_name])
    if not body_ids:
        return
    bid = body_ids[0]

    # Store nominal mass once on first call so randomization doesn't drift across resets
    if not hasattr(robot, "_gndm_nominal_torso_mass"):
        robot._gndm_nominal_torso_mass = env.sim.model.body_mass[0, bid].clone()  # type: ignore[attr-defined]

    m_lo, m_hi = mass_range_kg
    extra = m_lo + (m_hi - m_lo) * torch.rand(len(ids), device=env.device)
    env.sim.model.body_mass[ids, bid] = robot._gndm_nominal_torso_mass + extra  # type: ignore[attr-defined]


def apply_upper_body_aim_targets(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    *,
    command_name: str = "rifle_aim",
) -> None:
    """Drive G1's 17 upper-body joint position targets directly from `RifleAimStanceCommand`.

    Used by `GNDM-Paintball-Decoupled-G1-v0` (where RL outputs ONLY the 12 leg DOFs and
    the upper body tracks analytical/IK rifle-aiming targets every physics step, matching
    runtime deployment 1-to-1!).
    """
    ids = resolve_env_ids(env, env_ids)
    if len(ids) == 0:
        return
    term = env.command_manager.get_term(command_name)
    assert isinstance(term, RifleAimStanceCommand), f"Expected RifleAimStanceCommand for '{command_name}'."
    robot: Entity = env.scene[term.cfg.entity_name]
    robot.set_joint_position_target(
        term.upper_target_17[ids],
        joint_ids=term.upper_joint_ids,
        env_ids=ids,
    )
