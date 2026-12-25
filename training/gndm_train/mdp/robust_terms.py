"""Observation / reward terms for the robustness + skills training queue (`tasks/g1_robust_env_cfg.py`).

  * `height_scan_dropout`      noisy perception: per-ray dropout + per-step whole-scan offset (case 15)
  * `getup_*_rel`              get-up progress measured above the feet, so it works on stairs / slopes (case 1)
  * `crate_*`, `palm_*`        learned flat-palm crate push / brace skill (case 11)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.contact_sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


# --------------------------------------------------------------------------------------------------------------------
# Perception noise (case 15)
# --------------------------------------------------------------------------------------------------------------------
def height_scan_dropout(
  env: ManagerBasedRlEnv,
  inner: Callable[..., torch.Tensor],
  drop_prob: float = 0.05,
  offset_std: float = 0.02,
  **inner_params,
) -> torch.Tensor:
  """`inner` height scan with random ray dropout (dropped rays read the scan median) + a per-step scan offset."""
  h = inner(env, **inner_params)
  if drop_prob > 0.0:
    med = h.median(dim=1, keepdim=True).values
    mask = torch.rand_like(h) < drop_prob
    h = torch.where(mask, med.expand_as(h), h)
  if offset_std > 0.0:
    h = h + offset_std * torch.randn(h.shape[0], 1, device=h.device)
  return h


# --------------------------------------------------------------------------------------------------------------------
# Terrain-relative get-up (case 1)
# --------------------------------------------------------------------------------------------------------------------
STAND_PELVIS_ABOVE_FEET = 0.70


def _feet_z(asset: Entity) -> torch.Tensor:
  ids, _ = asset.find_bodies(list(_FEET))
  return asset.data.body_link_pos_w[:, ids, 2].min(dim=1).values


def _upright(asset: Entity) -> torch.Tensor:
  return torch.clamp(0.5 * (1.0 - asset.data.projected_gravity_b[:, 2]), 0.0, 1.0)


def _standing_rel(asset: Entity) -> torch.Tensor:
  rel = asset.data.root_link_pos_w[:, 2] - _feet_z(asset)
  return (rel > 0.62) & (_upright(asset) > 0.93)


def getup_height_rel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Pelvis height above the lowest foot, normalised by standing (works on stairs, slopes and flat ground)."""
  asset: Entity = env.scene[asset_cfg.name]
  rel = asset.data.root_link_pos_w[:, 2] - _feet_z(asset)
  return torch.clamp(rel / STAND_PELVIS_ABOVE_FEET, 0.0, 1.0)


def getup_head_height_rel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  ids, _ = asset.find_bodies(["torso_link"])
  rel = asset.data.body_link_pos_w[:, ids[0], 2] - _feet_z(asset)
  return torch.clamp(rel / 1.0, 0.0, 1.0)


def getup_stand_still_rel(
  env: ManagerBasedRlEnv, sensor_name: str = "feet_ground_contact", asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  standing = _standing_rel(asset).float()
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  feet = (found > 0).float().mean(dim=-1) if found is not None else torch.ones_like(standing)
  v = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
  w = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
  dq = asset.data.joint_pos - asset.data.default_joint_pos
  pose = torch.exp(-torch.sum(torch.square(dq), dim=1) / 2.0)
  return standing * (0.4 + 0.3 * feet + 0.15 * torch.exp(-(v * v + w * w) / 0.1) + 0.15 * pose)


# --------------------------------------------------------------------------------------------------------------------
# Flat-palm crate push / brace skill (case 11)
# --------------------------------------------------------------------------------------------------------------------
_CRATE = SceneEntityCfg("crate")
# Palm-face point and palm normal in the wrist_yaw_link frame (fingers along +x; left palm -y, right palm +y), the
# same geometry the deployment colliders (`sim/runners/run_paintball_sim.py`) and OffhandManipulator use.
PALM_FACE = {"left": (0.110, -0.026, 0.0), "right": (0.110, 0.026, 0.0)}
PALM_N_SIGN = {"left": -1.0, "right": 1.0}


def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  w, xyz = q[..., :1], q[..., 1:]
  t = 2.0 * torch.cross(xyz, v, dim=-1)
  return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_apply_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  qc = torch.cat([q[..., :1], -q[..., 1:]], dim=-1)
  return _quat_apply(qc, v)


def crate_obs(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE) -> torch.Tensor:
  """7-D: crate centre in the robot yaw frame (3), crate yaw relative to the robot (sin, cos), crate planar
  velocity in the robot yaw frame (2). Deployment reads the same from the router's crate perception."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  q = robot.data.root_link_quat_w
  rel_w = crate.data.root_link_pos_w - robot.data.root_link_pos_w
  rel_b = _quat_apply_inv(q, rel_w)
  fwd_r = _quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand_as(rel_w))
  fwd_c = _quat_apply(crate.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand_as(rel_w))
  yr = torch.atan2(fwd_r[:, 1], fwd_r[:, 0])
  yc = torch.atan2(fwd_c[:, 1], fwd_c[:, 0])
  dy = yc - yr
  v_b = _quat_apply_inv(q, crate.data.root_link_lin_vel_w)
  return torch.cat([rel_b, torch.sin(dy)[:, None], torch.cos(dy)[:, None], v_b[:, :2]], dim=1)


def _push_dir_w(robot: Entity) -> torch.Tensor:
  fwd = _quat_apply(robot.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=robot.data.root_link_quat_w.device).expand(robot.data.root_link_quat_w.shape[0], 3))
  fwd = fwd.clone()
  fwd[:, 2] = 0.0
  return fwd / fwd.norm(dim=1, keepdim=True).clamp_min(1e-6)


def crate_push_progress(
  env: ManagerBasedRlEnv, max_speed: float = 0.7, asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE
) -> torch.Tensor:
  """Crate speed along the robot heading (clipped to [0, max_speed])."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  v = (crate.data.root_link_lin_vel_w * _push_dir_w(robot)).sum(dim=1)
  return torch.clamp(v, 0.0, max_speed)


def _contact_any(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  return (found > 0).float()  # [B, n_primary]


def palm_crate_contact(env: ManagerBasedRlEnv, sensor_name: str = "palm_crate_contact") -> torch.Tensor:
  """Fraction of hands (0, 0.5, 1) whose PALM collider touches the crate."""
  return _contact_any(env, sensor_name).mean(dim=-1)


def finger_crate_contact(env: ManagerBasedRlEnv, sensor_name: str = "finger_crate_contact") -> torch.Tensor:
  """Fraction of hands whose FINGER/knuckle collider touches the crate (penalised: push with the palm, not a jab)."""
  return _contact_any(env, sensor_name).mean(dim=-1)


def palm_facing_crate(
  env: ManagerBasedRlEnv, near_m: float = 0.30, asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE
) -> torch.Tensor:
  """Palm normal aligned with the push direction, for hands near the crate face (mean over both hands)."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  push = _push_dir_w(robot)
  out = torch.zeros(push.shape[0], device=push.device)
  for side in ("left", "right"):
    ids, _ = robot.find_bodies([f"{side}_wrist_yaw_link"])
    q = robot.data.body_link_quat_w[:, ids[0]]
    p = robot.data.body_link_pos_w[:, ids[0]]
    y_axis = _quat_apply(q, torch.tensor([0.0, 1.0, 0.0], device=q.device).expand_as(p))
    n = PALM_N_SIGN[side] * y_axis
    face = _quat_apply(q, torch.tensor(PALM_FACE[side], device=q.device).expand_as(p)) + p
    d = torch.norm((face - crate.data.root_link_pos_w)[:, :2], dim=1)
    near = (d < 0.75 + near_m).float()  # crate half-depth ~0.38-0.52 + margin
    align = torch.clamp((n * push).sum(dim=1), 0.0, 1.0)
    out = out + 0.5 * near * align
  return out


def crate_standoff(
  env: ManagerBasedRlEnv, target_m: float = 0.75, asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE
) -> torch.Tensor:
  """Penalty on pelvis-to-crate-centre distance beyond `target_m` (stay at arm's length behind the crate)."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  d = torch.norm((crate.data.root_link_pos_w - robot.data.root_link_pos_w)[:, :2], dim=1)
  return torch.relu(d - target_m)


def body_crate_contact(env: ManagerBasedRlEnv, sensor_name: str = "body_crate_contact") -> torch.Tensor:
  """1 if any non-hand body (pelvis / torso / hips / knees / upper arms) touches the crate (penalised: v0 learned
  to shove the crate with the hip and knee instead of the palms)."""
  return _contact_any(env, sensor_name).amax(dim=-1)


from mjlab.managers.event_manager import requires_model_fields  # noqa: E402


@requires_model_fields("dof_damping")
def crate_free_damping(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  lin_range: tuple[float, float] = (3.0, 25.0),
  ang_damping: float = 40.0,
  crate_cfg: SceneEntityCfg = _CRATE,
) -> None:
  """Viscous drag on the crate's freejoint (course crate: xy slide joints, damping 8.5, no rotation).
  Same xy damping for both axes per env; z undamped; strong rotational damping keeps it from spinning."""
  crate: Entity = env.scene[crate_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  adr = crate.indexing.free_joint_v_adr.to(env.device).long()  # 6 dofs: lin xyz, ang xyz
  field = env.sim.model.dof_damping
  n = env_ids.numel()
  lin = torch.empty(n, device=env.device).uniform_(*lin_range)
  ids = env_ids.long()
  field[ids, adr[0]] = lin
  field[ids, adr[1]] = lin
  field[ids, adr[2]] = 0.0
  for k in (3, 4, 5):
    field[ids, adr[k]] = ang_damping


def crate_lateral_drift(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE
) -> torch.Tensor:
  """|crate velocity across the robot's heading| (m/s): pushing off-centre squirts the crate sideways."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  v_b = _quat_apply_inv(robot.data.root_link_quat_w, crate.data.root_link_lin_vel_w)
  return torch.abs(v_b[:, 1])


# ---------------------------------------------------------------------------------------------------------------------
# PalmPush v4: both palms on the face, lean into the push, feet under the hips (BONES-SEED box-push reference:
# pelvis ~35 deg forward + waist 0.31 rad, knees ~0.8 rad, hip roll ~0.04 rad)
# ---------------------------------------------------------------------------------------------------------------------
def both_palms_on_crate(env: ManagerBasedRlEnv, sensor_name: str = "palm_crate_contact") -> torch.Tensor:
  """1 only while BOTH palm colliders touch the crate."""
  return _contact_any(env, sensor_name).amin(dim=-1)


def push_lean(
  env: ManagerBasedRlEnv, target_rad: float = 0.35, std: float = 0.15, sensor_name: str = "palm_crate_contact",
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Torso pitched forward by ~target_rad (lean into the crate), paid only while a palm is on the crate."""
  robot: Entity = env.scene[asset_cfg.name]
  ids, _ = robot.find_bodies(["torso_link"])
  q = robot.data.body_link_quat_w[:, ids[0]]
  g = _quat_apply_inv(q, torch.tensor([0.0, 0.0, -1.0], device=q.device).expand(q.shape[0], 3))
  pitch = torch.atan2(g[:, 0], -g[:, 2])  # > 0: chest ahead of the hips
  on = _contact_any(env, sensor_name).amax(dim=-1)
  return on * torch.exp(-torch.square((pitch - target_rad) / std))


def stance_width_excess(env: ManagerBasedRlEnv, max_width_m: float = 0.28, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Lateral ankle separation (heading frame) beyond max_width_m: penalises the wide, knees-out crouch."""
  robot: Entity = env.scene[asset_cfg.name]
  ids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"])
  d = robot.data.body_link_pos_w[:, ids[0]] - robot.data.body_link_pos_w[:, ids[1]]
  d_b = _quat_apply_inv(robot.data.root_link_quat_w, d)
  return torch.relu(torch.abs(d_b[:, 1]) - max_width_m)


def knee_crouch_excess(env: ManagerBasedRlEnv, max_knee_rad: float = 0.95, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Mean knee flexion beyond max_knee_rad (deep crouch)."""
  robot: Entity = env.scene[asset_cfg.name]
  ids, _ = robot.find_joints(["left_knee_joint", "right_knee_joint"])
  return torch.relu(robot.data.joint_pos[:, ids].mean(dim=1) - max_knee_rad)


def palms_near_crate(
  env: ManagerBasedRlEnv, half_size: tuple[float, float, float] = (0.38, 0.52, 0.42), std_m: float = 0.10,
  asset_cfg: SceneEntityCfg = _ROBOT, crate_cfg: SceneEntityCfg = _CRATE,
) -> torch.Tensor:
  """Dense two-hand reach shaping: exp(-d / std) of the FARTHER palm's distance to the crate box surface, so the
  reward only grows when both palms come to the crate (v4 pushed one-handed, then with the shoulder)."""
  robot: Entity = env.scene[asset_cfg.name]
  crate: Entity = env.scene[crate_cfg.name]
  c = crate.data.root_link_pos_w
  qc = crate.data.root_link_quat_w
  h = torch.tensor(half_size, device=c.device)
  worst = torch.zeros(c.shape[0], device=c.device)
  for side in ("left", "right"):
    ids, _ = robot.find_bodies([f"{side}_wrist_yaw_link"])
    q = robot.data.body_link_quat_w[:, ids[0]]
    p = robot.data.body_link_pos_w[:, ids[0]]
    face = _quat_apply(q, torch.tensor(PALM_FACE[side], device=q.device).expand_as(p)) + p
    loc = _quat_apply_inv(qc, face - c)
    d = torch.norm(loc - torch.maximum(torch.minimum(loc, h), -h), dim=1)
    worst = torch.maximum(worst, d)
  return torch.exp(-worst / std_m)


def _palm_flat_press(env: ManagerBasedRlEnv, sensor_name: str, min_cos: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """[B, 2] (left, right): contact counts only when the palm FACE is pressed flat on the crate, i.e. the palm's
  outward normal is aligned with the contact normal (palm -> crate). The palm collider is a box, so plain contact
  also pays for its edges / thin sides (pushing with the blade of the hand) and the back of the hand."""
  robot: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  found = (sensor.data.found > 0).float()          # [B, 2]
  normal = sensor.data.normal                       # [B, 2, 3], global, primary -> secondary
  names = list(sensor.primary_names) if hasattr(sensor, "primary_names") else ["left_hand_palm_col", "right_hand_palm_col"]
  out = torch.zeros_like(found)
  for k, nm in enumerate(names):
    side = "left" if nm.startswith("left") else "right"
    ids, _ = robot.find_bodies([f"{side}_wrist_yaw_link"])
    q = robot.data.body_link_quat_w[:, ids[0]]
    n = PALM_N_SIGN[side] * _quat_apply(q, torch.tensor([0.0, 1.0, 0.0], device=q.device).expand(q.shape[0], 3))
    cos = (n * normal[:, k]).sum(dim=1)
    out[:, k] = found[:, k] * torch.clamp((cos - min_cos) / (1.0 - min_cos), 0.0, 1.0)
  return out


def palm_flat_press(env: ManagerBasedRlEnv, sensor_name: str = "palm_crate_press", min_cos: float = 0.85,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Mean over hands of the flat-palm press score."""
  return _palm_flat_press(env, sensor_name, min_cos, asset_cfg).mean(dim=-1)


def both_palms_flat(env: ManagerBasedRlEnv, sensor_name: str = "palm_crate_press", min_cos: float = 0.85,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Both palms pressed flat at once (min over hands)."""
  return _palm_flat_press(env, sensor_name, min_cos, asset_cfg).amin(dim=-1)
