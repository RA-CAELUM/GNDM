"""Robustness + skills training queue (cases 1-15 of the training review). Each stage fine-tunes its predecessor.

COMBAT lineage (`gndm_g1_paintball_decoupled_v3` experiment; 12-DOF legs, obs 297 unchanged so every stage resumes):
  v5 robust   pushes/shoves (2), motor latency + PD-gain + torque-limit DR (3, 14), noisy/dropout height scan (15),
              flying starts out of locomotion for draw/sling hand-overs (4), fast stop/start/side-step/backpedal (9)
  v6 aim/CQB  aim on stairs + slopes (5), fast target switching (6), recoil in every stance (7),
              walled corridors + doorways + corner jog with the rifle collision proxies (8), crouch-run share (10)

GENERAL lineage (`gndm_g1_athletic_stairs`; 29-DOF slung rifle, obs 286 unchanged):
  v5 robust   (2, 3, 4, 9, 14, 15) + heavy off-centre payload / casualty-carry loads (13) + corridors (8)

Skills:
  GetUp v1    get up on stairs / switchback / ramps with terrain-relative progress rewards (1)
  PalmPush v0 learned flat-palm crate push / brace: palm-face contact rewarded, finger/knuckle contact penalised,
              crate progress, arm's-length standoff (11). obs = GENERAL 286 + crate 7 (warm start: append columns)
  Kick v2     robust kick on uneven footing with pushes + hardware DR and a firmer plant / recovery (12)

Training-time disturbances (pushes, shoves, payload wrenches) are perturbations of the simulated world only; the
deployed policies still run with zero `qfrc_applied` / `xfrc_applied`.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import mujoco

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import BoxFlatTerrainCfg, BoxRandomGridTerrainCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gndm_train.mdp import robust_terms as rt
from gndm_train.mdp.turn_command import TurnInPlaceVelocityCommandCfg
from gndm_train.terrains.cqb_terrains import CqbCorridorTerrainCfg, FlankedStairsTerrainCfg, PlatformBeamTerrainCfg

_REPO = Path(__file__).resolve().parents[3]


# ----------------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------------
def _hardware_dr(cfg: ManagerBasedRlEnvCfg) -> None:
  """Cases 3 + 14: 0-15 ms motor command latency, PD gain scatter, 80-100 % torque limits, wider foot friction."""
  for act in cfg.scene.entities["robot"].articulation.actuators:
    act.delay_min_lag = 0
    act.delay_max_lag = 3  # physics steps of 5 ms
  cfg.events["pd_gain_dr"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={"kp_range": (0.85, 1.15), "kd_range": (0.80, 1.20), "asset_cfg": SceneEntityCfg("robot"), "operation": "scale"},
  )
  cfg.events["effort_limit_dr"] = EventTermCfg(
    func=dr.effort_limits,
    mode="startup",
    params={"effort_limit_range": (0.80, 1.00), "asset_cfg": SceneEntityCfg("robot"), "operation": "scale"},
  )
  if "foot_friction" in cfg.events:
    cfg.events["foot_friction"].params["ranges"] = (0.20, 1.30)


def _pushes(cfg: ManagerBasedRlEnvCfg, scale: float = 1.0) -> None:
  """Case 2: harder velocity pushes + timed torso shoves (bumping a door frame / teammate)."""
  if "push_robot" in cfg.events:
    pr = cfg.events["push_robot"]
    pr.interval_range_s = (3.0, 6.0) if scale >= 1.0 else (5.0, 10.0)
    pr.params["velocity_range"] = {
      "x": (-0.8 * scale, 0.8 * scale),
      "y": (-0.7 * scale, 0.7 * scale),
      "z": (-0.3, 0.3),
      "roll": (-0.5 * scale, 0.5 * scale),
      "pitch": (-0.5 * scale, 0.5 * scale),
      "yaw": (-0.8 * scale, 0.8 * scale),
    }
  cfg.events["torso_shove"] = EventTermCfg(
    func=envs_mdp.apply_body_impulse,
    mode="step",
    params={
      "force_range": (-140.0 * scale, 140.0 * scale),
      "torque_range": (-8.0, 8.0),
      "duration_s": (0.08, 0.30),
      "cooldown_s": (3.0, 8.0),
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "body_point_offset": (0.0, 0.0, 0.15),
    },
  )


def _scan_dropout(cfg: ManagerBasedRlEnvCfg, drop_prob: float = 0.05, offset_std: float = 0.02) -> None:
  """Case 15: noisy perception (ray dropout + scan offset) on the actor's height scan (critic stays clean)."""
  t = cfg.observations["actor"].terms.get("height_scan")
  if t is None or t.func is rt.height_scan_dropout:
    return
  t.params = {"inner": t.func, "drop_prob": drop_prob, "offset_std": offset_std, **t.params}
  t.func = rt.height_scan_dropout


def _flying_starts(cfg: ManagerBasedRlEnvCfg) -> None:
  """Case 4: episodes start already moving (the router hands over mid-stride on draw / sling)."""
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.5, 1.2),
    "y": (-0.35, 0.35),
    "z": (-0.1, 0.1),
    "roll": (-0.2, 0.2),
    "pitch": (-0.2, 0.2),
    "yaw": (-0.6, 0.6),
  }


def _stop_start(cfg: ManagerBasedRlEnvCfg) -> None:
  """Case 9: quicker command changes (sprint -> stop, side-step to cover, backpedal)."""
  tw = cfg.commands["twist"]
  assert isinstance(tw, UniformVelocityCommandCfg)
  tw.resampling_time_range = (1.5, 4.0)
  tw.rel_standing_envs = max(tw.rel_standing_envs, 0.2)


def _set_terrains(cfg: ManagerBasedRlEnvCfg, props: dict[str, float], extra: dict | None = None) -> None:
  cfg.scene.terrain = copy.deepcopy(cfg.scene.terrain)  # never edit the shared generator in place
  gen = cfg.scene.terrain.terrain_generator
  subs = gen.sub_terrains
  for name, sub in (extra or {}).items():
    sub.size = gen.size
    subs[name] = sub
  for name, p in props.items():
    if name in subs:
      subs[name].proportion = p
  gen.num_cols = len(subs)
  _contact_budget(cfg)


def _contact_budget(cfg: ManagerBasedRlEnvCfg) -> None:
  """Walls, rifle proxies and the crate add contacts: per-world budget 128 contacts / 2500 constraint rows."""
  cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 128)
  cfg.sim.njmax = max(int(cfg.sim.njmax or 0), 2500)


def _add_hand_colliders(cfg: ManagerBasedRlEnvCfg) -> None:
  """Deployment-matched palm + finger box colliders on both wrist_yaw_links (replacing the stock hand capsule)."""
  robot = cfg.scene.entities["robot"]
  base_spec_fn = robot.spec_fn

  def spec_fn():
    spec = base_spec_fn()
    for side, y_sign in (("left", -1.0), ("right", 1.0)):
      b = spec.body(f"{side}_wrist_yaw_link")
      for g in b.geoms:
        if g.name == f"{side}_hand_collision":
          g.contype = 0
          g.conaffinity = 0
      for name, pos, size in (
        (f"{side}_hand_palm_col", (0.105, y_sign * 0.006, 0.002), (0.045, 0.020, 0.038)),
        (f"{side}_hand_fingers_col", (0.165, y_sign * 0.012, 0.002), (0.026, 0.018, 0.036)),
      ):
        b.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, density=0.0,
                   contype=1, conaffinity=1, friction=(0.9, 0.005, 0.0001), rgba=(0.8, 0.8, 0.8, 0.0))
    return spec

  robot.spec_fn = spec_fn
  # mjlab's G1 CollisionCfg disables geoms not named `*_collision` and re-enables the stock hand capsule; apply a
  # second CollisionCfg after it: palm/finger boxes on, stock hand capsule off (deployment has no such capsule).
  from mjlab.utils.spec_config import CollisionCfg

  robot.collisions = tuple(robot.collisions) + (
    CollisionCfg(geom_names_expr=(r"(left|right)_hand_(palm|fingers)_col",), contype=1, conaffinity=1, condim=3, priority=0,
                 disable_other_geoms=False),
    CollisionCfg(geom_names_expr=(r"(left|right)_hand_collision",), contype=0, conaffinity=0, condim=3, priority=0,
                 disable_other_geoms=False),
  )


def _crate_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="crate")
  body.add_freejoint(name="crate_joint")
  body.add_geom(name="crate_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.38, 0.52, 0.42), mass=22.0,
                friction=(0.25, 0.005, 0.0001), rgba=(0.85, 0.45, 0.10, 1.0))
  return spec


# ----------------------------------------------------------------------------------------------------------------------
# COMBAT lineage
# ----------------------------------------------------------------------------------------------------------------------
def gndm_paintball_v5_robust_env_cfg(play: bool = False, push_scale: float = 1.0) -> ManagerBasedRlEnvCfg:
  from gndm_train.tasks.g1_paintball_env_cfg import gndm_paintball_decoupled_v4_env_cfg

  cfg = gndm_paintball_decoupled_v4_env_cfg(play=play)
  if not play:
    _hardware_dr(cfg)
    _pushes(cfg, push_scale)
    _scan_dropout(cfg)
    _flying_starts(cfg)
  _stop_start(cfg)
  return cfg


def gndm_paintball_v5b_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v5 with ~half-strength pushes: full-strength v5 (140 N shoves every 3-8 s) degraded deployment aim/tracking."""
  return gndm_paintball_v5_robust_env_cfg(play=play, push_scale=0.45)


def gndm_paintball_v6_aim_cqb_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = gndm_paintball_v5b_env_cfg(play=play)
  # (5) more stairs / switchback / slopes (still-aiming envs land there too) + (8) CQB corridors
  _set_terrains(
    cfg,
    {"tc_stairs_up": 0.12, "tc_stairs_down": 0.10, "tc_switchback": 0.10, "tc_ramp_up": 0.08, "tc_ramp_down": 0.08,
     "cqb_corridor": 0.14, "platform_beam": 0.12},
    extra={"cqb_corridor": CqbCorridorTerrainCfg(proportion=0.14),
           "platform_beam": PlatformBeamTerrainCfg(proportion=0.12)},  # course beam (v3+ freeze in front of it)
  )
  aim = cfg.commands["rifle_aim"]
  aim.resampling_time_range = (1.0, 2.5)  # (6) fast target switching
  aim.aim_extreme_prob = 0.5
  aim.crouch_run_speed_range = (0.8, 2.4)  # (10) crouch-running share / speed
  aim.crouch_run_prob = 0.65
  if not play and "rifle_recoil" in cfg.events:  # (7) recoil in every stance, bursts
    rc = cfg.events["rifle_recoil"]
    rc.interval_range_s = (0.6, 1.8)
    rc.params.update({"kick_back_vel_range": (0.03, 0.14), "pitch_up_angvel_range": (0.05, 0.22), "burst_prob": 0.7})
  return cfg


def gndm_paintball_v6a_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Ablation of v6: v5b + v6's terrain mix only (stairs/CQB/beam); v5b aim & recoil (v6's bursts/extreme aim regressed)."""
  cfg = gndm_paintball_v5b_env_cfg(play=play)
  _set_terrains(
    cfg,
    {"tc_stairs_up": 0.12, "tc_stairs_down": 0.10, "tc_switchback": 0.10, "tc_ramp_up": 0.08, "tc_ramp_down": 0.08,
     "cqb_corridor": 0.14, "platform_beam": 0.12},
    extra={"cqb_corridor": CqbCorridorTerrainCfg(proportion=0.14),
           "platform_beam": PlatformBeamTerrainCfg(proportion=0.12)},
  )
  return cfg


def gndm_paintball_v6b_slow_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v6a + slow-walk / pivot / creep commands. Deployment: COMBAT v3+ stands still at 0.3-0.4 m/s commands
  (the course's step-up / beam / stones legs), so the beam 'freeze' was a low-speed deadband."""
  cfg = gndm_paintball_v6a_terrain_env_cfg(play=play)
  _turn_in_place(cfg, pivot=0.06, creep=0.06, slow=0.18)
  cfg.commands["twist"].slow_wz = 0.5  # walk-and-turn: v6a stood still at cmd (+0.64, 0, -0.45)
  return cfg


def gndm_paintball_v6c_style_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v6a + a gentler slow-walk / turn share than v6b (v6b: 18 % slow walk -> 30 m sprint 11 s -> 39 s in the course)
  + AMP mocap style prior on the 12 leg joints (walk / run / sprint clips keep a real gait at low and high speed)."""
  from gndm_train.mdp.amp_style import CSV_JOINTS, amp_style

  cfg = gndm_paintball_v6a_terrain_env_cfg(play=play)
  _turn_in_place(cfg, pivot=0.04, creep=0.04, slow=0.08)
  cfg.commands["twist"].slow_wz = 0.5
  cfg.rewards["amp_style"] = RewardTermCfg(
    func=amp_style, weight=2.0,
    params={"clips": ("walk*.csv", "run*.csv", "sprint*.csv"), "joints": CSV_JOINTS[:12], "lr": 1e-4},
  )
  return cfg


def gndm_paintball_v7_strafe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v6c + strafe-while-aiming. Deployment probe: COMBAT v4 / v6b covered 10-25 % of a 0.5 m/s lateral command
  (right strafe ~0) and yawed 20-300 deg with wz = 0, so slalom legs were turn-point-walk. Root cause shared with the
  low-speed deadband: the xy tracking tolerance (std .45 + .1/mps) paid 37 % of full reward for standing still.
  * 18 % strafe envs: |vy| .25-.6, vx -.3..+.3, heading HELD (aim command keeps sampling independently -> aim while
    strafing, strafe while aiming)
  * tighter linear tracking at low speed (std .20 + .15/mps; sprint tolerance about unchanged)
  * dedicated lateral tracking term (std .15) where |vy_cmd| >= .1"""
  from gndm_train.mdp import tactical_rewards as tr

  cfg = gndm_paintball_v6c_style_env_cfg(play=play)
  cfg.commands["twist"].rel_strafe_envs = 0.18
  cfg.rewards["track_linear_velocity"].params.update({"std": 0.20, "std_per_mps": 0.15})
  cfg.rewards["track_lateral_velocity"] = RewardTermCfg(func=tr.track_lin_vel_y, weight=2.5, params={"std": 0.15})
  return cfg


def gndm_paintball_v7b_strafe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v7's strafe / tracking changes WITHOUT the AMP style prior, on v6a (resume from v4). Course v18: COMBAT v7 (v6c
  lineage, AMP legs) strafed 3-5x more than v4 but lost v4's sprint (22.8 s vs 11.1 s / 30 m) and stalled at the beam
  platform; its right strafe stayed weak (.2-.5 m vs 1.5-1.8 m left for a 2 m command) -> 65 % of strafes go right."""
  from gndm_train.mdp import tactical_rewards as tr

  cfg = gndm_paintball_v6a_terrain_env_cfg(play=play)
  _turn_in_place(cfg, pivot=0.04, creep=0.04, slow=0.08)
  tw = cfg.commands["twist"]
  tw.slow_wz = 0.5
  tw.rel_strafe_envs = 0.18
  tw.strafe_right_frac = 0.65
  cfg.rewards["track_linear_velocity"].params.update({"std": 0.20, "std_per_mps": 0.15})
  cfg.rewards["track_lateral_velocity"] = RewardTermCfg(func=tr.track_lin_vel_y, weight=2.5, params={"std": 0.15})
  return cfg


def gndm_paintball_v7c_strafe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Strafe on v4's OWN env (no v5b / v6a changes, no AMP, v4's linear tracking tolerance kept). Course v22: v7b (v6a
  base, tightened tracking) lost the sprint (63.8 s / 30 m vs 11.1) and stalled at the hand door like v6a.
  15 % strafe envs (65 % right, heading held) + lateral tracking term only."""
  from gndm_train.mdp import tactical_rewards as tr
  from gndm_train.tasks.g1_paintball_env_cfg import gndm_paintball_decoupled_v4_env_cfg

  cfg = gndm_paintball_decoupled_v4_env_cfg(play=play)
  _turn_in_place(cfg, pivot=0.0, creep=0.0, slow=0.0)
  tw = cfg.commands["twist"]
  tw.rel_strafe_envs = 0.15
  tw.strafe_right_frac = 0.65
  cfg.rewards["track_lateral_velocity"] = RewardTermCfg(func=tr.track_lin_vel_y, weight=2.0, params={"std": 0.15})
  return cfg


# ----------------------------------------------------------------------------------------------------------------------
# GENERAL lineage
# ----------------------------------------------------------------------------------------------------------------------
def gndm_athletic_v5_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_rifle_col_env_cfg

  cfg = gndm_athletic_rifle_col_env_cfg(play=play)
  if not play:
    _hardware_dr(cfg)
    _pushes(cfg, 0.9)
    _scan_dropout(cfg)
    _flying_starts(cfg)
    # (13) casualty carry / heavy kit: off-centre torso payload + loaded hands + a steady drag wrench on the hands
    cfg.events["kit_payload"] = EventTermCfg(
      func=dr.body_mass, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)), "operation": "add", "ranges": (0.0, 8.0)},
    )
    cfg.events["kit_com"] = EventTermCfg(
      func=dr.body_com_offset, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)), "operation": "add",
              "ranges": {0: (-0.06, 0.06), 1: (-0.06, 0.06), 2: (-0.03, 0.05)}},
    )
    cfg.events["hand_loads"] = EventTermCfg(
      func=dr.body_mass, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("left_wrist_yaw_link", "right_wrist_yaw_link")),
              "operation": "add", "ranges": (0.0, 3.0)},
    )
    cfg.events["drag_load"] = EventTermCfg(
      func=envs_mdp.apply_external_force_torque, mode="reset",
      params={"force_range": (-35.0, 35.0), "torque_range": (0.0, 0.0),
              "asset_cfg": SceneEntityCfg("robot", body_names=("left_wrist_yaw_link", "right_wrist_yaw_link"))},
    )
  _stop_start(cfg)
  # S2A: GENERAL climbs a straight 0.15 m flight hugging the higher flight's flank (the switchback column's
  # curriculum collapses to level ~1 under random commands, so the course flight is trained as a flanked straight one)
  _set_terrains(cfg, {"cqb_corridor": 0.10, "flanked_stairs": 0.22},
                extra={"cqb_corridor": CqbCorridorTerrainCfg(proportion=0.10),
                       "flanked_stairs": FlankedStairsTerrainCfg(proportion=0.22)})
  return cfg


# ----------------------------------------------------------------------------------------------------------------------
# Skills
# ----------------------------------------------------------------------------------------------------------------------
def _turn_in_place(cfg: ManagerBasedRlEnvCfg, pivot: float = 0.12, creep: float = 0.10, slow: float = 0.0) -> None:
  """Pivot-in-place and slow creep-and-turn command samples (deployment: kick-door re-squaring)."""
  import dataclasses
  tw = cfg.commands["twist"]
  assert isinstance(tw, UniformVelocityCommandCfg)
  kw = {f.name: getattr(tw, f.name) for f in dataclasses.fields(tw) if f.init}
  cfg.commands["twist"] = TurnInPlaceVelocityCommandCfg(**kw, rel_pivot_envs=pivot, rel_creep_envs=creep,
                                                           rel_slow_envs=slow)


def gndm_athletic_v6_turn_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v5 robust + in-place pivots and creep-and-turn commands."""
  cfg = gndm_athletic_v5_robust_env_cfg(play=play)
  _turn_in_place(cfg)
  return cfg


def gndm_athletic_v7_style_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v6 turn + AMP-style motion prior from retargeted LAFAN1 G1 mocap (walk / run / sprint; legs + waist + root
  motion; arms and pelvis height excluded). Observations / actions unchanged -> drop-in for the deployed GENERAL slot."""
  from gndm_train.mdp.amp_style import amp_style

  cfg = gndm_athletic_v6_turn_env_cfg(play=play)
  cfg.rewards["amp_style"] = RewardTermCfg(
    func=amp_style, weight=3.0,
    params={"clips": ("walk*.csv", "run*.csv", "sprint*.csv"), "lr": 1e-4, "gp_weight": 5.0, "update_every": 2},
  )
  return cfg


def gndm_athletic_v8_heading_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v7 style + heading hold. In the course the GENERAL policy ignores yaw-rate and lateral commands on a long flight
  (saturated wz +1 / vy +.25 while the yaw drifts 0.2-0.3 rad right) and walks into the handrail post at the top.
  More heading-command envs (the command's yaw rate comes from the heading error, on every terrain incl. stairs) and a
  stronger yaw-rate tracking reward."""
  cfg = gndm_athletic_v7_style_env_cfg(play=play)
  tw = cfg.commands["twist"]
  tw.rel_heading_envs = 0.6
  tw.heading_control_stiffness = 0.8
  cfg.rewards["track_angular_velocity"].weight *= 1.4
  return cfg


def gndm_athletic_v9_rails_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v6 turn (NO AMP style: athletic_style_v7 lost forward tracking over training -- model_21600 +1.1 m, 22400 +.35,
  22990 -1.9 m in 8 s under vx .65 on the course's flat approach -- and v8 inherited it) + the course S1 flight:
  20 x 0.15 m with handrails 1.6 m apart (GENERAL swung right against a saturated left yaw command, ground along the
  right handrail and fell / stuck at the top post) + "line" commands that hold a world heading up the flight."""
  from gndm_train.terrains.training_complex_terrains import TcStraightStairsTerrainCfg

  cfg = gndm_athletic_v6_turn_env_cfg(play=play)
  _set_terrains(cfg, {"tc_stairs_up": 0.08, "tc_stairs_railed": 0.18, "tc_stairs_railed_down": 0.06},
                extra={"tc_stairs_railed": TcStraightStairsTerrainCfg(proportion=0.18, num_steps=20, rail_width=1.6),
                       "tc_stairs_railed_down": TcStraightStairsTerrainCfg(proportion=0.06, num_steps=10, descend=True,
                                                                           rail_width=1.6)})
  tw = cfg.commands["twist"]
  tw.rel_heading_envs = 0.5
  tw.heading_control_stiffness = 0.8
  tw.rel_line_envs = 0.30
  cfg.rewards["track_angular_velocity"].weight *= 1.4
  return cfg


def gndm_athletic_v10_descent_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v9 + course-shaped flights: 1.6 m wide risers with open drops beside them and a railed deck edge around the
  opening (flight_width). Course S3: athletic v7 / v9 stand frozen at the top deck edge under vx .64 with no contact
  (COMBAT v4 walks down). Most of the share goes to descents off a deck."""
  from gndm_train.terrains.training_complex_terrains import TcStraightStairsTerrainCfg

  cfg = gndm_athletic_v9_rails_env_cfg(play=play)
  _set_terrains(cfg, {"tc_stairs_up": 0.06, "tc_stairs_railed": 0.08, "tc_stairs_railed_down": 0.04,
                      "tc_deck_flight_up": 0.08, "tc_deck_flight_down": 0.16},
                extra={"tc_deck_flight_up": TcStraightStairsTerrainCfg(proportion=0.08, num_steps=20, rail_width=1.6,
                                                                       flight_width=1.6),
                       "tc_deck_flight_down": TcStraightStairsTerrainCfg(proportion=0.16, num_steps=10, descend=True,
                                                                         rail_width=1.6, flight_width=1.6)})
  return cfg


def gndm_athletic_v11_backaway_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v9 + back away from a door without touching it. Course kick doors (v23 G1, replays): after a missed kick
  GENERAL stood 0.5-0.7 m from the door, barely moved under a -0.34 m/s back-up command (training range bottomed
  out at -0.35 and rarely sampled it), the executive then turned it in place and the swinging arms pushed the door
  open. v11: "back" commands (-0.45..-0.15 m/s, heading held) in 15 % of resamples, a door-bay terrain (wall +
  door panel ahead, side walls, open behind) and a penalty on elbow / wrist / hand contact with the world.
  Base is v9 (v10's deck-descent terrain did not transfer to course S3 and its S1 climb was weaker)."""
  from gndm_train.mdp.athletic_rewards import athletic_shin_contact_penalty
  from gndm_train.terrains.training_complex_terrains import TcDoorBayTerrainCfg

  cfg = gndm_athletic_v9_rails_env_cfg(play=play)
  _set_terrains(cfg, {"tc_door_bay": 0.12}, extra={"tc_door_bay": TcDoorBayTerrainCfg(proportion=0.12)})
  tw = cfg.commands["twist"]
  tw.rel_back_envs = 0.15
  tw.rel_line_envs = 0.22  # keep line + back within the non-special share
  arm_cfg = ContactSensorCfg(
    name="arm_world_contact",
    primary=ContactMatch(mode="body", pattern=r"(left|right)_(elbow|wrist_roll|wrist_pitch|wrist_yaw)_link",
                         entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [arm_cfg])
  cfg.rewards["arm_world_contact"] = RewardTermCfg(func=athletic_shin_contact_penalty, weight=-2.0,
                                                   params={"sensor_name": "arm_world_contact"})
  return cfg


def gndm_athletic_v12_steady_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v11 + steady stair climbing. Course stairs (2026-12-22 user review): GENERAL climbs shaky / floppy / unreliable.
  v11 has no joint-acceleration or action-jerk cost, a weak foot-slip cost and large hurdle / box-jump rewards that
  favour springy hops. v12: joint-acc (legs + waist) and action-acc costs, 2x action rate / body ang-vel /
  angular momentum, 4x foot slip, 10x soft landing, firmer upright, and the stair share raised at the expense of
  the hurdle / box parkour terrains. Observations / actions unchanged -> drop-in for the GENERAL slot."""
  cfg = gndm_athletic_v11_backaway_env_cfg(play=play)
  r = cfg.rewards
  r["joint_acc_l2"] = RewardTermCfg(
    func=envs_mdp.joint_acc_l2, weight=-2.5e-7,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_.*", r".*_knee_joint", r".*_ankle_.*",
                                                              r"waist_.*"))},
  )
  r["action_acc_l2"] = RewardTermCfg(func=envs_mdp.action_acc_l2, weight=-0.02)
  r["action_rate_l2"].weight *= 2.0
  r["body_ang_vel"].weight *= 2.0
  r["angular_momentum"].weight *= 2.0
  r["foot_slip"].weight *= 4.0
  r["soft_landing"].weight *= 10.0
  r["upright"].weight *= 1.25
  _set_terrains(cfg, {"tc_stairs_up": 0.12, "tc_stairs_railed": 0.24, "linear_stairs_up": 0.10,
                      "hurdle_course": 0.05, "climb_boxes": 0.05})
  return cfg


def _datasets_dir(name: str) -> str:
  from gndm_train.mdp import amp_style as _amp
  return str(Path(_amp.__file__).resolve().parents[3] / "datasets" / name)


def gndm_athletic_v13_stairs_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v12 steady stairs + an AMP motion prior from human stair climbing: AMASS -> G1 (datasets/amass_g1) upstairs
  clips (116, mostly KIT) mixed with level walking so flat-ground steps are not pushed toward a high-knee stair gait.
  Legs + waist only (the arms carry the slung rifle). Weight 1.0, a third of v7's LAFAN prior, which overrode
  velocity tracking."""
  from gndm_train.mdp.amp_style import amp_style

  cfg = gndm_athletic_v12_steady_env_cfg(play=play)
  cfg.rewards["amp_stairs"] = RewardTermCfg(
    func=amp_style, weight=1.0,
    params={"clips": ("stairs/*[Uu]p*.csv", "walk/*.csv"), "dataset_dir": _datasets_dir("amass_g1"),
            "lr": 1e-4, "gp_weight": 5.0, "update_every": 2},
  )
  return cfg


def gndm_athletic_v14_stairs_clear_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v13 (steady + stair AMP prior) + foot clearance over stair nosings. Course diagnosis (v9 deployed and v12):
  110-133 stair-edge scuffs per run, min toe clearance -1.5 / -2.6 cm, peak foot force 10-20 body weights: the
  swing foot is driven forward before it clears the next riser, catches the nosing and the robot lurches / stomps.
  The training clearance terms measure height above the terrain *under* the foot (target 0.10 m), so clearing the
  next step's edge was never rewarded. v14: stumble penalty (horizontal foot contact force > 2x vertical, i.e. toe /
  shin into a riser), swing-height target 0.10 -> 0.14 m, air-time reward 0.7 -> 0.3 (long airborne swings made
  steps springy), and forward commands capped at 1.2 m/s (GENERAL climbs; COMBAT sprints)."""
  from gndm_train.mdp.athletic_rewards import feet_stumble

  cfg = gndm_athletic_v13_stairs_amp_env_cfg(play=play)
  r = cfg.rewards
  r["feet_stumble"] = RewardTermCfg(func=feet_stumble, weight=-1.5, params={"sensor_name": "feet_ground_contact"})
  r["foot_swing_height"].params["target_height"] = 0.14
  r["foot_clearance"].params["target_height"] = 0.14
  r["air_time"].weight = 0.3
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = (tw.ranges.lin_vel_x[0], 1.2)
  return cfg


def gndm_getup_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Get-up on terrain + an AMP motion prior from LAFAN1 fallAndGetUp (-> G1, datasets/lafan1_g1), all 29 joints.
  Course: falls followed by get-up attempts end in MuJoCo divergence (BADQACC) -- the learned get-up thrashes; a
  human get-up prior favours the roll / kneel / push-up sequence over violent whole-body flailing."""
  from gndm_train.mdp.amp_style import CSV_JOINTS, amp_style

  cfg = gndm_getup_terrain_env_cfg(play=play)
  cfg.rewards["amp_getup"] = RewardTermCfg(
    func=amp_style, weight=1.0,
    params={"clips": ("fallAndGetUp*.csv",), "dataset_dir": _datasets_dir("lafan1_g1"), "joints": CSV_JOINTS,
            "lr": 1e-4, "gp_weight": 5.0, "update_every": 2},
  )
  return cfg


def _terrain_from_athletic(subs: dict, size=(12.0, 12.0), curriculum: bool = False):
  from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_stairs_env_cfg

  terrain = copy.deepcopy(gndm_athletic_stairs_env_cfg(play=False).scene.terrain)
  gen = terrain.terrain_generator
  for s in subs.values():
    s.size = gen.size
  gen.sub_terrains = subs
  gen.num_cols = len(subs)
  gen.curriculum = curriculum
  return terrain


def gndm_getup_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  from gndm_train.terrains.training_complex_terrains import (
    TcRampTerrainCfg,
    TcStraightStairsTerrainCfg,
    TcSwitchbackStairsTerrainCfg,
  )
  from gndm_train.tasks.g1_getup_env_cfg import gndm_getup_env_cfg

  cfg = gndm_getup_env_cfg(play=play)
  cfg.scene.terrain = _terrain_from_athletic({
    "tc_stairs_up": TcStraightStairsTerrainCfg(proportion=0.25, num_steps=20),
    "tc_stairs_down": TcStraightStairsTerrainCfg(proportion=0.20, num_steps=10, descend=True),
    "tc_switchback": TcSwitchbackStairsTerrainCfg(proportion=0.15),
    "tc_ramp_up": TcRampTerrainCfg(proportion=0.10, mode="up"),
    "tc_ramp_down": TcRampTerrainCfg(proportion=0.10, mode="down"),
    "flat": BoxFlatTerrainCfg(proportion=0.20),
  })
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.4, 0.4), "y": (-0.4, 0.4), "z": (0.0, 0.25),
    "roll": (-math.pi, math.pi), "pitch": (-math.pi / 2, math.pi / 2), "yaw": (-math.pi, math.pi),
  }
  cfg.rewards["getup_height"].func = rt.getup_height_rel
  cfg.rewards["getup_head_height"].func = rt.getup_head_height_rel
  cfg.rewards["getup_head_height"].params = {}
  cfg.rewards["getup_stand_still"].func = rt.getup_stand_still_rel
  if not play:
    _hardware_dr(cfg)
  return cfg


def gndm_palm_push_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_posture_env_cfg

  cfg = gndm_athletic_posture_env_cfg(play=play)
  cfg.episode_length_s = 10.0
  cfg.scene.terrain = _terrain_from_athletic({"flat": BoxFlatTerrainCfg(proportion=1.0)})
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("command_vel", None)
  _add_hand_colliders(cfg)
  _contact_budget(cfg)
  cfg.scene.entities["crate"] = EntityCfg(
    spec_fn=_crate_spec, init_state=EntityCfg.InitialStateCfg(pos=(1.15, 0.0, 0.43))
  )
  cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [
    ContactSensorCfg(
      name="palm_crate_contact",
      primary=ContactMatch(mode="geom", pattern=r"(left|right)_hand_palm_col", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="crate", entity="crate"),
      fields=("found",), reduce="netforce", num_slots=1,
    ),
    ContactSensorCfg(
      name="finger_crate_contact",
      primary=ContactMatch(mode="geom", pattern=r"(left|right)_hand_fingers_col", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="crate", entity="crate"),
      fields=("found",), reduce="netforce", num_slots=1,
    ),
  ])

  # Robot starts behind the crate facing it; crate placed 1.0-1.35 m ahead (centre), small lateral / yaw scatter
  cfg.events["reset_base"].params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-0.2, 0.2)}
  cfg.events["reset_base"].params["velocity_range"] = {}
  cfg.events["reset_crate"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform, mode="reset",
    params={"pose_range": {"x": (-0.15, 0.20), "y": (-0.15, 0.15), "yaw": (-0.2, 0.2)}, "velocity_range": {},
            "asset_cfg": SceneEntityCfg("crate")},
  )
  if not play:
    cfg.events["crate_mass"] = EventTermCfg(
      func=dr.body_mass, mode="startup",
      params={"asset_cfg": SceneEntityCfg("crate", body_names=("crate",)), "operation": "abs", "ranges": (12.0, 35.0)},
    )
    cfg.events["crate_friction"] = EventTermCfg(
      func=dr.geom_friction, mode="startup",
      params={"asset_cfg": SceneEntityCfg("crate", geom_names=("crate_geom",)), "operation": "abs", "ranges": (0.12, 0.45)},
    )
    cfg.events.pop("push_robot", None)

  tw = cfg.commands["twist"]
  assert isinstance(tw, UniformVelocityCommandCfg)
  tw.rel_standing_envs = 0.05
  tw.rel_heading_envs = 0.0
  tw.heading_command = False
  tw.ranges.lin_vel_x = (0.25, 0.65)
  tw.ranges.lin_vel_y = (-0.08, 0.08)
  tw.ranges.ang_vel_z = (-0.15, 0.15)
  tw.ranges.heading = None

  crate_term = ObservationTermCfg(func=rt.crate_obs)
  cfg.observations["actor"].terms["crate"] = crate_term
  cfg.observations["critic"].terms["crate"] = copy.deepcopy(crate_term)

  # Arms must come forward: relax the natural-arm-pose / swing penalties of the locomotion posture stage
  if "upper_body_natural_pose" in cfg.rewards:
    cfg.rewards["upper_body_natural_pose"].weight = 0.15
  if "arm_swing_band" in cfg.rewards:
    cfg.rewards["arm_swing_band"].weight = -0.5
  cfg.rewards["crate_progress"] = RewardTermCfg(func=rt.crate_push_progress, weight=4.0)
  cfg.rewards["palm_contact"] = RewardTermCfg(func=rt.palm_crate_contact, weight=2.0)
  cfg.rewards["finger_contact"] = RewardTermCfg(func=rt.finger_crate_contact, weight=-1.5)
  cfg.rewards["palm_facing"] = RewardTermCfg(func=rt.palm_facing_crate, weight=1.5)
  cfg.rewards["crate_standoff"] = RewardTermCfg(func=rt.crate_standoff, weight=-1.0)
  return cfg


def gndm_palm_push_v1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v0 + penalise pushing with the body: in deployment v0 moved the crate mostly with the right hip / knee
  (palm contact ~1 % of push steps)."""
  cfg = gndm_palm_push_env_cfg(play=play)
  cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [
    ContactSensorCfg(
      name="body_crate_contact",
      primary=ContactMatch(
        mode="body", pattern=r"(pelvis|torso_link|waist_.*|.*_hip_.*|.*_knee_link|.*_shoulder_.*|.*_elbow_link)",
        entity="robot"),
      secondary=ContactMatch(mode="body", pattern="crate", entity="crate"),
      fields=("found",), reduce="netforce", num_slots=1,
    ),
  ])
  cfg.rewards["body_contact"] = RewardTermCfg(func=rt.body_crate_contact, weight=-3.0)
  cfg.rewards["palm_contact"].weight = 3.0
  cfg.rewards["crate_standoff"].weight = -2.0
  cfg.commands["twist"].ranges.lin_vel_x = (0.15, 0.60)  # deployment pushes at ~0.15-0.25 m/s
  return cfg


def gndm_palm_push_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v1 + a course-like crate. The course crate is 6 kg on xy slide joints (damping 8.5, no rotation, no ground
  friction load): ~2 N to push at 0.2 m/s vs 30-150 N for v1's 12-35 kg free crate, so v1 flicked it with the
  fingertips and drifted it sideways. Light crate, viscous xy drag, rotation damped, lateral-drift penalty."""
  cfg = gndm_palm_push_v1_env_cfg(play=play)
  if not play:
    cfg.events["crate_mass"].params["ranges"] = (4.0, 20.0)
    cfg.events["crate_friction"].params["ranges"] = (0.03, 0.30)
  cfg.events["crate_damping"] = EventTermCfg(
    func=rt.crate_free_damping, mode="startup", params={"lin_range": (3.0, 25.0), "ang_damping": 40.0},
  )
  cfg.rewards["crate_drift"] = RewardTermCfg(func=rt.crate_lateral_drift, weight=-2.0)
  return cfg


def gndm_palm_push_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v2 + deployment approach geometry. In the course the robot reaches the crate ~0.2-0.4 rad off-square with a
  lateral offset and the push starts ~0.5-0.9 m from the crate centre (v2: square, 1.0-1.35 m), so the right side led
  into the crate (fingers / hip / knee). Wider robot yaw, closer and more laterally offset crate, wider turn commands."""
  cfg = gndm_palm_push_v2_env_cfg(play=play)
  cfg.events["reset_base"].params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-0.45, 0.45)}
  cfg.events["reset_crate"].params["pose_range"] = {"x": (-0.45, 0.15), "y": (-0.30, 0.30), "yaw": (-0.25, 0.25)}
  cfg.commands["twist"].ranges.ang_vel_z = (-0.30, 0.30)
  return cfg


def gndm_palm_push_v4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v3 + push like a person: both palms on the face, torso leaning into the crate, feet under the hips. In the course
  v3 leaned only ~10 deg from a wide, knees-out crouch and fell backwards when the light crate slid away. Adds an AMP
  style prior on BONES-SEED box-push segments (datasets/bones_g1/push_box_contact), lean / two-palm rewards, stance
  width + crouch penalties, and crates that give way more easily (lower drag floor)."""
  from gndm_train.mdp.amp_style import CSV_JOINTS, amp_style

  cfg = gndm_palm_push_v3_env_cfg(play=play)
  if not play:
    cfg.events["crate_damping"].params["lin_range"] = (1.0, 25.0)
  cfg.rewards["both_palms"] = RewardTermCfg(func=rt.both_palms_on_crate, weight=3.0)
  cfg.rewards["push_lean"] = RewardTermCfg(func=rt.push_lean, weight=2.0, params={"target_rad": 0.35, "std": 0.15})
  cfg.rewards["stance_width"] = RewardTermCfg(func=rt.stance_width_excess, weight=-20.0, params={"max_width_m": 0.28})
  cfg.rewards["knee_crouch"] = RewardTermCfg(func=rt.knee_crouch_excess, weight=-4.0, params={"max_knee_rad": 0.95})
  cfg.rewards["amp_style"] = RewardTermCfg(
    func=amp_style, weight=1.5,
    params={"clips": ("*.csv",), "joints": CSV_JOINTS, "lr": 1e-4, "gp_weight": 5.0, "update_every": 2,
            "dataset_dir": str(Path(__file__).resolve().parents[3] / "datasets" / "bones_g1" / "push_box_contact")},
  )
  return cfg


def gndm_palm_push_v4c_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """v4 + push with the FACE of both palms. v4 leaned in but pushed with the right hand's edge, then the shoulder:
  the palm collider is a box, so plain contact also paid for its edges / thin sides. Contact now counts only when the
  palm's outward normal lines up with the contact normal (flat press), for both hands; dense two-hand reach shaping;
  heavier body (shoulder / hip / knee) contact penalty."""
  cfg = gndm_palm_push_v4_env_cfg(play=play)
  cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [
    ContactSensorCfg(
      name="palm_crate_press",
      primary=ContactMatch(mode="geom", pattern=r"(left|right)_hand_palm_col", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="crate", entity="crate"),
      fields=("found", "normal"), reduce="maxforce", num_slots=1,
    ),
  ])
  cfg.rewards["palm_contact"].weight = 0.0
  cfg.rewards["both_palms"].weight = 0.0
  cfg.rewards["palm_flat"] = RewardTermCfg(func=rt.palm_flat_press, weight=3.0)
  cfg.rewards["both_palms_flat"] = RewardTermCfg(func=rt.both_palms_flat, weight=4.0)
  cfg.rewards["palms_near"] = RewardTermCfg(func=rt.palms_near_crate, weight=2.5, params={"std_m": 0.10})
  cfg.rewards["body_contact"].weight = -5.0
  cfg.rewards["finger_contact"].weight = -3.0
  return cfg


def gndm_kick_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  from gndm_train.tasks.g1_soldier_kick_env_cfg import gndm_soldier_kick_env_cfg

  cfg = gndm_soldier_kick_env_cfg(play=play, robust=True)
  cfg.scene.terrain = _terrain_from_athletic({
    "flat": BoxFlatTerrainCfg(proportion=0.5),
    "uneven": BoxRandomGridTerrainCfg(proportion=0.5, grid_width=0.45, grid_height_range=(0.0, 0.04),
                                      platform_width=1.2, border_width=0.25),
  })
  if not play:
    _hardware_dr(cfg)
    _pushes(cfg, 0.35)
  # firmer plant before the strike and a cleaner two-foot recovery after it
  cfg.rewards["kick_support_planted"].weight = 2.5
  cfg.rewards["kick_stance_feet_down"].weight = 2.0
  return cfg


# ----------------------------------------------------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------------------------------------------------
def register_robust_tasks(register, runner_cfg, runner_cls) -> None:
  def rl(exp: str, iters: int, lr: float = 3e-4, ent: float = 0.003, save: int = 200):
    c = runner_cfg(exp)
    c.algorithm.learning_rate = lr
    c.algorithm.entropy_coef = ent
    c.save_interval = save
    c.max_iterations = iters
    return c

  for task_id, fn, exp, iters, kw in (
    ("GNDM-Paintball-Decoupled-G1-v5", gndm_paintball_v5_robust_env_cfg, "gndm_g1_paintball_decoupled_v3", 2000, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v5b", gndm_paintball_v5b_env_cfg, "gndm_g1_paintball_decoupled_v3", 1500, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v6", gndm_paintball_v6_aim_cqb_env_cfg, "gndm_g1_paintball_decoupled_v3", 2000, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v6a", gndm_paintball_v6a_terrain_env_cfg, "gndm_g1_paintball_decoupled_v3", 1500, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v6b", gndm_paintball_v6b_slow_env_cfg, "gndm_g1_paintball_decoupled_v3", 1500, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v6c", gndm_paintball_v6c_style_env_cfg, "gndm_g1_paintball_decoupled_v3", 1500, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v7", gndm_paintball_v7_strafe_env_cfg, "gndm_g1_paintball_decoupled_v3", 2000, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v7b", gndm_paintball_v7b_strafe_env_cfg, "gndm_g1_paintball_decoupled_v3", 2000, {"ent": 0.004}),
    ("GNDM-Paintball-Decoupled-G1-v7c", gndm_paintball_v7c_strafe_env_cfg, "gndm_g1_paintball_decoupled_v3", 1500, {"ent": 0.004}),
    ("GNDM-Athletic-Robust-G1-v5", gndm_athletic_v5_robust_env_cfg, "gndm_g1_athletic_stairs", 2000, {}),
    ("GNDM-Athletic-Turn-G1-v6", gndm_athletic_v6_turn_env_cfg, "gndm_g1_athletic_stairs", 1500, {}),
    ("GNDM-Athletic-Style-G1-v7", gndm_athletic_v7_style_env_cfg, "gndm_g1_athletic_stairs", 1500, {}),
    ("GNDM-Athletic-Heading-G1-v8", gndm_athletic_v8_heading_env_cfg, "gndm_g1_athletic_stairs", 1500, {}),
    ("GNDM-Athletic-Rails-G1-v9", gndm_athletic_v9_rails_env_cfg, "gndm_g1_athletic_stairs", 2000, {}),
    ("GNDM-Athletic-Descent-G1-v10", gndm_athletic_v10_descent_env_cfg, "gndm_g1_athletic_stairs", 1500, {}),
    ("GNDM-Athletic-BackAway-G1-v11", gndm_athletic_v11_backaway_env_cfg, "gndm_g1_athletic_stairs", 1500, {}),
    ("GNDM-Athletic-Steady-G1-v12", gndm_athletic_v12_steady_env_cfg, "gndm_g1_athletic_stairs", 3000, {}),
    ("GNDM-Athletic-StairsAMP-G1-v13", gndm_athletic_v13_stairs_amp_env_cfg, "gndm_g1_athletic_stairs", 3000, {}),
    ("GNDM-Athletic-StairsClear-G1-v14", gndm_athletic_v14_stairs_clear_env_cfg, "gndm_g1_athletic_stairs", 3000, {}),
    ("GNDM-GetUp-AMP-G1-v3", gndm_getup_amp_env_cfg, "gndm_g1_getup", 2500, {"ent": 0.004}),
    ("GNDM-GetUp-Terrain-G1-v1", gndm_getup_terrain_env_cfg, "gndm_g1_getup", 2500, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v0", gndm_palm_push_env_cfg, "gndm_g1_palm_push", 3000, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v1", gndm_palm_push_v1_env_cfg, "gndm_g1_palm_push", 1500, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v2", gndm_palm_push_v2_env_cfg, "gndm_g1_palm_push", 1500, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v3", gndm_palm_push_v3_env_cfg, "gndm_g1_palm_push", 1500, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v4", gndm_palm_push_v4_env_cfg, "gndm_g1_palm_push", 2000, {"ent": 0.004}),
    ("GNDM-PalmPush-G1-v4c", gndm_palm_push_v4c_env_cfg, "gndm_g1_palm_push", 2000, {"ent": 0.004}),
    ("GNDM-Soldier-Kick-G1-v2", gndm_kick_v2_env_cfg, "gndm_g1_soldier_kick", 1500, {"lr": 2e-4}),
  ):
    register(
      task_id=task_id,
      env_cfg=copy.deepcopy(fn(play=False)),  # snapshot before the play factory rebuilds shared entity cfgs
      play_env_cfg=copy.deepcopy(fn(play=True)),
      rl_cfg=rl(exp, iters, **kw),
      runner_cls=runner_cls,
    )


__all__ = [
  "gndm_athletic_v5_robust_env_cfg",
  "gndm_getup_terrain_env_cfg",
  "gndm_kick_v2_env_cfg",
  "gndm_palm_push_env_cfg",
  "gndm_paintball_v5_robust_env_cfg",
  "gndm_paintball_v6_aim_cqb_env_cfg",
  "register_robust_tasks",
]
