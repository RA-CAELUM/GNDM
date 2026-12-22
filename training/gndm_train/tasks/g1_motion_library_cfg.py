"""General motion tracker over the whole AMASS -> G1 motion library (GNDM-Tracking-AllMotions-G1-v0).

One policy is trained to imitate every clip in datasets/motion_lib/library.npz (built by
training/scripts/mocap/build_motion_library.py: all 17.7k AMASS clips, 50 Hz, categorised). This is the foundation
stage of the GR00T-SONIC / BeyondMimic / GMT recipe: a single whole-body controller that can reproduce any human
motion on command; the course skills (stairs, kick, push, get-up, ...) can later be fine-tuned from it or use it as a
motion prior.

Built on mjlab's BeyondMimic-style G1 tracking task. Changes:
  * MultiMotionCommand: the library is one long frame timeline (so mjlab's failure-adaptive bin sampling works over
    all clips at once); an env whose clip ends is restarted on a newly sampled frame instead of running into the next
    clip.
  * Throw placeholder: a grenade-sized sphere (r 4.5 cm, 0.4 kg) rides in the right hand during throw clips and is
    released at the clip's peak right-hand speed (frame precomputed in the library), then flies ballistically. It has
    no collision (placeholder: it does not load the hand). Training-only object state; the robot is untouched.
  * Bigger networks (1024-512-256) for thousands of motions.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjlab.tasks.tracking.mdp.commands as _cmd
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

LIBRARY = Path(os.environ.get("GNDM_MOTION_LIB", Path(__file__).resolve().parents[3] / "datasets" / "motion_lib"
                                / "library.npz"))
BALL_RADIUS = 0.045
BALL_MASS = 0.4
PALM_OFFSET = (0.10, 0.0, 0.0)  # right_wrist_yaw_link frame: fingers along +x


class LibraryMotionLoader:
  """Drop-in for mjlab's MotionLoader backed by the packed library (same attributes + clip tables)."""

  def __init__(self, motion_file: str, body_indexes: torch.Tensor, device: str = "cpu") -> None:
    d = np.load(motion_file)
    t = lambda k: torch.tensor(d[k], dtype=torch.float32, device=device)  # noqa: E731
    self.joint_pos = t("joint_pos")
    self.joint_vel = t("joint_vel")
    self._body_indexes = body_indexes
    # keep only the tracked bodies on the GPU (the library holds all 30)
    idx = body_indexes.cpu().numpy()
    self.body_pos_w = torch.tensor(d["body_pos_w"][:, idx], dtype=torch.float32, device=device)
    self.body_quat_w = torch.tensor(d["body_quat_w"][:, idx], dtype=torch.float32, device=device)
    self.body_lin_vel_w = torch.tensor(d["body_lin_vel_w"][:, idx], dtype=torch.float32, device=device)
    self.body_ang_vel_w = torch.tensor(d["body_ang_vel_w"][:, idx], dtype=torch.float32, device=device)
    self.time_step_total = self.joint_pos.shape[0]
    self.clip_start = torch.tensor(d["clip_start"], dtype=torch.long, device=device)
    self.clip_len = torch.tensor(d["clip_len"], dtype=torch.long, device=device)
    self.clip_end = self.clip_start + self.clip_len
    self.clip_cat = torch.tensor(d["clip_cat"].astype(np.int64), dtype=torch.long, device=device)
    self.clip_release = torch.tensor(d["clip_release"].astype(np.int64), dtype=torch.long, device=device)
    self.cats = [str(c) for c in d["cats"]]
    self.body_names = [str(b) for b in d["body_names"]]
    self.dof_names = [str(j) for j in d["dof_names"]]
    print(f"[motion_lib] {len(self.clip_start)} clips, {self.time_step_total} frames "
          f"({self.time_step_total / 50 / 3600:.1f} h) from {motion_file}")


class MultiMotionCommand(_cmd.MotionCommand):
  def __init__(self, cfg: "MultiMotionCommandCfg", env) -> None:
    orig = _cmd.MotionLoader
    _cmd.MotionLoader = LibraryMotionLoader  # the parent constructor builds self.motion through this name
    try:
      super().__init__(cfg, env)
    finally:
      _cmd.MotionLoader = orig
    m: LibraryMotionLoader = self.motion
    robot_bodies = list(self.robot.body_names)[: len(m.body_names)]
    if robot_bodies != m.body_names:
      raise ValueError(f"library body order {m.body_names[:5]}... != robot {robot_bodies[:5]}...")
    if list(self.robot.joint_names) != m.dof_names:
      raise ValueError("library joint order differs from the robot's")
    self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.throw_cat = m.cats.index("throw") if "throw" in m.cats else -1
    self.ball = env.scene["ball"] if "ball" in env.scene.entities else None
    self._hand_idx = self.robot.body_names.index("right_wrist_yaw_link")
    self._palm_off = torch.tensor(PALM_OFFSET, device=self.device)
    for c in m.cats:
      self.metrics[f"cat_{c}"] = torch.zeros(self.num_envs, device=self.device)

  def _set_clip_ids(self, env_ids: torch.Tensor) -> None:
    m: LibraryMotionLoader = self.motion
    self.clip_ids[env_ids] = torch.searchsorted(m.clip_start, self.time_steps[env_ids], right=True) - 1
    # never start in the last frame of a clip (the next step would cross into the following clip)
    last = m.clip_end[self.clip_ids[env_ids]] - 2
    self.time_steps[env_ids] = torch.minimum(self.time_steps[env_ids], last)
    cat = m.clip_cat[self.clip_ids[env_ids]]
    for i, _ in enumerate(m.cats):
      self.metrics[f"cat_{m.cats[i]}"][env_ids] = (cat == i).float()

  def _adaptive_sampling(self, env_ids: torch.Tensor):
    super()._adaptive_sampling(env_ids)
    self._set_clip_ids(env_ids)

  def _uniform_sampling(self, env_ids: torch.Tensor):
    super()._uniform_sampling(env_ids)
    self._set_clip_ids(env_ids)

  def _update_command(self, env_ids: torch.Tensor | None = None):
    m: LibraryMotionLoader = self.motion
    if env_ids is None:
      self.time_steps += 1
    else:
      self.time_steps[env_ids] += 1
    ended = torch.where(self.time_steps >= m.clip_end[self.clip_ids] - 1)[0]
    if ended.numel() > 0:
      self._resample_command(ended)
    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()
    if env_ids is None and self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (self.cfg.adaptive_alpha * self._current_bin_failed
                               + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count)
      self._current_bin_failed.zero_()
    self._update_ball()

  def _update_ball(self) -> None:
    """Throw placeholder: ball held in the right palm until the clip's release frame, parked otherwise."""
    if self.ball is None:
      return
    m: LibraryMotionLoader = self.motion
    cat = m.clip_cat[self.clip_ids]
    rel = m.clip_start[self.clip_ids] + m.clip_release[self.clip_ids]
    holding = (cat == self.throw_cat) & (m.clip_release[self.clip_ids] >= 0) & (self.time_steps <= rel)
    hand_pos = self.robot.data.body_link_pos_w[:, self._hand_idx]
    hand_quat = self.robot.data.body_link_quat_w[:, self._hand_idx]
    palm = hand_pos + _cmd.quat_apply(hand_quat, self._palm_off.expand_as(hand_pos))
    state = torch.zeros(self.num_envs, 13, device=self.device)
    state[:, 3] = 1.0
    held = torch.where(holding)[0]
    if held.numel():
      state[held, 0:3] = palm[held]
      state[held, 7:10] = self.robot.data.body_link_lin_vel_w[held, self._hand_idx]
      state[held, 10:13] = 0.0
    parked = torch.where((cat != self.throw_cat))[0]
    if parked.numel():
      state[parked, 0:3] = self._env.scene.env_origins[parked] + torch.tensor((0.0, 0.0, -1.0), device=self.device)
      state[parked, 7:13] = 0.0
    ids = torch.cat([held, parked])
    if ids.numel():
      self.ball.write_root_state_to_sim(state[ids], env_ids=ids)


@dataclass(kw_only=True)
class MultiMotionCommandCfg(_cmd.MotionCommandCfg):
  def build(self, env) -> MultiMotionCommand:
    return MultiMotionCommand(self, env)


def _ball_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_joint")
  body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(BALL_RADIUS, 0, 0), mass=BALL_MASS,
                contype=0, conaffinity=0, rgba=(0.2, 0.6, 0.2, 1.0))
  return spec


def gndm_tracking_all_motions_env_cfg(play: bool = False, library: str | None = None) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  old = cfg.commands["motion"]
  kw = {k: getattr(old, k) for k in old.__dataclass_fields__ if hasattr(old, k)}
  kw["motion_file"] = str(library or LIBRARY)
  cfg.commands["motion"] = MultiMotionCommandCfg(**kw)
  cfg.scene.entities["ball"] = EntityCfg(spec_fn=_ball_spec, init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)))
  return cfg


def gndm_tracking_ppo_runner_cfg():
  rl = unitree_g1_tracking_ppo_runner_cfg()
  rl.actor.hidden_dims = (1024, 512, 256)
  rl.critic.hidden_dims = (1024, 512, 256)
  rl.experiment_name = "gndm_g1_motion_library"
  rl.save_interval = 500
  rl.max_iterations = 100_000
  return rl


def register_motion_library_tasks(register) -> None:
  from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

  register(
    task_id="GNDM-Tracking-AllMotions-G1-v0",
    env_cfg=gndm_tracking_all_motions_env_cfg(),
    play_env_cfg=gndm_tracking_all_motions_env_cfg(play=True),
    rl_cfg=gndm_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
  )
