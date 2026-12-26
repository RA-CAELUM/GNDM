"""Stage-2 1-Hand Glock 17 Parkour Motion Tracker (`GNDM-Parkour-1HGlock-G1-v0`).

Combines `mjlab` BeyondMimic tracking with key MimicNow multi-skill acrobatic improvements:
  1. **MimicNow multi-step future reference lookahead** (`+0.1 s, +0.2 s, +0.4 s` = +5, +10, +20 frames
     clamped to the current clip's end) so the policy anticipates jump takeoffs, landings, and turns.
  2. **Wrist-free termination** (`ee_body_pos` tracks ankles only at `0.40 m`, `anchor_pos` at `0.40 m`)
     so carrying the 0.47 kg 1-hand Glock 17 and letting the 500 Hz FCS aim the right wrist never
     triggers spurious early terminations.
  3. **Right-wrist Glock 17 mass domain randomization** (`right_wrist_yaw_link` +0.35..+0.55 kg).
  4. **Native `MultiMotionCommand` adaptive bin sampling** over clean flat-ground dynamic parkour clips.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.envs.mdp.dr import body_mass
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

from gndm_train.tasks.g1_motion_library_cfg import MultiMotionCommand, MultiMotionCommandCfg


class ReferenceResidualJointPositionAction(JointPositionAction):
    """MimicNow/PHC-style residual PD target: target_q = cmd.joint_pos + scale * action.

    100% pure joint-torque actuation (zero cheat forces). Starts inside the high-gradient
    tracking basin at iter 0 so PPO focuses on dynamic balance, jump takeoff impulse, and landing.
    """

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = torch.clamp(actions, -2.5, 2.5)
        cmd: MultiMotionCommand = self._env.command_manager.get_term(self.cfg.command_name)  # type: ignore[assignment]
        ref_q = cmd.joint_pos if isinstance(self._target_ids, slice) else cmd.joint_pos[:, self._target_ids]
        self._processed_actions = ref_q + self._raw_actions * self._scale


@dataclass(kw_only=True)
class ReferenceResidualJointPositionActionCfg(JointPositionActionCfg):
    command_name: str = "motion"

    def build(self, env: ManagerBasedRlEnv) -> ReferenceResidualJointPositionAction:
        return ReferenceResidualJointPositionAction(self, env)

REPO_ROOT = Path(__file__).resolve().parents[3]
PARKOUR_LIB = Path(
    os.environ.get(
        "GNDM_PARKOUR_LIB",
        REPO_ROOT / "datasets" / "motion_lib" / "parkour_subset.npz",
    )
)


def mimicnow_future_lookahead(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    offsets: tuple[int, ...] = (5, 10, 20),
) -> torch.Tensor:
    """MimicNow-style future reference lookahead: delta joint targets + delta pelvis Z at +0.1s/+0.2s/+0.4s.

    Clamped to each env's active clip end so lookahead never crosses into an unrelated clip.
    Output shape: (num_envs, len(offsets) * (29 + 1)) = (num_envs, 90).
    """
    cmd: MultiMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
    m = cmd.motion
    cur_t = cmd.time_steps  # (N,)
    clip_last = m.clip_end[cmd.clip_ids] - 1  # (N,)
    robot = env.scene["robot"]
    q_cur = robot.data.joint_pos  # (N, 29)
    z_cur = robot.data.root_link_pos_w[:, 2:3]  # (N, 1)

    feats = []
    for dt_f in offsets:
        fut_t = torch.minimum(cur_t + int(dt_f), clip_last)
        dq = m.joint_pos[fut_t] - q_cur              # (N, 29)
        dz = m.body_pos_w[fut_t, 0, 2:3] - z_cur     # (N, 1)
        feats.append(dq)
        feats.append(dz)
    return torch.cat(feats, dim=-1)


def gndm_parkour_1h_env_cfg(play: bool = False, library: str | None = None) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_tracking_env_cfg(play=play)
    lib_path = Path(library) if library is not None else PARKOUR_LIB
    if not lib_path.exists():
        full_lib = REPO_ROOT / "datasets" / "motion_lib" / "library.npz"
        if full_lib.exists():
            lib_path = full_lib

    old = cfg.commands["motion"]
    kw = {k: getattr(old, k) for k in old.__dataclass_fields__ if hasattr(old, k)}
    kw["motion_file"] = str(lib_path)
    cfg.commands["motion"] = MultiMotionCommandCfg(**kw)

    # 0. MimicNow/PHC-style reference-residual joint position action (target = cmd.joint_pos + 0.25 * clip(a, -2.5, 2.5))
    old_act = cfg.actions["joint_pos"]
    act_kw = {k: getattr(old_act, k) for k in old_act.__dataclass_fields__ if hasattr(old_act, k)}
    act_kw["command_name"] = "motion"
    act_kw["scale"] = 0.25
    act_kw["clip"] = None
    cfg.actions["joint_pos"] = ReferenceResidualJointPositionActionCfg(**act_kw)

    # 1. MimicNow multi-step future reference lookahead (+0.1s, +0.2s, +0.4s) for actor & critic
    lookahead_term = ObservationTermCfg(
        func=mimicnow_future_lookahead,
        params={"command_name": "motion", "offsets": (5, 10, 20)},
    )
    cfg.observations["actor"].terms["future_lookahead"] = lookahead_term
    cfg.observations["critic"].terms["future_lookahead"] = lookahead_term

    # 2. Wrist-free termination + jump-friendly 0.40 m vertical tolerance
    #    (Never terminate because the 1-hand Glock 17 wrist deviates in Z during aiming/jumping!)
    if "ee_body_pos" in cfg.terminations:
        cfg.terminations["ee_body_pos"].params["body_names"] = (
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        )
        cfg.terminations["ee_body_pos"].params["threshold"] = 0.40
    if "anchor_pos" in cfg.terminations:
        cfg.terminations["anchor_pos"].params["threshold"] = 0.40

    # 3. Right-wrist Glock 17 (0.47 kg) mass domain randomization [0.35, 0.55 kg]
    cfg.events["pistol_hand_mass"] = EventTermCfg(
        func=body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("right_wrist_yaw_link",)),
            "operation": "add",
            "ranges": (0.35, 0.55),
        },
    )

    if "self_collisions" in cfg.rewards:
        cfg.rewards["self_collisions"].weight = min(float(cfg.rewards["self_collisions"].weight), -1.5)

    return cfg


def gndm_parkour_1h_ppo_runner_cfg():
    rl = unitree_g1_tracking_ppo_runner_cfg()
    rl.actor.hidden_dims = (1024, 512, 256)
    rl.critic.hidden_dims = (1024, 512, 256)
    if isinstance(rl.actor.distribution_cfg, dict):
        rl.actor.distribution_cfg["init_std"] = 0.25
    rl.experiment_name = "gndm_g1_parkour_1h"
    rl.logger = "tensorboard"
    rl.save_interval = 500
    rl.max_iterations = 15_000
    return rl


def register_parkour_1h_tasks(register) -> None:
    from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

    register(
        task_id="GNDM-Parkour-1HGlock-G1-v0",
        env_cfg=gndm_parkour_1h_env_cfg(play=False),
        play_env_cfg=gndm_parkour_1h_env_cfg(play=True),
        rl_cfg=gndm_parkour_1h_ppo_runner_cfg(),
        runner_cls=MotionTrackingOnPolicyRunner,
    )
