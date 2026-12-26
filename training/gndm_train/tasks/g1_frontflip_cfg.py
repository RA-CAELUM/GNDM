"""Dedicated Unitree G1 360° Frontflip RL Task (`GNDM-Frontflip-G1-v0`).

Inherits official `mjlab` BeyondMimic-style flat tracking (`unitree_g1_flat_tracking_env_cfg`)
on `datasets/motion_lib/frontflip_mjlab.npz` (+6.88 rad/s forward-pitch 360° somersault,
min R_zz = -1.00, 220 frames @ 50 Hz) and adds a phase-gated `landing_feet_upright` reward
so the policy sticks a clean, dead-upright landing on both feet with zero cheat forces.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_REPO_ROOT = Path(__file__).resolve().parents[3]
FRONTFLIP_MOTION_FILE = str(_REPO_ROOT / "datasets" / "motion_lib" / "frontflip_mjlab_v2.npz")


def landing_feet_upright(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    phase_gate_start: float = 0.55,
    foot_height_target: float = 0.12,
    foot_height_margin: float = 0.15,
    ground_z: float = 0.0,
) -> torch.Tensor:
    """Phase-gated upright + feet-down landing reward in [0, 1]."""
    cmd = env.command_manager.get_term(command_name)
    assert isinstance(cmd, MotionCommand)
    total = max(int(cmd.motion.time_step_total) - 1, 1)
    phase = cmd.time_steps.float() / float(total)
    denom = max(1.0 - phase_gate_start, 1e-6)
    gate = torch.clamp((phase - phase_gate_start) / denom, 0.0, 1.0)

    robot = env.scene[asset_cfg.name]
    upright = torch.clamp(-robot.data.projected_gravity_b[:, 2], 0.0, 1.0)

    foot_z = robot.data.body_link_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3] - ground_z
    feet_down = torch.clamp((foot_height_target + foot_height_margin - foot_z) / max(foot_height_margin, 1e-6), 0.0, 1.0).mean(dim=-1)
    return gate * upright * feet_down


def gndm_frontflip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=True, play=play)
    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.motion_file = FRONTFLIP_MOTION_FILE

    # Relax strict 0.25m tracking terminations during ballistic 360° flip learning
    # so adaptive RSI doesn't stall at bin 0.20 on transient mid-air limb deviations.
    if "anchor_pos" in cfg.terminations:
        cfg.terminations["anchor_pos"].params["threshold"] = 0.55
    if "ee_body_pos" in cfg.terminations:
        cfg.terminations["ee_body_pos"].params["threshold"] = 0.55

    cfg.rewards["landing_feet_upright"] = RewardTermCfg(
        func=landing_feet_upright,
        weight=8.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            "phase_gate_start": 0.50,
            "foot_height_target": 0.12,
            "foot_height_margin": 0.15,
            "ground_z": 0.0,
        },
    )
    return cfg


def gndm_frontflip_ppo_runner_cfg():
    rl = unitree_g1_tracking_ppo_runner_cfg()
    rl.experiment_name = "gndm_g1_frontflip"
    rl.logger = "tensorboard"
    rl.save_interval = 500
    rl.max_iterations = 4000
    return rl


def register_frontflip_tasks(register) -> None:
    from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

    register(
        task_id="GNDM-Frontflip-G1-v0",
        env_cfg=gndm_frontflip_env_cfg(play=False),
        play_env_cfg=gndm_frontflip_env_cfg(play=True),
        rl_cfg=gndm_frontflip_ppo_runner_cfg(),
        runner_cls=MotionTrackingOnPolicyRunner,
    )
