"""Task registration for GNDM Unitree G1 unified paintball RL training."""

from .g1_paintball_env_cfg import (
    gndm_paintball_decoupled_env_cfg,
    gndm_paintball_ppo_runner_cfg,
    gndm_paintball_rough_env_cfg,
    register_gndm_tasks,
)

__all__ = [
    "gndm_paintball_decoupled_env_cfg",
    "gndm_paintball_rough_env_cfg",
    "gndm_paintball_ppo_runner_cfg",
    "register_gndm_tasks",
]
