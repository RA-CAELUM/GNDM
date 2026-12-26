"""Part-2 Terrain-Aware Parkour Task (`GNDM-Parkour-Terrain-G1-v0`): Box Climb + Gap Jumps + High Hurdles.

Inherits the exact perceptive `height_scan` observation & 29-DOF action space of `gndm_athletic_v12`
so it can warmstart directly from `athletic_steady_v12_4k-gcp_l4/model_27988.pt` (28k iters) and
immediately learn:
  - Elevated open gap jumps (`ParkourGapPlatformsTerrainCfg`: 0.22 -> 1.10 m gaps at z = 0.65 m)
  - High box climbs & 2-tier mantles (`ClimbBoxesTerrainCfg`: 0.16 -> 0.50 m steps)
  - High parkour hurdles / speed vaults (`HurdleCourseTerrainCfg`: 0.16 -> 0.52 m bars)
  - Right-wrist Glock 17 mass DR (`+0.35..+0.55 kg`) for 1-hand Gun-Fu deployment readiness.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.dr import body_mass
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from gndm_train.tasks.g1_athletic_env_cfg import gndm_athletic_env_cfg
from gndm_train.tasks.g1_paintball_env_cfg import gndm_paintball_ppo_runner_cfg
from gndm_train.terrains.hurdle_course import HurdleCourseTerrainCfg
from gndm_train.terrains.parkour_climb import ClimbBoxesTerrainCfg
from gndm_train.terrains.parkour_gaps import ParkourGapPlatformsTerrainCfg


def gndm_parkour_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = gndm_athletic_env_cfg(play=play)

    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        sub = cfg.scene.terrain.terrain_generator.sub_terrains
        flat_cfg = sub.get("flat")
        sub.clear()

        sub["parkour_gaps"] = ParkourGapPlatformsTerrainCfg(
            proportion=0.35,
            gap_width_range=(0.22, 1.10),
            ring_depth_range=(1.10, 1.45),
            platform_height=0.65,
            spawn_width_range=(1.60, 2.00),
            border_width=0.25,
        )
        sub["climb_boxes"] = ClimbBoxesTerrainCfg(
            proportion=0.35,
            step_height_range=(0.16, 0.50),
            crate_depth_range=(1.15, 1.45),
            gap_runway_range=(1.05, 1.35),
            platform_width_range=(1.60, 2.20),
            two_tier_prob=0.55,
            border_width=0.25,
        )
        sub["hurdle_course"] = HurdleCourseTerrainCfg(
            proportion=0.25,
            hurdle_height_range=(0.16, 0.52),
            hurdle_thickness=0.20,
            hurdle_spacing_range=(1.75, 2.25),
            platform_width_range=(1.60, 2.20),
            border_width=0.35,
        )
        if flat_cfg is not None:
            flat_cfg.proportion = 0.05
            sub["flat"] = flat_cfg

    # Right-wrist Glock 17 (0.47 kg) mass DR so terrain parkour stays rock-solid with 1-hand pistol!
    cfg.events["pistol_hand_mass"] = EventTermCfg(
        func=body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("right_wrist_yaw_link",)),
            "operation": "add",
            "ranges": (0.35, 0.55),
        },
    )
    return cfg


def gndm_parkour_terrain_ppo_runner_cfg():
    rl = gndm_paintball_ppo_runner_cfg("gndm_g1_parkour_terrain")
    rl.logger = "tensorboard"
    rl.save_interval = 250
    rl.max_iterations = 5_000
    return rl


def register_parkour_terrain_tasks(register) -> None:
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    register(
        task_id="GNDM-Parkour-Terrain-G1-v0",
        env_cfg=gndm_parkour_terrain_env_cfg(play=False),
        play_env_cfg=gndm_parkour_terrain_env_cfg(play=True),
        rl_cfg=gndm_parkour_terrain_ppo_runner_cfg(),
        runner_cls=VelocityOnPolicyRunner,
    )
