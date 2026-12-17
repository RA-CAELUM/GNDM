"""Attach the M4A1 collision proxies (repo `sim/rifle_collision.py`) to a training env's robot + a world-contact penalty."""

from __future__ import annotations

from pathlib import Path
import sys

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg

_REPO = Path(__file__).resolve().parents[3]


def add_rifle_collision(cfg: ManagerBasedRlEnvCfg, *, slung: bool, weight: float = -1.5) -> ManagerBasedRlEnvCfg:
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from sim.rifle_collision import HAND_PROXY_BODY, SLUNG_PROXY_BODY, add_proxies_to_spec

    from gndm_train.mdp.gait_rewards import rifle_world_contact

    robot = cfg.scene.entities["robot"]
    base_spec_fn = robot.spec_fn

    def spec_fn():
        spec = base_spec_fn()
        add_proxies_to_spec(spec, hand_active=not slung, slung_active=slung)
        return spec

    robot.spec_fn = spec_fn
    # mjlab's G1 CollisionCfg disables every geom not named `*_collision` (disable_other_geoms=True); re-enable the
    # active proxy set with a second CollisionCfg applied after it (inactive set stays contype/conaffinity 0).
    from mjlab.utils.spec_config import CollisionCfg

    active = r"slung_rifle_col_.*" if slung else r"rifle_col_.*"
    robot.collisions = tuple(robot.collisions) + (
        CollisionCfg(geom_names_expr=(active,), contype=1, conaffinity=1, condim=3, priority=0, disable_other_geoms=False),
    )
    sensor = ContactSensorCfg(
        name="rifle_world_contact",
        primary=ContactMatch(mode="body", pattern=SLUNG_PROXY_BODY if slung else HAND_PROXY_BODY, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(list(cfg.scene.sensors) + [sensor])
    # the active proxies add rifle-world contacts: raise the per-world contact / constraint budget (default 70 / 1500)
    cfg.sim.nconmax = max(int(cfg.sim.nconmax or 0), 128)
    cfg.sim.njmax = max(int(cfg.sim.njmax or 0), 2500)
    cfg.rewards["rifle_world_contact"] = RewardTermCfg(func=rifle_world_contact, weight=weight)
    return cfg
