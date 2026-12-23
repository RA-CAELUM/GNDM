"""Weapon registry, behaviour profiles, action state machine and fire-control interface types."""

from __future__ import annotations

import pytest

from sim.fire_control.interfaces import (
    AimSolution,
    FireControl,
    FireControlInputs,
    FireControlOutput,
    MuzzleState,
    TargetTrack,
    WeaponState,
    to_dict,
)
from sim.weapons.mechanism import WeaponMechanism, make_mechanisms, recoil_scale
from sim.weapons.spec import list_weapons, load_weapon, validate


def test_every_weapon_asset_is_valid():
    ids = list_weapons()
    assert len(ids) >= 17
    for wid in ids:
        assert validate(load_weapon(wid)) == [], wid


def test_categories_cover_the_required_systems():
    cats = {load_weapon(w).category for w in list_weapons()}
    assert {"pistol", "smg", "shotgun", "sniper", "launcher", "assault_rifle"} <= cats


def test_semi_auto_one_round_per_pull_and_cyclic_rate():
    m = WeaponMechanism(load_weapon("m4a1"))
    assert m.pull_trigger(0.0)
    assert len(m.update(0.0)) == 1
    assert not m.ready(0.01)                     # still inside the cyclic interval
    assert m.ready(0.0 + m.round_interval_s + 1e-6)


def test_smg_fires_a_burst_at_cyclic_rate():
    m = WeaponMechanism(load_weapon("bt_apc9"))
    assert m.burst_rounds == 3
    m.pull_trigger(0.0)
    fired = sum(len(m.update(k * 0.01)) for k in range(30))
    assert fired == 3 and m.rounds == m.capacity - 3


def test_shotgun_pellets_and_pump_cycle():
    m = WeaponMechanism(load_weapon("uts_15"))
    m.pull_trigger(0.0)
    r = m.update(0.0)
    assert r[0].pellets == 9
    assert not m.ready(0.5)                      # pump stroke (cycle_s 0.55) + cyclic interval
    assert m.ready(1.5)


def test_bolt_action_is_slow():
    m = WeaponMechanism(load_weapon("m200_intervention"))
    m.pull_trigger(0.0)
    m.update(0.0)
    assert not m.ready(2.0) and m.ready(4.5)


def test_timed_reload_when_empty():
    w = load_weapon("mk153_smaw")                 # single-shot launcher
    m = WeaponMechanism(w)
    m.pull_trigger(0.0)
    m.update(0.0)
    assert m.rounds == 0 and m.is_reloading(0.1)
    assert not m.pull_trigger(1.0)
    m.update(m.reload_s + 0.1)
    assert m.rounds == m.capacity and m.reloads == 1


def test_xm29_has_grenade_alt_fire():
    mechs = make_mechanisms(load_weapon("xm29_oicw"))
    assert set(mechs) == {"primary", "alt"}
    alt = mechs["alt"]
    assert alt.capacity == 6 and alt.behaviour["projectile"] == "grenade"
    assert recoil_scale(load_weapon("xm29_oicw"), alt=True) > recoil_scale(load_weapon("xm29_oicw"))


def test_no_alt_fire_raises():
    with pytest.raises(ValueError):
        WeaponMechanism(load_weapon("m4a1"), alt=True)


def test_recoil_scale_orders_weapons():
    assert recoil_scale(load_weapon("sig_sauer_m17")) < recoil_scale(load_weapon("m4a1")) < recoil_scale(
        load_weapon("m200_intervention"))
    assert recoil_scale(load_weapon("mk153_smaw")) < 0.5      # recoilless


class _EchoFCS:
    """Minimal FireControl for the protocol check: aims at the first track, never fires."""

    def reset(self) -> None:
        pass

    def select_target(self, inputs: FireControlInputs) -> str | None:
        return inputs.tracks[0].track_id if inputs.tracks else None

    def update(self, inputs: FireControlInputs) -> FireControlOutput:
        return FireControlOutput(solution=AimSolution(0.0, 0.0, 0.01), aim_yaw_cmd=inputs.aim_yaw_cmd,
                                 aim_pitch_cmd=inputs.aim_pitch_cmd, fire=False, reason="test")


def test_fire_control_protocol_and_serialisation():
    fcs = _EchoFCS()
    assert isinstance(fcs, FireControl)
    inp = FireControlInputs(
        t=1.0, muzzle=MuzzleState((0, 0, 1), (1, 0, 0), (0, 0, 1)),
        weapon=WeaponState("m4a1", "primary", "bullet", 884.0, 0.07, 1, 0.0, 30, 30, True, False),
        tracks=[TargetTrack("target_plate_c1_01", (5.0, 0.0, 1.0))])
    out = fcs.update(inp)
    assert out.fire is False and to_dict(inp)["tracks"][0]["track_id"] == "target_plate_c1_01"
