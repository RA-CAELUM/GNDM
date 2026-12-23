"""Weapon action state machine: fire modes, bursts, pump / bolt cycling, magazine and a timed reload.

The executive (or a future fire-control system) only *requests* fire; this class decides when rounds actually leave
the muzzle. Reloading is a timed state (docs/RELOADING.md): no hand motion, the weapon is unavailable for `reload_s`.

    mech = WeaponMechanism(load_weapon("uts_15"))
    mech.pull_trigger(t)              # request one engagement (a burst for automatic weapons)
    for rnd in mech.update(t): ...    # rounds due this tick -> spawn projectiles, apply recoil
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.weapons.spec import WeaponSpec, load_weapon


@dataclass
class Round:
    t: float
    index_in_burst: int
    pellets: int


class WeaponMechanism:
    def __init__(self, spec: WeaponSpec, *, rounds: int | None = None, alt: bool = False) -> None:
        self.spec = spec
        self.alt = alt
        b = dict(spec.behaviour)
        b.pop("alt_fire", None)
        if alt:
            if not spec.behaviour.get("alt_fire"):
                raise ValueError(f"{spec.id} has no alt_fire")
            b.update(spec.behaviour["alt_fire"])
        self.behaviour = b
        self.mode_name = str(b.get("name", "alt" if alt else "primary"))
        self.cycle = str(b.get("cycle", "semi"))
        self.burst_rounds = max(1, int(b.get("burst_rounds", 1)))
        self.pellets = max(1, int(b.get("pellets", 1)))
        self.reload_s = float(b.get("reload_s", 2.0))
        self.capacity = int(b.get("magazine_capacity", spec.magazine_capacity))
        self.rounds = self.capacity if rounds is None else int(rounds)
        rpm = max(float(b.get("rate_of_fire_rpm", spec.rate_of_fire_rpm)), 1.0)
        # time between rounds inside a burst (cyclic rate) and the extra action time between trigger pulls
        self.round_interval_s = 60.0 / rpm
        self.cycle_s = float(b.get("cycle_s", 0.0))
        self._queue: list[float] = []
        self._burst_k = 0
        self._ready_t = 0.0          # earliest time the action is ready for the next trigger pull
        self.reloading_until = -1.0
        self.shots = 0               # rounds fired
        self.reloads = 0
        self.events: list[dict] = []  # telemetry: fire / reload events

    # --- queries -------------------------------------------------------------------------------------------
    def ready(self, t: float) -> bool:
        return (not self._queue) and t >= self._ready_t and t >= self.reloading_until and self.rounds > 0

    def is_reloading(self, t: float) -> bool:
        return t < self.reloading_until

    @property
    def busy(self) -> bool:
        return bool(self._queue)

    # --- commands ------------------------------------------------------------------------------------------
    def pull_trigger(self, t: float, *, rounds: int | None = None) -> bool:
        """Request an engagement; returns False when the action is not ready (cycling, reloading, empty)."""
        if not self.ready(t):
            return False
        n = min(self.burst_rounds if rounds is None else max(1, rounds), self.rounds)
        self._queue = [t + k * self.round_interval_s for k in range(n)]
        self._burst_k = 0
        return True

    def start_reload(self, t: float) -> None:
        if self.is_reloading(t) or self.rounds >= self.capacity:
            return
        self.reloading_until = t + self.reload_s
        self.reloads += 1
        self.events.append({"t": round(t, 3), "event": "reload", "duration_s": self.reload_s})

    def update(self, t: float) -> list[Round]:
        """Rounds that leave the muzzle at time t (call every control tick)."""
        if self.reloading_until >= 0.0 and t >= self.reloading_until and self.rounds < self.capacity:
            self.rounds = self.capacity
            self.reloading_until = -1.0
        out: list[Round] = []
        while self._queue and self._queue[0] <= t and self.rounds > 0:
            k = self._burst_k
            self._burst_k += 1
            self._queue.pop(0)
            self.rounds -= 1
            self.shots += 1
            out.append(Round(t=t, index_in_burst=k, pellets=self.pellets))
            self.events.append({"t": round(t, 3), "event": "fire", "rounds_left": self.rounds})
        if out and not self._queue:
            self._ready_t = t + self.round_interval_s + self.cycle_s
        if self.rounds <= 0:
            self._queue.clear()
            self.start_reload(t)
        return out

    def summary(self) -> dict:
        return {"weapon": self.spec.id, "mode": self.mode_name, "rounds_fired": self.shots, "reloads": self.reloads,
                "rounds_left": self.rounds, "capacity": self.capacity, "cycle": self.cycle}


def make_mechanisms(spec: WeaponSpec) -> dict[str, WeaponMechanism]:
    """'primary' plus 'alt' when the weapon has an alternate action (XM29 grenade module)."""
    out = {"primary": WeaponMechanism(spec)}
    if spec.behaviour.get("alt_fire"):
        out["alt"] = WeaponMechanism(spec, alt=True)
    return out


def recoil_scale(spec: WeaponSpec, *, alt: bool = False) -> float:
    """Kinematic recoil kick scale vs the reference weapon (recoil impulse ratio, clipped per category)."""
    from sim.weapons.spec import _profiles

    if alt and spec.behaviour.get("alt_fire", {}).get("recoil_scale") is not None:
        return float(spec.behaviour["alt_fire"]["recoil_scale"])

    ref = load_weapon(str(_profiles().get("reference_weapon", "m4a1")))
    b = spec.behaviour
    if b.get("recoilless"):
        return 0.35
    r = spec.recoil_impulse_ns / max(ref.recoil_impulse_ns, 1e-6)
    return float(min(max(r, 0.4), float(b.get("recoil_scale_cap", 2.0))))
