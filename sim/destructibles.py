"""Destructibles: physics-driven destructible environments for GNDM MuJoCo maps.

Destruction never applies a force. It only *removes structure* and lets MuJoCo do the rest:

  * Welded destructibles (`dst_<kind>_*` bodies with a free joint + `<body>_weld` equality):
    destroying one deactivates its weld (`data.eq_active`), so gravity and contacts take
    over (desks/racks come loose, partition slabs drop, canted columns topple, the canopy falls).
  * Static destructibles (`dst_glass_*`, `dst_wallbase_*` geoms): destroying one removes the
    geom's collision (`geom_contype/conaffinity = 0`), hides it and moves it to the "destroyed"
    geom group `DESTROYED_GROUP` (excluded by `ray_geomgroup()` so bullets fly through).

Damage sources (all measured, never injected):
  * Bullet impacts reported by `BulletSystem` (`register_bullet_hit`).
  * Contact impulses from MuJoCo (`mj_contactForce`) between a destructible and any *dynamic*
    body (the robot's limbs, doors, crates, falling debris). Contact with static world geometry
    (floor support) never counts, so resting props don't wear down by themselves.

Structural groups: `dst_tile_<group>_*` members are released once at least `GROUP_SUPPORTS_NEEDED`
of the group's `dst_column_<group>_*` supports are destroyed -> the collapse event.

Partitions: destroying `dst_wallbase_<id>` also releases `dst_wall_<id>` (and vice versa).

Usage:
    dest = DestructionSystem.from_model(model)      # None if the map has no destructibles
    bullets.hit_callbacks.append(dest.register_bullet_hit)
    ... each physics step:  dest.step(data, dt)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

DESTROYED_GROUP = 5
GROUP_SUPPORTS_NEEDED = 2

# kind: (hit points, contact-force floor in N, damage per bullet hit)
# Damage from contacts = integral of max(0, F - floor) dt   [N*s]
KIND_SPECS: dict[str, tuple[float, float, float]] = {
    "glass": (1.0, 40.0, 2.5),
    "wallbase": (8.0, 60.0, 2.5),
    "wall": (8.0, 60.0, 2.5),
    "desk": (12.0, 80.0, 2.5),
    "rack": (15.0, 120.0, 2.5),
    "column": (100.0, 400.0, 2.5),
    "tile": (40.0, 300.0, 2.5),
}


@dataclass
class Destructible:
    name: str
    kind: str
    geoms: list[int]
    hp: float
    force_floor: float
    bullet_damage: float
    body: int = -1            # welded body id (or -1 for static geoms)
    eq: int = -1              # weld equality id
    group: str | None = None  # structural group for columns/tiles
    damage: float = 0.0
    destroyed: bool = False
    destroyed_at: float | None = None
    partner: str | None = None
    cause: str = ""


@dataclass
class DestructionEvent:
    t: float
    name: str
    kind: str
    cause: str


@dataclass
class DestructionSystem:
    model: mujoco.MjModel
    items: dict[str, Destructible] = field(default_factory=dict)
    geom_owner: dict[int, str] = field(default_factory=dict)
    groups: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    released_groups: set[str] = field(default_factory=set)
    events: list[DestructionEvent] = field(default_factory=list)
    time: float = 0.0
    _static_body: np.ndarray | None = None

    # ------------------------------------------------------------------
    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "DestructionSystem | None":
        sysm = cls(model)
        name_of = lambda t, i: mujoco.mj_id2name(model, t, i) or ""  # noqa: E731

        # Welded bodies
        for b in range(1, model.nbody):
            bname = name_of(mujoco.mjtObj.mjOBJ_BODY, b)
            if not bname.startswith("dst_"):
                continue
            kind = bname.split("_")[1]
            if kind not in KIND_SPECS:
                continue
            eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{bname}_weld")
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
            hp, floor, bdmg = KIND_SPECS[kind]
            item = Destructible(bname, kind, geoms, hp, floor, bdmg, body=b, eq=eq)
            if kind in ("column", "tile"):
                item.group = bname.split("_")[2]
                role = "supports" if kind == "column" else "members"
                sysm.groups.setdefault(item.group, {"supports": [], "members": []})[role].append(bname)
            sysm._add(item)

        # Static geoms
        for g in range(model.ngeom):
            gname = name_of(mujoco.mjtObj.mjOBJ_GEOM, g)
            if model.geom_bodyid[g] != 0 or not gname.startswith("dst_"):
                continue
            kind = gname.split("_")[1]
            if kind not in KIND_SPECS:
                continue
            hp, floor, bdmg = KIND_SPECS[kind]
            item = Destructible(gname, kind, [g], hp, floor, bdmg)
            if kind == "wallbase":
                item.partner = gname.replace("dst_wallbase", "dst_wall")
            sysm._add(item)
        for it in list(sysm.items.values()):
            if it.kind == "wall":
                it.partner = it.name.replace("dst_wall", "dst_wallbase")

        if not sysm.items:
            return None
        # Bodies that never move: world (0) and anything welded to it with no joints.
        sysm._static_body = np.array(
            [b == 0 or (model.body_weldid[b] == 0) for b in range(model.nbody)], dtype=bool
        )
        return sysm

    def _add(self, item: Destructible) -> None:
        self.items[item.name] = item
        for g in item.geoms:
            self.geom_owner[g] = item.name

    # ------------------------------------------------------------------
    @staticmethod
    def ray_geomgroup() -> np.ndarray:
        """Geom-group mask for mj_ray that skips destroyed geometry."""
        mask = np.ones(6, dtype=np.uint8)
        mask[DESTROYED_GROUP] = 0
        return mask

    def register_bullet_hit(self, geom_id: int, pos: np.ndarray | None = None) -> None:
        name = self.geom_owner.get(int(geom_id))
        if name is None:
            return
        it = self.items[name]
        if not it.destroyed:
            it.damage += it.bullet_damage
            if it.damage >= it.hp:
                self.destroy(name, cause="bullet")

    def destroy(self, name: str, cause: str = "scripted", data: mujoco.MjData | None = None) -> None:
        it = self.items.get(name)
        if it is None or it.destroyed:
            return
        it.destroyed = True
        it.destroyed_at = self.time
        it.cause = cause
        m = self.model
        if it.eq >= 0:
            self._pending_weld_off.append(it.eq)
        else:
            for g in it.geoms:
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0
                m.geom_rgba[g, 3] = 0.0
                m.geom_group[g] = DESTROYED_GROUP
        self.events.append(DestructionEvent(self.time, name, it.kind, cause))
        if it.partner:
            self.destroy(it.partner, cause=f"linked:{name}")
        if it.kind == "column" and it.group:
            self._check_group(it.group)

    def _check_group(self, group: str) -> None:
        if group in self.released_groups:
            return
        g = self.groups.get(group, {})
        down = sum(1 for s in g.get("supports", []) if self.items[s].destroyed)
        if down >= min(GROUP_SUPPORTS_NEEDED, len(g.get("supports", [])) or 1):
            self.released_groups.add(group)
            self.events.append(DestructionEvent(self.time, group, "COLLAPSE", f"{down} supports destroyed"))
            for mname in g.get("members", []):
                self.destroy(mname, cause=f"collapse:{group}")

    # ------------------------------------------------------------------
    _pending_weld_off: list[int] = field(default_factory=list)

    def step(self, data: mujoco.MjData, dt: float) -> None:
        """Accumulate contact damage and apply pending structural releases. Call once per physics step."""
        self.time += dt
        m = self.model
        if self._pending_weld_off:
            for eq in self._pending_weld_off:
                data.eq_active[eq] = 0
            self._pending_weld_off.clear()
        if data.ncon == 0:
            return
        f6 = np.zeros(6, dtype=np.float64)
        hits: dict[str, float] = {}
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            n1, n2 = self.geom_owner.get(g1), self.geom_owner.get(g2)
            if n1 is None and n2 is None:
                continue
            mujoco.mj_contactForce(m, data, i, f6)
            fn = abs(float(f6[0]))
            for own, other in ((n1, g2), (n2, g1)):
                if own is None:
                    continue
                it = self.items[own]
                if it.destroyed:
                    continue
                ob = int(m.geom_bodyid[other])
                if self._static_body[ob]:
                    continue  # resting on / touching static architecture
                if self.geom_owner.get(other) == own:
                    continue
                other_owner = self.geom_owner.get(other)
                if other_owner is not None and not self.items[other_owner].destroyed:
                    continue  # two intact welded props touching
                hits[own] = max(hits.get(own, 0.0), fn)
        for own, fn in hits.items():
            it = self.items[own]
            if fn > it.force_floor:
                it.damage += (fn - it.force_floor) * dt
                if it.damage >= it.hp:
                    self.destroy(own, cause=f"impact {fn:.0f}N")

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        by_kind: dict[str, list[int]] = {}
        for it in self.items.values():
            tot, dead = by_kind.setdefault(it.kind, [0, 0])
            by_kind[it.kind] = [tot + 1, dead + int(it.destroyed)]
        return {
            "destructibles": {k: {"total": v[0], "destroyed": v[1]} for k, v in by_kind.items()},
            "collapse_groups_released": sorted(self.released_groups),
            "events": [e.__dict__ for e in self.events[-50:]],
        }
