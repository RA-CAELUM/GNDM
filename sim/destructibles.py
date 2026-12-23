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

Breachable walls (`dst_brick_*`, built by sim/mjcf/make_breachable.py) add three things:
  * Blasts (`explode`): grenade / RPG damage by distance and line of sight.
  * Support: after any release, a chunk with no path through intact chunks to the floor or to fixed structure
    falls too, so a hole in the bottom of a wall brings the masonry above it down.
  * `BlastRig`: the blast pushes debris through *contact*: a ring of kinematic (mocap) shock spheres flies out from
    the blast for a few hundredths of a second. Plus a fireball and smoke (visual-only geoms) for footage.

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
    "brick": (10.0, 4000.0, 0.25),   # pre-cut wall chunks (sim/mjcf/make_breachable.py)
}

# Explosives: (damage radius m, peak damage at the centre, shock speed m/s, shock duration s, fireball radius m)
# Damage falls off as peak * (1 - r / radius)^2; a chunk with structure between it and the blast takes 20 %.
BLASTS: dict[str, tuple[float, float, float, float, float]] = {
    "grenade": (4.0, 14.0, 14.0, 0.06, 1.6),
    "rpg": (2.4, 45.0, 26.0, 0.09, 2.4),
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
            if it.body >= 0:
                m.body_gravcomp[it.body] = 0.0   # pre-cut wall chunks are carried by the wall until released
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
            if self._support is not None and self._support["bricks"]:
                self._release_unsupported(data)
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

    # ------------------------------------------------------------------ breachable walls
    _support: dict | None = None

    def _build_support(self, data: mujoco.MjData) -> None:
        """Adjacency between bricks (boxes within 2 cm of each other) and the anchored set (resting on, or butting
        against, fixed structure)."""
        m = self.model
        bricks = [n for n, it in self.items.items() if it.kind == "brick" and it.body >= 0]
        if not bricks:
            self._support = {"bricks": [], "adj": {}, "anchors": set()}
            return
        lo, hi = [], []
        for n in bricks:
            g = self.items[n].geoms[0]
            R = data.geom_xmat[g].reshape(3, 3); ext = np.abs(R) @ m.geom_size[g]
            lo.append(data.geom_xpos[g] - ext); hi.append(data.geom_xpos[g] + ext)
        lo, hi = np.array(lo), np.array(hi)
        tol = 0.02
        adj = {n: set() for n in bricks}
        for i, n in enumerate(bricks):
            ov = np.all((lo <= hi[i] + tol) & (hi >= lo[i] - tol), axis=1); ov[i] = False
            for j in np.nonzero(ov)[0]:
                adj[n].add(bricks[j])
        anchors = set()
        gid = np.zeros(1, np.int32)
        for i, n in enumerate(bricks):
            g = self.items[n].geoms[0]; c = data.geom_xpos[g]; R = data.geom_xmat[g].reshape(3, 3)
            hs = m.geom_size[g]
            # rays from the chunk's centre (ignoring the chunk): down, and both ways along the wall
            probes = [(np.array([0, 0, -1.0]), hs[2] * abs(R[2, 2]) + hs[0] * abs(R[2, 0]))]
            probes += [(R[:, 0] * sgn, hs[0]) for sgn in (-1, 1)]
            for v, half in probes:
                dist = mujoco.mj_ray(m, data, c, v, None, 1, self.items[n].body, gid)
                if 0 <= dist < half + 0.03 and self._static_body[m.geom_bodyid[gid[0]]]:
                    anchors.add(n); break
        self._support = {"bricks": bricks, "adj": adj, "anchors": anchors}

    def _release_unsupported(self, data: mujoco.MjData) -> int:
        if self._support is None:
            self._build_support(data)
        sup = self._support
        alive = {n for n in sup["bricks"] if not self.items[n].destroyed}
        seen = {n for n in sup["anchors"] if n in alive}
        stack = list(seen)
        while stack:
            for nb in sup["adj"][stack.pop()]:
                if nb in alive and nb not in seen:
                    seen.add(nb); stack.append(nb)
        loose = alive - seen
        for n in loose:
            self.destroy(n, cause="unsupported")
        return len(loose)

    def explode(self, data: mujoco.MjData, center, kind: str = "rpg", rig: "BlastRig | None" = None,
                direction=None) -> dict:
        """Grenade / RPG blast at `center`: damage destructibles by distance and line of sight, release what breaks
        and what loses support, and fire the rig's contact shock + effects."""
        if self._support is None:
            self._build_support(data)
        radius, peak, *_ = BLASTS[kind]
        center = np.asarray(center, float)
        m = self.model
        gid = np.zeros(1, np.int32)
        broken = 0
        for name, it in self.items.items():
            if it.destroyed:
                continue
            g = it.geoms[0]
            p = data.geom_xpos[g]
            # distance to the box surface, not its centre
            R = data.geom_xmat[g].reshape(3, 3); local = R.T @ (center - p)
            r = float(np.linalg.norm(local - np.clip(local, -m.geom_size[g], m.geom_size[g])))
            if r >= radius:
                continue
            dmg = peak * (1.0 - r / radius) ** 2
            v = p - center; dist = float(np.linalg.norm(v))
            if dist > 1e-6:
                hit = mujoco.mj_ray(m, data, center, v / dist, self.ray_geomgroup(), 1, -1, gid)
                if 0 <= hit < dist - 0.3 and self.geom_owner.get(int(gid[0])) is None:
                    dmg *= 0.2   # fixed structure between the blast and this piece
            it.damage += dmg
            if it.damage >= it.hp:
                self.destroy(name, cause=kind); broken += 1
        fell = self._release_unsupported(data)
        if rig is not None:
            rig.trigger(data, center, kind, direction)
        self.events.append(DestructionEvent(self.time, kind, "BLAST", f"{broken} broken, {fell} unsupported"))
        return {"broken": broken, "unsupported": fell}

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


# ---------------------------------------------------------------------------- blast rig (contact shock + effects)
def add_blast_rig(spec: mujoco.MjSpec, name: str = "blast", n_shock: int = 32, n_fx: int = 7) -> None:
    """Kinematic shock spheres (collide, invisible) and visual-only fireball / smoke spheres, parked below ground."""
    for i in range(n_shock):
        b = spec.worldbody.add_body(name=f"{name}_shock{i}", mocap=True, pos=(0, 0, -200 - i))
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(0.16, 0, 0), rgba=(0, 0, 0, 0), group=4,
                   contype=1, conaffinity=1, friction=(0.3, 0.005, 0.0001))
    for k in range(n_fx):
        spec.add_material(name=f"{name}_fxmat{k}", rgba=(1, 0.6, 0.2, 0), emission=0.0)
        b = spec.worldbody.add_body(name=f"{name}_fx{k}", mocap=True, pos=(0, 0, -300 - k))
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(8.0, 0, 0), material=f"{name}_fxmat{k}",   # sets the cull radius
                   contype=0, conaffinity=0, group=1)


@dataclass
class BlastRig:
    model: mujoco.MjModel
    name: str = "blast"
    shock: list = field(default_factory=list)
    fx: list = field(default_factory=list)
    _t: float = -1.0
    _kind: str = "rpg"
    _c: np.ndarray | None = None
    _dirs: np.ndarray | None = None
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self):
        m = self.model
        for i in range(10_000):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{self.name}_shock{i}")
            if bid < 0:
                break
            self.shock.append(m.body_mocapid[bid])
        for k in range(10_000):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{self.name}_fx{k}")
            if bid < 0:
                break
            self.fx.append((m.body_mocapid[bid], m.body_geomadr[bid], m.geom_matid[m.body_geomadr[bid]]))
            m.geom_size[m.body_geomadr[bid], 0] = 0.0

    def trigger(self, data, center, kind: str = "rpg", direction=None):
        self._t, self._kind, self._c = 0.0, kind, np.asarray(center, float)
        n = len(self.shock)
        k = np.arange(n) + 0.5                       # Fibonacci sphere
        z = 1 - 2 * k / n; r = np.sqrt(1 - z * z); ph = np.pi * (1 + 5 ** 0.5) * k
        dirs = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
        if direction is not None:                    # RPG: most of the blast goes on along the flight path
            dvec = np.asarray(direction, float); dvec /= np.linalg.norm(dvec)
            dirs = dirs + 1.6 * dvec; dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs[:, 2] = np.abs(dirs[:, 2]) * 0.6 + 0.1  # nothing goes into the ground; debris kicks up
        self._dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        self._smoke = self._rng.normal(0, 0.5, (len(self.fx), 3)) * np.array([1, 1, 0.3])

    def step(self, data, dt: float):
        if self._t < 0:
            return
        self._t += dt
        t = self._t
        radius, peak, speed, dur, fire_r = BLASTS[self._kind]
        m = self.model
        for i, mid in enumerate(self.shock):
            data.mocap_pos[mid] = (self._c + self._dirs[i] * (0.1 + speed * t)) if t < dur else (0, 0, -200 - i)
        for k, (mid, g, mat) in enumerate(self.fx):
            if k == 0:   # fireball: flash out in 0.12 s, cool from orange to dark, fade by 1.2 s
                a = min(1.0, t / 0.12); size = fire_r * (0.3 + 0.7 * a)
                heat = max(0.0, 1.0 - t / 0.6)
                rgba = (1.0 * heat + 0.25 * (1 - heat), 0.55 * heat + 0.22 * (1 - heat), 0.15 * heat + 0.2 * (1 - heat),
                        max(0.0, 0.95 - t / 1.2))
                m.mat_emission[mat] = 0.9 * heat
                pos = self._c + np.array([0, 0, 0.4 * t])
            else:        # smoke puffs: grow, rise and drift for ~6 s
                life = t - 0.05 * k
                if life < 0:
                    size, rgba, pos = 0.0, (0.3, 0.3, 0.3, 0.0), self._c
                else:
                    size = fire_r * (0.5 + 0.55 * min(life, 4.0))
                    g_ = 0.32 + 0.05 * (k % 3)
                    rgba = (g_, g_ * 0.97, g_ * 0.93, max(0.0, 0.7 * (1 - life / 6.0)))
                    m.mat_emission[mat] = 0.0
                    pos = self._c + self._smoke[k] * min(life, 2.0) + np.array([0, 0, 0.6 * life + 0.3])
            m.geom_size[g, 0] = size
            m.mat_rgba[mat] = rgba
            data.mocap_pos[mid] = pos if size > 0 else (0, 0, -300 - k)
        if t > 7.0:
            self._t = -1.0
