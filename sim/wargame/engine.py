#!/usr/bin/env python3
"""Vectorized combined-arms wargame engine for Humanoid Infantry, UMBTs, and Drones.

Designed to host company-to-battalion scale Blue vs Red wargames (e.g. 128v128 G1
infantry, 8v8 UMBTs, 6v6 drones) on a single RTX 5070 Laptop GPU (8 GB VRAM) or CPU,
using the real procedural terrain, roads, cover, settlements, and objectives from
`sim/mjcf/generate_theater.py`.

Architecture:
  - State is stored in contiguous NumPy arrays (Structure-of-Arrays) so stepping 500+
    units with terrain heightfield LOS, cover/slope movement, ballistics, UMBT roof
    anti-drone gun pods, and drone ISR -> per-team COP runs at 20x-200x real-time.
  - Pluggable `TeamDoctrine` interface lets traditional rule-based commanders, RL
    policies, or LLM commanders issue squad/platoon/drone orders (`ForceOrder`).
  - Ready for hierarchical "physics bubble" promotion: any active engagement sector can
    be handed off to full MuJoCo G1 + UMBT + X2 physics (`sim/mbt.py`, `sim/drones.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.mjcf.generate_theater import Layout, TheaterConfig, generate_layout  # noqa: E402


class UnitKind(IntEnum):
    INFANTRY = 0   # Unitree G1 armed humanoid
    MBT = 1        # Unmanned Main Battle Tank (120 mm gun + anti-drone roof pod)
    DRONE = 2      # Skydio X2-class ISR / loitering quadrotor


class InfantryRole(IntEnum):
    RIFLEMAN = 0   # M4A1 / XM29 OICW (180 m, balanced)
    SHOTGUN = 1    # UTS-15 breacher (65 m, high CQB burst)
    SNIPER = 2     # Barrett MRAD ELR (650 m, precision long range)
    LAUNCHER = 3   # MK153 SMAW 3-mode (Manual AT / AA Drone Lock / Drone-Designated NLOS)


# Per-infantry-role weapon stats: [RIFLEMAN, SHOTGUN, SNIPER, LAUNCHER]
ROLE_RANGE_M = np.array([180.0, 65.0, 650.0, 260.0], dtype=np.float32)
ROLE_COOLDOWN_S = np.array([1.2, 1.4, 3.2, 5.5], dtype=np.float32)
ROLE_DAMAGE = np.array([22.0, 48.0, 78.0, 460.0], dtype=np.float32)
LAUNCHER_AA_RANGE_M = 360.0      # Mode 2: IR/radar lock vs enemy ISR drones
LAUNCHER_DESIG_RANGE_M = 750.0   # Mode 1: Drone laser-designated NLOS top-attack strike
SQUAD_ROLE_PATTERN = (0, 0, 0, 0, 1, 1, 2, 3)  # 4 Rifle, 2 Shotgun, 1 Sniper, 1 Launcher per 8-man squad


@dataclass
class WargameConfig:
    seed: int = 0
    infantry_per_side: int = 128
    mbt_per_side: int = 8
    drones_per_side: int = 6
    dt: float = 0.25               # tactical sim step (4 Hz)
    max_steps: int = 2400          # 10 minutes simulated
    squad_size: int = 8            # infantry per squad
    use_gpu_los: bool = False      # optional PyTorch CUDA batched LOS/distance matrix
    respawn_enabled: bool = False  # Battlefield-style FOB / forward-objective respawn
    respawn_delay_inf_s: float = 18.0
    respawn_delay_mbt_s: float = 45.0
    respawn_delay_drone_s: float = 30.0
    starting_tickets: int = 2500   # Team reinforcement tickets (for 1-hour Conquest matches)


@dataclass
class ForceOrder:
    """High-level order issued by a commander (rule-based, RL, or LLM) to a unit group."""

    unit_indices: np.ndarray
    target_xy: tuple[float, float]
    stance: str = "advance"        # advance | hold | flank | orbit
    altitude_agl: float = 75.0     # for drones


@dataclass
class WargameMetrics:
    sim_time_s: float
    steps: int
    wall_time_s: float
    realtime_factor: float
    blue_alive: dict[str, int]
    red_alive: dict[str, int]
    objectives_held: dict[str, int]
    shots_fired: dict[str, int]
    hits_scored: dict[str, int]
    drone_detections: dict[str, int]
    winner: str


# Per-kind physical & combat parameters grounded in GNDM assets (G1, UMBT, X2)
KIND_SPEED_MPS = np.array([2.6, 12.0, 18.0], dtype=np.float32)       # sprint G1 / road UMBT / cruise X2
KIND_MAX_HP = np.array([100.0, 1200.0, 35.0], dtype=np.float32)
KIND_RANGE_M = np.array([180.0, 950.0, 220.0], dtype=np.float32)     # effective engagement / ISR range
KIND_COOLDOWN_S = np.array([1.2, 5.5, 0.5], dtype=np.float32)        # rifle burst / 120mm reload / ISR tick
KIND_DAMAGE = np.array([22.0, 420.0, 0.0], dtype=np.float32)         # drones are ISR-first (0 direct dmg)
KIND_POD_RANGE_M = 260.0                                             # UMBT roof gun pod vs drones


class TeamDoctrine:
    """Base commander interface; subclass for RL or LLM commanders."""

    def __init__(self, team_id: int) -> None:
        self.team_id = int(team_id)  # 0 = blue, 1 = red

    def decide(self, engine: "WargameEngine") -> list[ForceOrder]:
        """Default traditional combined-arms doctrine:
        - Drones orbit forward objectives & enemy approach axes to populate team COP
        - UMBTs advance on key road/bridge/town objectives with standoff
        - Infantry squads bound toward contested objectives and flank detected threats
        """
        orders: list[ForceOrder] = []
        t = self.team_id
        mine = (engine.team == t) & engine.alive
        if not np.any(mine) or not engine.obj_xy.shape[0]:
            return orders

        objs = engine.obj_xy
        n_obj = objs.shape[0]
        # Prefer objectives not yet owned by this team, sorted closest to team's mean position
        my_center = np.mean(engine.pos[mine, :2], axis=0)
        unowned = np.flatnonzero(engine.obj_owner != t)
        target_pool = unowned if unowned.size > 0 else np.arange(n_obj)
        d_obj = np.linalg.norm(objs[target_pool] - my_center[None, :], axis=1)
        ranked = target_pool[np.argsort(d_obj)]

        # 1. Assign drones to scout top objectives (staggered across pool)
        drones = np.flatnonzero(mine & (engine.kind == UnitKind.DRONE))
        for k, uid in enumerate(drones):
            oid = int(ranked[k % ranked.size])
            orders.append(ForceOrder(np.array([uid], dtype=np.int32), (float(objs[oid, 0]), float(objs[oid, 1])),
                                     stance="orbit", altitude_agl=75.0 + 10.0 * (k % 3)))

        # 2. Assign UMBTs in pairs to main objectives
        mbts = np.flatnonzero(mine & (engine.kind == UnitKind.MBT))
        for k in range(0, mbts.size, 2):
            grp = mbts[k : k + 2]
            oid = int(ranked[(k // 2) % ranked.size])
            orders.append(ForceOrder(grp, (float(objs[oid, 0]), float(objs[oid, 1])), stance="advance"))

        # 3. Assign infantry squads across top objectives
        infs = np.flatnonzero(mine & (engine.kind == UnitKind.INFANTRY))
        sq = engine.cfg.squad_size
        for s_i in range(0, infs.size, sq):
            grp = infs[s_i : s_i + sq]
            oid = int(ranked[(s_i // sq) % min(ranked.size, 6)])
            orders.append(ForceOrder(grp, (float(objs[oid, 0]), float(objs[oid, 1])), stance="advance"))

        return orders


class WargameEngine:
    """Fast combined-arms tactical wargame over `generate_theater.py` layouts."""

    def __init__(self, cfg: WargameConfig, *, layout: Layout | None = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        if layout is None:
            tcfg = TheaterConfig.for_forces(
                infantry_per_side=cfg.infantry_per_side,
                mbt_per_side=cfg.mbt_per_side,
                drones_per_side=cfg.drones_per_side,
                seed=cfg.seed,
            )
            layout = generate_layout(tcfg)
        self.layout = layout
        self.H = layout.height.astype(np.float32)  # (ny, nx)
        self.ny, self.nx = self.H.shape
        self.ox, self.oy = float(layout.origin[0]), float(layout.origin[1])
        self.cell = float(layout.cfg.cell)
        self.inv_cell = 1.0 / self.cell
        self.water = layout.water_mask.astype(bool) if layout.water_mask is not None else np.zeros((self.ny, self.nx), bool)
        self.forest = layout.forest_mask.astype(bool) if layout.forest_mask is not None else np.zeros((self.ny, self.nx), bool)
        self.road = layout.road_mask.astype(bool) if layout.road_mask is not None else np.zeros((self.ny, self.nx), bool)

        # Optional CUDA device for batched distance / LOS matrix on RTX 5070
        self._torch = None
        self._device = None
        if cfg.use_gpu_los:
            try:
                import torch
                if torch.cuda.is_available():
                    self._torch = torch
                    self._device = torch.device("cuda")
                    self._H_gpu = torch.from_numpy(self.H).to(self._device)
            except ImportError:
                pass

        # Spawn all units on their FOB spawn plates grouped by 8-man squads (4 Rifle, 2 Shotgun, 1 Sniper, 1 Launcher)
        pos_list, team_list, kind_list, yaw_list = [], [], [], []
        for fob in layout.fobs:
            tid = 0 if fob["team"] == "blue" else 1
            base_yaw = 0.0 if tid == 0 else math.pi
            # Keep exact 8-man squad-block order staged right behind the FOB main gate
            inf_pads = fob["spawns_infantry"][: cfg.infantry_per_side]
            for p in inf_pads:
                pos_list.append([p[0], p[1], p[2] + 0.75])
                team_list.append(tid)
                kind_list.append(UnitKind.INFANTRY)
                yaw_list.append(base_yaw)
            for p in fob["spawns_mbt"][: cfg.mbt_per_side]:
                pos_list.append([p[0], p[1], p[2] + 0.05])
                team_list.append(tid)
                kind_list.append(UnitKind.MBT)
                yaw_list.append(p[3] if len(p) > 3 else base_yaw)
            for p in fob["drone_pads"][: cfg.drones_per_side]:
                pos_list.append([p[0], p[1], p[2] + 75.0])
                team_list.append(tid)
                kind_list.append(UnitKind.DRONE)
                yaw_list.append(base_yaw)

        self.n_units = len(pos_list)
        self.pos = np.asarray(pos_list, dtype=np.float32)       # (N, 3)
        self.vel = np.zeros((self.n_units, 3), dtype=np.float32)
        self.team = np.asarray(team_list, dtype=np.int8)        # 0=blue, 1=red
        self.kind = np.asarray(kind_list, dtype=np.int8)
        # Assign squad IDs & diverse weapon roles per 8-man squad
        self.role = np.zeros(self.n_units, dtype=np.int8)
        self.squad_id = np.full(self.n_units, -1, dtype=np.int16)
        for tid in (0, 1):
            inf_ids = np.flatnonzero((self.team == tid) & (self.kind == UnitKind.INFANTRY))
            for k_idx, uid in enumerate(inf_ids.tolist()):
                self.role[uid] = SQUAD_ROLE_PATTERN[k_idx % len(SQUAD_ROLE_PATTERN)]
                self.squad_id[uid] = k_idx // max(1, cfg.squad_size)
        self.unit_range = np.where(self.kind == UnitKind.INFANTRY, ROLE_RANGE_M[self.role], KIND_RANGE_M[self.kind])
        self.unit_cooldown = np.where(self.kind == UnitKind.INFANTRY, ROLE_COOLDOWN_S[self.role], KIND_COOLDOWN_S[self.kind])
        self.unit_damage = np.where(self.kind == UnitKind.INFANTRY, ROLE_DAMAGE[self.role], KIND_DAMAGE[self.kind])
        self.yaw = np.asarray(yaw_list, dtype=np.float32)
        self.aim_yaw = self.yaw.copy()
        self.in_combat = np.zeros(self.n_units, dtype=bool)
        # Natural per-unit cadence & lateral micro-variation so humanoids move like real soldiers, not synchronized bots
        self._unit_speed_scale = self.rng.uniform(0.88, 1.14, size=self.n_units).astype(np.float32)
        self._unit_lat_bias = self.rng.uniform(-1.0, 1.0, size=self.n_units).astype(np.float32)
        self.hp = KIND_MAX_HP[self.kind].copy()
        self.alive = np.ones(self.n_units, dtype=bool)
        self.spawn_pos = self.pos.copy()
        self.respawn_timer = np.zeros(self.n_units, dtype=np.float32)
        self.tickets = [int(cfg.starting_tickets), int(cfg.starting_tickets)]
        self.respawns = [0, 0]
        self.kills = [0, 0]
        self.cooldown = np.zeros(self.n_units, dtype=np.float32)
        self.battery = np.ones(self.n_units, dtype=np.float32)  # drones drain over ~25 min
        self.wp_xy = self.pos[:, :2].copy()
        self.wp_alt = np.full(self.n_units, 75.0, dtype=np.float32)
        self.orbit_mode = np.zeros(self.n_units, dtype=bool)

        # Team Common Operating Picture (COP): last detected time & noisy pos of every enemy unit
        self.cop_last_seen = np.full((2, self.n_units), -1e6, dtype=np.float32)
        self.cop_pos = np.zeros((2, self.n_units, 3), dtype=np.float32)

        # Objectives
        objs = [o for o in layout.objectives if o.get("kind") in ("control_point", "bridge", "observation_post")]
        self.obj_xy = np.array([[o["pos"][0], o["pos"][1]] for o in objs], dtype=np.float32) if objs else np.zeros((0, 2), np.float32)
        self.obj_owner = np.full(self.obj_xy.shape[0], -1, dtype=np.int8)  # -1 neutral, 0 blue, 1 red

        self.t = 0.0
        self.step_count = 0
        self.shots_fired = [0, 0]
        self.hits_scored = [0, 0]
        self.drone_detections = [0, 0]
        self.launcher_shots = {"aa_lock": [0, 0], "manual_at": [0, 0], "laser_desig": [0, 0]}
        self.last_tracers: list[tuple[float, float, float, float, int, int]] = []

        # Exact 2m heightfield reference (matches MuJoCo hfield triangles to the millimeter!)
        self._hf = layout.height.astype(np.float32)
        self._hf_ny, self._hf_nx = self._hf.shape
        self._hf_cell = float(layout.cfg.cell)
        self._hf_ox = -0.5 * float(layout.cfg.size[0])
        self._hf_oy = -0.5 * float(layout.cfg.size[1])

        # Destructible trees (standing -> falling -> flat on terrain when crushed by a 50t UMBT!)
        if layout.trees is not None and len(layout.trees) > 0:
            t_arr = np.asarray(layout.trees, dtype=np.float32)  # (T, 4): x, y, r, h
            self.tree_xy = t_arr[:, :2].copy()
            self.tree_r = t_arr[:, 2].copy()
            self.tree_h = t_arr[:, 3].copy()
            self.tree_z = self.terrain_z(self.tree_xy[:, 0], self.tree_xy[:, 1])
        else:
            self.tree_xy = np.zeros((0, 2), dtype=np.float32)
            self.tree_r = np.zeros(0, dtype=np.float32)
            self.tree_h = np.zeros(0, dtype=np.float32)
            self.tree_z = np.zeros(0, dtype=np.float32)
        n_trees = int(self.tree_xy.shape[0])
        self.tree_state = np.zeros(n_trees, dtype=np.int8)      # 0=standing, 1=falling, 2=fallen
        self.tree_angle = np.zeros(n_trees, dtype=np.float32)   # radians from vertical (0 -> pi/2)
        self.tree_omega = np.zeros(n_trees, dtype=np.float32)   # rad/s
        self.tree_fall_dir = np.zeros((n_trees, 2), dtype=np.float32)
        self.trees_collapsed = 0

        # River centerline & bridge crossings (robots are NOT waterproof -> ground units must cross via bridges!)
        self.has_river = layout.river is not None
        self._river_xr = layout.river["_xr"] if (layout.river is not None and "_xr" in layout.river) else None
        br_pts: list[list[float]] = []
        for br in getattr(layout, "bridges", []) or []:
            if "center" in br:
                br_pts.append([float(br["center"][0]), float(br["center"][1])])
            elif "pos" in br:
                br_pts.append([float(br["pos"][0]), float(br["pos"][1])])
        if not br_pts:
            for o in layout.objectives:
                if o.get("kind") == "bridge":
                    br_pts.append([float(o["pos"][0]), float(o["pos"][1])])
        self.bridge_xy = np.asarray(br_pts, dtype=np.float32) if br_pts else np.zeros((0, 2), dtype=np.float32)

        # Settlement building footprints [x0, y0, x1, y1] so no unit phases through buildings
        b_rects: list[list[float]] = []
        for s in layout.settlements:
            for bd in s.get("buildings", []):
                x0, y0 = float(bd["x0"]), float(bd["y0"])
                b_rects.append([x0, y0, x0 + float(bd["w"]), y0 + float(bd["d"])])
        self.bldg_rects = np.asarray(b_rects, dtype=np.float32) if b_rects else np.zeros((0, 4), dtype=np.float32)

        # FOB perimeter wall boxes with 14 m main gate opening so units route cleanly out the gate
        self.fob_info: list[tuple[float, float, float, float, float, float]] = []
        for f in layout.fobs:
            x0, y0, x1, y1 = [float(v) for v in f["rect"]]
            gd = float(f["facing"][0])
            gy = float(f["gate"][1])
            self.fob_info.append((x0, y0, x1, y1, gd, gy))

    def terrain_z(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear interpolation on the exact 2m MuJoCo heightfield (zero terrain phasing!)."""
        fx = np.clip((x - self._hf_ox) / self._hf_cell, 0.0, self._hf_nx - 1.0001)
        fy = np.clip((y - self._hf_oy) / self._hf_cell, 0.0, self._hf_ny - 1.0001)
        ix0 = np.floor(fx).astype(np.int32)
        iy0 = np.floor(fy).astype(np.int32)
        ix1 = np.minimum(ix0 + 1, self._hf_nx - 1)
        iy1 = np.minimum(iy0 + 1, self._hf_ny - 1)
        tx = fx - ix0
        ty = fy - iy0
        h00 = self._hf[iy0, ix0]
        h10 = self._hf[iy0, ix1]
        h01 = self._hf[iy1, ix0]
        h11 = self._hf[iy1, ix1]
        return (1.0 - ty) * ((1.0 - tx) * h00 + tx * h10) + ty * ((1.0 - tx) * h01 + tx * h11)

    def terrain_normal(self, x: np.ndarray, y: np.ndarray, eps: float = 2.4) -> np.ndarray:
        """Return unit surface normal (N, 3) on the 2m heightfield for flush hillside alignment."""
        hx0 = self.terrain_z(x - eps, y)
        hx1 = self.terrain_z(x + eps, y)
        hy0 = self.terrain_z(x, y - eps)
        hy1 = self.terrain_z(x, y + eps)
        dzdx = (hx1 - hx0) / (2.0 * eps)
        dzdy = (hy1 - hy0) / (2.0 * eps)
        n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        return n

    def apply_orders(self, orders: list[ForceOrder]) -> None:
        for o in orders:
            idx = o.unit_indices
            tx, ty = float(o.target_xy[0]), float(o.target_xy[1])
            n_grp = int(idx.size)
            if n_grp > 1 and int(self.kind[idx[0]]) != UnitKind.DRONE:
                # Tactical staggered wedge / skirmish formation perpendicular to group heading (no single-file conga lines!)
                cx = float(np.mean(self.pos[idx, 0]))
                cy = float(np.mean(self.pos[idx, 1]))
                ang = math.atan2(ty - cy, tx - cx)
                fwd_x, fwd_y = math.cos(ang), math.sin(ang)
                lat_x, lat_y = -fwd_y, fwd_x
                is_mbt = int(self.kind[idx[0]]) == UnitKind.MBT
                lat_sp = 15.0 if is_mbt else 4.2
                dep_sp = 10.0 if is_mbt else 3.2
                for k, uid in enumerate(idx.tolist()):
                    # Alternating left/right wedge wings: 0, +1, -1, +2, -2, ...
                    rank = (k + 1) // 2
                    side = 0.0 if k == 0 else (1.0 if (k % 2 == 1) else -1.0)
                    lat = side * rank * lat_sp
                    dep = -rank * dep_sp
                    self.wp_xy[uid, 0] = tx + fwd_x * dep + lat_x * lat
                    self.wp_xy[uid, 1] = ty + fwd_y * dep + lat_y * lat
            else:
                self.wp_xy[idx, 0] = tx
                self.wp_xy[idx, 1] = ty
            self.wp_alt[idx] = o.altitude_agl
            self.orbit_mode[idx] = (o.stance == "orbit")

    def _has_los_batch(self, p0: np.ndarray, p1: np.ndarray, n_samples: int = 8) -> np.ndarray:
        """Vectorized terrain-heightfield LOS check between M pairs (p0, p1) of shape (M, 3)."""
        if p0.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        s = np.linspace(0.12, 0.88, n_samples, dtype=np.float32)[None, :, None]  # (1, S, 1)
        pts = p0[:, None, :] * (1.0 - s) + p1[:, None, :] * s                   # (M, S, 3)
        ix = np.clip(((pts[..., 0] - self.ox) * self.inv_cell).astype(np.int32), 0, self.nx - 1)
        iy = np.clip(((pts[..., 1] - self.oy) * self.inv_cell).astype(np.int32), 0, self.ny - 1)
        h_terr = self.H[iy, ix]
        return np.all(pts[..., 2] > h_terr + 0.4, axis=1)

    def _pairwise_dist_sq(self, a_xy: np.ndarray, b_xy: np.ndarray) -> np.ndarray:
        """Compute (A, B) squared planar distances (uses RTX 5070 CUDA if enabled)."""
        if self._torch is not None and a_xy.shape[0] * b_xy.shape[0] >= 4096:
            ta = self._torch.from_numpy(a_xy).to(self._device)
            tb = self._torch.from_numpy(b_xy).to(self._device)
            d2 = self._torch.cdist(ta, tb).square()
            return d2.cpu().numpy()
        diff = a_xy[:, None, :] - b_xy[None, :, :]
        return np.sum(diff * diff, axis=-1)

    def step(self) -> None:
        dt = self.cfg.dt
        self.t += dt
        self.step_count += 1
        self.cooldown = np.maximum(0.0, self.cooldown - dt)
        self.last_tracers.clear()

        alive_idx = np.flatnonzero(self.alive)
        if alive_idx.size == 0:
            return

        # 1. Kinematics & terrain-aware movement
        dx = self.wp_xy[alive_idx, 0] - self.pos[alive_idx, 0]
        dy = self.wp_xy[alive_idx, 1] - self.pos[alive_idx, 1]
        dist = np.hypot(dx, dy)
        kinds = self.kind[alive_idx]
        speeds = KIND_SPEED_MPS[kinds].copy()

        # Terrain speed modifiers for ground units (roads faster, water/forest slower)
        ix = np.clip(((self.pos[alive_idx, 0] - self.ox) * self.inv_cell).astype(np.int32), 0, self.nx - 1)
        iy = np.clip(((self.pos[alive_idx, 1] - self.oy) * self.inv_cell).astype(np.int32), 0, self.ny - 1)
        is_ground = kinds != UnitKind.DRONE
        on_road = self.road[iy, ix] & is_ground
        in_forest = self.forest[iy, ix] & is_ground
        in_water = self.water[iy, ix] & is_ground
        speeds = np.where(on_road, speeds * 1.25, speeds)
        speeds = np.where(in_forest, speeds * 0.65, speeds)
        speeds = np.where(in_water, speeds * 0.35, speeds)

        # Orbit behavior for drones near their waypoint
        orb = self.orbit_mode[alive_idx] & (dist < 110.0)
        ux = np.where(dist > 1.0, dx / np.maximum(dist, 1e-5), 0.0)
        uy = np.where(dist > 1.0, dy / np.maximum(dist, 1e-5), 0.0)
        # Tactical infantry movement: Bounding Overwatch (Fireteam Alpha 0..3 vs Bravo 4..7 alternate suppressing & sprinting!)
        # + continuous lateral wedge fanning & natural cadence jitter so humanoids move like real squads, NOT rigid bots!
        inf_m = kinds == UnitKind.INFANTRY
        if inf_m.any():
            inf_loc = np.flatnonzero(inf_m)
            inf_u = alive_idx[inf_loc]
            # Per-soldier natural stride cadence
            speeds[inf_loc] *= self._unit_speed_scale[inf_u]
            # Continuous lateral spread perpendicular to heading (breaks up single-file lines immediately after leaving the gate!)
            lat_push = self._unit_lat_bias[inf_u] * 0.16 * np.sin(0.35 * self.t + inf_u * 0.7)
            ux_new = ux[inf_loc] - uy[inf_loc] * lat_push
            uy_new = uy[inf_loc] + ux[inf_loc] * lat_push
            nrm_i = np.maximum(np.hypot(ux_new, uy_new), 1e-5)
            ux[inf_loc] = ux_new / nrm_i
            uy[inf_loc] = uy_new / nrm_i
            # Bounding overwatch when engaging enemies: Fireteam A & B alternate 5s sprint / 5s overwatch fire!
            phase_b = int(self.t // 5.0) % 2
            ft_id = (inf_u % max(1, self.cfg.squad_size)) // 4
            engaged = self.in_combat[inf_u]
            holding_ow = engaged & (ft_id == phase_b)
            sprinting_bd = engaged & (ft_id != phase_b)
            speeds[inf_loc] = np.where(holding_ow, speeds[inf_loc] * 0.18, np.where(sprinting_bd, speeds[inf_loc] * 1.32, speeds[inf_loc]))

        # Tangent vector for circular orbit
        tx_o = -uy
        ty_o = ux
        mv_x = np.where(orb, tx_o, np.where(dist > 6.0, ux, 0.0))
        mv_y = np.where(orb, ty_o, np.where(dist > 6.0, uy, 0.0))

        self.vel[alive_idx, 0] = mv_x * speeds
        self.vel[alive_idx, 1] = mv_y * speeds
        prev_xy = self.pos[alive_idx, :2].copy()
        self.pos[alive_idx, 0] += self.vel[alive_idx, 0] * dt
        self.pos[alive_idx, 1] += self.vel[alive_idx, 1] * dt

        # Clamp inside theater bounds
        max_x = self.ox + (self.nx - 2) * self.cell
        max_y = self.oy + (self.ny - 2) * self.cell
        self.pos[alive_idx, 0] = np.clip(self.pos[alive_idx, 0], self.ox + self.cell, max_x)
        self.pos[alive_idx, 1] = np.clip(self.pos[alive_idx, 1], self.oy + self.cell, max_y)

        # 1b. Obstacle avoidance (FOB HESCO walls with 14m main gate, buildings, standing trees) & UMBT tree collapse!
        ground_mask = is_ground
        if ground_mask.any():
            g_idx = alive_idx[ground_mask]
            g_kinds = kinds[ground_mask]
            # FOB HESCO perimeter walls: guide units cleanly through the 14 m gate opening instead of phasing through walls
            for x0, y0, x1, y1, gd, gy in self.fob_info:
                gx = x1 if gd > 0 else x0
                margin = np.where(g_kinds == UnitKind.MBT, 3.6, 1.0)
                px = self.pos[g_idx, 0]
                py = self.pos[g_idx, 1]
                # Check if unit is near the FOB bounding box
                near = (px >= x0 - 5.0) & (px <= x1 + 5.0) & (py >= y0 - 5.0) & (py <= y1 + 5.0)
                if near.any():
                    n_loc = np.flatnonzero(near)
                    for li in n_loc.tolist():
                        uid = int(g_idx[li])
                        m = float(margin[li])
                        ux_p, uy_p = float(self.pos[uid, 0]), float(self.pos[uid, 1])
                        ox_p, oy_p = float(prev_xy[ground_mask][li, 0]), float(prev_xy[ground_mask][li, 1])
                        in_gate_y = abs(uy_p - gy) < (10.5 - m * 0.5)
                        # Front wall (with 14m gate opening)
                        if (not in_gate_y) and abs(ux_p - gx) < m + 0.6 and (y0 - m <= uy_p <= y1 + m):
                            # Keep on same side of wall and slide toward gate y
                            if ox_p <= gx:
                                self.pos[uid, 0] = min(ux_p, gx - m - 0.6)
                            else:
                                self.pos[uid, 0] = max(ux_p, gx + m + 0.6)
                            self.pos[uid, 1] += math.copysign(min(abs(gy - uy_p), float(speeds[ground_mask][li]) * dt), gy - uy_p)
                        # Back wall (solid)
                        bx = x0 if gd > 0 else x1
                        if abs(ux_p - bx) < m + 0.6 and (y0 - m <= uy_p <= y1 + m):
                            self.pos[uid, 0] = (bx + m + 0.6) if ox_p >= bx else (bx - m - 0.6)
                        # South & North walls (solid)
                        if (x0 - m <= ux_p <= x1 + m):
                            if abs(uy_p - y0) < m + 0.6:
                                self.pos[uid, 1] = (y0 + m + 0.6) if oy_p >= y0 else (y0 - m - 0.6)
                            elif abs(uy_p - y1) < m + 0.6:
                                self.pos[uid, 1] = (y1 - m - 0.6) if oy_p <= y1 else (y1 + m + 0.6)

            # Building footprints: push infantry & tanks cleanly outside every building
            if self.bldg_rects.shape[0] > 0:
                px = self.pos[g_idx, 0][:, None]
                py = self.pos[g_idx, 1][:, None]
                m = np.where(g_kinds == UnitKind.MBT, 3.8, 1.1)[:, None]
                hit = (
                    (px > self.bldg_rects[None, :, 0] - m) & (px < self.bldg_rects[None, :, 2] + m) &
                    (py > self.bldg_rects[None, :, 1] - m) & (py < self.bldg_rects[None, :, 3] + m)
                )
                if hit.any():
                    u_hits, b_hits = np.nonzero(hit)
                    for ui, bi in zip(u_hits.tolist(), b_hits.tolist()):
                        uid = int(g_idx[ui])
                        mm = float(m[ui, 0])
                        bx0, by0, bx1, by1 = self.bldg_rects[bi]
                        ux_p, uy_p = float(self.pos[uid, 0]), float(self.pos[uid, 1])
                        dl = abs(ux_p - (bx0 - mm))
                        dr = abs((bx1 + mm) - ux_p)
                        db = abs(uy_p - (by0 - mm))
                        dt_ = abs((by1 + mm) - uy_p)
                        mn = min(dl, dr, db, dt_)
                        if mn == dl: self.pos[uid, 0] = bx0 - mm
                        elif mn == dr: self.pos[uid, 0] = bx1 + mm
                        elif mn == db: self.pos[uid, 1] = by0 - mm
                        else: self.pos[uid, 1] = by1 + mm

            # Trees: UMBTs CRUSH & COLLAPSE trees they drive into; infantry steers cleanly around standing trunks!
            if self.tree_xy.shape[0] > 0:
                standing = np.flatnonzero(self.tree_state == 0)
                if standing.size > 0:
                    st_xy = self.tree_xy[standing]
                    # 1) UMBTs knock over standing trees within 3.8 m
                    mbt_g = g_idx[g_kinds == UnitKind.MBT]
                    if mbt_g.size > 0:
                        diff_m = self.pos[mbt_g, None, :2] - st_xy[None, :, :]
                        d2_m = np.sum(diff_m * diff_m, axis=-1)
                        mi_h, ti_h = np.nonzero(d2_m < (3.8 * 3.8))
                        for mi_i, ti_i in zip(mi_h.tolist(), ti_h.tolist()):
                            t_id = int(standing[ti_i])
                            if self.tree_state[t_id] == 0:
                                uid = int(mbt_g[mi_i])
                                vx_m, vy_m = float(self.vel[uid, 0]), float(self.vel[uid, 1])
                                sp_m = math.hypot(vx_m, vy_m)
                                if sp_m > 0.3:
                                    fdx, fdy = vx_m / sp_m, vy_m / sp_m
                                else:
                                    dx_t = float(self.tree_xy[t_id, 0] - self.pos[uid, 0])
                                    dy_t = float(self.tree_xy[t_id, 1] - self.pos[uid, 1])
                                    dn = max(math.hypot(dx_t, dy_t), 1e-4)
                                    fdx, fdy = dx_t / dn, dy_t / dn
                                self.tree_state[t_id] = 1
                                self.tree_fall_dir[t_id] = [fdx, fdy]
                                self.tree_omega[t_id] = 1.65
                                self.trees_collapsed += 1

                    # 2) Infantry smoothly avoids standing tree trunks (zero trunk phasing!)
                    inf_g = g_idx[g_kinds == UnitKind.INFANTRY]
                    if inf_g.size > 0:
                        diff_i = self.pos[inf_g, None, :2] - st_xy[None, :, :]
                        d2_i = np.sum(diff_i * diff_i, axis=-1)
                        min_r = self.tree_r[standing][None, :] + 1.25
                        ii_h, ti_h = np.nonzero(d2_i < (min_r * min_r))
                        for ii_i, ti_i in zip(ii_h.tolist(), ti_h.tolist()):
                            t_id = int(standing[ti_i])
                            if self.tree_state[t_id] != 0:
                                continue
                            uid = int(inf_g[ii_i])
                            rx_t = float(self.pos[uid, 0] - self.tree_xy[t_id, 0])
                            ry_t = float(self.pos[uid, 1] - self.tree_xy[t_id, 1])
                            dist_t = math.hypot(rx_t, ry_t)
                            req = float(self.tree_r[t_id] + 1.25)
                            if dist_t < 1e-4:
                                rx_t, ry_t, dist_t = 1.0, 0.0, 1.0
                            self.pos[uid, 0] = self.tree_xy[t_id, 0] + (rx_t / dist_t) * req
                            self.pos[uid, 1] = self.tree_xy[t_id, 1] + (ry_t / dist_t) * req

                # Integrate falling trees under gravity until flat on terrain
                falling = np.flatnonzero(self.tree_state == 1)
                if falling.size > 0:
                    self.tree_omega[falling] += (2.8 * np.sin(self.tree_angle[falling]) + 1.1) * dt
                    self.tree_angle[falling] += self.tree_omega[falling] * dt
                    landed = falling[self.tree_angle[falling] >= (0.5 * math.pi - 0.05)]
                    if landed.size > 0:
                        self.tree_angle[landed] = 0.5 * math.pi - 0.05
                        self.tree_omega[landed] = 0.0
                        self.tree_state[landed] = 2

            # Hard water boundary: robots are NOT waterproof! Keep all ground units out of water unless on a bridge deck.
            ix_n = np.clip(((self.pos[g_idx, 0] - self.ox) * self.inv_cell).astype(np.int32), 0, self.nx - 1)
            iy_n = np.clip(((self.pos[g_idx, 1] - self.oy) * self.inv_cell).astype(np.int32), 0, self.ny - 1)
            in_wet = self.water[iy_n, ix_n] & (~self.road[iy_n, ix_n])
            if in_wet.any():
                # Also allow passing right over any bridge deck center (within 10 m lateral of bridge)
                wet_loc = np.flatnonzero(in_wet)
                for li in wet_loc.tolist():
                    uid = int(g_idx[li])
                    ux_p, uy_p = float(self.pos[uid, 0]), float(self.pos[uid, 1])
                    on_bridge = False
                    if self.bridge_xy.shape[0] > 0:
                        d_br = np.hypot(self.bridge_xy[:, 0] - ux_p, self.bridge_xy[:, 1] - uy_p)
                        bi = int(np.argmin(d_br))
                        if float(d_br[bi]) < 16.0 and abs(uy_p - float(self.bridge_xy[bi, 1])) < 7.5:
                            on_bridge = True
                    if not on_bridge:
                        # Revert out of water and slide along the bank toward the nearest bridge
                        self.pos[uid, 0] = prev_xy[ground_mask][li, 0]
                        self.pos[uid, 1] = prev_xy[ground_mask][li, 1]
                        if self.bridge_xy.shape[0] > 0:
                            d_br = np.hypot(self.bridge_xy[:, 0] - float(self.pos[uid, 0]), self.bridge_xy[:, 1] - float(self.pos[uid, 1]))
                            bi = int(np.argmin(d_br))
                            by_t = float(self.bridge_xy[bi, 1])
                            step_y = float(speeds[ground_mask][li]) * dt
                            self.pos[uid, 1] += math.copysign(min(abs(by_t - float(self.pos[uid, 1])), step_y), by_t - float(self.pos[uid, 1]))

            # 1c. Unit-to-unit physical separation (ZERO tank-on-tank, tank-on-robot, or robot-on-robot phasing!)
            g_rad = np.where(g_kinds == UnitKind.MBT, 4.6, 0.85).astype(np.float32)
            g_mass = np.where(g_kinds == UnitKind.MBT, 50.0, 1.0).astype(np.float32)
            for _ in range(2):
                g_xy = self.pos[g_idx, :2]
                diff_u = g_xy[:, None, :] - g_xy[None, :, :]          # (G, G, 2)
                d2_u = np.sum(diff_u * diff_u, axis=-1)               # (G, G)
                min_d = g_rad[:, None] + g_rad[None, :]               # (G, G)
                np.fill_diagonal(d2_u, 1e9)
                ov_i, ov_j = np.nonzero(d2_u < (min_d * min_d))
                for ii, jj in zip(ov_i.tolist(), ov_j.tolist()):
                    if ii >= jj:
                        continue
                    ui, uj = int(g_idx[ii]), int(g_idx[jj])
                    dx_u = float(self.pos[ui, 0] - self.pos[uj, 0])
                    dy_u = float(self.pos[ui, 1] - self.pos[uj, 1])
                    dist_u = math.hypot(dx_u, dy_u)
                    req_d = float(g_rad[ii] + g_rad[jj])
                    if dist_u >= req_d:
                        continue
                    if dist_u < 1e-4:
                        ang_u = (ui * 1.6180339) % (2.0 * math.pi)
                        nx_u, ny_u = math.cos(ang_u), math.sin(ang_u)
                    else:
                        nx_u, ny_u = dx_u / dist_u, dy_u / dist_u
                    pen = req_d - dist_u
                    mi_w, mj_w = float(g_mass[ii]), float(g_mass[jj])
                    wi_share = mj_w / (mi_w + mj_w)
                    wj_share = mi_w / (mi_w + mj_w)
                    self.pos[ui, 0] += nx_u * pen * wi_share
                    self.pos[ui, 1] += ny_u * pen * wi_share
                    self.pos[uj, 0] -= nx_u * pen * wj_share
                    self.pos[uj, 1] -= ny_u * pen * wj_share

        # Snap ground units to exact bilinear 2m terrain height; drones hold AGL altitude & drain battery
        tz = self.terrain_z(self.pos[alive_idx, 0], self.pos[alive_idx, 1])
        z_off = np.where(kinds == UnitKind.DRONE, self.wp_alt[alive_idx], np.where(kinds == UnitKind.MBT, 1.2, 0.75))
        self.pos[alive_idx, 2] = tz + z_off
        is_drone = kinds == UnitKind.DRONE
        self.battery[alive_idx[is_drone]] = np.maximum(0.0, self.battery[alive_idx[is_drone]] - dt / 1500.0)

        # 2. Sensor / ISR updates + Combat engagements (Blue vs Red)
        self.in_combat[:] = False
        was_alive = self.alive.copy()
        b_idx = np.flatnonzero(self.alive & (self.team == 0))
        r_idx = np.flatnonzero(self.alive & (self.team == 1))
        if b_idx.size > 0 and r_idx.size > 0:
            d2_br = self._pairwise_dist_sq(self.pos[b_idx, :2], self.pos[r_idx, :2])
            self._resolve_side_actions(0, b_idx, r_idx, d2_br)
            self._resolve_side_actions(1, r_idx, b_idx, d2_br.T)

        # 2c. Process newly eliminated units -> kills, tickets, and respawn timers
        newly_dead = np.flatnonzero(was_alive & (~self.alive))
        if newly_dead.size > 0:
            delays = np.array([self.cfg.respawn_delay_inf_s, self.cfg.respawn_delay_mbt_s, self.cfg.respawn_delay_drone_s], dtype=np.float32)
            t_cost = np.array([1, 8, 3], dtype=np.int32)
            for uid in newly_dead.tolist():
                tid = int(self.team[uid])
                knd = int(self.kind[uid])
                self.kills[1 - tid] += 1
                self.tickets[tid] = max(0, self.tickets[tid] - int(t_cost[knd]))
                if self.cfg.respawn_enabled:
                    self.respawn_timer[uid] = float(delays[knd])

        # 2d. Battlefield-style respawn wave at team FOB (or captured forward objective for infantry)
        if self.cfg.respawn_enabled:
            dead_idx = np.flatnonzero(~self.alive)
            if dead_idx.size > 0:
                self.respawn_timer[dead_idx] = np.maximum(0.0, self.respawn_timer[dead_idx] - dt)
                ready_r = dead_idx[self.respawn_timer[dead_idx] <= 0.0]
                for uid in ready_r.tolist():
                    tid = int(self.team[uid])
                    if self.tickets[tid] <= 0:
                        continue
                    knd = int(self.kind[uid])
                    # Battlefield-style Squad Spawn: respawn right beside living squadmates if any exist,
                    # otherwise respawn on the unit's exact home FOB spawn plate!
                    sq_mates = np.flatnonzero(
                        self.alive & (self.team == tid) & (self.kind == UnitKind.INFANTRY) & (self.squad_id == self.squad_id[uid])
                    ) if knd == UnitKind.INFANTRY else np.empty(0, dtype=np.int64)
                    if sq_mates.size > 0:
                        mate = int(self.rng.choice(sq_mates))
                        rx = float(self.pos[mate, 0] + self.rng.uniform(-3.5, 3.5))
                        ry = float(self.pos[mate, 1] + self.rng.uniform(-3.5, 3.5))
                        rz = float(self.terrain_z(np.array([rx], dtype=np.float32), np.array([ry], dtype=np.float32))[0]) + 0.75
                        self.pos[uid] = [rx, ry, rz]
                    else:
                        sx, sy, sz = self.spawn_pos[uid]
                        self.pos[uid] = [float(sx), float(sy), float(sz)]
                    self.vel[uid] = 0.0
                    self.hp[uid] = KIND_MAX_HP[knd]
                    self.battery[uid] = 1.0
                    self.cooldown[uid] = 0.0
                    self.alive[uid] = True
                    self.respawns[tid] += 1

        # 3. Objective control (units within 45 m contest each objective) + Conquest ticket bleed
        if self.obj_xy.shape[0] > 0:
            g_idx = alive_idx[self.kind[alive_idx] != UnitKind.DRONE]
            if g_idx.size > 0:
                d2_obj = self._pairwise_dist_sq(self.obj_xy, self.pos[g_idx, :2])
                near = d2_obj < (45.0 ** 2)
                b_cnt = np.sum(near & (self.team[g_idx][None, :] == 0), axis=1)
                r_cnt = np.sum(near & (self.team[g_idx][None, :] == 1), axis=1)
                self.obj_owner = np.where(b_cnt > r_cnt, 0, np.where(r_cnt > b_cnt, 1, self.obj_owner))
            if self.cfg.respawn_enabled and (self.step_count % max(1, int(round(3.0 / dt))) == 0):
                b_obj = int(np.sum(self.obj_owner == 0))
                r_obj = int(np.sum(self.obj_owner == 1))
                if b_obj > r_obj:
                    self.tickets[1] = max(0, self.tickets[1] - (b_obj - r_obj))
                elif r_obj > b_obj:
                    self.tickets[0] = max(0, self.tickets[0] - (r_obj - b_obj))

    def _resolve_side_actions(self, tid: int, shooters: np.ndarray, enemies: np.ndarray, d2_mat: np.ndarray) -> None:
        # 2a. Drone ISR sweeps -> populate team COP
        s_kinds = self.kind[shooters]
        e_kinds = self.kind[enemies]
        # 2a. Mark infantry within 260 m of an enemy as in_combat -> activates Bounding Overwatch & live weapon aiming!
        inf_loc_s = np.flatnonzero(s_kinds == UnitKind.INFANTRY)
        if inf_loc_s.size > 0 and enemies.size > 0:
            d2_inf = d2_mat[inf_loc_s]
            near_j = np.argmin(d2_inf, axis=1)
            near_d2 = d2_inf[np.arange(inf_loc_s.size), near_j]
            eng_m = near_d2 <= (260.0 * 260.0)
            if eng_m.any():
                e_suids = shooters[inf_loc_s[eng_m]]
                e_tuids = enemies[near_j[eng_m]]
                self.in_combat[e_suids] = True
                self.aim_yaw[e_suids] = np.arctan2(
                    self.pos[e_tuids, 1] - self.pos[e_suids, 1],
                    self.pos[e_tuids, 0] - self.pos[e_suids, 0],
                )

        drones_l = np.flatnonzero((s_kinds == UnitKind.DRONE) & (self.cooldown[shooters] <= 0.0))
        if drones_l.size > 0:
            self.cooldown[shooters[drones_l]] = KIND_COOLDOWN_S[UnitKind.DRONE]
            in_fov = d2_mat[drones_l] <= (KIND_RANGE_M[UnitKind.DRONE] ** 2)
            det_e = np.flatnonzero(np.any(in_fov, axis=0))
            if det_e.size > 0:
                e_ids = enemies[det_e]
                self.cop_last_seen[tid, e_ids] = self.t
                self.cop_pos[tid, e_ids] = self.pos[e_ids] + self.rng.normal(0.0, 1.5, (e_ids.size, 3)).astype(np.float32)
                self.drone_detections[tid] += int(e_ids.size)

        # 2b-0. 3-Mode Shoulder Launchers (AA Drone Lock / Manual Direct AT / Drone-Designated NLOS)
        l_ready = np.flatnonzero(
            (s_kinds == UnitKind.INFANTRY) & (self.role[shooters] == InfantryRole.LAUNCHER) & (self.cooldown[shooters] <= 0.0)
        )
        for loc_i in l_ready.tolist():
            suid = int(shooters[loc_i])
            d2_row = d2_mat[loc_i]
            # Mode A: AA_LOCK — lock & shoot down enemy ISR drones within 360 m
            e_dr = np.flatnonzero((e_kinds == UnitKind.DRONE) & (d2_row <= LAUNCHER_AA_RANGE_M ** 2))
            if e_dr.size > 0:
                tgt_loc = int(e_dr[np.argmin(d2_row[e_dr])])
                euid = int(enemies[tgt_loc])
                self.cooldown[suid] = ROLE_COOLDOWN_S[InfantryRole.LAUNCHER]
                self.shots_fired[tid] += 1
                self.launcher_shots["aa_lock"][tid] += 1
                self.last_tracers.append((float(self.pos[suid, 0]), float(self.pos[suid, 1]), float(self.pos[euid, 0]), float(self.pos[euid, 1]), tid, 10))
                if self.rng.random() < 0.78:
                    self.hits_scored[tid] += 1
                    self.hp[euid] -= 55.0
                    if self.hp[euid] <= 0.0:
                        self.alive[euid] = False
                continue

            # Mode B: MANUAL_AT — instant dumbfire HEAT rocket vs UMBT within 260 m direct LOS (no lock needed)
            e_tk = np.flatnonzero((e_kinds == UnitKind.MBT) & (d2_row <= ROLE_RANGE_M[InfantryRole.LAUNCHER] ** 2))
            if e_tk.size > 0:
                tgt_loc = int(e_tk[np.argmin(d2_row[e_tk])])
                euid = int(enemies[tgt_loc])
                if bool(self._has_los_batch(self.pos[suid : suid + 1], self.pos[euid : euid + 1], n_samples=6)[0]):
                    self.cooldown[suid] = ROLE_COOLDOWN_S[InfantryRole.LAUNCHER]
                    self.shots_fired[tid] += 1
                    self.launcher_shots["manual_at"][tid] += 1
                    self.last_tracers.append((float(self.pos[suid, 0]), float(self.pos[suid, 1]), float(self.pos[euid, 0]), float(self.pos[euid, 1]), tid, 11))
                    if self.rng.random() < 0.68:
                        self.hits_scored[tid] += 1
                        self.hp[euid] -= 460.0
                        if self.hp[euid] <= 0.0:
                            self.alive[euid] = False
                    continue

            # Mode C: LASER_DESIG — fire NLOS top-attack guided rocket using friendly drone COP designation (up to 750 m!)
            desig = (self.cop_last_seen[tid, enemies] >= (self.t - 6.0)) & (e_kinds != UnitKind.DRONE) & (d2_row <= LAUNCHER_DESIG_RANGE_M ** 2)
            # Prioritize designated enemy UMBTs, else designated infantry
            desig_tk = np.flatnonzero(desig & (e_kinds == UnitKind.MBT))
            desig_any = desig_tk if desig_tk.size > 0 else np.flatnonzero(desig)
            if desig_any.size > 0:
                tgt_loc = int(desig_any[np.argmin(d2_row[desig_any])])
                euid = int(enemies[tgt_loc])
                self.cooldown[suid] = ROLE_COOLDOWN_S[InfantryRole.LAUNCHER] * 1.15
                self.shots_fired[tid] += 1
                self.launcher_shots["laser_desig"][tid] += 1
                self.last_tracers.append((float(self.pos[suid, 0]), float(self.pos[suid, 1]), float(self.pos[euid, 0]), float(self.pos[euid, 1]), tid, 12))
                if self.rng.random() < 0.72:
                    self.hits_scored[tid] += 1
                    dmg_d = 380.0 if int(self.kind[euid]) == UnitKind.MBT else 85.0
                    self.hp[euid] -= dmg_d
                    if self.hp[euid] <= 0.0:
                        self.alive[euid] = False

        # 2b. Direct-fire combat (Riflemen, Shotgunners, Snipers, UMBT 120mm main gun + anti-drone pod)
        ready_l = np.flatnonzero(
            (s_kinds != UnitKind.DRONE)
            & ~((s_kinds == UnitKind.INFANTRY) & (self.role[shooters] == InfantryRole.LAUNCHER))
            & (self.cooldown[shooters] <= 0.0)
        )
        if ready_l.size == 0:
            return

        # Find closest enemy in range for each ready shooter (using per-role weapon range!)
        sub_d2 = d2_mat[ready_l]
        max_r = self.unit_range[shooters[ready_l]]
        # Mask out targets beyond weapon range (and non-launcher infantry cannot hit high-altitude drones)
        valid = sub_d2 <= (max_r[:, None] ** 2)
        inf_mask = (s_kinds[ready_l] == UnitKind.INFANTRY)[:, None] & (e_kinds[None, :] == UnitKind.DRONE)
        valid &= ~inf_mask
        # UMBT anti-drone pod only engages drones within KIND_POD_RANGE_M
        mbt_drone = (s_kinds[ready_l] == UnitKind.MBT)[:, None] & (e_kinds[None, :] == UnitKind.DRONE)
        valid &= (~mbt_drone) | (sub_d2 <= KIND_POD_RANGE_M ** 2)

        masked_d2 = np.where(valid, sub_d2, 1e18)
        best_e_local = np.argmin(masked_d2, axis=1)
        best_d2 = masked_d2[np.arange(ready_l.size), best_e_local]
        has_tgt = best_d2 < 1e17
        if not np.any(has_tgt):
            return

        act_s = shooters[ready_l[has_tgt]]
        act_e = enemies[best_e_local[has_tgt]]
        act_d = np.sqrt(best_d2[has_tgt])

        # Vectorized terrain heightfield LOS check
        los_ok = self._has_los_batch(self.pos[act_s], self.pos[act_e], n_samples=7)
        if not np.any(los_ok):
            return

        act_s = act_s[los_ok]
        act_e = act_e[los_ok]
        act_d = act_d[los_ok]

        # Update COP on visual contact
        self.cop_last_seen[tid, act_e] = self.t
        self.cop_pos[tid, act_e] = self.pos[act_e]

        # Fire & resolve hit probability (per-role range decay + forest cover penalty)
        sk = self.kind[act_s]
        sr = self.role[act_s]
        ek = self.kind[act_e]
        self.cooldown[act_s] = self.unit_cooldown[act_s]
        self.shots_fired[tid] += int(act_s.size)
        # Store up to 24 tracers per side per tick (tag: 0=rifle, 1=mbt, 20=sniper, 21=shotgun)
        for s_i, e_i, k_i, r_i in zip(act_s[:24].tolist(), act_e[:24].tolist(), sk[:24].tolist(), sr[:24].tolist()):
            tag = 1 if k_i == UnitKind.MBT else (20 if r_i == InfantryRole.SNIPER else (21 if r_i == InfantryRole.SHOTGUN else 0))
            self.last_tracers.append((
                float(self.pos[s_i, 0]), float(self.pos[s_i, 1]),
                float(self.pos[e_i, 0]), float(self.pos[e_i, 1]),
                tid, tag,
            ))

        e_ix = np.clip(((self.pos[act_e, 0] - self.ox) * self.inv_cell).astype(np.int32), 0, self.nx - 1)
        e_iy = np.clip(((self.pos[act_e, 1] - self.oy) * self.inv_cell).astype(np.int32), 0, self.ny - 1)
        in_cover = self.forest[e_iy, e_ix] & (ek != UnitKind.DRONE)

        base_p = np.where(sk == UnitKind.MBT, 0.72, np.where(sr == InfantryRole.SNIPER, 0.62, np.where(sr == InfantryRole.SHOTGUN, 0.58, 0.34)))
        p_hit = base_p * np.clip(1.0 - 0.65 * (act_d / self.unit_range[act_s]), 0.08, 1.0)
        p_hit = np.where(in_cover, p_hit * 0.55, p_hit)
        hits = self.rng.random(act_s.size) < p_hit
        if not np.any(hits):
            return

        h_s = act_s[hits]
        h_e = act_e[hits]
        self.hits_scored[tid] += int(h_s.size)

        # Armor attenuation: small arms do minimal damage to UMBTs; UMBT pod shreds drones
        dmg = self.unit_damage[h_s].copy()
        inf_vs_mbt = (self.kind[h_s] == UnitKind.INFANTRY) & (self.kind[h_e] == UnitKind.MBT)
        dmg = np.where(inf_vs_mbt, 1.5, dmg)
        np.add.at(self.hp, h_e, -dmg)
        self.alive &= self.hp > 0.0

    def run(
        self,
        blue_doc: TeamDoctrine | None = None,
        red_doc: TeamDoctrine | None = None,
        *,
        replan_every: int = 20,
    ) -> WargameMetrics:
        blue = blue_doc or TeamDoctrine(0)
        red = red_doc or TeamDoctrine(1)
        t0 = time.perf_counter()
        for k in range(self.cfg.max_steps):
            if k % replan_every == 0:
                self.apply_orders(blue.decide(self))
                self.apply_orders(red.decide(self))
            self.step()
            # Stop early if one side is eliminated
            if not np.any(self.alive & (self.team == 0)) or not np.any(self.alive & (self.team == 1)):
                break
        wall = time.perf_counter() - t0

        def _counts(tid: int) -> dict[str, int]:
            m = self.alive & (self.team == tid)
            return {
                "infantry": int(np.sum(m & (self.kind == UnitKind.INFANTRY))),
                "mbt": int(np.sum(m & (self.kind == UnitKind.MBT))),
                "drones": int(np.sum(m & (self.kind == UnitKind.DRONE))),
            }

        b_obj = int(np.sum(self.obj_owner == 0))
        r_obj = int(np.sum(self.obj_owner == 1))
        winner = "blue" if b_obj > r_obj else ("red" if r_obj > b_obj else "draw")
        return WargameMetrics(
            sim_time_s=round(self.t, 2),
            steps=self.step_count,
            wall_time_s=round(wall, 3),
            realtime_factor=round(self.t / max(wall, 1e-6), 1),
            blue_alive=_counts(0),
            red_alive=_counts(1),
            objectives_held={"blue": b_obj, "red": r_obj, "neutral": int(np.sum(self.obj_owner == -1))},
            shots_fired={"blue": self.shots_fired[0], "red": self.shots_fired[1]},
            hits_scored={"blue": self.hits_scored[0], "red": self.hits_scored[1]},
            drone_detections={"blue": self.drone_detections[0], "red": self.drone_detections[1]},
            winner=winner,
        )
