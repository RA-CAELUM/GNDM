#!/usr/bin/env python3
"""Calibrated 5 Hz Tactical Combat Environment for Robota-PD + PFSP Self-Play.

Parses exact cover geometry directly from `sim/mjcf/scenes/g1_duel_arena.xml` (24m x 14m)
and calibrates movement speeds, crouch occlusion, and Magnum ballistics to G1+'s measured
500 Hz MuJoCo physics:
  - SPRINT_FWD: 1.25 m/s | WALK_FWD: 0.48 m/s | CROUCH_WALK: 0.42 m/s | EVADE_ZIGZAG: 0.78 m/s
  - Halo 2 Master Chief Vitality: 70 Shield (recharges after 3.5s) / 45 HP, 26 dmg Magnum body / 40 head
  - Partial observability (fog of war): student sees opponent ONLY when LOS is clear; remembers
    last-seen position/bearing & age when occluded.
  - Privileged state returned alongside student obs for Robota-PD privileged-advantage distillation!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_duel_arena.xml"

TACTICAL_ACTIONS = [
    "HOLD_FIRE",             # 0: IDLE_READY / precision fire
    "PEEK_LEFT_FIRE",        # 1: PEEK_LEFT around tall cover + fire
    "PEEK_RIGHT_FIRE",       # 2: PEEK_RIGHT around tall cover + fire
    "CROUCH_COVER_FIRE",     # 3: CROUCH_AIM over waist Jersey barrier + fire
    "SPRINT_NORTH_GALLERY",  # 4: SPRINT_FWD flank to North shooting gallery
    "SPRINT_SOUTH_GALLERY",  # 5: SPRINT_FWD flank to South shooting gallery
    "SPRINT_PUSH_FLANK",     # 6: SPRINT_FWD aggressive flank push toward opponent
    "SPRINT_RETREAT_COVER",  # 7: SPRINT_FWD break LOS to safest occluded cover
    "EVADE_LEFT",            # 8: EVADE_ZIGZAG lateral left
    "EVADE_RIGHT",           # 9: EVADE_ZIGZAG lateral right
    "CROUCH_ADVANCE",        # 10: CROUCH_WALK low-profile advance
    "TUCK_FLANK_PUSH",       # 11: TUCK_MOVE tight-corner advance
]
N_TACTICAL_ACTIONS = len(TACTICAL_ACTIONS)
OBS_DIM = 40
PRIV_DIM = 52


@dataclass
class CoverBox:
    name: str
    cx: float
    cy: float
    hx: float
    hy: float
    h: float  # full height (2 * hz)


def load_arena_boxes(xml_path: Path = ARENA_XML) -> list[CoverBox]:
    """Parse all static collidable cover boxes from `g1_duel_arena.xml`."""
    root = ET.parse(xml_path).getroot()
    boxes: list[CoverBox] = []
    for g in root.find("worldbody").findall("geom"):
        if g.attrib.get("type") != "box" or g.attrib.get("contype") == "0":
            continue
        name = g.attrib.get("name", "")
        if name.startswith("arena_wall_"):
            continue
        pos = [float(x) for x in g.attrib["pos"].split()]
        sz = [float(x) for x in g.attrib["size"].split()]
        boxes.append(CoverBox(name=name, cx=pos[0], cy=pos[1], hx=sz[0], hy=sz[1], h=2.0 * sz[2]))
    return boxes


def _segment_intersects_box_2d(p0: np.ndarray, p1: np.ndarray, b: CoverBox, pad: float = 0.0) -> bool:
    """Fast 2D slab ray-box intersection for LOS & cover occlusion checks."""
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for axis, (c, h) in enumerate(((b.cx, b.hx + pad), (b.cy, b.hy + pad))):
        lo, hi = c - h, c + h
        if abs(d[axis]) < 1e-8:
            if p0[axis] < lo or p0[axis] > hi:
                return False
        else:
            t1 = (lo - p0[axis]) / d[axis]
            t2 = (hi - p0[axis]) / d[axis]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def has_los_2d(p0: np.ndarray, p1: np.ndarray, boxes: list[CoverBox], min_h: float = 1.05) -> bool:
    """Check if line-of-sight at height `min_h` is unobstructed by arena cover."""
    for b in boxes:
        if b.h >= min_h and _segment_intersects_box_2d(p0, p1, b):
            return False
    return True


def raycast_cover_dist(p0: np.ndarray, angle: float, boxes: list[CoverBox], max_d: float = 6.0) -> tuple[float, float]:
    """Cast 2D ray from `p0` along `angle`; return (dist_norm, hit_height_norm)."""
    dx, dy = math.cos(angle), math.sin(angle)
    best_t = max_d
    hit_h = 0.0
    # Arena bounds [-11.8, 11.8] x [-6.8, 6.8]
    for wall_x in (-11.8, 11.8):
        if abs(dx) > 1e-6:
            t = (wall_x - p0[0]) / dx
            if 0.0 < t < best_t:
                best_t, hit_h = t, 2.5
    for wall_y in (-6.8, 6.8):
        if abs(dy) > 1e-6:
            t = (wall_y - p0[1]) / dy
            if 0.0 < t < best_t:
                best_t, hit_h = t, 2.5
    p1 = p0 + np.array([dx, dy]) * max_d
    for b in boxes:
        d = p1 - p0
        tmin, tmax = 0.0, 1.0
        hit = True
        for axis, (c, h) in enumerate(((b.cx, b.hx), (b.cy, b.hy))):
            lo, hi = c - h, c + h
            if abs(d[axis]) < 1e-8:
                if p0[axis] < lo or p0[axis] > hi:
                    hit = False
                    break
            else:
                t1 = (lo - p0[axis]) / d[axis]
                t2 = (hi - p0[axis]) / d[axis]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    hit = False
                    break
        if hit and 0.0 < tmin * max_d < best_t:
            best_t = tmin * max_d
            hit_h = b.h
    return best_t / max_d, min(1.0, hit_h / 2.0)


@dataclass
class AgentState:
    pos: np.ndarray
    vel: np.ndarray
    yaw: float
    shield: float = 70.0
    hp: float = 45.0
    no_dmg_t: float = 5.0
    fire_cd: float = 0.0
    last_action: int = 0
    crouched: bool = False
    last_seen_opp: np.ndarray = None  # type: ignore
    last_seen_age: float = 10.0
    under_fire_t: float = 0.0
    incoming_dir: np.ndarray = None  # type: ignore
    shots_fired: int = 0
    hits_landed: int = 0


# Fixed tactical waypoints in `g1_duel_arena.xml` (24m x 14m)
COVER_ANCHORS = np.array([
    [-7.4,  2.0], [-7.4, -2.0], [-8.0,  0.0],  # West bunkers
    [ 7.4, -2.0], [ 7.4,  2.0], [ 8.0,  0.0],  # East bunkers
    [ 0.0,  5.2], [-3.4,  4.8], [ 3.4,  4.8],  # North gallery
    [ 0.0, -5.2], [-3.4, -4.8], [ 3.4, -4.8],  # South gallery
], dtype=np.float64)


class TacticalDuelEnv:
    """Fast 5 Hz 1v1 G1+ Tactical Duel Simulator (dt = 0.20 s, max 120 steps = 24 s)."""

    def __init__(self, xml_path: Path = ARENA_XML, seed: int = 0) -> None:
        self.boxes = load_arena_boxes(xml_path)
        self.rng = np.random.default_rng(seed)
        self.dt = 0.20
        self.max_steps = 120
        self.step_count = 0
        self.agents: list[AgentState] = []

    def reset(self, asymmetric: bool = True) -> tuple[list[np.ndarray], list[np.ndarray]]:
        self.step_count = 0
        if asymmetric:
            # Randomize spawn pockets to structurally prevent mirror stalemates!
            b_spawns = [(-7.8, 2.0), (-7.8, -2.0), (-8.2, 0.3), (-5.0, 4.6), (-5.0, -4.6)]
            r_spawns = [(7.8, -2.0), (7.8, 2.0), (8.2, -0.3), (5.0, -4.6), (5.0, 4.6)]
            bp = np.array(b_spawns[int(self.rng.integers(len(b_spawns)))], dtype=np.float64) + self.rng.uniform(-0.4, 0.4, 2)
            rp = np.array(r_spawns[int(self.rng.integers(len(r_spawns)))], dtype=np.float64) + self.rng.uniform(-0.4, 0.4, 2)
        else:
            bp = np.array([-7.4, 2.0], dtype=np.float64)
            rp = np.array([7.4, -2.0], dtype=np.float64)

        b_yaw = math.atan2(rp[1] - bp[1], rp[0] - bp[0])
        r_yaw = math.atan2(bp[1] - rp[1], bp[0] - rp[0])
        self.agents = [
            AgentState(pos=bp, vel=np.zeros(2), yaw=b_yaw, last_seen_opp=rp.copy(), last_seen_age=0.0, incoming_dir=np.zeros(2)),
            AgentState(pos=rp, vel=np.zeros(2), yaw=r_yaw, last_seen_opp=bp.copy(), last_seen_age=0.0, incoming_dir=np.zeros(2)),
        ]
        return self._get_obs_pair()

    def _move_with_collision(self, pos: np.ndarray, disp: np.ndarray) -> np.ndarray:
        new_p = pos + disp
        new_p[0] = float(np.clip(new_p[0], -11.3, 11.3))
        new_p[1] = float(np.clip(new_p[1], -6.3, 6.3))
        rad = 0.48
        for b in self.boxes:
            if abs(new_p[0] - b.cx) < (b.hx + rad) and abs(new_p[1] - b.cy) < (b.hy + rad):
                # Slide tangentially along the nearest face
                ox = (b.hx + rad) - abs(new_p[0] - b.cx)
                oy = (b.hy + rad) - abs(new_p[1] - b.cy)
                if ox < oy:
                    new_p[0] = b.cx + math.copysign(b.hx + rad, new_p[0] - b.cx)
                else:
                    new_p[1] = b.cy + math.copysign(b.hy + rad, new_p[1] - b.cy)
        return new_p

    def _safest_cover_point(self, me_pos: np.ndarray, threat_pos: np.ndarray) -> np.ndarray:
        best_p = COVER_ANCHORS[0]
        best_score = -1e9
        for anc in COVER_ANCHORS:
            occluded = 1.0 if not has_los_2d(anc, threat_pos, self.boxes, min_h=1.05) else 0.0
            d_me = float(np.linalg.norm(anc - me_pos))
            score = 3.0 * occluded - 0.35 * d_me
            if score > best_score:
                best_score = score
                best_p = anc
        return best_p

    def _get_obs_pair(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        obs_list, priv_list = [], []
        for i in range(2):
            me = self.agents[i]
            opp = self.agents[1 - i]
            los = has_los_2d(me.pos, opp.pos, self.boxes, min_h=0.95 if not me.crouched else 0.80)
            if los:
                me.last_seen_opp = opp.pos.copy()
                me.last_seen_age = 0.0

            c, s = math.cos(me.yaw), math.sin(me.yaw)
            d_est = me.last_seen_opp - me.pos
            dist_est = max(float(np.linalg.norm(d_est)), 1e-4)
            dx_e = (c * d_est[0] + s * d_est[1]) / dist_est
            dy_e = (-s * d_est[0] + c * d_est[1]) / dist_est
            vx_e = (c * me.vel[0] + s * me.vel[1]) / 1.5
            vy_e = (-s * me.vel[0] + c * me.vel[1]) / 1.5
            in_kz = 1.0 if (abs(me.pos[0]) < 4.5 and abs(me.pos[1]) < 3.2) else 0.0

            # 8-sector ego cover raycast (distance + height = 16 dims, matching CoverInferenceNet BEV!)
            rays = []
            for k in range(8):
                rd, rh = raycast_cover_dist(me.pos, me.yaw + k * (math.pi / 4.0), self.boxes, max_d=6.0)
                rays.extend([rd, rh])

            # One-hot-like compact action history + vitality + threat
            obs = np.array([
                me.pos[0] / 12.0, me.pos[1] / 7.0, math.cos(me.yaw), math.sin(me.yaw),
                vx_e, vy_e, me.shield / 70.0, me.hp / 45.0,
                1.0 if me.crouched else 0.0, min(1.0, me.no_dmg_t / 4.0),
                1.0 if los else 0.0, min(1.0, dist_est / 20.0), dx_e, dy_e,
                min(1.0, me.last_seen_age / 6.0),
                1.0 if me.under_fire_t > 0.0 else 0.0,
                c * me.incoming_dir[0] + s * me.incoming_dir[1],
                -s * me.incoming_dir[0] + c * me.incoming_dir[1],
                in_kz, me.last_action / float(N_TACTICAL_ACTIONS),
                self.step_count / float(self.max_steps),
                1.0 if (me.pos[1] > 3.2) else (-1.0 if me.pos[1] < -3.2 else 0.0),
                min(1.0, me.fire_cd / 0.4),
                1.0 if has_los_2d(me.pos, me.last_seen_opp, self.boxes, min_h=1.5) else 0.0,
                *rays,
            ], dtype=np.float32)  # 24 + 16 = 40 dims

            # Privileged state appends TRUE opponent pose, vel, shield, hp, crouch, action, flank angle!
            d_true = opp.pos - me.pos
            dt_n = max(float(np.linalg.norm(d_true)), 1e-4)
            opp_fwd = np.array([math.cos(opp.yaw), math.sin(opp.yaw)])
            flank_cos = float(np.dot(opp_fwd, -d_true / dt_n))  # -1 = shooting opp in back, +1 = head-on!
            priv = np.concatenate([
                obs,
                np.array([
                    opp.pos[0] / 12.0, opp.pos[1] / 7.0,
                    opp.vel[0] / 1.5, opp.vel[1] / 1.5,
                    math.cos(opp.yaw), math.sin(opp.yaw),
                    opp.shield / 70.0, opp.hp / 45.0,
                    1.0 if opp.crouched else 0.0,
                    opp.last_action / float(N_TACTICAL_ACTIONS),
                    flank_cos,
                    min(1.0, dt_n / 20.0),
                ], dtype=np.float32),
            ])  # 40 + 12 = 52 dims
            obs_list.append(obs)
            priv_list.append(priv)
        return obs_list, priv_list

    def step(self, actions: list[int]) -> tuple[list[np.ndarray], list[np.ndarray], list[float], bool, dict]:
        self.step_count += 1
        rewards = [0.0, 0.0]

        for i in range(2):
            me = self.agents[i]
            opp = self.agents[1 - i]
            act = int(actions[i])
            me.last_action = act
            me.no_dmg_t += self.dt
            me.last_seen_age += self.dt
            me.fire_cd = max(0.0, me.fire_cd - self.dt)
            me.under_fire_t = max(0.0, me.under_fire_t - self.dt)
            if me.no_dmg_t >= 3.5 and me.shield < 70.0:
                me.shield = min(70.0, me.shield + 28.0 * self.dt)

            to_opp = me.last_seen_opp - me.pos
            d_est = max(float(np.linalg.norm(to_opp)), 1e-4)
            dir_opp = to_opp / d_est
            perp_left = np.array([-dir_opp[1], dir_opp[0]])

            move_dir = np.zeros(2)
            speed = 0.0
            me.crouched = False
            can_fire = False
            acc_mult = 1.0

            if act == 0:  # HOLD_FIRE
                can_fire = True; acc_mult = 1.25
            elif act == 1:  # PEEK_LEFT_FIRE
                move_dir = perp_left; speed = 0.45; can_fire = True; acc_mult = 1.05
            elif act == 2:  # PEEK_RIGHT_FIRE
                move_dir = -perp_left; speed = 0.45; can_fire = True; acc_mult = 1.05
            elif act == 3:  # CROUCH_COVER_FIRE
                me.crouched = True; can_fire = True; acc_mult = 1.20
            elif act == 4:  # SPRINT_NORTH_GALLERY
                tgt = np.array([np.clip(me.pos[0] * 0.5, -3.0, 3.0), 5.2])
                dv = tgt - me.pos
                move_dir = dv / max(float(np.linalg.norm(dv)), 1e-4); speed = 1.25
            elif act == 5:  # SPRINT_SOUTH_GALLERY
                tgt = np.array([np.clip(me.pos[0] * 0.5, -3.0, 3.0), -5.2])
                dv = tgt - me.pos
                move_dir = dv / max(float(np.linalg.norm(dv)), 1e-4); speed = 1.25
            elif act == 6:  # SPRINT_PUSH_FLANK
                move_dir = (0.75 * dir_opp + 0.65 * (perp_left if me.pos[1] >= 0 else -perp_left))
                move_dir /= max(float(np.linalg.norm(move_dir)), 1e-4); speed = 1.25
            elif act == 7:  # SPRINT_RETREAT_COVER
                cov_p = self._safest_cover_point(me.pos, me.last_seen_opp)
                dv = cov_p - me.pos
                move_dir = dv / max(float(np.linalg.norm(dv)), 1e-4); speed = 1.25
            elif act == 8:  # EVADE_LEFT
                move_dir = perp_left; speed = 0.78
            elif act == 9:  # EVADE_RIGHT
                move_dir = -perp_left; speed = 0.78
            elif act == 10:  # CROUCH_ADVANCE
                me.crouched = True; move_dir = dir_opp; speed = 0.42; can_fire = True; acc_mult = 0.80
            elif act == 11:  # TUCK_FLANK_PUSH
                move_dir = (0.85 * dir_opp - 0.52 * (perp_left if me.pos[1] >= 0 else -perp_left))
                move_dir /= max(float(np.linalg.norm(move_dir)), 1e-4); speed = 0.55; can_fire = True; acc_mult = 0.85

            old_p = me.pos.copy()
            me.pos = self._move_with_collision(me.pos, move_dir * speed * self.dt)
            me.vel = (me.pos - old_p) / self.dt

            # Turn yaw smoothly toward movement (if sprinting) or opponent (if engaging)
            des_yaw = math.atan2(move_dir[1], move_dir[0]) if speed > 0.9 else math.atan2(dir_opp[1], dir_opp[0])
            ey = math.atan2(math.sin(des_yaw - me.yaw), math.cos(des_yaw - me.yaw))
            me.yaw += float(np.clip(ey, -0.45, 0.45))

            # Slight anti-camping / killzone-exposure shaping
            if abs(me.pos[0]) < 4.5 and abs(me.pos[1]) < 3.2 and me.under_fire_t > 0.0:
                rewards[i] -= 0.008

            # Magnum Firing & Ballistic Hit Resolution (calibrated to G1+ real 15m spread & cover!)
            if can_fire and me.fire_cd <= 0.0:
                true_d = opp.pos - me.pos
                dist = max(float(np.linalg.norm(true_d)), 1e-4)
                # Waist-high cover protects crouched targets partially; tall cover blocks completely
                clear_tall = has_los_2d(me.pos, opp.pos, self.boxes, min_h=1.10)
                clear_waist = has_los_2d(me.pos, opp.pos, self.boxes, min_h=0.75)
                if clear_tall and dist <= 19.0:
                    me.fire_cd = 0.25
                    me.shots_fired += 1
                    opp.under_fire_t = 0.8
                    opp.incoming_dir = -true_d / dist

                    # Hit probability calibrated to real G1+ 2H Magnum angular spread (~2.0 deg)
                    base_p = acc_mult * math.exp(-dist / 16.0) * 0.52
                    if opp.crouched and not clear_waist:
                        base_p *= 0.35  # Jersey barrier protects crouched opponent!
                    if opp.last_action in (8, 9):
                        base_p *= 0.45  # EVADE_ZIGZAG juke!
                    elif opp.last_action in (4, 5, 6, 7):
                        base_p *= 0.65  # Sprinting target harder to hit!

                    # Flanking bonus: shooting opponent from side/rear!
                    opp_fwd = np.array([math.cos(opp.yaw), math.sin(opp.yaw)])
                    flank_cos = float(np.dot(opp_fwd, -true_d / dist))
                    if flank_cos < 0.25:
                        base_p *= 1.25
                        rewards[i] += 0.03  # Reward genuine flanking angles!

                    if self.rng.random() < min(0.92, base_p):
                        me.hits_landed += 1
                        dmg = 26.0
                        was_shielded = opp.shield > 0.0
                        opp.no_dmg_t = 0.0
                        if opp.shield >= dmg:
                            opp.shield -= dmg
                        else:
                            rem = dmg - opp.shield
                            opp.shield = 0.0
                            opp.hp = max(0.0, opp.hp - rem)
                        rewards[i] += 0.14
                        rewards[1 - i] -= 0.12
                        if was_shielded and opp.shield <= 0.0:
                            rewards[i] += 0.20  # Shield break bonus!
                            rewards[1 - i] -= 0.15

        done = False
        winner = -1
        if self.agents[0].hp <= 0.0 and self.agents[1].hp <= 0.0:
            done = True
            winner = -1
        elif self.agents[1].hp <= 0.0:
            done = True
            winner = 0
            rewards[0] += 1.5
            rewards[1] -= 1.5
        elif self.agents[0].hp <= 0.0:
            done = True
            winner = 1
            rewards[1] += 1.5
            rewards[0] -= 1.5
        elif self.step_count >= self.max_steps:
            done = True
            # Tie-breaker by damage dealt (prevents passive draws!)
            hp0 = self.agents[0].shield + self.agents[0].hp
            hp1 = self.agents[1].shield + self.agents[1].hp
            if hp0 > hp1 + 5.0:
                winner = 0
                rewards[0] += 0.4; rewards[1] -= 0.4
            elif hp1 > hp0 + 5.0:
                winner = 1
                rewards[1] += 0.4; rewards[0] -= 0.4
            else:
                rewards[0] -= 0.25; rewards[1] -= 0.25  # Penalize passive stalemates!

        obs_list, priv_list = self._get_obs_pair()
        return obs_list, priv_list, rewards, done, {"winner": winner}


# --- Fixed Exploiter Archetypes & Privileged Teacher (for PFSP League + Robota-PD!) ---

def scripted_bunker_sniper(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Archetype 1: Holds waist cover with CROUCH_COVER_FIRE, retreats only when shield breaks."""
    shield, los, under_fire = obs[6], obs[10], obs[15]
    if shield < 0.25:
        return 7  # SPRINT_RETREAT_COVER
    if los > 0.5:
        return 3 if rng.random() < 0.7 else 0
    return 10 if rng.random() < 0.6 else 1


def scripted_aggressive_flanker(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Archetype 2: Aggressively sprints North/South side galleries to shoot opponent in the flank."""
    shield, los, dist, y_pos, under_fire = obs[6], obs[10], obs[11], obs[1], obs[15]
    if under_fire > 0.5 and shield < 0.5:
        return 8 if rng.random() < 0.5 else 9  # EVADE_ZIGZAG
    if dist > 0.45 and abs(y_pos) < 0.45:
        return 4 if y_pos >= 0.0 else 5  # SPRINT_NORTH / SOUTH GALLERY
    if los > 0.5:
        return 0 if dist < 0.35 else (1 if rng.random() < 0.5 else 2)
    return 6  # SPRINT_PUSH_FLANK


def scripted_cover_peeker(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Archetype 3: Peeks left/right around tall walls & evades under fire."""
    shield, los, under_fire, step_f = obs[6], obs[10], obs[15], obs[20]
    if shield < 0.35 and under_fire > 0.5:
        return 7  # SPRINT_RETREAT_COVER
    if los > 0.5:
        return 1 if int(step_f * 20) % 2 == 0 else 2
    return 11 if rng.random() < 0.6 else 6


def privileged_teacher_policy(obs: np.ndarray, priv: np.ndarray, rng: np.random.Generator) -> int:
    """Robota-PD Privileged Teacher: sees EXACT opponent position, shield & flank angle behind walls!"""
    my_shield, my_hp, los, dist, under_fire = obs[6], obs[7], obs[10], obs[11], obs[15]
    opp_shield, opp_hp, flank_cos = priv[46], priv[47], priv[50]

    # 1. If shields broke while opponent is healthy -> sprint to occluded cover to recharge!
    if my_shield < 0.15 and opp_shield > 0.30:
        return 7
    # 2. If opponent's shields are broken -> aggressive flank push to finish them before recharge!
    if opp_shield < 0.15:
        if los > 0.5:
            return 0 if dist < 0.45 else 3
        return 6
    # 3. If taking fire in the open killzone -> evade or break to gallery cover!
    if under_fire > 0.5 and obs[18] > 0.5:
        return 8 if rng.random() < 0.5 else 9
    # 4. If we have a flank angle (shooting opponent from side/back) & LOS -> punish immediately!
    if los > 0.5 and flank_cos < 0.20:
        return 0
    # 5. If head-on stalemate at long range -> flank via North/South gallery to break symmetry!
    if los > 0.5 and dist > 0.55 and my_shield > 0.5:
        return 4 if obs[1] >= 0.0 else 5
    if los > 0.5:
        return 3 if rng.random() < 0.5 else (1 if rng.random() < 0.5 else 2)
    # 6. No LOS -> flank push toward known true opponent side
    return 6 if rng.random() < 0.65 else 11
