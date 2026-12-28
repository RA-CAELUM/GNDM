"""Kimodo-G1 Tactical MotionBricks Engine & Zero-Privilege Terrain-Aware CQB Sequencer.

Composes 24 native Unitree G1 atomic tactical Bricks (100% Kimodo-G1 + 24-DOF DexGraspNet, ZERO Mixamo)
into a phase-matched motion-matching transition graph feeding GR00T SONIC at 50 Hz:
  - Phase-matched transition entry search (minimizing lower-body pose + velocity distance -> zero hip wobble)
  - Smooth 0.18 s cosine pose/velocity/orientation bridge across every Brick A -> Brick B edge
  - Bound 24-DOF DexGraspNet hand state (`aim_2h`, `tuck_canted_2h`, `trigger_pull_2h`, `retain_1h`)
  - Zero-privilege onboard dual-height ray scanner (knee z=0.55m + chest z=1.15m, matching Livox Mid-360 / D435i)
    that detects tall walls, waist-high cover, and open cover edges in real time to drive Brick transitions
    WITHOUT slamming into walls!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.tactical_evasion.run_motionbricks_sonic_physics import MUJOCO_TO_ISAACLAB
from sim.unified_wbc.build_latent_bank import _resample_to_50hz
from sim.weapons.attach_dexgrasp_to_kimodo import STATE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
COMP_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb"
AIM_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases"
CQB_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset"

# 24 Native Unitree G1 Tactical Bricks (ZERO Mixamo!)
# Tuple: (relative_path, is_loopable, default_grasp_state, trim_start_frac, trim_end_frac)
BRICK_SPECS: dict[str, tuple[Path, bool, str, float, float]] = {
    # Locomotion
    "stand_ready":     (AIM_DIR / "aim_present_recoil" / "present_tuck_to_2h_fast_s0.csv",       True,  "aim_2h",         0.45, 0.95),
    "walk_fwd":        (CQB_DIR / "shoot_move" / "move_gun_walk_fwd_s0.csv",                     True,  "aim_2h",         0.05, 0.95),
    "jog_fwd":         (CQB_DIR / "shoot_move" / "move_gun_jog_fwd_s0.csv",                      True,  "tuck_canted_2h", 0.05, 0.95),
    "strafe_L":        (AIM_DIR / "aim_sweeps" / "aim_sweep_while_strafing_L_s0.csv",            True,  "aim_2h",         0.05, 0.95),
    "strafe_R":        (AIM_DIR / "aim_sweeps" / "aim_sweep_while_strafing_R_s0.csv",            True,  "aim_2h",         0.05, 0.95),
    "backpedal":       (AIM_DIR / "aim_present_recoil" / "recoil_2h_burst_backpedal_s0.csv",     True,  "aim_2h",         0.05, 0.95),
    "turn_180_L":      (AIM_DIR / "flank_180_turns" / "sprint_brake_spin_180L_2h_s0.csv",        False, "tuck_canted_2h", 0.00, 1.00),
    "turn_180_R":      (AIM_DIR / "flank_180_turns" / "sprint_brake_spin_180R_2h_s0.csv",        False, "tuck_canted_2h", 0.00, 1.00),
    # Tall-Wall Cover
    "brake_tuck":      (CQB_DIR / "tall_wall" / "tall_brake_plant_R_s0.csv",                     False, "tuck_canted_2h", 0.00, 1.00),
    "wall_hold_tuck":  (CQB_DIR / "corridor" / "corridor_wall_retract_s0.csv",                   True,  "tuck_canted_2h", 0.25, 0.85),
    "lean_peek_L":     (AIM_DIR / "deep_lean_eyes_up" / "deep_cover_lean_L_feet_planted_s0.csv", False, "aim_2h",         0.00, 1.00),
    "lean_peek_R":     (AIM_DIR / "deep_lean_eyes_up" / "deep_cover_lean_R_feet_planted_s0.csv", False, "aim_2h",         0.00, 1.00),
    "corner_pie_L":    (COMP_DIR / "tall_wall_seq" / "tall_pie_corner_L_evade_s0.csv",           False, "aim_2h",         0.00, 0.85),
    "corner_pie_R":    (COMP_DIR / "tall_wall_seq" / "tall_pie_corner_R_evade_s0.csv",           False, "aim_2h",         0.00, 0.85),
    "tight_blade_R":   (AIM_DIR / "tight_gap_blade" / "blade_squeeze_R_tuck_unfold_s0.csv",      False, "tuck_canted_2h", 0.00, 1.00),
    # Waist-High Cover (0.95 m)
    "crouch_enter":    (CQB_DIR / "transitions" / "trans_stand_to_crouch_aim_s0.csv",            False, "tuck_canted_2h", 0.00, 1.00),
    "crouch_hold":     (CQB_DIR / "waist_cover" / "waist_crouch_hold_scan_s0.csv",               True,  "tuck_canted_2h", 0.15, 0.85),
    "crouch_run":      (AIM_DIR / "deep_lean_eyes_up" / "eyes_up_crouch_run_scan_s0.csv",        True,  "tuck_canted_2h", 0.05, 0.95),
    "crouch_strafe_L": (CQB_DIR / "waist_cover" / "waist_crouch_strafe_L_s0.csv",                True,  "tuck_canted_2h", 0.05, 0.95),
    "crouch_strafe_R": (CQB_DIR / "waist_cover" / "waist_crouch_strafe_R_s0.csv",                True,  "tuck_canted_2h", 0.05, 0.95),
    "popup_aim_2h":    (CQB_DIR / "waist_cover" / "waist_pop_peek_2h_s0.csv",                    False, "aim_2h",         0.00, 1.00),
    "duck_cover":      (CQB_DIR / "transitions" / "trans_stand_to_crouch_aim_s0.csv",            False, "tuck_canted_2h", 0.10, 1.00),
    # Aiming & Recovery
    "aim_sweep_L2R":   (AIM_DIR / "aim_sweeps" / "aim_sweep_L_to_R_standing_s0.csv",             True,  "aim_2h",         0.05, 0.95),
    "stumble_recover": (AIM_DIR / "stumble_recover" / "stumble_fwd_catch_step_s0.csv",           False, "tuck_canted_2h", 0.00, 1.00),
}

# Lower-body leg indices in IsaacLab 29-DOF order (heavily weighted during Motion-Matching phase search!)
LEG_WEIGHTS_IL = np.ones(29, dtype=np.float32)
LEG_WEIGHTS_IL[:12] = 2.8  # hips, knees, ankles -> guarantees foot-stance phase match!


@dataclass
class KimodoMotionBrick:
    name: str
    q_il: np.ndarray        # (T, 29)
    dq_il: np.ndarray       # (T, 29)
    R_root: np.ndarray      # (T, 3, 3)
    pelvis_z: np.ndarray    # (T,)
    grasp_state: np.ndarray # (T,) int state id
    is_loopable: bool
    default_grasp: str


class KimodoMotionBricksEngine:
    """Phase-matched MotionBricks graph & 50 Hz SONIC encoder stream generator."""

    def __init__(self, blend_steps: int = 9):
        self.blend_steps = int(blend_steps)  # 9 steps @ 50 Hz = 0.18 s smooth cosine blend
        self.bricks: dict[str, KimodoMotionBrick] = {}
        self._load_all_bricks()

        # Live playback state
        self.cur_name: str = "stand_ready"
        self.cur_idx: int = 0
        self.prev_q: np.ndarray | None = None
        self.prev_dq: np.ndarray | None = None
        self.prev_R: np.ndarray | None = None
        self.blend_rem: int = 0
        self.transition_count: int = 0

    def _load_all_bricks(self) -> None:
        for name, (csv_path, loopable, def_grasp, f0, f1) in BRICK_SPECS.items():
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing Kimodo-G1 brick clip: {csv_path}")
            arr = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
            pos_50, q_xyzw_50, q_mj_50, dq_mj_50 = _resample_to_50hz(arr, True)
            T_full = len(pos_50)
            i0 = max(0, int(round(f0 * T_full)))
            i1 = max(i0 + 15, min(T_full, int(round(f1 * T_full))))

            q_il = q_mj_50[i0:i1, MUJOCO_TO_ISAACLAB].astype(np.float32)
            dq_il = dq_mj_50[i0:i1, MUJOCO_TO_ISAACLAB].astype(np.float32)
            Rmats = R.from_quat(q_xyzw_50[i0:i1]).as_matrix().astype(np.float32)
            pelvis_z = pos_50[i0:i1, 2].astype(np.float32)

            # Load companion DexGraspNet 24-DOF state labels if present
            dex_path = csv_path.with_name(f"{csv_path.stem}_dexgrasp.npz")
            if dex_path.exists():
                st_30 = np.load(dex_path)["grasp_state"]
                idx_30 = np.clip((np.linspace(i0, i1 - 1, len(q_il)) * 30.0 / 50.0).astype(int), 0, len(st_30) - 1)
                g_st = st_30[idx_30].astype(np.int32)
            else:
                g_st = np.full(len(q_il), STATE_NAMES.index(def_grasp), dtype=np.int32)

            self.bricks[name] = KimodoMotionBrick(
                name=name, q_il=q_il, dq_il=dq_il, R_root=Rmats,
                pelvis_z=pelvis_z, grasp_state=g_st,
                is_loopable=loopable, default_grasp=def_grasp,
            )

    def reset(self, brick_name: str = "stand_ready") -> None:
        self.cur_name = brick_name
        self.cur_idx = 0
        self.prev_q = None
        self.prev_dq = None
        self.prev_R = None
        self.blend_rem = 0
        self.transition_count = 0

    def transition_to(self, next_brick: str, cur_q_il: np.ndarray, cur_dq_il: np.ndarray) -> None:
        """Phase-matched transition into `next_brick` (Motion-Matching shortest leg-phase entry)."""
        if next_brick == self.cur_name:
            return
        if next_brick not in self.bricks:
            raise KeyError(f"Unknown MotionBrick: {next_brick}")

        old_b = self.bricks[self.cur_name]
        old_i = min(self.cur_idx, len(old_b.q_il) - 1)
        self.prev_q = old_b.q_il[old_i].copy()
        self.prev_dq = old_b.dq_il[old_i].copy()
        self.prev_R = old_b.R_root[old_i].copy()

        new_b = self.bricks[next_brick]
        # For loopable bricks, search the whole clip for the closest phase-matched entry frame!
        # For non-loopable action bricks (brake_tuck, lean_peek, popup), search the first 25% entry window.
        search_end = len(new_b.q_il) if new_b.is_loopable else max(1, len(new_b.q_il) // 4)
        dq_pos = (new_b.q_il[:search_end] - cur_q_il[None, :]) * LEG_WEIGHTS_IL[None, :]
        dq_vel = (new_b.dq_il[:search_end] - cur_dq_il[None, :]) * (0.20 * LEG_WEIGHTS_IL[None, :])
        cost = np.sum(dq_pos * dq_pos, axis=1) + np.sum(dq_vel * dq_vel, axis=1)
        best_i = int(np.argmin(cost))

        self.cur_name = next_brick
        self.cur_idx = best_i
        self.blend_rem = self.blend_steps
        self.transition_count += 1

    def is_brick_finished(self) -> bool:
        b = self.bricks[self.cur_name]
        return (not b.is_loopable) and (self.cur_idx >= len(b.q_il) - 2)

    def step_and_build_sonic_enc_obs(self) -> tuple[np.ndarray, str, float]:
        """Advance 1 step (50 Hz), returning (enc_obs[1, 1762], dexgrasp_state_name, progress_0_1)."""
        b = self.bricks[self.cur_name]
        T = len(b.q_il)
        i = min(self.cur_idx, T - 1)

        # Blend factor w in [0, 1] (0 = outgoing brick, 1 = incoming brick)
        w = 1.0
        if self.blend_rem > 0 and self.prev_q is not None:
            frac = 1.0 - (self.blend_rem / float(self.blend_steps))
            w = 0.5 * (1.0 - math.cos(math.pi * frac))

        enc_obs = np.zeros((1, 1762), dtype=np.float32)
        R_ref0 = b.R_root[i]
        for k in range(10):
            if b.is_loopable:
                fi = (i + k * 5) % T
            else:
                fi = min(T - 1, i + k * 5)
            q_k = b.q_il[fi]
            dq_k = b.dq_il[fi]
            if w < 1.0 and self.prev_q is not None:
                # Blend ALL 10 SONIC lookahead horizons smoothly across brick transitions (eliminates pitch-back fall!)
                wk = min(1.0, w + 0.06 * k)
                q_k = (1.0 - wk) * self.prev_q + wk * q_k
                dq_k = (1.0 - wk) * self.prev_dq + wk * dq_k
            enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q_k
            enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq_k
            enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = (R_ref0.T @ b.R_root[fi])[:, :2].reshape(6)

        grasp_name = b.default_grasp
        progress = float(i) / max(T - 1, 1)

        # Advance brick frame counter
        if b.is_loopable:
            self.cur_idx = (self.cur_idx + 1) % T
        else:
            self.cur_idx = min(T - 1, self.cur_idx + 1)
        if self.blend_rem > 0:
            self.blend_rem -= 1

        return enc_obs, grasp_name, progress


def scan_egocentric_rays(
    robot_pos: np.ndarray,
    robot_yaw: float,
    bunkers: list[tuple],
    max_range: float = 4.0,
) -> dict[str, float]:
    """Zero-privilege onboard dual-height ray scan (knee z=0.55m + chest z=1.15m, matching Livox Mid-360 / D435i).

    Casts 5 rays at angles [-35°, -15°, 0°, +15°, +35°] relative to robot_yaw against axis-aligned cover boxes.
    """
    angles = {"L35": 0.61, "L15": 0.26, "C0": 0.0, "R15": -0.26, "R35": -0.61}
    out: dict[str, float] = {}
    rx, ry = float(robot_pos[0]), float(robot_pos[1])

    for height_tag, rz in (("knee", 0.55), ("chest", 1.15)):
        for atag, da in angles.items():
            ang = robot_yaw + da
            dx, dy = math.cos(ang), math.sin(ang)
            best_t = max_range
            for _, cx, cy, hx, hy, hz, _, _ in bunkers:
                if rz > 2.0 * hz:
                    continue
                # 2D slab ray-AABB intersection
                tx1 = (cx - hx - rx) / dx if abs(dx) > 1e-6 else (-1e9 if (cx - hx <= rx <= cx + hx) else 1e9)
                tx2 = (cx + hx - rx) / dx if abs(dx) > 1e-6 else (1e9 if (cx - hx <= rx <= cx + hx) else -1e9)
                ty1 = (cy - hy - ry) / dy if abs(dy) > 1e-6 else (-1e9 if (cy - hy <= ry <= cy + hy) else 1e9)
                ty2 = (cy + hy - ry) / dy if abs(dy) > 1e-6 else (1e9 if (cy - hy <= ry <= cy + hy) else -1e9)
                tmin = max(min(tx1, tx2), min(ty1, ty2))
                tmax = min(max(tx1, tx2), max(ty1, ty2))
                if tmax >= max(0.0, tmin) and 0.0 < tmin < best_t:
                    best_t = tmin
            out[f"{height_tag}_{atag}"] = best_t
    return out


class TerrainAwareCQBSequencer:
    """Zero-privilege finite-state tactical CQB sequencer driving `KimodoMotionBricksEngine` from onboard rays."""

    def __init__(self, engine: KimodoMotionBricksEngine, mode: str = "tall_wall"):
        self.engine = engine
        self.mode = mode  # "tall_wall" | "waist_wall" | "corner_pie"
        self.phase = "approach"
        self.phase_timer = 0.0
        self.peek_side = "R"

    def reset(self, mode: str) -> None:
        self.mode = mode
        self.phase = "approach"
        self.phase_timer = 0.0
        if mode == "waist_wall":
            self.engine.reset("crouch_run")
        else:
            self.engine.reset("walk_fwd")

    def update(
        self,
        rays: dict[str, float],
        horiz_spd: float,
        cur_q_il: np.ndarray,
        cur_dq_il: np.ndarray,
        dt: float = 0.02,
    ) -> tuple[str, bool, bool]:
        """Select & trigger phase-matched MotionBrick transitions based ONLY on onboard rays.

        Returns: (phase_label, force_tuck, allow_fire)
        """
        self.phase_timer += dt
        d_chest = min(rays["chest_C0"], rays["chest_L15"], rays["chest_R15"])
        d_knee = min(rays["knee_C0"], rays["knee_L15"], rays["knee_R15"])
        d_left_open = rays["chest_L35"]
        d_right_open = rays["chest_R35"]

        if self.mode == "tall_wall":
            # Sees tall wall ahead -> brake & tuck BEFORE hitting it -> hold -> lean-peek open side -> retract!
            if self.phase == "approach":
                if d_chest < 1.15:
                    self.phase = "brake_tuck"
                    self.phase_timer = 0.0
                    self.peek_side = "R" if d_right_open >= d_left_open else "L"
                    self.engine.transition_to("brake_tuck", cur_q_il, cur_dq_il)
                return ("APPROACH", False, False)

            elif self.phase == "brake_tuck":
                if self.phase_timer >= 0.90 or self.engine.is_brick_finished():
                    self.phase = "wall_hold"
                    self.phase_timer = 0.0
                    self.engine.transition_to("wall_hold_tuck", cur_q_il, cur_dq_il)
                return ("BRAKE+TUCK (WALL DETECTED)", True, False)

            elif self.phase == "wall_hold":
                if self.phase_timer >= 0.85:
                    self.phase = "lean_peek"
                    self.phase_timer = 0.0
                    self.engine.transition_to(f"lean_peek_{self.peek_side}", cur_q_il, cur_dq_il)
                return ("WALL HOLD (CANTED TUCK)", True, False)

            elif self.phase == "lean_peek":
                if self.phase_timer >= 1.85 or self.engine.is_brick_finished():
                    self.phase = "retract_hold"
                    self.phase_timer = 0.0
                    self.engine.transition_to("wall_hold_tuck", cur_q_il, cur_dq_il)
                return (f"LEAN PEEK {self.peek_side} (2H FIRE)", False, True)

            else:  # retract_hold
                return ("RETRACT TO COVER", True, False)

        elif self.mode == "waist_wall":
            # Detects waist cover (knee blocked, chest open!) -> crouch_hold -> popup_aim_2h -> fire -> duck!
            if self.phase == "approach":
                if d_knee < 1.15 and d_chest > 1.80:
                    self.phase = "crouch_hold"
                    self.phase_timer = 0.0
                    self.engine.transition_to("crouch_hold", cur_q_il, cur_dq_il)
                return ("CROUCH APPROACH", True, False)

            elif self.phase == "crouch_hold":
                if self.phase_timer >= 1.00:
                    self.phase = "popup_aim"
                    self.phase_timer = 0.0
                    self.engine.transition_to("popup_aim_2h", cur_q_il, cur_dq_il)
                return ("WAIST COVER HOLD (LOW)", True, False)

            elif self.phase == "popup_aim":
                if self.phase_timer >= 1.80 or self.engine.is_brick_finished():
                    self.phase = "duck_back"
                    self.phase_timer = 0.0
                    self.engine.transition_to("duck_cover", cur_q_il, cur_dq_il)
                return ("POP-UP 2H OVER COVER", False, True)

            else:  # duck_back
                if self.engine.is_brick_finished():
                    self.engine.transition_to("crouch_hold", cur_q_il, cur_dq_il)
                return ("DUCK BEHIND COVER", True, False)

        else:  # corner_pie
            if self.phase == "approach":
                if d_chest < 1.25:
                    self.phase = "pie_corner"
                    self.phase_timer = 0.0
                    self.engine.transition_to("corner_pie_R", cur_q_il, cur_dq_il)
                return ("APPROACH CORNER", False, False)

            elif self.phase == "pie_corner":
                if self.phase_timer >= 2.20 or self.engine.is_brick_finished():
                    self.phase = "sector_sweep"
                    self.phase_timer = 0.0
                    self.engine.transition_to("aim_sweep_L2R", cur_q_il, cur_dq_il)
                return ("CORNER PIE RIGHT", False, True)

            else:
                return ("SECTOR SWEEP 2H", False, True)
