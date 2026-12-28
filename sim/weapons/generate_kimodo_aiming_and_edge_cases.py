#!/usr/bin/env python3
"""Generate 192 Native Unitree G1 Human Aiming + 6 Real-World WCT Edge-Case Sequences (48 x 4 seeds).

Replaces turret-like IK aiming with real human 2H aiming motion-fields and adds all 6 real-G1 WCT
edge cases (100% native Unitree G1 via `NVIDIA Kimodo-G1-RP-v1`, ZERO Mixamo!):
  1. `aim_sweeps`         (6 x 4 = 24): wide -90..+90 deg 2H target-transition sweeps & snaps
  2. `aim_elevation`      (6 x 4 = 24): steep +-35 deg up/down platform aiming & crouch level-track
  3. `aim_present_recoil` (6 x 4 = 24): chest-tuck -> 2H punch-out -> recoil recovery while moving
  4. `fall_getup`         (6 x 4 = 24): supine/prone/side fall absorption & fast get-up to 2H ready
  5. `stumble_recover`    (6 x 4 = 24): trip, push, corner-bump, slip & off-balance landing catch
  6. `flank_180_turns`    (6 x 4 = 24): 135/180 deg explosive snap-spin 2H aim & over-shoulder track
  7. `tight_gap_blade`    (6 x 4 = 24): sideways torso-blade squeeze through <0.7 m truss/wall gaps
  8. `deep_lean_eyes_up`  (6 x 4 = 24): deep 25 cm lateral cover leans + eyes-up head-level scanning

Outputs:
  - `sim/weapons/kimodo_aiming_edge_cases/<category>/<name>_s{0..3}.csv` (30 Hz MuJoCo qpos, WXYZ)
  - `sim/weapons/kimodo_aiming_edge_cases/manifest.json`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, "/tmp/kimodo_deps")
sys.path.insert(0, str(REPO_ROOT / "thirdparty" / "kimodo"))
os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")

import torch
from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.model.load_model import load_model

OUT_ROOT = REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases"

SCENARIOS: list[tuple[str, str, int, str]] = [
    # === 1. WIDE 2H HUMAN AIMING SWEEPS & TARGET TRANSITIONS (6) ===
    ("aim_sweeps", "aim_sweep_L_to_R_standing", 150,
     "Standing in an athletic staggered stance holding a tactical handgun with both hands, a person smoothly transitions their aim from ninety degrees left across center to ninety degrees right with natural shoulder dip, torso rotation, and steady head tracking."),
    ("aim_sweeps", "aim_sweep_R_to_L_standing", 150,
     "Standing in an athletic stance aiming a pistol with both hands, a person sweeps their aim smoothly from ninety degrees right across center to ninety degrees left, rotating their hips and shoulders naturally while keeping both hands locked together."),
    ("aim_sweeps", "aim_snap_targets_3pt_crouch", 150,
     "In a low athletic crouch holding a tactical handgun with both hands, a person snaps cleanly from aiming forward-left to center to forward-right, briefly pausing on each target with natural human torso adjustment."),
    ("aim_sweeps", "aim_sweep_while_jogging_fwd", 150,
     "Jogging smoothly forward in a bent-knee athletic stride, a person keeps both hands locked together aiming smoothly from forty-five degrees left to forty-five degrees right with natural upper-body counter-rotation."),
    ("aim_sweeps", "aim_sweep_while_strafing_L", 150,
     "Strafing steadily to the left with knees bent, a person keeps both hands extended together tracking a moving target across their front arc with natural shoulder alignment."),
    ("aim_sweeps", "aim_sweep_while_strafing_R", 150,
     "Strafing steadily to the right in an athletic crouch, a person tracks a moving target smoothly across their front arc holding both hands together steadily."),

    # === 2. EXTREME ELEVATION AIMING (+-35 DEG PITCH) (6) ===
    ("aim_elevation", "aim_high_platform_up_35", 135,
     "In a balanced athletic stance, a person aims steeply upward at thirty-five degrees with both hands at an elevated platform, leaning back slightly at the upper torso while keeping their head up and base stable."),
    ("aim_elevation", "aim_low_platform_down_35", 135,
     "Standing near the edge of an elevated platform, a person leans forward slightly with knees bent and aims steeply downward at thirty-five degrees with both hands while tracking smoothly left to right."),
    ("aim_elevation", "aim_high_to_low_transition", 150,
     "Holding both hands together in a two-handed pistol aiming stance, a person smoothly transitions from aiming steeply upward at a high ledge down to aiming steeply downward at a low target while bending their knees."),
    ("aim_elevation", "aim_crouch_up_over_cover", 135,
     "Crouched low behind a waist-high barrier, a person aims upward at thirty degrees with both hands over the top edge, keeping their shoulders compact and head aligned behind their hands."),
    ("aim_elevation", "aim_kneel_level_track_wide", 150,
     "Kneeling steadily on one knee, a person tracks a moving target horizontally from left to right keeping both hands level and steady with natural torso twist."),
    ("aim_elevation", "aim_walk_up_down_elevation", 150,
     "Walking smoothly forward with bent knees, a person shifts their two-handed pistol aim from high-left to low-right and back up to center while keeping their stride fluid and balanced."),

    # === 3. DYNAMIC 2H PRESENTATION & RECOIL RECOVERY (6) ===
    ("aim_present_recoil", "present_tuck_to_2h_fast", 135,
     "Standing ready with the pistol tucked close and tilted inward at 35 degrees close to the center of the chest, a person crisply punches both hands out into a full two-handed pistol aiming sight picture, stabilizes, retracts cleanly back to the chest, and repeats."),
    ("aim_present_recoil", "present_crouch_tuck_to_2h", 135,
     "Moving in a low crouch with the pistol tucked close and tilted inward at 35 degrees tight against the sternum, a person smoothly extends both hands forward into a steady two-handed pistol aim, holds briefly, and pulls back into chest retention."),
    ("aim_present_recoil", "recoil_2h_burst_moving_fwd", 150,
     "Advancing steadily forward in a crouched athletic walk aiming a pistol with both hands, a person absorbs three crisp upward recoil impulses through their wrists and shoulders while keeping their aim steady forward."),
    ("aim_present_recoil", "recoil_2h_burst_strafing", 150,
     "Sidestepping smoothly left and right in an athletic stance aiming a pistol with both hands, a person absorbs multiple quick wrist recoil kicks while immediately settling back on target."),
    ("aim_present_recoil", "recoil_2h_burst_backpedal", 150,
     "Backpedaling smoothly with bent knees while aiming a pistol forward with both hands, a person absorbs three sharp recoil kicks and maintains rock-solid balance."),
    ("aim_present_recoil", "present_turn_90_aim_retract", 150,
     "Holding both hands tucked close to the chest, a person turns ninety degrees left, crisply extends both hands into a two-handed pistol aim, absorbs a recoil kick, and tucks back to the chest."),

    # === 4. FALL ABSORPTION & FAST GET-UP TO 2H READY (6) ===
    ("fall_getup", "getup_supine_to_2h_stand", 165,
     "Lying on their back on the ground, a person rolls onto one hip, plants their feet and pushes up swiftly into a balanced athletic standing stance holding a pistol held ready with both hands in front."),
    ("fall_getup", "getup_prone_to_2h_crouch", 165,
     "Lying face down on the ground, a person quickly pushes up through their knees into a low athletic crouch holding both hands together ready to aim, then rises slightly."),
    ("fall_getup", "getup_side_left_to_sprint", 165,
     "Starting fallen on their left side, a person explosively pushes up onto their feet into a balanced crouched stance holding a handgun held ready with both hands, and immediately jogs forward."),
    ("fall_getup", "getup_side_right_to_sprint", 165,
     "Starting fallen on their right side, a person swiftly recovers onto both feet into an athletic stance holding both hands close to their chest, and breaks into a forward jog."),
    ("fall_getup", "fall_absorb_back_roll_recover", 165,
     "Losing balance backward, a person tucks their chin and absorbs the fall with a controlled backward shoulder roll, smoothly returning to a low crouched stance ready to move."),
    ("fall_getup", "kneel_to_explosive_stand_2h", 135,
     "Starting on both knees low behind cover, a person springs rapidly up onto their feet into an athletic two-handed pistol aiming stance and takes two quick forward steps."),

    # === 5. STUMBLE / CORNER-BUMP / SLIP CATCH RECOVERY (6) ===
    ("stumble_recover", "stumble_fwd_catch_step", 135,
     "While jogging forward holding a handgun held ready with both hands, a person trips slightly forward, takes two quick athletic recovery steps to catch their balance without falling, and resumes a steady stance."),
    ("stumble_recover", "push_lateral_L_cross_step", 135,
     "Standing in an athletic aiming stance, a person gets bumped sharply from the right, takes a quick athletic cross-step left to catch their balance, and re-centers their two-handed pistol aim."),
    ("stumble_recover", "push_lateral_R_cross_step", 135,
     "Standing in an athletic aiming stance, a person gets bumped sharply from the left, takes a fast athletic recovery step right to stabilize, and brings both hands back on target."),
    ("stumble_recover", "corner_bump_shoulder_recover", 135,
     "While sprinting past a wall corner, a person clips their left shoulder slightly, absorbs the impact by stepping sideways cleanly to keep balance with the pistol tucked close and tilted inward at 35 degrees, and continues running."),
    ("stumble_recover", "slip_turn_catch_balance", 135,
     "Making a sharp cut while running, a person's foot slips slightly, they drop their hips low and widen their stance to catch balance without falling, then accelerate out cleanly."),
    ("stumble_recover", "off_balance_landing_catch", 135,
     "Landing slightly off-balance after a jump, a person bends their knees deeply, takes one quick staggered side step to stabilize with a handgun held ready with both hands, and stands tall."),

    # === 6. FLANK / REAR THREAT ACQUISITION (135-180 DEG SNAP-SPIN) (6) ===
    ("flank_180_turns", "sprint_brake_spin_180L_2h", 165,
     "Sprinting forward with both hands held close to the chest, a person plants hard, spins explosively one hundred eighty degrees left into a low athletic stance, and punches both hands out to aim behind them."),
    ("flank_180_turns", "sprint_brake_spin_180R_2h", 165,
     "Sprinting forward with the pistol tucked close and tilted inward at 35 degrees to the chest, a person brakes sharply, spins explosively one hundred eighty degrees right into a balanced crouch, and extends both hands to aim behind them."),
    ("flank_180_turns", "flank_snap_135L_crouch_aim", 150,
     "Jogging forward, a person detects a threat behind their left shoulder, pivots sharply one hundred thirty-five degrees left into a crouched two-handed pistol aiming stance, and sidesteps."),
    ("flank_180_turns", "flank_snap_135R_crouch_aim", 150,
     "Jogging forward, a person hears a threat behind their right shoulder, snaps sharply one hundred thirty-five degrees right into a balanced two-handed pistol aiming stance, and sidesteps."),
    ("flank_180_turns", "run_away_over_shoulder_L", 165,
     "Sprinting forward away from a chaser, a person twists their upper torso and head over their left shoulder while keeping both hands aimed back toward the flank, then turns forward again."),
    ("flank_180_turns", "run_away_over_shoulder_R", 165,
     "Sprinting forward away from a chaser, a person rotates their upper torso and head over their right shoulder to track behind them with both hands, then squares back up forward."),

    # === 7. TIGHT-GAP / TRUSS SIDEWAYS SQUEEZE ("BLADING") (6) ===
    ("tight_gap_blade", "blade_squeeze_L_tuck_unfold", 150,
     "Approaching a narrow gap between two walls, a person turns their shoulders sideways to the left with the pistol tucked close and tilted inward at 35 degrees tight to their sternum, slips quickly through the tight gap, and unfolds both hands to aim."),
    ("tight_gap_blade", "blade_squeeze_R_tuck_unfold", 150,
     "Approaching a narrow gap between two obstacles, a person blades their shoulders sideways to the right holding both hands tight against their chest, glides swiftly through, and extends to aim."),
    ("tight_gap_blade", "narrow_truss_crouch_slip", 150,
     "Moving through a tight parkour truss structure, a person crouches low and turns their shoulders sideways to slip cleanly between narrow bars without bumping, then accelerates out."),
    ("tight_gap_blade", "tight_alley_sidestep_2h", 150,
     "Inside a very narrow corridor, a person sidesteps briskly sideways keeping their torso slim and both hands held compactly in front aiming down the lane."),
    ("tight_gap_blade", "doorway_tuck_pivot_enter_L", 150,
     "Holding both hands compressed tightly to their chest, a person pivots cleanly through a narrow doorway to the left, clears the frame, and smoothly extends both hands to aim."),
    ("tight_gap_blade", "doorway_tuck_pivot_enter_R", 150,
     "Holding both hands tucked close to their sternum, a person cuts sharply through a narrow doorway to the right, clears the edge cleanly, and extends both hands to aim."),

    # === 8. DEEP LATERAL COVER LEANS & EYES-UP CAMERA STABILIZATION (6) ===
    ("deep_lean_eyes_up", "deep_cover_lean_L_feet_planted", 150,
     "With both feet planted solidly behind a tall wall, a person shifts their hips and leans their upper torso and head far out to the left to aim a handgun with both hands around the corner, then snaps cleanly back behind cover."),
    ("deep_lean_eyes_up", "deep_cover_lean_R_feet_planted", 150,
     "With both feet planted solidly behind a tall wall, a person leans their upper torso and head far out to the right to aim a handgun with both hands around the corner, holds steady, and snaps back behind cover."),
    ("deep_lean_eyes_up", "eyes_up_level_sprint_scan", 165,
     "Sprinting swiftly forward across a course, a person keeps their head upright, level, and smoothly scanning left and right ahead while their legs drive hard underneath."),
    ("deep_lean_eyes_up", "eyes_up_crouch_run_scan", 165,
     "Running quickly in a low athletic crouch, a person keeps their chest up and head completely level looking straight ahead and scanning left and right while moving smoothly."),
    ("deep_lean_eyes_up", "eyes_up_drop_land_track", 150,
     "Dropping off a low platform and bending their knees deeply to absorb the landing, a person keeps their head completely level and eyes locked forward on a target with a handgun held ready with both hands."),
    ("deep_lean_eyes_up", "eyes_up_zigzag_evade_track", 165,
     "Weaving sharply left and right at jogging speed to dodge incoming gunfire, a person keeps their head level and eyes fixed forward tracking the threat with both hands steady."),
]


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Kimodo-Aiming+Edge] Loading Kimodo-G1-RP-v1 (generating {len(SCENARIOS)} x 4 = {len(SCENARIOS)*4} native G1 clips)...", flush=True)
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = []
    n_ok = 0

    for idx, (cat, name, nf, prompt) in enumerate(SCENARIOS):
        cat_dir = OUT_ROOT / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        if all((cat_dir / f"{name}_s{s}.csv").exists() for s in range(4)):
            for s in range(4):
                out_csv = cat_dir / f"{name}_s{s}.csv"
                manifest.append({"category": cat, "name": f"{name}_s{s}", "path": str(out_csv.relative_to(OUT_ROOT)), "frames": nf, "prompt": prompt})
                n_ok += 1
            continue

        ts = time.time()
        torch.manual_seed(4000 + idx * 10)
        out = model(
            prompts=prompt,
            num_frames=nf,
            num_samples=4,
            num_denoising_steps=40,
            post_processing=False,
        )
        qpos_batch = converter.dict_to_qpos(out, device)
        qpos_batch = qpos_batch.detach().cpu().numpy() if hasattr(qpos_batch, "detach") else np.asarray(qpos_batch)
        if qpos_batch.ndim == 2:
            qpos_batch = qpos_batch[None]

        for s in range(qpos_batch.shape[0]):
            arr = qpos_batch[s].astype(np.float32)
            out_csv = cat_dir / f"{name}_s{s}.csv"
            np.savetxt(out_csv, arr, delimiter=",", fmt="%.6f")
            manifest.append({
                "category": cat,
                "name": f"{name}_s{s}",
                "path": str(out_csv.relative_to(OUT_ROOT)),
                "frames": int(arr.shape[0]),
                "prompt": prompt,
            })
            n_ok += 1
        print(
            f"  [{idx+1:02d}/{len(SCENARIOS)}] {cat}/{name} ({nf}f x 4 seeds) in {time.time()-ts:.1f}s "
            f"[total {n_ok}/{len(SCENARIOS)*4}]",
            flush=True,
        )

    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[Kimodo-Aiming+Edge] DONE: {n_ok} native G1 clips saved -> {OUT_ROOT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
