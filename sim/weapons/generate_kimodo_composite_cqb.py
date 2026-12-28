#!/usr/bin/env python3
"""Generate 240 High-Level Composite Kimodo-G1 CQB + WCT Parkour Sequences (60 scenarios x 4 seeds).

Every clip is a continuous 5.5-6.0 s (165-180 frames @ 30 Hz) multi-stage tactical & WCT parkour
sequence generated natively on the Unitree G1 using `NVIDIA Kimodo-G1-RP-v1` (ZERO Mixamo!):
  1. Tall-wall cover & shoot-move sequences (10 x 4 = 40 clips)
  2. Waist-high wall (0.95 m) crouch/shoot/vault sequences (10 x 4 = 40 clips)
  3. Low-barrier (0.55 m) & WCT dive/slide/roll sequences (10 x 4 = 40 clips)
  4. Shoot-on-the-move + active dart evasion sequences (10 x 4 = 40 clips)
  5. WCT 3D parkour & elevation sequences (10 x 4 = 40 clips)
  6. Cross-height cover-to-cover & WCT juke chains (10 x 4 = 40 clips)

Total: 240 continuous 5.5-6.0 s native G1 clips (~41,000 frames @ 30 Hz -> ~68,000 frames @ 50 Hz).
Outputs:
  - `sim/weapons/kimodo_composite_cqb/<category>/<name>_s{0..3}.csv` (30 Hz MuJoCo qpos, WXYZ quat)
  - `sim/weapons/kimodo_composite_cqb/manifest.json`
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

OUT_ROOT = REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb"

# 60 high-level multi-stage composite scenarios (x 4 seeds = 240 long 5.5-6.0 s G1 sequences!)
SCENARIOS: list[tuple[str, str, int, str]] = [
    # === 1. TALL-WALL COVER & SHOOT-MOVE SEQUENCES (10) ===
    ("tall_wall_seq", "tall_sprint_brake_peek_L_bound", 180,
     "A person runs forward holding a tactical handgun with both hands, brakes smoothly behind a tall wall, leans left around the corner aiming a pistol with both hands canted slightly inward at 30 degrees, pulls back behind cover, and sprints diagonally to the next wall."),
    ("tall_wall_seq", "tall_sprint_brake_peek_R_bound", 180,
     "A person sprints forward holding a tactical handgun with both hands, plants hard to stop behind a tall wall, leans right around the edge aiming a pistol with both hands canted slightly inward at 30 degrees, tucks back behind the wall, and darts forward to the next cover."),
    ("tall_wall_seq", "tall_pie_corner_L_evade", 165,
     "A person sidesteps smoothly around a tall wall corner to the left while aiming a pistol forward with both hands, suddenly ducks sideways to dodge incoming fire, then keeps advancing while aiming."),
    ("tall_wall_seq", "tall_pie_corner_R_evade", 165,
     "A person moves carefully around a tall wall corner to the right keeping both hands up aiming forward, quickly sidesteps to evade a projectile, and accelerates forward into open space."),
    ("tall_wall_seq", "tall_peek_high_low_switch_L", 165,
     "Behind a tall wall, a person leans out left standing to aim a handgun with both hands, pulls back in, drops into a deep crouch to peek low from the left edge aiming a pistol with both hands, then rises and sprints forward."),
    ("tall_wall_seq", "tall_peek_high_low_switch_R", 165,
     "Behind a tall wall, a person leans out right standing to aim a handgun with both hands, tucks back behind the wall, drops into a crouch to peek low from the right edge aiming a pistol with both hands, then surges out."),
    ("tall_wall_seq", "tall_wall_to_wall_dash_L", 180,
     "Starting tucked behind a tall wall with both hands close to the chest, a person bursts out sprinting hard to the left across an open gap, ducks mid-stride to dodge incoming fire, and brakes smoothly behind another tall wall."),
    ("tall_wall_seq", "tall_wall_to_wall_dash_R", 180,
     "Starting tucked behind a tall wall with both hands held to the chest, a person explodes into a sprint to the right across an open lane, weaves to avoid a shot, and plants hard behind the next tall wall."),
    ("tall_wall_seq", "tall_back_to_wall_pivot_aim", 165,
     "With their back against a tall wall, a person pivots smoothly outward to aim downrange with both hands, fires while stepping sideways, ducks back behind the wall tucking both hands in, and sprints away."),
    ("tall_wall_seq", "tall_quick_snap_peek_both_sides", 180,
     "Behind a narrow tall bunker, a person snaps out left to aim a handgun with both hands, pulls back to center, immediately snaps out right to aim a handgun with both hands, ducks back, and breaks out forward."),

    # === 2. WAIST-HIGH WALL (0.95 m) SEQUENCES (10) ===
    ("waist_wall_seq", "waist_crouch_run_popup_duck_bound", 180,
     "A person sprints forward, drops into a fast low crouch run behind a waist-high wall, briefly rises to aim over the wall with both hands, ducks quickly back below the wall to dodge incoming fire, and sprints away."),
    ("waist_wall_seq", "waist_crouch_strafe_L_shoot_evade", 165,
     "A person stays crouched low behind a waist-high barrier, shuffles quickly to the left while aiming over the top with both hands, drops low to evade a shot, then surges forward low."),
    ("waist_wall_seq", "waist_crouch_strafe_R_shoot_evade", 165,
     "A person stays crouched low behind a waist-high barrier, shuffles quickly to the right while aiming over the top with both hands, ducks suddenly to evade a shot, then sprints forward."),
    ("waist_wall_seq", "waist_approach_kneel_aim_vault", 180,
     "A person jogs up to a waist-high barrier holding a tactical handgun with both hands, drops to one knee to aim steadily over the barrier, then pushes up and hurdles cleanly over the waist-high barrier into a run."),
    ("waist_wall_seq", "waist_duck_run_zigzag_cover", 180,
     "A person runs in a sustained low crouched posture weaving left and right between waist-high cover boxes while keeping both hands steady in front, ducking lower to avoid incoming shots."),
    ("waist_wall_seq", "waist_crouch_run_fast_L_flank", 180,
     "A person maintains a fast athletic crouch-run sweeping around the left side of a waist-high box while keeping a pistol held ready with both hands in front, then straightens slightly to aim and sprint forward."),
    ("waist_wall_seq", "waist_crouch_run_fast_R_flank", 180,
     "A person maintains a fast athletic crouch-run sweeping around the right side of a waist-high box while keeping a pistol held with both hands in front, ducks under a shot, and accelerates downrange."),
    ("waist_wall_seq", "waist_crouch_backpedal_aim_2h", 165,
     "A person stays low behind a waist-high barrier, backpedals smoothly in a crouch while keeping a handgun aimed forward with both hands over the barrier, ducks sideways to dodge incoming fire, then holds a low stance."),
    ("waist_wall_seq", "waist_popup_shift_popup_aim", 180,
     "Crouched behind a long waist-high wall, a person rises to aim a handgun with both hands, drops low and sprints sideways along the wall, pops up at the far end to aim again with both hands, then drops back down."),
    ("waist_wall_seq", "waist_dive_behind_box_rise_sprint", 180,
     "Sprinting through open space, a person drops rapidly into a deep crouch behind a waist-high box to avoid incoming fire, pauses briefly aiming over the top with both hands, then sprints forward."),

    # === 3. LOW-BARRIER (0.55 m) & WCT DIVE / SLIDE / ROLL SEQUENCES (10) ===
    ("low_barrier_wct", "wct_sprint_slide_kneel_aim_go_L", 180,
     "A person sprints hard forward, drops into an athletic knee slide behind a low barrier angling left, pops up into a low kneeling two-handed pistol aiming stance, then explodes back into a sprint."),
    ("low_barrier_wct", "wct_sprint_slide_kneel_aim_go_R", 180,
     "A person sprints fast forward, drops into a controlled knee slide behind a low barrier angling right, rises into a low kneeling two-handed pistol aiming posture, then launches back into a sprint."),
    ("low_barrier_wct", "wct_dive_roll_recover_aim", 180,
     "A person running forward dives into a smooth forward shoulder roll to evade incoming fire, smoothly recovers to their feet into a crouched two-handed pistol aiming stance, and jogs forward."),
    ("low_barrier_wct", "wct_slide_under_bar_rise_sprint", 180,
     "A person sprints toward a low overhead bar, drops low to slide cleanly underneath the bar, springs back up onto their feet holding a handgun held ready with both hands, and continues sprinting forward."),
    ("low_barrier_wct", "wct_hurdle_low_barrier_land_aim", 165,
     "A person sprints forward, leaps cleanly over a knee-high barrier without using their hands while keeping a pistol held with both hands in front, lands athletically in a crouch, and aims forward while moving."),
    ("low_barrier_wct", "wct_lateral_dive_evade_L_getup", 180,
     "A person moving forward suddenly lunges and rolls sideways to the left to dodge incoming fire, gets up swiftly into a balanced stance holding both hands forward, and accelerates again."),
    ("low_barrier_wct", "wct_lateral_dive_evade_R_getup", 180,
     "A person moving forward suddenly lunges and rolls sideways to the right to dodge incoming fire, springs back up into a steady two-handed pistol aiming stance, and drives forward."),
    ("low_barrier_wct", "wct_low_crouch_crawl_rise_sprint", 180,
     "Behind a very low barrier, a person stays compressed in a deep squat shuffle moving sideways, peeks briefly over the low barrier with both hands aiming, then bursts upward into a full sprint."),
    ("low_barrier_wct", "wct_drop_kneel_evade_roll_out", 180,
     "While advancing with both hands aiming, a person drops sharply onto one knee to duck under a high shot, rolls quickly sideways behind low cover, and springs back up running."),
    ("low_barrier_wct", "wct_sprint_duck_under_rail_cut", 165,
     "A person sprints forward, bends deeply at the hips and knees to run cleanly underneath a chest-high rail while keeping both hands tucked, then cuts sharply sideways and sprints out."),

    # === 4. SHOOT-ON-THE-MOVE + ACTIVE DART EVASION SEQUENCES (10) ===
    ("shoot_evade_seq", "advance_2h_duck_lunge_L_continue", 165,
     "A person advances steadily forward aiming a pistol with both hands, suddenly ducks and lunges sharply to the left to dodge an incoming projectile, stabilizes smoothly, and continues advancing while aiming."),
    ("shoot_evade_seq", "advance_2h_duck_lunge_R_continue", 165,
     "A person advances steadily forward aiming a pistol with both hands, suddenly ducks and lunges sharply to the right to dodge an incoming projectile, regains balance smoothly, and keeps moving forward."),
    ("shoot_evade_seq", "sprint_cut_backpedal_2h_aim", 165,
     "A person sprints forward, plants and cuts sharply sideways while turning their torso to keep a handgun aimed forward with both hands, backpedals briefly while dodging a shot, then drives forward again."),
    ("shoot_evade_seq", "zigzag_sprint_evade_aim_burst", 180,
     "A person sprints forward in a sharp zigzag pattern weaving left and right to evade incoming gunfire, briefly slows into a controlled crouched stride to aim a handgun with both hands, then accelerates again."),
    ("shoot_evade_seq", "fast_strafe_L_shoot_quickstep_R", 165,
     "A person strafes quickly to the left while keeping a handgun aimed forward with both hands, plants hard and quicksteps explosively to the right to dodge a shot, and keeps moving forward aiming."),
    ("shoot_evade_seq", "fast_strafe_R_shoot_quickstep_L", 165,
     "A person strafes quickly to the right while keeping a handgun aimed forward with both hands, plants hard and quicksteps explosively to the left to evade incoming fire, then surges forward."),
    ("shoot_evade_seq", "sprint_plant_pivot_90L_aim", 165,
     "A person sprints forward, plants decisively to pivot ninety degrees left into a low athletic stance aiming a pistol with both hands, ducks slightly to avoid a shot, and advances in the new direction."),
    ("shoot_evade_seq", "sprint_plant_pivot_90R_aim", 165,
     "A person sprints forward, plants decisively to pivot ninety degrees right into a balanced crouched stance aiming a pistol with both hands, sidesteps to evade a projectile, and moves forward."),
    ("shoot_evade_seq", "slow_pie_advance_explosive_juke", 180,
     "A person creeps forward steadily aiming a pistol with both hands, suddenly executes an explosive lateral fake-left cut-right juke to dodge incoming fire, and sprints diagonally forward."),
    ("shoot_evade_seq", "crossfire_weave_duck_sprint", 180,
     "Running through heavy crossfire, a person weaves fluidly left and right while dipping their head and torso repeatedly to dodge shots, keeping both hands tucked ready in front."),

    # === 5. WCT 3D PARKOUR & ELEVATION SEQUENCES (10) ===
    ("wct_parkour_seq", "wct_step_up_platform_aim_drop", 180,
     "A person sprints to a low platform, steps up cleanly onto the elevated box while keeping a pistol held with both hands in front, pauses briefly to aim downward, then drops off into an athletic crouched landing and runs."),
    ("wct_parkour_seq", "wct_wall_bank_cut_L_sprint", 165,
     "A person runs toward an angled wall, plants their foot against the wall to push off and cut sharply to the left while keeping a pistol tucked tight to their chest tilted inward at 35 degrees, then sprints out."),
    ("wct_parkour_seq", "wct_wall_bank_cut_R_sprint", 165,
     "A person runs toward an angled wall, plants their foot to bank sharply to the right while keeping both hands tucked near their chest, unfolds both hands to aim, and accelerates forward."),
    ("wct_parkour_seq", "wct_drop_landing_roll_sprint", 180,
     "A person drops down from an elevated ledge, absorbs the impact with a smooth athletic forward roll, springs up onto their feet holding a handgun held ready with both hands, and sprints forward."),
    ("wct_parkour_seq", "wct_double_hurdle_crouch_brake", 180,
     "A person sprints forward, leaps cleanly over a low barrier, takes two quick strides, hurdles a second low barrier without using their hands while keeping a handgun held ready with both hands, and brakes into a crouch."),
    ("wct_parkour_seq", "wct_jump_gap_land_evade_aim", 180,
     "A person sprints and leaps forward across a wide gap holding a pistol held with both hands in front, lands athletically with bent knees, immediately sidesteps left to dodge a shot, and aims forward."),
    ("wct_parkour_seq", "wct_climb_ledge_peek_drop_L", 180,
     "A person steps and climbs up onto a waist-high platform, stays crouched on top aiming a pistol forward with both hands, then drops cleanly off the left side into a sprint."),
    ("wct_parkour_seq", "wct_climb_ledge_peek_drop_R", 180,
     "A person climbs swiftly onto a waist-high platform, pauses in a crouched two-handed pistol aiming stance, then drops off the right edge into a fast flanking run."),
    ("wct_parkour_seq", "wct_1h_post_vault_2h_aim", 180,
     "A person sprints up to a waist-high rail, briefly posts their left hand on the rail to vault smoothly over while keeping their right hand close to their chest, lands in a crouch, and raises both hands to aim."),
    ("wct_parkour_seq", "wct_sprint_spin_juke_vault", 180,
     "Chased across a parkour course, a person sprints forward, executes a quick athletic spin-cut to evade a tag, keeps a handgun held ready with both hands, and vaults cleanly over a low obstacle into a run."),

    # === 6. CROSS-HEIGHT COVER-TO-COVER & WCT JUKE CHAINS (10) ===
    ("cross_height_seq", "tall_to_waist_cover_bound_L", 180,
     "A person starts behind a tall wall, peeks left with both hands aiming, sprints fast across an open lane, drops into a low crouch behind a waist-high box, and pops up to aim over it."),
    ("cross_height_seq", "tall_to_waist_cover_bound_R", 180,
     "A person starts behind a tall wall, peeks right with both hands aiming, bursts into a sprint across an open gap, drops into a low crouch behind a waist-high box, and aims over the top."),
    ("cross_height_seq", "waist_to_tall_evade_bound_L", 180,
     "A person starts crouched low behind a waist-high box, surges up into a sprint angling left, ducks sideways mid-sprint to evade a projectile, and brakes smoothly behind a tall wall tucking the pistol close to their chest tilted inward at 40 degrees."),
    ("cross_height_seq", "waist_to_tall_evade_bound_R", 180,
     "A person starts crouched low behind a waist-high box, explodes into a sprint angling right, lunges sideways mid-sprint to dodge incoming fire, and plants smoothly behind a tall wall with the pistol tucked close and tilted inward at 35 degrees."),
    ("cross_height_seq", "low_slide_hurdle_waist_tall_brake", 180,
     "A person sprints and slides behind a low barrier, springs up and hurdles over a waist-high box keeping a handgun held ready with both hands, then sprints and brakes cleanly behind a tall wall."),
    ("cross_height_seq", "corridor_breach_L_duck_kneel", 165,
     "Holding both hands tucked close to their chest, a person bursts around a tight doorway corner to the left, unfolds both hands to aim, ducks low to evade a shot, and drops to one knee aiming."),
    ("cross_height_seq", "corridor_breach_R_duck_kneel", 165,
     "Holding both hands tucked close to their chest, a person bursts around a tight doorway corner to the right, unfolds both hands to aim, ducks sharply to evade a shot, and stabilizes in a low crouch."),
    ("cross_height_seq", "wct_chase_fake_L_cut_R_slide", 180,
     "Sprinting hard in a chase, a person sells a sharp fake step to the left, cuts explosively back to the right to break the chaser's line, and slides low behind a cover box aiming a pistol with both hands."),
    ("cross_height_seq", "wct_chase_fake_R_cut_L_slide", 180,
     "Sprinting hard in a chase, a person sells a quick fake step to the right, cuts explosively to the left to evade a shot, and drops into a low crouch behind cover aiming a pistol with both hands."),
    ("cross_height_seq", "full_cqb_assault_chain", 180,
     "A person sprints from cover, weaves to dodge incoming fire, drops into a low crouch-run past a waist-high box, rises to hurdle a low barrier, and brakes smoothly behind a tall wall leaning out with both hands aiming."),
]


def main() -> None:
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Kimodo-Composite] Loading Kimodo-G1-RP-v1 (generating {len(SCENARIOS)} x 4 = {len(SCENARIOS)*4} long 5.5-6s G1 sequences)...", flush=True)
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = []
    n_ok = 0

    for idx, (cat, name, nf, prompt) in enumerate(SCENARIOS):
        cat_dir = OUT_ROOT / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        # Skip already-generated scenarios so interruptions resume cleanly!
        if all((cat_dir / f"{name}_s{s}.csv").exists() for s in range(4)):
            for s in range(4):
                out_csv = cat_dir / f"{name}_s{s}.csv"
                manifest.append({"category": cat, "name": f"{name}_s{s}", "path": str(out_csv.relative_to(OUT_ROOT)), "frames": nf, "prompt": prompt})
                n_ok += 1
            continue

        ts = time.time()
        torch.manual_seed(2000 + idx * 10)
        out = model(
            prompts=prompt,
            num_frames=nf,
            num_samples=4,
            num_denoising_steps=40,
            post_processing=False,
        )
        qpos_batch = converter.dict_to_qpos(out, device)
        if hasattr(qpos_batch, "detach"):
            qpos_batch = qpos_batch.detach().cpu().numpy()
        else:
            qpos_batch = np.asarray(qpos_batch)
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
    print(f"[Kimodo-Composite] DONE: {n_ok} long 5.5-6s G1 sequences saved -> {OUT_ROOT} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
