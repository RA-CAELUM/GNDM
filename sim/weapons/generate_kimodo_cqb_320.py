#!/usr/bin/env python3
"""Generate a publication-grade 320-clip Unitree G1 CQB Tactical Dataset via Kimodo-G1-RP-v1.

10 tactical categories x 8 distinct behaviors x 4 diffusion seeds = 320 clips (30 Hz MuJoCo qpos CSV)
with full metadata (`manifest.json`: category, behavior, seed, duration, frames, min_z, max_z, travel_m,
peak_spd_mps, valid) stored in `sim/weapons/kimodo_cqb_dataset/`.

Runs 100% locally on the RTX 5070 (`TEXT_ENCODER_DEVICE=cpu`, `< 4 GB` VRAM, ~6-8 min total).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import numpy as np
import torch

os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")

from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.model.load_model import load_model

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset"
SEEDS_PER_PROMPT = 4

# 10 categories x 8 behaviors = 80 distinct CQB scenarios x 4 seeds = 320 clips
SCENARIOS: list[tuple[str, str, float, str]] = [
    # 1. Tall Wall / Corner Cover (32)
    ("tall_wall", "tall_brake_plant_L", 4.0, "A person sprints forward fast, then brakes sharply by planting both feet and turning their left shoulder tight behind a tall wall while pulling both hands against their chest."),
    ("tall_wall", "tall_brake_plant_R", 4.0, "A person sprints forward fast, then brakes sharply by planting both feet and turning their right shoulder tight behind a tall wall while pulling both hands against their chest."),
    ("tall_wall", "tall_lean_peek_L", 3.5, "A person keeps their feet planted and leans their torso and head far out to the left side to peek around a corner while pointing both hands forward, then leans back upright."),
    ("tall_wall", "tall_lean_peek_R", 3.5, "A person keeps their feet planted and leans their torso and head far out to the right side to peek around a corner while pointing both hands forward, then leans back upright."),
    ("tall_wall", "tall_offside_peek_L", 4.0, "A person steps slightly left and leans their upper body left while bringing both hands across to their left shoulder line to aim forward around a left corner, then pulls back."),
    ("tall_wall", "tall_offside_peek_R", 4.0, "A person steps slightly right and leans their upper body right while extending both arms forward around a right corner to aim, then pulls back."),
    ("tall_wall", "tall_pushoff_breakout_L", 3.5, "A person crouched behind a tall wall pushes off to the left and explodes into a fast athletic sprint."),
    ("tall_wall", "tall_pushoff_breakout_R", 3.5, "A person crouched behind a tall wall pushes off to the right and explodes into a fast athletic sprint."),

    # 2. Waist-High Cover 0.95m (32)
    ("waist_cover", "waist_crouch_approach", 4.0, "A person jogs forward in a low crouch with knees deeply bent while holding both hands close to their chest."),
    ("waist_cover", "waist_crouch_hold_scan", 4.0, "A person stays crouched low behind waist-high cover with elbows tucked to their ribs, subtly shifting weight and scanning left and right."),
    ("waist_cover", "waist_pop_peek_2h", 4.5, "A person hides completely crouched low behind a waist-high box, rises smoothly to extend both arms forward over the top edge to aim a handgun, then drops quickly back down."),
    ("waist_cover", "waist_pop_peek_1h", 4.0, "A person crouched low behind a waist-high box pops up slightly to aim a pistol with their right hand over the top edge, then ducks straight back down."),
    ("waist_cover", "waist_kneel_brace_shoot", 4.5, "A person drops onto one knee behind a waist-high barrier, leans slightly forward to brace both arms steady over the top while aiming level ahead, then pulls back low."),
    ("waist_cover", "waist_crouch_strafe_L", 4.0, "A person stays in a low tactical crouch and sidesteps smoothly to the left while keeping both hands ready in front of their chest."),
    ("waist_cover", "waist_crouch_strafe_R", 4.0, "A person stays in a low tactical crouch and sidesteps smoothly to the right while keeping both hands ready in front of their chest."),
    ("waist_cover", "waist_low_head_breakout", 4.0, "A person crouched low behind cover explodes forward into a fast sprint while keeping their head and torso hunched low for the first several steps."),

    # 3. Low / Knee-High Barrier (32)
    ("low_barrier", "low_deep_squat_hide", 4.0, "A person drops into a very deep compact squat behind a knee-high barrier, tucking their head and hands tightly against their chest."),
    ("low_barrier", "low_kneel_low_aim", 4.0, "A person drops low onto both knees behind a low barrier, extends both arms forward to aim steady, then curls back down low."),
    ("low_barrier", "low_dive_cover_L", 4.0, "A person jogging across an open space suddenly lunges low and left into a tight crouched shelter behind a low barrier."),
    ("low_barrier", "low_dive_cover_R", 4.0, "A person jogging across an open space suddenly lunges low and right into a tight crouched shelter behind a low barrier."),
    ("low_barrier", "low_slide_cover_L", 4.5, "A person sprints forward fast, then drops into a low athletic slide to the left on one knee and shin into a low crouch behind cover."),
    ("low_barrier", "low_slide_cover_R", 4.5, "A person sprints forward fast, then drops into a low athletic slide to the right on one knee and shin into a low crouch behind cover."),
    ("low_barrier", "low_vault_no_hand", 4.0, "A person runs forward and leaps cleanly over a waist-high obstacle without touching it with their hands while keeping their right hand close to their chest."),
    ("low_barrier", "low_step_over_aim", 4.0, "A person steps smoothly over a knee-high barrier while keeping both arms extended forward aiming a handgun straight ahead."),

    # 4. Doorways, Thresholds & Narrow Corridors (32)
    ("corridor", "doorway_slice_L", 4.5, "A person sidesteps smoothly in a tight curved arc to the left around a doorway corner with knees bent, unfolding both arms forward to aim as they round the corner."),
    ("corridor", "doorway_slice_R", 4.5, "A person sidesteps smoothly in a tight curved arc to the right around a doorway corner with knees bent, unfolding both arms forward to aim as they round the corner."),
    ("corridor", "corridor_high_ready_walk", 4.0, "A person walks briskly forward through a very narrow gap with elbows glued tight to their ribs and both hands held upright close against the center of their chest."),
    ("corridor", "corridor_low_ready_jog", 4.0, "A person jogs carefully through a tight hallway holding a handgun with both hands pointed downward at a steep angle in front of their waist."),
    ("corridor", "corridor_chest_tuck_unfold", 4.5, "A person walks forward holding a handgun tucked tightly against the center of their chest, steps sideways, smoothly extends both arms to aim, then tucks it back."),
    ("corridor", "corridor_wall_retract", 3.5, "A person walking forward with both arms extended aiming ahead suddenly pulls both hands tightly back against their chest to avoid hitting a wall right in front of them."),
    ("corridor", "threshold_entry_snap_L", 4.0, "A person steps rapidly forward through a doorway and snaps their upper body and arms to the left to aim at a target."),
    ("corridor", "threshold_entry_snap_R", 4.0, "A person steps rapidly forward through a doorway and snaps their upper body and arms to the right to aim at a target."),

    # 5. Dynamic Shooting on the Move (32)
    ("shoot_move", "move_gun_walk_fwd", 4.0, "A person walks smoothly forward with knees slightly bent and steady hips while extending both arms forward aiming a handgun level ahead."),
    ("shoot_move", "move_gun_jog_fwd", 4.0, "A person jogs steadily forward while holding a handgun with both hands extended in front of their chest aiming straight ahead."),
    ("shoot_move", "move_strafe_shoot_L", 4.0, "A person sidesteps quickly to the left with knees bent while keeping both arms extended straight forward aiming a handgun."),
    ("shoot_move", "move_strafe_shoot_R", 4.0, "A person sidesteps quickly to the right with knees bent while keeping both arms extended straight forward aiming a handgun."),
    ("shoot_move", "move_diag_advance_L", 4.0, "A person moves diagonally forward and left in an athletic crouch while aiming a handgun with both hands toward the front right."),
    ("shoot_move", "move_diag_advance_R", 4.0, "A person moves diagonally forward and right in an athletic crouch while aiming a handgun with both hands toward the front left."),
    ("shoot_move", "move_backpedal_cover_fire", 4.0, "A person backpedals briskly while keeping both arms extended forward aiming a handgun level ahead."),
    ("shoot_move", "move_1h_sprint_offaxis", 4.5, "A person runs forward fast holding a pistol in their right hand while swinging their left arm naturally for balance, turning their right arm to aim left and right."),

    # 6. Stance & Level Transitions (32)
    ("transitions", "trans_sprint_to_kneel", 4.0, "A person sprinting forward brakes abruptly in two quick steps and drops smoothly onto one knee while extending both arms forward to aim steady."),
    ("transitions", "trans_kneel_to_sprint_L", 3.5, "A person kneeling on one knee aiming forward suddenly pushes up and explodes into a fast sprint to the left."),
    ("transitions", "trans_kneel_to_sprint_R", 3.5, "A person kneeling on one knee aiming forward suddenly pushes up and explodes into a fast sprint to the right."),
    ("transitions", "trans_stand_to_crouch_aim", 3.5, "A person standing aiming a handgun smoothly drops their hips into a deep steady tactical crouch while keeping both arms level on target."),
    ("transitions", "trans_crouch_to_stand_aim", 3.5, "A person crouched aiming a handgun rises smoothly to a standing athletic stance while keeping both arms extended steady on target."),
    ("transitions", "trans_1h_to_2h_brace", 3.5, "A person jogging with a pistol in their right hand slows slightly and brings their left hand cleanly up to brace the pistol in a steady two-handed grip."),
    ("transitions", "trans_2h_to_1h_sprint", 3.5, "A person aiming with both hands releases their left hand to swing freely and breaks into a fast sprint while keeping the pistol in their right hand."),
    ("transitions", "trans_backpedal_to_tuck", 4.0, "A person backpedals while aiming forward, then turns sideways and tucks both hands tightly against their chest behind cover."),

    # 7. Projectile Evasion, Cuts & Jukes (32)
    ("evasion", "evade_sprint_cut_90_L", 3.5, "A person sprinting forward fast plants their right foot hard and cuts sharply 90 degrees to the left at high speed while keeping their right hand near their chest."),
    ("evasion", "evade_sprint_cut_90_R", 3.5, "A person sprinting forward fast plants their left foot hard and cuts sharply 90 degrees to the right at high speed while keeping their right hand near their chest."),
    ("evasion", "evade_duck_under_jog", 4.0, "A person jogging forward suddenly ducks their head and torso very low to avoid an incoming object while keeping their arms tucked, then rises back up."),
    ("evasion", "evade_side_lunge_L", 3.5, "A person lunges explosively sideways to the left with knees deeply bent to dodge an incoming ball, keeping their right hand near their chest."),
    ("evasion", "evade_side_lunge_R", 3.5, "A person lunges explosively sideways to the right with knees deeply bent to dodge an incoming ball, keeping their right hand near their chest."),
    ("evasion", "evade_quickstep_juke_L", 3.5, "A person in an athletic stance fakes right and takes a sharp quick lateral step to the left while keeping their chest squared forward."),
    ("evasion", "evade_quickstep_juke_R", 3.5, "A person in an athletic stance fakes left and takes a sharp quick lateral step to the right while keeping their chest squared forward."),
    ("evasion", "evade_near_miss_flinch", 3.0, "A person aiming forward suddenly flinches their head and shoulders sharply back and takes a quick defensive half-step backward while tucking their hands to their chest, then recovers."),

    # 8. Threat Pivots & 360 Awareness (32)
    ("pivots", "pivot_90_L_tuck_aim", 3.5, "A person walking forward tucks both hands to their chest, pivots sharply 90 degrees to the left, and extends both arms to aim."),
    ("pivots", "pivot_90_R_tuck_aim", 3.5, "A person walking forward tucks both hands to their chest, pivots sharply 90 degrees to the right, and extends both arms to aim."),
    ("pivots", "pivot_180_L_tuck_aim", 3.5, "A person jogging forward pulls both hands tight to their chest, pivots 180 degrees left on the balls of their feet, and extends both arms to aim behind them."),
    ("pivots", "pivot_180_R_tuck_aim", 3.5, "A person jogging forward pulls both hands tight to their chest, pivots 180 degrees right on the balls of their feet, and extends both arms to aim behind them."),
    ("pivots", "scan_sector_standing", 4.0, "A person stands in an athletic ready stance holding a handgun with both hands extended, sweeping their aim smoothly from left to center to right."),
    ("pivots", "scan_sector_crouched", 4.0, "A person in a low tactical crouch sweeps a two-handed pistol aim smoothly across a wide arc from left to right."),
    ("pivots", "flank_check_L", 3.5, "A person crouched behind cover turns their head and shoulders sharply to check over their left shoulder while keeping hands tucked, then faces forward."),
    ("pivots", "flank_check_R", 3.5, "A person crouched behind cover turns their head and shoulders sharply to check over their right shoulder while keeping hands tucked, then faces forward."),

    # 9. Close-Quarters Retention & Recoil Recovery (32)
    ("cqb_retention", "cqb_compressed_step", 4.0, "A person takes careful crouched steps forward holding a pistol tight against the center of their sternum with elbows tucked into their ribs."),
    ("cqb_retention", "cqb_tuck_unfold_fast", 4.0, "A person rapidly extends both arms from a chest-tucked pistol ready into a full two-handed aim, holds briefly, and snaps back to chest-tucked retention twice."),
    ("cqb_retention", "cqb_hip_point_close", 3.5, "A person in a close-quarters stance steps backward while pointing a pistol forward from close to their right hip in one hand."),
    ("cqb_retention", "cqb_high_compressed_turn", 3.5, "A person turns smoothly in a tight circle while holding both hands compressed close to their chest with elbows tucked."),
    ("cqb_retention", "recoil_2h_burst_steady", 3.5, "A person stands in a solid two-handed shooting stance aiming forward and absorbs three sharp upward wrist recoil kicks while staying balanced and returning on target."),
    ("cqb_retention", "recoil_1h_rapid_recover", 3.5, "A person aims a pistol one-handed with their right arm extended and absorbs two crisp recoil kicks while keeping their feet planted."),
    ("cqb_retention", "recoil_kneeling_burst", 3.5, "A person kneels on one knee aiming a handgun with both hands and absorbs three steady recoil kicks while maintaining a rock-solid base."),
    ("cqb_retention", "cqb_create_space_back", 3.5, "A person takes two explosive steps backward from a close threat while keeping their hands tucked tight to their chest, then extends to aim."),

    # 10. Elevation, Crates & Parkour Bridges (32)
    ("elevation", "elev_step_up_crate_aim", 4.0, "A person steps smoothly up onto a knee-high box while keeping both hands tucked near their chest, then extends both arms forward to aim."),
    ("elevation", "elev_drop_off_ledge_tuck", 3.5, "A person drops down off a knee-high ledge, bends their knees deeply to absorb the landing while keeping their hands tucked to their chest, then extends to aim."),
    ("elevation", "elev_climb_box_crouch", 4.5, "A person places a foot on a low box, climbs up into a low crouched stance on top, and aims forward with both hands."),
    ("elevation", "elev_jump_gap_land_aim", 4.0, "A person takes a running leap across a small gap, lands in a balanced athletic crouch, and brings both hands up to aim forward."),
    ("elevation", "elev_stairs_up_ready", 4.0, "A person climbs up stairs briskly with knees bent while holding a handgun with both hands extended steady in front of their chest."),
    ("elevation", "elev_stairs_down_ready", 4.0, "A person walks down stairs carefully with knees bent while holding a handgun with both hands aimed slightly downward ahead."),
    ("elevation", "elev_high_reach_over_wall", 4.0, "A person stands behind a shoulder-high wall, rises onto the balls of their feet and raises their arms to aim over the top edge, then drops back down."),
    ("elevation", "elev_window_gap_crouch_aim", 4.0, "A person adjusts their height into a half-crouch to aim a handgun cleanly through a narrow chest-height opening, holds steady, then ducks low."),
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Kimodo-G1 320] Loading Kimodo-G1-RP-v1 (device={device}, text_encoder=cpu)...", flush=True)
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)
    print(f"[Kimodo-G1 320] Loaded in {time.time()-t0:.1f}s! Generating {len(SCENARIOS) * SEEDS_PER_PROMPT} clips...", flush=True)

    manifest = []
    done_clips = 0
    total_clips = len(SCENARIOS) * SEEDS_PER_PROMPT

    for s_idx, (cat, name, dur_s, prompt) in enumerate(SCENARIOS, 1):
        cat_dir = OUT_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        nf = int(round(dur_s * model.fps))

        # Resume-friendly: skip scenarios already generated
        existing = [cat_dir / f"{name}_s{k}.csv" for k in range(SEEDS_PER_PROMPT)]
        if all(p.exists() for p in existing):
            for k, p in enumerate(existing):
                arr = np.loadtxt(p, delimiter=",", dtype=np.float32)
                xy = arr[:, :2]
                spd = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 30.0 if len(arr) > 1 else np.zeros(1)
                manifest.append({
                    "id": f"{name}_s{k}", "category": cat, "behavior": name, "seed": 1000 + s_idx * 10 + k,
                    "path": str(p.relative_to(OUT_DIR)), "frames": int(len(arr)), "duration_s": round(len(arr) / 30.0, 2),
                    "min_z": round(float(arr[:, 2].min()), 3), "max_z": round(float(arr[:, 2].max()), 3),
                    "travel_m": round(float(np.linalg.norm(xy[-1] - xy[0])), 3),
                    "peak_spd_mps": round(float(spd.max()), 3),
                    "valid": bool(np.isfinite(arr).all()), "prompt": prompt,
                })
                done_clips += 1
            continue

        t1 = time.time()
        torch.manual_seed(1000 + s_idx * 10)
        out = model(
            prompts=prompt,
            num_frames=nf,
            num_samples=SEEDS_PER_PROMPT,
            num_denoising_steps=40,
            post_processing=False,
        )
        qpos_batch = converter.dict_to_qpos(out, device)  # (B, T, 36)
        qpos_np = qpos_batch.detach().cpu().numpy() if hasattr(qpos_batch, "detach") else np.asarray(qpos_batch)
        if qpos_np.ndim == 2:
            qpos_np = qpos_np[None]

        for k in range(SEEDS_PER_PROMPT):
            arr = qpos_np[k] if qpos_np.ndim == 3 else qpos_np
            csv_path = cat_dir / f"{name}_s{k}.csv"
            np.savetxt(csv_path, arr, delimiter=",", fmt="%.6f")
            xy = arr[:, :2]
            spd = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 30.0 if len(arr) > 1 else np.zeros(1)
            manifest.append({
                "id": f"{name}_s{k}", "category": cat, "behavior": name, "seed": 1000 + s_idx * 10 + k,
                "path": str(csv_path.relative_to(OUT_DIR)), "frames": int(len(arr)), "duration_s": round(len(arr) / 30.0, 2),
                "min_z": round(float(arr[:, 2].min()), 3), "max_z": round(float(arr[:, 2].max()), 3),
                "travel_m": round(float(np.linalg.norm(xy[-1] - xy[0])), 3),
                "peak_spd_mps": round(float(spd.max()), 3),
                "valid": bool(np.isfinite(arr).all()), "prompt": prompt,
            })
            done_clips += 1

        if s_idx % 8 == 0 or s_idx == 1 or s_idx == len(SCENARIOS):
            el = time.time() - t0
            eta = (el / max(1, done_clips)) * (total_clips - done_clips)
            print(
                f"  [{done_clips:3d}/{total_clips}] {cat:13s}/{name:26s} | {time.time()-t1:4.1f}s/4clips | "
                f"elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({
        "dataset": "GNDM-Kimodo-G1-CQB-320",
        "model": "nvidia/Kimodo-G1-RP-v1",
        "fps": 30,
        "format": "mujoco_qpos_36d_xyz_wxyz_29j",
        "num_categories": 10,
        "num_behaviors": len(SCENARIOS),
        "seeds_per_behavior": SEEDS_PER_PROMPT,
        "total_clips": len(manifest),
        "valid_clips": sum(1 for m in manifest if m["valid"]),
        "clips": manifest,
    }, indent=2))
    print(f"[Kimodo-G1 320] COMPLETE! {len(manifest)} clips saved -> {OUT_DIR} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
