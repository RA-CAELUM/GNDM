#!/usr/bin/env python3
"""Stage A: Generate 28 Native Kimodo-G1 Bimanual Arm-Recovery Clips on RTX 5070.

Generates >20 diverse 30 Hz Unitree G1 MuJoCo qpos CSVs into
`sim/weapons/kimodo_recovery_bank/` with a `manifest.json` describing each clip's
category, disturbance archetype, and prompt. These whole-body + dual-arm clips serve
as the kinematic arm-recovery motion prior for Stage B (GRASP-TO 38-DOF refinement)
and Stage C (H100 Tactile-GRU v2 + Whole-Body VLA training).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import torch

os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")

from kimodo.exports.mujoco import MujocoQposConverter
from kimodo.model.load_model import load_model

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_recovery_bank"

# (name, category, archetype, duration_s, prompt)
CLIPS: list[tuple[str, str, str, float, str]] = [
    # 1. Left Support Arm Deflections (4)
    (
        "rec_l_knock_wide_stand",
        "left_deflection",
        "left_wide",
        3.5,
        "A person standing in a balanced stance holding a handgun in their right hand has their left arm knocked wide out to the left side, then smoothly sweeps their left arm back in front of their chest to re-grip the handgun with both hands in a level aiming stance.",
    ),
    (
        "rec_l_knock_low_walk",
        "left_deflection",
        "left_low",
        4.0,
        "A person walking steadily forward holding a pistol in their right hand drops their left arm low near their hip, then raises their left hand smoothly up and forward to wrap around the front of the pistol into a steady two-handed aiming stance while continuing to walk.",
    ),
    (
        "rec_l_knock_high_walk",
        "left_deflection",
        "left_high",
        4.0,
        "A person walking forward holding a handgun in their right hand has their left arm deflected upward near their shoulder, then lowers and brings their left hand cleanly back onto the handgun into a level two-handed grip.",
    ),
    (
        "rec_l_knock_behind_turn",
        "left_deflection",
        "left_back",
        4.0,
        "A person pivoting slightly to the right while holding a pistol in their right hand has their left arm brushed back past their ribs, then drives their left elbow and hand forward to re-acquire a firm two-handed pistol grip aimed straight ahead.",
    ),
    # 2. Right Firing Arm Wall-Brush / Recoil Deflections (4)
    (
        "rec_r_wall_brush_right",
        "right_deflection",
        "right_out",
        3.5,
        "A person holding a handgun with two hands has their right arm bumped outward to the right by a wall, immediately pulls both elbows closer to their chest to stabilize the pistol, then re-extends both arms together into a level forward aim.",
    ),
    (
        "rec_r_muzzle_up_recoil",
        "right_deflection",
        "right_up",
        3.5,
        "A person aiming a handgun with two hands experiences heavy upward recoil that pitches both wrists upward, then actively drives both elbows and wrists back down into a tight, level two-handed aiming posture.",
    ),
    (
        "rec_r_inward_jam_tuck",
        "right_deflection",
        "right_in",
        3.5,
        "A person holding a pistol with two hands has the barrel pushed back toward their chest, tucks both elbows tight against their torso while keeping both hands joined on the pistol, then punches both arms cleanly back out to level aim.",
    ),
    (
        "rec_r_slip_left_anchor",
        "right_deflection",
        "right_slip",
        3.5,
        "A person walking slowly forward holds a pistol with two hands, slightly shifts their right wrist to re-seat their grip while their left hand supports the front of the pistol steady at chest height, then locks both arms forward.",
    ),
    # 3. Bilateral Simultaneous Jolts / Stumbles / Wall Bumps (4)
    (
        "rec_bilat_jolt_stand",
        "bilateral_jolt",
        "bilat_wide",
        3.5,
        "A person standing with a handgun in both hands is jolted so both arms flare slightly apart and upward, then smoothly draws both arms back together at chest height into a tight, level two-handed aiming stance.",
    ),
    (
        "rec_bilat_stumble_fwd",
        "bilateral_jolt",
        "bilat_stumble",
        4.0,
        "A person walking forward stumbles slightly while holding a pistol, takes a quick recovery step with their feet while pulling both arms in toward their chest to protect the pistol, then smoothly extends both arms into a steady two-handed aim.",
    ),
    (
        "rec_bilat_wall_bump_left",
        "bilateral_jolt",
        "bilat_wall_l",
        4.0,
        "A person moving forward brushes their left shoulder against a wall, recoils slightly to the right while tucking both elbows inward to keep both hands joined on the handgun, then re-centers their torso and aims straight ahead.",
    ),
    (
        "rec_bilat_wall_bump_right",
        "bilateral_jolt",
        "bilat_wall_r",
        4.0,
        "A person moving forward brushes their right shoulder against a wall, steps slightly left while compressing both arms close to their sternum with both hands on the pistol, then extends both arms forward to level aim.",
    ),
    # 4. 1H-to-2H Re-Acquisition During Dynamic Locomotion (4)
    (
        "rec_1h2h_stride_fwd",
        "one_to_two_hand",
        "1h_to_2h_fwd",
        4.0,
        "A person walking briskly forward holds a handgun in their right hand with their left arm swinging down at their side, then brings their left hand up and across to join their right hand on the pistol in a steady two-handed aim while walking.",
    ),
    (
        "rec_1h2h_sidestep_left",
        "one_to_two_hand",
        "1h_to_2h_side_l",
        4.0,
        "A person sidestepping to the left holds a pistol in their right hand while their left arm is out for balance, then smoothly brings their left hand in to lock onto the handgun with both hands aimed forward.",
    ),
    (
        "rec_1h2h_sidestep_right",
        "one_to_two_hand",
        "1h_to_2h_side_r",
        4.0,
        "A person sidestepping to the right holds a pistol in their right hand with their left arm lowered, then sweeps their left hand up to wrap around the front of the pistol into a stable two-handed aiming posture.",
    ),
    (
        "rec_1h2h_backpedal",
        "one_to_two_hand",
        "1h_to_2h_back",
        4.0,
        "A person stepping carefully backward holds a handgun in their right hand with their left arm out to the side, then brings their left hand smoothly onto the pistol to establish a firm two-handed aim while moving backward.",
    ),
    # 5. Crouch / Low-Cover Transition & Recovery to 2H (4)
    (
        "rec_crouch_drop_to_2h",
        "crouch_cover",
        "crouch_down",
        4.0,
        "A person standing with a pistol in their right hand drops smoothly into a balanced tactical crouch while bringing their left hand up to meet their right hand on the pistol in a steady two-handed aiming stance.",
    ),
    (
        "rec_crouch_rise_reacquire",
        "crouch_cover",
        "crouch_up",
        4.0,
        "A person crouched low with their left hand off the pistol rises smoothly to a standing athletic stance while bringing both hands together onto the handgun at chest height and aiming level ahead.",
    ),
    (
        "rec_crouch_peek_left_2h",
        "crouch_cover",
        "crouch_peek_l",
        4.0,
        "A person crouched behind cover leans gently to the left while keeping both elbows tucked and both hands re-centering a pistol at chest height to aim steadily forward.",
    ),
    (
        "rec_crouch_peek_right_2h",
        "crouch_cover",
        "crouch_peek_r",
        4.0,
        "A person crouched behind cover leans gently to the right while coordinating both arms to keep a handgun level and gripped tightly with both hands.",
    ),
    # 6. Dynamic Cornering / Pivot-Turn 2H Retention & Re-Centering (4)
    (
        "rec_turn_left_90_2h",
        "pivot_turn",
        "turn_left",
        4.0,
        "A person turns 90 degrees to the left while slightly compressing both arms toward their chest so their left hand stays aligned with their right hand on a handgun, then extends both arms into a level two-handed aim.",
    ),
    (
        "rec_turn_right_90_2h",
        "pivot_turn",
        "turn_right",
        4.0,
        "A person turns 90 degrees to the right while pulling a handgun slightly closer to their torso and re-aligning both hands tightly on the grip, then pushes both arms forward to aim level.",
    ),
    (
        "rec_walk_curve_left_2h",
        "pivot_turn",
        "curve_left",
        4.0,
        "A person walks along a curved path to the left while stabilizing a handgun with both hands at chest height, smoothly correcting their left arm back onto the pistol after a slight sway.",
    ),
    (
        "rec_walk_curve_right_2h",
        "pivot_turn",
        "curve_right",
        4.0,
        "A person walks along a curved path to the right while keeping a handgun level in front of their chest, smoothly drawing both elbows inward to maintain a tight two-handed grip.",
    ),
    # 7. High-Ready / Low-Ready Compressed Tuck & Re-Extension to Level Aim (4)
    (
        "rec_low_ready_to_level",
        "ready_transition",
        "low_ready",
        3.5,
        "A person holds a handgun angled downward at low ready in front of their waist with both hands, then smoothly raises both arms together to chest height and levels the pistol straight ahead.",
    ),
    (
        "rec_high_ready_to_level",
        "ready_transition",
        "high_ready",
        3.5,
        "A person holds a handgun tucked high near their collarbone with both hands, then smoothly lowers and extends both arms forward together into a steady, level two-handed aiming stance.",
    ),
    (
        "rec_compressed_tuck_punchout",
        "ready_transition",
        "compressed_tuck",
        3.5,
        "A person compresses a handgun tightly against their sternum with both elbows down to clear a tight doorway, then smoothly punches both arms straight forward into a locked two-handed aiming stance.",
    ),
    (
        "rec_walk_tuck_and_reaim",
        "ready_transition",
        "walk_tuck",
        4.0,
        "A person walking forward briefly tucks both hands and a handgun close to their chest to avoid an obstacle, then smoothly extends both arms back out into a steady level two-handed aim without stopping.",
    ),
    # 8. Semi-Auto Firing, Blowback Recoil Bracing & Eye-Line ADS (6)
    (
        "fire_stand_double_tap_recoil",
        "firing_recoil",
        "fire_stand_dtap",
        3.5,
        "A person standing in a balanced isosceles stance holds a handgun firmly with both hands raised to eye level, fires two controlled semi-auto shots with crisp wrist recoil absorption while keeping the left support hand locked tightly around the front of the handgun, and immediately settles back on target.",
    ),
    (
        "fire_crouch_bunker_peek",
        "firing_recoil",
        "fire_crouch_peek",
        4.0,
        "A person crouched low behind cover raises their torso slightly to peek over the barrier with both hands locked tightly on a handgun at eye level, absorbs two sharp firing recoil impulses without losing their left-hand support grip, then holds steady aim.",
    ),
    (
        "fire_walk_snapshot_recoil",
        "firing_recoil",
        "fire_walk_snap",
        4.0,
        "A person walking smoothly forward keeps a handgun locked in a rigid two-handed grip at eye level, fires two controlled shots while stepping smoothly to absorb recoil through both elbows and shoulders, keeping the muzzle level throughout.",
    ),
    (
        "fire_corner_pie_and_shoot",
        "firing_recoil",
        "fire_corner_pie",
        4.0,
        "A person sidesteps carefully around a blind corner with both hands locked firmly on a handgun, squares their shoulders to a target, fires two crisp shots absorbing the blowback kick with both wrists locked, and maintains a steady two-handed hold.",
    ),
    (
        "fire_far_ads_precision_hold",
        "firing_recoil",
        "fire_far_ads",
        3.5,
        "A person stands very still and raises a handgun cleanly up to eye level to look straight down the iron sights with both hands clamped tightly together, fires two steady long-range shots with minimal muzzle rise, and holds rock-steady aim.",
    ),
    (
        "fire_recoil_left_reclamp",
        "firing_recoil",
        "fire_reclamp",
        3.5,
        "A person firing a heavy handgun feels the slide blowback jolt both wrists slightly upward and rearward, immediately clamps their left support hand tighter around the trigger guard and drives both wrists back down to level eye-line aim.",
    ),
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_model(modelname="Kimodo-G1-RP-v1", device=device)
    converter = MujocoQposConverter(model.skeleton)

    manifest = []
    batch_size = 4
    pending = []
    for idx, (name, cat, arch, dur_s, prompt) in enumerate(CLIPS, 1):
        out_csv = OUT_DIR / f"{name}.csv"
        entry = {
            "id": idx,
            "name": name,
            "category": cat,
            "archetype": arch,
            "duration_s": dur_s,
            "n_frames": int(round(dur_s * model.fps)),
            "fps": float(model.fps),
            "prompt": prompt,
            "csv": str(out_csv.relative_to(REPO_ROOT)),
        }
        manifest.append(entry)
        if not out_csv.exists():
            pending.append((idx, entry, out_csv))

    print(
        f"Kimodo-G1 Bimanual Recovery Bank: {len(CLIPS)} total clips "
        f"({len(pending)} to generate, {len(CLIPS) - len(pending)} cached) on {device}",
        flush=True,
    )

    for b0 in range(0, len(pending), batch_size):
        batch = pending[b0 : b0 + batch_size]
        t1 = time.time()
        prompts = [e["prompt"] for _, e, _ in batch]
        num_frames = [e["n_frames"] for _, e, _ in batch]
        torch.manual_seed(500 + b0)
        with torch.no_grad():
            out = model(
                prompts=prompts,
                num_frames=num_frames,
                num_denoising_steps=50,
                post_processing=False,
            )
        # Kimodo returns batched tensors when len(prompts) > 1
        for bi, (idx, entry, out_csv) in enumerate(batch):
            if len(batch) == 1:
                sub_out = out
            else:
                sub_out = {
                    k: (v[bi : bi + 1, : entry["n_frames"]] if isinstance(v, torch.Tensor) else v)
                    for k, v in out.items()
                }
            qpos = converter.dict_to_qpos(sub_out, device)
            if qpos.ndim == 3:
                qpos = qpos[0]
            qpos = qpos[: entry["n_frames"]]
            converter.save_csv(qpos, str(out_csv))
            print(
                f"  [{idx:02d}/{len(CLIPS)}] {out_csv.name:34s} | {cat_str(entry)} | {qpos.shape[0]} frames",
                flush=True,
            )
        print(f"  Batch {b0 // batch_size + 1} done in {time.time() - t1:.1f}s", flush=True)

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"n_clips": len(manifest), "clips": manifest}, indent=2))
    print(f"Saved manifest -> {manifest_path} ({len(manifest)} clips in {time.time() - t0:.1f}s)", flush=True)


def cat_str(entry: dict) -> str:
    return f"{entry['category']}/{entry['archetype']}"


if __name__ == "__main__":
    main()
