#!/usr/bin/env python3
"""Render clean MP4 showcases of the raw native Unitree G1 Kimodo clips (Composite CQB + Aiming/Edge Cases).

Lets the user inspect the exact generated Kimodo-G1 motions directly in MuJoCo before training terrain-aware RL.
Outputs:
  - `.agents/kimodo_composite_showcase.mp4`   (12 representative clips across all 6 composite categories)
  - `.agents/kimodo_aiming_edge_showcase.mp4` (12 representative clips across all 8 aiming + edge-case categories)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.tactical_evasion.test_motionbricks_g1_combo import MANIFEST_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
COMP_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb"
AIM_DIR = REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases"


def _render_reel(clip_list: list[tuple[str, Path]], out_mp4: Path) -> None:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        g = spec.worldbody.add_geom()
        g.name = "floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [30, 30, 0.1]
        g.rgba = [0.20, 0.25, 0.30, 1.0]
    light = spec.worldbody.add_light()
    light.name = "sun"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [6.0, -6.0, 12.0]
    light.dir = [-0.2, 0.2, -1.0]
    light.diffuse = [0.95, 0.95, 0.95]

    model = spec.compile()
    data = mujoco.MjData(model)
    joint_names = list(json.loads(MANIFEST_PATH.read_text())["joint_names"])
    qadr = np.array([int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in joint_names])

    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.distance = 3.2
    cam.elevation = -16.0
    cam.azimuth = -115.0

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "960x540", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out_mp4)],
        stdin=subprocess.PIPE,
    )

    for label, path in clip_list:
        if not path.exists():
            continue
        arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
        for fi in range(len(arr)):
            data.qpos[0:3] = arr[fi, 0:3]
            data.qpos[3:7] = arr[fi, 3:7]
            data.qpos[qadr] = arr[fi, 7:36]
            mujoco.mj_forward(model, data)
            cam.lookat[:] = [float(arr[fi, 0]), float(arr[fi, 1]), 0.80]
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render().copy()
            im = Image.fromarray(rgb)
            ImageDraw.Draw(im).text((14, 12), f"{label}  f={fi:03d}/{len(arr)}", fill=(245, 248, 250))
            ffmpeg.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    renderer.close()
    print(f"[Showcase] Rendered {len(clip_list)} clips -> {out_mp4}", flush=True)


def main() -> None:
    comp_clips = [
        ("tall_wall / sprint_brake_peek_L", COMP_DIR / "tall_wall_seq" / "tall_sprint_brake_peek_L_bound_s0.csv"),
        ("tall_wall / pie_corner_R_evade",  COMP_DIR / "tall_wall_seq" / "tall_pie_corner_R_evade_s0.csv"),
        ("waist_wall / crouch_run_popup",   COMP_DIR / "waist_wall_seq" / "waist_crouch_run_popup_duck_bound_s0.csv"),
        ("waist_wall / duck_run_zigzag",    COMP_DIR / "waist_wall_seq" / "waist_duck_run_zigzag_cover_s0.csv"),
        ("low_wct / sprint_slide_kneel",    COMP_DIR / "low_barrier_wct" / "wct_sprint_slide_kneel_aim_go_L_s0.csv"),
        ("low_wct / dive_roll_recover",     COMP_DIR / "low_barrier_wct" / "wct_dive_roll_recover_aim_s0.csv"),
        ("low_wct / hurdle_low_barrier",    COMP_DIR / "low_barrier_wct" / "wct_hurdle_low_barrier_land_aim_s0.csv"),
        ("shoot_evade / duck_lunge_L",      COMP_DIR / "shoot_evade_seq" / "advance_2h_duck_lunge_L_continue_s0.csv"),
        ("wct_parkour / wall_bank_cut_L",   COMP_DIR / "wct_parkour_seq" / "wct_wall_bank_cut_L_sprint_s0.csv"),
        ("wct_parkour / 1h_post_vault",     COMP_DIR / "wct_parkour_seq" / "wct_1h_post_vault_2h_aim_s0.csv"),
        ("cross_height / tall_to_waist",    COMP_DIR / "cross_height_seq" / "tall_to_waist_cover_bound_L_s0.csv"),
        ("cross_height / full_assault",     COMP_DIR / "cross_height_seq" / "full_cqb_assault_chain_s0.csv"),
    ]
    _render_reel(comp_clips, REPO_ROOT / ".agents" / "kimodo_composite_showcase.mp4")

    aim_clips = [
        ("aim_sweeps / L_to_R_standing",    AIM_DIR / "aim_sweeps" / "aim_sweep_L_to_R_standing_s0.csv"),
        ("aim_sweeps / snap_3pt_crouch",    AIM_DIR / "aim_sweeps" / "aim_snap_targets_3pt_crouch_s0.csv"),
        ("aim_elev / high_platform_up35",   AIM_DIR / "aim_elevation" / "aim_high_platform_up_35_s0.csv"),
        ("aim_elev / low_platform_down35",  AIM_DIR / "aim_elevation" / "aim_low_platform_down_35_s0.csv"),
        ("aim_present / tuck_to_2h_fast",   AIM_DIR / "aim_present_recoil" / "present_tuck_to_2h_fast_s0.csv"),
        ("aim_present / recoil_moving_fwd", AIM_DIR / "aim_present_recoil" / "recoil_2h_burst_moving_fwd_s0.csv"),
        ("fall_getup / supine_to_2h",       AIM_DIR / "fall_getup" / "getup_supine_to_2h_stand_s0.csv"),
        ("stumble / push_lat_L_catch",      AIM_DIR / "stumble_recover" / "push_lateral_L_cross_step_s0.csv"),
        ("flank_180 / sprint_spin_180L",    AIM_DIR / "flank_180_turns" / "sprint_brake_spin_180L_2h_s0.csv"),
        ("tight_gap / blade_squeeze_L",     AIM_DIR / "tight_gap_blade" / "blade_squeeze_L_tuck_unfold_s0.csv"),
        ("deep_lean / cover_lean_L",        AIM_DIR / "deep_lean_eyes_up" / "deep_cover_lean_L_feet_planted_s0.csv"),
        ("eyes_up / crouch_run_scan",       AIM_DIR / "deep_lean_eyes_up" / "eyes_up_crouch_run_scan_s0.csv"),
    ]
    _render_reel(aim_clips, REPO_ROOT / ".agents" / "kimodo_aiming_edge_showcase.mp4")


if __name__ == "__main__":
    main()
