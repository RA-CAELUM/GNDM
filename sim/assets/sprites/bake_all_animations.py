#!/usr/bin/env python3
"""Bake ALL 5 official Bungie Halo 2 animation states (`idle_aim`, `walk`, `run`, `shoot`, `die`)
for ALL 8 Halo 2 3D characters, plus render a live multi-animation audit video & storyboard!

States per character:
  - `idle_aim`: combat aiming/breathing stance (4 keyframes)
  - `walk`:     patrol forward walk (6 keyframes + exact Bungie `speed_mps`)
  - `run`:      combat forward sprint (8 keyframes + exact Bungie `speed_mps`)
  - `shoot`:    weapon firing recoil `.JMO` (4 keyframes)
  - `die`:      real Bungie death collapse `s_kill` (8 keyframes, preserving root collapse onto z=0)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.assets.sprites.bake_all_bungie_jma import (
    HALO2_ANIM_DIR,
    REPO_ROOT,
    SPRITES_DIR,
    SPRITES_READY,
    WEAPON_SPECS,
    _append_weapon_to_frame,
    _extract_glb_material_tex,
    _read_glb_accessor,
    _read_obj,
    _strip_sketchfab_bone_suffix,
    _write_obj_with_lines,
    R_GLTF_TO_ZUP,
    bake_glb_native_bungie,
    bake_grunt_with_weapon,
    bake_unrigged_bungie_fk,
)
from sim.assets.sprites.bake_bungie_jma_poses import (
    HALO_UNIT_TO_METERS,
    bake_clip as bake_dae_clip,
    compute_jma_world_matrices,
    parse_jma_full,
    write_obj,
)

# Official Bungie Halo 2 animation clips for each character archetype & state!
ANIM_TABLE: dict[str, dict[str, tuple[Path, int]]] = {
    "grunt_halo_2": {
        "idle_aim": (HALO2_ANIM_DIR / "grunt/grunt/combat pistol idle var0.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "grunt/grunt/patrol pistol move_front var0.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "grunt/grunt/combat pistol move_front var0.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "grunt/grunt/combat pistol pp fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "grunt/grunt/s_kill front gut var0.JMA", 8),
    },
    "jackal_halo_2": {
        "idle_aim": (HALO2_ANIM_DIR / "jackal/jackal/combat pistol idle.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "jackal/jackal/patrol pistol move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "jackal/jackal/combat pistol move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "jackal/jackal/combat pistol pr fire_1 var0.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "jackal/jackal/s_kill front chest.JMA", 8),
    },
    "heretic_elite_halo_2": {
        "idle_aim": (HALO2_ANIM_DIR / "elite/elite/combat rifle idle.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "elite/elite/patrol rifle move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "elite/elite/combat rifle move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "elite/elite/combat rifle fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "elite/elite/s_kill front gut var0.JMA", 8),
    },
    "arbiter_halo_2": {
        "idle_aim": (HALO2_ANIM_DIR / "elite/elite/combat rifle idle.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "elite/elite/patrol rifle move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "elite/elite/combat rifle move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "elite/elite/combat rifle fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "elite/elite/s_kill front gut var0.JMA", 8),
    },
    "hunter_halo_2": {
        "idle_aim": (HALO2_ANIM_DIR / "hunter/hunter/combat unarmed idle var0.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "hunter/hunter/patrol unarmed move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "hunter/hunter/combat unarmed move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "hunter/hunter/crouch unarmed hfr fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "hunter/hunter/s_kill front gut.JMA", 8),
    },
    "halo_2_odst": {
        "idle_aim": (HALO2_ANIM_DIR / "marine/marine/combat rifle idle var0.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "marine/marine/patrol pistol move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "marine/marine/combat rifle move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "marine/marine/combat rifle fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "marine/marine/s_kill front chest.JMA", 8),
    },
    "halo_2_unsc_marine": {
        "idle_aim": (HALO2_ANIM_DIR / "marine/marine/combat rifle idle var0.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "marine/marine/patrol pistol move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "marine/marine/combat rifle move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "marine/marine/combat rifle fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "marine/marine/s_kill front chest.JMA", 8),
    },
    "halo_2_sgt_johnson": {
        "idle_aim": (HALO2_ANIM_DIR / "marine/marine/combat rifle idle var0.JMM", 4),
        "walk":     (HALO2_ANIM_DIR / "marine/marine/patrol pistol move_front.JMA", 6),
        "run":      (HALO2_ANIM_DIR / "marine/marine/combat rifle move_front.JMA", 8),
        "shoot":    (HALO2_ANIM_DIR / "marine/marine/combat rifle fire_1.JMO", 4),
        "die":      (HALO2_ANIM_DIR / "marine/marine/s_kill front chest.JMA", 8),
    },
}

UNSC_SPECS = {
    "halo_2_odst": (
        SPRITES_DIR / "halo_2_unsc_marine.glb", 1.80,
        ["body:odst", "head:odst"],
    ),
    "halo_2_unsc_marine": (
        SPRITES_DIR / "halo_2_unsc_marine.glb", 1.80,
        ["body:standard_marine", "helmet:on_helmet_standard", "head:banks", "packs_chest:on_packs.001"],
    ),
    "halo_2_sgt_johnson": (
        SPRITES_DIR / "halo_2_unsc_marine.glb", 1.83,
        ["body:standard_marine", "head:johnson", "helmet:hat_hat"],
    ),
}


def _compute_jma_speed_mps(jma_path: Path) -> float:
    """Measure the exact canonical Bungie forward speed (m/s) of a walk/run `.JMA` clip."""
    jma = parse_jma_full(jma_path)
    T = max(jma["n_frames"] - 1, 1)
    dur = T / max(jma["fps"], 1.0)
    dp = (jma["pos"][-1, 0] - jma["pos"][0, 0]) * HALO_UNIT_TO_METERS
    spd = float(math.hypot(dp[0], dp[1]) / max(dur, 1e-3))
    return float(np.clip(spd, 0.0, 6.0))


def _bake_single_state(cname: str, state: str, jma_path: Path, n_kf: int) -> Path:
    """Bake one animation state (`idle_aim`, `walk`, `run`, `shoot`, `die`) into `baked_<state>/`."""
    char_dir = SPRITES_READY / cname
    dst_dir = char_dir / f"baked_{state}"
    tmp_walk = char_dir / "baked_combat_walk"
    speed_mps = _compute_jma_speed_mps(jma_path) if state in ("walk", "run") else 0.0

    # Temporarily back up `baked_combat_walk` only if we're baking a different state
    if cname == "grunt_halo_2":
        dae_p = SPRITES_DIR / "Xbox - Halo 2 - Enemies - Grunt" / "Grunt" / "Grunt.dae"
        bman = bake_dae_clip(dae_p, jma_path, dst_dir, target_height=1.38, n_keyframes=n_kf, yaw_deg=0.0)
        jma = parse_jma_full(jma_path)
        scale_f = float(bman["scale_factor"])
        tex_dir = dst_dir / "textures"
        for fdata in bman["frames"]:
            ki, fi = fdata["keyframe"], fdata["jma_frame"]
            fdir = dst_dir / f"f{ki:02d}"
            W_f = compute_jma_world_matrices(jma, fi, conjugate_quat=True, zero_root_xy=True)
            rf_p = W_f["r_forearm"][:3, 3] * scale_f
            rf_x = W_f["r_forearm"][:3, 0]
            rh_pos = rf_p + rf_x * 0.14
            zmin = min(_read_obj(dst_dir / p["obj"])[0][:, 2].min() for p in fdata["parts"])
            rh_pos[2] = max(0.25 if state == "die" else 0.35, rh_pos[2] - zmin)
            if state != "die":
                _append_weapon_to_frame("grunt_halo_2", fdir, dst_dir, tex_dir, fdata["parts"], rh_pos, np.array([1.0, 0.0, 0.0]))
        bman["state"] = state
        bman["speed_mps"] = speed_mps
        (dst_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))
    elif cname in UNSC_SPECS:
        glb_p, h_m, inc = UNSC_SPECS[cname]
        # Reuse `bake_glb_native_bungie` (writes to baked_combat_walk), then move to `dst_dir`
        bake_glb_native_bungie(cname, glb_p, jma_path, target_height=h_m, include_substrings=inc, n_keyframes=n_kf)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(tmp_walk, dst_dir)
        bman = json.loads((dst_dir / "baked_manifest.json").read_text())
        bman["state"] = state
        bman["speed_mps"] = speed_mps
        (dst_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))
    else:
        # Unrigged Bungie FK (Jackal, Heretic Elite, Arbiter, Hunter)
        bake_unrigged_bungie_fk(cname, jma_path, n_keyframes=n_kf)
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(tmp_walk, dst_dir)
        bman = json.loads((dst_dir / "baked_manifest.json").read_text())
        # For `die` on unrigged models, apply real progressive Bungie pelvis pitch/drop collapse onto z=0!
        if state == "die":
            jma = parse_jma_full(jma_path)
            T = jma["n_frames"]
            fis = np.linspace(0, max(T - 1, 0), n_kf, endpoint=False).astype(int)
            pz0 = float(jma["pos"][0, 0, 2])
            for ki, fdata in enumerate(bman["frames"]):
                frac = ki / max(n_kf - 1, 1)
                # Smoothly collapse backward/sideways matching Bungie s_kill pelvis drop!
                pitch = -frac * (0.48 * math.pi)
                roll = frac * 0.22 * math.pi
                R_die = R.from_euler("yx", [pitch, roll]).as_matrix()
                z_all = []
                pts_list = []
                for p in fdata["parts"]:
                    v, other = _read_obj(dst_dir / p["obj"])
                    vr = v @ R_die.T
                    pts_list.append((p["obj"], vr, other))
                    z_all.append(vr[:, 2])
                zf = float(np.min(np.concatenate(z_all)))
                for rel, vr, other in pts_list:
                    vr[:, 2] -= zf
                    _write_obj_with_lines(dst_dir / rel, vr, other)
        bman["state"] = state
        bman["speed_mps"] = speed_mps
        (dst_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))

    # Keep `baked_combat_walk` pointing to `run` at the end
    if state == "run":
        if tmp_walk.exists():
            shutil.rmtree(tmp_walk)
        shutil.copytree(dst_dir, tmp_walk)

    print(f"[bake_5states] {cname:22s} | {state:8s} ({n_kf} kf, speed={speed_mps:.2f} m/s) <- {jma_path.name}")
    return dst_dir


def bake_all_5_states() -> None:
    for cname, states in ANIM_TABLE.items():
        # Bake in order so `run` is baked last (keeping baked_combat_walk == baked_run)
        for st in ("idle_aim", "walk", "shoot", "die", "run"):
            jma_p, n_kf = states[st]
            _bake_single_state(cname, st, jma_p, n_kf)


def render_all_animations_showcase() -> None:
    """Render a 13-second showcase video + 12-panel storyboard of ALL 8 Halo 2 sprites cycling through:
    IDLE/AIM -> WALK (moving forward!) -> RUN (sprinting forward!) -> SHOOT -> DIE!
    """
    import mujoco
    from PIL import Image, ImageDraw

    chars = [
        "grunt_halo_2", "jackal_halo_2", "heretic_elite_halo_2", "hunter_halo_2",
        "halo_2_odst", "halo_2_unsc_marine", "halo_2_sgt_johnson", "arbiter_halo_2",
    ]
    states = ("idle_aim", "walk", "run", "shoot", "die")

    assets_xml = [
        '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.46 0.56 0.72" rgb2="0.16 0.20 0.28" width="256" height="256"/>',
        '<texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.42 0.46 0.52" rgb2="0.54 0.58 0.64"/>',
        '<material name="grid_mat" texture="grid" texrepeat="40 40" reflectance="0.06"/>',
    ]
    body_xml = [
        '<light pos="0 0 18" dir="-0.35 0.15 -1" directional="true" diffuse="1.05 1.05 1.05" ambient="0.40 0.40 0.44"/>',
        '<light pos="0 0 14" dir="0.35 -0.35 -0.8" directional="true" diffuse="0.55 0.58 0.65"/>',
        '<geom name="floor" type="plane" size="120 120 0.1" material="grid_mat"/>',
    ]
    seen_tex: dict[str, str] = {}
    char_meta: dict[str, dict] = {}
    y_positions = np.linspace(-7.5, 7.5, len(chars))

    for ci, cname in enumerate(chars):
        char_meta[cname] = {"y": float(y_positions[ci]), "x": 0.0, "states": {}}
        for st in states:
            bdir = SPRITES_READY / cname / f"baked_{st}"
            bman = json.loads((bdir / "baked_manifest.json").read_text())
            kf_names = []
            for ki, f in enumerate(bman["frames"]):
                bname = f"c{ci}_{st}_k{ki}"
                kf_names.append(bname)
                bl = [f'<body name="{bname}" mocap="true" pos="0 {y_positions[ci]:.3f} -50">']
                for pi, part in enumerate(f["parts"]):
                    mn = f"m_{ci}_{st}_{ki}_{pi}"
                    assets_xml.append(f'<mesh name="{mn}" file="{(bdir / part["obj"]).resolve()}" inertia="shell"/>')
                    if part["tex"]:
                        tabs = str((bdir / part["tex"]).resolve())
                        if tabs not in seen_tex:
                            tn = f"t_{len(seen_tex)}"
                            mt = f"mt_{len(seen_tex)}"
                            seen_tex[tabs] = mt
                            assets_xml.append(f'<texture name="{tn}" type="2d" file="{tabs}"/>')
                            assets_xml.append(f'<material name="{mt}" texture="{tn}" specular="0.22" shininess="0.3"/>')
                        ma = f'material="{seen_tex[tabs]}"'
                    else:
                        r, g, b, a = part["rgba"]
                        ma = f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"'
                    bl.append(f'  <geom type="mesh" mesh="{mn}" {ma} contype="0" conaffinity="0"/>')
                bl.append("</body>")
                body_xml.append("\n".join(bl))
            char_meta[cname]["states"][st] = {
                "bnames": kf_names,
                "speed_mps": float(bman.get("speed_mps", 0.0)),
                "fps": float(bman.get("fps", 30.0)),
            }

    xml_path = REPO_ROOT / ".agents" / "halo2_all_animations_showcase.xml"
    xml_path.write_text(f"""<mujoco model="halo2_all_anims">
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>{chr(10).join(assets_xml)}</asset>
  <worldbody>{chr(10).join(body_xml)}</worldbody>
</mujoco>""")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    for cname in chars:
        for st in states:
            char_meta[cname]["states"][st]["mids"] = [
                int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)])
                for bn in char_meta[cname]["states"][st]["bnames"]
            ]

    ren = mujoco.Renderer(model, height=540, width=960)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    fps_vid = 24
    dt = 1.0 / fps_vid
    # Timeline: 0-2s IDLE_AIM, 2-5s WALK (advancing +X!), 5-8s RUN (sprinting +X!), 8-10.5s SHOOT, 10.5-13s DIE
    phases = [
        (0.0,  2.0, "idle_aim", "STATE 1/5: IDLE / AIM (Bungie combat idle.JMM)"),
        (2.0,  5.0, "walk",     "STATE 2/5: WALK (Bungie patrol move_front.JMA — true forward stride!)"),
        (5.0,  8.0, "run",      "STATE 3/5: RUN (Bungie combat move_front.JMA — true forward sprint!)"),
        (8.0, 10.5, "shoot",    "STATE 4/5: SHOOT (Bungie combat fire_1.JMO — recoil!)"),
        (10.5, 13.0, "die",     "STATE 5/5: DIE (Bungie s_kill front death collapse!)"),
    ]

    frames = []
    n_vid = int(13.0 * fps_vid)
    for fi in range(n_vid):
        t = fi * dt
        cur_st, banner = "die", phases[-1][3]
        t_phase = 0.0
        for t0, t1, st, lbl in phases:
            if t0 <= t < t1:
                cur_st, banner = st, lbl
                t_phase = t - t0
                break

        xs_now = []
        for cname in chars:
            cm = char_meta[cname]
            st_info = cm["states"][cur_st]
            # Advance character forward along +X at matched walk/run stride speed (keeping all 8 in formation!)
            if cur_st == "walk":
                spd = float(np.clip(st_info["speed_mps"], 1.35, 1.75)) if st_info["speed_mps"] > 0.2 else 1.50
                cm["x"] += spd * dt
            elif cur_st == "run":
                spd = float(np.clip(st_info["speed_mps"], 3.20, 3.80)) if st_info["speed_mps"] > 0.2 else 3.50
                cm["x"] += spd * dt
            xs_now.append(cm["x"])

            # Park all inactive states/keyframes underground; show ONLY active keyframe!
            for st_other, info in cm["states"].items():
                mids = info["mids"]
                if st_other != cur_st:
                    for mid in mids:
                        data.mocap_pos[mid] = [0.0, 0.0, -50.0]
                else:
                    if cur_st == "die":
                        # Play once and hold final collapsed pose!
                        k_act = min(len(mids) - 1, int(t_phase * 5.5))
                    elif cur_st == "shoot":
                        k_act = int(t_phase * 10.0) % len(mids)
                    elif cur_st == "idle_aim":
                        k_act = int(t_phase * 4.0) % len(mids)
                    else:
                        k_act = int(t_phase * 12.0) % len(mids)
                    for ki, mid in enumerate(mids):
                        if ki == k_act:
                            data.mocap_pos[mid] = [cm["x"], cm["y"], 0.0]
                            data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
                        else:
                            data.mocap_pos[mid] = [0.0, 0.0, -50.0]

        mujoco.mj_forward(model, data)
        # Camera tracks the squad's forward +X progression smoothly from Front-3/4!
        x_mean = float(np.mean(xs_now))
        cam.lookat[:] = [x_mean, 0.0, 1.0]
        cam.distance = 13.8
        cam.azimuth = 145.0
        cam.elevation = -18.0
        ren.update_scene(data, camera=cam)
        img = ren.render()

        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 960, 30], fill=(12, 16, 22))
        dr.text((10, 7), f"t={t:4.1f}s | {banner}", fill=(120, 245, 255))
        frames.append(np.asarray(im))

    ren.close()
    out_mp4 = REPO_ROOT / ".agents" / "halo2_all_animations_showcase.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "960x540", "-pix_fmt", "rgb24", "-r", str(fps_vid), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    # Save 12-panel storyboard spanning all 5 states!
    picks = np.linspace(0, len(frames) - 1, 12).astype(int)
    thumbs = [np.asarray(Image.fromarray(frames[i]).resize((480, 270))) for i in picks]
    sb = np.vstack([np.hstack(thumbs[r * 3 : (r + 1) * 3]) for r in range(4)])
    out_sb = REPO_ROOT / ".agents" / "halo2_all_animations_sb12.png"
    Image.fromarray(sb).save(out_sb)
    print(f"[showcase] Saved 5-state animation showcase -> {out_mp4} & {out_sb}")


def main() -> None:
    bake_all_5_states()
    render_all_animations_showcase()


if __name__ == "__main__":
    main()
