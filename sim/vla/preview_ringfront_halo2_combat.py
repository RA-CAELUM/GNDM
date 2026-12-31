#!/usr/bin/env python3
"""Live Campaign Combat Preview: 31-DOF Unitree G1+ vs Moving 3D Halo 2 Enemies in `ringfront` Maps.

Features:
  - Grafts Unitree G1+ (29-DOF body + 2-DOF neck + 24-DOF CoACD Inspire hands + freejoint Halo Magnum)
    directly into any `sim/mjcf/scenes/ringfront/*.xml` campaign map (ZERO welds, ZERO cheat forces!).
  - Spawns moving, strafing, texture-preserved 3D Halo 2 NPCs (`grunt`, `jackal`, `heretic_elite`,
    `hunter` [HOSTILE] vs. `marine`, `odst`, `arbiter` [FRIENDLY]) with Halo 2 weapons.
  - Live glowing Covenant plasma return fire with real `mj_ray` cover occlusion (`cover_blocks` metric).
  - Canonical Halo 2 Master Chief Shield (70) & Health (45) + Halo 2 weapon damage (HUD readout ONLY —
    ZERO unrealistic glowing shield bubble around G1+!).
  - Demonstrates all 3 Magnum fire modes (SEMI-AUTO, 3-ROUND BURST, FULL-AUTO) with real 41 mm
    blowback slide recoil and glowing muzzle flash.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import Halo2TacticalBot, MuJoCoNavGrid
from sim.vla.halo2_combat_mechanics import HALO2_WEAPONS, Halo2Vitality
from sim.vla.halo2_ragdoll import Halo2Ragdoll
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
RINGFRONT_DIR = REPO_ROOT / "sim" / "mjcf" / "scenes" / "ringfront"
SPRITES_READY = REPO_ROOT / "sim" / "assets" / "sprites" / "mujoco_ready"
MAX_BOLTS = 16

# Lore-accurate Halo 2 projectile appearance & speed per weapon
LORE_PROJECTILE_STYLE: dict[str, dict] = {
    "weaponscovenantplasma_pistol": {"rgba": [0.35, 1.00, 0.18, 0.98], "size": [0.16, 0.06, 0.06], "speed": 22.0, "rof_cd": 0.65},
    "weaponscovenantcarbine":       {"rgba": [0.22, 1.00, 0.45, 0.98], "size": [0.28, 0.035, 0.035], "speed": 42.0, "rof_cd": 0.42},
    "weaponscovenantplasma_rifle":  {"rgba": [0.15, 0.78, 1.00, 0.98], "size": [0.18, 0.055, 0.055], "speed": 26.0, "rof_cd": 0.32},
    "hunter_fuel_rod":              {"rgba": [0.18, 1.00, 0.25, 1.00], "size": [0.26, 0.11, 0.11], "speed": 20.0, "rof_cd": 1.35},
    "weaponshumansmg":              {"rgba": [1.00, 0.82, 0.28, 0.95], "size": [0.22, 0.025, 0.025], "speed": 52.0, "rof_cd": 0.28},
    "weaponshumanbattle_rifle":     {"rgba": [1.00, 0.86, 0.35, 0.95], "size": [0.28, 0.028, 0.028], "speed": 58.0, "rof_cd": 0.55},
}


def _zquat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def _label(img: np.ndarray, text: str, bar_color=(14, 16, 22)) -> np.ndarray:
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([(0, 0), (img.shape[1], 22)], fill=bar_color)
    dr.text((8, 4), text, fill=(242, 236, 218))
    return np.asarray(im)


def build_ringfront_combat_xml(map_name: str, npc_specs: list[dict]) -> Path:
    """Merge a `ringfront` campaign map + G1+ Inspire Magnum robot + mocap Halo 2 3D NPCs + plasma bolts."""
    # 1. Build clean G1+ Inspire Magnum XML (no arena walls/bunkers)
    robot_xml, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    r_root = ET.parse(robot_xml).getroot()
    r_asset = r_root.find("asset")
    r_wb = r_root.find("worldbody")

    # Strip default arena boundary rails, ALL floor planes (including g1_pl.xml's 2nd <worldbody>!), and sun light!
    for wb_el in r_root.findall("worldbody"):
        for g in list(wb_el.findall("geom")):
            gn = g.attrib.get("name", "")
            if g.attrib.get("type") == "plane" or "floor" in gn.lower() or gn in ("wall_north", "wall_south", "wall_west", "wall_east"):
                wb_el.remove(g)
        for l in list(wb_el.findall("light")):
            wb_el.remove(l)

    # 2. Load ringfront campaign map XML and resolve relative texture paths
    map_xml = RINGFRONT_DIR / f"{map_name}.xml"
    m_root = ET.parse(map_xml).getroot()
    m_asset = m_root.find("asset")
    m_wb = m_root.find("worldbody")
    for g in list(m_wb.findall("geom")):
        if g.attrib.get("name") == "floor":
            g.attrib["name"] = "ringfront_floor"

    # Copy visual & statistic settings from map (ensures authentic map skybox, lighting, AND proper fog scale!)
    for tag_name in ("statistic", "visual"):
        m_el = m_root.find(tag_name)
        r_el = r_root.find(tag_name)
        if m_el is not None:
            if r_el is not None:
                r_root.remove(r_el)
            ec = copy.deepcopy(m_el)
            if tag_name == "visual":
                mp = ec.find("map")
                if mp is not None:
                    mp.attrib["fogstart"] = "2.5"
                    mp.attrib["fogend"] = "6.5"
            r_root.insert(0, ec)

    existing_assets = {(el.tag, el.attrib.get("name", "")) for el in r_asset}
    for el in list(m_asset):
        key = (el.tag, el.attrib.get("name", ""))
        if key in existing_assets:
            continue
        ec = copy.deepcopy(el)
        if "file" in ec.attrib and not Path(ec.attrib["file"]).is_absolute():
            ec.attrib["file"] = str((RINGFRONT_DIR / ec.attrib["file"]).resolve())
        r_asset.append(ec)
        existing_assets.add(key)

    # Copy all map worldbody geoms, lights, and bodies (ensuring collidable map geoms collide with all layers!)
    for el in list(m_wb):
        ec = copy.deepcopy(el)
        for g in ec.iter("geom"):
            if g.attrib.get("contype") != "0":
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "15"
        r_wb.append(ec)

    # 3. Add 3D Halo 2 NPCs:
    #    - Characters with native Bungie `.dae` + `.JMA` LBS baked keyframes (`baked_combat_walk/baked_manifest.json`)
    #      render smooth, zero-seam Bungie skeletal animation frames!
    #    - Unrigged Sketchfab `.glb` models render as clean, intact, seamless 3D meshes (NO plane-slicing!).
    man = json.loads((SPRITES_READY / "manifest.json").read_text())
    added_meshes: set[str] = set()
    added_tex: dict[str, str] = {}

    def _ensure_mat(tex_abs: Path | None, rgba: list[float], mat_key: str) -> str:
        if tex_abs is not None:
            tkey = str(tex_abs.resolve())
            if tkey not in added_tex:
                idx_t = len(added_tex)
                tn = f"h2_tex_{idx_t}"
                mn = f"h2_mat_{idx_t}"
                ET.SubElement(r_asset, "texture", name=tn, type="2d", file=tkey)
                ET.SubElement(r_asset, "material", name=mn, texture=tn, rgba="1 1 1 1", specular="0.24", shininess="0.32")
                added_tex[tkey] = mn
            return added_tex[tkey]
        if mat_key not in added_tex:
            ET.SubElement(r_asset, "material", name=mat_key, rgba=" ".join(f"{v:.3f}" for v in rgba))
            added_tex[mat_key] = mat_key
        return added_tex[mat_key]

    for idx, spec in enumerate(npc_specs):
        cname = spec["char"]
        cinfo = man["characters"][cname]
        sx, sy, sz = cinfo["size_xyz"]
        baked_dir = SPRITES_READY / cname / "baked_combat_walk"
        baked_json = baked_dir / "baked_manifest.json"

        # Root mocap body holds the raycast hitbox + lore-accurate Halo 2 weapon
        npc_b = ET.SubElement(
            r_wb, "body", name=f"npc_{idx}", mocap="true",
            pos=f"{spec['pos'][0]:.3f} {spec['pos'][1]:.3f} 0.000",
        )
        ET.SubElement(
            npc_b, "geom", name=f"npc_hb_{idx}", type="box",
            pos=f"0.0 0.0 {0.5 * sz:.3f}", size=f"{max(0.28, 0.35*sx):.3f} {max(0.32, 0.38*sy):.3f} {0.48 * sz:.3f}",
            rgba="0.3 0.3 0.3 0.005", contype="0", conaffinity="0",
        )

        # Load ALL 5 Bungie animation states (`idle_aim`, `walk`, `run`, `shoot`, `die`) when baked!
        anim_states = ("idle_aim", "walk", "run", "shoot", "die")
        has_5states = all((SPRITES_READY / cname / f"baked_{st}" / "baked_manifest.json").exists() for st in anim_states)
        if has_5states:
            for st in anim_states:
                bdir = SPRITES_READY / cname / f"baked_{st}"
                bman = json.loads((bdir / "baked_manifest.json").read_text())
                for ki, fdata in enumerate(bman["frames"]):
                    kf_b = ET.SubElement(
                        r_wb, "body", name=f"npc_{idx}_{st}_kf{ki}", mocap="true",
                        pos=f"{spec['pos'][0]:.3f} {spec['pos'][1]:.3f} {0.0 if (st == 'idle_aim' and ki == 0) else -50.0:.3f}",
                    )
                    for pi, p in enumerate(fdata["parts"]):
                        mn = f"h2b_{cname}_{st}_k{ki}_m{pi}"
                        if mn not in added_meshes:
                            ET.SubElement(r_asset, "mesh", name=mn, file=str((bdir / p["obj"]).resolve()), inertia="shell")
                            added_meshes.add(mn)
                        tex_p = (bdir / p["tex"]) if p["tex"] else None
                        mat_name = _ensure_mat(tex_p, p["rgba"], f"h2b_{cname}_{st}_mat_{pi}")
                        ET.SubElement(kf_b, "geom", type="mesh", mesh=mn, material=mat_name, contype="0", conaffinity="0")
        elif baked_json.exists():
            bman = json.loads(baked_json.read_text())
            for ki, fdata in enumerate(bman["frames"]):
                kf_b = ET.SubElement(
                    r_wb, "body", name=f"npc_{idx}_kf{ki}", mocap="true",
                    pos=f"{spec['pos'][0]:.3f} {spec['pos'][1]:.3f} {0.0 if ki == 0 else -50.0:.3f}",
                )
                for pi, p in enumerate(fdata["parts"]):
                    mn = f"h2b_{cname}_k{ki}_m{pi}"
                    if mn not in added_meshes:
                        ET.SubElement(r_asset, "mesh", name=mn, file=str((baked_dir / p["obj"]).resolve()), inertia="shell")
                        added_meshes.add(mn)
                    tex_p = (baked_dir / p["tex"]) if p["tex"] else None
                    mat_name = _ensure_mat(tex_p, p["rgba"], f"h2b_{cname}_mat_{pi}")
                    ET.SubElement(kf_b, "geom", type="mesh", mesh=mn, material=mat_name, contype="0", conaffinity="0")
        else:
            # Clean, intact, seamless 3D mesh directly from `mujoco_ready/<cname>/part_XX.obj`
            for pi, p in enumerate(cinfo["parts"]):
                mn = f"h2_{cname}_m{pi}"
                if mn not in added_meshes:
                    ET.SubElement(r_asset, "mesh", name=mn, file=str((SPRITES_READY / cname / p["obj"]).resolve()), inertia="shell")
                    added_meshes.add(mn)
                tex_p = (SPRITES_READY / cname / p["tex"]) if p["tex"] else None
                mat_name = _ensure_mat(tex_p, p["rgba"], f"h2_{cname}_mat_{pi}")
                ET.SubElement(npc_b, "geom", type="mesh", mesh=mn, material=mat_name, contype="0", conaffinity="0")

        # Attach lore-accurate Halo 2 weapon ONLY for un-baked static meshes (baked Bungie keyframes already hold their weapon in hand!)
        wname = cinfo.get("weapon")
        if (not has_5states) and (not baked_json.exists()) and wname and wname in man["weapons"]:
            winfo = man["weapons"][wname]
            wx = 0.34 if cname == "grunt_halo_2" else 0.38
            wy = -0.18 if cname == "grunt_halo_2" else -0.14
            wz = sz * (0.46 if cname == "grunt_halo_2" else 0.62)
            wb_el = ET.SubElement(npc_b, "body", name=f"npc_{idx}_wpn", pos=f"{wx:.2f} {wy:.2f} {wz:.2f}")
            for pi, p in enumerate(winfo["parts"]):
                mn = f"h2w_{wname}_m{pi}"
                if mn not in added_meshes:
                    ET.SubElement(r_asset, "mesh", name=mn, file=str((SPRITES_READY / wname / p["obj"]).resolve()), inertia="shell")
                    added_meshes.add(mn)
                tex_p = (SPRITES_READY / wname / p["tex"]) if p["tex"] else None
                mat_name = _ensure_mat(tex_p, p["rgba"], f"h2w_{wname}_mat_{pi}")
                ET.SubElement(wb_el, "geom", type="mesh", mesh=mn, material=mat_name, contype="0", conaffinity="0")

    # 4. Add lore-accurate Halo 2 projectile pool (dynamically styled per weapon via geom_rgba & geom_size!)
    for bi in range(MAX_BOLTS):
        bb = ET.SubElement(r_wb, "body", name=f"bolt_{bi}", mocap="true", pos="0 0 -10")
        ET.SubElement(
            bb, "geom", name=f"bolt_g_{bi}", type="ellipsoid",
            size="0.18 0.06 0.06", rgba="0.30 1.0 0.18 0.98",
            contype="0", conaffinity="0",
        )

    out_xml = REPO_ROOT / ".agents" / f"ringfront_{map_name}_halo2_combat.xml"
    out_xml.write_text(ET.tostring(r_root, encoding="unicode"))
    return out_xml


def run_preview(map_name: str = "hoarfrost") -> None:
    # Spawn G1+ in clear snowfield lane facing the Grunt, ODST, Heretic Elite, Marine, and Hunter!
    npc_specs = [
        {"char": "grunt_halo_2",         "hostile": True,  "pos": [-5.2, -0.5], "patrol_amp": 1.2, "fire_mode": "SEMI",  "wpn": "weaponscovenantplasma_pistol"},
        {"char": "halo_2_odst",          "hostile": False, "pos": [-3.0,  3.2], "patrol_amp": 0.6, "fire_mode": "HOLD",  "wpn": "weaponshumansmg"},
        {"char": "heretic_elite_halo_2", "hostile": True,  "pos": [ 0.5, -1.2], "patrol_amp": 1.6, "fire_mode": "BURST", "wpn": "weaponscovenantcarbine"},
        {"char": "halo_2_unsc_marine",   "hostile": False, "pos": [ 2.5,  3.5], "patrol_amp": 0.5, "fire_mode": "HOLD",  "wpn": "weaponshumanbattle_rifle"},
        {"char": "hunter_halo_2",        "hostile": True,  "pos": [ 5.5, -0.5], "patrol_amp": 1.0, "fire_mode": "AUTO",  "wpn": "hunter_fuel_rod"},
    ]
    xml_path = build_ringfront_combat_xml(map_name, npc_specs)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0
    ctrl = SonicKimodoG1PlusController(model)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    mc_cfg = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    q_f_base = np.array([float(mc_cfg[j]) for j in ALL_24_FINGER_JOINTS], dtype=np.float32)
    for j in [
        "R_middle_proximal_joint", "R_ring_proximal_joint", "R_pinky_proximal_joint",
        "L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint",
    ]:
        q_f_base[ALL_24_FINGER_JOINTS.index(j)] = min(1.68, q_f_base[ALL_24_FINGER_JOINTS.index(j)] + 0.18)
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.40
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.78

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    # Spawn G1+ at (-10.5, -0.5) with clean tactical sightline past cover!
    data.qpos[0:3] = [-10.5, -0.5, 0.793]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    slide_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    fc_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_core")
    fx_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "magnum_muzzle_flash_cross")

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    rel_p0 = np.array([0.1406, 0.0300, -0.0125])
    rel_R0 = R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ rel_p0
    qm0 = R.from_matrix(rw_R0 @ rel_R0).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)
    p_mag0_rel = rw_R0.T @ (data.xpos[mag_bid] - rw_p0)

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    # Build automatic 2D obstacle Nav-Grid from map static geoms + stateful Halo 2 tactical bots (ZERO wall clipping!)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-28.0, 28.0), y_bounds=(-28.0, 28.0), cell_size=0.45, inflate_radius=0.58)
    man = json.loads((SPRITES_READY / "manifest.json").read_text())
    anim_states = ("idle_aim", "walk", "run", "shoot", "die")
    npcs = []
    for i, sp in enumerate(npc_specs):
        cname = sp["char"]
        root_mid = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"npc_{i}")])
        state_mids: dict[str, list[int]] = {}
        if all((SPRITES_READY / cname / f"baked_{st}" / "baked_manifest.json").exists() for st in anim_states):
            for st in anim_states:
                bman = json.loads((SPRITES_READY / cname / f"baked_{st}" / "baked_manifest.json").read_text())
                state_mids[st] = [
                    int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"npc_{i}_{st}_kf{ki}")])
                    for ki in range(len(bman["frames"]))
                ]
        hbgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"npc_hb_{i}")
        sz = man["characters"][cname]["size_xyz"][2]
        bot = Halo2TacticalBot(i, sp["hostile"], np.array(sp["pos"], dtype=np.float64), nav_grid)
        npcs.append({
            "idx": i, "mid": root_mid, "state_mids": state_mids, "hb_gid": hbgid, "char": cname,
            "hostile": sp["hostile"], "base_xy": bot.xy.copy(), "cur_xy": bot.xy.copy(), "bot": bot,
            "ragdoll": Halo2Ragdoll(cname),
            "amp": sp["patrol_amp"], "height": sz, "fire_mode": sp["fire_mode"],
            "wpn": sp["wpn"], "vit": Halo2Vitality.for_unit(cname),
            "fire_cd": 0.25 + 0.15 * i, "fall_t": 0.0, "dead_hold_t": 0.0, "despawned": False, "recoil_t": 0.0,
        })
    bolt_mids = [int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bolt_{bi}")]) for bi in range(MAX_BOLTS)]
    bolt_gids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bolt_g_{bi}")) for bi in range(MAX_BOLTS)]
    bolts = [{"active": False, "hostile": True, "pos": np.zeros(3), "vel": np.zeros(3), "wpn": "weaponscovenantplasma_pistol"} for _ in range(MAX_BOLTS)]
    despawned_cnt = 0
    return_fire_cnt = 0

    g1_vit = Halo2Vitality.for_unit("master_chief_g1")
    cover_blocks = 0
    friendly_fire = 0
    shots_fired = true_hits = 0
    max_slide_mm = 0.0

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.1; cam_chase.elevation = -16.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 22.0; cam_top.elevation = -72.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.52; cam_2h.elevation = -6.0

    hostile_order = [n for n in npcs if n["hostile"]]
    cur_h_idx = 0
    heading_cmd = pitch_cmd = 0.0
    neck_tgt = np.array([0.04, 0.0], dtype=np.float32)
    trigger_latched = False
    auto_cd_steps = 0
    slide_cycle = flash_steps = 0
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)

    for step in range(950):  # 19 s @ 50 Hz
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34 or not g1_vit.alive:
            break

        g1_vit.step(0.02)

        # 1. Update Halo 2 NPCs via `Halo2TacticalBot` (A* pathfinding + `mj_ray` wall clearance + 5 Bungie states!)
        g1_xy = pos[:2].copy()
        live_hostile_xys = [n["cur_xy"] for n in npcs if n["hostile"] and n["vit"].alive]
        for npc in npcs:
            npc["vit"].step(0.02)
            npc["recoil_t"] = max(0.0, npc["recoil_t"] - 0.06)
            smids = npc["state_mids"]
            other_xys = [o["cur_xy"] for o in npcs if o["idx"] != npc["idx"] and o["vit"].alive]
            near_h = min(live_hostile_xys, key=lambda h: float(np.linalg.norm(h - npc["cur_xy"]))) if live_hostile_xys else None
            shield_broken = (npc["vit"].max_shield > 0.0 and npc["vit"].shield <= 0.1)

            new_xy, bot_yaw, cur_st, wants_fire = npc["bot"].step(
                dt=0.02, model=model, data=data, g1_xy=g1_xy,
                alive=npc["vit"].alive, shield_broken=shield_broken,
                recoil_t=npc["recoil_t"], other_bot_xys=other_xys,
                nearest_hostile_xy=near_h,
            )
            npc["cur_xy"] = new_xy
            nx, ny = float(new_xy[0]), float(new_xy[1])
            q_root = _zquat(bot_yaw)
            data.mocap_pos[npc["mid"]] = [nx, ny, 0.0]
            data.mocap_quat[npc["mid"]] = q_root

            if npc["vit"].alive:
                fps_map = {"shoot": 12.0, "run": 14.0, "walk": 10.0, "idle_aim": 4.0}
                fps_st = fps_map.get(cur_st, 10.0)
                if smids:
                    for st_name, mids in smids.items():
                        if st_name != cur_st:
                            for km in mids:
                                data.mocap_pos[km] = [0.0, 0.0, -50.0]
                        else:
                            active_k = int(t_sim * fps_st) % len(mids)
                            for ki, km in enumerate(mids):
                                if ki == active_k:
                                    data.mocap_pos[km] = [nx, ny, 0.0]
                                    data.mocap_quat[km] = q_root
                                else:
                                    data.mocap_pos[km] = [0.0, 0.0, -50.0]

                # Lore-accurate return fire!
                # - Hostiles fire Plasma Pistol / Carbine / Plasma Rifle / Fuel Rod at G1+!
                # - Friendlies (ODST / Marine) fire SMG / Battle Rifle kinetic tracers at nearest live hostile!
                npc["fire_cd"] -= 0.02
                style = LORE_PROJECTILE_STYLE.get(npc["wpn"], LORE_PROJECTILE_STYLE["weaponscovenantplasma_pistol"])
                should_fire = False
                aim_target_3d = None
                if npc["hostile"] and npc["fire_cd"] <= 0.0:
                    dist_g1 = math.hypot(float(pos[0]) - nx, float(pos[1]) - ny)
                    if 2.2 < dist_g1 < 18.0 and (wants_fire or cur_st in ("walk", "idle_aim", "shoot")):
                        should_fire = True
                        aim_target_3d = np.array([float(pos[0]), float(pos[1]), 0.92])
                elif (not npc["hostile"]) and npc["fire_cd"] <= 0.0 and near_h is not None:
                    dist_h = float(np.linalg.norm(near_h - new_xy))
                    if 2.0 < dist_h < 18.0:
                        should_fire = True
                        aim_target_3d = np.array([float(near_h[0]), float(near_h[1]), 0.85])

                if should_fire and aim_target_3d is not None:
                    npc["fire_cd"] = float(style["rof_cd"])
                    npc["recoil_t"] = 1.0
                    p_from = np.array([nx, ny, npc["height"] * 0.58])
                    d_vec = aim_target_3d - p_from
                    d_hat = d_vec / max(float(np.linalg.norm(d_vec)), 1e-6)
                    for bi, bt in enumerate(bolts):
                        if not bt["active"]:
                            bt["active"] = True
                            bt["hostile"] = bool(npc["hostile"])
                            bt["pos"] = p_from + d_hat * 0.65
                            spread = np.array([0.0, 0.05 * math.sin(step * 0.7 + npc["idx"]), 0.025 * math.cos(step * 0.5)])
                            v_dir = d_hat + spread
                            v_dir = v_dir / np.linalg.norm(v_dir)
                            bt["vel"] = v_dir * float(style["speed"])
                            bt["wpn"] = npc["wpn"]
                            model.geom_rgba[bolt_gids[bi]] = style["rgba"]
                            model.geom_size[bolt_gids[bi]] = style["size"]
                            return_fire_cnt += 1
                            break
            else:
                # Phase 1: Bungie `s_kill` stagger -> Phase 2: 6-DOF Newtonian Ragdoll tumble/bounce -> Phase 3: Despawn!
                rag: Halo2Ragdoll = npc["ragdoll"]
                if not rag.active:
                    rag.trigger(npc["cur_xy"], bot_yaw, np.array([math.cos(bot_yaw + math.pi), math.sin(bot_yaw + math.pi), 0.0]))
                n_die = len(smids["die"]) if smids and "die" in smids else 8
                r_pos, r_quat, k_die, is_desp = rag.step(0.02, model, data, n_die)
                if is_desp:
                    if not npc["despawned"]:
                        npc["despawned"] = True
                        despawned_cnt += 1
                    data.mocap_pos[npc["mid"]] = [0.0, 0.0, -50.0]
                    if smids:
                        for mids in smids.values():
                            for km in mids:
                                data.mocap_pos[km] = [0.0, 0.0, -50.0]
                else:
                    data.mocap_pos[npc["mid"]] = r_pos
                    data.mocap_quat[npc["mid"]] = r_quat
                    if smids:
                        for st_name, mids in smids.items():
                            if st_name != "die":
                                for km in mids:
                                    data.mocap_pos[km] = [0.0, 0.0, -50.0]
                            else:
                                for ki, km in enumerate(mids):
                                    if ki == k_die:
                                        data.mocap_pos[km] = r_pos
                                        data.mocap_quat[km] = r_quat
                                    else:
                                        data.mocap_pos[km] = [0.0, 0.0, -50.0]

        # 2. Step glowing Covenant plasma bolts with REAL `mj_ray` cover occlusion!
        for bi, bt in enumerate(bolts):
            if not bt["active"]:
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            dp = bt["vel"] * 0.02
            seg_len = float(np.linalg.norm(dp))
            seg_dir = dp / max(seg_len, 1e-6)
            hit_d = mujoco.mj_ray(model, data, bt["pos"], seg_dir, gg_world, 1, -1, gid_out)
            if 0.0 <= hit_d <= seg_len:
                # Blocked by cover wall / obstacle!
                cover_blocks += 1
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            bt["pos"] = bt["pos"] + dp
            # Hostile projectiles damage G1+; friendly tracers never damage G1+!
            if bt["hostile"] and float(np.linalg.norm(bt["pos"][:2] - pos[:2])) < 0.36 and 0.25 < bt["pos"][2] < 1.35:
                g1_vit.apply_hit(bt["wpn"], headshot=False)
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            if float(np.linalg.norm(bt["pos"][:2])) > 45.0:
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            data.mocap_pos[bolt_mids[bi]] = bt["pos"]
            byaw = math.atan2(float(seg_dir[1]), float(seg_dir[0]))
            data.mocap_quat[bolt_mids[bi]] = _zquat(byaw)

        # 3. G1+ advances & engages active hostile (demonstrating SEMI -> BURST -> AUTO fire modes!)
        while cur_h_idx < len(hostile_order) and not hostile_order[cur_h_idx]["vit"].alive:
            cur_h_idx += 1
        if cur_h_idx >= len(hostile_order):
            # Keep running briefly until the last killed hostile finishes its death animation & despawns!
            if all(h["despawned"] for h in hostile_order):
                break
            cur_tgt = hostile_order[-1]
        else:
            cur_tgt = hostile_order[cur_h_idx]

        t_pos = data.mocap_pos[cur_tgt["mid"]].copy()
        aim_xyz = np.array([t_pos[0], t_pos[1], 0.52 * cur_tgt["height"]], dtype=np.float64)
        p_muz = data.site_xpos[muz_sid]
        to_t = aim_xyz - p_muz
        dist_t = float(np.linalg.norm(to_t[:2]))
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
        heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.065, 0.065))

        e_yaw_look = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([
            float(np.clip(-math.atan2(float(to_t[2]), max(dist_t, 0.8)), math.radians(-16.0), math.radians(18.0))),
            float(np.clip(e_yaw_look, math.radians(-68.0), math.radians(68.0))),
        ], dtype=np.float32)

        to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
        e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
        pitch_cmd = float(np.clip(pitch_cmd + 0.30 * e_pit_b, -0.56, 0.35))

        tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            skill_id = 0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            q_aim = stab.compute_stabilized_arm_targets(data, desired_pitch_rad=pitch_cmd, tuck_alpha=0.0, gimbal_strength=0.70, touch_L_N=tL_cur)
            skill_id = 1 if (dist_t > 6.5 or abs(e_yaw_b) > math.radians(2.2)) else 0

        # Demonstrate SEMI-AUTO (Grunt), 3-ROUND BURST (Heretic Elite), FULL-AUTO (Hunter)!
        q_f_tgt = q_f_base.copy()
        ray_hit, _, hit_p, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, cur_tgt["hb_gid"])
        friendly_hbs = {n["hb_gid"] for n in npcs if not n["hostile"]}
        aligned = ray_hit and (hit_gid not in friendly_hbs) and cur_tgt["vit"].alive
        fmode = cur_tgt["fire_mode"]

        if fmode == "AUTO":
            want_squeeze = aligned  # Hold trigger continuously -> fires full-auto @ 4.2 Hz!
        elif fmode == "BURST":
            want_squeeze = aligned and ((step % 28) < 18)  # 3-round burst then brief pause!
        else:
            want_squeeze = aligned and ((step % 14) < 5)   # Crisp semi-auto tap-release!

        if want_squeeze:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        else:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        if auto_cd_steps > 0:
            auto_cd_steps -= 1

        fire_now = False
        if fmode in ("AUTO", "BURST"):
            if aligned and want_squeeze and trig_deg > 7.0 and auto_cd_steps == 0:
                fire_now = True
                auto_cd_steps = 11  # ~4.5 Hz sustained cyclic rate!
        else:
            if (not trigger_latched) and aligned and want_squeeze and trig_deg > 7.0:
                trigger_latched = True
                fire_now = True
            elif trigger_latched and (trig_deg < 6.5 or not want_squeeze):
                trigger_latched = False

        if fire_now:
            shots_fired += 1
            slide_cycle = 2
            flash_steps = 3
            if hit_gid in friendly_hbs:
                friendly_fire += 1
            elif ray_hit:
                true_hits += 1
                headshot = (hit_p[2] > cur_tgt["height"] * 0.78)
                was_alive = cur_tgt["vit"].alive
                cur_tgt["vit"].apply_hit("magnum", headshot=headshot)
                if was_alive and (not cur_tgt["vit"].alive):
                    cur_tgt["ragdoll"].trigger(cur_tgt["cur_xy"], cur_tgt["bot"].yaw, b_hat)

        flash_int = 1.0 if flash_steps >= 2 else (0.45 if flash_steps == 1 else 0.0)
        if fc_gid >= 0:
            model.geom_rgba[fc_gid, 3] = flash_int * 0.96
        if fx_gid >= 0:
            model.geom_rgba[fx_gid, 3] = flash_int * 0.85
        if flash_steps > 0:
            flash_steps -= 1
        slide_firing = slide_cycle > 0
        if slide_cycle > 0:
            slide_cycle -= 1

        step_sonic_500hz(
            model, data, ctrl, stab, touch_adr,
            skill_id=skill_id, heading_cmd=heading_cmd,
            q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt,
            slide_aid=slide_aid, firing=slide_firing,
        )
        s_mm = float(data.qpos[slide_qadr]) * 1000.0
        max_slide_mm = max(max_slide_mm, s_mm)

        if step % 2 == 0:
            n_dead = sum(1 for n in hostile_order if not n["vit"].alive)
            cam_chase.lookat[:] = [pos[0] + 0.6, pos[1], 1.0]
            ren.update_scene(data, camera=cam_chase)
            f_ch = _label(ren.render().copy(), f"SHIELD {g1_vit.shield:.0f}/{g1_vit.max_shield:.0f} | HP {g1_vit.health:.0f}/{g1_vit.max_health:.0f} | MODE:{fmode} | t={t_sim:.1f}s")

            cam_top.lookat[:] = [pos[0] + 3.5, pos[1] + 0.5, 0.0]
            ren.update_scene(data, camera=cam_top)
            f_tp = _label(ren.render().copy(), f"{map_name.upper()} | KILLED:{n_dead}/{len(hostile_order)} | HITS:{true_hits}/{shots_fired} | BLK:{cover_blocks} | FF:{friendly_fire}")

            ren.update_scene(data, camera="head_rgbd")
            f_eg = ren.render().copy()
            fov_hi = make_foveated_crop(f_eg, zoom=3.0)
            fh, fw = 92, 164
            f_eg[-fh - 6 : -6, -fw - 6 : -6] = np.asarray(Image.fromarray(fov_hi).resize((fw, fh), Image.BILINEAR))
            f_eg = _label(f_eg, f"FPS EGO + 3x FOV | TGT:{cur_tgt['char']} ({cur_tgt['vit'].shield:.0f}S/{cur_tgt['vit'].health:.0f}H)")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 112.0
            ren.update_scene(data, camera=cam_2h)
            f_2h = _label(ren.render().copy(), f"2H MAGNUM | slide={s_mm:.1f}mm | tL={tL_cur:.0f}N | dmg_in={g1_vit.total_damage_taken:.0f}")

            vid_frames.append(np.vstack([np.hstack([f_ch, f_tp]), np.hstack([f_eg, f_2h])]))

    mp4_path = REPO_ROOT / ".agents" / f"ringfront_{map_name}_halo2_combat.mp4"
    sb_path = REPO_ROOT / ".agents" / f"ringfront_{map_name}_halo2_combat_sb12.png"
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}",
         "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    tiles = [np.asarray(Image.fromarray(vid_frames[i]).resize((640, 360), Image.BILINEAR)) for i in idxs]
    Image.fromarray(np.vstack([np.hstack(tiles[r * 3 : (r + 1) * 3]) for r in range(4)])).save(sb_path)
    n_dead = sum(1 for n in hostile_order if not n["vit"].alive)
    print(
        f"RINGFRONT HALO2 COMBAT ({map_name}): killed={n_dead}/{len(hostile_order)} | "
        f"true_hits={true_hits}/{shots_fired} | FF={friendly_fire} | cover_blocks={cover_blocks} | "
        f"G1_shield={g1_vit.shield:.0f}/{g1_vit.max_shield:.0f} G1_hp={g1_vit.health:.0f}/{g1_vit.max_health:.0f} "
        f"(hits_taken={g1_vit.hits_taken}) | max_slide={max_slide_mm:.1f}mm -> {mp4_path}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=str, default="hoarfrost")
    args = ap.parse_args()
    run_preview(args.map)
