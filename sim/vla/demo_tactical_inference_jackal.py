#!/usr/bin/env python3
"""Live Tactical Inference Integration Demo:
  Tier 2: Trained 50 Hz `CoverInferenceNet` (`cover_net_v1.pt`, < 0.5 ms)
  Tier 0: 31-DOF Unitree G1+ (8 stabilized Kimodo skills + 24-DOF CoACD Inspire hands + 41 mm Halo Magnum)
  Enemy:  Bungie-animated Halo 2 Jackal (`jackal_halo_2`, all 5 states + Plasma Pistol + Newtonian ragdoll)
  Arena:  `sim/mjcf/scenes/tactical_cover_arena.xml` (full-height L-walls + waist-high crouch barriers)

Zero cheat forces, zero welds (`neq == 0`). Draws live 21x21 spatial cover heatmap in MuJoCo!
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R
import torch
import yaml

from sim.tactical_evasion.cover_net import (
    CoverInferenceNet,
    GRID_RES_M,
    GRID_SIZE,
    MAX_THREATS,
    MODE_NAMES,
    MODE_TAKE_COVER,
)
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import step_sonic_500hz
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import Halo2TacticalBot, MuJoCoNavGrid
from sim.vla.halo2_combat_mechanics import Halo2Vitality
from sim.vla.halo2_ragdoll import Halo2Ragdoll
from sim.vla.preview_ringfront_halo2_combat import LORE_PROJECTILE_STYLE, _label, _zquat
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "tactical_cover_arena.xml"
SPRITES_READY = REPO_ROOT / "sim" / "assets" / "sprites" / "mujoco_ready"
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"
MAX_BOLTS = 12

# Exact cover boxes from `tactical_cover_arena.xml` for 50 Hz CoverInferenceNet ego-heightmap
ARENA_COVER_BOXES = [
    (2.8,  2.1,  0.18, 1.25, 0.85),  # cover_wall_1L
    (2.33, 3.17, 0.65, 0.18, 0.85),  # cover_wall_1L_wing
    (3.2, -1.9,  0.22, 1.15, 0.44),  # cover_half_1R (waist crouch barrier)
    (6.0,  0.2,  0.35, 0.35, 0.95),  # cover_pillar_2C
    (6.4, -2.8,  0.65, 0.95, 0.225), # parkour_step_2R
    (7.2,  2.6,  0.90, 1.05, 0.38),  # parkour_climb_2L
    (9.6, -0.4,  0.22, 1.35, 0.44),  # cover_half_3C (waist crouch barrier)
    (10.8, -3.0, 0.18, 1.30, 0.85),  # cover_wall_3R
    (11.2,  2.4, 0.18, 1.20, 0.85),  # cover_wall_3L
]


def build_ego_heightmap(robot_xy: np.ndarray, robot_yaw: float, goal_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 21x21 ego-centric heightmap for CoverInferenceNet (matching train_cover_net.py)."""
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    half = (GRID_SIZE - 1) * 0.5
    dg = goal_xy - robot_xy
    dgn = max(1e-4, float(np.linalg.norm(dg)))
    gx_e = (c * dg[0] + s * dg[1]) / dgn
    gy_e = (-s * dg[0] + c * dg[1]) / dgn

    z_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    goal_pot = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    for iy in range(GRID_SIZE):
        ly = (iy - half) * GRID_RES_M
        for ix in range(GRID_SIZE):
            lx = (ix - half) * GRID_RES_M
            wx = rx + c * lx - s * ly
            wy = ry + s * lx + c * ly
            z_max = 0.0
            for cx, cy, hx, hy, hz in ARENA_COVER_BOXES:
                if abs(wx - cx) <= hx + 0.08 and abs(wy - cy) <= hy + 0.08:
                    z_max = max(z_max, 2.0 * hz)
            z_map[iy, ix] = min(2.0, z_max)
            goal_pot[iy, ix] = np.clip((lx * gx_e + ly * gy_e) / 2.5, -1.0, 1.0)
    walkable = z_map < 0.15
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def build_tactical_jackal_xml(jackal_pos: tuple[float, float]) -> Path:
    """Merge `tactical_cover_arena.xml` + G1+ Inspire Magnum + 5-state Bungie Halo 2 Jackal + plasma bolts."""
    robot_xml, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    r_root = ET.parse(robot_xml).getroot()
    r_asset = r_root.find("asset")
    r_wb = r_root.find("worldbody")

    for wb_el in r_root.findall("worldbody"):
        for g in list(wb_el.findall("geom")):
            gn = g.attrib.get("name", "")
            if g.attrib.get("type") == "plane" or "floor" in gn.lower() or gn in ("wall_north", "wall_south", "wall_west", "wall_east"):
                wb_el.remove(g)
        for l in list(wb_el.findall("light")):
            wb_el.remove(l)

    a_root = ET.parse(ARENA_XML).getroot()
    a_asset = a_root.find("asset")
    a_wb = a_root.find("worldbody")
    for tag_name in ("visual",):
        a_el = a_root.find(tag_name)
        r_el = r_root.find(tag_name)
        if a_el is not None:
            if r_el is not None:
                r_root.remove(r_el)
            r_root.insert(0, copy.deepcopy(a_el))

    existing_assets = {(el.tag, el.attrib.get("name", "")) for el in r_asset}
    for el in list(a_asset):
        key = (el.tag, el.attrib.get("name", ""))
        if key not in existing_assets:
            r_asset.append(copy.deepcopy(el))
            existing_assets.add(key)

    for el in list(a_wb):
        ec = copy.deepcopy(el)
        for g in ec.iter("geom"):
            if g.attrib.get("contype") != "0":
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "15"
        r_wb.append(ec)

    # Add Bungie-animated Halo 2 Jackal (all 5 states: idle_aim, walk, run, shoot, die + Plasma Pistol in hand!)
    cname = "jackal_halo_2"
    man = json.loads((SPRITES_READY / "manifest.json").read_text())
    sx, sy, sz = man["characters"][cname]["size_xyz"]
    npc_b = ET.SubElement(r_wb, "body", name="jackal_root", mocap="true", pos=f"{jackal_pos[0]:.3f} {jackal_pos[1]:.3f} 0.000")
    ET.SubElement(
        npc_b, "geom", name="jackal_hb", type="box",
        pos=f"0.0 0.0 {0.50 * sz:.3f}", size=f"0.200 0.220 {0.46 * sz:.3f}",
        rgba="0.3 0.3 0.3 0.005", contype="0", conaffinity="0",
    )

    added_tex: dict[str, str] = {}
    for st in ("idle_aim", "walk", "run", "shoot", "die"):
        bdir = SPRITES_READY / cname / f"baked_{st}"
        bman = json.loads((bdir / "baked_manifest.json").read_text())
        for ki, fdata in enumerate(bman["frames"]):
            kf_b = ET.SubElement(
                r_wb, "body", name=f"jackal_{st}_kf{ki}", mocap="true",
                pos=f"{jackal_pos[0]:.3f} {jackal_pos[1]:.3f} {0.0 if (st == 'idle_aim' and ki == 0) else -50.0:.3f}",
            )
            for pi, p in enumerate(fdata["parts"]):
                mn = f"jkl_{st}_k{ki}_m{pi}"
                ET.SubElement(r_asset, "mesh", name=mn, file=str((bdir / p["obj"]).resolve()), inertia="shell")
                if p["tex"]:
                    tkey = str((bdir / p["tex"]).resolve())
                    if tkey not in added_tex:
                        idx_t = len(added_tex)
                        ET.SubElement(r_asset, "texture", name=f"jt_{idx_t}", type="2d", file=tkey)
                        ET.SubElement(r_asset, "material", name=f"jm_{idx_t}", texture=f"jt_{idx_t}", rgba="1 1 1 1", specular="0.22", shininess="0.3")
                        added_tex[tkey] = f"jm_{idx_t}"
                    mat_name = added_tex[tkey]
                else:
                    mk = f"jm_solid_{st}_{pi}"
                    if mk not in added_tex:
                        ET.SubElement(r_asset, "material", name=mk, rgba=" ".join(f"{v:.3f}" for v in p["rgba"]))
                        added_tex[mk] = mk
                    mat_name = added_tex[mk]
                ET.SubElement(kf_b, "geom", type="mesh", mesh=mn, material=mat_name, contype="0", conaffinity="0")

    # Plasma Pistol bolt pool
    for bi in range(MAX_BOLTS):
        bb = ET.SubElement(r_wb, "body", name=f"bolt_{bi}", mocap="true", pos="0 0 -10")
        ET.SubElement(bb, "geom", name=f"bolt_g_{bi}", type="ellipsoid", size="0.16 0.06 0.06", rgba="0.35 1.0 0.18 0.98", contype="0", conaffinity="0")

    out_xml = REPO_ROOT / ".agents" / "tactical_inference_jackal.xml"
    out_xml.write_text(ET.tostring(r_root, encoding="unicode"))
    return out_xml


def run_demo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    jackal_spawn = (11.5, -0.4)
    xml_path = build_tactical_jackal_xml(jackal_spawn)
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
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.4, -0.6, 0.793]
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

    stab = Mink2HWeaponStabilizer(
        model=model, data=data,
        arm_qadr_14=ctrl.qadr[15:29], arm_vadr_14=ctrl.vadr[15:29],
        rw_bid=rw_bid, lw_bid=lw_bid, q_arm_2h_nom=ctrl.q_arm_2h, dt=0.02,
    )

    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-2.0, 16.0), y_bounds=(-6.0, 6.0), cell_size=0.35, inflate_radius=0.64)
    jkl_bot = Halo2TacticalBot(0, True, np.array(jackal_spawn, dtype=np.float64), nav_grid)
    jkl_vit = Halo2Vitality.for_unit("jackal_halo_2")
    jkl_rag = Halo2Ragdoll("jackal_halo_2")
    jkl_mid = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "jackal_root")])
    jkl_hb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "jackal_hb")
    jkl_smids: dict[str, list[int]] = {}
    for st in ("idle_aim", "walk", "run", "shoot", "die"):
        bman = json.loads((SPRITES_READY / "jackal_halo_2" / f"baked_{st}" / "baked_manifest.json").read_text())
        jkl_smids[st] = [
            int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"jackal_{st}_kf{ki}")])
            for ki in range(len(bman["frames"]))
        ]

    bolt_mids = [int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bolt_{bi}")]) for bi in range(MAX_BOLTS)]
    bolts = [{"active": False, "pos": np.zeros(3), "vel": np.zeros(3)} for _ in range(MAX_BOLTS)]
    g1_vit = Halo2Vitality.for_unit("master_chief_g1")

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.6; cam_chase.elevation = -20.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 17.5; cam_top.elevation = -72.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    heading_cmd = pitch_cmd = 0.0
    prev_e_pit = 0.0
    neck_tgt = np.array([0.04, 0.0], dtype=np.float32)
    jkl_fire_cd = 0.30
    jkl_recoil = 0.0
    jkl_despawned = False
    cover_latch_xy: np.ndarray | None = None
    cover_latch_t = 0.0
    cover_crouch_latch = False
    shots_fired = true_hits = cover_blocks = 0
    mode_counts = {0: 0, 1: 0, 2: 0}
    slide_cycle = flash_steps = auto_cd = 0
    last_tracer: tuple[np.ndarray, np.ndarray, int] | None = None  # (p0, p1, steps_left)
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)
    style = LORE_PROJECTILE_STYLE["weaponscovenantplasma_pistol"]

    for step in range(1150):  # up to 23 s @ 50 Hz
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        vel = data.qvel[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        if pos[2] < 0.34 or not g1_vit.alive:
            break

        g1_vit.step(0.02)
        jkl_vit.step(0.02)
        jkl_recoil = max(0.0, jkl_recoil - 0.06)
        g1_xy = pos[:2].copy()

        # 1. Step Halo 2 Jackal bot (returns Plasma Pistol bursts!) + ragdoll -> despawn
        jkl_xy, jkl_yaw, jkl_st, jkl_wants = jkl_bot.step(
            dt=0.02, model=model, data=data, g1_xy=g1_xy,
            alive=jkl_vit.alive, shield_broken=(jkl_vit.shield <= 0.1),
            recoil_t=jkl_recoil, other_bot_xys=[],
        )
        if jkl_vit.alive:
            q_j = _zquat(jkl_yaw)
            data.mocap_pos[jkl_mid] = [jkl_xy[0], jkl_xy[1], 0.0]
            data.mocap_quat[jkl_mid] = q_j
            fps_j = {"shoot": 12.0, "run": 14.0, "walk": 10.0, "idle_aim": 4.0}.get(jkl_st, 10.0)
            for st_n, mids in jkl_smids.items():
                ak = int(t_sim * fps_j) % len(mids)
                for ki, km in enumerate(mids):
                    data.mocap_pos[km] = [jkl_xy[0], jkl_xy[1], 0.0] if (st_n == jkl_st and ki == ak) else [0.0, 0.0, -50.0]
                    if st_n == jkl_st and ki == ak:
                        data.mocap_quat[km] = q_j
            jkl_fire_cd -= 0.02
            if jkl_fire_cd <= 0.0:
                jkl_fire_cd = 0.42
                jkl_recoil = 1.0
                p_from = np.array([jkl_xy[0], jkl_xy[1], 1.02])
                p_to = np.array([pos[0], pos[1], 0.90])
                d_hat = (p_to - p_from) / max(float(np.linalg.norm(p_to - p_from)), 1e-6)
                for bt in bolts:
                    if not bt["active"]:
                        bt["active"] = True
                        bt["pos"] = p_from + d_hat * 0.6
                        v_d = d_hat + np.array([0.0, 0.04 * math.sin(step * 0.6), 0.02 * math.cos(step * 0.4)])
                        bt["vel"] = (v_d / np.linalg.norm(v_d)) * 16.0  # visible plasma bolts for CoverInferenceNet!
                        break
        else:
            if not jkl_rag.active:
                jkl_rag.trigger(jkl_xy, jkl_yaw, np.array([1.0, 0.0, 0.0]))
            rp, rq, kd, is_d = jkl_rag.step(0.02, model, data, len(jkl_smids["die"]))
            if is_d:
                jkl_despawned = True
                data.mocap_pos[jkl_mid] = [0.0, 0.0, -50.0]
                for mids in jkl_smids.values():
                    for km in mids:
                        data.mocap_pos[km] = [0.0, 0.0, -50.0]
                break
            else:
                data.mocap_pos[jkl_mid] = rp
                data.mocap_quat[jkl_mid] = rq
                for st_n, mids in jkl_smids.items():
                    for ki, km in enumerate(mids):
                        data.mocap_pos[km] = rp if (st_n == "die" and ki == kd) else [0.0, 0.0, -50.0]
                        if st_n == "die" and ki == kd:
                            data.mocap_quat[km] = rq

        # 2. Step Jackal Plasma Pistol bolts + build threat tensor for 50 Hz CoverInferenceNet!
        active_bolts_viz = []
        threats_np = np.zeros((MAX_THREATS, 8), dtype=np.float32)
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        t_cnt = 0
        for bi, bt in enumerate(bolts):
            if not bt["active"]:
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            dp = bt["vel"] * 0.02
            sl = float(np.linalg.norm(dp))
            sd = dp / max(sl, 1e-6)
            hd = mujoco.mj_ray(model, data, bt["pos"], sd, gg_world, 1, -1, gid_out)
            if 0.0 <= hd <= sl:
                cover_blocks += 1
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            bt["pos"] = bt["pos"] + dp
            if float(np.linalg.norm(bt["pos"][:2] - g1_xy)) < 0.34 and 0.20 < bt["pos"][2] < (pos[2] + 0.55):
                g1_vit.apply_hit("weaponscovenantplasma_pistol", headshot=False)
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            if bt["pos"][0] < -3.0 or bt["pos"][0] > 17.0:
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            data.mocap_pos[bolt_mids[bi]] = bt["pos"]
            data.mocap_quat[bolt_mids[bi]] = _zquat(math.atan2(float(sd[1]), float(sd[0])))
            active_bolts_viz.append({"pos": bt["pos"].copy(), "vel": bt["vel"].copy()})
            if t_cnt < MAX_THREATS:
                rel_p = bt["pos"] - pos
                px_e = c_y * rel_p[0] + s_y * rel_p[1]
                py_e = -s_y * rel_p[0] + c_y * rel_p[1]
                vx_e = c_y * bt["vel"][0] + s_y * bt["vel"][1]
                vy_e = -s_y * bt["vel"][0] + c_y * bt["vel"][1]
                ttc = min(2.0, float(np.linalg.norm(rel_p)) / max(float(np.linalg.norm(bt["vel"])), 1.0))
                threats_np[t_cnt] = [px_e / 10.0, py_e / 10.0, rel_p[2] / 2.0, vx_e / 20.0, vy_e / 20.0, bt["vel"][2] / 20.0, ttc / 2.0, 1.0]
                t_cnt += 1

        # 3. LIVE 50 Hz CoverInferenceNet (`cover_net_v1.pt`)!
        hmap_np, walkable_np = build_ego_heightmap(g1_xy, yaw, jkl_xy)
        dg = jkl_xy - g1_xy
        dgn = max(float(np.linalg.norm(dg)), 1e-4)
        r_state_np = np.array([
            (c_y * vel[0] + s_y * vel[1]) / 2.0,
            (-s_y * vel[0] + c_y * vel[1]) / 2.0,
            (c_y * dg[0] + s_y * dg[1]) / dgn,
            (-s_y * dg[0] + c_y * dg[1]) / dgn,
            min(1.0, t_cnt / 4.0),
        ], dtype=np.float32)
        c_out = cover_net.infer_single(
            torch.from_numpy(hmap_np).to(device),
            torch.from_numpy(threats_np).to(device),
            torch.from_numpy(r_state_np).to(device),
        )
        mode_counts[c_out.mode] += 1

        # Latch CoverInferenceNet cover waypoint under heavy Jackal plasma fire or shield dip!
        cover_latch_t = max(0.0, cover_latch_t - 0.02)
        if (c_out.mode == MODE_TAKE_COVER or g1_vit.shield < 50.0) and c_out.cover_score > 0.35 and cover_latch_t <= 0.0 and dgn > 5.0:
            dx_e, dy_e = c_out.cover_waypoint_ego
            cover_latch_xy = np.array([g1_xy[0] + c_y * dx_e - s_y * dy_e, g1_xy[1] + s_y * dx_e + c_y * dy_e])
            cover_crouch_latch = c_out.stance_crouch
            cover_latch_t = 2.2

        # 4. Select Kimodo skill + dual-loop aiming from CoverInferenceNet + Jackal target!
        aim_xyz = np.array([jkl_xy[0], jkl_xy[1], 0.92], dtype=np.float64)
        p_muz = data.site_xpos[muz_sid]
        to_t = aim_xyz - p_muz
        to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
        g1_has_los = nav_grid.has_los(model, data, g1_xy, jkl_xy, z_h=1.05)

        if cover_latch_t > 0.0 and cover_latch_xy is not None:
            d_cov = float(np.linalg.norm(cover_latch_xy - g1_xy))
            if d_cov > 0.65:
                # SPRINT_FWD (8) to CoverInferenceNet's predicted cover waypoint!
                c_path = nav_grid.find_path(g1_xy, cover_latch_xy)
                wp = c_path[min(1, len(c_path) - 1)] if c_path else cover_latch_xy
                st_yaw = math.atan2(float(wp[1] - g1_xy[1]), float(wp[0] - g1_xy[0]))
                e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
                heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.055, 0.055))
                if cover_crouch_latch:
                    skill_id = 2  # CROUCH_WALK
                elif e_st < math.radians(25.0) and d_cov > 1.2:
                    skill_id = 8  # SPRINT_FWD on straightaways
                else:
                    skill_id = 1  # WALK_FWD on sharp turns / cover approach
            else:
                # Reached cover: crouch behind waist barrier (`CROUCH_AIM`) or peek around tall wall (`PEEK_LEFT`/`PEEK_RIGHT`)!
                heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.05, 0.05))
                skill_id = 5 if cover_crouch_latch else (3 if g1_xy[1] > 0 else 4)
        elif (not g1_has_los) or dgn > 9.5:
            g_path = nav_grid.find_path(g1_xy, jkl_xy)
            wp = g_path[min(1, len(g_path) - 1)] if g_path else jkl_xy
            st_yaw = math.atan2(float(wp[1] - g1_xy[1]), float(wp[0] - g1_xy[0]))
            e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
            heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.055, 0.055))
            skill_id = 8 if (e_st < math.radians(25.0) and dgn > 5.0) else 1  # SPRINT_FWD on straightaways, WALK_FWD on sharp turns!
        else:
            if abs(math.degrees(e_yaw_b)) > 1.0:
                heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.055, 0.055))
            skill_id = 1 if abs(e_yaw_b) > math.radians(3.0) else 0

        tuck_now = 0.35 if skill_id == 8 else 0.0

        yaw_arm_cmd = float(np.clip(0.55 * e_yaw_b, -0.18, 0.18)) if g1_has_los else 0.0
        # Active 2-DOF neck tracking so head_rgbd + 3x foveated crop stays locked on the Jackal!
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([
            float(np.clip(e_neck_pit, -0.35, 0.35)),
            float(np.clip(e_neck_yaw, -0.55, 0.55)),
        ], dtype=np.float32)
        e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
        d_pit = (e_pit_b - prev_e_pit) / 0.02
        prev_e_pit = e_pit_b
        pitch_cmd = float(np.clip(pitch_cmd + 0.22 * e_pit_b + 0.10 * 0.02 * d_pit, -0.76, 0.40))

        tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            skill_id = 0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            ads_lift = 0.35 if (skill_id == 2 or pos[2] < 0.60) else 0.0
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=pitch_cmd, desired_yaw_rad=yaw_arm_cmd,
                tuck_alpha=tuck_now, gimbal_strength=0.85, touch_L_N=tL_cur, ads_alpha=ads_lift,
            )

        ray_hit, _, hit_p, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, jkl_hb)
        aligned = ray_hit and jkl_vit.alive
        q_f_tgt = q_f_base.copy()
        if aligned:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
        else:
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
            q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

        trig_deg = math.degrees(float(data.qpos[trig_qadr]))
        if auto_cd > 0:
            auto_cd -= 1
        if aligned and trig_deg > 7.0 and auto_cd == 0:
            shots_fired += 1
            true_hits += 1
            slide_cycle = 2
            flash_steps = 3
            auto_cd = 11
            last_tracer = (p_muz.copy(), hit_p.copy(), 4)
            was_alive = jkl_vit.alive
            jkl_vit.apply_hit("magnum", headshot=(hit_p[2] > 1.30))
            if was_alive and not jkl_vit.alive:
                jkl_rag.trigger(jkl_xy, jkl_yaw, b_hat)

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

        if step % 2 == 0:
            def _draw_tracer(scn: mujoco.MjvScene) -> None:
                if last_tracer is not None and last_tracer[2] > 0 and scn.ngeom < scn.maxgeom:
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.85, 0.15, 0.95], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, last_tracer[0], last_tracer[1])
                    scn.ngeom += 1

            mode_str = MODE_NAMES[c_out.mode]
            st_str = "CROUCH" if c_out.stance_crouch else "STAND"
            cam_chase.lookat[:] = [pos[0] + 1.0, pos[1], 0.95]
            ren.update_scene(data, camera=cam_chase)
            draw_tactical_inference(ren.scene, g1_xy, yaw, c_out, walkable_np, active_bolts_viz)
            _draw_tracer(ren.scene)
            f_ch = _label(ren.render().copy(), f"COVERNET:{mode_str} ({st_str}) | {SKILL_NAMES[skill_id]} | t={t_sim:.1f}s")

            cam_top.lookat[:] = [6.5, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, g1_xy, yaw, c_out, walkable_np, active_bolts_viz)
            _draw_tracer(ren.scene)
            f_top = _label(ren.render().copy(), f"JACKAL {jkl_vit.shield:.0f}S/{jkl_vit.health:.0f}H | HITS:{true_hits}/{shots_fired} | BLK:{cover_blocks}")

            ren.update_scene(data, camera="head_rgbd")
            _draw_tracer(ren.scene)
            ego = ren.render().copy()
            fov3 = make_foveated_crop(ego, 3.0)
            ego[H_r - 92 : H_r - 4, W_r - 156 : W_r - 4] = np.asarray(Image.fromarray(fov3).resize((152, 88)))
            f_ego = _label(ego, f"FPS EGO | G1 SHIELD:{g1_vit.shield:.0f}/70 HP:{g1_vit.health:.0f}/45 | cov={c_out.cover_score:.2f}")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 92.0
            ren.update_scene(data, camera=cam_2h)
            _draw_tracer(ren.scene)
            tL_now = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            f_2h = _label(ren.render().copy(), f"2H MAGNUM | tL={tL_now:.0f}N | slide={data.qpos[slide_qadr]*1000:.1f}mm")
            vid_frames.append(np.vstack([np.hstack([f_ch, f_top]), np.hstack([f_ego, f_2h])]))
            if last_tracer is not None:
                last_tracer = (last_tracer[0], last_tracer[1], last_tracer[2] - 1)

    ren.close()
    out_mp4 = REPO_ROOT / ".agents" / "tactical_inference_jackal.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_r * 2}x{H_r * 2}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    picks = np.linspace(0, max(len(vid_frames) - 1, 0), 12).astype(int)
    thumbs = [np.asarray(Image.fromarray(vid_frames[i]).resize((480, 270))) for i in picks]
    sb = np.vstack([np.hstack(thumbs[r * 3 : (r + 1) * 3]) for r in range(4)])
    out_sb = REPO_ROOT / ".agents" / "tactical_inference_jackal_sb12.png"
    Image.fromarray(sb).save(out_sb)
    print(
        f"TACTICAL INFERENCE (JACKAL): killed={not jkl_vit.alive} (despawned={jkl_despawned}) | "
        f"hits={true_hits}/{shots_fired} | cover_blocks={cover_blocks} | "
        f"modes(ADV/EVA/COV)={mode_counts[0]}/{mode_counts[1]}/{mode_counts[2]} | "
        f"G1_shield={g1_vit.shield:.0f}/70 HP={g1_vit.health:.0f}/45 -> {out_mp4}"
    )


if __name__ == "__main__":
    run_demo()
