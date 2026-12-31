#!/usr/bin/env python3
"""5-Station Tactical Course Benchmark for Unitree G1+ (All Kimodo Skills + Live Aiming + Shooting + IFF + Ragdoll).

Evaluates and measures aim wobble (RMS barrel jitter), hit rate, friendly fire, left-hand grasp force,
Magnum drift, and cover survival across 5 tactical stations in any `ringfront` campaign map:
  - S1: WALK_FWD -> IDLE_READY (SEMI vs Grunt, hold fire on friendly ODST)
  - S2: CROUCH_WALK -> CROUCH_AIM behind cover (BURST vs Jackal)
  - S3: PEEK_LEFT around tall cover (BURST vs shielded Heretic Elite)
  - S4: PEEK_RIGHT around tall cover (SEMI vs Jackal #2, hold fire on friendly Marine)
  - S5: TUCK_MOVE -> SNAP_AIM_3PT (AUTO vs 2.95m Hunter returning Fuel-Rod fire)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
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
from sim.vla.halo2_combat_mechanics import HALO2_WEAPONS, Halo2Vitality
from sim.vla.halo2_ragdoll import Halo2Ragdoll
from sim.vla.preview_ringfront_halo2_combat import (
    LORE_PROJECTILE_STYLE,
    MAX_BOLTS,
    REPO_ROOT,
    SPRITES_READY,
    _label,
    _zquat,
    build_ringfront_combat_xml,
)
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"


def extract_static_cover_boxes(model: mujoco.MjModel, data: mujoco.MjData) -> list[tuple[float, float, float, float, float, np.ndarray]]:
    """Automatically extract all static collidable cover/wall boxes from ANY `ringfront` map XML."""
    robot_root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    robot_bids = set()
    if robot_root >= 0:
        for bid in range(model.nbody):
            cur = bid
            while cur > 0:
                if cur == robot_root:
                    robot_bids.add(bid)
                    break
                cur = int(model.body_parentid[cur])
    boxes = []
    for gid in range(model.ngeom):
        if model.geom_contype[gid] == 0:
            continue
        bid = int(model.geom_bodyid[gid])
        if bid in robot_bids or model.body_mocapid[bid] >= 0:
            continue
        if int(model.geom_type[gid]) != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        if "floor" in gn or "ground" in gn:
            continue
        pos = data.geom_xpos[gid]
        sz = model.geom_size[gid]
        z_top = float(pos[2] + sz[2])
        if z_top < 0.20 or float(pos[2] - sz[2]) > 2.2:
            continue
        mat = data.geom_xmat[gid].reshape(3, 3)
        boxes.append((float(pos[0]), float(pos[1]), float(sz[0]), float(sz[1]), min(2.0, z_top), mat[:2, :2].copy()))
    return boxes


def build_ego_heightmap_auto(
    robot_xy: np.ndarray,
    robot_yaw: float,
    goal_xy: np.ndarray,
    cover_boxes: list[tuple[float, float, float, float, float, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Map-agnostic 21x21 ego-centric heightmap for CoverInferenceNet (works on all 8 ringfront maps!)."""
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    half = (GRID_SIZE - 1) * 0.5
    dg = goal_xy - robot_xy
    dgn = max(1e-4, float(np.linalg.norm(dg)))
    gx_e = (c * dg[0] + s * dg[1]) / dgn
    gy_e = (-s * dg[0] + c * dg[1]) / dgn

    xs = (np.arange(GRID_SIZE) - half) * GRID_RES_M
    ys = (np.arange(GRID_SIZE) - half) * GRID_RES_M
    LX, LY = np.meshgrid(xs, ys, indexing="xy")  # (21, 21): iy, ix
    WX = rx + c * LX - s * LY
    WY = ry + s * LX + c * LY
    z_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

    for cx, cy, hx, hy, z_top, R2 in cover_boxes:
        if abs(cx - rx) > hx + 3.2 or abs(cy - ry) > hy + 3.2:
            continue
        dx = WX - cx
        dy = WY - cy
        lx = R2[0, 0] * dx + R2[1, 0] * dy
        ly = R2[0, 1] * dx + R2[1, 1] * dy
        hit = (np.abs(lx) <= hx + 0.08) & (np.abs(ly) <= hy + 0.08)
        z_map = np.where(hit, np.maximum(z_map, z_top), z_map)

    goal_pot = np.clip((LX * gx_e + LY * gy_e) / 2.5, -1.0, 1.0).astype(np.float32)
    walkable = z_map < 0.15
    hmap = np.stack([z_map / 2.0, walkable.astype(np.float32), goal_pot], axis=0)
    return hmap, walkable


def run_benchmark(
    map_name: str = "hoarfrost",
    gimbal_strength: float = 0.92,
    pitch_kp: float = 0.20,
    pitch_kd: float = 0.12,
    yaw_deadband_deg: float = 0.9,
) -> dict:
    # 5-station tactical roster: 5 hostiles (Grunt, Jackal, Heretic Elite, Jackal #2, Hunter) + 2 friendlies (ODST, Marine)
    npc_specs = [
        {"char": "grunt_halo_2",         "hostile": True,  "pos": [-5.2, -0.6], "patrol_amp": 1.0, "fire_mode": "SEMI",  "wpn": "weaponscovenantplasma_pistol", "move_skill": 1, "engage_skill": 0, "station": "S1:WALK->IDLE"},
        {"char": "halo_2_odst",          "hostile": False, "pos": [-4.0,  2.8], "patrol_amp": 0.5, "fire_mode": "HOLD",  "wpn": "weaponshumansmg",              "move_skill": 0, "engage_skill": 0, "station": "ALLY"},
        {"char": "jackal_halo_2",        "hostile": True,  "pos": [-1.8, -1.6], "patrol_amp": 1.1, "fire_mode": "BURST", "wpn": "weaponscovenantplasma_pistol", "move_skill": 2, "engage_skill": 5, "station": "S2:CROUCH"},
        {"char": "heretic_elite_halo_2", "hostile": True,  "pos": [ 1.6,  1.2], "patrol_amp": 1.3, "fire_mode": "BURST", "wpn": "weaponscovenantcarbine",       "move_skill": 1, "engage_skill": 3, "station": "S3:PEEK_L"},
        {"char": "halo_2_unsc_marine",   "hostile": False, "pos": [ 2.2,  3.6], "patrol_amp": 0.5, "fire_mode": "HOLD",  "wpn": "weaponshumanbattle_rifle",     "move_skill": 0, "engage_skill": 0, "station": "ALLY"},
        {"char": "jackal_halo_2",        "hostile": True,  "pos": [ 3.8, -2.0], "patrol_amp": 1.0, "fire_mode": "SEMI",  "wpn": "weaponscovenantplasma_pistol", "move_skill": 1, "engage_skill": 4, "station": "S4:PEEK_R"},
        {"char": "hunter_halo_2",        "hostile": True,  "pos": [ 6.8, -0.4], "patrol_amp": 0.9, "fire_mode": "AUTO",  "wpn": "hunter_fuel_rod",              "move_skill": 6, "engage_skill": 7, "station": "S5:TUCK->SNAP"},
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
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.35
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.72

    data = mujoco.MjData(model)
    ctrl.reset()
    mujoco.mj_resetData(model, data)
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

    # Load trained 50 Hz CoverInferenceNet (`cover_net_v1.pt`) + automatic static cover extractor!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()
    cover_boxes = extract_static_cover_boxes(model, data)

    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-28.0, 28.0), y_bounds=(-28.0, 28.0), cell_size=0.45, inflate_radius=0.58)
    man = json.loads((SPRITES_READY / "manifest.json").read_text())
    anim_states = ("idle_aim", "walk", "run", "shoot", "die")
    npcs = []
    for i, sp in enumerate(npc_specs):
        cname = sp["char"]
        root_mid = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"npc_{i}")])
        state_mids: dict[str, list[int]] = {}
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
            "ragdoll": Halo2Ragdoll(cname), "height": sz, "fire_mode": sp["fire_mode"],
            "wpn": sp["wpn"], "vit": Halo2Vitality.for_unit(cname),
            "move_skill": sp["move_skill"], "engage_skill": sp["engage_skill"], "station": sp["station"],
            "fire_cd": 0.35 + 0.15 * i, "despawned": False, "recoil_t": 0.0,
        })

    bolt_mids = [int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"bolt_{bi}")]) for bi in range(MAX_BOLTS)]
    bolt_gids = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bolt_g_{bi}")) for bi in range(MAX_BOLTS)]
    bolts = [{"active": False, "hostile": True, "pos": np.zeros(3), "vel": np.zeros(3), "wpn": "weaponscovenantplasma_pistol"} for _ in range(MAX_BOLTS)]

    g1_vit = Halo2Vitality.for_unit("master_chief_g1")
    hostile_order = [n for n in npcs if n["hostile"]]
    friendly_hbs = {n["hb_gid"] for n in npcs if not n["hostile"]}
    cur_h_idx = 0

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 3.0; cam_chase.elevation = -15.0; cam_chase.azimuth = 148.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 22.0; cam_top.elevation = -72.0; cam_top.azimuth = 90.0
    cam_2h = mujoco.MjvCamera(); cam_2h.distance = 0.50; cam_2h.elevation = -6.0

    heading_cmd = pitch_cmd = yaw_arm_cmd = 0.0
    prev_e_pit = prev_e_yaw = 0.0
    prev_b_hat: np.ndarray | None = None
    neck_tgt = np.array([0.04, 0.0], dtype=np.float32)
    trigger_latched = False
    auto_cd_steps = slide_cycle = flash_steps = 0
    shots_fired = true_hits = friendly_fire = cover_blocks = 0
    max_slide_mm = max_drift_mm = 0.0
    min_pz = 1.0
    tL_hist: list[float] = []
    wobble_deg_s_hist: list[float] = []
    aim_err_hist: list[float] = []
    cover_latch_xy: np.ndarray | None = None
    cover_latch_t = 0.0
    cover_crouch_latch = False
    mode_counts = {0: 0, 1: 0, 2: 0}
    last_tracer: tuple[np.ndarray, np.ndarray, int] | None = None
    vid_frames = []
    gg_world = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    gid_out = np.array([-1], dtype=np.int32)

    for step in range(1300):  # up to 26 s @ 50 Hz
        t_sim = step * 0.02
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
        min_pz = min(min_pz, float(pos[2]))
        if pos[2] < 0.34 or not g1_vit.alive:
            break

        g1_vit.step(0.02)
        g1_xy = pos[:2].copy()
        live_hostile_xys = [n["cur_xy"] for n in npcs if n["hostile"] and n["vit"].alive]

        # 1. Step bots & ragdolls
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
                recoil_t=npc["recoil_t"], other_bot_xys=other_xys, nearest_hostile_xy=near_h,
            )
            npc["cur_xy"] = new_xy
            nx, ny = float(new_xy[0]), float(new_xy[1])
            q_root = _zquat(bot_yaw)

            if npc["vit"].alive:
                data.mocap_pos[npc["mid"]] = [nx, ny, 0.0]
                data.mocap_quat[npc["mid"]] = q_root
                fps_st = {"shoot": 12.0, "run": 14.0, "walk": 10.0, "idle_aim": 4.0}.get(cur_st, 10.0)
                for st_name, mids in smids.items():
                    if st_name != cur_st:
                        for km in mids:
                            data.mocap_pos[km] = [0.0, 0.0, -50.0]
                    else:
                        active_k = int(t_sim * fps_st) % len(mids)
                        for ki, km in enumerate(mids):
                            data.mocap_pos[km] = [nx, ny, 0.0] if ki == active_k else [0.0, 0.0, -50.0]
                            if ki == active_k:
                                data.mocap_quat[km] = q_root

                npc["fire_cd"] -= 0.02
                style = LORE_PROJECTILE_STYLE.get(npc["wpn"], LORE_PROJECTILE_STYLE["weaponscovenantplasma_pistol"])
                aim_3d = None
                if npc["hostile"] and npc["fire_cd"] <= 0.0 and 2.2 < math.hypot(pos[0] - nx, pos[1] - ny) < 18.0:
                    if wants_fire or cur_st in ("walk", "idle_aim", "shoot"):
                        aim_3d = np.array([float(pos[0]), float(pos[1]), 0.92])
                elif (not npc["hostile"]) and npc["fire_cd"] <= 0.0 and near_h is not None and float(np.linalg.norm(near_h - new_xy)) < 18.0:
                    aim_3d = np.array([float(near_h[0]), float(near_h[1]), 0.85])
                if aim_3d is not None:
                    npc["fire_cd"] = float(style["rof_cd"])
                    npc["recoil_t"] = 1.0
                    p_from = np.array([nx, ny, npc["height"] * 0.58])
                    d_hat = (aim_3d - p_from) / max(float(np.linalg.norm(aim_3d - p_from)), 1e-6)
                    for bi, bt in enumerate(bolts):
                        if not bt["active"]:
                            bt["active"] = True
                            bt["hostile"] = bool(npc["hostile"])
                            bt["pos"] = p_from + d_hat * 0.65
                            v_dir = d_hat + np.array([0.0, 0.05 * math.sin(step * 0.7 + npc["idx"]), 0.025 * math.cos(step * 0.5)])
                            bt["vel"] = (v_dir / np.linalg.norm(v_dir)) * float(style["speed"])
                            bt["wpn"] = npc["wpn"]
                            model.geom_rgba[bolt_gids[bi]] = style["rgba"]
                            model.geom_size[bolt_gids[bi]] = style["size"]
                            break
            else:
                rag: Halo2Ragdoll = npc["ragdoll"]
                if not rag.active:
                    rag.trigger(npc["cur_xy"], bot_yaw, np.array([math.cos(bot_yaw + math.pi), math.sin(bot_yaw + math.pi), 0.0]))
                r_pos, r_quat, k_die, is_desp = rag.step(0.02, model, data, len(smids["die"]))
                if is_desp:
                    npc["despawned"] = True
                    data.mocap_pos[npc["mid"]] = [0.0, 0.0, -50.0]
                    for mids in smids.values():
                        for km in mids:
                            data.mocap_pos[km] = [0.0, 0.0, -50.0]
                else:
                    data.mocap_pos[npc["mid"]] = r_pos
                    data.mocap_quat[npc["mid"]] = r_quat
                    for st_name, mids in smids.items():
                        for ki, km in enumerate(mids):
                            if st_name == "die" and ki == k_die:
                                data.mocap_pos[km] = r_pos
                                data.mocap_quat[km] = r_quat
                            else:
                                data.mocap_pos[km] = [0.0, 0.0, -50.0]

        # 2. Step projectiles + build 50 Hz CoverInferenceNet threat tensor!
        active_bolts_viz = []
        threats_np = np.zeros((MAX_THREATS, 8), dtype=np.float32)
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        t_cnt = 0
        for bi, bt in enumerate(bolts):
            if not bt["active"]:
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            dp = bt["vel"] * 0.02
            seg_len = float(np.linalg.norm(dp))
            seg_dir = dp / max(seg_len, 1e-6)
            hit_d = mujoco.mj_ray(model, data, bt["pos"], seg_dir, gg_world, 1, -1, gid_out)
            if 0.0 <= hit_d <= seg_len:
                cover_blocks += 1
                bt["active"] = False
                data.mocap_pos[bolt_mids[bi]] = [0.0, 0.0, -10.0]
                continue
            bt["pos"] = bt["pos"] + dp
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
            data.mocap_quat[bolt_mids[bi]] = _zquat(math.atan2(float(seg_dir[1]), float(seg_dir[0])))
            if bt["hostile"]:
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

        # 3. Advance through 5 stations
        while cur_h_idx < len(hostile_order) and not hostile_order[cur_h_idx]["vit"].alive:
            cur_h_idx += 1
        if cur_h_idx >= len(hostile_order):
            if all(h["despawned"] for h in hostile_order):
                break
            cur_tgt = hostile_order[-1]
        else:
            cur_tgt = hostile_order[cur_h_idx]

        t_pos = cur_tgt["cur_xy"]
        aim_xyz = np.array([t_pos[0], t_pos[1], 0.54 * cur_tgt["height"]], dtype=np.float64)
        p_muz = data.site_xpos[muz_sid]
        to_t = aim_xyz - p_muz
        dist_t = float(np.linalg.norm(to_t[:2]))
        to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
        b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
        b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)

        aim_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
        if prev_b_hat is not None:
            wob_deg_s = math.degrees(math.acos(float(np.clip(np.dot(b_hat, prev_b_hat), -1.0, 1.0)))) / 0.02
        else:
            wob_deg_s = 0.0
        prev_b_hat = b_hat.copy()

        # 3b. Run LIVE 50 Hz CoverInferenceNet on the map-agnostic ego heightmap + incoming Covenant fire!
        vel = data.qvel[0:3]
        hmap_np, walkable_np = build_ego_heightmap_auto(g1_xy, yaw, t_pos, cover_boxes)
        dg = t_pos - g1_xy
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
        cover_latch_t = max(0.0, cover_latch_t - 0.02)
        if (c_out.mode == MODE_TAKE_COVER or g1_vit.shield < 48.0) and c_out.cover_score > 0.35 and cover_latch_t <= 0.0 and dist_t > 4.5:
            dx_e, dy_e = c_out.cover_waypoint_ego
            cover_latch_xy = np.array([g1_xy[0] + c_y * dx_e - s_y * dy_e, g1_xy[1] + s_y * dx_e + c_y * dy_e])
            cover_crouch_latch = c_out.stance_crouch
            cover_latch_t = 1.8

        des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
        # Active 2-DOF neck tracking so head_rgbd + 3x foveated crop stays locked on the active target!
        e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
        neck_tgt = np.array([
            float(np.clip(e_neck_pit, -0.35, 0.35)),
            float(np.clip(e_neck_yaw, -0.55, 0.55)),
        ], dtype=np.float32)

        # Check LOS & CoverInferenceNet cover-latch / A* flanking!
        g1_has_los = nav_grid.has_los(model, data, g1_xy, t_pos, z_h=1.05)
        b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
        e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))

        in_cover_mode = (cover_latch_t > 0.0 and cover_latch_xy is not None)
        if in_cover_mode:
            d_cov = float(np.linalg.norm(cover_latch_xy - g1_xy))
            if d_cov > 0.65:
                c_path = nav_grid.find_path(g1_xy, cover_latch_xy)
                wp = c_path[min(1, len(c_path) - 1)] if c_path else cover_latch_xy
                st_yaw = math.atan2(float(wp[1] - g1_xy[1]), float(wp[0] - g1_xy[0]))
                heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - heading_cmd), math.cos(st_yaw - heading_cmd)), -0.055, 0.055))
                moving = True
            else:
                heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.05, 0.05))
                moving = False
        elif (not g1_has_los) or dist_t > 7.5:
            g1_path = nav_grid.find_path(g1_xy, t_pos)
            wp_next = g1_path[min(1, len(g1_path) - 1)] if g1_path else t_pos
            steer_yaw = math.atan2(float(wp_next[1] - g1_xy[1]), float(wp_next[0] - g1_xy[0]))
            heading_cmd += float(np.clip(math.atan2(math.sin(steer_yaw - heading_cmd), math.cos(steer_yaw - heading_cmd)), -0.055, 0.055))
            moving = True
        else:
            if abs(math.degrees(e_yaw_b)) > yaw_deadband_deg:
                heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - heading_cmd), math.cos((yaw + e_yaw_b) - heading_cmd)), -0.055, 0.055))
            moving = abs(e_yaw_b) > math.radians(3.0)

        yaw_arm_cmd = float(np.clip(0.55 * e_yaw_b, -0.18, 0.18)) if g1_has_los else 0.0
        e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
        d_pit = (e_pit_b - prev_e_pit) / 0.02
        prev_e_pit = e_pit_b
        pitch_cmd = float(np.clip(pitch_cmd + pitch_kp * e_pit_b + pitch_kd * 0.02 * d_pit, -0.76, 0.40))

        tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
        if step < 12:
            q_aim = ctrl.q_arm_2h.copy()
            skill_id = 0
            tuck = 0.0
        else:
            if step == 12:
                stab.rezero_level_frame(data)
            if in_cover_mode:
                # SPRINT_FWD (8) to cover when CoverInferenceNet triggers TAKE_COVER / EVADE!
                skill_id = (2 if cover_crouch_latch else 8) if moving else (5 if cover_crouch_latch else (3 if g1_xy[1] > 0 else 4))
            else:
                # SPRINT_FWD (8) ONLY for long-range flanking (>7.5m or no LOS); stop advancing inside 4.5m engagement range!
                if (not g1_has_los) or dist_t > 7.5:
                    skill_id = 8  # SPRINT_FWD (1.25 m/s, 2.6x faster than WALK_FWD!)
                elif moving and dist_t > 4.5:
                    skill_id = cur_tgt["move_skill"]
                elif abs(e_yaw_b) > math.radians(3.5):
                    skill_id = 1  # Turn-in-place via WALK_FWD without rushing into melee!
                else:
                    skill_id = cur_tgt["engage_skill"]
            tuck = 0.75 if skill_id == 6 else (0.35 if skill_id == 8 else 0.0)
            ads_lift = 0.35 if (skill_id == 2 or pos[2] < 0.60) else 0.0
            pitch_safe = max(-0.35, pitch_cmd) if (skill_id == 2 or pos[2] < 0.60) else pitch_cmd
            q_aim = stab.compute_stabilized_arm_targets(
                data, desired_pitch_rad=(0.0 if tuck > 0.5 else pitch_safe),
                desired_yaw_rad=(0.0 if tuck > 0.5 else yaw_arm_cmd),
                tuck_alpha=tuck, gimbal_strength=gimbal_strength, touch_L_N=tL_cur, ads_alpha=ads_lift,
            )
            if not moving and cur_tgt["vit"].alive:
                wobble_deg_s_hist.append(wob_deg_s)
                aim_err_hist.append(aim_err_deg)

        # Fire gate: require raycast alignment, zero friendly fire, AND barrel stability (`wob_deg_s < 45 deg/s`)!
        q_f_tgt = q_f_base.copy()
        ray_hit, _, hit_p, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, cur_tgt["hb_gid"])
        aligned = ray_hit and (hit_gid not in friendly_hbs) and cur_tgt["vit"].alive and (tuck < 0.3) and (wob_deg_s < 45.0)
        fmode = cur_tgt["fire_mode"]
        if fmode == "AUTO":
            want_squeeze = aligned
        elif fmode == "BURST":
            want_squeeze = aligned and ((step % 28) < 18)
        else:
            want_squeeze = aligned and ((step % 14) < 5)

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
                auto_cd_steps = 11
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
                last_tracer = (p_muz.copy(), hit_p.copy(), 4)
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

        # Telemetry
        rw_p = data.xpos[rw_bid]
        rw_R = data.xmat[rw_bid].reshape(3, 3)
        drift_mm = float(np.linalg.norm(rw_R.T @ (data.xpos[mag_bid] - rw_p) - p_mag0_rel) * 1000.0)
        max_drift_mm = max(max_drift_mm, drift_mm)
        max_slide_mm = max(max_slide_mm, float(data.qpos[slide_qadr]) * 1000.0)
        tL_hist.append(float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum()))

        if step % 2 == 0:
            def _draw_tracer(scn: mujoco.MjvScene) -> None:
                if last_tracer is not None and last_tracer[2] > 0 and scn.ngeom < scn.maxgeom:
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.85, 0.15, 0.95], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, last_tracer[0], last_tracer[1])
                    scn.ngeom += 1

            n_dead = sum(1 for n in hostile_order if not n["vit"].alive)
            mode_str = MODE_NAMES[c_out.mode]
            st_str = "CROUCH" if c_out.stance_crouch else "STAND"
            cam_chase.lookat[:] = [pos[0] + 0.6, pos[1], 1.0]
            ren.update_scene(data, camera=cam_chase)
            draw_tactical_inference(ren.scene, g1_xy, yaw, c_out, walkable_np, active_bolts_viz)
            _draw_tracer(ren.scene)
            f_ch = _label(ren.render().copy(), f"COVNET:{mode_str}({st_str}) | {cur_tgt['station']} | {SKILL_NAMES[skill_id]} | t={t_sim:.1f}s")

            cam_top.lookat[:] = [pos[0] + 4.0, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            draw_tactical_inference(ren.scene, g1_xy, yaw, c_out, walkable_np, active_bolts_viz)
            _draw_tracer(ren.scene)
            f_top = _label(ren.render().copy(), f"KILLS:{n_dead}/{len(hostile_order)} | HITS:{true_hits}/{shots_fired} | FF:{friendly_fire} | BLK:{cover_blocks}")

            ren.update_scene(data, camera="head_rgbd")
            _draw_tracer(ren.scene)
            ego = ren.render().copy()
            fov3 = make_foveated_crop(ego, 3.0)
            ego[H_r - 92 : H_r - 4, W_r - 156 : W_r - 4] = np.asarray(Image.fromarray(fov3).resize((152, 88)))
            f_ego = _label(ego, f"FPS EGO | SHLD:{g1_vit.shield:.0f}/70 HP:{g1_vit.health:.0f}/45 | TGT:{cur_tgt['char']}")

            cam_2h.lookat[:] = data.xpos[mag_bid]
            cam_2h.azimuth = math.degrees(yaw) + 92.0
            ren.update_scene(data, camera=cam_2h)
            _draw_tracer(ren.scene)
            f_2h = _label(ren.render().copy(), f"2H GRIP | tL={tL_hist[-1]:.0f}N | drift={drift_mm:.1f}mm | slide={data.qpos[slide_qadr]*1000:.1f}mm")
            vid_frames.append(np.vstack([np.hstack([f_ch, f_top]), np.hstack([f_ego, f_2h])]))
            if last_tracer is not None:
                last_tracer = (last_tracer[0], last_tracer[1], last_tracer[2] - 1)

    ren.close()
    out_mp4 = REPO_ROOT / ".agents" / f"tactical_benchmark_{map_name}.mp4"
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
    out_sb = REPO_ROOT / ".agents" / f"tactical_benchmark_{map_name}_sb12.png"
    Image.fromarray(sb).save(out_sb)

    killed = sum(1 for n in hostile_order if not n["vit"].alive)
    rms_wob = float(np.sqrt(np.mean(np.square(wobble_deg_s_hist)))) if wobble_deg_s_hist else 0.0
    mean_err = float(np.mean(aim_err_hist)) if aim_err_hist else 0.0
    res = {
        "map": map_name,
        "killed": f"{killed}/{len(hostile_order)}",
        "hits": f"{true_hits}/{shots_fired}",
        "FF": friendly_fire,
        "rms_wobble_deg_s": round(rms_wob, 1),
        "mean_aim_err_deg": round(mean_err, 2),
        "min_pz": round(min_pz, 2),
        "mean_tL_N": round(float(np.mean(tL_hist)), 1),
        "max_drift_mm": round(max_drift_mm, 1),
        "max_slide_mm": round(max_slide_mm, 1),
        "cover_blocks": cover_blocks,
    }
    print(f"TACTICAL BENCHMARK ({map_name}): {json.dumps(res)} -> {out_mp4}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="hoarfrost")
    ap.add_argument("--gimbal", type=float, default=0.92)
    args = ap.parse_args()
    run_benchmark(map_name=args.map, gimbal_strength=args.gimbal)


if __name__ == "__main__":
    main()
