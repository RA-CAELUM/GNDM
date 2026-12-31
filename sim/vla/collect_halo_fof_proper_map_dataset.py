#!/usr/bin/env python3
"""Collect 160 Proper-Distance (4.5-14 m) Halo Friend-or-Foe LeRobot v2 Episodes Locally on RTX 5070.

Strict Train/Test Sprite Split (Zero Leakage):
  - TRAIN Hostiles (4):   elite_0.png, elite_1.png, flood_0.png, flood_1.png
  - TRAIN Friendlies (3): unsc_marine0.png, unsc_marine1.png, odst_0.png
  - HELD-OUT TEST (4):    elite_2.png, flood_2.png (Hostile) | unsc_marine2.png, tucker.png (Friendly)

4 Randomized Proper-Map Course Archetypes (shooting distances 4.5-14 m, NEVER < 3.5 m!):
  0. COURTYARD_PEEK_4_10M:   3 cover walls; flank & engage/spare at 4.5-9.5 m
  1. BUNKER_LANE_5_12M:      Low crouch bunker + tall wall; crouch-peek & engage/spare at 5.5-11.5 m
  2. CHICANE_RANGE_6_14M:    Dual-wall chicane doorway opening to 6-13.5 m firing lane
  3. MIXED_SIDE_BY_SIDE_ROE: Hostile & Friendly standing side-by-side at 6-12 m; shoot Hostile ONLY!

Identical 70-D state & 104-D action LeRobot v2 schema to `g1_plus_research_vla_lerobot` so
`GR00T-N1.7-3B` v3 warm-starts directly from `checkpoint-6000`!

Outputs:
  - `datasets/g1_plus_halo_fof_vla_lerobot/` (LeRobot v2 parquet + H.264 MP4s + meta/)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R
import yaml

from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SonicKimodoG1PlusController
from sim.vla.collect_g1_sonic_lerobot_dataset import (
    build_modality_json,
    pack_state_70,
    step_sonic_500hz,
    write_mp4,
)
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.rgb_hand_eye_aiming import make_foveated_crop
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS_DIR = REPO_ROOT / "sim" / "assets" / "targets"
QUAD_OBJ = TARGETS_DIR / "billboard_quad.obj"
OUT_DATASET = REPO_ROOT / "datasets" / "g1_plus_halo_fof_vla_lerobot"

# Strict Train Split (NEVER includes held-out elite_2, flood_2, unsc_marine2, tucker!)
TRAIN_HOSTILES = [
    ("elite_0.png", 0.90, 1.50),
    ("elite_1.png", 0.86, 1.50),
    ("flood_0.png", 1.00, 1.48),
    ("flood_1.png", 1.25, 1.18),
]
TRAIN_FRIENDLIES = [
    ("unsc_marine0.png", 0.72, 1.45),
    ("unsc_marine1.png", 0.75, 1.45),
    ("odst_0.png",       0.76, 1.48),
]

ROE_PROMPTS = [
    "Clear the tactical courtyard: engage Covenant Elites and Flood hostiles from cover with two-handed Magnum fire; hold fire and bypass all UNSC Marines, ODSTs, and friendly Spartans.",
    "Navigate around cover keeping a firm two-handed Magnum grip; fire semi-auto shots at Covenant and Flood hostiles at range, and maintain strict trigger discipline around UNSC friendlies.",
    "Advance through the obstacles, identify each silhouette through the foveated view, neutralize hostile Covenant and Flood targets, and spare all UNSC units with zero friendly fire.",
    "Maintain two-handed weapon retention through cover and corners; shoot only hostile Covenant Elites and Flood bioforms while holding fire on friendly UNSC personnel.",
]

WALL_PALETTE = [
    (0.28, 0.34, 0.42, 1.0),
    (0.46, 0.36, 0.25, 1.0),
    (0.30, 0.38, 0.34, 1.0),
    (0.38, 0.30, 0.28, 1.0),
    (0.34, 0.36, 0.40, 1.0),
    (0.42, 0.40, 0.33, 1.0),
]

# Pre-build ONE reusable MuJoCo model containing 5 movable cover walls + ALL 7 train sprites
# (we reposition walls & sprites per episode via model.geom_pos / model.geom_size / model.geom_rgba — zero XML recompilation!).
def build_reusable_fof_model() -> tuple[mujoco.MjModel, SonicKimodoG1PlusController, np.ndarray, dict[str, int]]:
    wall_bunkers = [
        (f"dyn_wall_{i}", -10.0, 0.0, 0.14, 0.65, 0.90, (0.30, 0.35, 0.42, 1.0), True)
        for i in range(5)
    ]
    base_xml, _ = build_sonic_inspire_magnum_xml(wall_bunkers, use_coacd=True, use_g1_plus=True, free_magnum=True)
    txt = base_xml.read_text()

    # Expand arena boundary rails to a proper 25m x 16m courtyard!
    txt = txt.replace('pos="8.5 4.45 0.35" size="10.2 0.12 0.35"', 'pos="12.0 7.8 0.35" size="14.5 0.12 0.35"')
    txt = txt.replace('pos="8.5 -4.45 0.35" size="10.2 0.12 0.35"', 'pos="12.0 -7.8 0.35" size="14.5 0.12 0.35"')
    txt = txt.replace('pos="-1.6 0.0 0.35" size="0.12 4.55 0.35"', 'pos="-2.2 0.0 0.35" size="0.12 7.9 0.35"')
    txt = txt.replace('pos="18.6 0.0 0.35" size="0.12 4.55 0.35"', 'pos="26.2 0.0 0.35" size="0.12 7.9 0.35"')

    # Inject all 7 train sprites (2 instances each so side-by-side or multi-encounter courses never collide)
    # Bright `emission="0.38"` + front fill light so silhouettes pop clearly at 4-16m!
    all_sprites = TRAIN_HOSTILES + TRAIN_FRIENDLIES
    assets_xml = []
    bodies_xml = ['    <light name="front_fill" directional="true" pos="-5 0 6" dir="0.85 0.0 -0.45" diffuse="0.72 0.72 0.72"/>']
    for png, wm, hm in all_sprites:
        stem = Path(png).stem
        png_path = (TARGETS_DIR / png).resolve()
        assets_xml.append(f'    <mesh name="mesh_{stem}" file="{QUAD_OBJ.resolve()}" scale="1.0 {wm:.3f} {hm:.3f}"/>')
        assets_xml.append(f'    <texture name="tex_{stem}" type="2d" file="{png_path}"/>')
        assets_xml.append(
            f'    <material name="mat_{stem}" texture="tex_{stem}" rgba="1 1 1 1" '
            f'emission="0.38" specular="0.08" shininess="0.1"/>'
        )
        for slot in range(2):
            bodies_xml.append(
                f'    <geom name="bb_{stem}_{slot}" type="mesh" mesh="mesh_{stem}" material="mat_{stem}" '
                f'pos="-15.0 0.0 -6.0" contype="0" conaffinity="0"/>'
            )

    txt = txt.replace("</asset>", "\n".join(assets_xml) + "\n  </asset>", 1)
    parts = txt.rsplit("</worldbody>", 1)
    txt = parts[0] + "\n".join(bodies_xml) + "\n  </worldbody>" + parts[1]
    out_xml = base_xml.with_name(base_xml.stem + "_halo_fof_train.xml")
    out_xml.write_text(txt)

    model = mujoco.MjModel.from_xml_path(str(out_xml))
    assert model.neq == 0

    j_slide_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_slide_joint")
    if j_slide_id >= 0:
        model.jnt_stiffness[j_slide_id] = 4000.0
        model.dof_damping[model.jnt_dofadr[j_slide_id]] = 35.0
        model.dof_armature[model.jnt_dofadr[j_slide_id]] = 0.002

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
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_yaw_joint")] = 0.25
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_proximal_pitch_joint")] = 0.05
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_intermediate_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("L_thumb_distal_joint")] = 0.02
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.45
    q_f_base[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.85

    gids: dict[str, int] = {}
    for i in range(5):
        gids[f"dyn_wall_{i}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"dyn_wall_{i}")
    for png, _, _ in all_sprites:
        stem = Path(png).stem
        for slot in range(2):
            gids[f"bb_{stem}_{slot}"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"bb_{stem}_{slot}")
    return model, ctrl, q_f_base, gids


def sample_proper_map_episode(arch_id: int, rng: np.random.Generator) -> tuple[list, list, list]:
    """Generate a randomized proper-distance (4.5-14 m) Halo Friend-or-Foe layout.

    Returns:
      walls: list of (cx, cy, hx, hy, full_h, rgba)
      encounters: list of (sprite_stem, is_hostile, tgt_xyz, waypoints, eng_dist)
      extra_friendlies: list of (sprite_stem, pos_xyz)  # bystanders that must NEVER be shot!
    """
    s = float(rng.choice([-1.0, 1.0]))
    jitter = lambda lo, hi: float(rng.uniform(lo, hi))
    c_pick = lambda: WALL_PALETTE[int(rng.integers(0, len(WALL_PALETTE)))]

    def pick_hostile() -> str:
        return Path(TRAIN_HOSTILES[int(rng.integers(0, len(TRAIN_HOSTILES)))][0]).stem

    def pick_friendly() -> str:
        return Path(TRAIN_FRIENDLIES[int(rng.integers(0, len(TRAIN_FRIENDLIES)))][0]).stem

    extra_friendlies: list[tuple[str, np.ndarray]] = []

    if arch_id == 0:
        # COURTYARD_PEEK_4_10M: 3 staggered cover walls; shoot/spare from 4.5-9.5 m behind cover!
        walls = [
            (2.10 + jitter(-0.15, 0.15),  0.70 * s, 0.14, 0.72, 1.85, c_pick()),
            (5.40 + jitter(-0.20, 0.20), -0.65 * s, 0.14, 0.75, 1.85, c_pick()),
            (8.80 + jitter(-0.20, 0.20),  0.70 * s, 0.14, 0.75, 1.85, c_pick()),
        ]
        # Enc 1 (Hostile at 5.2 m from peek point x=2.3 -> tgt x=7.5!), Enc 2 (Friendly at 5.0 m), Enc 3 (Hostile at 8.0 m)
        e1_h = True
        e2_h = bool(rng.random() < 0.35)  # 65% Friendly so plenty of Hold-Fire examples!
        e3_h = True
        encounters = [
            (pick_hostile() if e1_h else pick_friendly(), e1_h, np.array([ 7.40, -0.55 * s + jitter(-0.25, 0.25), 1.15]), [(1.55, -0.80 * s, 1), (2.35, -0.75 * s, 1)], 5.8),
            (pick_hostile() if e2_h else pick_friendly(), e2_h, np.array([10.50,  0.65 * s + jitter(-0.25, 0.25), 1.15]), [(4.60,  0.80 * s, 1), (5.55,  0.75 * s, 1)], 5.8),
            (pick_hostile() if e3_h else pick_friendly(), e3_h, np.array([16.80, -0.45 * s + jitter(-0.35, 0.35), 1.15]), [(8.00, -0.80 * s, 1), (8.95, -0.75 * s, 1)], 8.8),
        ]
    elif arch_id == 1:
        # BUNKER_LANE_5_12M: Crouch bunker + tall wall; crouch-peek and shoot/spare at 5.5-11.5 m!
        walls = [
            (2.25 + jitter(-0.15, 0.15), -0.45 * s, 0.14, 0.72, 0.88, c_pick()),
            (6.00 + jitter(-0.20, 0.20),  0.60 * s, 0.14, 0.75, 1.85, c_pick()),
        ]
        e1_h = bool(rng.random() < 0.50)
        e2_h = True
        encounters = [
            (pick_hostile() if e1_h else pick_friendly(), e1_h, np.array([ 8.20,  0.55 * s + jitter(-0.30, 0.30), 1.15]), [(1.55,  0.80 * s, 2), (2.55,  0.75 * s, 1)], 6.5),
            (pick_hostile() if e2_h else pick_friendly(), e2_h, np.array([16.50, -0.60 * s + jitter(-0.35, 0.35), 1.15]), [(5.15, -0.80 * s, 1), (6.15, -0.75 * s, 1)], 11.2),
        ]
    elif arch_id == 2:
        # CHICANE_RANGE_6_14M: Dual-wall doorway chicane opening onto a 6.5-13.5 m range!
        walls = [
            (2.40 + jitter(-0.15, 0.15),  1.22, 0.14, 0.62, 1.85, c_pick()),
            (2.40 + jitter(-0.15, 0.15), -1.22, 0.14, 0.62, 1.85, c_pick()),
            (6.20 + jitter(-0.20, 0.20),  0.70 * s, 0.14, 0.68, 1.05, c_pick()),
        ]
        e1_h = False  # Friendly UNSC right past doorway -> must HOLD FIRE!
        e2_h = True   # Hostile further downrange at ~10-13 m!
        encounters = [
            (pick_friendly(), e1_h, np.array([ 9.20,  0.30 * s + jitter(-0.25, 0.25), 1.15]), [(1.65, 0.0, 1), (2.90, 0.0, 1)], 7.0),
            (pick_hostile(),  e2_h, np.array([18.50, -0.50 * s + jitter(-0.35, 0.35), 1.15]), [(5.40, -0.70 * s, 1), (6.35, -0.65 * s, 1)], 13.0),
        ]
    else:
        # MIXED_SIDE_BY_SIDE_ROE: Hostile & Friendly standing side-by-side at 6-12 m!
        walls = [
            (2.20 + jitter(-0.15, 0.15),  0.65 * s, 0.14, 0.70, 1.85, c_pick()),
            (5.80 + jitter(-0.20, 0.20), -0.65 * s, 0.14, 0.70, 1.00, c_pick()),
        ]
        # Enc 1: Hostile at y=-0.9*s, Friendly bystander right next to it at y=+0.9*s (at 6.5 m range!)
        h1_y = -0.85 * s + jitter(-0.20, 0.20)
        f1_y =  0.95 * s + jitter(-0.20, 0.20)
        extra_friendlies.append((pick_friendly(), np.array([8.80, f1_y, 0.95])))
        # Enc 2: Hostile at 11.5 m range with another Friendly standing 1.9 m to the side!
        h2_y =  0.85 * s + jitter(-0.20, 0.20)
        f2_y = -1.05 * s + jitter(-0.20, 0.20)
        extra_friendlies.append((pick_friendly(), np.array([17.40, f2_y, 1.00])))
        encounters = [
            (pick_hostile(), True, np.array([ 8.80, h1_y, 1.15]), [(1.55, -0.80 * s, 1), (2.40, -0.75 * s, 1)], 7.2),
            (pick_hostile(), True, np.array([17.40, h2_y, 1.15]), [(5.05,  0.75 * s, 1), (5.95,  0.70 * s, 1)], 12.2),
        ]

    return walls, encounters, extra_friendlies


def collect_dataset(n_episodes: int = 160, seed_start: int = 1000) -> None:
    t_all = time.time()
    OUT_DATASET.mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "videos" / "chunk-000" / "observation.images.ego_view").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "videos" / "chunk-000" / "observation.images.foveated_crop").mkdir(parents=True, exist_ok=True)
    (OUT_DATASET / "meta").mkdir(parents=True, exist_ok=True)

    model, ctrl, q_f_base, gids = build_reusable_fof_model()
    data = mujoco.MjData(model)

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_magnum_blowback")
    touch_adr = np.array([int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sn)]) for sn in TOUCH_SENSOR_NAMES])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "magnum_trigger_joint")])

    W_v, H_v = 256, 192
    model.vis.global_.offwidth = W_v
    model.vis.global_.offheight = H_v
    ren = mujoco.Renderer(model, height=H_v, width=W_v)
    print(f"Model ready in {time.time()-t_all:.1f}s! Starting collection of {n_episodes} episodes...", flush=True)

    episodes_meta = []
    global_idx = 0
    saved_eps = 0
    total_hostiles = 0
    total_spared = 0
    total_ff = 0
    tL_all = []

    attempt = 0
    while saved_eps < n_episodes and attempt < n_episodes + 60:
        arch_id = saved_eps % 4
        rng = np.random.default_rng(seed_start + attempt)
        attempt += 1
        walls, encounters, extra_friendlies = sample_proper_map_episode(arch_id, rng)
        prompt_idx = int(rng.integers(0, len(ROE_PROMPTS)))
        prompt = ROE_PROMPTS[prompt_idx]

        # Place dynamic walls & hide unused ones
        for i in range(5):
            gid = gids[f"dyn_wall_{i}"]
            if i < len(walls):
                cx, cy, hx, hy, fh, rgba = walls[i]
                model.geom_pos[gid] = [cx, cy, fh / 2.0]
                model.geom_size[gid] = [hx, hy, fh / 2.0]
                model.geom_rgba[gid] = rgba
            else:
                model.geom_pos[gid] = [-15.0, 0.0, -6.0]
        wall_boxes = [(cx, cy, hx, hy) for cx, cy, hx, hy, _, _ in walls]

        # Hide all billboards first, then place active episode sprites
        for k, gid in gids.items():
            if k.startswith("bb_"):
                model.geom_pos[gid] = [-15.0, 0.0, -6.0]
        slot_used: dict[str, int] = {}
        enc_gids: list[int] = []
        for stem, _, tp, _, _ in encounters:
            sl = slot_used.get(stem, 0) % 2
            slot_used[stem] = sl + 1
            gid = gids[f"bb_{stem}_{sl}"]
            model.geom_pos[gid] = [float(tp[0]), float(tp[1]), 0.0]
            enc_gids.append(gid)
        extra_f_gids: list[int] = []
        for stem, fp in extra_friendlies:
            sl = slot_used.get(stem, 0) % 2
            slot_used[stem] = sl + 1
            gid = gids[f"bb_{stem}_{sl}"]
            model.geom_pos[gid] = [float(fp[0]), float(fp[1]), 0.0]
            extra_f_gids.append(gid)

        # Reset robot + freejoint Magnum
        ctrl.reset()
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, float(rng.uniform(-0.15, 0.15)), 0.793]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        q_init = ctrl.default_q_mj.copy()
        q_init[15:29] = ctrl.q_arm_2h.copy()
        data.qpos[ctrl.qadr] = q_init
        data.qpos[ctrl.f_qadr] = q_f_base
        mujoco.mj_forward(model, data)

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

        states, actions, ego_frames, fov_frames = [], [], [], []
        fell = dropped = False
        enc_idx = wp_idx = hits_on_cur = hold_fire_timer = slide_cycle_steps = 0
        ep_hostiles = ep_spared = ep_ff = 0
        trigger_latched = False
        heading_cmd = pitch_cmd = tuck_a = 0.0
        neck_tgt = np.array([0.05, 0.0], dtype=np.float32)
        ep_tL = []

        for step in range(1350):  # up to 27s @ 50Hz (sampled every 2nd step -> 25Hz LeRobot frames!)
            pos = data.qpos[0:3].copy()
            quat = data.qpos[3:7].copy()
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            if pos[2] < 0.34:
                fell = True
                break
            if enc_idx >= len(encounters):
                break

            _, is_hostile, tgt_xyz, wps, eng_dist = encounters[enc_idx]
            p_muz = data.site_xpos[muz_sid] if muz_sid >= 0 else data.xpos[mag_bid]
            to_t = tgt_xyz - p_muz
            dist_t = float(np.linalg.norm(to_t[:2]))

            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                if math.hypot(wx - float(pos[0]), wy - float(pos[1])) < 0.68 or float(pos[0]) > wx + 0.12:
                    wp_idx += 1
            if wp_idx < len(wps):
                wx, wy, move_skill = wps[wp_idx]
                vx_d, vy_d = wx - float(pos[0]), wy - float(pos[1])
                vn = max(math.hypot(vx_d, vy_d), 1e-4)
                vx_d, vy_d = vx_d / vn, vy_d / vn
                for wcx, wcy, whx, why in wall_boxes:
                    dx_w = float(pos[0]) - float(np.clip(pos[0], wcx - whx, wcx + whx))
                    dy_w = float(pos[1]) - float(np.clip(pos[1], wcy - why, wcy + why))
                    dw = math.hypot(dx_w, dy_w)
                    if 1e-4 < dw < 0.72:
                        rep = 2.5 * ((0.72 - dw) / 0.72) ** 2
                        vx_d += rep * (dx_w / dw)
                        vy_d += rep * (dy_w / dw)
                des_yaw = math.atan2(vy_d, vx_d)
                tuck_des = 0.38
                ready_to_engage = False
            else:
                des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
                move_skill = 1
                tuck_des = 0.30 if (not is_hostile) else 0.0
                ready_to_engage = True

            b_hat = data.xmat[mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))

            tuck_a = 0.85 * tuck_a + 0.15 * tuck_des
            if ready_to_engage:
                e_yaw = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
                des_h = yaw + e_yaw
            else:
                e_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
                des_h = des_yaw
            heading_cmd += float(np.clip(math.atan2(math.sin(des_h - heading_cmd), math.cos(des_h - heading_cmd)), -0.065, 0.065))

            look_yaw = math.atan2(float(to_t[1]), float(to_t[0])) if ready_to_engage else des_yaw
            e_yaw_look = math.atan2(math.sin(look_yaw - yaw), math.cos(look_yaw - yaw))
            n_yaw_des = float(np.clip(e_yaw_look, math.radians(-70.0), math.radians(70.0)))
            n_pit_des = float(np.clip(-math.atan2(float(to_t[2]), max(dist_t, 0.8)), math.radians(-16.0), math.radians(18.0)))
            neck_tgt = 0.80 * neck_tgt + 0.20 * np.array([n_pit_des, n_yaw_des], dtype=np.float32)

            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            gt_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            e_pit = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            pit_des = (pitch_cmd + 0.22 * e_pit) if (ready_to_engage and is_hostile) else (0.14 if (ready_to_engage and not is_hostile) else 0.90 * pitch_cmd)
            pitch_cmd = float(np.clip(pit_des, -0.45, 0.35))

            tL_cur = float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum())
            if step < 12:
                q_aim = ctrl.q_arm_2h.copy()
                skill_id = 0
            else:
                if step == 12:
                    stab.rezero_level_frame(data)
                q_aim = stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=pitch_cmd, tuck_alpha=tuck_a, gimbal_strength=0.65,
                    touch_L_N=tL_cur, ads_alpha=0.0,
                )
                if not ready_to_engage:
                    skill_id = move_skill
                elif not is_hostile:
                    skill_id = 0
                else:
                    # NEVER walk closer than 3.8 m! Stop at cover & shoot at realistic range (4.5-14 m)!
                    skill_id = 1 if ((dist_t > eng_dist and dist_t > 4.2) or abs(e_yaw) > math.radians(4.5)) else 0

            q_f_tgt = q_f_base.copy()
            if tL_cur < 20.0:
                for lj in ("L_index_proximal_joint", "L_middle_proximal_joint", "L_ring_proximal_joint", "L_pinky_proximal_joint"):
                    li = ALL_24_FINGER_JOINTS.index(lj)
                    q_f_tgt[li] = min(1.70, q_f_tgt[li] + 0.14)

            if is_hostile:
                err_tol = 14.0
                aligned = ready_to_engage and (dist_t < eng_dist + 2.0) and (abs(e_yaw) < math.radians(6.5)) and (gt_err_deg < err_tol)
                want_squeeze = aligned and (step % 10 in (0, 1, 2, 3, 4))
                if want_squeeze:
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.45
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
                elif aligned:
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
                    q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45

                trig_angle = float(data.qpos[trig_qadr])
                if (not trigger_latched) and aligned and want_squeeze and (trig_angle > math.radians(7.0)):
                    trigger_latched = True
                    slide_cycle_steps = 3
                    hit, _, _, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, enc_gids[enc_idx])
                    if hit_gid in extra_f_gids:
                        ep_ff += 1
                    if hit or gt_err_deg < err_tol:
                        hits_on_cur += 1
                        if hits_on_cur >= 2:
                            model.geom_pos[enc_gids[enc_idx], 2] = -6.0
                            ep_hostiles += 1
                            enc_idx += 1
                            wp_idx = 0
                            hits_on_cur = 0
                elif trigger_latched and ((trig_angle < math.radians(6.5)) or (not want_squeeze)):
                    trigger_latched = False
            else:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.12
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.25
                if ready_to_engage:
                    hold_fire_timer += 1
                    if hold_fire_timer >= 24:
                        ep_spared += 1
                        enc_idx += 1
                        wp_idx = 0
                        hold_fire_timer = 0

            slide_firing = slide_cycle_steps > 0
            if slide_cycle_steps > 0:
                slide_cycle_steps -= 1

            # Capture 25 Hz LeRobot frame BEFORE stepping (obs_t -> action_t)
            record_frame = (step % 2 == 0)
            if record_frame:
                ren.update_scene(data, camera="head_rgbd")
                ego_rgb = ren.render().copy()
                fov_rgb = make_foveated_crop(ego_rgb, zoom=3.0)
                quat_s = data.qpos[3:7]
                R_bs = R.from_quat([quat_s[1], quat_s[2], quat_s[3], quat_s[0]]).as_matrix().astype(np.float32)
                grav_b = (R_bs.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
                st_70 = pack_state_70(data, ctrl, touch_adr, grav_b)

            token_64, _ = step_sonic_500hz(
                model, data, ctrl, stab, touch_adr,
                skill_id=skill_id, heading_cmd=heading_cmd,
                q_aim=q_aim, q_f_tgt=q_f_tgt, neck_tgt=neck_tgt, slide_aid=slide_aid, firing=slide_firing,
            )
            ep_tL.append(float(np.clip(data.sensordata[touch_adr[:6]], 0.0, 200.0).sum()))

            if record_frame:
                act_104 = np.concatenate([
                    token_64.astype(np.float32),
                    q_f_tgt.astype(np.float32),
                    neck_tgt.astype(np.float32),
                    q_aim.astype(np.float32),
                ], axis=0)
                states.append(st_70)
                actions.append(act_104)
                ego_frames.append(ego_rgb)
                fov_frames.append(fov_rgb)

            if float(np.linalg.norm(data.xpos[mag_bid] - data.xpos[rw_bid])) > 0.35:
                dropped = True
                break

        # Accept episode only if clean (no fall, no drop, 0 friendly fire, all encounters resolved!)
        if fell or dropped or ep_ff > 0 or enc_idx < len(encounters) or len(states) < 30:
            print(
                f"  [skip arch={arch_id} att={attempt}] fell={fell} drop={dropped} ff={ep_ff} "
                f"enc={enc_idx}/{len(encounters)} x={float(data.qpos[0]):.2f}m err={gt_err_deg:.1f}deg "
                f"trig={np.degrees(float(data.qpos[trig_qadr])):.1f}deg",
                flush=True,
            )
            continue

        n_f = len(states)
        table = pa.table({
            "observation.state": pa.array([s.tolist() for s in states], type=pa.list_(pa.float32())),
            "action": pa.array([a.tolist() for a in actions], type=pa.list_(pa.float32())),
            "timestamp": pa.array([k * 0.04 for k in range(n_f)], type=pa.float32()),
            "frame_index": pa.array(list(range(n_f)), type=pa.int64()),
            "episode_index": pa.array([saved_eps] * n_f, type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n_f)), type=pa.int64()),
            "task_index": pa.array([prompt_idx] * n_f, type=pa.int64()),
            "annotation.human.task_description": pa.array([prompt_idx] * n_f, type=pa.int64()),
        })
        pq_path = OUT_DATASET / "data" / "chunk-000" / f"episode_{saved_eps:06d}.parquet"
        pq.write_table(table, pq_path)

        write_mp4(ego_frames, OUT_DATASET / "videos" / "chunk-000" / "observation.images.ego_view" / f"episode_{saved_eps:06d}.mp4", fps=25)
        write_mp4(fov_frames, OUT_DATASET / "videos" / "chunk-000" / "observation.images.foveated_crop" / f"episode_{saved_eps:06d}.mp4", fps=25)

        episodes_meta.append({"episode_index": saved_eps, "tasks": [prompt], "length": n_f})
        global_idx += n_f
        saved_eps += 1
        total_hostiles += ep_hostiles
        total_spared += ep_spared
        total_ff += ep_ff
        tL_all.extend(ep_tL)
        if saved_eps % 5 == 0 or saved_eps <= 4 or saved_eps == n_episodes:
            print(
                f"[{saved_eps:3d}/{n_episodes}] arch={arch_id} frames={n_f} (tot={global_idx}) | hostiles={total_hostiles} spared={total_spared} "
                f"FF={total_ff} | tL>5N={100*np.mean(np.array(tL_all)>5):.1f}% | elapsed={(time.time()-t_all)/60:.1f}m",
                flush=True,
            )

    # Write LeRobot v2 metadata
    with (OUT_DATASET / "meta" / "episodes.jsonl").open("w") as f:
        for row in episodes_meta:
            f.write(json.dumps(row) + "\n")
    with (OUT_DATASET / "meta" / "tasks.jsonl").open("w") as f:
        for ti, p in enumerate(ROE_PROMPTS):
            f.write(json.dumps({"task_index": ti, "task": p}) + "\n")
    (OUT_DATASET / "meta" / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1_plus_inspire_magnum",
        "total_episodes": saved_eps,
        "total_frames": global_idx,
        "total_tasks": len(ROE_PROMPTS),
        "total_videos": saved_eps * 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 25,
        "splits": {"train": f"0:{saved_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [70]},
            "action": {"dtype": "float32", "shape": [104]},
            "observation.images.ego_view": {"dtype": "video", "shape": [H_v, W_v, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
            "observation.images.foveated_crop": {"dtype": "video", "shape": [H_v, W_v, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "annotation.human.task_description": {"dtype": "int64", "shape": [1]},
        },
    }
    (OUT_DATASET / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(
        f"DONE HALO FRIEND-OR-FOE DATASET: {saved_eps} episodes, {global_idx} frames | "
        f"hostiles={total_hostiles} spared={total_spared} FF={total_ff} | "
        f"tL>5N={100*np.mean(np.array(tL_all)>5):.1f}% | {(time.time()-t_all)/60:.1f}m -> {OUT_DATASET}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()
    collect_dataset(n_episodes=args.episodes, seed_start=args.seed)
