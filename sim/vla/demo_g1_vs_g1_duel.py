#!/usr/bin/env python3
"""G1+ vs. G1+ (BLUE-1 vs. RED-1) Full-Physics Tactical Duel in `g1_duel_arena.xml`.

Both 31-DOF Unitree G1+ robots run independently in the SAME 500 Hz zero-weld (`neq == 0`)
MuJoCo physics world with ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`):
  - 29-DOF Body: Frozen pretrained NVIDIA GR00T SONIC + 10-skill Kimodo-G1+ bank
  - 2-DOF Active Head: Neck pitch/yaw visual tracking of opponent
  - 24-DOF CoACD Inspire Hands + `<freejoint>` Halo CE Magnum (41 mm blowback slide + muzzle flash + hinged trigger)
  - Tier 2 Tactical Brain: Live 50 Hz `CoverInferenceNet` (`cover_net_v1.pt`) on BOTH robots
  - HUD-only Master Chief Shield/Health (`70S / 45HP`) — no visual shield bubble!

Outputs:
  - `.agents/g1_vs_g1_duel.mp4` (4-view broadcast: Broadcast Chase, Top-Down Map, BLUE-1 FPS, RED-1 FPS)
  - `.agents/g1_vs_g1_duel_sb12.png` (12-panel storyboard for visual audit)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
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
    MAX_THREATS,
    MODE_EVADE,
    MODE_NAMES,
    MODE_TAKE_COVER,
)
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference
from sim.tactical_evasion.run_motionbricks_sonic_physics import ISAACLAB_TO_MUJOCO, MUJOCO_TO_ISAACLAB
from sim.unified_wbc.run_sonic_kimodo_disappearing_targets import strip_clip_yaw_drift
from sim.unified_wbc.sonic_kimodo_g1_plus_env import SKILL_NAMES, SonicKimodoG1PlusController
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.halo2_combat_mechanics import Halo2Vitality
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.build_g1_inspire_magnum_xml import build_sonic_inspire_magnum_xml
from sim.weapons.mink_2h_stabilizer import (
    G1_ARM14_KD,
    G1_ARM14_KP,
    Mink2HWeaponStabilizer,
    TOUCH_SENSOR_NAMES,
)
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_duel_arena.xml"
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"

TEAM_TINT_BODIES = {
    "pelvis", "torso_link", "head_link", "neck_yaw_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_hip_pitch_link", "right_hip_pitch_link",
    "left_knee_link", "right_knee_link",
}

REF_ATTRS = ("name", "joint", "site", "body1", "body2", "geom", "geom1", "geom2", "objname", "camera")


def _prefix_subtree(el: ET.Element, prefix: str) -> ET.Element:
    """Deep-copy an MJCF subtree and prefix all entity names/references (leaving mesh/material/class shared)."""
    ec = copy.deepcopy(el)
    for node in ec.iter():
        for attr in REF_ATTRS:
            val = node.attrib.get(attr)
            if val is not None and val != "" and not val.startswith(prefix):
                node.attrib[attr] = f"{prefix}{val}"
    return ec


def _tint_robot_armor(pelvis_el: ET.Element, rgba: str, prefix: str = "") -> None:
    """Apply clean Red-vs-Blue team armor tint to key torso/helmet/shoulder/leg visual geoms."""
    targets = {f"{prefix}{b}" for b in TEAM_TINT_BODIES}
    for body in pelvis_el.iter("body"):
        if body.attrib.get("name", "") in targets:
            for g in body.findall("geom"):
                if g.attrib.get("contype") == "0" or g.attrib.get("group") in (None, "0", "1", "2"):
                    if "material" in g.attrib:
                        del g.attrib["material"]
                    g.attrib["rgba"] = rgba


def _add_hitbox(pelvis_el: ET.Element, prefix: str, hb_name: str) -> None:
    """Attach a zero-collision raycast hitbox geom to `torso_link` for exact physical bullet hit checks."""
    target_body = f"{prefix}torso_link"
    for body in pelvis_el.iter("body"):
        if body.attrib.get("name", "") == target_body:
            ET.SubElement(
                body, "geom", name=hb_name, type="capsule",
                fromto="0 0 0.02 0 0 0.44", size="0.18",
                rgba="0.5 0.5 0.5 0.004", contype="0", conaffinity="0", group="0",
            )
            return


def build_duel_xml() -> Path:
    """Build combined MuJoCo XML: `g1_duel_arena.xml` + BLUE-1 G1+ (Magnum) + RED-1 G1+ (Magnum)."""
    robot_xml, _ = build_sonic_inspire_magnum_xml([], use_coacd=True, use_g1_plus=True, free_magnum=True)
    r_root = ET.parse(robot_xml).getroot()
    r_asset = r_root.find("asset")
    r_wb = r_root.find("worldbody")

    # Remove default floor/walls/lights from template robot XML
    for wb_el in r_root.findall("worldbody"):
        for g in list(wb_el.findall("geom")):
            gn = g.attrib.get("name", "")
            if g.attrib.get("type") == "plane" or "floor" in gn.lower() or gn in ("wall_north", "wall_south", "wall_west", "wall_east"):
                wb_el.remove(g)
        for l in list(wb_el.findall("light")):
            wb_el.remove(l)

    # Ensure BLUE-1 pelvis freejoint has an explicit name before cloning RED-1
    blue_pelvis = next(b for b in r_wb.findall("body") if b.attrib.get("name") == "pelvis")
    blue_magnum = next(b for b in r_wb.findall("body") if b.attrib.get("name") == "halo_ce_magnum_frame")
    fj = blue_pelvis.find("freejoint")
    if fj is not None and "name" not in fj.attrib:
        fj.attrib["name"] = "pelvis_free"
    else:
        for j in blue_pelvis.findall("joint"):
            if j.attrib.get("type") == "free" and "name" not in j.attrib:
                j.attrib["name"] = "pelvis_free"

    # Clone RED-1 bodies, actuators, sensors, and contact excludes BEFORE tinting BLUE-1
    red_pelvis = _prefix_subtree(blue_pelvis, "red_")
    red_magnum = _prefix_subtree(blue_magnum, "red_")
    r_wb.append(red_pelvis)
    r_wb.append(red_magnum)

    for sec_tag in ("actuator", "sensor", "contact"):
        sec = r_root.find(sec_tag)
        if sec is not None:
            orig_children = list(sec)
            for ch in orig_children:
                sec.append(_prefix_subtree(ch, "red_"))

    # Tint BLUE-1 Cobalt Blue and RED-1 Crimson Red + attach raycast hitboxes
    _tint_robot_armor(blue_pelvis, "0.14 0.38 0.86 1.0", prefix="")
    _tint_robot_armor(red_pelvis, "0.84 0.16 0.14 1.0", prefix="red_")
    _add_hitbox(blue_pelvis, "", "blue_hb")
    _add_hitbox(red_pelvis, "red_", "red_hb")

    # Merge `g1_duel_arena.xml` visual, assets, and worldbody
    a_root = ET.parse(ARENA_XML).getroot()
    a_vis = a_root.find("visual")
    if a_vis is not None:
        r_vis = r_root.find("visual")
        if r_vis is not None:
            r_root.remove(r_vis)
        r_root.insert(0, copy.deepcopy(a_vis))

    existing_assets = {(el.tag, el.attrib.get("name", "")) for el in r_asset}
    for el in list(a_root.find("asset")):
        key = (el.tag, el.attrib.get("name", ""))
        if key not in existing_assets:
            r_asset.append(copy.deepcopy(el))
            existing_assets.add(key)

    for el in list(a_root.find("worldbody")):
        ec = copy.deepcopy(el)
        for g in ec.iter("geom"):
            if g.attrib.get("contype") != "0":
                g.attrib["contype"] = "1"
                g.attrib["conaffinity"] = "15"
        r_wb.append(ec)

    out_xml = REPO_ROOT / ".agents" / "g1_vs_g1_duel.xml"
    out_xml.write_text(ET.tostring(r_root, encoding="unicode"))
    return out_xml


@dataclass
class Duelist:
    name: str
    prefix: str
    team_rgb: tuple[int, int, int]
    tracer_rgba: tuple[float, float, float, float]
    ctrl: SonicKimodoG1PlusController
    stab: Mink2HWeaponStabilizer
    vit: Halo2Vitality
    root_qadr: int
    root_vadr: int
    rw_bid: int
    lw_bid: int
    torso_bid: int
    mag_bid: int
    mag_qadr: int
    muz_sid: int
    slide_aid: int
    trig_qadr: int
    touch_adr: np.ndarray
    fc_gid: int
    fx_gid: int
    hb_gid: int
    cam_id: int
    # Live runtime state
    heading_cmd: float = 0.0
    pitch_cmd: float = 0.0
    yaw_cmd: float = 0.0
    prev_e_pit: float = 0.0
    prev_e_yaw: float = 0.0
    neck_tgt: np.ndarray = None  # type: ignore
    skill_id: int = 0
    cover_latch_xy: np.ndarray | None = None
    cover_latch_t: float = 0.0
    cover_crouch_latch: bool = False
    slide_cycle: int = 0
    flash_steps: int = 0
    auto_cd: int = 0
    shots_fired: int = 0
    hits_landed: int = 0
    cover_blocks: int = 0
    skills_used: set[str] = None  # type: ignore
    q_tgt_29: np.ndarray = None  # type: ignore
    q_f_tgt: np.ndarray = None  # type: ignore
    slide_firing: bool = False
    last_tL: float = 200.0
    last_c_out: object = None
    last_walkable: np.ndarray | None = None
    tactical_phase_t: float = 0.0
    flank_waypoint: np.ndarray | None = None
    role: str = "flanker"  # "flanker" (aggressive break-cover flank) vs "anchor" (counter-peek & evade)
    flank_done: bool = False


def init_duelist(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str,
    prefix: str,
    team_rgb: tuple[int, int, int],
    tracer_rgba: tuple[float, float, float, float],
    spawn_xy: tuple[float, float],
    spawn_yaw: float,
    hb_name: str,
    q_f_base: np.ndarray,
    flank_wp: tuple[float, float],
) -> Duelist:
    ctrl = SonicKimodoG1PlusController(model, prefix=prefix)
    strip_clip_yaw_drift(ctrl)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    p_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis")
    p_jid = int(model.body_jntadr[p_bid])
    root_qadr = int(model.jnt_qposadr[p_jid])
    root_vadr = int(model.jnt_dofadr[p_jid])

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}left_wrist_yaw_link")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}torso_link")
    mag_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}halo_ce_magnum_frame")
    mag_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}magnum_free")])
    muz_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}magnum_muzzle_site")
    slide_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}act_magnum_blowback")
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}magnum_trigger_joint")])
    touch_adr = np.array([
        int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{prefix}{sn}")])
        for sn in TOUCH_SENSOR_NAMES
    ])
    fc_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}magnum_muzzle_flash_core")
    fx_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}magnum_muzzle_flash_cross")
    hb_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, hb_name)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{prefix}head_rgbd")

    # Place robot at spawn_xy facing spawn_yaw
    q_yaw = R.from_euler("z", spawn_yaw).as_quat()
    data.qpos[root_qadr : root_qadr + 3] = [spawn_xy[0], spawn_xy[1], 0.793]
    data.qpos[root_qadr + 3 : root_qadr + 7] = [q_yaw[3], q_yaw[0], q_yaw[1], q_yaw[2]]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    # Seat `<freejoint>` Magnum directly into right palm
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
        root_qadr=root_qadr,
    )

    return Duelist(
        name=name, prefix=prefix, team_rgb=team_rgb, tracer_rgba=tracer_rgba,
        ctrl=ctrl, stab=stab, vit=Halo2Vitality.for_unit("master_chief_g1"),
        root_qadr=root_qadr, root_vadr=root_vadr,
        rw_bid=rw_bid, lw_bid=lw_bid, torso_bid=torso_bid,
        mag_bid=mag_bid, mag_qadr=mag_qadr, muz_sid=muz_sid,
        slide_aid=slide_aid, trig_qadr=trig_qadr, touch_adr=touch_adr,
        fc_gid=fc_gid, fx_gid=fx_gid, hb_gid=hb_gid, cam_id=cam_id,
        heading_cmd=spawn_yaw,
        neck_tgt=np.array([0.04, 0.0], dtype=np.float32),
        skills_used=set(),
        q_tgt_29=q_init.copy(),
        q_f_tgt=q_f_base.copy(),
        flank_waypoint=np.array(flank_wp, dtype=np.float64),
    )


def compute_sonic_targets(data: mujoco.MjData, d: Duelist, q_aim: np.ndarray, waist_yaw_off: float = 0.0) -> np.ndarray:
    """Run frozen SONIC encoder + decoder for one duelist at 50 Hz."""
    q0, v0 = d.root_qadr, d.root_vadr
    quat = data.qpos[q0 + 3 : q0 + 7].copy()
    R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix().astype(np.float32)

    d.ctrl.skill_bank.set_skill(d.skill_id)
    q10, dq10, qw10 = d.ctrl.skill_bank.get_10frame_window()
    q10[:, 12] = np.clip(q10[:, 12] + float(waist_yaw_off), -0.45, 0.45)
    q10[:, 15:29] = q_aim[None, :]
    dq10[:, 15:29] = 0.0
    q10_il = q10[:, MUJOCO_TO_ISAACLAB]
    dq10_il = dq10[:, MUJOCO_TO_ISAACLAB]
    angvel_b = data.qvel[v0 + 3 : v0 + 6].astype(np.float32)
    grav_b = (R_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)
    q_il_rel = (data.qpos[d.ctrl.qadr].astype(np.float32) - d.ctrl.default_q_mj)[MUJOCO_TO_ISAACLAB]
    dq_il_cur = data.qvel[d.ctrl.vadr].astype(np.float32)[MUJOCO_TO_ISAACLAB]

    for buf, val in (
        (d.ctrl.hist_angvel, angvel_b), (d.ctrl.hist_q, q_il_rel),
        (d.ctrl.hist_dq, dq_il_cur), (d.ctrl.hist_act, d.ctrl.last_act_il), (d.ctrl.hist_grav, grav_b),
    ):
        if not buf:
            buf.extend([val.copy() for _ in range(10)])
        else:
            buf.append(val.copy())

    R_steer = R.from_euler("z", float(d.heading_cmd)).as_matrix().astype(np.float32)
    enc_obs = np.zeros((1, 1762), dtype=np.float32)
    for k in range(10):
        enc_obs[0, 4 + k * 29 : 4 + (k + 1) * 29] = q10_il[k]
        enc_obs[0, 294 + k * 29 : 294 + (k + 1) * 29] = dq10_il[k]
        rq = qw10[k]
        R_clip = R.from_quat([rq[1], rq[2], rq[3], rq[0]]).as_matrix().astype(np.float32)
        R_rel = R_b.T @ (R_steer @ R_clip)
        enc_obs[0, 601 + k * 6 : 601 + (k + 1) * 6] = R_rel[:, :2].reshape(6)

    token = d.ctrl.enc_sess.run(None, {d.ctrl.enc_in: enc_obs})[0][0].astype(np.float32)
    dec_obs = np.concatenate([
        token,
        np.stack(d.ctrl.hist_angvel).reshape(-1),
        np.stack(d.ctrl.hist_q).reshape(-1),
        np.stack(d.ctrl.hist_dq).reshape(-1),
        np.stack(d.ctrl.hist_act).reshape(-1),
        np.stack(d.ctrl.hist_grav).reshape(-1),
    ], axis=0)[None, :].astype(np.float32)
    act_il = d.ctrl.dec_sess.run(None, {d.ctrl.dec_in: dec_obs})[0][0]
    d.ctrl.last_act_il = act_il.copy()
    q_tgt_29 = d.ctrl.default_q_mj + act_il[ISAACLAB_TO_MUJOCO] * d.ctrl.scale_mj
    q_tgt_29[12] = float(np.clip(q_tgt_29[12] + waist_yaw_off, -0.45, 0.45))
    q_tgt_29[15:29] = q_aim
    d.ctrl.skill_bank.advance()
    return q_tgt_29


def step_both_500hz(model: mujoco.MjModel, data: mujoco.MjData, duelists: list[Duelist]) -> None:
    """Step BOTH 31-DOF G1+ robots together for 10 x 500 Hz physics substeps (ZERO cheat forces!)."""
    for _ in range(10):
        for d in duelists:
            if not d.vit.alive:
                # Defeated robot goes limp under pure gravity!
                data.ctrl[d.ctrl.act_ids] = 0.0
                data.ctrl[d.ctrl.n_act] = 0.0
                data.ctrl[d.ctrl.f_act] = 0.0
                if d.slide_aid >= 0:
                    data.ctrl[d.slide_aid] = 0.0
                continue

            q_cur = data.qpos[d.ctrl.qadr].astype(np.float32)
            dq_cur = data.qvel[d.ctrl.vadr].astype(np.float32)
            tau = d.ctrl.kp_mj * (d.q_tgt_29 - q_cur) - d.ctrl.kd_mj * dq_cur
            tL = float(np.clip(data.sensordata[d.touch_adr[:6]], 0.0, 200.0).sum())
            tR = float(np.clip(data.sensordata[d.touch_adr[6:12]], 0.0, 200.0).sum())
            tau[15:29] = d.stab.compute_arm_torques_500hz(data, d.q_tgt_29[15:29], touch_L_N=tL, touch_R_N=tR)
            data.ctrl[d.ctrl.act_ids] = np.clip(tau, -d.ctrl.eff_lim_mj, d.ctrl.eff_lim_mj)

            # 2-DOF active neck PD
            q_n = data.qpos[d.ctrl.n_qadr].astype(np.float32)
            dq_n = data.qvel[d.ctrl.n_vadr].astype(np.float32)
            data.ctrl[d.ctrl.n_act] = np.clip(
                12.0 * (d.neck_tgt - q_n) - 1.2 * dq_n, -d.ctrl.n_lim, d.ctrl.n_lim
            )
            # 24-DOF Inspire hands
            data.ctrl[d.ctrl.f_act] = d.q_f_tgt
            if d.slide_aid >= 0:
                data.ctrl[d.slide_aid] = 0.045 if d.slide_firing else 0.0
        mujoco.mj_step(model, data)


def run_duel() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    xml_path = build_duel_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0, f"Expected ZERO welds, got neq={model.neq}"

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
    mujoco.mj_resetData(model, data)

    # BLUE-1 spawns West peeking out beside front Jersey bunker (clean 15.2m LOS across open killzone!)
    # RED-1 spawns East peeking out beside front Jersey bunker; immediate long-range firefight -> side gallery flanks!
    # Asymmetric Tactical Roles to break mirror symmetry!
    # BLUE-1 ("flanker"): fires opening 15m suppressing burst (t<3.2s), then BREAKS COVER & SPRINT-FLANKS North Gallery!
    # RED-1  ("anchor"):  holds East bunker with CROUCH_AIM, EVADE_ZIGZAGs when shields dip <50, then counter-flanks South!
    blue = init_duelist(
        model, data, "BLUE-1", "", (36, 118, 255), (0.30, 0.75, 1.0, 0.96),
        spawn_xy=(-7.4, 2.0), spawn_yaw=-0.26, hb_name="blue_hb",
        q_f_base=q_f_base, flank_wp=(0.2, 3.3),
    )
    blue.role = "flanker"
    red = init_duelist(
        model, data, "RED-1", "red_", (235, 58, 52), (1.0, 0.32, 0.24, 0.96),
        spawn_xy=(7.4, -2.0), spawn_yaw=math.pi - 0.26, hb_name="red_hb",
        q_f_base=q_f_base, flank_wp=(-0.2, -3.3),
    )
    red.role = "anchor"
    duelists = [blue, red]

    # Map-agnostic static cover boxes for 50 Hz CoverInferenceNet + A* nav grid
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-11.8, 11.8), y_bounds=(-6.8, 6.8), cell_size=0.40, inflate_radius=0.72)

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 12.5; cam_chase.elevation = -28.0; cam_chase.azimuth = 108.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 25.5; cam_top.elevation = -80.0; cam_top.azimuth = 90.0

    # Active tracers: list of (p0, p1, rgba, steps_left, shooter_name, target_name)
    active_tracers: list[dict] = []
    # Simulated fast incoming threat indicators for CoverInferenceNet (last 0.4s of opponent shots)
    incoming_threats: dict[str, list[dict]] = {"BLUE-1": [], "RED-1": []}
    vid_frames = []
    winner: str | None = None
    post_ko_steps = 0

    for step in range(1100):  # up to 22 s @ 50 Hz
        t_sim = step * 0.02

        # Check end condition (allow 1.2s after KO so defeat collapse is clearly visible!)
        if winner is not None:
            post_ko_steps += 1
            if post_ko_steps >= 60:
                break

        for idx, me in enumerate(duelists):
            opp = duelists[1 - idx]
            me.vit.step(0.02)
            if not me.vit.alive:
                continue

            q0, v0 = me.root_qadr, me.root_vadr
            pos = data.qpos[q0 : q0 + 3].copy()
            vel = data.qvel[v0 : v0 + 3].copy()
            quat = data.qpos[q0 + 3 : q0 + 7].copy()
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            my_xy = pos[:2].copy()

            if pos[2] < 0.34:
                me.vit.health = 0.0
                me.vit.shield = 0.0
                if winner is None:
                    winner = opp.name
                continue

            oq0 = opp.root_qadr
            opp_pos = data.qpos[oq0 : oq0 + 3].copy()
            opp_xy = opp_pos[:2].copy()
            dg = opp_xy - my_xy
            dgn = max(float(np.linalg.norm(dg)), 1e-4)
            c_y, s_y = math.cos(yaw), math.sin(yaw)

            # 1. LIVE 50 Hz CoverInferenceNet (`cover_net_v1.pt`) using incoming opponent fire!
            threats_np = np.zeros((MAX_THREATS, 8), dtype=np.float32)
            t_list = incoming_threats[me.name]
            t_cnt = 0
            for th in list(t_list):
                th["pos"] = th["pos"] + th["vel"] * 0.02
                th["ttl"] -= 1
                if th["ttl"] <= 0:
                    t_list.remove(th)
                    continue
                if t_cnt < MAX_THREATS:
                    rel_p = th["pos"] - pos
                    px_e = c_y * rel_p[0] + s_y * rel_p[1]
                    py_e = -s_y * rel_p[0] + c_y * rel_p[1]
                    vx_e = c_y * th["vel"][0] + s_y * th["vel"][1]
                    vy_e = -s_y * th["vel"][0] + c_y * th["vel"][1]
                    ttc = min(2.0, float(np.linalg.norm(rel_p)) / max(float(np.linalg.norm(th["vel"])), 1.0))
                    threats_np[t_cnt] = [px_e / 10.0, py_e / 10.0, rel_p[2] / 2.0, vx_e / 20.0, vy_e / 20.0, th["vel"][2] / 20.0, ttc / 2.0, 1.0]
                    t_cnt += 1

            hmap_np, walkable_np = build_ego_heightmap_auto(my_xy, yaw, opp_xy, cover_boxes)
            r_state_np = np.array([
                (c_y * vel[0] + s_y * vel[1]) / 2.0,
                (-s_y * vel[0] + c_y * vel[1]) / 2.0,
                (c_y * dg[0] + s_y * dg[1]) / dgn,
                (-s_y * dg[0] + c_y * dg[1]) / dgn,
                min(1.0, t_cnt / 3.0),
            ], dtype=np.float32)
            c_out = cover_net.infer_single(
                torch.from_numpy(hmap_np).to(device),
                torch.from_numpy(threats_np).to(device),
                torch.from_numpy(r_state_np).to(device),
            )
            me.last_c_out = c_out
            me.last_walkable = walkable_np

            # Latch CoverInferenceNet cover waypoint when taking fire or shields drop
            me.cover_latch_t = max(0.0, me.cover_latch_t - 0.02)
            if (c_out.mode in (MODE_TAKE_COVER, MODE_EVADE) or me.vit.shield < 50.0) and c_out.cover_score > 0.25 and me.cover_latch_t <= 0.0 and dgn > 4.0:
                dx_e, dy_e = c_out.cover_waypoint_ego
                me.cover_latch_xy = np.array([
                    np.clip(my_xy[0] + c_y * dx_e - s_y * dy_e, -11.0, 11.0),
                    np.clip(my_xy[1] + s_y * dx_e + c_y * dy_e, -6.2, 6.2),
                ])
                me.cover_crouch_latch = c_out.stance_crouch
                me.cover_latch_t = 2.6

            # 2. Aiming geometry + LOS check
            aim_xyz = np.array([opp_pos[0], opp_pos[1], max(0.62, opp_pos[2] + 0.16)], dtype=np.float64)
            p_muz = data.site_xpos[me.muz_sid]
            to_t = aim_xyz - p_muz
            to_hat = to_t / max(float(np.linalg.norm(to_t)), 1e-6)
            b_hat = data.xmat[me.mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
            des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
            e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
            # Exact muzzle-to-opponent LOS check (starts 25 cm ahead of own muzzle so own torso/arms NEVER self-occlude!)
            to_dist = float(np.linalg.norm(to_t))
            los_gid = np.array([-1], dtype=np.int32)
            los_gg = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
            los_hd = mujoco.mj_ray(model, data, p_muz + to_hat * 0.25, to_hat, los_gg, 1, -1, los_gid)
            has_los = (los_hd < 0.0) or (los_hd >= (to_dist - 0.70)) or (int(los_gid[0]) == opp.hb_gid)

            # Check proximity to waist barriers (`z ~ 0.84m`) and tall L-walls (`z ~ 1.75m`)
            near_jersey = (
                float(np.linalg.norm(my_xy - np.array([-6.4, 0.0]))) < 2.4
                or float(np.linalg.norm(my_xy - np.array([6.4, 0.0]))) < 2.4
                or float(np.linalg.norm(my_xy - np.array([0.0, 4.35]))) < 2.2
                or float(np.linalg.norm(my_xy - np.array([0.0, -4.35]))) < 2.2
            )
            near_tall_L = (
                float(np.linalg.norm(my_xy - np.array([-6.8, 3.6]))) < 2.2
                or float(np.linalg.norm(my_xy - np.array([6.8, -3.6]))) < 2.2
                or float(np.linalg.norm(my_xy - np.array([-6.8, -3.6]))) < 2.2
                or float(np.linalg.norm(my_xy - np.array([6.8, 3.6]))) < 2.2
            )
            in_choke = (abs(my_xy[1]) > 3.6 and abs(my_xy[0]) < 3.6)

            # 3. Asymmetric Tactical Skill Selection: Opening 15m Suppressing Fire -> Break Cover & Sprint-Flank -> Crossfire!
            if me.flank_waypoint is not None and float(np.linalg.norm(me.flank_waypoint - my_xy)) < 1.5:
                me.flank_done = True

            wants_flank = (
                (not me.flank_done)
                and (
                    (me.role == "flanker" and t_sim >= 3.0)
                    or (me.role == "anchor" and (me.vit.shield < 55.0 or t_sim >= 6.5))
                )
            )

            if step < 12:
                me.skill_id = 0  # IDLE_READY settle
            elif wants_flank and me.flank_waypoint is not None:
                # BREAK COVER & SPRINT-FLANK into the North/South side shooting gallery!
                f_path = nav_grid.find_path(my_xy, me.flank_waypoint)
                wp = f_path[min(1, len(f_path) - 1)] if f_path else me.flank_waypoint
                st_yaw = math.atan2(float(wp[1] - my_xy[1]), float(wp[0] - my_xy[0]))
                e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
                me.heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - me.heading_cmd), math.cos(st_yaw - me.heading_cmd)), -0.06, 0.06))
                if me.vit.shield < 50.0 and e_st < math.radians(32.0):
                    me.skill_id = 9  # EVADE_ZIGZAG under fire while breaking cover!
                elif e_st < math.radians(28.0):
                    me.skill_id = 8  # SPRINT_FWD (1.25 m/s) flanking run!
                else:
                    me.skill_id = 1  # WALK_FWD corner pivot
            elif has_los and dgn <= 18.5 and (me.cover_latch_t <= 0.0 or me.vit.shield > 40.0):
                # ENGAGE from cover / flanking gallery! Plant within 6 deg so waist_yaw locks dead-center!
                if abs(math.degrees(e_yaw_b)) > 0.15:
                    me.heading_cmd += float(np.clip(0.95 * math.atan2(math.sin((yaw + e_yaw_b) - me.heading_cmd), math.cos((yaw + e_yaw_b) - me.heading_cmd)), -0.06, 0.06))
                if abs(e_yaw_b) > math.radians(6.0):
                    me.skill_id = 1  # WALK_FWD coarse foot-pivot
                elif near_jersey and dgn > 5.5:
                    me.skill_id = 5  # CROUCH_AIM over waist barrier!
                elif near_tall_L:
                    me.skill_id = 3 if my_xy[1] > 0 else 4  # PEEK_LEFT / PEEK_RIGHT around tall L-wall!
                else:
                    me.skill_id = 0  # IDLE_READY precision fire!
            elif me.cover_latch_t > 0.0 and me.cover_latch_xy is not None:
                d_cov = float(np.linalg.norm(me.cover_latch_xy - my_xy))
                if d_cov > 0.90:
                    c_path = nav_grid.find_path(my_xy, me.cover_latch_xy)
                    wp = c_path[min(1, len(c_path) - 1)] if c_path else me.cover_latch_xy
                    st_yaw = math.atan2(float(wp[1] - my_xy[1]), float(wp[0] - my_xy[0]))
                    e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
                    me.heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - me.heading_cmd), math.cos(st_yaw - me.heading_cmd)), -0.055, 0.055))
                    if (c_out.mode == MODE_EVADE or me.vit.shield < 55.0) and e_st < math.radians(32.0):
                        me.skill_id = 9  # EVADE_ZIGZAG under fire!
                    elif me.cover_crouch_latch or near_jersey:
                        me.skill_id = 2  # CROUCH_WALK
                    elif e_st < math.radians(25.0):
                        me.skill_id = 8  # SPRINT_FWD
                    else:
                        me.skill_id = 1  # WALK_FWD
                else:
                    me.heading_cmd += float(np.clip(math.atan2(math.sin((yaw + e_yaw_b) - me.heading_cmd), math.cos((yaw + e_yaw_b) - me.heading_cmd)), -0.05, 0.05))
                    if near_jersey or me.cover_crouch_latch:
                        me.skill_id = 5  # CROUCH_AIM over waist cover!
                    elif near_tall_L:
                        me.skill_id = 3 if my_xy[1] > 0 else 4  # PEEK_LEFT / PEEK_RIGHT
                    else:
                        me.skill_id = 7  # SNAP_AIM_3PT
            else:
                g_path = nav_grid.find_path(my_xy, opp_xy)
                wp = g_path[min(1, len(g_path) - 1)] if g_path else opp_xy
                st_yaw = math.atan2(float(wp[1] - my_xy[1]), float(wp[0] - my_xy[0]))
                e_st = abs(math.atan2(math.sin(st_yaw - yaw), math.cos(st_yaw - yaw)))
                me.heading_cmd += float(np.clip(math.atan2(math.sin(st_yaw - me.heading_cmd), math.cos(st_yaw - me.heading_cmd)), -0.055, 0.055))
                if in_choke:
                    me.skill_id = 6  # TUCK_MOVE
                elif near_jersey:
                    me.skill_id = 2  # CROUCH_WALK
                elif e_st < math.radians(25.0) and dgn > 6.0:
                    me.skill_id = 8  # SPRINT_FWD
                else:
                    me.skill_id = 1  # WALK_FWD

            me.skills_used.add(SKILL_NAMES[me.skill_id])
            tuck_now = 0.38 if me.skill_id == 6 else (0.25 if me.skill_id in (8, 9) else 0.0)

            # Active 2-DOF neck visual tracking + critically-damped rigid-torso waist_yaw fine aiming (ZERO 2H arm shear!)
            if has_los and me.skill_id not in (8, 9):
                d_yaw = (e_yaw_b - me.prev_e_yaw) / 0.02
                me.prev_e_yaw = e_yaw_b
                me.yaw_cmd = float(np.clip(me.yaw_cmd + 0.07 * e_yaw_b + 0.03 * 0.02 * d_yaw, -0.35, 0.35))
            else:
                me.yaw_cmd *= 0.88
            yaw_arm_cmd = 0.0  # Keep 2H arm triangle 100% rigid; waist_yaw_joint handles fine yaw!
            e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
            me.neck_tgt = np.array([
                float(np.clip(e_neck_pit, -0.35, 0.35)),
                float(np.clip(e_neck_yaw, -0.55, 0.55)),
            ], dtype=np.float32)

            e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
            d_pit = (e_pit_b - me.prev_e_pit) / 0.02
            me.prev_e_pit = e_pit_b
            if has_los and me.skill_id not in (8, 9):
                me.pitch_cmd = float(np.clip(me.pitch_cmd + 0.22 * e_pit_b + 0.10 * 0.02 * d_pit, -0.76, 0.40))
            else:
                # Hold level 2H carry while sprinting/evading so Magnum never slips in the hand!
                me.pitch_cmd = float(0.92 * me.pitch_cmd + 0.08 * (-0.50))

            me.last_tL = float(np.clip(data.sensordata[me.touch_adr[:6]], 0.0, 200.0).sum())
            if step < 12:
                q_aim = me.ctrl.q_arm_2h.copy()
            else:
                if step == 12:
                    me.stab.rezero_level_frame(data)
                ads_lift = 0.15 if (me.skill_id in (2, 5) or pos[2] < 0.62) else 0.0
                q_aim = me.stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=me.pitch_cmd, desired_yaw_rad=yaw_arm_cmd,
                    tuck_alpha=tuck_now, gimbal_strength=0.92, touch_L_N=me.last_tL, ads_alpha=ads_lift,
                )

            # Exact physical Magnum raycast strictly along barrel `b_hat` (ZERO fake aim!)
            # Pull trigger whenever barrel is within 4.5 deg of opponent with LOS (real hits AND real misses/suppressing fire!)
            ray_hit, _, hit_p, hit_gid = fire_ballistic_raycast(model, data, p_muz, b_hat, opp.hb_gid)
            ang_err_deg = math.degrees(math.acos(float(np.clip(np.dot(b_hat, to_hat), -1.0, 1.0))))
            wants_fire = has_los and opp.vit.alive and (ray_hit or ang_err_deg < 3.5) and dgn <= 18.5
            q_f_tgt = q_f_base.copy()
            if wants_fire:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 1.48
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 1.68
            else:
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_proximal_joint")] = 0.25
                q_f_tgt[ALL_24_FINGER_JOINTS.index("R_index_intermediate_joint")] = 0.45
            me.q_f_tgt = q_f_tgt

            trig_deg = math.degrees(float(data.qpos[me.trig_qadr]))
            if me.auto_cd > 0:
                me.auto_cd -= 1
            if wants_fire and trig_deg > 7.0 and me.auto_cd == 0:
                me.shots_fired += 1
                me.slide_cycle = 2
                me.flash_steps = 3
                me.auto_cd = 10  # ~5 Hz controlled Magnum cadence!
                tracer_end = hit_p.copy() if hit_p is not None else (p_muz + b_hat * min(20.0, dgn + 1.5))
                active_tracers.append({
                    "p0": p_muz.copy(), "p1": tracer_end,
                    "rgba": me.tracer_rgba, "ttl": 5,
                })
                # Feed EVERY fired shot (hits AND near-misses!) into opponent's CoverInferenceNet for real suppression!
                incoming_threats[opp.name].append({
                    "pos": p_muz.copy(), "vel": b_hat * 18.0, "ttl": 22,
                })
                if ray_hit:
                    me.hits_landed += 1
                    was_alive = opp.vit.alive
                    opp.vit.apply_hit("magnum", headshot=(hit_p[2] > (opp_pos[2] + 0.36)))
                    if was_alive and not opp.vit.alive and winner is None:
                        winner = me.name

            # Muzzle flash & blowback slide visuals
            flash_int = 1.0 if me.flash_steps >= 2 else (0.45 if me.flash_steps == 1 else 0.0)
            if me.fc_gid >= 0:
                model.geom_rgba[me.fc_gid, 3] = flash_int * 0.96
            if me.fx_gid >= 0:
                model.geom_rgba[me.fx_gid, 3] = flash_int * 0.85
            if me.flash_steps > 0:
                me.flash_steps -= 1
            me.slide_firing = me.slide_cycle > 0
            if me.slide_cycle > 0:
                me.slide_cycle -= 1

            # Compute 50 Hz SONIC targets for this duelist (with rigid-torso waist_yaw fine aiming!)
            me.q_tgt_29 = compute_sonic_targets(data, me, q_aim, waist_yaw_off=me.yaw_cmd)

        # Step BOTH robots together in 500 Hz physics!
        step_both_500hz(model, data, duelists)

        # Render 4-view broadcast every 2nd step (25 fps)
        if step % 2 == 0:
            p_b = data.qpos[blue.root_qadr : blue.root_qadr + 3].copy()
            p_r = data.qpos[red.root_qadr : red.root_qadr + 3].copy()
            mid = 0.5 * (p_b + p_r)
            sep = float(np.linalg.norm(p_b[:2] - p_r[:2]))
            cam_chase.lookat[:] = [mid[0], mid[1], 0.85]
            cam_chase.distance = float(np.clip(sep * 0.85 + 3.5, 5.2, 12.5))
            cam_chase.azimuth = 90.0 + 18.0 * math.sin(t_sim * 0.25)

            # Draw BOTH robots' live 50 Hz CoverInferenceNet spatial heatmaps + halo rings simultaneously!
            def _draw_both_cover_inferences(scn) -> None:
                for d_viz in duelists:
                    if not d_viz.vit.alive or d_viz.last_c_out is None or d_viz.last_walkable is None:
                        continue
                    vq0 = d_viz.root_qadr
                    vpos = data.qpos[vq0 : vq0 + 3]
                    vq = data.qpos[vq0 + 3 : vq0 + 7]
                    vR = R.from_quat([vq[1], vq[2], vq[3], vq[0]]).as_matrix()
                    vyaw = math.atan2(float(vR[1, 0]), float(vR[0, 0]))
                    draw_tactical_inference(
                        scn, vpos, vyaw, d_viz.last_c_out, d_viz.last_walkable,
                        incoming_threats[d_viz.name], always_show_heatmap=True, stride=2,
                    )

            def _draw_tracers(scn) -> None:
                for tr in active_tracers:
                    if scn.ngeom < scn.maxgeom:
                        g = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(tr["rgba"], dtype=np.float32))
                        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, tr["p0"], tr["p1"])
                        scn.ngeom += 1

            # 1. Broadcast Chase Cam (shows BOTH CoverInferenceNet overlays + tracers!)
            ren.update_scene(data, camera=cam_chase)
            _draw_both_cover_inferences(ren.scene)
            _draw_tracers(ren.scene)
            f_chase = _label(
                ren.render().copy(),
                f"G1+ KILLZONE DUEL (t={t_sim:.1f}s) | WINNER: {winner or 'LIVE'} | SEP {sep:.1f}m",
            )

            # 2. Top-Down Tactical Map (shows BOTH CoverInferenceNet overlays + tracers!)
            cam_top.lookat[:] = [0.0, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            _draw_both_cover_inferences(ren.scene)
            _draw_tracers(ren.scene)
            f_top = _label(
                ren.render().copy(),
                f"DUAL COVERNET | BLUE {blue.hits_landed}/{blue.shots_fired} vs RED {red.hits_landed}/{red.shots_fired}",
            )

            # 3. BLUE-1 FPS
            b_mode = MODE_NAMES[blue.last_c_out.mode] if blue.last_c_out is not None else "ADV"
            r_mode = MODE_NAMES[red.last_c_out.mode] if red.last_c_out is not None else "ADV"
            ren.update_scene(data, camera=blue.cam_id)
            _draw_tracers(ren.scene)
            f_blue = _label(
                ren.render().copy(),
                f"BLUE [{SKILL_NAMES[blue.skill_id]}|{b_mode[:3]}] S:{blue.vit.shield:.0f} HP:{blue.vit.health:.0f} tL:{blue.last_tL:.0f}N",
            )

            # 4. RED-1 FPS
            ren.update_scene(data, camera=red.cam_id)
            _draw_tracers(ren.scene)
            f_red = _label(
                ren.render().copy(),
                f"RED [{SKILL_NAMES[red.skill_id]}|{r_mode[:3]}] S:{red.vit.shield:.0f} HP:{red.vit.health:.0f} tL:{red.last_tL:.0f}N",
            )

            vid_frames.append(np.vstack([np.hstack([f_chase, f_top]), np.hstack([f_blue, f_red])]))

        for tr in list(active_tracers):
            tr["ttl"] -= 1
            if tr["ttl"] <= 0:
                active_tracers.remove(tr)

    out_mp4 = REPO_ROOT / ".agents" / "g1_vs_g1_duel.mp4"
    h, w, _ = vid_frames[0].shape
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert proc.stdin is not None
    for fr in vid_frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    idxs = np.linspace(0, len(vid_frames) - 1, 12, dtype=int)
    grid = np.vstack([np.hstack([vid_frames[i] for i in idxs[r * 3 : (r + 1) * 3]]) for r in range(4)])
    sb_path = REPO_ROOT / ".agents" / "g1_vs_g1_duel_sb12.png"
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(sb_path)

    all_skills = sorted(blue.skills_used | red.skills_used)
    print(
        f"G1+ vs G1+ DUEL: winner={winner or 'DRAW'} | "
        f"BLUE(S={blue.vit.shield:.0f}/70 HP={blue.vit.health:.0f}/45 hits={blue.hits_landed}/{blue.shots_fired} skills={sorted(blue.skills_used)}) | "
        f"RED(S={red.vit.shield:.0f}/70 HP={red.vit.health:.0f}/45 hits={red.hits_landed}/{red.shots_fired} skills={sorted(red.skills_used)}) | "
        f"TOTAL_SKILLS_USED({len(all_skills)})={all_skills} -> {out_mp4}"
    )


if __name__ == "__main__":
    run_duel()
