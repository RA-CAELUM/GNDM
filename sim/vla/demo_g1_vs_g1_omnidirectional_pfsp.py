#!/usr/bin/env python3
"""G1+ vs. G1+ Omnidirectional Tactical Duel: Robota-PD + PFSP Self-Play + `gndm_mw_apex_v7`!

Zero tank turning! Both 31-DOF Unitree G1+ robots run in the same 500 Hz zero-weld (`neq == 0`)
MuJoCo physics world with ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`):
  - Tier 1 (5 Hz Tactical Brain): Trained Robota-PD + PFSP Self-Play `TacticalPolicyNet`
      * BLUE-1: Final PFSP Champion (`tactical_pfsp_v1.pt`, league=10)
      * RED-1:  Early League Snapshot (`tactical_pfsp_early.pt`, upd 35) -> true asymmetric duel!
  - Tier 2 (50 Hz Spatial Cover): Live `CoverInferenceNet` (`cover_net_v1.pt`) on BOTH robots
  - Tier 0 (50 Hz / 500 Hz Omnidirectional WBC): `OmnidirectionalG1PlusController` (`gndm_mw_apex_v7`)
      * Decoupled `(vx, vy, wz)` circle-strafing, backpedaling, sprint-flanking, continuous crouch,
        and left/right peek-lean while keeping the `<freejoint>` Magnum locked dead-center on target!

Outputs:
  - `.agents/g1_vs_g1_omni_pfsp.mp4`
  - `.agents/g1_vs_g1_omni_pfsp_sb12.png`
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R
import torch
import yaml

from sim.tactical_evasion.cover_net import CoverInferenceNet, MAX_THREATS, MODE_NAMES
from sim.tactical_evasion.mujoco_viz import draw_tactical_inference
from sim.tactical_evasion.tactical_selfplay_env import (
    COVER_ANCHORS,
    N_TACTICAL_ACTIONS,
    TACTICAL_ACTIONS,
    has_los_2d,
    load_arena_boxes,
    raycast_cover_dist,
)
from sim.tactical_evasion.train_pfsp_robota_pd import TacticalPolicyNet
from sim.unified_wbc.omnidirectional_g1_plus_controller import OmnidirectionalG1PlusController
from sim.vla.demo_g1_vs_g1_duel import build_duel_xml
from sim.vla.eval_tactical_course_benchmark import build_ego_heightmap_auto, extract_static_cover_boxes
from sim.vla.film_comprehensive_generalization_course import fire_ballistic_raycast
from sim.vla.halo2_bot_ai import MuJoCoNavGrid
from sim.vla.halo2_combat_mechanics import Halo2Vitality
from sim.vla.preview_ringfront_halo2_combat import _label
from sim.weapons.attach_dexgrasp_to_kimodo import ALL_24_FINGER_JOINTS
from sim.weapons.mink_2h_stabilizer import Mink2HWeaponStabilizer, TOUCH_SENSOR_NAMES
from sim.weapons.test_magnum_physics_recoil import POSE_2H_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
COVER_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "cover_net_v1.pt"
PFSP_CHAMP_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "tactical_pfsp_v1.pt"
PFSP_EARLY_CKPT = REPO_ROOT / "sim" / "tactical_evasion" / "checkpoints" / "tactical_pfsp_early.pt"


@dataclass
class OmniDuelist:
    name: str
    prefix: str
    tracer_rgba: tuple[float, float, float, float]
    ctrl: OmnidirectionalG1PlusController
    stab: Mink2HWeaponStabilizer
    vit: Halo2Vitality
    policy: TacticalPolicyNet
    h_gru: torch.Tensor
    rw_bid: int
    lw_bid: int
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
    # Runtime state
    pitch_cmd: float = -0.45
    waist_yaw_cmd: float = 0.0
    prev_e_pit: float = 0.0
    prev_e_yaw: float = 0.0
    neck_tgt: np.ndarray = None  # type: ignore
    tactical_act: int = 0
    last_seen_opp: np.ndarray = None  # type: ignore
    last_seen_age: float = 0.0
    under_fire_t: float = 0.0
    incoming_dir: np.ndarray = None  # type: ignore
    slide_cycle: int = 0
    flash_steps: int = 0
    auto_cd: int = 0
    shots_fired: int = 0
    hits_landed: int = 0
    actions_used: set[str] = None  # type: ignore
    q_tgt_29: np.ndarray = None  # type: ignore
    q_f_tgt: np.ndarray = None  # type: ignore
    slide_firing: bool = False
    last_tL: float = 200.0
    last_c_out: object = None
    last_walkable: np.ndarray | None = None
    vx_f: float = 0.0
    vy_f: float = 0.0
    wz_f: float = 0.0
    sh_f: float = 0.74
    lean_f: float = 0.0


def init_omni_duelist(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str,
    prefix: str,
    tracer_rgba: tuple[float, float, float, float],
    spawn_xy: tuple[float, float],
    spawn_yaw: float,
    opp_init_xy: tuple[float, float],
    hb_name: str,
    q_f_base: np.ndarray,
    ckpt_path: Path,
    device: torch.device,
) -> OmniDuelist:
    ctrl = OmnidirectionalG1PlusController(model, prefix=prefix)
    model.dof_damping[ctrl.n_vadr[0]] = 0.35
    model.dof_damping[ctrl.n_vadr[1]] = 0.18

    pol = TacticalPolicyNet().to(device)
    pol.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    pol.eval()

    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}right_wrist_yaw_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}left_wrist_yaw_link")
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

    q0 = ctrl.root_qadr
    q_yaw = R.from_euler("z", spawn_yaw).as_quat()
    data.qpos[q0 : q0 + 3] = [spawn_xy[0], spawn_xy[1], 0.78]
    data.qpos[q0 + 3 : q0 + 7] = [q_yaw[3], q_yaw[0], q_yaw[1], q_yaw[2]]
    q_init = ctrl.default_q_mj.copy()
    q_init[15:29] = ctrl.q_arm_2h.copy()
    data.qpos[ctrl.qadr] = q_init
    data.qpos[ctrl.f_qadr] = q_f_base
    mujoco.mj_forward(model, data)

    rw_p0 = data.xpos[rw_bid].copy()
    rw_R0 = data.xmat[rw_bid].reshape(3, 3).copy()
    data.qpos[mag_qadr : mag_qadr + 3] = rw_p0 + rw_R0 @ np.array([0.1406, 0.0300, -0.0125])
    qm0 = R.from_matrix(rw_R0 @ R.from_quat([0.0, -0.050593, 0.0, 0.998719]).as_matrix()).as_quat()
    data.qpos[mag_qadr + 3 : mag_qadr + 7] = [qm0[3], qm0[0], qm0[1], qm0[2]]
    mujoco.mj_forward(model, data)

    stab = Mink2HWeaponStabilizer(
        model, data, ctrl.qadr[15:29], ctrl.vadr[15:29], rw_bid, lw_bid, ctrl.q_arm_2h, dt=0.02, root_qadr=q0
    )

    return OmniDuelist(
        name=name, prefix=prefix, tracer_rgba=tracer_rgba, ctrl=ctrl, stab=stab,
        vit=Halo2Vitality.for_unit("master_chief_g1"), policy=pol,
        h_gru=torch.zeros((1, pol.hidden), device=device),
        rw_bid=rw_bid, lw_bid=lw_bid, mag_bid=mag_bid, mag_qadr=mag_qadr, muz_sid=muz_sid,
        slide_aid=slide_aid, trig_qadr=trig_qadr, touch_adr=touch_adr,
        fc_gid=fc_gid, fx_gid=fx_gid, hb_gid=hb_gid, cam_id=cam_id,
        neck_tgt=np.array([0.04, 0.0], dtype=np.float32),
        last_seen_opp=np.array(opp_init_xy, dtype=np.float64),
        incoming_dir=np.zeros(2, dtype=np.float64),
        actions_used=set(),
        q_tgt_29=q_init.copy(),
        q_f_tgt=q_f_base.copy(),
    )


def build_policy_obs(d: OmniDuelist, my_xy: np.ndarray, vel_xy: np.ndarray, yaw: float, has_los: bool, boxes, step: int, max_steps: int) -> np.ndarray:
    """Build exact 40-d zero-privileged-info observation vector matching `tactical_selfplay_env.py`."""
    c, s = math.cos(yaw), math.sin(yaw)
    d_est = d.last_seen_opp - my_xy
    dist_est = max(float(np.linalg.norm(d_est)), 1e-4)
    dx_e = (c * d_est[0] + s * d_est[1]) / dist_est
    dy_e = (-s * d_est[0] + c * d_est[1]) / dist_est
    vx_e = (c * vel_xy[0] + s * vel_xy[1]) / 1.5
    vy_e = (-s * vel_xy[0] + c * vel_xy[1]) / 1.5
    in_kz = 1.0 if (abs(my_xy[0]) < 4.5 and abs(my_xy[1]) < 3.2) else 0.0

    rays = []
    for k in range(8):
        rd, rh = raycast_cover_dist(my_xy, yaw + k * (math.pi / 4.0), boxes, max_d=6.0)
        rays.extend([rd, rh])

    return np.array([
        my_xy[0] / 12.0, my_xy[1] / 7.0, c, s,
        vx_e, vy_e, d.vit.shield / 70.0, d.vit.health / 45.0,
        1.0 if d.sh_f < 0.65 else 0.0, min(1.0, getattr(d.vit, "time_since_damage", 4.0) / 4.0),
        1.0 if has_los else 0.0, min(1.0, dist_est / 20.0), dx_e, dy_e,
        min(1.0, d.last_seen_age / 6.0),
        1.0 if d.under_fire_t > 0.0 else 0.0,
        c * d.incoming_dir[0] + s * d.incoming_dir[1],
        -s * d.incoming_dir[0] + c * d.incoming_dir[1],
        in_kz, d.tactical_act / float(N_TACTICAL_ACTIONS),
        step / float(max_steps),
        1.0 if (my_xy[1] > 3.2) else (-1.0 if my_xy[1] < -3.2 else 0.0),
        min(1.0, (d.auto_cd * 0.02) / 0.4),
        1.0 if has_los_2d(my_xy, d.last_seen_opp, boxes, min_h=1.5) else 0.0,
        *rays,
    ], dtype=np.float32)


def step_both_omni_500hz(model: mujoco.MjModel, data: mujoco.MjData, duelists: list[OmniDuelist]) -> None:
    for _ in range(10):
        for d in duelists:
            if not d.vit.alive:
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
            q_n = data.qpos[d.ctrl.n_qadr].astype(np.float32)
            dq_n = data.qvel[d.ctrl.n_vadr].astype(np.float32)
            data.ctrl[d.ctrl.n_act] = np.clip(12.0 * (d.neck_tgt - q_n) - 1.2 * dq_n, -d.ctrl.n_lim, d.ctrl.n_lim)
            data.ctrl[d.ctrl.f_act] = d.q_f_tgt
            if d.slide_aid >= 0:
                data.ctrl[d.slide_aid] = 0.045 if d.slide_firing else 0.0
        mujoco.mj_step(model, data)


def run_omni_pfsp_duel() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cover_net = CoverInferenceNet(d_model=64, n_heads=4).to(device)
    cover_net.load_state_dict(torch.load(COVER_CKPT, map_location=device, weights_only=False)["model"])
    cover_net.eval()

    xml_path = build_duel_xml()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    assert model.neq == 0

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

    # BLUE-1 (PFSP Champion) vs RED-1 (Early League Snapshot) — TRUE ASYMMETRIC OMNIDIRECTIONAL DUEL!
    blue = init_omni_duelist(
        model, data, "BLUE-PFSP", "", (0.30, 0.75, 1.0, 0.96),
        spawn_xy=(-6.0, 2.2), spawn_yaw=-0.34, opp_init_xy=(6.0, -2.2),
        hb_name="blue_hb", q_f_base=q_f_base, ckpt_path=PFSP_CHAMP_CKPT, device=device,
    )
    red = init_omni_duelist(
        model, data, "RED-EARLY", "red_", (1.0, 0.32, 0.24, 0.96),
        spawn_xy=(6.0, -2.2), spawn_yaw=math.pi - 0.34, opp_init_xy=(-6.0, 2.2),
        hb_name="red_hb", q_f_base=q_f_base, ckpt_path=PFSP_EARLY_CKPT, device=device,
    )
    duelists = [blue, red]

    boxes_2d = load_arena_boxes()
    cover_boxes = extract_static_cover_boxes(model, data)
    nav_grid = MuJoCoNavGrid(model, data, x_bounds=(-11.8, 11.8), y_bounds=(-6.8, 6.8), cell_size=0.40, inflate_radius=0.70)

    W_r, H_r = 480, 270
    model.vis.global_.offwidth = W_r
    model.vis.global_.offheight = H_r
    ren = mujoco.Renderer(model, height=H_r, width=W_r)
    cam_chase = mujoco.MjvCamera(); cam_chase.distance = 11.5; cam_chase.elevation = -28.0; cam_chase.azimuth = 108.0
    cam_top = mujoco.MjvCamera(); cam_top.distance = 25.5; cam_top.elevation = -80.0; cam_top.azimuth = 90.0

    active_tracers: list[dict] = []
    incoming_threats: dict[str, list[dict]] = {blue.name: [], red.name: []}
    vid_frames = []
    winner: str | None = None
    post_ko_steps = 0
    max_steps = 1100

    for step in range(max_steps):
        t_sim = step * 0.02
        if winner is not None:
            post_ko_steps += 1
            if post_ko_steps >= 60:
                break

        for idx, me in enumerate(duelists):
            opp = duelists[1 - idx]
            me.vit.step(0.02)
            me.under_fire_t = max(0.0, me.under_fire_t - 0.02)
            me.last_seen_age += 0.02
            if not me.vit.alive:
                continue

            q0, v0 = me.ctrl.root_qadr, me.ctrl.root_vadr
            pos = data.qpos[q0 : q0 + 3].copy()
            vel = data.qvel[v0 : v0 + 3].copy()
            quat = data.qpos[q0 + 3 : q0 + 7].copy()
            R_b = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
            yaw = math.atan2(float(R_b[1, 0]), float(R_b[0, 0]))
            my_xy = pos[:2].copy()
            c_y, s_y = math.cos(yaw), math.sin(yaw)

            if pos[2] < 0.34:
                me.vit.health = 0.0
                me.vit.shield = 0.0
                if winner is None:
                    winner = opp.name
                continue

            oq0 = opp.ctrl.root_qadr
            opp_pos = data.qpos[oq0 : oq0 + 3].copy()
            opp_xy = opp_pos[:2].copy()
            aim_xyz = np.array([opp_pos[0], opp_pos[1], max(0.62, opp_pos[2] + 0.16)], dtype=np.float64)
            p_muz = data.site_xpos[me.muz_sid]
            to_t = aim_xyz - p_muz
            to_dist = max(float(np.linalg.norm(to_t)), 1e-4)
            to_hat = to_t / to_dist
            b_hat = data.xmat[me.mag_bid].reshape(3, 3)[:, 0]
            b_hat = b_hat / max(float(np.linalg.norm(b_hat)), 1e-6)
            b_yaw = math.atan2(float(b_hat[1]), float(b_hat[0]))
            des_yaw = math.atan2(float(to_t[1]), float(to_t[0]))
            e_yaw_b = math.atan2(math.sin(des_yaw - b_yaw), math.cos(des_yaw - b_yaw))
            e_yaw_pel = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))

            # Exact muzzle-ahead LOS check
            los_gid = np.array([-1], dtype=np.int32)
            los_hd = mujoco.mj_ray(model, data, p_muz + to_hat * 0.25, to_hat, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, los_gid)
            has_los = (los_hd < 0.0) or (los_hd >= (to_dist - 0.70)) or (int(los_gid[0]) == opp.hb_gid)
            if has_los:
                me.last_seen_opp = opp_xy.copy()
                me.last_seen_age = 0.0

            # Live 50 Hz CoverInferenceNet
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
            dg = opp_xy - my_xy
            dgn = max(float(np.linalg.norm(dg)), 1e-4)
            r_state_np = np.array([
                (c_y * vel[0] + s_y * vel[1]) / 2.0, (-s_y * vel[0] + c_y * vel[1]) / 2.0,
                (c_y * dg[0] + s_y * dg[1]) / dgn, (-s_y * dg[0] + c_y * dg[1]) / dgn, min(1.0, t_cnt / 3.0),
            ], dtype=np.float32)
            me.last_c_out = cover_net.infer_single(
                torch.from_numpy(hmap_np).to(device),
                torch.from_numpy(threats_np).to(device),
                torch.from_numpy(r_state_np).to(device),
            )
            me.last_walkable = walkable_np

            # Tier 1: Query Trained Robota-PD + PFSP `TacticalPolicyNet` at 5 Hz (every 10 steps!)
            if step >= 20 and step % 10 == 0:
                p_obs = build_policy_obs(me, my_xy, vel[:2], yaw, has_los, boxes_2d, step, max_steps)
                me.tactical_act, me.h_gru = me.policy.act_single(p_obs, me.h_gru, device, deterministic=False)
                me.actions_used.add(TACTICAL_ACTIONS[me.tactical_act])

            # Map PFSP Tactical Action -> FLUID OMNIDIRECTIONAL `(vx, vy, wz, stance_height, lean)`!
            # Notice: `wz` ALWAYS tracks the opponent while `(vx, vy)` strafes / backpedals / flanks freely!
            act = me.tactical_act
            vx_t, vy_t, sh_t, lean_t = 0.0, 0.0, 0.74, 0.0
            wz_t = float(np.clip(1.35 * e_yaw_pel, -0.75, 0.75))

            def _world_dir_to_body_v(wp_xy: np.ndarray, spd: float) -> tuple[float, float]:
                path = nav_grid.find_path(my_xy, wp_xy)
                wp = path[min(1, len(path) - 1)] if path else wp_xy
                dv = wp - my_xy
                dn = max(float(np.linalg.norm(dv)), 1e-4)
                ux, uy = dv[0] / dn, dv[1] / dn
                # Project world movement direction directly into body `(vx, vy)` — NO TANK TURNING!
                vxb = float(np.clip((c_y * ux + s_y * uy) * spd, -0.55, 1.05))
                vyb = float(np.clip((-s_y * ux + c_y * uy) * spd, -0.50, 0.50))
                return vxb, vyb

            if step < 20:
                vx_t, vy_t, wz_t = 0.0, 0.0, 0.0
            elif act == 0:  # HOLD_FIRE
                vx_t, vy_t, sh_t = 0.0, 0.0, 0.74
            elif act == 1:  # PEEK_LEFT_FIRE (lateral strafe left + lean left while aiming!)
                vx_t, vy_t, sh_t, lean_t = 0.0, 0.42, 0.72, 0.65
            elif act == 2:  # PEEK_RIGHT_FIRE (lateral strafe right + lean right while aiming!)
                vx_t, vy_t, sh_t, lean_t = 0.0, -0.42, 0.72, -0.65
            elif act == 3:  # CROUCH_COVER_FIRE (continuous crouch behind waist barrier + fire!)
                vx_t, vy_t, sh_t = 0.0, 0.0, 0.60
            elif act == 4:  # SPRINT_NORTH_GALLERY (omni flank toward North gallery!)
                vx_t, vy_t = _world_dir_to_body_v(np.array([np.clip(my_xy[0] * 0.4, -2.5, 2.5), 4.9]), 0.95)
            elif act == 5:  # SPRINT_SOUTH_GALLERY (omni flank toward South gallery!)
                vx_t, vy_t = _world_dir_to_body_v(np.array([np.clip(my_xy[0] * 0.4, -2.5, 2.5), -4.9]), 0.95)
            elif act == 6:  # SPRINT_PUSH_FLANK (diagonal flank push while keeping gun on opponent!)
                vx_t, vy_t = _world_dir_to_body_v(opp_xy, 0.90)
                vy_t = float(np.clip(vy_t + (0.35 if my_xy[1] >= 0 else -0.35), -0.50, 0.50))
            elif act == 7:  # SPRINT_RETREAT_COVER (backpedal/strafe to safest occluded cover!)
                best_anc = min(COVER_ANCHORS, key=lambda a: (0.0 if not has_los_2d(a, me.last_seen_opp, boxes_2d) else 5.0) + 0.35 * float(np.linalg.norm(a - my_xy)))
                vx_t, vy_t = _world_dir_to_body_v(best_anc, 0.85)
            elif act == 8:  # EVADE_LEFT (fast lateral circle-strafe left while aiming!)
                vx_t, vy_t = -0.15, 0.50
            elif act == 9:  # EVADE_RIGHT (fast lateral circle-strafe right while aiming!)
                vx_t, vy_t = -0.15, -0.50
            elif act == 10:  # CROUCH_ADVANCE (crouch-walk toward opponent!)
                vx_t, vy_t = _world_dir_to_body_v(opp_xy, 0.45)
                sh_t = 0.60
            elif act == 11:  # TUCK_FLANK_PUSH (strafe-advance!)
                vx_t, vy_t = _world_dir_to_body_v(opp_xy, 0.60)
                vy_t = float(np.clip(vy_t - (0.30 if my_xy[1] >= 0 else -0.30), -0.45, 0.45))

            # Smooth command slew filtering (keeps omnidirectional feet rock-solid!)
            me.vx_f = 0.82 * me.vx_f + 0.18 * vx_t
            me.vy_f = 0.82 * me.vy_f + 0.18 * vy_t
            me.wz_f = 0.80 * me.wz_f + 0.20 * wz_t
            me.sh_f = 0.90 * me.sh_f + 0.10 * sh_t
            me.lean_f = 0.85 * me.lean_f + 0.15 * lean_t

            # Active 2-DOF neck + rigid-torso waist_yaw + pitch aiming
            e_neck_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            e_neck_pit = -math.asin(float(np.clip(to_hat[2], -1.0, 1.0)))
            me.neck_tgt = np.array([float(np.clip(e_neck_pit, -0.35, 0.35)), float(np.clip(e_neck_yaw, -0.55, 0.55))], dtype=np.float32)

            if has_los:
                d_yaw = (e_yaw_b - me.prev_e_yaw) / 0.02
                me.prev_e_yaw = e_yaw_b
                me.waist_yaw_cmd = float(np.clip(me.waist_yaw_cmd + 0.08 * e_yaw_b + 0.03 * 0.02 * d_yaw, -0.38, 0.38))
                e_pit_b = math.asin(float(np.clip(to_hat[2], -1.0, 1.0))) - math.asin(float(np.clip(b_hat[2], -1.0, 1.0)))
                d_pit = (e_pit_b - me.prev_e_pit) / 0.02
                me.prev_e_pit = e_pit_b
                me.pitch_cmd = float(np.clip(me.pitch_cmd + 0.22 * e_pit_b + 0.09 * 0.02 * d_pit, -0.76, 0.40))
            else:
                me.waist_yaw_cmd *= 0.90
                me.pitch_cmd = 0.92 * me.pitch_cmd + 0.08 * (-0.48)

            me.last_tL = float(np.clip(data.sensordata[me.touch_adr[:6]], 0.0, 200.0).sum())
            if step < 12:
                q_aim = me.ctrl.q_arm_2h.copy()
            else:
                if step == 12:
                    me.stab.rezero_level_frame(data)
                q_aim = me.stab.compute_stabilized_arm_targets(
                    data, desired_pitch_rad=me.pitch_cmd, touch_L_N=me.last_tL, ads_alpha=0.12 if me.sh_f < 0.66 else 0.0
                )

            # Real physical barrel raycast + hinged trigger pull (shoot on the move while strafing!)
            ray_hit, _, hit_p, _ = fire_ballistic_raycast(model, data, p_muz, b_hat, opp.hb_gid)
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
                me.auto_cd = 10
                tracer_end = hit_p.copy() if hit_p is not None else (p_muz + b_hat * min(20.0, dgn + 1.5))
                active_tracers.append({"p0": p_muz.copy(), "p1": tracer_end, "rgba": me.tracer_rgba, "ttl": 5})
                incoming_threats[opp.name].append({"pos": p_muz.copy(), "vel": b_hat * 18.0, "ttl": 22})
                opp.under_fire_t = 0.8
                opp.incoming_dir = -to_hat[:2]
                if ray_hit:
                    me.hits_landed += 1
                    was_alive = opp.vit.alive
                    opp.vit.apply_hit("magnum", headshot=(hit_p[2] > (opp_pos[2] + 0.36)))
                    if was_alive and not opp.vit.alive and winner is None:
                        winner = me.name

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

            me.q_tgt_29 = me.ctrl.compute_targets_50hz(
                data, vx_cmd=me.vx_f, vy_cmd=me.vy_f, wz_cmd=me.wz_f,
                q_arm_14=q_aim, waist_yaw=me.waist_yaw_cmd,
                stance_height=me.sh_f, lean_cmd=me.lean_f, aim_pitch=me.pitch_cmd,
            )

        step_both_omni_500hz(model, data, duelists)

        if step % 2 == 0:
            p_b = data.qpos[blue.ctrl.root_qadr : blue.ctrl.root_qadr + 3].copy()
            p_r = data.qpos[red.ctrl.root_qadr : red.ctrl.root_qadr + 3].copy()
            mid = 0.5 * (p_b + p_r)
            sep = float(np.linalg.norm(p_b[:2] - p_r[:2]))
            cam_chase.lookat[:] = [mid[0], mid[1], 0.85]
            cam_chase.distance = float(np.clip(sep * 0.85 + 3.8, 5.5, 13.5))
            cam_chase.azimuth = 90.0 + 18.0 * math.sin(t_sim * 0.25)

            def _draw_both(scn) -> None:
                for d_v in duelists:
                    if not d_v.vit.alive or d_v.last_c_out is None or d_v.last_walkable is None:
                        continue
                    vq0 = d_v.ctrl.root_qadr
                    vpos = data.qpos[vq0 : vq0 + 3]
                    vq = data.qpos[vq0 + 3 : vq0 + 7]
                    vR = R.from_quat([vq[1], vq[2], vq[3], vq[0]]).as_matrix()
                    vyaw = math.atan2(float(vR[1, 0]), float(vR[0, 0]))
                    draw_tactical_inference(scn, vpos, vyaw, d_v.last_c_out, d_v.last_walkable, incoming_threats[d_v.name], always_show_heatmap=True, stride=2)
                for tr in active_tracers:
                    if scn.ngeom < scn.maxgeom:
                        g = scn.geoms[scn.ngeom]
                        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(tr["rgba"], dtype=np.float32))
                        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, tr["p0"], tr["p1"])
                        scn.ngeom += 1

            ren.update_scene(data, camera=cam_chase)
            _draw_both(ren.scene)
            f_chase = _label(ren.render().copy(), f"OMNI PFSP DUEL (t={t_sim:.1f}s) | WINNER: {winner or 'LIVE'} | SEP {sep:.1f}m")

            cam_top.lookat[:] = [0.0, 0.0, 0.0]
            ren.update_scene(data, camera=cam_top)
            _draw_both(ren.scene)
            f_top = _label(ren.render().copy(), f"DUAL COVERNET | BLUE {blue.hits_landed}/{blue.shots_fired} vs RED {red.hits_landed}/{red.shots_fired}")

            ren.update_scene(data, camera=blue.cam_id)
            for tr in active_tracers:
                if ren.scene.ngeom < ren.scene.maxgeom:
                    g = ren.scene.geoms[ren.scene.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(tr["rgba"], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, tr["p0"], tr["p1"])
                    ren.scene.ngeom += 1
            f_blue = _label(ren.render().copy(), f"BLUE-PFSP [{TACTICAL_ACTIONS[blue.tactical_act][:12]}] S:{blue.vit.shield:.0f} HP:{blue.vit.health:.0f} tL:{blue.last_tL:.0f}N")

            ren.update_scene(data, camera=red.cam_id)
            for tr in active_tracers:
                if ren.scene.ngeom < ren.scene.maxgeom:
                    g = ren.scene.geoms[ren.scene.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(tr["rgba"], dtype=np.float32))
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.018, tr["p0"], tr["p1"])
                    ren.scene.ngeom += 1
            f_red = _label(ren.render().copy(), f"RED-EARLY [{TACTICAL_ACTIONS[red.tactical_act][:12]}] S:{red.vit.shield:.0f} HP:{red.vit.health:.0f} tL:{red.last_tL:.0f}N")

            vid_frames.append(np.vstack([np.hstack([f_chase, f_top]), np.hstack([f_blue, f_red])]))

        for tr in list(active_tracers):
            tr["ttl"] -= 1
            if tr["ttl"] <= 0:
                active_tracers.remove(tr)

    out_mp4 = REPO_ROOT / ".agents" / "g1_vs_g1_omni_pfsp.mp4"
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
    sb_path = REPO_ROOT / ".agents" / "g1_vs_g1_omni_pfsp_sb12.png"
    Image.fromarray(grid).resize((1920, 1440), Image.Resampling.LANCZOS).save(sb_path)
    print(
        f"OMNI PFSP DUEL: winner={winner or 'DRAW'} | "
        f"BLUE-PFSP(S={blue.vit.shield:.0f}/70 HP={blue.vit.health:.0f}/45 hits={blue.hits_landed}/{blue.shots_fired} acts={sorted(blue.actions_used)}) | "
        f"RED-EARLY(S={red.vit.shield:.0f}/70 HP={red.vit.health:.0f}/45 hits={red.hits_landed}/{red.shots_fired} acts={sorted(red.actions_used)}) -> {out_mp4}"
    )


if __name__ == "__main__":
    run_omni_pfsp_duel()
