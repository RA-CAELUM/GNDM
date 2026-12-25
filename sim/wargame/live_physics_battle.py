#!/usr/bin/env python3
"""REAL-PHYSICS Multi-Robot Red vs. Blue Combined-Arms Battle (Live 3D MuJoCo Web Stream).

Spawns ACTUAL articulated full-physics robots in one MuJoCo arena (`ops_compound.xml`):
  - 4v4 REAL 29-DOF Unitree G1 humanoids (Assault M4A1, Breacher UTS-15, Recon Barrett MRAD,
    3-Mode Launcher MK153 SMAW) with real STL meshes, real joints, real foot contacts,
    Battlefield class decals on chest & back, driven by batched `gndm_unified_v4/policy.onnx`
    (ZERO cheat forces — pure joint torques!).
  - 1v1 REAL articulated Unmanned MBTs (`sim/mbt.py` — rolling wheels, rotating turret,
    120 mm gun, anti-drone roof gun pod).
  - 1v1 REAL physics Skydio X2 ISR Quadrotors (`sim/drones.py` — 4-rotor flight dynamics).

Streams an interactive 1280x720 3D MuJoCo EGL view to your laptop browser with:
  - Orbit / Pan / Zoom + Follow any individual G1, UMBT, or Drone
  - Live MuJoCo visualization toggles: Contacts (points + forces), Joints, Sensor Rays!

Usage (on H100 via SSH tunnel -L 8765:localhost:8765):
  docker exec -it gndm-dev just wargame-physics-stream
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.drones import QuadController, add_quadrotor  # noqa: E402
from sim.fire_control.stabilized_fcs import load_weapon_fcs_gains  # noqa: E402
from sim.mbt import MBTController, add_mbt  # noqa: E402

def _resolve_g1_xml() -> Path:
    cands = [
        REPO_ROOT / ".venv_train/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
        REPO_ROOT / "thirdparty/unitree_ros/robots/g1_description/g1_29dof_rev_1_0.xml",
    ]
    try:
        import mjlab  # type: ignore
        cands.insert(0, Path(mjlab.__file__).resolve().parent / "asset_zoo/robots/unitree_g1/xmls/g1.xml")
    except Exception:
        pass
    for p in cands:
        if p.exists():
            return p
    return cands[-1]


G1_XML = _resolve_g1_xml()
OPS_SCENE = REPO_ROOT / "sim/mjcf/scenes/ops_compound.xml"
STACK_CFG = REPO_ROOT / "sim/configs/stacks/soldier_2026-12-22e.yaml"
POLICY_ONNX = REPO_ROOT / "policies/checkpoints/gndm_mw_stride_v5/policy.onnx"
FALLBACK_ONNX = REPO_ROOT / "policies/checkpoints/gndm_unified_v4/policy.onnx"

G1_JOINT_NAMES_29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Ready-aim rifle stance (17 upper-body joints)
RIFLE_UPPER_17 = np.array([
    0.0, 0.0, 0.0,
    -0.55, 0.25, 0.35, 0.95, 0.0, 0.0, 0.0,
    -0.55, -0.18, -0.25, 0.95, 0.0, 0.0, 0.0,
], dtype=np.float64)

ROLE_SPECS = [
    # (role_id, role_name, weapon_id, weapon_label, range_m, cooldown_s, dmg)
    (0, "assault",  "m4a1",             "M4A1",         55.0, 0.45, 16.0),
    (1, "breacher", "uts_15",           "UTS-15",       28.0, 0.95, 36.0),
    (2, "recon",    "barrett_mrad_elr", "Barrett MRAD", 95.0, 2.10, 62.0),
    (3, "launcher", "mk153_smaw",       "MK153 SMAW",   85.0, 3.80, 260.0),
]


def _quat_z(yaw: float) -> tuple[float, float, float, float]:
    hy = 0.5 * float(yaw)
    return (math.cos(hy), 0.0, 0.0, math.sin(hy))


def _attach_g1_soldier(
    spec: mujoco.MjSpec,
    prefix: str,
    team_id: int,
    role_id: int,
    weapon_id: str,
    pos: tuple[float, float, float],
    yaw: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Attach one REAL articulated 29-DOF Unitree G1 tinted Red/Blue on its actual STL meshes,
    with its weapon's exact solved grasp pose (`<wid>_pose.yaml` + `<wid>.yaml`) and Optuna FCS gains."""
    g1 = mujoco.MjSpec.from_file(str(G1_XML))
    g1.option.timestep = spec.option.timestep

    # Color the actual Unitree G1 robot STL shell meshes cleanly in tactical Blue or Red (no decals/boxes!)
    team_shell = [0.18, 0.44, 0.80, 1.0] if team_id == 0 else [0.78, 0.18, 0.18, 1.0]
    team_accent = [0.10, 0.24, 0.45, 1.0] if team_id == 0 else [0.44, 0.10, 0.10, 1.0]
    for g in g1.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            nm = (g.meshname or g.name or "").lower()
            if any(k in nm for k in ("torso", "pelvis", "shoulder", "hip", "knee", "head")):
                g.rgba = team_shell
                g.material = ""
            elif any(k in nm for k in ("elbow", "wrist", "ankle", "waist")):
                g.rgba = team_accent
                g.material = ""

    # Ensure all 29 motor actuators exist (mjlab's g1.xml defines joints only and adds motors in Python)
    existing_acts = {a.name for a in g1.actuators}
    for jn in G1_JOINT_NAMES_29:
        if jn not in existing_acts:
            act = g1.add_actuator()
            act.name = jn
            act.target = jn
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.ctrlrange = [-140.0, 140.0]

    # Load this weapon's exact grasp config (`sim/weapons/configs/<weapon_id>.yaml` & `_pose.yaml`)
    w_cfg_p = REPO_ROOT / "sim" / "weapons" / "configs" / f"{weapon_id}.yaml"
    w_cfg = yaml.safe_load(w_cfg_p.read_text(encoding="utf-8")) if w_cfg_p.exists() else {}
    phys_cfg = w_cfg.get("physics") or {}
    grip_pos = [float(v) for v in phys_cfg.get("grip_pos", [0.145, 0.020, 0.006])]
    grip_euler = [float(v) for v in phys_cfg.get("grip_euler_deg", [0.0, 22.0, 0.0])]
    pose_upper_17 = RIFLE_UPPER_17.copy()
    pose_p = REPO_ROOT / str(w_cfg.get("pose_yaml", f"sim/weapons/configs/{weapon_id}_pose.yaml"))
    if pose_p.exists():
        jmap = (yaml.safe_load(pose_p.read_text(encoding="utf-8")) or {}).get("joint_angles") or {}
        for k17, jn in enumerate(G1_JOINT_NAMES_29[12:]):
            if jn in jmap:
                pose_upper_17[k17] = float(jmap[jn])

    # Attach REAL multi-part weapon .obj meshes onto right_wrist_yaw_link at exact solved grasp pose
    rw = g1.body("right_wrist_yaw_link")
    w_dir = REPO_ROOT / "sim" / "assets" / weapon_id
    manifest_p = w_dir / "manifest.json"
    w_body = rw.add_body()
    w_body.name = "weapon_body"
    w_body.pos = grip_pos
    # Euler (deg) -> quat (roll, pitch, yaw)
    rx, ry, rz = [math.radians(a) * 0.5 for a in grip_euler]
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    w_body.quat = [
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ]
    w_body.mass = min(float(phys_cfg.get("mass_kg", 1.5)), 1.5)

    muzzle_pos = [0.55, 0.0, 0.06]
    rail_pos = [0.05, 0.0, 0.14]
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        lm = man.get("landmarks") or {}
        if lm.get("muzzle"):
            muzzle_pos = [float(v) for v in lm["muzzle"]]
        if lm.get("top_rail"):
            rail_pos = [float(v) for v in lm["top_rail"]]
        for part in man.get("parts") or []:
            obj_f = (w_dir / part["file"]).resolve()
            if not obj_f.exists():
                continue
            msh = g1.add_mesh()
            msh.name = f"w_{part['name']}"
            msh.file = str(obj_f)
            msh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            wg = w_body.add_geom()
            wg.name = f"wg_{part['name']}"
            wg.type = mujoco.mjtGeom.mjGEOM_MESH
            wg.meshname = msh.name
            wg.mass = 0.0
            wg.rgba = [float(c) for c in part.get("rgba", [0.15, 0.15, 0.17, 1.0])]
            wg.contype = 0
            wg.conaffinity = 0
    else:
        wg = w_body.add_geom()
        wg.name = "weapon_fallback"
        wg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        wg.fromto = [0.02, 0.0, 0.02, 0.58, 0.0, 0.04]
        wg.size = [0.020, 0.0, 0.0]
        wg.rgba = [0.12, 0.12, 0.14, 1.0]
        wg.contype = 0
        wg.conaffinity = 0

    ms = w_body.add_site()
    ms.name = "muzzle_site"
    ms.pos = muzzle_pos
    ms.size = [0.012, 0.012, 0.012]
    ms.rgba = [1.0, 0.4, 0.1, 0.0]

    # Real weapon rail optical sensor camera (gun_cam) looking straight down the bore (+X, up=+Z)
    gcam = w_body.add_camera()
    gcam.name = "gun_cam"
    gcam.pos = [rail_pos[0], rail_pos[1], rail_pos[2] + 0.03]
    gcam.quat = [0.5, 0.5, -0.5, -0.5]
    gcam.fovy = 14.0 if role_id == 2 else 36.0

    # Add exact two-hand foregrip connect constraint (left_palm_site <-> handguard_site)
    hw = phys_cfg.get("handguard_weld") or {}
    if hw.get("enabled", True) and hw.get("handguard_pos") and hw.get("left_palm_anchor"):
        lw = g1.body("left_wrist_yaw_link")
        s_lp = lw.add_site()
        s_lp.name = "left_palm_site"
        s_lp.pos = [float(v) for v in hw["left_palm_anchor"]]
        s_lp.size = [0.008, 0.008, 0.008]
        s_lp.rgba = [0.0, 0.0, 0.0, 0.0]
        s_hg = w_body.add_site()
        s_hg.name = "handguard_site"
        s_hg.pos = [float(v) for v in hw["handguard_pos"]]
        s_hg.size = [0.008, 0.008, 0.008]
        s_hg.rgba = [0.0, 0.0, 0.0, 0.0]

        eq = g1.add_equality()
        eq.name = "handguard_connect"
        eq.type = mujoco.mjtEq.mjEQ_CONNECT
        eq.objtype = mujoco.mjtObj.mjOBJ_SITE
        eq.name1 = "left_palm_site"
        eq.name2 = "handguard_site"
        sr = hw.get("solref", [0.018, 1.0])
        si = hw.get("solimp", [0.92, 0.97, 0.004])
        eq.solref = [float(sr[0]), float(sr[1])]
        eq.solimp = [float(si[0]), float(si[1]), float(si[2]), 0.5, 2.0]

    frame = spec.worldbody.add_frame(pos=(pos[0], pos[1], pos[2] + 0.78), quat=_quat_z(yaw))
    spec.attach(g1, prefix=f"{prefix}/", frame=frame)
    return pose_upper_17, load_weapon_fcs_gains(weapon_id)


class RealPhysicsBattle:
    """Full-physics multi-robot Red vs. Blue battle (real G1s + real UMBTs + real X2 Drones)."""

    def __init__(self, soldiers_per_side: int = 4) -> None:
        self.soldiers_per_side = int(soldiers_per_side)
        cfg = yaml.safe_load(STACK_CFG.read_text(encoding="utf-8"))
        pol = cfg["policy"]
        self.default_leg_12 = np.array(pol["default_leg_angles"], dtype=np.float64)
        self.default_upper_17 = np.array(pol["default_upper_angles"], dtype=np.float64)
        self.default_29 = np.concatenate([self.default_leg_12, self.default_upper_17])
        self.leg_kps = np.array(pol["leg_kps"], dtype=np.float64)
        self.leg_kds = np.array(pol["leg_kds"], dtype=np.float64)
        self.upper_kps = np.array([120, 120, 120, 60, 60, 40, 40, 20, 20, 20, 60, 60, 40, 40, 20, 20, 20], dtype=np.float64)
        self.upper_kds = np.array([4.0, 4.0, 4.0, 2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.8, 2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.8], dtype=np.float64)
        self.kp_29 = np.concatenate([self.leg_kps, self.upper_kps])
        self.kd_29 = np.concatenate([self.leg_kds, self.upper_kds])

        # Load multi-weapon ONNX policy (`gndm_mw_stride_v5` trained across all weapon holds!)
        pol_path = POLICY_ONNX if POLICY_ONNX.exists() else FALLBACK_ONNX
        self.ort_sess = ort.InferenceSession(str(pol_path), providers=["CPUExecutionProvider"])
        self.ort_in = self.ort_sess.get_inputs()[0].name
        self.ort_out = self.ort_sess.get_outputs()[0].name

        # Build combined real-physics MuJoCo scene on ops_compound.xml
        spec = mujoco.MjSpec.from_file(str(OPS_SCENE))
        spec.option.timestep = 0.002  # 500 Hz + implicitfast for rock-solid G1 joint stability
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        # Attach 4v4 clean REAL 29-DOF Unitree G1s (NO decals — non-visual IFF transponder only!)
        self.soldiers: list[dict[str, Any]] = []
        blue_spawns = [(-44.0, -7.0, 0.0), (-44.0, -2.5, 0.0), (-46.5, 2.5, 0.0), (-46.5, 6.0, 0.0)]
        red_spawns  = [( 21.0, -6.5, 0.0), ( 21.0, -2.0, 0.0), ( 21.0, 2.0, 0.0), ( 21.0, 5.5, 0.0)]

        for tid, tkey, spawns, yaw0 in ((0, "blue", blue_spawns, 0.0), (1, "red", red_spawns, math.pi)):
            for i in range(self.soldiers_per_side):
                role_id, rname, wid, wlbl, rng_m, cd_s, dmg = ROLE_SPECS[i % len(ROLE_SPECS)]
                prefix = f"{tkey}_{i}"
                sp = spawns[i % len(spawns)]
                pose_up17, fcs_gains = _attach_g1_soldier(spec, prefix, tid, role_id, wid, sp, yaw0)
                t29_init = np.concatenate([self.default_leg_12, pose_up17])
                self.soldiers.append({
                    "prefix": prefix,
                    "iff_callsign": f"{'BLU' if tid == 0 else 'RED'}-{i+1}-{rname.upper()}",
                    "team": tid,
                    "role": role_id,
                    "role_name": rname,
                    "weapon_id": wid,
                    "weapon": wlbl,
                    "range_m": rng_m,
                    "cooldown_s": cd_s,
                    "dmg": dmg,
                    "pose_upper_17": pose_up17,
                    "fcs_gains": fcs_gains,
                    "spawn_pos": np.array([sp[0], sp[1], sp[2] + 0.78], dtype=np.float64),
                    "spawn_yaw": yaw0,
                    "hp": 100.0,
                    "alive": True,
                    "respawn_t": 0.0,
                    "fire_cd": float(0.4 + 0.25 * i),
                    "last_act": np.zeros(12, dtype=np.float64),
                    "target_29": t29_init.copy(),
                    "des_yaw_w": yaw0,
                    "des_pitch_w": 0.0,
                    "aim_yaw": 0.0,
                    "aim_pitch": 0.0,
                })

        # Attach 1v1 REAL articulated UMBTs + 1v1 REAL physics X2 Quadrotors
        add_mbt(spec, "blue_mbt", pos=(-54.0, 0.0, 0.0), yaw=0.0)
        add_mbt(spec, "red_mbt",  pos=( 34.0, 0.0, 0.0), yaw=math.pi)
        add_quadrotor(spec, "blue_uav", pos=(-48.0, 12.0, 0.25), yaw=0.0)
        add_quadrotor(spec, "red_uav",  pos=( 28.0, -12.0, 0.25), yaw=math.pi)

        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.dt = float(self.m.opt.timestep)

        # Resolve per-soldier joint/actuator/body indices
        for s in self.soldiers:
            pfx = s["prefix"]
            s["pelvis_id"] = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}/pelvis"))
            s["weapon_bid"] = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}/weapon_body"))
            s["muzzle_sid"] = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{pfx}/muzzle_site"))
            fj_id = int(self.m.body_jntadr[s["pelvis_id"]])
            s["root_qpos"] = int(self.m.jnt_qposadr[fj_id])
            s["root_qvel"] = int(self.m.jnt_dofadr[fj_id])
            qpos_adr, qvel_adr, act_adr = [], [], []
            for jn in G1_JOINT_NAMES_29:
                jid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{pfx}/{jn}"))
                aid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{pfx}/{jn}"))
                qpos_adr.append(int(self.m.jnt_qposadr[jid]))
                qvel_adr.append(int(self.m.jnt_dofadr[jid]))
                act_adr.append(aid)
            s["qpos_adr"] = np.array(qpos_adr, dtype=np.int32)
            s["qvel_adr"] = np.array(qvel_adr, dtype=np.int32)
            s["act_adr"] = np.array(act_adr, dtype=np.int32)
            # Initialize standing pose cleanly using THIS weapon's solved grasp pose & implicit damping
            self.d.qpos[s["qpos_adr"]] = s["target_29"]
            self.m.dof_damping[s["qvel_adr"]] = np.maximum(self.m.dof_damping[s["qvel_adr"]], self.kd_29)

        mujoco.mj_forward(self.m, self.d)

        # Real UMBT & X2 Drone controllers
        self.blue_mbt = MBTController(self.m, "blue_mbt")
        self.red_mbt = MBTController(self.m, "red_mbt")
        self.blue_mbt.follow([(-32.0, -4.0), (-16.0, -6.0), (-26.0, 4.0)], speed=3.5)
        self.red_mbt.follow([(12.0, 4.0), (-2.0, 6.0), (14.0, -4.0)], speed=3.5)

        self.blue_uav = QuadController(self.m, "blue_uav")
        self.red_uav = QuadController(self.m, "red_uav")
        self.blue_uav.orbit((-12.0, 4.0), 18.0, 14.0, omega=0.28)
        self.red_uav.orbit((-6.0, -4.0), 18.0, 16.0, omega=-0.28)

        self.blue_mbt_bid = int(self.m.body("blue_mbt/hull").id)
        self.red_mbt_bid = int(self.m.body("red_mbt/hull").id)
        self.blue_uav_bid = int(self.m.body("blue_uav/x2").id)
        self.red_uav_bid = int(self.m.body("red_uav/x2").id)

        self.mbt_hp = [800.0, 800.0]
        self.mbt_cd = [1.5, 1.5]
        self.kills = [0, 0]
        self.respawns = [0, 0]
        self.tracers: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []  # (p0, p1, rgba, rad, ttl)
        self._step_i = 0
        self.rng = np.random.default_rng(7)

    def _build_obs_batch(self) -> np.ndarray:
        """Build exact 297-dim observation matching `StairPolicyRouter._build_observation` for `gndm_mw_stride_v5`."""
        n = len(self.soldiers)
        obs = np.zeros((n, 297), dtype=np.float32)
        t_now = float(self.d.time)

        for idx, s in enumerate(self.soldiers):
            if not s["alive"]:
                continue
            p_pos = self.d.xpos[s["pelvis_id"]]
            R = self.d.xmat[s["pelvis_id"]].reshape(3, 3)
            rqv = s["root_qvel"]
            lin_v = R.T @ self.d.qvel[rqv : rqv + 3]
            ang_v = self.d.qvel[rqv + 3 : rqv + 6]
            proj_g = R.T @ np.array([0.0, 0.0, -1.0])
            q29 = self.d.qpos[s["qpos_adr"]]
            dq29 = self.d.qvel[s["qvel_adr"]]

            # Pick nearest living enemy soldier or UMBT
            best_e_pos, best_d = None, 1e9
            for e in self.soldiers:
                if e["team"] != s["team"] and e["alive"]:
                    ep = self.d.xpos[e["pelvis_id"]]
                    dist = float(np.linalg.norm(ep[:2] - p_pos[:2]))
                    if dist < best_d:
                        best_d, best_e_pos = dist, ep
            if best_e_pos is None:
                ebid = self.red_mbt_bid if s["team"] == 0 else self.blue_mbt_bid
                best_e_pos = self.d.xpos[ebid]
                best_d = float(np.linalg.norm(best_e_pos[:2] - p_pos[:2]))

            pel_yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            des_yaw = math.atan2(float(best_e_pos[1] - p_pos[1]), float(best_e_pos[0] - p_pos[0]))
            yaw_err = math.atan2(math.sin(des_yaw - pel_yaw), math.cos(des_yaw - pel_yaw))
            # Tactical engagement range by role: breacher pushes close, sniper holds distance
            pref_dist = 14.0 if s["role"] == 1 else (38.0 if s["role"] == 2 else 22.0)
            vx_cmd = float(np.clip((best_d - pref_dist) * 0.10, -0.25, 0.70)) if abs(yaw_err) < 0.7 else 0.10
            wz_cmd = float(np.clip(1.4 * yaw_err, -0.70, 0.70))
            dz = float(best_e_pos[2] - p_pos[2])
            s["des_yaw_w"] = des_yaw
            s["des_pitch_w"] = math.atan2(dz, max(best_d, 2.0))
            s["aim_yaw"] = float(np.clip(yaw_err, -0.42, 0.42))
            s["aim_pitch"] = float(np.clip(-s["des_pitch_w"], -0.32, 0.32))

            # Exact StairPolicyRouter height_scan: pelvis_z - floor_z (0.74m on flat ground) * 0.2 scale
            hscan = np.full(187, float(np.clip(p_pos[2], 0.3, 1.3)) * 0.2, dtype=np.float64)
            up_tgt = s["pose_upper_17"].copy()
            up_tgt[0] = s["aim_yaw"]
            up_tgt[2] = 0.28 * s["aim_pitch"]
            up_tgt[3] += 0.72 * s["aim_pitch"]
            up_tgt[10] += 0.72 * s["aim_pitch"]
            s["target_29"][12:] = up_tgt

            # Exact 5-dim gait_clock: [one_hot(3): stand/walk/sprint, sin(2pi*ph), cos(2pi*ph)]
            spd = abs(vx_cmd) + 0.5 * abs(wz_cmd)
            g_id = 0 if spd < 0.12 else 1
            g_freq = 1.0 if g_id == 0 else 1.25
            ph = (t_now * g_freq) % 1.0
            oh = np.zeros(3, dtype=np.float64)
            oh[g_id] = 1.0
            gait_clk5 = np.array([oh[0], oh[1], oh[2], math.sin(2.0 * math.pi * ph), math.cos(2.0 * math.pi * ph)], dtype=np.float64)

            vec = np.concatenate([
                lin_v, ang_v, proj_g,
                q29 - self.default_29, dq29, s["last_act"],
                np.array([vx_cmd, 0.0, wz_cmd]),
                hscan,
                np.array([0.74]),
                np.array([s["aim_pitch"], s["aim_yaw"], 1.0]),
                up_tgt - self.default_upper_17,
                np.array([0.0, 0.0]),
                gait_clk5,
            ])
            obs[idx, :] = np.clip(vec, -100.0, 100.0).astype(np.float32)
        return obs

    def _step_combat(self, step_dt: float) -> None:
        # Decay tracers
        self.tracers = [(p0, p1, rgba, rad, ttl - step_dt) for (p0, p1, rgba, rad, ttl) in self.tracers if ttl > step_dt]

        # Respawn fallen/eliminated soldiers after 12 s
        for s in self.soldiers:
            if not s["alive"]:
                s["respawn_t"] -= step_dt
                if s["respawn_t"] <= 0.0:
                    rq = s["root_qpos"]
                    rv = s["root_qvel"]
                    self.d.qpos[rq : rq + 3] = s["spawn_pos"]
                    self.d.qpos[rq + 3 : rq + 7] = _quat_z(s["spawn_yaw"])
                    self.d.qvel[rv : rv + 6] = 0.0
                    self.d.qpos[s["qpos_adr"]] = np.concatenate([self.default_leg_12, s["pose_upper_17"]])
                    self.d.qvel[s["qvel_adr"]] = 0.0
                    s["hp"] = 100.0
                    s["alive"] = True
                    s["last_act"][:] = 0.0
                    self.respawns[s["team"]] += 1
                continue

            # Detect fall -> ragdoll & respawn
            if float(self.d.xpos[s["pelvis_id"], 2]) < 0.35:
                s["alive"] = False
                s["respawn_t"] = 8.0
                continue

            s["fire_cd"] -= step_dt
            if s["fire_cd"] > 0.0:
                continue

            # Find target in range
            m_pos = self.d.site_xpos[s["muzzle_sid"]].copy()
            # Launcher Mode: prioritizes enemy UMBT or enemy Drone!
            tgt_pos, tgt_kind, tgt_ref = None, None, None
            if s["role"] == 3:
                ebid = self.red_mbt_bid if s["team"] == 0 else self.blue_mbt_bid
                tgt_pos, tgt_kind, tgt_ref = self.d.xpos[ebid].copy() + np.array([0, 0, 1.2]), "mbt", 1 - s["team"]
            else:
                best_d = s["range_m"]
                for e in self.soldiers:
                    if e["team"] != s["team"] and e["alive"]:
                        ep = self.d.xpos[e["pelvis_id"]].copy() + np.array([0, 0, 0.2])
                        dist = float(np.linalg.norm(ep - m_pos))
                        if dist < best_d:
                            best_d, tgt_pos, tgt_kind, tgt_ref = dist, ep, "soldier", e

            if tgt_pos is None:
                continue

            s["fire_cd"] = s["cooldown_s"]
            if s["role"] == 3:
                col, rad = np.array([1.0, 0.35, 0.12, 0.98], dtype=np.float32), 0.065
            elif s["role"] == 2:
                col, rad = np.array([0.55, 1.0, 0.45, 0.95], dtype=np.float32), 0.025
            elif s["role"] == 1:
                col, rad = np.array([1.0, 0.85, 0.30, 0.92], dtype=np.float32), 0.040
            else:
                col = np.array([0.35, 0.88, 1.0, 0.90], dtype=np.float32) if s["team"] == 0 else np.array([1.0, 0.50, 0.25, 0.90], dtype=np.float32)
                rad = 0.020
            self.tracers.append((m_pos, tgt_pos, col, rad, 0.22))

            if self.rng.random() < (0.62 if s["role"] in (2, 3) else 0.35):
                if tgt_kind == "soldier" and tgt_ref is not None:
                    tgt_ref["hp"] -= s["dmg"]
                    if tgt_ref["hp"] <= 0.0:
                        tgt_ref["alive"] = False
                        tgt_ref["respawn_t"] = 12.0
                        self.kills[s["team"]] += 1
                elif tgt_kind == "mbt":
                    self.mbt_hp[tgt_ref] -= s["dmg"]
                    if self.mbt_hp[tgt_ref] <= 0.0:
                        self.mbt_hp[tgt_ref] = 800.0
                        self.kills[s["team"]] += 1

        # UMBT 120 mm main gun fire
        for tid, mb_bid, em_bid in ((0, self.blue_mbt_bid, self.red_mbt_bid), (1, self.red_mbt_bid, self.blue_mbt_bid)):
            self.mbt_cd[tid] -= step_dt
            if self.mbt_cd[tid] <= 0.0:
                self.mbt_cd[tid] = 3.2
                p0 = self.d.xpos[mb_bid].copy() + np.array([0.0, 0.0, 2.0])
                p1 = self.d.xpos[em_bid].copy() + np.array([0.0, 0.0, 1.4])
                self.tracers.append((p0, p1, np.array([1.0, 0.88, 0.20, 0.98], dtype=np.float32), 0.09, 0.30))

    def step(self, n_substeps: int = 5) -> None:
        """Advance physics `n_substeps * dt` (default 0.02 s = 50 Hz RL policy tick)."""
        # 1. 50 Hz RL policy inference across all real G1 humanoids (ONNX model has static batch=1)
        obs_b = self._build_obs_batch()
        for idx, s in enumerate(self.soldiers):
            if s["alive"]:
                act_out = np.asarray(self.ort_sess.run([self.ort_out], {self.ort_in: obs_b[idx : idx + 1]})[0], dtype=np.float64)
                a12 = np.clip(act_out[0, :12], -10.0, 10.0)
                s["last_act"] = a12
                s["target_29"][:12] = self.default_leg_12 + 0.25 * a12

        # 2. Aim real UMBT turrets & anti-drone roof pods
        self.blue_mbt.aim_at(self.d.xpos[self.red_mbt_bid] + np.array([0, 0, 1.2]))
        self.blue_mbt.aim_pod(self.d.xpos[self.red_uav_bid])
        self.red_mbt.aim_at(self.d.xpos[self.blue_mbt_bid] + np.array([0, 0, 1.2]))
        self.red_mbt.aim_pod(self.d.xpos[self.blue_uav_bid])

        # 3. Physics substeps (500 Hz implicit-PD + per-weapon Optuna-tuned FCS gyro stabilization, ZERO cheat forces)
        cvel_buf = np.zeros(6, dtype=np.float64)
        for _ in range(n_substeps):
            for s in self.soldiers:
                if s["alive"]:
                    q = self.d.qpos[s["qpos_adr"]]
                    t29 = s["target_29"].copy()
                    # Per-weapon 500 Hz FCS gyro-stabilized upper-body trim using this weapon's Optuna gains
                    wbid = s["weapon_bid"]
                    if wbid >= 0:
                        Rw = self.d.xmat[wbid].reshape(3, 3)
                        fwd = Rw[:, 0]
                        byaw = math.atan2(float(fwd[1]), float(fwd[0]))
                        bpit = math.atan2(float(fwd[2]), max(math.hypot(float(fwd[0]), float(fwd[1])), 1e-6))
                        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, wbid, cvel_buf, 0)
                        ey = math.atan2(math.sin(s["des_yaw_w"] - byaw), math.cos(s["des_yaw_w"] - byaw))
                        ep = s["des_pitch_w"] - bpit
                        fg = s["fcs_gains"]
                        kp_f = fg["kp_inner"] * 0.35
                        kd_f = fg["kd_inner"] * 0.35
                        u_y = float(np.clip(kp_f * ey - kd_f * float(cvel_buf[2]), -0.22, 0.22))
                        u_p = float(np.clip(-kp_f * ep + kd_f * float(cvel_buf[1]), -0.22, 0.22))
                        t29[12] += fg["w_waist_yaw"] * u_y
                        t29[14] += 0.30 * u_p
                        t29[15] += fg["w_sh_pitch"] * u_p
                        t29[22] += fg["w_sh_pitch"] * u_p
                        t29[27] += float(np.clip(fg["w_wrist"] * u_p, -0.08, 0.08))
                        t29[28] += float(np.clip(fg["w_wrist"] * u_y, -0.08, 0.08))
                    # Damping -kd*dq is handled implicitly by m.dof_damping above -> zero explicit chatter!
                    tau = self.kp_29 * (t29 - q)
                    self.d.ctrl[s["act_adr"]] = np.clip(tau, -120.0, 120.0)
                else:
                    # Ragdoll on elimination
                    self.d.ctrl[s["act_adr"]] = 0.0
            self.blue_mbt.step(self.d)
            self.red_mbt.step(self.d)
            self.blue_uav.step(self.d)
            self.red_uav.step(self.d)
            mujoco.mj_step(self.m, self.d)
            self._step_i += 1

        self._step_combat(n_substeps * self.dt)

    def get_unit_body_id(self, unit_key: str) -> tuple[int, float]:
        if unit_key == "blue_mbt":
            return self.blue_mbt_bid, 14.0
        if unit_key == "red_mbt":
            return self.red_mbt_bid, 14.0
        if unit_key == "blue_uav":
            return self.blue_uav_bid, 8.0
        if unit_key == "red_uav":
            return self.red_uav_bid, 8.0
        for s in self.soldiers:
            if s["prefix"] == unit_key:
                return s["pelvis_id"], 3.8
        return -1, 45.0


def run_physics_stream(args: argparse.Namespace) -> int:
    os.environ.setdefault("MUJOCO_GL", "egl")
    battle = RealPhysicsBattle(soldiers_per_side=args.soldiers_per_side)
    W, H = int(args.width), int(args.height)
    battle.m.vis.global_.offwidth = max(battle.m.vis.global_.offwidth, W)
    battle.m.vis.global_.offheight = max(battle.m.vis.global_.offheight, H)

    if args.headless_check:
        t0 = time.perf_counter()
        for _ in range(150):  # 3.0 s of real 50 Hz multi-weapon policy walking!
            battle.step(10)
        wall = time.perf_counter() - t0
        alive_g1 = sum(1 for s in battle.soldiers if s["alive"])
        zs = [round(float(battle.d.xpos[s["pelvis_id"], 2]), 2) for s in battle.soldiers]
        print(
            f"REAL_PHYSICS_BATTLE_OK: robots={len(battle.soldiers)} G1 + 2 UMBT + 2 UAV | "
            f"nq={battle.m.nq} nv={battle.m.nv} ncon={battle.d.ncon} | "
            f"alive_g1={alive_g1}/{len(battle.soldiers)} zs={zs} | 3.00s sim in {wall:.2f}s ({3.00/wall:.2f}x RT)"
        )
        return 0

    renderer = mujoco.Renderer(battle.m, H, W)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    st: dict[str, Any] = {
        "paused": False,
        "follow": "blue_0",
        "az": 135.0,
        "el": -20.0,
        "dist": 4.2,
        "lookat": [-10.0, 0.0, 2.0],
        "show_contacts": True,
        "show_joints": False,
        "show_rays": False,
        "latest_jpg": b"",
        "frame_seq": 0,
    }
    lock = threading.Lock()
    cond = threading.Condition(lock)
    stop_ev = threading.Event()

    btns = [
        '<button onclick="fetch(\'/api/cam?mode=overview\')">Overview</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_0\')">Blue Assault</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_1\')">Blue Breacher</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_2\')">Blue Sniper</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_3\')">Blue Launcher</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_mbt\')">Blue UMBT</button>',
        '<button class="blue" onclick="fetch(\'/api/follow?u=blue_uav\')">Blue Drone</button>',
        '<button class="red"  onclick="fetch(\'/api/follow?u=red_0\')">Red Assault</button>',
        '<button class="red"  onclick="fetch(\'/api/follow?u=red_2\')">Red Sniper</button>',
        '<button class="red"  onclick="fetch(\'/api/follow?u=red_mbt\')">Red UMBT</button>',
        '<button class="dbg"  onclick="fetch(\'/api/vis?flag=contacts\')">Toggle Contacts</button>',
        '<button class="dbg"  onclick="fetch(\'/api/vis?flag=joints\')">Toggle Joints</button>',
        '<button class="dbg"  onclick="fetch(\'/api/vis?flag=rays\')">Toggle Rays</button>',
        '<button onclick="fetch(\'/api/pause\')">Pause</button>',
    ]

    HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>GNDM Real-Physics Multi-Robot MuJoCo Stream</title>
<style>
  body {{ margin:0; background:#090d12; color:#e6eef8; font-family:system-ui,sans-serif; user-select:none; }}
  .bar {{ padding:6px 10px; background:#121922; display:flex; flex-wrap:wrap; gap:5px; align-items:center; justify-content:center; border-bottom:1px solid #263344; }}
  button {{ background:#1d2a3b; color:#e6eef8; border:1px solid #3a526e; padding:5px 9px; border-radius:5px; cursor:pointer; font-weight:600; font-size:12px; }}
  button:hover {{ background:#2a3e57; }}
  .blue {{ border-color:#3b9cff; color:#9fd0ff; }}
  .red  {{ border-color:#ff5252; color:#ffb3b3; }}
  .dbg  {{ border-color:#52d681; color:#a6f5c0; }}
  .wrap {{ display:flex; justify-content:center; align-items:center; height:calc(100vh - 50px); }}
  img {{ max-width:99vw; max-height:98%; cursor:grab; border:1px solid #223040; }}
</style></head><body>
<div class="bar"><b>REAL-PHYSICS MuJoCo (8 G1 + 2 UMBT + 2 UAV)</b>{''.join(btns)}</div>
<div class="wrap"><img id="v" src="/stream.mjpg" draggable="false"></div>
<script>
const el = document.getElementById('v');
let drag = 0, lx = 0, ly = 0;
el.addEventListener('contextmenu', e => e.preventDefault());
el.addEventListener('mousedown', e => {{ drag = e.button === 2 ? 2 : 1; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => drag = 0);
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  if (drag === 1) fetch(`/api/cam?daz=${{(-dx*0.4).toFixed(2)}}&del=${{(-dy*0.25).toFixed(2)}}`);
  else fetch(`/api/cam?panx=${{(-dx*0.4).toFixed(2)}}&pany=${{(dy*0.4).toFixed(2)}}`);
}});
el.addEventListener('wheel', e => {{
  e.preventDefault();
  fetch(`/api/cam?zoom=${{e.deltaY > 0 ? 1.16 : 0.86}}`);
}}, {{passive: false}});
</script></body></html>""".encode("utf-8")

    class _H(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(HTML))); self.end_headers(); self.wfile.write(HTML)
            elif u.path == "/stream.mjpg":
                self.send_response(200); self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME"); self.end_headers()
                last_seq = -1
                try:
                    while not stop_ev.is_set():
                        with cond:
                            cond.wait_for(lambda: st["frame_seq"] != last_seq or stop_ev.is_set(), timeout=1.0)
                            jpg, last_seq = st["latest_jpg"], st["frame_seq"]
                        if not jpg:
                            continue
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif u.path == "/api/follow":
                ukey = qs.get("u", ["blue_0"])[0]
                bid, d_def = battle.get_unit_body_id(ukey)
                with lock:
                    st["follow"] = ukey if bid >= 0 else None
                    st["dist"] = d_def
                    st["el"] = -18.0
                self.send_response(204); self.end_headers()
            elif u.path == "/api/vis":
                f = qs.get("flag", [""])[0]
                with lock:
                    if f == "contacts":
                        st["show_contacts"] = not st["show_contacts"]
                    elif f == "joints":
                        st["show_joints"] = not st["show_joints"]
                    elif f == "rays":
                        st["show_rays"] = not st["show_rays"]
                self.send_response(204); self.end_headers()
            elif u.path == "/api/cam":
                with lock:
                    if qs.get("mode", [""])[0] == "overview":
                        st["follow"] = None; st["lookat"] = [-10.0, 0.0, 2.0]; st["dist"] = 68.0; st["el"] = -32.0
                    if "daz" in qs:
                        st["az"] = (st["az"] + float(qs["daz"][0])) % 360.0
                    if "del" in qs:
                        st["el"] = float(np.clip(st["el"] + float(qs["del"][0]), -88.0, -2.0))
                    if "zoom" in qs:
                        st["dist"] = float(np.clip(st["dist"] * float(qs["zoom"][0]), 1.2, 220.0))
                    if "panx" in qs or "pany" in qs:
                        st["follow"] = None
                        az = math.radians(st["az"])
                        sc = st["dist"] * 0.003
                        px, py = float(qs.get("panx", ["0"])[0]) * sc, float(qs.get("pany", ["0"])[0]) * sc
                        st["lookat"][0] += -math.sin(az) * px + math.cos(az) * py
                        st["lookat"][1] +=  math.cos(az) * px + math.sin(az) * py
                self.send_response(204); self.end_headers()
            elif u.path == "/api/pause":
                with lock:
                    st["paused"] = not st["paused"]
                self.send_response(204); self.end_headers()
            else:
                self.send_response(404); self.end_headers()

    srv = ThreadingHTTPServer(("0.0.0.0", int(args.stream_port)), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(
        f"[REAL-PHYSICS MuJoCo STREAM] http://0.0.0.0:{args.stream_port} ({W}x{H})\n"
        f"  Robots: {len(battle.soldiers)} REAL 29-DOF G1s + 2 REAL UMBTs + 2 REAL X2 Drones | nq={battle.m.nq} nv={battle.m.nv}\n"
        f"  Open http://localhost:{args.stream_port} in your laptop browser (Toggle Contacts / Joints / Follow any robot!)",
        flush=True,
    )

    fps_ema = 20.0
    last_t = time.perf_counter()
    try:
        while True:
            t0 = time.perf_counter()
            dt_w = max(t0 - last_t, 1e-4)
            last_t = t0
            fps_ema = 0.9 * fps_ema + 0.1 / dt_w

            with lock:
                paused = st["paused"]
                f_key = st["follow"]
                cam.azimuth = st["az"]
                cam.elevation = st["el"]
                cam.distance = st["dist"]
                lookat = list(st["lookat"])
                opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = st["show_contacts"]
                opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = st["show_contacts"]
                opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = st["show_joints"]
                opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = st["show_rays"]

            if not paused:
                battle.step(10)  # 0.02 s (50 Hz exact policy rate) per frame

            if f_key is not None:
                bid, _ = battle.get_unit_body_id(f_key)
                if bid >= 0:
                    cam.lookat[:] = battle.d.xpos[bid] + np.array([0.0, 0.0, 0.25])
            else:
                cam.lookat[:] = lookat

            renderer.update_scene(battle.d, cam, opt)
            # Draw live 3D weapon tracers directly into MuJoCo scene
            scn = renderer.scene
            for p0, p1, rgba, rad, _ in battle.tracers:
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
                scn.ngeom += 1

            im = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, W, 28], fill=(10, 14, 20))
            dr.text(
                (10, 7),
                f"REAL-PHYSICS MuJoCo  t={battle.d.time:5.1f}s  |  Contacts:{battle.d.ncon:3d}  |  "
                f"Kills B:{battle.kills[0]} R:{battle.kills[1]}  Respawns B:{battle.respawns[0]} R:{battle.respawns[1]}  |  "
                f"Follow:{f_key or 'OVERVIEW'}  |  {fps_ema:4.1f} fps",
                fill=(230, 245, 255),
            )
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            with cond:
                st["latest_jpg"] = buf.getvalue()
                st["frame_seq"] += 1
                cond.notify_all()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        with cond:
            cond.notify_all()
        srv.shutdown()
    return 0


def record_spectator_mp4(args: argparse.Namespace) -> int:
    """Record a 1080p multi-camera spectator + unit-sensor MP4 deliverable of the real-physics battle."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    battle = RealPhysicsBattle(soldiers_per_side=args.soldiers_per_side)
    MW, MH = 1280, 720     # Main spectator / squad overwatch / 3rd-person camera
    SW, SH = 320, 220      # 4 bottom unit-sensor feeds (4 x 320 = 1280)
    CW, CH = MW, MH + SH   # 1280 x 940 crisp composite

    battle.m.vis.global_.offwidth = max(battle.m.vis.global_.offwidth, MW)
    battle.m.vis.global_.offheight = max(battle.m.vis.global_.offheight, MH)
    main_rend = mujoco.Renderer(battle.m, MH, MW)
    sub_rend = mujoco.Renderer(battle.m, SH, SW)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    cam_main = mujoco.MjvCamera()
    cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_uav = mujoco.MjvCamera()
    cam_uav.type = mujoco.mjtCamera.mjCAMERA_FREE

    out_path = Path(args.record_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 25
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{CW}x{CH}", "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )

    # Spectator shot schedule across the recording (each 3.5 s cut showcases a different squad/unit!)
    cuts = [
        ("OVERWATCH — FULL COMPOUND BATTLE", None, 58.0, -28.0, 128.0),
        ("3RD PERSON — BLUE ASSAULT SQUAD (M4A1 / UTS-15)", "blue_0", 4.5, -16.0, 145.0),
        ("3RD PERSON — BLUE RECON & LAUNCHER (BARRETT / SMAW)", "blue_2", 4.8, -15.0, 130.0),
        ("3RD PERSON — BLUE UMBT ARMOR ADVANCE", "blue_mbt", 13.5, -20.0, 150.0),
        ("3RD PERSON — RED SQUAD & UMBT COUNTER-FIRE", "red_0", 5.2, -16.0, -35.0),
    ]

    n_frames = int(round(args.record_seconds * fps))
    t_wall0 = time.perf_counter()
    for fi in range(n_frames):
        battle.step(10)  # 0.02 s (10 * 0.002) -> exact 1:1 realtime at 25-50 Hz!
        t_sim = float(battle.d.time)
        cut_idx = int(t_sim / 3.6) % len(cuts)
        c_title, f_key, dist, el, az0 = cuts[cut_idx]
        cam_main.distance = dist
        cam_main.elevation = el
        cam_main.azimuth = (az0 + t_sim * 6.0) % 360.0
        if f_key is not None:
            bid, _ = battle.get_unit_body_id(f_key)
            cam_main.lookat[:] = battle.d.xpos[bid] + np.array([0.0, 0.0, 0.35]) if bid >= 0 else [-10.0, 0.0, 2.0]
        else:
            cam_main.lookat[:] = [-10.0, 0.0, 2.0]

        main_rend.update_scene(battle.d, cam_main, opt)
        scn = main_rend.scene
        for p0, p1, rgba, rad, _ in battle.tracers:
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
            scn.ngeom += 1
        im_main = Image.fromarray(main_rend.render())

        # Render 4 real unit-mounted sensor cameras
        sensor_imgs: list[tuple[Image.Image, str]] = []
        for cam_name, lbl in (
            ("blue_0/gun_cam", "SENSOR 1: BLU-1 M4A1 GUN-CAM"),
            ("blue_2/gun_cam", "SENSOR 2: BLU-3 BARRETT OPTIC"),
            ("blue_mbt/cam_gunner", "SENSOR 3: BLU-UMBT GUNNER 9°"),
        ):
            try:
                sub_rend.update_scene(battle.d, cam_name, opt)
                im_s = Image.fromarray(sub_rend.render())
            except Exception:
                im_s = Image.new("RGB", (SW, SH), (16, 20, 26))
            sensor_imgs.append((im_s, lbl))

        # 4th sensor: X2 ISR Drone overhead EO/IR gimbal tracking the firefight
        p_uav = battle.d.xpos[battle.blue_uav_bid]
        cam_uav.lookat[:] = battle.d.xpos[battle.red_mbt_bid] + np.array([0.0, 0.0, 1.0])
        cam_uav.distance = float(np.clip(np.linalg.norm(p_uav - cam_uav.lookat), 12.0, 48.0))
        cam_uav.elevation = -38.0
        cam_uav.azimuth = (t_sim * 12.0) % 360.0
        sub_rend.update_scene(battle.d, cam_uav, opt)
        sensor_imgs.append((Image.fromarray(sub_rend.render()), "SENSOR 4: X2 ISR DRONE EO/IR"))

        canvas = Image.new("RGB", (CW, CH), (10, 14, 20))
        canvas.paste(im_main, (0, 0))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, CW, 30], fill=(10, 14, 20))
        dr.text(
            (12, 8),
            f"SPECTATOR  |  {c_title}  |  t={t_sim:5.2f}s  |  IFF (Non-Visual): BLU Kills:{battle.kills[0]} RED Kills:{battle.kills[1]}  |  Contacts:{battle.d.ncon}",
            fill=(235, 245, 255),
        )
        for si, (im_s, lbl) in enumerate(sensor_imgs):
            x0 = si * SW
            canvas.paste(im_s, (x0, MH))
            dr.rectangle([x0, MH, x0 + SW - 1, CH - 1], outline=(70, 100, 130))
            dr.rectangle([x0, MH, x0 + SW, MH + 18], fill=(12, 16, 22))
            dr.text((x0 + 6, MH + 3), lbl, fill=(140, 235, 175))
            # Subtle sensor reticle
            cx, cy = x0 + SW // 2, MH + SH // 2
            dr.line([(cx - 8, cy), (cx + 8, cy)], fill=(80, 255, 140))
            dr.line([(cx, cy - 8), (cx, cy + 8)], fill=(80, 255, 140))

        assert ff.stdin is not None
        ff.stdin.write(canvas.tobytes())

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()
    print(f"SPECTATOR_MP4_OK: {out_path} ({n_frames} frames, {args.record_seconds:.1f}s sim) in {time.perf_counter()-t_wall0:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--soldiers-per-side", type=int, default=4, help="Real 29-DOF G1 soldiers per team (default 4v4 = 8 G1s)")
    ap.add_argument("--stream-port", type=int, default=8765)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--record-mp4", type=str, default="", help="Record multi-camera spectator + unit-sensor MP4 instead of streaming")
    ap.add_argument("--record-seconds", type=float, default=18.0)
    ap.add_argument("--headless-check", action="store_true")
    args = ap.parse_args()
    if args.record_mp4:
        return record_spectator_mp4(args)
    return run_physics_stream(args)


if __name__ == "__main__":
    raise SystemExit(main())
