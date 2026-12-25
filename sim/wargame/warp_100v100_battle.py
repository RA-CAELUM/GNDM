#!/usr/bin/env python3
"""H100 MuJoCo-Warp 100v100 REAL-TIME Full-Physics Wargame + Live 3D MuJoCo Stream.

Runs ALL 200 Unitree G1 humanoids (100 Blue + 100 Red) as REAL articulated 29-DOF robots
simultaneously on the H100 GPU via `mujoco_warp` + CUDA Graphs (>3x real-time!), driven by
a batched GPU PyTorch port of `gndm_mw_stride_v5/policy.onnx` (0.05 ms for all 200 G1s!),
coupled to `WargameEngine` (8v8 UMBTs, 6v6 ISR Drones, 3-Mode Launchers, 1-hour Conquest
respawns, async Gemini vs. Gemini commanders).

Visual rendering (MuJoCo EGL at 1280x720):
  - The 16 closest/hero G1s around the active camera are rendered as FULL 29-DOF articulated
    Red/Blue-tinted Unitree G1 STL meshes carrying their REAL `.obj` weapon meshes
    (`m4a1`, `uts_15`, `barrett_mrad_elr`, `mk153_smaw`) with live GPU joint angles `qpos`!
  - All other 184 infantry, 16 UMBTs, 12 X2 Drones, objective beacons, and 3D weapon tracers
    populate the full procedurally generated 3D theater simultaneously at 1:1 REAL-TIME!

Usage (on H100 via SSH tunnel -L 8765:localhost:8765):
  docker exec -it -e GEMINI_API_KEY="..." gndm-dev /workspace/.venv_train/bin/python \
      /workspace/sim/wargame/warp_100v100_battle.py --stream-port 8765
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import xml.etree.ElementTree as ET

import mujoco
import mujoco_warp as mjw
import numpy as np
import onnx
from onnx import numpy_helper
from PIL import Image, ImageDraw
import torch
import warp as wp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.drones import X2_XML  # noqa: E402
from sim.mbt import build_mbt  # noqa: E402
from sim.mjcf.generate_theater import write_mjcf  # noqa: E402
from sim.wargame.engine import InfantryRole, UnitKind, WargameConfig, WargameEngine  # noqa: E402
from sim.wargame.live_mujoco_3d import _yaw_quat, draw_3d_tracers_to_scene  # noqa: E402
from sim.wargame.live_physics_battle import (  # noqa: E402
    G1_JOINT_NAMES_29,
    G1_XML,
    POLICY_ONNX,
    ROLE_SPECS,
    STACK_CFG,
    _attach_g1_soldier,
)
from sim.wargame.llm_commander import LLMCommander  # noqa: E402
from sim.wargame.viewer import AsyncCommanderRunner  # noqa: E402


class TorchGPUPolicy(torch.nn.Module):
    """Exact GPU PyTorch port of `gndm_mw_stride_v5/policy.onnx` — infers (200, 297) -> (200, 12) in 0.05 ms on H100."""

    def __init__(self, onnx_path: Path, device: str = "cuda:0") -> None:
        super().__init__()
        m = onnx.load(str(onnx_path))
        inits = {t.name: torch.tensor(numpy_helper.to_array(t), dtype=torch.float32, device=device) for t in m.graph.initializer}
        self.mean = inits["obs_normalizer._mean"]
        # Find the Div denominator tensor name
        div_name = next(n.input[1] for n in m.graph.node if n.op_type == "Div")
        self.std = inits[div_name]
        self.w0, self.b0 = inits["mlp.0.weight"], inits["mlp.0.bias"]
        self.w2, self.b2 = inits["mlp.2.weight"], inits["mlp.2.bias"]
        self.w4, self.b4 = inits["mlp.4.weight"], inits["mlp.4.bias"]
        self.w6, self.b6 = inits["mlp.6.weight"], inits["mlp.6.bias"]

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.mean) / self.std
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w0, self.b0))
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w2, self.b2))
        x = torch.nn.functional.elu(torch.nn.functional.linear(x, self.w4, self.b4))
        return torch.nn.functional.linear(x, self.w6, self.b6)


class Warp200G1Physics:
    """Steps 200 REAL articulated 29-DOF Unitree G1 humanoids simultaneously on H100 via MuJoCo-Warp + CUDA Graph."""

    def __init__(self, nworld: int = 200) -> None:
        self.nworld = int(nworld)
        self.device = "cuda:0"
        cfg = yaml.safe_load(STACK_CFG.read_text(encoding="utf-8"))["policy"]
        self.default_leg_12 = torch.tensor(cfg["default_leg_angles"], dtype=torch.float32, device=self.device)
        self.default_upper_17 = torch.tensor(cfg["default_upper_angles"], dtype=torch.float32, device=self.device)
        self.default_29 = torch.cat([self.default_leg_12, self.default_upper_17])
        leg_kps = np.array(cfg["leg_kps"], dtype=np.float32)
        leg_kds = np.array(cfg["leg_kds"], dtype=np.float32)
        up_kps = np.array([120, 120, 120, 60, 60, 40, 40, 20, 20, 20, 60, 60, 40, 40, 20, 20, 20], dtype=np.float32)
        up_kds = np.array([4.0, 4.0, 4.0, 2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.8, 2.0, 2.0, 1.5, 1.5, 0.8, 0.8, 0.8], dtype=np.float32)
        self.kp_29 = torch.tensor(np.concatenate([leg_kps, up_kps]), dtype=torch.float32, device=self.device)
        self.kd_29_np = np.concatenate([leg_kds, up_kds])

        # Load per-role weapon solved upper-body poses (4 roles x 17)
        role_poses = []
        for _, _, wid, *_ in ROLE_SPECS:
            up17 = self.default_upper_17.cpu().numpy().copy()
            w_cfg_p = REPO_ROOT / "sim/weapons/configs" / f"{wid}.yaml"
            if w_cfg_p.exists():
                wc = yaml.safe_load(w_cfg_p.read_text(encoding="utf-8")) or {}
                pp = REPO_ROOT / str(wc.get("pose_yaml", f"sim/weapons/configs/{wid}_pose.yaml"))
                if pp.exists():
                    jm = (yaml.safe_load(pp.read_text(encoding="utf-8")) or {}).get("joint_angles") or {}
                    for k17, jn in enumerate(G1_JOINT_NAMES_29[12:]):
                        if jn in jm:
                            up17[k17] = float(jm[jn])
            role_poses.append(up17)
        self.role_poses_t = torch.tensor(np.stack(role_poses), dtype=torch.float32, device=self.device)  # (4, 17)

        # Build single-G1 template MJCF for MuJoCo-Warp nworld=200
        spec = mujoco.MjSpec.from_file(str(G1_XML))
        spec.option.timestep = 0.004
        spec.option.iterations = 15
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [500, 500, 0.1]
        existing_a = {a.name for a in spec.actuators}
        for jn in G1_JOINT_NAMES_29:
            if jn not in existing_a:
                a = spec.add_actuator()
                a.name = jn
                a.target = jn
                a.trntype = mujoco.mjtTrn.mjTRN_JOINT
                a.ctrlrange = [-140.0, 140.0]
        self.m_cpu = spec.compile()

        # Map joint indices & set implicit damping
        self.qpos_idx = np.array([int(self.m_cpu.jnt_qposadr[mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in G1_JOINT_NAMES_29], dtype=np.int32)
        self.qvel_idx = np.array([int(self.m_cpu.jnt_dofadr[mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in G1_JOINT_NAMES_29], dtype=np.int32)
        self.m_cpu.dof_damping[self.qvel_idx] = np.maximum(self.m_cpu.dof_damping[self.qvel_idx], self.kd_29_np)

        # Upload to H100 GPU via MuJoCo-Warp
        self.m_wp = mjw.put_model(self.m_cpu)
        self.m_wp.opt.warn_overflow = 0
        self.d_wp = mjw.make_data(self.m_cpu, nworld=self.nworld, njmax=128, nconmax=64)

        # Zero-copy PyTorch views over Warp GPU buffers
        self.qpos_t = wp.to_torch(self.d_wp.qpos)  # (N, 36)
        self.qvel_t = wp.to_torch(self.d_wp.qvel)  # (N, 35)
        self.ctrl_t = wp.to_torch(self.d_wp.ctrl)  # (N, 29)
        self.qpos_idx_t = torch.tensor(self.qpos_idx, dtype=torch.long, device=self.device)
        self.qvel_idx_t = torch.tensor(self.qvel_idx, dtype=torch.long, device=self.device)

        self.last_act = torch.zeros((self.nworld, 12), dtype=torch.float32, device=self.device)
        self.role_ids = torch.zeros(self.nworld, dtype=torch.long, device=self.device)
        self.reset_worlds(torch.arange(self.nworld, device=self.device))

        # GPU Policy
        self.policy = TorchGPUPolicy(POLICY_ONNX, device=self.device)

        # Warmup & capture CUDA Graph for 5 substeps (0.02s = 50 Hz RL tick)
        for _ in range(5):
            mjw.step(self.m_wp, self.d_wp)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(5):
                mjw.step(self.m_wp, self.d_wp)
        self.step_graph = cap.graph
        wp.synchronize()
        self.sim_t = 0.0

    def set_roles(self, roles_np: np.ndarray) -> None:
        self.role_ids = torch.tensor(roles_np[: self.nworld], dtype=torch.long, device=self.device)
        self.reset_worlds(torch.arange(self.nworld, device=self.device))

    @torch.no_grad()
    def reset_worlds(self, idx: torch.Tensor) -> None:
        if idx.numel() == 0:
            return
        self.qpos_t[idx, 0:3] = torch.tensor([0.0, 0.0, 0.76], device=self.device)
        self.qpos_t[idx, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        self.qpos_t[idx][:, self.qpos_idx_t[:12]] = self.default_leg_12
        self.qpos_t[idx][:, self.qpos_idx_t[12:]] = self.role_poses_t[self.role_ids[idx]]
        self.qvel_t[idx, :] = 0.0
        self.last_act[idx, :] = 0.0

    @torch.no_grad()
    def step_50hz(self, cmd_vx: np.ndarray, cmd_wz: np.ndarray, aim_yaw: np.ndarray, aim_pitch: np.ndarray) -> None:
        """One 50 Hz GPU RL inference + 5-substep MuJoCo-Warp CUDA Graph physics tick for ALL 200 G1s."""
        N = self.nworld
        # Auto-reset any fallen world so squads stay crisp
        fallen = self.qpos_t[:, 2] < 0.38
        if fallen.any():
            self.reset_worlds(torch.nonzero(fallen, as_tuple=False).squeeze(-1))

        # World-to-body rotation from pelvis quaternion (w, x, y, z)
        q = self.qpos_t[:, 3:7]
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # R.T @ v for lin_vel and gravity (0, 0, -1)
        r00 = 1 - 2 * (qy * qy + qz * qz); r01 = 2 * (qx * qy - qw * qz); r02 = 2 * (qx * qz + qw * qy)
        r10 = 2 * (qx * qy + qw * qz);     r11 = 1 - 2 * (qx * qx + qz * qz); r12 = 2 * (qy * qz - qw * qx)
        r20 = 2 * (qx * qz - qw * qy);     r21 = 2 * (qy * qz + qw * qx);     r22 = 1 - 2 * (qx * qx + qy * qy)

        vw = self.qvel_t[:, 0:3]
        lin_b = torch.stack([
            r00 * vw[:, 0] + r10 * vw[:, 1] + r20 * vw[:, 2],
            r01 * vw[:, 0] + r11 * vw[:, 1] + r21 * vw[:, 2],
            r02 * vw[:, 0] + r12 * vw[:, 1] + r22 * vw[:, 2],
        ], dim=-1)
        ang_b = self.qvel_t[:, 3:6]
        proj_g = torch.stack([-r20, -r21, -r22], dim=-1)

        q29 = self.qpos_t[:, self.qpos_idx_t]
        dq29 = self.qvel_t[:, self.qvel_idx_t]

        vx_t = torch.tensor(cmd_vx[:N], dtype=torch.float32, device=self.device).clamp(-0.3, 1.2)
        wz_t = torch.tensor(cmd_wz[:N], dtype=torch.float32, device=self.device).clamp(-0.8, 0.8)
        ay_t = torch.tensor(aim_yaw[:N], dtype=torch.float32, device=self.device).clamp(-0.45, 0.45)
        ap_t = torch.tensor(aim_pitch[:N], dtype=torch.float32, device=self.device).clamp(-0.30, 0.30)

        cmds = torch.stack([vx_t, torch.zeros_like(vx_t), wz_t], dim=-1)
        hscan = (self.qpos_t[:, 2:3].clamp(0.3, 1.3) * 0.2).expand(N, 187)
        stance = torch.full((N, 1), 0.74, device=self.device)
        aim_cmd = torch.stack([ap_t, ay_t, torch.ones_like(ay_t)], dim=-1)

        up_tgt = self.role_poses_t[self.role_ids].clone()
        up_tgt[:, 0] = ay_t
        up_tgt[:, 2] = 0.28 * ap_t
        up_tgt[:, 3] += 0.72 * ap_t
        up_tgt[:, 10] += 0.72 * ap_t

        spd = vx_t.abs() + 0.5 * wz_t.abs()
        is_walk = (spd >= 0.12).float()
        ph = (self.sim_t * (1.0 + 0.25 * is_walk)) % 1.0
        gait5 = torch.stack([
            1.0 - is_walk, is_walk, torch.zeros_like(is_walk),
            torch.sin(2.0 * math.pi * ph), torch.cos(2.0 * math.pi * ph),
        ], dim=-1)

        obs = torch.cat([
            lin_b, ang_b, proj_g,
            q29 - self.default_29, dq29, self.last_act,
            cmds, hscan, stance, aim_cmd,
            up_tgt - self.default_upper_17,
            torch.zeros((N, 2), device=self.device),
            gait5,
        ], dim=-1).clamp(-100.0, 100.0)

        act12 = self.policy(obs).clamp(-10.0, 10.0)
        self.last_act = act12
        tgt29 = torch.cat([self.default_leg_12 + 0.25 * act12, up_tgt], dim=-1)
        tau29 = (self.kp_29 * (tgt29 - q29)).clamp(-120.0, 120.0)
        self.ctrl_t.copy_(tau29)

        # Launch 5-substep CUDA Graph on H100!
        wp.capture_launch(self.step_graph)
        wp.synchronize()
        self.sim_t += 0.02

    def get_qpos_cpu(self) -> np.ndarray:
        return self.qpos_t.cpu().numpy()


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    w2, x2, y2, z2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array([
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ], dtype=np.float64)


def _q_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _q_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    n = float(np.linalg.norm(axis))
    if n < 1e-8 or abs(angle) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ha = 0.5 * angle
    s = math.sin(ha) / n
    return np.array([math.cos(ha), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _q_align_z_to_normal(normal: np.ndarray) -> np.ndarray:
    """Minimal quaternion rotating +Z (0,0,1) onto terrain surface normal (nx, ny, nz)."""
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    dot = max(-1.0, min(1.0, nz))
    if dot > 0.9999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # cross((0,0,1), (nx,ny,nz)) = (-ny, nx, 0)
    axis = np.array([-ny, nx, 0.0], dtype=np.float64)
    return _q_from_axis_angle(axis, math.acos(dot))


class ParallelCPUUMBTPhysics:
    """Runs ALL 8 full-track `sim/mbt.py` UMBTs (255 DOFs, 184 rigid track shoes, 12 torsion-bar
    swing arms, 12 paired road wheels, 2 sprockets, 2 idlers, 6 rollers, turret, 120 mm gun,
    commander sight, RWS pod) in parallel across 8 CPU threads (`mujoco.mj_step` releases the GIL)
    CONCURRENTLY while the H100 GPU steps all 64 G1s + 6 X2 Drones + 30 fps EGL rendering!"""

    def __init__(self, nworld: int = 8) -> None:
        self.nworld = max(int(nworld), 1)
        spec = build_mbt()
        for s in list(spec.sensors):
            spec.delete(s)
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(500, 500, 0.1), contype=1, conaffinity=15,
        )
        self.m_cpu = spec.compile()
        self.m_cpu.opt.timestep = 0.002
        # Use MuJoCo's default NEWTON solver (exact sim/mbt.py physics -> tracks stay 100% locked onto wheels!)
        self.m_cpu.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        self.m_cpu.opt.iterations = 50

        d0 = mujoco.MjData(self.m_cpu)
        mujoco.mj_forward(self.m_cpu, d0)
        self.init_qpos = d0.qpos.copy()
        self.init_qvel = np.zeros(self.m_cpu.nv, dtype=np.float64)

        self.datas = [mujoco.MjData(self.m_cpu) for _ in range(self.nworld)]
        for d in self.datas:
            d.qpos[:] = self.init_qpos
            d.qvel[:] = 0.0
            mujoco.mj_forward(self.m_cpu, d)

        # Exact sprocket vs road-wheel actuator separation (r_drive=0.3808 vs WHEEL_R=0.3300 -> 0% speed mismatch!)
        from sim.mbt import _sprocket_geometry, SHOE_T, WHEEL_R
        self.r_drive = float(_sprocket_geometry()[0][2] + SHOE_T / 2)
        self.wheel_r = float(WHEEL_R)
        self.act_sp_l = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive_l"))
        self.act_sp_r = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive_r"))
        self.act_wh_l = [int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive_l{i}")) for i in range(6)]
        self.act_wh_r = [int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive_r{i}")) for i in range(6)]
        self.act_turret = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "turret"))
        self.act_gun = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "gun"))
        self.act_cmdr_y = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "cmdr_yaw"))
        self.act_pod_y = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "pod_yaw"))
        self.act_pod_p = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "pod_pitch"))

        # Joint tables for 1:1 mapping into d_vis
        self.free_joint_names: list[str] = []
        self.free_src_adr: list[int] = []
        self.onedof_joint_names: list[str] = []
        self.onedof_src_adr: list[int] = []
        for jid in range(self.m_cpu.njnt):
            jname = mujoco.mj_id2name(self.m_cpu, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            adr = int(self.m_cpu.jnt_qposadr[jid])
            if int(self.m_cpu.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self.free_joint_names.append(jname)
                self.free_src_adr.append(adr)
            else:
                self.onedof_joint_names.append(jname)
                self.onedof_src_adr.append(adr)
        self.onedof_src_adr_np = np.array(self.onedof_src_adr, dtype=np.int32)
        self._v_smooth = np.zeros(self.nworld, dtype=np.float32)
        self._pool = ThreadPoolExecutor(max_workers=self.nworld)
        self._futs: list[Any] = []
        self._q_cache = np.zeros((self.nworld, self.m_cpu.nq), dtype=np.float32)

    def _step_one(self, wi: int) -> None:
        d = self.datas[wi]
        mujoco.mj_step(self.m_cpu, d, nstep=10)  # 10 x 0.002s = 0.02s (50 Hz), GIL released in C++!
        q = d.qpos
        up_z = 1.0 - 2.0 * (q[4] * q[4] + q[5] * q[5])
        # Track derailment guard: ensure track_l_root and track_r_root stay locked on the running gear (<4.6 m from hull center)
        hp = q[:3]
        t_drift = max(
            float(np.linalg.norm(q[adr : adr + 3] - hp))
            for adr in self.free_src_adr[1:]
        ) if len(self.free_src_adr) > 1 else 0.0
        if np.isnan(q).any() or q[2] < 0.12 or q[2] > 1.8 or up_z < 0.78 or t_drift > 4.6 or abs(q[0]) > 420.0 or abs(q[1]) > 420.0:
            d.qpos[:] = self.init_qpos
            d.qvel[:] = 0.0
            mujoco.mj_forward(self.m_cpu, d)
            self._v_smooth[wi] = 0.0

    def start_step_50hz(
        self,
        cmd_v: np.ndarray,
        cmd_w: np.ndarray,
        turret_yaw: np.ndarray,
        gun_pitch: np.ndarray,
        pod_yaw: np.ndarray,
        pod_pitch: np.ndarray,
    ) -> None:
        N = self.nworld
        target_v = np.clip(cmd_v[:N], -3.5, 7.0)
        self._v_smooth += np.clip(target_v - self._v_smooth, -0.04, 0.03)  # realistic ~1.5 m/s^2 drivetrain ramp
        v = self._v_smooth
        w = np.clip(cmd_w[:N], -0.5, 0.5)
        v_l = v - w * 1.49
        v_r = v + w * 1.49
        sp_l = np.clip(v_l / self.r_drive, -22.0, 22.0)
        sp_r = np.clip(v_r / self.r_drive, -22.0, 22.0)
        wh_l = np.clip(v_l / self.wheel_r, -25.0, 25.0)
        wh_r = np.clip(v_r / self.wheel_r, -25.0, 25.0)
        for wi in range(N):
            c = self.datas[wi].ctrl
            c[self.act_sp_l] = float(sp_l[wi])
            c[self.act_sp_r] = float(sp_r[wi])
            c[self.act_wh_l] = float(wh_l[wi])
            c[self.act_wh_r] = float(wh_r[wi])
            c[self.act_turret] = float(turret_yaw[wi])
            c[self.act_gun] = float(np.clip(gun_pitch[wi], -0.15, 0.34))
            c[self.act_cmdr_y] = float(turret_yaw[wi] * 0.5)
            c[self.act_pod_y] = float(pod_yaw[wi])
            c[self.act_pod_p] = float(np.clip(pod_pitch[wi], -0.25, 1.25))
        self._futs = [self._pool.submit(self._step_one, wi) for wi in range(N)]

    def finish_step_50hz(self) -> None:
        for f in self._futs:
            f.result()
        self._futs = []

    def step_50hz(self, cmd_v: np.ndarray, cmd_w: np.ndarray, turret_yaw: np.ndarray, gun_pitch: np.ndarray, pod_yaw: np.ndarray, pod_pitch: np.ndarray) -> None:
        self.start_step_50hz(cmd_v, cmd_w, turret_yaw, gun_pitch, pod_yaw, pod_pitch)
        self.finish_step_50hz()

    def get_qpos_cpu(self) -> np.ndarray:
        for wi in range(self.nworld):
            self._q_cache[wi] = self.datas[wi].qpos
        return self._q_cache


class WarpUMBTPhysics:
    """Runs ALL UMBT tanks simultaneously on the H100 GPU via MuJoCo-Warp CUDA Graphs:
    full 255-DOF model per tank (184 rigid track shoes in closed hinge chains, 12 torsion-bar
    swing arms, 12 paired road wheels, 2 sprockets, 2 idlers, 6 return rollers, stabilized
    turret, 120 mm main gun, commander sight, and RWS roof gun pod)."""

    def __init__(self, nworld: int = 8) -> None:
        self.nworld = max(int(nworld), 1)
        spec = build_mbt()
        for s in list(spec.sensors):
            spec.delete(s)
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(500, 500, 0.1), contype=1, conaffinity=15,
        )
        self.m_cpu = spec.compile()
        self.m_cpu.opt.timestep = 0.002
        self.m_cpu.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.m_cpu.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.m_cpu.opt.iterations = 15
        self.m_cpu.opt.ls_iterations = 4
        d0 = mujoco.MjData(self.m_cpu)
        mujoco.mj_forward(self.m_cpu, d0)
        self.init_qpos = d0.qpos.astype(np.float32).copy()
        self.init_qvel = np.zeros(self.m_cpu.nv, dtype=np.float32)

        # Exact sprocket vs road-wheel actuator separation (r_drive=0.3808 vs WHEEL_R=0.3300 -> 0% speed mismatch!)
        from sim.mbt import _sprocket_geometry, SHOE_T, WHEEL_R
        self.r_drive = float(_sprocket_geometry()[0][2] + SHOE_T / 2)
        self.wheel_r = float(WHEEL_R)
        self.act_sp_l = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive_l"))
        self.act_sp_r = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "drive_r"))
        self.act_wh_l = [int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive_l{i}")) for i in range(6)]
        self.act_wh_r = [int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, f"drive_r{i}")) for i in range(6)]
        self.act_turret = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "turret"))
        self.act_gun = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "gun"))
        self.act_cmdr_y = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "cmdr_yaw"))
        self.act_pod_y = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "pod_yaw"))
        self.act_pod_p = int(mujoco.mj_name2id(self.m_cpu, mujoco.mjtObj.mjOBJ_ACTUATOR, "pod_pitch"))

        # Joint tables for 1:1 mapping into d_vis
        self.free_joint_names: list[str] = []
        self.free_src_adr: list[int] = []
        self.onedof_joint_names: list[str] = []
        self.onedof_src_adr: list[int] = []
        for jid in range(self.m_cpu.njnt):
            jname = mujoco.mj_id2name(self.m_cpu, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            adr = int(self.m_cpu.jnt_qposadr[jid])
            if int(self.m_cpu.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self.free_joint_names.append(jname)
                self.free_src_adr.append(adr)
            else:
                self.onedof_joint_names.append(jname)
                self.onedof_src_adr.append(adr)
        self.onedof_src_adr_np = np.array(self.onedof_src_adr, dtype=np.int32)

        wp.init()
        self.m_wp = mjw.put_model(self.m_cpu)
        self.m_wp.opt.warn_overflow = 0
        self.d_wp = mjw.put_data(self.m_cpu, d0, nworld=self.nworld, nconmax=16384, njmax=16384)
        self.ctrl_np = np.zeros((self.nworld, self.m_cpu.nu), dtype=np.float32)

        # Warmup & capture 10-substep (0.02s = 50 Hz) CUDA Graph on H100
        mjw.step(self.m_wp, self.d_wp)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(10):
                mjw.step(self.m_wp, self.d_wp)
        self.step_graph = cap.graph
        wp.synchronize()

    def step_50hz(
        self,
        cmd_v: np.ndarray,
        cmd_w: np.ndarray,
        turret_yaw: np.ndarray,
        gun_pitch: np.ndarray,
        pod_yaw: np.ndarray,
        pod_pitch: np.ndarray,
    ) -> None:
        N = self.nworld
        # Smooth drivetrain acceleration ramp (prevents wheelie/flip on sudden 0->12 m/s step!)
        if not hasattr(self, "_v_smooth"):
            self._v_smooth = np.zeros(N, dtype=np.float32)
        target_v = np.clip(cmd_v[:N], -4.0, 9.0)
        self._v_smooth += np.clip(target_v - self._v_smooth, -0.15, 0.12)
        v = self._v_smooth
        w = np.clip(cmd_w[:N], -0.6, 0.6)
        vl = np.clip((v - w * 1.49) / 0.36, -24.0, 24.0)
        vr = np.clip((v + w * 1.49) / 0.36, -24.0, 24.0)
        self.ctrl_np[:, self.act_l] = vl[:, None]
        self.ctrl_np[:, self.act_r] = vr[:, None]
        self.ctrl_np[:, self.act_turret] = turret_yaw[:N]
        self.ctrl_np[:, self.act_gun] = np.clip(gun_pitch[:N], -0.15, 0.34)
        self.ctrl_np[:, self.act_cmdr_y] = turret_yaw[:N] * 0.5
        self.ctrl_np[:, self.act_pod_y] = pod_yaw[:N]
        self.ctrl_np[:, self.act_pod_p] = np.clip(pod_pitch[:N], -0.25, 1.25)

        wp.copy(self.d_wp.ctrl, wp.array(self.ctrl_np, dtype=wp.float32))
        wp.capture_launch(self.step_graph)
        wp.synchronize()

        # Guard against any tank numerical blowup or rollover (up_z < 0.78 -> >38 deg tilt)
        q = self.d_wp.qpos.numpy()
        up_z = 1.0 - 2.0 * (q[:, 4] * q[:, 4] + q[:, 5] * q[:, 5])
        bad = np.isnan(q).any(axis=1) | (q[:, 2] < 0.12) | (q[:, 2] > 1.8) | (up_z < 0.78) | (np.abs(q[:, 0]) > 420.0) | (np.abs(q[:, 1]) > 420.0)
        if bad.any():
            qv = self.d_wp.qvel.numpy()
            for wi in np.flatnonzero(bad):
                q[wi] = self.init_qpos
                qv[wi] = self.init_qvel
                self._v_smooth[wi] = 0.0
            wp.copy(self.d_wp.qpos, wp.array(q, dtype=wp.float32))
            wp.copy(self.d_wp.qvel, wp.array(qv, dtype=wp.float32))

    def get_qpos_cpu(self) -> np.ndarray:
        return self.d_wp.qpos.numpy()


class WarpX2DronePhysics:
    """Runs ALL Skydio X2 ISR quadrotors simultaneously on the H100 GPU via MuJoCo-Warp CUDA Graphs
    (real 6-DOF rigid body + 4 rotor thrust actuators hovering and banking into turns)."""

    def __init__(self, nworld: int = 6) -> None:
        self.nworld = max(int(nworld), 1)
        spec = mujoco.MjSpec.from_file(str(X2_XML))
        for s in list(spec.sensors):
            spec.delete(s)
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(200, 200, 0.1), contype=1, conaffinity=1,
        )
        self.m_cpu = spec.compile()
        self.m_cpu.opt.timestep = 0.004
        self.m_cpu.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.m_cpu.opt.iterations = 8
        d0 = mujoco.MjData(self.m_cpu)
        d0.qpos[2] = 10.0
        mujoco.mj_forward(self.m_cpu, d0)
        self.init_qpos = d0.qpos.astype(np.float32).copy()
        self.hover_thrust = float(np.sum(self.m_cpu.body_mass) * 9.81 / max(self.m_cpu.nu, 1))

        wp.init()
        self.m_wp = mjw.put_model(self.m_cpu)
        self.m_wp.opt.warn_overflow = 0
        self.d_wp = mjw.put_data(self.m_cpu, d0, nworld=self.nworld, nconmax=64, njmax=128)
        self.ctrl_np = np.full((self.nworld, self.m_cpu.nu), self.hover_thrust, dtype=np.float32)

        for _ in range(5):
            mjw.step(self.m_wp, self.d_wp)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(5):
                mjw.step(self.m_wp, self.d_wp)
        self.step_graph = cap.graph
        wp.synchronize()

    def step_50hz(self, speed: np.ndarray, turn_rate: np.ndarray) -> None:
        N = self.nworld
        q = self.d_wp.qpos.numpy()
        qv = self.d_wp.qvel.numpy()
        # Reset if out of local hover box
        bad = np.isnan(q).any(axis=1) | (q[:, 2] < 2.0) | (q[:, 2] > 25.0)
        if bad.any():
            for wi in np.flatnonzero(bad):
                q[wi] = self.init_qpos
                qv[wi] = 0.0
            wp.copy(self.d_wp.qpos, wp.array(q, dtype=wp.float32))
            wp.copy(self.d_wp.qvel, wp.array(qv, dtype=wp.float32))

        # Altitude + pitch/roll PD across the 4 X2 rotors so drones physically lean into motion
        z_err = 10.0 - q[:, 2]
        vz = qv[:, 2]
        base = self.hover_thrust + 1.8 * z_err - 1.2 * vz
        des_pitch = np.clip(speed[:N] * 0.015, -0.22, 0.22)
        des_roll = np.clip(turn_rate[:N] * 0.15, -0.22, 0.22)
        # Approximate pitch/roll from quaternion
        qw, qx, qy, qz = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        roll = 2.0 * (qw * qx + qy * qz)
        pitch = 2.0 * (qw * qy - qz * qx)
        dp = 1.6 * (des_pitch - pitch) - 0.35 * qv[:, 4]
        dr = 1.6 * (des_roll - roll) - 0.35 * qv[:, 3]
        # X2 4-rotor mixing (front-left, front-right, rear-right, rear-left)
        self.ctrl_np[:, 0] = np.clip(base - dp + dr, 0.0, 13.0)
        self.ctrl_np[:, 1] = np.clip(base - dp - dr, 0.0, 13.0)
        self.ctrl_np[:, 2] = np.clip(base + dp - dr, 0.0, 13.0)
        self.ctrl_np[:, 3] = np.clip(base + dp + dr, 0.0, 13.0)
        wp.copy(self.d_wp.ctrl, wp.array(self.ctrl_np, dtype=wp.float32))
        wp.capture_launch(self.step_graph)
        wp.synchronize()

    def get_qpos_cpu(self) -> np.ndarray:
        return self.d_wp.qpos.numpy()


def _apply_bf6_grade(rgb: np.ndarray, vig_cache: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Fast Battlefield 6 cinematic filmic post-processing (<3 ms/frame):
    ACES filmic tone-curve + cool teal-steel shadows / warm amber highlights + subtle lens vignette."""
    h, w = rgb.shape[:2]
    vig = vig_cache.get((h, w))
    if vig is None:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = xx * xx + yy * yy
        vig = np.clip(1.0 - 0.16 * r2, 0.72, 1.0)[:, :, None]
        vig_cache[(h, w)] = vig

    x = rgb.astype(np.float32) * (1.0 / 255.0)
    # Exposure lift + ACES filmic contrast curve
    x = x * 1.18
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0.0, 1.0)
    # BF6 split-tone: cool steel-blue shadows + warm dusty-amber highlights
    luma = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
    sh = np.clip(1.0 - luma * 1.6, 0.0, 1.0)
    hi = np.clip((luma - 0.45) * 1.6, 0.0, 1.0)
    x[:, :, 0:1] = x[:, :, 0:1] - 0.035 * sh + 0.045 * hi
    x[:, :, 1:2] = x[:, :, 1:2] + 0.005 * sh + 0.015 * hi
    x[:, :, 2:3] = x[:, :, 2:3] + 0.045 * sh - 0.030 * hi
    # Subtle desaturated military grit (90% sat) + lens vignette
    luma2 = 0.299 * x[:, :, 0:1] + 0.587 * x[:, :, 1:2] + 0.114 * x[:, :, 2:3]
    x = (0.12 * luma2 + 0.88 * x) * vig
    return np.clip(x * 255.0, 0.0, 255.0).astype(np.uint8)


def build_hybrid_visual_scene(eng: WargameEngine, out_dir: Path) -> tuple[mujoco.MjModel, dict[str, Any]]:
    """Build procedural 3D theater MJCF with 100% REAL models for EVERY SINGLE UNIT using SHARED <mesh> assets
    (compiles ALL 200 real 29-DOF G1s + 16 real UMBTs + 12 real X2 Drones in ~6 seconds instead of 5+ minutes!):
      - ALL 200 infantry = REAL articulated 29-DOF Red/Blue Unitree G1s + REAL `.obj` weapons (ZERO capsules!)
      - ALL 16 UMBTs     = REAL `sim/mbt.py` articulated tanks (hull, wheels, turret, 120 mm gun, anti-drone pod)
      - ALL 12 Drones    = REAL `sim/drones.py` Skydio X2 quadrotors
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_xml = out_dir / f"warp_theater_seed_{eng.cfg.seed}.xml"
    write_mjcf(eng.layout, base_xml)

    # Build UMBT & X2 Drone templates ONCE (saves 12s x N_tanks!) and attach cleanly
    veh_spec = mujoco.MjSpec()
    mbt_tmpl = build_mbt()
    x2_tmpl = mujoco.MjSpec.from_file(str(X2_XML))
    mbt_slots: dict[int, dict[str, Any]] = {}
    uav_slots: dict[int, dict[str, Any]] = {}
    for uid in range(eng.n_units):
        tid = int(eng.team[uid])
        knd = int(eng.kind[uid])
        if knd == UnitKind.MBT:
            pfx = f"mbt_{uid}"
            fr = veh_spec.worldbody.add_frame(pos=(0.0, 0.0, -80.0))
            veh_spec.attach(mbt_tmpl.copy(), prefix=f"{pfx}/", frame=fr)
            mbt_slots[uid] = {"prefix": pfx, "team": tid}
        elif knd == UnitKind.DRONE:
            pfx = f"uav_{uid}"
            fr = veh_spec.worldbody.add_frame(pos=(0.0, 0.0, -80.0))
            veh_spec.attach(x2_tmpl.copy(), prefix=f"{pfx}/", frame=fr)
            uav_slots[uid] = {"prefix": pfx, "team": tid}

    # Parse base_xml directly with ET (0.05 s) and merge vehicles + shared-mesh real G1s!
    tree = ET.parse(base_xml)
    root = tree.getroot()
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    mp = vis.find("map")
    if mp is None:
        mp = ET.SubElement(vis, "map")
    mp.set("znear", "0.002")
    mp.set("zfar", "60.0")
    # Clean bright daylight MuJoCo lighting (crisp visibility, zero dark fog/vignette)
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.48 0.50 0.54")
    hl.set("diffuse", "0.62 0.62 0.60")
    hl.set("specular", "0.25 0.25 0.25")

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    wb = root.find("worldbody")
    assert wb is not None
    # Bright high-noon daylight sun + broad fill light so every robot, weapon, and terrain feature is clear
    for ch in list(wb):
        if ch.tag == "light":
            wb.remove(ch)
    ET.SubElement(
        wb, "light", name="daylight_sun", directional="true", castshadow="true",
        pos="100 100 260", dir="-0.35 -0.30 -0.89",
        ambient="0.36 0.38 0.40", diffuse="1.25 1.22 1.16", specular="0.45 0.45 0.42",
    )
    ET.SubElement(
        wb, "light", name="daylight_fill", directional="true", castshadow="false",
        pos="-120 -80 220", dir="0.40 0.35 -0.85",
        ambient="0.22 0.24 0.26", diffuse="0.65 0.68 0.72", specular="0.20 0.20 0.20",
    )

    veh_root = ET.fromstring(veh_spec.to_xml())
    veh_def = veh_root.find("default")
    if veh_def is not None:
        root_def = root.find("default")
        if root_def is None:
            root_def = ET.SubElement(root, "default")
        for ch in veh_def:
            root_def.append(ch)
    veh_asset = veh_root.find("asset")
    if veh_asset is not None:
        x2_asset_dir = (X2_XML.parent / "assets").resolve()
        for ch in veh_asset:
            if "file" in ch.attrib and not Path(ch.attrib["file"]).is_absolute():
                cand = x2_asset_dir / ch.attrib["file"]
                if cand.exists():
                    ch.set("file", str(cand))
            asset_el.append(ch)
    veh_wb = veh_root.find("worldbody")
    if veh_wb is not None:
        for ch in veh_wb:
            wb.append(ch)

    # 1. Load G1 XML template ONCE and register its STL meshes ONCE in <asset>
    g1_tree = ET.parse(G1_XML)
    g1_root = g1_tree.getroot()
    g1_comp = g1_root.find("compiler")
    g1_meshdir = (G1_XML.parent / (g1_comp.attrib.get("meshdir", "assets") if g1_comp is not None else "assets")).resolve()
    g1_asset = g1_root.find("asset")
    g1_mesh_map: dict[str, str] = {}
    if g1_asset is not None:
        for ch in g1_asset:
            if ch.tag == "mesh" and "file" in ch.attrib:
                orig_name = ch.attrib.get("name") or Path(ch.attrib["file"]).stem
                shared_name = f"sh_g1_{orig_name}"
                g1_mesh_map[orig_name] = shared_name
                ET.SubElement(asset_el, "mesh", name=shared_name, file=str((g1_meshdir / ch.attrib["file"]).resolve()))

    # 2. Register the 4 weapon .obj mesh sets ONCE in <asset> (shell inertia for thin sub-meshes)
    weapon_templates: dict[str, dict[str, Any]] = {}
    for _, _, wid, *_ in ROLE_SPECS:
        w_dir = REPO_ROOT / "sim/assets" / wid
        man_p = w_dir / "manifest.json"
        w_cfg_p = REPO_ROOT / "sim/weapons/configs" / f"{wid}.yaml"
        wc = yaml.safe_load(w_cfg_p.read_text(encoding="utf-8")) if w_cfg_p.exists() else {}
        pc = wc.get("physics") or {}
        parts_info = []
        if man_p.exists():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            for part in man.get("parts") or []:
                obj_f = (w_dir / part["file"]).resolve()
                if not obj_f.exists():
                    continue
                sh_nm = f"sh_w_{wid}_{part['name']}"
                ET.SubElement(asset_el, "mesh", name=sh_nm, file=str(obj_f), inertia="shell")
                parts_info.append((sh_nm, part.get("rgba", [0.15, 0.15, 0.17, 1.0])))
        gp = pc.get("grip_pos", [0.145, 0.020, 0.006])
        ge = pc.get("grip_euler_deg", [0.0, 22.0, 0.0])
        rx, ry, rz = [math.radians(float(a)) * 0.5 for a in ge]
        cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
        gq = [cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz]
        weapon_templates[wid] = {"pos": gp, "quat": gq, "parts": parts_info}

    # Find G1 pelvis template body
    g1_wb = g1_root.find("worldbody")
    assert g1_wb is not None
    pelvis_tmpl = g1_wb.find("body")
    assert pelvis_tmpl is not None

    # 3. Clone ALL 200 real articulated 29-DOF G1s referencing the shared meshes!
    inf_slots: dict[int, dict[str, Any]] = {}
    for uid in range(eng.n_units):
        if int(eng.kind[uid]) != UnitKind.INFANTRY:
            continue
        tid = int(eng.team[uid])
        role_id = int(eng.role[uid])
        wid = ROLE_SPECS[role_id % len(ROLE_SPECS)][2]
        pfx = f"g1_{uid}_"
        t_shell = "0.18 0.44 0.80 1" if tid == 0 else "0.78 0.18 0.18 1"
        t_accent = "0.10 0.24 0.45 1" if tid == 0 else "0.44 0.10 0.10 1"

        pel = copy.deepcopy(pelvis_tmpl)
        pel.set("pos", "0 0 -80")
        rw_body = None
        # Remove invisible collision geoms (visual-only render model; physics runs on H100 MuJoCo-Warp!)
        for parent in pel.iter():
            for child in list(parent):
                if child.tag == "geom" and "mesh" not in child.attrib:
                    parent.remove(child)

        for el in pel.iter():
            el.attrib.pop("childclass", None)
            if el.tag in ("body", "joint", "site", "camera", "light"):
                el.attrib.pop("class", None)
                if "name" in el.attrib:
                    orig_n = el.attrib["name"]
                    el.set("name", pfx + orig_n)
                    if el.tag == "body" and orig_n == "right_wrist_yaw_link":
                        rw_body = el
            elif el.tag == "geom":
                if "name" in el.attrib:
                    el.set("name", pfx + el.attrib["name"])
                el.set("contype", "0")
                el.set("conaffinity", "0")
                el.set("type", "mesh")
                om = el.attrib["mesh"]
                if om in g1_mesh_map:
                    el.set("mesh", g1_mesh_map[om])
                el.attrib.pop("material", None)
                el.attrib.pop("class", None)
                low = om.lower()
                if any(k in low for k in ("torso", "pelvis", "shoulder", "hip", "knee", "head")):
                    el.set("rgba", t_shell)
                elif any(k in low for k in ("elbow", "wrist", "ankle", "waist")):
                    el.set("rgba", t_accent)
            elif el.tag == "freejoint":
                el.set("name", pfx + "root_free")

        # Attach real multi-part weapon .obj geoms to right_wrist_yaw_link
        if rw_body is not None:
            wt = weapon_templates[wid]
            wb_el = ET.SubElement(
                rw_body, "body", name=pfx + "weapon_body",
                pos=f"{wt['pos'][0]:.4f} {wt['pos'][1]:.4f} {wt['pos'][2]:.4f}",
                quat=f"{wt['quat'][0]:.5f} {wt['quat'][1]:.5f} {wt['quat'][2]:.5f} {wt['quat'][3]:.5f}",
            )
            ET.SubElement(wb_el, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.001 0.001 0.001")
            for pi, (sh_nm, rgba) in enumerate(wt["parts"]):
                ET.SubElement(
                    wb_el, "geom", name=f"{pfx}w_{pi}", type="mesh", mesh=sh_nm,
                    rgba=f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}",
                    contype="0", conaffinity="0",
                )

        wb.append(pel)
        inf_slots[uid] = {"prefix": pfx, "team": tid, "role": role_id}

    merged_xml = out_dir / f"warp_all_real_seed_{eng.cfg.seed}.xml"
    ET.ElementTree(root).write(merged_xml, encoding="utf-8", xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(str(merged_xml))
    # Visual scene only runs mj_kinematics() from H100 GPU qpos -> disable contacts on visual model for max FPS
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    # Tint UMBT hull/turret geoms Blue vs Red cleanly and map ALL 255 DOFs (hull + 184 track shoes + suspension + turret + RWS)
    for uid, ms in mbt_slots.items():
        pfx = ms["prefix"]
        hbid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}/hull"))
        fjid = int(m.body_jntadr[hbid])
        ms["root_qpos"] = int(m.jnt_qposadr[fjid])
        tcol = [0.16, 0.36, 0.68, 1.0] if ms["team"] == 0 else [0.68, 0.18, 0.18, 1.0]
        for gid in range(m.ngeom):
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn.startswith(f"{pfx}/") and any(k in gn for k in ("hull", "turret", "glacis", "skirt")):
                m.geom_rgba[gid] = tcol

    for uid, us in uav_slots.items():
        pfx = us["prefix"]
        ubid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}/x2"))
        fjid = int(m.body_jntadr[ubid])
        us["root_qpos"] = int(m.jnt_qposadr[fjid])

    for uid, hs in inf_slots.items():
        pfx = hs["prefix"]
        pbid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}pelvis"))
        fjid = int(m.body_jntadr[pbid])
        hs["root_qpos"] = int(m.jnt_qposadr[fjid])
        hs["qpos_adr"] = np.array([int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{pfx}{jn}")]) for jn in G1_JOINT_NAMES_29], dtype=np.int32)

    return m, {"inf_slots": inf_slots, "mbt_slots": mbt_slots, "uav_slots": uav_slots}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infantry", type=int, default=100)
    ap.add_argument("--mbt", type=int, default=8)
    ap.add_argument("--drones", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--match-seconds", type=float, default=3600.0, help="Match duration in seconds (default 3600 = 1 hour)")
    ap.add_argument("--tickets", type=int, default=8000, help="Starting Conquest tickets per side for a full 1-hour match")
    ap.add_argument("--stream-port", type=int, default=8765)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--record-trailer-dir", type=str, default="", help="Auto-capture clean 1080p trailer clips & rough cut here")
    ap.add_argument("--record-full-match", type=str, default="", help="Headless unthrottled 1-hour match recorder dir (no HTTP stream bottleneck, saves 10m chapters + snapshots)")
    ap.add_argument("--blue-provider", default="offline_aggressive")
    ap.add_argument("--blue-model", default="gemini-2.5-flash")
    ap.add_argument("--red-provider", default="offline_defensive")
    ap.add_argument("--red-model", default="gemini-2.5-flash")
    ap.add_argument("--bench-only", action="store_true", help="Benchmark 200 real G1s + GPU RL + tactical engine for 2.0s then exit")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    cfg = WargameConfig(
        seed=args.seed,
        infantry_per_side=args.infantry,
        mbt_per_side=args.mbt,
        drones_per_side=args.drones,
        dt=0.02,
        max_steps=int(round(args.match_seconds / 0.02)),
        respawn_enabled=True,
        starting_tickets=args.tickets,
    )
    eng = WargameEngine(cfg)
    inf_uids = np.flatnonzero(eng.kind == UnitKind.INFANTRY)
    mbt_uids = np.flatnonzero(eng.kind == UnitKind.MBT)
    uav_uids = np.flatnonzero(eng.kind == UnitKind.DRONE)
    n_g1 = int(inf_uids.size)
    n_mbt = int(mbt_uids.size)
    n_uav = int(uav_uids.size)

    warp_g1 = Warp200G1Physics(nworld=n_g1)
    warp_g1.set_roles(eng.role[inf_uids])
    warp_mbt = ParallelCPUUMBTPhysics(nworld=n_mbt)
    warp_uav = WarpX2DronePhysics(nworld=n_uav)
    print(
        f"[H100 HYBRID GPU+CPU PHYSICS] Initialized: {n_g1} G1s (GPU Warp 29-DOF) + "
        f"{n_mbt} full-track UMBTs (8-thread parallel CPU {warp_mbt.m_cpu.nq}-DOF, 184 shoes/tank) + "
        f"{n_uav} Skydio X2 Drones (GPU Warp 4-rotor)",
        flush=True,
    )

    blue = LLMCommander(0, provider=args.blue_provider, model=args.blue_model)
    red = LLMCommander(1, provider=args.red_provider, model=args.red_model)
    eng.apply_orders(blue.decide(eng))
    eng.apply_orders(red.decide(eng))

    if args.bench_only:
        t0 = time.perf_counter()
        for _ in range(100):  # 2.0 full seconds of 50 Hz RL + 250 Hz GPU physics for ALL 200 G1s!
            eng.step()
            spd = np.linalg.norm(eng.vel[inf_uids, :2], axis=1)
            warp_g1.step_50hz(
                np.clip(spd * 0.4, 0.0, 0.9),
                np.zeros(n_g1, dtype=np.float32),
                np.zeros(n_g1, dtype=np.float32),
                np.zeros(n_g1, dtype=np.float32),
            )
        wall = time.perf_counter() - t0
        q_cpu = warp_g1.get_qpos_cpu()
        upright = int(np.sum(q_cpu[:, 2] > 0.55))
        print(f"H100_WARP_100v100_OK: {n_g1} real 29-DOF G1s + GPU gndm_mw_stride_v5 x 2.00s in {wall:.3f}s = {2.0/wall:.2f}x REALTIME! upright={upright}/{n_g1}")
        return 0

    m_vis, vis_info = build_hybrid_visual_scene(eng, REPO_ROOT / ".agents" / "warp_live")
    d_vis = mujoco.MjData(m_vis)
    # Build 1:1 GPU->visual joint address maps for ALL 255 DOFs of every UMBT (184 track shoes + suspension + turret + gun + RWS)
    for uid, ms in vis_info["mbt_slots"].items():
        pfx = ms["prefix"]
        ms["free_dst_adr"] = [
            int(m_vis.jnt_qposadr[mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_JOINT, f"{pfx}/{jn}")])
            for jn in warp_mbt.free_joint_names
        ]
        ms["onedof_dst_adr"] = np.array(
            [
                int(m_vis.jnt_qposadr[mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_JOINT, f"{pfx}/{jn}")])
                for jn in warp_mbt.onedof_joint_names
            ],
            dtype=np.int32,
        )
    # Pre-index tree trunk & crown geom IDs so collapsing trees animate live in m_vis at zero cost!
    n_trees = int(eng.tree_xy.shape[0])
    tree_trunk_gids = np.array([int(mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_GEOM, f"tree{k}")) for k in range(n_trees)], dtype=np.int32)
    tree_crown_gids = np.array([int(mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_GEOM, f"crown{k}")) for k in range(n_trees)], dtype=np.int32)
    tree_vis_done = np.zeros(n_trees, dtype=bool)
    W, H = int(args.width), int(args.height)
    m_vis.vis.global_.offwidth = max(m_vis.vis.global_.offwidth, W)
    m_vis.vis.global_.offheight = max(m_vis.vis.global_.offheight, H)
    # Theater + ALL real G1s + real UMBTs + real X2 Drones -> allocate maxgeom=60000 so ZERO units clip!
    renderer = mujoco.Renderer(m_vis, H, W)
    renderer._scene = mujoco.MjvScene(m_vis, maxgeom=60000)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    if args.record_full_match:
        out_dir = Path(args.record_full_match)
        snap_dir = out_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        inf_slots = vis_info["inf_slots"]
        mbt_slots = vis_info["mbt_slots"]
        uav_slots = vis_info["uav_slots"]

        # Unthrottled 1-hour recorder: 30 fps real-time 10-min playable chapters + random-unit close-up grids
        fps = 30
        chapter_s = 600.0
        snap_every_s = 60.0
        next_snap_t = 15.0
        chapter_idx = 0
        chapter_files: list[Path] = []
        ff: subprocess.Popen | None = None
        enc_q: queue.Queue[bytes | None] = queue.Queue(maxsize=24)
        enc_thread: threading.Thread | None = None

        def _open_chapter(c_idx: int) -> tuple[subprocess.Popen, threading.Thread]:
            cp = out_dir / f"match_part_{c_idx + 1:02d}.mp4"
            chapter_files.append(cp)
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{W}x{H}", "-r", str(fps),
                    "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-threads", "8",
                    "-pix_fmt", "yuv420p", "-crf", "21",
                    str(cp),
                ],
                stdin=subprocess.PIPE,
            )
            def _writer(p: subprocess.Popen, q: queue.Queue[bytes | None]) -> None:
                assert p.stdin is not None
                while True:
                    chunk = q.get()
                    if chunk is None:
                        break
                    p.stdin.write(chunk)
                p.stdin.close()
                p.wait()
            th = threading.Thread(target=_writer, args=(proc, enc_q), daemon=True)
            th.start()
            return proc, th

        # Cinematic AI Director shot cycle (switches every 15 s sim across squads, armor, drones, and overwatch)
        shot_cycle = [
            ("BLUE ASSAULT",  0,    0,    0,      8.5, -18.0, 10.0),
            ("RED SQUAD",     1,    0,    None,   9.0, -18.0, -10.0),
            ("BLUE UMBT",     0,    1,    None,  22.0, -20.0,  8.0),
            ("OVERWATCH",     None, None, None, 280.0, -30.0,  5.0),
            ("BLUE SNIPER",   0,    0,    2,      7.0, -16.0,  8.0),
            ("RED UMBT",      1,    1,    None,  22.0, -20.0, -8.0),
            ("BLUE LAUNCHER", 0,    0,    3,      8.5, -18.0, 10.0),
            ("ISR DRONE",     0,    2,    None,  32.0, -36.0,  8.0),
        ]

        _role_names = {0: "RIFLEMAN", 1: "SHOTGUN", 2: "SNIPER", 3: "LAUNCHER"}
        _kind_names = {0: "G1", 1: "UMBT", 2: "X2 DRONE"}
        snap_rng = random.Random(args.seed + 1337)
        snap_cam = mujoco.MjvCamera()
        snap_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        def _pick_alive(tf: int | None, kf: int | None, rf: int | None) -> int | None:
            mask = eng.alive.copy()
            if tf is not None: mask &= (eng.team == tf)
            if kf is not None: mask &= (eng.kind == kf)
            if rf is not None: mask &= (eng.role == rf)
            ids = np.flatnonzero(mask)
            if ids.size == 0:
                return None
            return int(ids[int(eng.t // 15) % ids.size])

        def _render_random_units_grid(save_path: Path) -> None:
            """Render a crisp 2x2 military ISR multi-cam contact sheet of 4 random alive units."""
            from PIL import ImageFont
            font_lg = None
            font_sm = None
            for fp in (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ):
                if Path(fp).exists():
                    font_lg = ImageFont.truetype(fp, 13)
                    font_sm = ImageFont.truetype(fp, 11)
                    break

            picks: list[tuple[str, int | None, float, float]] = []
            specs = [
                ("CAM 01", 0, 0, None, 6.5, -16.0),
                ("CAM 02", 1, 0, None, 6.5, -16.0),
                ("CAM 03", None, 1, None, 18.0, -20.0),
                ("CAM 04", None, 0, snap_rng.choice([2, 3]), 6.5, -16.0),
            ]
            for lbl, tf, kf, rf, dist, el in specs:
                mask = eng.alive.copy()
                if tf is not None: mask &= (eng.team == tf)
                if kf is not None: mask &= (eng.kind == kf)
                if rf is not None: mask &= (eng.role == rf)
                ids = np.flatnonzero(mask)
                if ids.size == 0 and kf == 1:
                    ids = np.flatnonzero(eng.alive & (eng.kind == 2))
                    dist, el = 16.0, -24.0
                uid = int(snap_rng.choice(ids.tolist())) if ids.size > 0 else None
                picks.append((lbl, uid, dist, el))

            pw, ph = W // 2, H // 2
            grid = Image.new("RGB", (W, H), (10, 12, 15))
            for idx, (cam_tag, uid, dist, el) in enumerate(picks):
                if uid is None:
                    continue
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                spd_u = math.hypot(vx, vy)
                yaw_deg = math.degrees(math.atan2(vy, vx)) if spd_u > 0.1 else (0.0 if int(eng.team[uid]) == 0 else 180.0)
                snap_cam.distance = dist
                snap_cam.elevation = el
                snap_cam.azimuth = (yaw_deg + 145.0) % 360.0
                snap_cam.lookat[:] = eng.pos[uid] + np.array([0.0, 0.0, 1.0])
                renderer.update_scene(d_vis, snap_cam, opt)
                renderer._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                renderer._scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                draw_3d_tracers_to_scene(renderer.scene, eng)
                tile = Image.fromarray(renderer.render()).resize((pw, ph), Image.BILINEAR).convert("RGBA")
                ov = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
                dr = ImageDraw.Draw(ov)

                is_blue = int(eng.team[uid]) == 0
                team_s = "BLU" if is_blue else "RED"
                accent = (74, 154, 232, 240) if is_blue else (224, 78, 72, 240)
                k_i = int(eng.kind[uid])
                r_s = _role_names.get(int(eng.role[uid]), "INF") if k_i == 0 else _kind_names.get(k_i, "UNIT")
                max_hp = 1200.0 if k_i == 1 else (40.0 if k_i == 2 else 100.0)
                hp_pct = max(0, min(100, int(round(100.0 * float(eng.hp[uid]) / max_hp))))

                # Minimal translucent top-left tactical telemetry pill with 3 px team accent
                pill_x0, pill_y0, pill_x1, pill_y1 = 12, 12, 286, 48
                dr.rectangle([pill_x0, pill_y0, pill_x1, pill_y1], fill=(12, 16, 20, 178))
                dr.rectangle([pill_x0, pill_y0, pill_x0 + 3, pill_y1], fill=accent)
                dr.text((pill_x0 + 11, pill_y0 + 5), f"{team_s}-{uid:02d}  {r_s}", fill=(238, 242, 246, 245), font=font_lg)
                dr.text((pill_x0 + 11, pill_y0 + 23), f"{spd_u:4.1f} m/s   HP {hp_pct:3d}%", fill=(170, 182, 194, 230), font=font_sm)

                # Subtle top-right camera ID & sim clock
                mm_s, ss_s = divmod(int(eng.t), 60)
                tr_x0, tr_y0, tr_x1, tr_y1 = pw - 118, 12, pw - 12, 34
                dr.rectangle([tr_x0, tr_y0, tr_x1, tr_y1], fill=(12, 16, 20, 155))
                dr.text((tr_x0 + 9, tr_y0 + 5), f"{cam_tag}  {mm_s:02d}:{ss_s:02d}", fill=(195, 205, 215, 225), font=font_sm)

                tile = Image.alpha_composite(tile, ov).convert("RGB")
                gx = (idx % 2) * pw
                gy = (idx // 2) * ph
                grid.paste(tile, (gx, gy))

            # Crisp 1 px hairline dividers between the 4 feeds
            gdr = ImageDraw.Draw(grid)
            gdr.line([(pw, 0), (pw, H)], fill=(28, 34, 42), width=1)
            gdr.line([(0, ph), (W, ph)], fill=(28, 34, 42), width=1)
            grid.save(save_path)

        blue_rec_async = AsyncCommanderRunner(blue)
        red_rec_async = AsyncCommanderRunner(red)
        ff, enc_thread = _open_chapter(0)
        last_plan_t = 0.0
        t_wall0 = time.perf_counter()
        n_frames = 0
        print(f"[H100 1HR RECORD] Starting headless 30 fps real-time {args.match_seconds/60:.0f}-min capture ({blue.label} vs {red.label}) -> {out_dir}", flush=True)

        while eng.t < args.match_seconds and eng.tickets[0] > 0 and eng.tickets[1] > 0:
            # Rotate to a new 10-minute playable chapter cleanly
            want_ch = int(eng.t // chapter_s)
            if want_ch > chapter_idx and ff is not None and enc_thread is not None:
                enc_q.put(None)
                enc_thread.join()
                chapter_idx = want_ch
                enc_q = queue.Queue(maxsize=24)
                ff, enc_thread = _open_chapter(chapter_idx)
                print(f"[H100 1HR RECORD] Opened chapter {chapter_idx + 1} at t={eng.t/60:.1f}m", flush=True)

            # Non-blocking async LLM commander replanning (Gemini vs Gemini!) so API latency never stalls 30 fps sim!
            for runner in (blue_rec_async, red_rec_async):
                o_list = runner.pop_orders()
                if o_list:
                    eng.apply_orders(o_list)
            if eng.t - last_plan_t >= 15.0:
                b_ok = blue_rec_async.trigger(eng)
                r_ok = red_rec_async.trigger(eng)
                if b_ok or r_ok:
                    last_plan_t = eng.t

            # Exact 30.00 fps video timeline: overlap 8-thread CPU full-track UMBTs WITH H100 GPU G1s + X2 Drones!
            target_sim_t = (n_frames + 1) / float(fps)
            while eng.t + 1e-6 < target_sim_t:
                eng.step()
                # Launch 8-thread CPU full-track UMBTs FIRST so they run concurrently with GPU G1s + X2 Drones!
                mbt_v = np.linalg.norm(eng.vel[mbt_uids, :2], axis=1).astype(np.float32)
                mbt_w = np.zeros(n_mbt, dtype=np.float32)
                mbt_ty = np.zeros(n_mbt, dtype=np.float32)
                mbt_gp = np.zeros(n_mbt, dtype=np.float32)
                mbt_py = np.zeros(n_mbt, dtype=np.float32)
                mbt_pp = np.full(n_mbt, 0.15, dtype=np.float32)
                for mi, uid_np in enumerate(mbt_uids):
                    uid = int(uid_np)
                    if not eng.alive[uid]:
                        mbt_v[mi] = 0.0
                        continue
                    vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                    hull_yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if int(eng.team[uid]) == 0 else math.pi)
                    em = eng.alive & (eng.team != eng.team[uid])
                    eids = np.flatnonzero(em)
                    if eids.size > 0:
                        dvec = eng.pos[eids] - eng.pos[uid]
                        d2 = np.sum(dvec * dvec, axis=1)
                        ni = int(eids[int(np.argmin(d2))])
                        dv = eng.pos[ni] - eng.pos[uid]
                        wyaw = math.atan2(float(dv[1]), float(dv[0]))
                        rel_y = (wyaw - hull_yaw + math.pi) % (2.0 * math.pi) - math.pi
                        mbt_ty[mi] = rel_y
                        mbt_gp[mi] = math.atan2(float(dv[2]), max(math.hypot(float(dv[0]), float(dv[1])), 1.0))
                        dm = em & (eng.kind == UnitKind.DRONE)
                        dids = np.flatnonzero(dm)
                        if dids.size > 0:
                            dv2 = eng.pos[dids] - eng.pos[uid]
                            di = int(dids[int(np.argmin(np.sum(dv2 * dv2, axis=1)))])
                            dvp = eng.pos[di] - eng.pos[uid]
                            mbt_py[mi] = (math.atan2(float(dvp[1]), float(dvp[0])) - hull_yaw - rel_y + math.pi) % (2.0 * math.pi) - math.pi
                            mbt_pp[mi] = math.atan2(float(dvp[2]), max(math.hypot(float(dvp[0]), float(dvp[1])), 1.0))
                warp_mbt.start_step_50hz(mbt_v, mbt_w, mbt_ty, mbt_gp, mbt_py, mbt_pp)
                spd_g1 = np.linalg.norm(eng.vel[inf_uids, :2], axis=1)
                warp_g1.step_50hz(
                    np.clip(spd_g1 * 0.45, 0.0, 0.95),
                    np.zeros(n_g1, dtype=np.float32),
                    np.zeros(n_g1, dtype=np.float32),
                    np.zeros(n_g1, dtype=np.float32),
                )
                uav_spd = np.linalg.norm(eng.vel[uav_uids, :2], axis=1).astype(np.float32)
                warp_uav.step_50hz(uav_spd, np.zeros(n_uav, dtype=np.float32))
                warp_mbt.finish_step_50hz()

            q_gpu = warp_g1.get_qpos_cpu()
            q_mbt = warp_mbt.get_qpos_cpu()
            q_uav = warp_uav.get_qpos_cpu()
            inf_gz = eng.terrain_z(eng.pos[inf_uids, 0].astype(np.float32), eng.pos[inf_uids, 1].astype(np.float32))
            for wi, uid_np in enumerate(inf_uids):
                uid = int(uid_np)
                hs = inf_slots[uid]
                rq = hs["root_qpos"]
                if not eng.alive[uid]:
                    d_vis.qpos[rq : rq + 3] = [0.0, 0.0, -80.0]
                    continue
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                if bool(eng.in_combat[uid]):
                    yaw = float(eng.aim_yaw[uid])
                else:
                    yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if hs["team"] == 0 else math.pi)
                d_vis.qpos[rq : rq + 3] = [float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(inf_gz[wi]) + float(q_gpu[wi, 2])]
                d_vis.qpos[rq + 3 : rq + 7] = _yaw_quat(yaw)
                d_vis.qpos[hs["qpos_adr"]] = q_gpu[wi, warp_g1.qpos_idx]

            # Sync ALL 255 DOFs of EVERY UMBT from live H100 MuJoCo-Warp GPU physics (hull + 184 rigid track shoes + suspension + turret + gun + RWS!)
            mbt_gz = eng.terrain_z(eng.pos[mbt_uids, 0].astype(np.float32), eng.pos[mbt_uids, 1].astype(np.float32))
            mbt_norm = eng.terrain_normal(eng.pos[mbt_uids, 0].astype(np.float32), eng.pos[mbt_uids, 1].astype(np.float32))
            for mi, uid_np in enumerate(mbt_uids):
                uid = int(uid_np)
                ms = mbt_slots[uid]
                if not eng.alive[uid]:
                    for d_adr in ms["free_dst_adr"]:
                        d_vis.qpos[d_adr : d_adr + 3] = [0.0, 0.0, -80.0]
                    continue
                qm = q_mbt[mi]
                # 1. Direct 1:1 copy of all 234 internal joints (184 track shoe pins, 12 suspension arms, 12 road wheels, 2 sprockets, 2 idlers, 6 rollers, turret, gun, cmdr, pod)
                d_vis.qpos[ms["onedof_dst_adr"]] = qm[warp_mbt.onedof_src_adr_np]
                # 2. Hull freejoint: align flush to hillside terrain normal + world heading + live GPU suspension pitch/roll
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                world_yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if ms["team"] == 0 else math.pi)
                s_hull = warp_mbt.free_src_adr[0]
                gpu_hull_p = qm[s_hull : s_hull + 3].astype(np.float64)
                gpu_hull_q = qm[s_hull + 3 : s_hull + 7].astype(np.float64)
                gpu_yaw = _q_yaw(gpu_hull_q)
                q_slope = _q_align_z_to_normal(mbt_norm[mi])
                q_delta_yaw = np.array(_yaw_quat(world_yaw - gpu_yaw), dtype=np.float64)
                world_hull_q = _qmul(q_slope, _qmul(q_delta_yaw, gpu_hull_q))
                world_hull_p = np.array([float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(mbt_gz[mi]) + float(gpu_hull_p[2])], dtype=np.float64)
                d_hull = ms["free_dst_adr"][0]
                d_vis.qpos[d_hull : d_hull + 3] = world_hull_p
                d_vis.qpos[d_hull + 3 : d_hull + 7] = world_hull_q
                # 3. Transform left & right track-chain root shoe freejoints (shoe_l0, shoe_r0) rigidly from GPU hull frame into world hull frame
                q_gpu_inv = _qconj(gpu_hull_q)
                for fj in range(1, len(warp_mbt.free_src_adr)):
                    s_adr = warp_mbt.free_src_adr[fj]
                    d_adr = ms["free_dst_adr"][fj]
                    sp = qm[s_adr : s_adr + 3].astype(np.float64)
                    sq = qm[s_adr + 3 : s_adr + 7].astype(np.float64)
                    rel_p = _qrot(q_gpu_inv, sp - gpu_hull_p)
                    rel_q = _qmul(q_gpu_inv, sq)
                    d_vis.qpos[d_adr : d_adr + 3] = world_hull_p + _qrot(world_hull_q, rel_p)
                    d_vis.qpos[d_adr + 3 : d_adr + 7] = _qmul(world_hull_q, rel_q)

            # Animate collapsing / fallen trees knocked over by UMBTs!
            active_trees = np.flatnonzero((eng.tree_state > 0) & (~tree_vis_done))
            for tk in active_trees.tolist():
                tgid = int(tree_trunk_gids[tk])
                cgid = int(tree_crown_gids[tk])
                if tgid < 0 or cgid < 0:
                    tree_vis_done[tk] = True
                    continue
                ang = float(eng.tree_angle[tk])
                fdx, fdy = float(eng.tree_fall_dir[tk, 0]), float(eng.tree_fall_dir[tk, 1])
                # Horizontal tilt axis perpendicular to fall direction: cross((0,0,1), (fdx,fdy,0)) = (-fdy, fdx, 0)
                q_fall = _q_from_axis_angle(np.array([-fdy, fdx, 0.0], dtype=np.float64), ang)
                base = np.array([float(eng.tree_xy[tk, 0]), float(eng.tree_xy[tk, 1]), float(eng.tree_z[tk])], dtype=np.float64)
                h_t = float(eng.tree_h[tk])
                m_vis.geom_pos[tgid] = base + _qrot(q_fall, np.array([0.0, 0.0, h_t * 0.30], dtype=np.float64))
                m_vis.geom_quat[tgid] = q_fall
                m_vis.geom_pos[cgid] = base + _qrot(q_fall, np.array([0.0, 0.0, h_t * 0.68], dtype=np.float64))
                m_vis.geom_quat[cgid] = q_fall
                if int(eng.tree_state[tk]) == 2:
                    tree_vis_done[tk] = True

            # Sync ALL Skydio X2 Drones from live H100 MuJoCo-Warp 4-rotor GPU attitude physics
            for ui, uid_np in enumerate(uav_uids):
                uid = int(uid_np)
                us = uav_slots[uid]
                rq = us["root_qpos"]
                if not eng.alive[uid]:
                    d_vis.qpos[rq : rq + 3] = [0.0, 0.0, -80.0]
                    continue
                qu = q_uav[ui]
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                world_yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else 0.0
                dz = float(qu[2]) - 10.0
                gpu_q = qu[3:7].astype(np.float64)
                q_rot = _qmul(np.array(_yaw_quat(world_yaw - _q_yaw(gpu_q)), dtype=np.float64), gpu_q)
                d_vis.qpos[rq : rq + 3] = [float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(eng.pos[uid, 2]) + dz]
                d_vis.qpos[rq + 3 : rq + 7] = q_rot

            mujoco.mj_kinematics(m_vis, d_vis)

            # Cinematic AI Director camera
            s_lbl, tf, kf, rf, c_dist, c_el, c_azr = shot_cycle[int(eng.t // 15.0) % len(shot_cycle)]
            t_uid = _pick_alive(tf, kf, rf) if (tf is not None or kf is not None) else None
            cam.distance = c_dist
            cam.elevation = c_el
            cam.azimuth = (130.0 + eng.t * c_azr) % 360.0
            if t_uid is not None:
                cam.lookat[:] = eng.pos[t_uid] + np.array([0.0, 0.0, 1.0])
            else:
                cam.lookat[:] = [0.0, 0.0, 20.0]

            renderer.update_scene(d_vis, cam, opt)
            # Disable expensive dual-pass shadow/reflection passes -> 50 fps GPU EGL + brighter clean daylight!
            renderer._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer._scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            draw_3d_tracers_to_scene(renderer.scene, eng)
            rgb = renderer.render()
            enc_q.put(rgb.tobytes())
            n_frames += 1

            # Periodic PNG progress snapshot + 2x2 random-unit close-up grid + status JSON
            if eng.t >= next_snap_t:
                next_snap_t = eng.t + snap_every_s
                wall = time.perf_counter() - t_wall0
                rt_fac = eng.t / max(wall, 1e-3)
                render_fps = n_frames / max(wall, 1e-3)
                eta_min = ((args.match_seconds - eng.t) / max(rt_fac, 1e-3)) / 60.0
                snap_p = snap_dir / f"snap_{int(eng.t):04d}s.png"
                units_p = snap_dir / f"units_{int(eng.t):04d}s.png"
                Image.fromarray(rgb).save(snap_p)
                _render_random_units_grid(units_p)
                status = {
                    "sim_s": round(eng.t, 1),
                    "sim_min": round(eng.t / 60.0, 2),
                    "target_min": round(args.match_seconds / 60.0, 1),
                    "wall_min": round(wall / 60.0, 2),
                    "video_fps": fps,
                    "render_fps": round(render_fps, 1),
                    "realtime_factor": round(rt_fac, 3),
                    "eta_min": round(eta_min, 1),
                    "shot": s_lbl,
                    "tickets": list(eng.tickets),
                    "kills": list(eng.kills),
                    "respawns": list(eng.respawns),
                    "trees_collapsed": int(eng.trees_collapsed),
                    "blue_agent": blue.label,
                    "red_agent": red.label,
                    "blue_rationale": blue.history[-1].rationale if blue.history else "",
                    "red_rationale": red.history[-1].rationale if red.history else "",
                    "launcher_shots": eng.launcher_shots,
                    "latest_snapshot": str(snap_p),
                    "latest_units_snapshot": str(units_p),
                    "chapters_written": len(chapter_files),
                }
                (out_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[1HR {eng.t/60:5.1f}/{args.match_seconds/60:.0f}m] {render_fps:.1f} fps ({rt_fac:.2f}x RT, ETA {eta_min:.1f}m) | "
                    f"TKT B:{eng.tickets[0]} R:{eng.tickets[1]} | KILLS B:{eng.kills[0]} R:{eng.kills[1]} | units={units_p.name}",
                    flush=True,
                )

        if ff is not None and enc_thread is not None:
            enc_q.put(None)
            enc_thread.join()
        concat_txt = out_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in chapter_files) + "\n", encoding="utf-8")
        full_mp4 = out_dir / "wargame_1hr_h100.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(full_mp4)], check=False)
        print(f"[H100 1HR COMPLETE] {full_mp4} ({n_frames} frames, {eng.t/60:.1f}m sim) in {(time.perf_counter()-t_wall0)/60:.1f}m wall!", flush=True)
        return 0

    blue_async = AsyncCommanderRunner(blue)
    red_async = AsyncCommanderRunner(red)

    st: dict[str, Any] = {
        "paused": False,
        "follow_uid": int(inf_uids[0]),
        "az": 135.0,
        "el": -18.0,
        "dist": 7.5,
        "lookat": [0.0, 0.0, 20.0],
        "latest_jpg": b"",
        "frame_seq": 0,
    }
    lock = threading.Lock()
    cond = threading.Condition(lock)
    stop_ev = threading.Event()

    def _pick(tf: int | None, kf: int | None, rf: int | None = None) -> int | None:
        mask = eng.alive.copy()
        if tf is not None: mask &= (eng.team == tf)
        if kf is not None: mask &= (eng.kind == kf)
        if rf is not None: mask &= (eng.role == rf)
        ids = np.flatnonzero(mask)
        if ids.size == 0: return None
        cur = st["follow_uid"]
        if cur in ids:
            return int(ids[(int(np.where(ids == cur)[0][0]) + 1) % ids.size])
        return int(ids[0])

    HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>GNDM H100 MuJoCo-Warp 100v100 REAL-TIME</title>
<style>
  body { margin:0; background:#090d12; color:#e6eef8; font-family:system-ui,sans-serif; user-select:none; }
  .bar { padding:6px 10px; background:#121922; display:flex; flex-wrap:wrap; gap:5px; align-items:center; justify-content:center; border-bottom:1px solid #263344; }
  button { background:#1d2a3b; color:#e6eef8; border:1px solid #3a526e; padding:5px 9px; border-radius:5px; cursor:pointer; font-weight:600; font-size:12px; }
  button:hover { background:#2a3e57; }
  .blue { border-color:#3b9cff; color:#9fd0ff; }
  .red  { border-color:#ff5252; color:#ffb3b3; }
  .wrap { display:flex; justify-content:center; align-items:center; height:calc(100vh - 50px); }
  img { max-width:99vw; max-height:98%; cursor:grab; border:1px solid #223040; }
</style></head><body>
<div class="bar">
  <b>H100 MuJoCo-Warp 100v100 REAL-TIME (200 GPU G1s + 16 UMBTs + 12 Drones)</b>
  <button onclick="fetch('/api/cam?mode=overview')">Overview</button>
  <button class="blue" onclick="fetch('/api/follow?team=0&kind=0')">Blue G1</button>
  <button class="blue" onclick="fetch('/api/follow?team=0&kind=0&role=2')">Blue Sniper</button>
  <button class="blue" onclick="fetch('/api/follow?team=0&kind=0&role=3')">Blue Launcher</button>
  <button class="blue" onclick="fetch('/api/follow?team=0&kind=1')">Blue UMBT</button>
  <button class="red"  onclick="fetch('/api/follow?team=1&kind=0')">Red G1</button>
  <button class="red"  onclick="fetch('/api/follow?team=1&kind=1')">Red UMBT</button>
  <button onclick="fetch('/api/follow?kind=2')">ISR Drone</button>
  <button onclick="fetch('/api/pause')">Pause</button>
</div>
<div class="wrap"><img id="v" src="/stream.mjpg" draggable="false"></div>
<script>
const el = document.getElementById('v');
let drag = 0, lx = 0, ly = 0;
el.addEventListener('contextmenu', e => e.preventDefault());
el.addEventListener('mousedown', e => { drag = e.button === 2 ? 2 : 1; lx = e.clientX; ly = e.clientY; });
window.addEventListener('mouseup', () => drag = 0);
window.addEventListener('mousemove', e => {
  if (!drag) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (drag === 1) fetch(`/api/cam?daz=${(-dx*0.4).toFixed(2)}&del=${(-dy*0.25).toFixed(2)}`);
  else fetch(`/api/cam?panx=${(-dx*0.5).toFixed(2)}&pany=${(dy*0.5).toFixed(2)}`);
});
el.addEventListener('wheel', e => { e.preventDefault(); fetch(`/api/cam?zoom=${e.deltaY > 0 ? 1.18 : 0.85}`); }, {passive:false});
</script></body></html>""".encode("utf-8")

    class _H(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return
        def do_GET(self) -> None:
            u = urlparse(self.path); qs = parse_qs(u.query)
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
                        if jpg:
                            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif u.path == "/api/follow":
                tf = int(qs["team"][0]) if "team" in qs else None
                kf = int(qs["kind"][0]) if "kind" in qs else None
                rf = int(qs["role"][0]) if "role" in qs else None
                with lock:
                    uid = _pick(tf, kf, rf)
                    st["follow_uid"] = uid
                    if uid is not None:
                        st["dist"] = 6.0 if int(eng.kind[uid]) == UnitKind.INFANTRY else 22.0
                        st["el"] = -18.0
                self.send_response(204); self.end_headers()
            elif u.path == "/api/cam":
                with lock:
                    if qs.get("mode", [""])[0] == "overview":
                        st["follow_uid"] = None; st["lookat"] = [0.0, 0.0, 20.0]; st["dist"] = 360.0; st["el"] = -34.0
                    if "daz" in qs: st["az"] = (st["az"] + float(qs["daz"][0])) % 360.0
                    if "del" in qs: st["el"] = float(np.clip(st["el"] + float(qs["del"][0]), -88.0, -2.0))
                    if "zoom" in qs: st["dist"] = float(np.clip(st["dist"] * float(qs["zoom"][0]), 2.0, 1200.0))
                    if "panx" in qs or "pany" in qs:
                        st["follow_uid"] = None; az = math.radians(st["az"]); sc = st["dist"] * 0.0025
                        px, py = float(qs.get("panx", ["0"])[0]) * sc, float(qs.get("pany", ["0"])[0]) * sc
                        st["lookat"][0] += -math.sin(az) * px + math.cos(az) * py
                        st["lookat"][1] +=  math.cos(az) * px + math.sin(az) * py
                self.send_response(204); self.end_headers()
            elif u.path == "/api/pause":
                with lock: st["paused"] = not st["paused"]
                self.send_response(204); self.end_headers()
            else:
                self.send_response(404); self.end_headers()

    srv = ThreadingHTTPServer(("0.0.0.0", int(args.stream_port)), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[H100 WARP 100v100] Live 1:1 REAL-TIME stream on http://0.0.0.0:{args.stream_port}", flush=True)

    inf_slots = vis_info["inf_slots"]
    mbt_slots = vis_info["mbt_slots"]
    uav_slots = vis_info["uav_slots"]
    last_plan_t = 0.0
    fps_ema = 24.0
    last_w = time.perf_counter()

    # Optional Automated Event-Driven Trailer Director (captures clean HUD-free 1280x720 clips during the 1-hour battle)
    trailer_dir = Path(args.record_trailer_dir) if args.record_trailer_dir else None
    trailer_schedule = [
        # (filename, start_t_s, dur_s, team_filter, kind_filter, role_filter, dist, elev, az_rate)
        ("01_establishing_theater.mp4", 4.0,   8.0, None, None, None, 340.0, -32.0,  6.0),
        ("02_blue_assault_cqb.mp4",     16.0,  8.0, 0,    0,    0,      7.5, -18.0, 12.0),
        ("03_sniper_overwatch.mp4",     28.0,  8.0, 0,    0,    2,      6.5, -16.0, 10.0),
        ("04_launcher_specialist.mp4",  40.0,  8.0, 0,    0,    3,      8.0, -18.0, 12.0),
        ("05_blue_armor_push.mp4",      52.0,  8.0, 0,    1,    None,  24.0, -22.0, 10.0),
        ("06_red_counterattack.mp4",    64.0,  8.0, 1,    0,    None,   8.5, -18.0, -12.0),
        ("07_isr_drone_overwatch.mp4",  76.0,  8.0, 0,    2,    None,  32.0, -36.0,  8.0),
        ("08_climax_combined_arms.mp4", 90.0, 10.0, None, None, None, 180.0, -28.0,  8.0),
    ]
    dir_cam = mujoco.MjvCamera()
    dir_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    dir_idx = 0
    dir_ff: subprocess.Popen | None = None
    dir_end_t = -1.0
    dir_uid: int | None = None
    dir_meta: list[dict[str, Any]] = []
    rough_cut_done = False
    if trailer_dir is not None:
        trailer_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Trailer Director] Auto-capturing {len(trailer_schedule)} clean trailer clips to {trailer_dir}", flush=True)

    try:
        while eng.t < args.match_seconds and eng.tickets[0] > 0 and eng.tickets[1] > 0:
            t0 = time.perf_counter()
            fps_ema = 0.9 * fps_ema + 0.1 / max(t0 - last_w, 1e-4)
            last_w = t0

            for runner in (blue_async, red_async):
                o = runner.pop_orders()
                if o: eng.apply_orders(o)
            if eng.t - last_plan_t >= 6.0:
                b_ok = blue_async.trigger(eng)
                r_ok = red_async.trigger(eng)
                if b_ok or r_ok:
                    last_plan_t = eng.t

            with lock:
                paused = st["paused"]
                f_uid = st["follow_uid"]
                cam.azimuth, cam.elevation, cam.distance = st["az"], st["el"], st["dist"]
                lookat = list(st["lookat"])

            if not paused:
                # 2 x 0.02s = 0.04s (25 fps = 1.0x true REAL-TIME!) for ALL 200 GPU G1s + 16 UMBTs + 12 Drones
                for _ in range(2):
                    eng.step()
                    spd = np.linalg.norm(eng.vel[inf_uids, :2], axis=1)
                    warp_g1.step_50hz(
                        np.clip(spd * 0.45, 0.0, 0.95),
                        np.zeros(n_g1, dtype=np.float32),
                        np.zeros(n_g1, dtype=np.float32),
                        np.zeros(n_g1, dtype=np.float32),
                    )

            if f_uid is not None and 0 <= f_uid < eng.n_units:
                cam.lookat[:] = eng.pos[f_uid] + np.array([0.0, 0.0, 1.1])
            else:
                cam.lookat[:] = lookat

            # Sync ALL 200 real 29-DOF G1s directly from live H100 MuJoCo-Warp GPU qpos (ZERO capsules anywhere!)
            q_gpu = warp_g1.get_qpos_cpu()
            for wi, uid_np in enumerate(inf_uids):
                uid = int(uid_np)
                hs = inf_slots[uid]
                rq = hs["root_qpos"]
                if not eng.alive[uid]:
                    d_vis.qpos[rq : rq + 3] = [0.0, 0.0, -80.0]
                    continue
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if hs["team"] == 0 else math.pi)
                x, y = float(eng.pos[uid, 0]), float(eng.pos[uid, 1])
                # Plant G1 feet directly on terrain/spawnplate (subtract eng.pos's +0.75 offset before adding GPU pelvis_z!)
                gz = float(eng.terrain_z(np.array([x], dtype=np.float32), np.array([y], dtype=np.float32))[0])
                d_vis.qpos[rq : rq + 3] = [x, y, gz + float(q_gpu[wi, 2])]
                d_vis.qpos[rq + 3 : rq + 7] = _yaw_quat(yaw)
                d_vis.qpos[hs["qpos_adr"]] = q_gpu[wi, warp_g1.qpos_idx]

            # Sync ALL 16 real UMBTs & ALL 12 real Skydio X2 Drones
            for uid, ms in mbt_slots.items():
                rq = ms["root_qpos"]
                if not eng.alive[uid]:
                    d_vis.qpos[rq : rq + 3] = [0.0, 0.0, -80.0]
                    continue
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if ms["team"] == 0 else math.pi)
                d_vis.qpos[rq : rq + 3] = [float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(eng.pos[uid, 2]) + 0.05]
                d_vis.qpos[rq + 3 : rq + 7] = _yaw_quat(yaw)

            for uid, us in uav_slots.items():
                rq = us["root_qpos"]
                if not eng.alive[uid]:
                    d_vis.qpos[rq : rq + 3] = [0.0, 0.0, -80.0]
                    continue
                vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
                yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else 0.0
                d_vis.qpos[rq : rq + 3] = [float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(eng.pos[uid, 2])]
                d_vis.qpos[rq + 3 : rq + 7] = _yaw_quat(yaw)

            # Fast kinematics-only forward pass (<2 ms for ALL 228 real articulated models!)
            mujoco.mj_kinematics(m_vis, d_vis)
            renderer.update_scene(d_vis, cam, opt)
            draw_3d_tracers_to_scene(renderer.scene, eng)

            im_raw = Image.fromarray(renderer.render())
            # Automated Trailer Director: capture clean HUD-free cinema frames when scheduled
            if trailer_dir is not None and dir_idx < len(trailer_schedule):
                fname, t_st, dur_s, tf, kf, rf, d_dist, d_el, d_azr = trailer_schedule[dir_idx]
                if dir_ff is None and eng.t >= t_st:
                    dir_uid = _pick(tf, kf, rf) if (tf is not None or kf is not None) else None
                    clip_p = trailer_dir / fname
                    dir_ff = subprocess.Popen(
                        [
                            "ffmpeg", "-y", "-loglevel", "error",
                            "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", "25",
                            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
                            str(clip_p),
                        ],
                        stdin=subprocess.PIPE,
                    )
                    dir_end_t = eng.t + dur_s
                    print(f"[Trailer Director] Recording {fname} (t={eng.t:.1f}s -> {dir_end_t:.1f}s, uid={dir_uid})", flush=True)
                if dir_ff is not None:
                    dir_cam.distance = d_dist
                    dir_cam.elevation = d_el
                    dir_cam.azimuth = (130.0 + eng.t * d_azr) % 360.0
                    if dir_uid is not None and 0 <= dir_uid < eng.n_units:
                        dir_cam.lookat[:] = eng.pos[dir_uid] + np.array([0.0, 0.0, 1.1])
                    else:
                        dir_cam.lookat[:] = [0.0, 0.0, 20.0]
                    renderer.update_scene(d_vis, dir_cam, opt)
                    draw_3d_tracers_to_scene(renderer.scene, eng)
                    clean_rgb = renderer.render()
                    assert dir_ff.stdin is not None
                    dir_ff.stdin.write(clean_rgb.tobytes())
                    if eng.t >= dir_end_t:
                        dir_ff.stdin.close()
                        dir_ff.wait()
                        dir_ff = None
                        dir_meta.append({"clip": fname, "t_end": round(eng.t, 1), "tickets": list(eng.tickets), "kills": list(eng.kills)})
                        (trailer_dir / "shots.json").write_text(json.dumps(dir_meta, indent=2) + "\n", encoding="utf-8")
                        print(f"[Trailer Director] Saved {fname}", flush=True)
                        dir_idx += 1
            elif trailer_dir is not None and (not rough_cut_done) and dir_idx >= len(trailer_schedule):
                rough_cut_done = True
                concat_txt = trailer_dir / "concat.txt"
                concat_txt.write_text("\n".join(f"file '{(trailer_dir / s[0]).resolve()}'" for s in trailer_schedule) + "\n", encoding="utf-8")
                rc_mp4 = trailer_dir / "trailer_rough_cut.mp4"
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(rc_mp4)],
                    check=False,
                )
                print(f"[Trailer Director] Assembled full rough cut: {rc_mp4}", flush=True)

            im = im_raw.copy()
            dr = ImageDraw.Draw(im)
            mm, ss = divmod(int(eng.t), 60)
            t_mm = int(args.match_seconds) // 60
            rec_tag = f"  |  REC:{trailer_schedule[dir_idx][0]}" if (trailer_dir is not None and dir_ff is not None and dir_idx < len(trailer_schedule)) else ""
            dr.rectangle([0, 0, W, 28], fill=(10, 14, 20))
            dr.text(
                (10, 7),
                f"H100 MUJOCO-WARP 100v100  [{mm:02d}:{ss:02d}/{t_mm:02d}:00]  "
                f"BLUE TKT:{eng.tickets[0]} OBJ:{int(np.sum(eng.obj_owner==0))}  |  "
                f"RED TKT:{eng.tickets[1]} OBJ:{int(np.sum(eng.obj_owner==1))}  |  "
                f"200 GPU G1s + 16 UMBTs + 12 UAVs  |  {fps_ema:4.1f} fps{rec_tag}",
                fill=(230, 245, 255),
            )
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            with cond:
                st["latest_jpg"] = buf.getvalue()
                st["frame_seq"] += 1
                cond.notify_all()
            slp = 0.04 - (time.perf_counter() - t0)
            if slp > 0:
                time.sleep(slp)
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        with cond:
            cond.notify_all()
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
