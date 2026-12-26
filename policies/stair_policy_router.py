#!/usr/bin/env python3
"""Modular Policy Router blending GEAR-SONIC with a pretrained/trained G1 stair or unified policy.

Hooks cleanly into `sim_env.compute_body_torques()` inside `run_paintball_sim.py`
without modifying anything inside `thirdparty/GR00T-WholeBodyControl`:
  - `active_policy == "SONIC"` (`alpha = 0`): passes 100% of GEAR-SONIC's torques through.
  - `active_policy == "STAIR"` (`alpha -> 1` over `blend_duration_s`): runs the loaded
    `.onnx` (ONNX Runtime) or `.pt` (TorchScript) RL policy at 50 Hz using proprioception
    + live Head RGB-D / raycast `height_scan` + live tactical stance height & aim commands,
    while driving G1's upper body with crisp C-clamp M4A1 rifle aiming & recoil!
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import random
import threading
import time
from typing import Any

import mujoco
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAIR_CONFIG_YAML = REPO_ROOT / "sim" / "configs" / "stair_policy_config.yaml"

# MuJoCo 29-DOF body joint names (exact order in g1_29dof_with_hand.xml / Unitree SDK2)
BODY_29_MUJOCO_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

# IsaacLab interleaved order -> MuJoCo index for 12 leg DOFs and 29 full-body DOFs
LEG_12_ISAACLAB_IN_MUJOCO = np.array([0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11], dtype=np.int32)
BODY_29_ISAACLAB_IN_MUJOCO = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
    dtype=np.int32,
)

# IsaacLab G1_MINIMAL_CFG 37-DOF spec (used by Isaac-Velocity-Rough-G1 checkpoints):
ISAACLAB_G1_37_SPEC: tuple[tuple[int, float], ...] = (
    (0, -0.20), (6, -0.20), (12, 0.00),
    (1, 0.00), (7, 0.00), (15, 0.35), (22, 0.35),
    (2, 0.00), (8, 0.00), (16, 0.16), (23, -0.16),
    (3, 0.42), (9, 0.42), (17, 0.00), (24, 0.00),
    (4, -0.23), (10, -0.23), (18, 0.87), (25, 0.87),
    (5, 0.00), (11, 0.00), (19, 0.00), (26, 0.00),
    (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00), (-1, 0.00),
    (-1, 0.00), (-1, 0.00), (-1, 1.00), (-1, 0.00), (-1, 0.00), (-1, -1.00),
    (-1, 0.52), (-1, -0.52),
)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_stair_policy_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = DEFAULT_STAIR_CONFIG_YAML if path is None else Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Stair policy config not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


class LoadedRLPolicy:
    """Thin inference wrapper supporting both `.onnx` (ONNX Runtime) and `.pt` (TorchScript)."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.path = checkpoint_path
        self.backend: str = "none"
        self._ort_session = None
        self._ort_input_name: str | None = None
        self._torch_model = None
        self.expected_obs_dim: int | None = None
        self.expected_act_dim: int | None = None
        self.meta: dict[str, str] = {}

        suffix = checkpoint_path.suffix.lower()
        if suffix == ".onnx":
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(checkpoint_path), providers=["CPUExecutionProvider"]
            )
            inp = self._ort_session.get_inputs()[0]
            out = self._ort_session.get_outputs()[0]
            self._ort_input_name = inp.name
            if len(inp.shape) >= 2 and isinstance(inp.shape[-1], int):
                self.expected_obs_dim = int(inp.shape[-1])
            if len(out.shape) >= 2 and isinstance(out.shape[-1], int):
                self.expected_act_dim = int(out.shape[-1])
            self.meta = dict(self._ort_session.get_modelmeta().custom_metadata_map)
            self.backend = "onnxruntime"
        elif suffix in (".pt", ".pth"):
            import torch

            self._torch_model = torch.jit.load(str(checkpoint_path), map_location="cpu")
            self._torch_model.eval()
            self.backend = "torchscript"
        else:
            raise ValueError(f"Unsupported stair policy checkpoint format '{suffix}' (expected .onnx or .pt)")

    def infer(self, obs: np.ndarray) -> np.ndarray:
        obs_2d = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        if self.backend == "onnxruntime":
            assert self._ort_session is not None and self._ort_input_name is not None
            out = self._ort_session.run(None, {self._ort_input_name: obs_2d})[0]
            return np.asarray(out, dtype=np.float64).reshape(-1)
        if self.backend == "torchscript":
            import torch

            with torch.no_grad():
                t_out = self._torch_model(torch.from_numpy(obs_2d))
            return t_out.cpu().numpy().astype(np.float64).reshape(-1)
        raise RuntimeError("No stair policy backend loaded.")


class StairPolicyRouter:
    """Routes between GEAR-SONIC and a drop-in G1 stair-climbing or unified RL policy."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        *,
        config_path: Path | None = None,
        rifle_pose_path: Path | None = None,
    ) -> None:
        self.mj_model = mj_model
        self.cfg = load_stair_policy_config(config_path)
        self.router_cfg = self.cfg.get("router", {})
        self.pol_cfg = self.cfg.get("policy", {})

        self.checkpoint_path = _resolve_path(
            self.cfg.get("checkpoint_path", "policies/checkpoints/g1_rough_isaaclab/policy.onnx")
        )
        self.policy: LoadedRLPolicy | None = None
        self.hurdle_policy: LoadedRLPolicy | None = None
        self.load_error: str | None = None
        if self.checkpoint_path.exists():
            try:
                self.policy = LoadedRLPolicy(self.checkpoint_path)
                print(
                    f"[StairRouter] Loaded {self.policy.backend} policy: {self.checkpoint_path.parent.name}/{self.checkpoint_path.name} "
                    f"(obs_dim={self.policy.expected_obs_dim}, act_dim={self.policy.expected_act_dim})",
                    flush=True,
                )
            except Exception as exc:
                self.load_error = str(exc)
                print(f"[StairRouter] WARNING: failed to load {self.checkpoint_path}: {exc}", flush=True)
        else:
            print(
                f"[StairRouter] Head RGB-D perception ready; no checkpoint at "
                f"{self.checkpoint_path.relative_to(REPO_ROOT)} (run `just fetch-stair-policy` or `just train-paintball`)",
                flush=True,
            )

        # Optional strafe COMBAT variant (same obs / act / config as the main COMBAT policy, e.g. unified v7c): the
        # executive swaps it in on strafe legs only (`use_strafe_combat`), the main COMBAT policy runs everywhere else.
        self._base_policy = self.policy
        # Implicit PD (default): the -kd*dq term is left out of the Python torques and written into the model's joint
        # damping (base + blended kd) by `blend_torques`, so MuJoCo integrates it implicitly, like the position
        # actuators the policies trained with. The explicit form (kd from the previous step's velocity) wobbles on
        # light joints at 200 Hz once the passive damping/friction is the training model's.
        self.implicit_damping = True
        self.last_kd_29 = np.zeros(29, dtype=np.float64)
        self._base_damping_29: np.ndarray | None = None  # captured on the first blend_torques call
        self.strafe_policy: LoadedRLPolicy | None = None
        self.strafe_combat_active = False
        sp_path = self.cfg.get("strafe_checkpoint_path", None)
        if sp_path and self.policy is not None:
            try:
                sp = LoadedRLPolicy(_resolve_path(sp_path))
                if (sp.expected_obs_dim, sp.expected_act_dim) == (self.policy.expected_obs_dim, self.policy.expected_act_dim):
                    self.strafe_policy = sp
                    print(f"[StairRouter] Loaded strafe COMBAT variant: {_resolve_path(sp_path).parent.name}", flush=True)
                else:
                    print(f"[StairRouter] WARNING: strafe policy dims {sp.expected_obs_dim}/{sp.expected_act_dim} != COMBAT "
                          f"{self.policy.expected_obs_dim}/{self.policy.expected_act_dim}; ignored", flush=True)
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load strafe policy {sp_path}: {exc}", flush=True)

        # Optional stair specialist with the COMBAT interface (e.g. StairSoldier v0): swapped in on stair legs only
        # (`use_stair_skill`); takes precedence over the strafe variant.
        self.stair_policy: LoadedRLPolicy | None = None
        self.stair_skill_active = False
        st_path = self.cfg.get("stair_checkpoint_path", None)
        if st_path and self.policy is not None:
            try:
                sp = LoadedRLPolicy(_resolve_path(st_path))
                if (sp.expected_obs_dim, sp.expected_act_dim) == (self.policy.expected_obs_dim, self.policy.expected_act_dim):
                    self.stair_policy = sp
                    print(f"[StairRouter] Loaded stair COMBAT specialist: {_resolve_path(st_path).parent.name}", flush=True)
                else:
                    print(f"[StairRouter] WARNING: stair policy dims {sp.expected_obs_dim}/{sp.expected_act_dim} != COMBAT "
                          f"{self.policy.expected_obs_dim}/{self.policy.expected_act_dim}; ignored", flush=True)
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load stair policy {st_path}: {exc}", flush=True)

        # Optional specialist pure-RL hurdling policy (12-DOF legacy fallback)
        self.athletic_policy: LoadedRLPolicy | None = None
        self._athletic_scale_29 = np.array([0.25] * 15 + [0.35] * 4 + [0.15] * 3 + [0.35] * 4 + [0.15] * 3, dtype=np.float64)
        self._athletic_kps_29 = np.array(
            [100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 80, 60, 60,
             40, 40, 40, 40, 20, 20, 20, 40, 40, 40, 40, 20, 20, 20],
            dtype=np.float64,
        )
        self._athletic_kds_29 = np.array(
            [3.5, 4.5, 3.5, 4.5, 2.0, 2.0, 3.5, 4.5, 3.5, 4.5, 2.0, 2.0, 4.0, 3.5, 3.5,
             2.5, 2.5, 2.5, 2.5, 1.2, 1.2, 1.2, 2.5, 2.5, 2.5, 2.5, 1.2, 1.2, 1.2],
            dtype=np.float64,
        )
        self._athletic_default_29: np.ndarray | None = None
        self._athletic_last_action = np.zeros(29, dtype=np.float64)
        # Executive-set perception override: in GENERAL, height-scan cells rising more than this above the floor are
        # shown as floor (a door / wall right ahead froze athletic v9-v11 under a back-up command). None = off.
        self.scan_wall_cap_m: float | None = None

        athletic_ckpt = _resolve_path(
            self.cfg.get("athletic_checkpoint_path", "policies/checkpoints/gndm_athletic/policy.onnx")
        )
        if athletic_ckpt.exists():
            try:
                ap = LoadedRLPolicy(athletic_ckpt)
                if ap.expected_act_dim == 29:
                    self.athletic_policy = ap
                    self._parse_athletic_metadata(ap.meta)
                    print(
                        f"[StairRouter] Loaded 29-DOF General/Athletic policy: {athletic_ckpt.parent.name}/{athletic_ckpt.name} "
                        f"(obs_dim={ap.expected_obs_dim}, act_dim={ap.expected_act_dim})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load athletic policy {athletic_ckpt}: {exc}", flush=True)

        # Optional learned two-palm crate push (29-DOF, obs = athletic 286 + 7-D crate state; same joint metadata).
        # Used while the rifle is slung and a crate target is set (`set_palm_push_crate`), instead of the scripted
        # arm-IK crate push of the off-hand manipulator.
        self.palm_push_policy: LoadedRLPolicy | None = None
        self._palm_crate_bid: int | None = None
        self._palm_active_prev = False
        pp_path = self.cfg.get("palm_push_checkpoint_path", None)
        if pp_path:
            try:
                pp = LoadedRLPolicy(_resolve_path(pp_path))
                if pp.expected_act_dim == 29:
                    self.palm_push_policy = pp
                    print(f"[StairRouter] Loaded 29-DOF PalmPush skill: {pp_path} (obs_dim={pp.expected_obs_dim})", flush=True)
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load palm push policy {pp_path}: {exc}", flush=True)

        hurdle_ckpt = _resolve_path(
            self.cfg.get("hurdle_checkpoint_path", "policies/checkpoints/gndm_hurdle/policy.onnx")
        )
        if hurdle_ckpt.exists():
            try:
                hp = LoadedRLPolicy(hurdle_ckpt)
                if self.policy is None or hp.expected_obs_dim == self.policy.expected_obs_dim:
                    self.hurdle_policy = hp
                    print(
                        f"[StairRouter] Loaded specialist RL hurdling policy: {hurdle_ckpt.parent.name}/{hurdle_ckpt.name} "
                        f"(obs_dim={hp.expected_obs_dim}, act_dim={hp.expected_act_dim})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load hurdling policy {hurdle_ckpt}: {exc}", flush=True)

        # General Soldier physical foot-KICK breaching skill (29-DOF RL, `GNDM-Soldier-Kick-G1-v0`).
        # Drives ONLY actuator PD targets; the door is breached purely through foot<->kickplate contact.
        self.kick_policy: LoadedRLPolicy | None = None
        self._kick_scale_29 = self._athletic_scale_29.copy()
        self._kick_kps_29 = self._athletic_kps_29.copy()
        self._kick_kds_29 = self._athletic_kds_29.copy()
        self._kick_default_29: np.ndarray | None = None
        kick_ckpt = _resolve_path(
            self.cfg.get("kick_checkpoint_path", "policies/checkpoints/gndm_soldier_kick/policy.onnx")
        )
        if kick_ckpt.exists():
            try:
                kp_pol = LoadedRLPolicy(kick_ckpt)
                if kp_pol.expected_act_dim == 29:
                    self.kick_policy = kp_pol
                    self._parse_kick_metadata(kp_pol.meta)
                    print(
                        f"[StairRouter] Loaded 29-DOF General Soldier KICK skill: {kick_ckpt.parent.name}/{kick_ckpt.name} "
                        f"(obs_dim={kp_pol.expected_obs_dim}, act_dim={kp_pol.expected_act_dim})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load kick skill {kick_ckpt}: {exc}", flush=True)
        # GET-UP skill (29-DOF, trained from random fallen poses: `GNDM-GetUp-G1-v0`). On a detected fall it owns
        # all 29 actuators (pure actuator PD torques; no external forces, no state writes) until the robot stands.
        self.getup_policy: LoadedRLPolicy | None = None
        self._getup_scale_29 = self._athletic_scale_29.copy()
        self._getup_kps_29 = self._athletic_kps_29.copy()
        self._getup_kds_29 = self._athletic_kds_29.copy()
        self._getup_default_29: np.ndarray | None = None
        getup_ckpt = _resolve_path(self.cfg.get("getup_checkpoint_path", "policies/checkpoints/gndm_getup/policy.onnx"))
        if getup_ckpt.exists():
            try:
                gp = LoadedRLPolicy(getup_ckpt)
                if gp.expected_act_dim == 29 and gp.expected_obs_dim == 99:
                    self.getup_policy = gp
                    sc, kp_, kd_, dp_ = self._skill_metadata(gp.meta)
                    self._getup_scale_29 = sc if sc is not None else self._getup_scale_29
                    self._getup_kps_29 = kp_ if kp_ is not None else self._getup_kps_29
                    self._getup_kds_29 = kd_ if kd_ is not None else self._getup_kds_29
                    self._getup_default_29 = dp_
                    print(f"[StairRouter] Loaded 29-DOF GET-UP skill: {getup_ckpt.parent.name}/{getup_ckpt.name}", flush=True)
            except Exception as exc:
                print(f"[StairRouter] WARNING: failed to load get-up skill {getup_ckpt}: {exc}", flush=True)
        self.auto_getup: bool = bool(self.router_cfg.get("auto_getup", True))
        self._fall_tilt_cos: float = math.cos(math.radians(float(self.router_cfg.get("getup_fall_tilt_deg", 55.0))))
        self._getup_mode: bool = False
        self._getup_t: float = 0.0
        self._getup_last_action = np.zeros(29, dtype=np.float64)
        self._getup_target_29: np.ndarray | None = None
        self._getup_last_infer_t: float = -1.0
        self._fallen_t: float = 0.0
        self._getup_ok_t: float = 0.0
        self.falls_detected: int = 0
        self.getups_completed: int = 0
        self._kick_mode: bool = False
        self._kick_t: float = 0.0
        self._kick_trigger_t: float = 0.4
        self._kick_duration_s: float = 1.0
        self._kick_post_s: float = 1.2
        self._kick_target_w = np.zeros(3, dtype=np.float64)
        self._kick_target_fixed = False
        # Trained strike-target band in the pelvis yaw frame (GNDM-Soldier-Kick-Robust-G1-v0: x 0.50-0.75 m)
        _rx = self.cfg.get("kick_reach_x_range", (0.50, 0.75))
        self._kick_reach_x = (float(_rx[0]), float(_rx[1]))
        self._kick_reach_y = (-0.26, -0.06)
        self._kick_floor_z: float = 0.0
        self._kick_last_action = np.zeros(29, dtype=np.float64)
        self._kick_target_29: np.ndarray | None = None
        self._kick_last_infer_t: float = -1.0
        self.kicks_completed: int = 0

        # Resolve MuJoCo qpos/qvel indices for G1's 29 body joints
        self._qpos_adr = np.array(
            [mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        self._qvel_adr = np.array(
            [mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in BODY_29_MUJOCO_NAMES],
            dtype=np.int32,
        )
        self._pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self._torso_id < 0:
            self._torso_id = self._pelvis_id

        # Physical M4A1 hand vs back-sling body/geom IDs for live COMBAT <-> GENERAL mode switching!
        self._rifle_hand_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
        self._rifle_slung_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle_slung")
        self._weld_eq_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_EQUALITY, "left_hand_handguard")
        self._rifle_col_hand: list[int] = []
        self._rifle_col_slung: list[int] = []
        self._rifle_hand_geoms: list[int] = []
        self._rifle_slung_geoms: list[int] = []
        for gid in range(mj_model.ngeom):
            gname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bid = int(mj_model.geom_bodyid[gid])
            if self._rifle_hand_bid >= 0 and bid == self._rifle_hand_bid:
                self._rifle_hand_geoms.append(gid)
            if (self._rifle_slung_bid >= 0 and bid == self._rifle_slung_bid) or gname.startswith("slung_"):
                self._rifle_slung_geoms.append(gid)
            # collision proxies (sim/rifle_collision.py): switched with the sling state, never made visible
            if gname.startswith("slung_rifle_col_"):
                self._rifle_col_slung.append(gid)
            elif gname.startswith("rifle_col_"):
                self._rifle_col_hand.append(gid)
        m_hand = float(mj_model.body_mass[self._rifle_hand_bid]) if self._rifle_hand_bid >= 0 else 0.0
        m_slung = float(mj_model.body_mass[self._rifle_slung_bid]) if self._rifle_slung_bid >= 0 else 0.0
        self._rifle_real_mass: float = max(m_hand, m_slung, 1.5)
        self._rifle_real_inertia: np.ndarray = (
            (mj_model.body_inertia[self._rifle_hand_bid] if m_hand >= m_slung else mj_model.body_inertia[self._rifle_slung_bid]).copy()
            if (self._rifle_hand_bid >= 0 and self._rifle_slung_bid >= 0)
            else np.array([0.006, 0.0525, 0.0525], dtype=np.float64)
        )
        self._const_tmp_data = mujoco.MjData(mj_model)

        # Collect all body IDs belonging to G1 + rifle (+ pushable movable crates so parkour pushes rather than vaults them)
        self._robot_bodies: set[int] = set()
        for b in range(mj_model.nbody):
            bname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bname.startswith("movable_crate"):
                self._robot_bodies.add(b)
                continue
            cur = b
            while cur > 0:
                if cur == self._pelvis_id:
                    self._robot_bodies.add(b)
                    break
                cur = int(mj_model.body_parentid[cur])

        # Load upper-body C-clamp rifle targets (17 DOFs in MuJoCo order: indices 12..28)
        self.upper_target_17 = np.zeros(17, dtype=np.float64)
        if rifle_pose_path is not None and rifle_pose_path.exists():
            pose_yaml = yaml.safe_load(rifle_pose_path.read_text(encoding="utf-8")) or {}
            angles = pose_yaml.get("joint_angles", {})
            for i, jname in enumerate(BODY_29_MUJOCO_NAMES[12:]):
                self.upper_target_17[i] = float(angles.get(jname, 0.0))

        self.action_dof = int(self.pol_cfg.get("action_dof", 37))
        self.obs_dof = int(self.pol_cfg.get("obs_dof", self.action_dof))
        self.joint_order = str(self.pol_cfg.get("joint_order", "isaaclab_g1_37")).lower()
        self.control_dt = float(self.pol_cfg.get("control_dt", 0.02))

        raw_scale = self.pol_cfg.get("action_scale", 0.5)
        if isinstance(raw_scale, (list, tuple)):
            self.action_scale: float | np.ndarray = np.asarray(raw_scale, dtype=np.float64)
        else:
            self.action_scale = float(raw_scale)

        self.obs_terms = list(
            self.pol_cfg.get(
                "obs_terms",
                ["base_lin_vel", "ang_vel", "projected_gravity", "commands", "dof_pos", "dof_vel", "actions", "height_scan"],
            )
        )
        self.obs_scales = dict(self.pol_cfg.get("obs_scales", {}))
        self.history_len = max(1, int(self.pol_cfg.get("history_length", 1)))
        self.history_layout = str(self.pol_cfg.get("history_layout", "frame_major")).lower()
        self.height_scan_source = str(self.pol_cfg.get("height_scan_source", "rgbd_fused")).lower()
        self.height_scan_frame = str(self.pol_cfg.get("height_scan_frame", "torso_link")).lower()
        self.height_scan_offset = float(self.pol_cfg.get("height_scan_offset", 0.5))
        self.height_scan_clip = float(self.pol_cfg.get("height_scan_clip", 1.0))
        _hmin = self.pol_cfg.get("height_scan_min_dist", None)
        _hmax = self.pol_cfg.get("height_scan_max_dist", None)
        self.height_scan_min_dist: float | None = float(_hmin) if _hmin is not None else None
        self.height_scan_max_dist: float | None = float(_hmax) if _hmax is not None else None
        self.preserve_upper_body = bool(self.router_cfg.get("preserve_upper_body_rifle", True))
        self.allow_policy_waist_yaw = bool(self.router_cfg.get("allow_policy_waist_yaw", True))
        self.upper_gravity_comp = bool(self.router_cfg.get("upper_gravity_comp", False))

        default_legs = np.asarray(self.pol_cfg["default_leg_angles"], dtype=np.float64)
        if "default_upper_angles" in self.pol_cfg:
            self.default_upper_17 = np.asarray(self.pol_cfg["default_upper_angles"], dtype=np.float64)
        else:
            self.default_upper_17 = self.upper_target_17.copy()
        self.default_29 = np.concatenate([default_legs, self.default_upper_17])

        self.leg_kps = np.asarray(self.pol_cfg["leg_kps"], dtype=np.float64)
        self.leg_kds = np.asarray(self.pol_cfg["leg_kds"], dtype=np.float64)
        self.upper_kps = np.asarray(self.pol_cfg["upper_kps"], dtype=np.float64)
        self.upper_kds = np.asarray(self.pol_cfg["upper_kds"], dtype=np.float64)
        self._kps_29 = np.concatenate([self.leg_kps, self.upper_kps])
        self._kds_29 = np.concatenate([self.leg_kds, self.upper_kds])

        # Precompute 17x11 height_scan grid offsets ([-0.8..+0.8] x [-0.5..+0.5], ordering='xy')
        _ix = np.round(np.arange(-0.8, 0.8 + 1e-6, 0.1), 4)
        _iy = np.round(np.arange(-0.5, 0.5 + 1e-6, 0.1), 4)
        _gx, _gy = np.meshgrid(_ix, _iy, indexing="xy")
        self._ray_grid_xy = np.stack([_gx.reshape(-1), _gy.reshape(-1)], axis=-1).astype(np.float64)
        self._dir_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._ray_geomid = np.zeros(1, dtype=np.int32)
        _d = self._ray_grid_xy[:, None, :] - self._ray_grid_xy[None, :, :]
        self._scan_cell_dist = np.sum(_d * _d, axis=-1)  # (187, 187) squared distances, nearest-cell fill

        self._lock = threading.Lock()
        default_mode = str(
            self.router_cfg.get("default_route_mode", "AUTO" if self.router_cfg.get("auto_route", True) else "SONIC")
        ).upper()
        self.route_mode: str = default_mode if default_mode in ("AUTO", "STAIR", "SONIC") else "AUTO"
        self.active_policy: str = "STAIR" if (self.route_mode == "STAIR" and self.policy is not None) else "SONIC"
        self.blend_alpha: float = 1.0 if self.active_policy == "STAIR" else 0.0
        self._blend_rate = 1.0 / max(float(self.router_cfg.get("blend_duration_s", 0.30)), 0.05)

        self._stair_confirm_count = 0
        self._last_stair_seen_t = 0.0
        self._terrain_label = "FLAT"
        self._rgbd_sensor = None
        self._lidar_sensor = None
        self._offhand = None
        self._last_sensor_coverage: float = 0.0
        # Terrain scan source: "truth" = config `height_scan_source` with mj_ray filling unseen cells (historical
        # behaviour); "lidar" = onboard LiDAR map only, unseen cells filled from the map itself, never from mj_ray.
        self.terrain_perception: str = "truth"
        self._scan_ticks: int = 0
        self._scan_coverage_sum: float = 0.0
        self._scan_blind_ticks: int = 0
        self._rgbd_height_scan = np.zeros(187, dtype=np.float32)
        self._rgbd_height_valid = np.zeros(187, dtype=bool)
        self._cmd_target = np.zeros(3, dtype=np.float64)
        self._cmd_vel = np.zeros(3, dtype=np.float64)
        self._stand_h = float(self.router_cfg.get("stand_height_m", 0.74))
        self._stance_height_target: float = self._stand_h
        self._stance_height: float = self._stand_h
        self._aim_pitch_target: float = 0.0
        self._aim_pitch: float = 0.0
        self._aim_yaw_target: float = 0.0
        self._aim_yaw: float = 0.0
        self._recoil_pitch: float = 0.0
        self._recoil_yaw: float = 0.0
        self._last_recoil_t: float = -10.0
        self._lean_target: float = 0.0
        self._lean: float = 0.0
        self._jump_active: bool = False
        self._jump_prev_req: bool = False
        self._pending_jump_req: bool = False
        self._hurdle_mode_rem: float = 0.0
        # Dual-Mode Tactical State: COMBAT (M4A1 in hands, shooting/aiming) <-> GENERAL (M4A1 slung on back, 29-DOF parkour & 2-handed!)
        self.rifle_slung: bool = False
        self._desired_rifle_slung: bool = False
        self._manual_general_mode: bool = False
        self._sling_anim_rem: float = 0.0
        self._sling_anim_dur: float = 0.18
        self._sling_anim_swapped: bool = True
        self._auto_sling_parkour_rem: float = 0.0
        self._draw_relock_rem: float = 0.0
        self._pending_hand_mass: bool = False
        self._mj_data_ref: mujoco.MjData | None = None
        self._pending_hand_mass_t: float = 0.0
        self._raw_move_x: float = 0.0
        self._jump_runup_rem: float = 0.0
        self._jump_vault_rem: float = 0.0
        self._jump_follow_rem: float = 0.0
        self._hurdle_at_takeoff: bool = False
        self._sprinting: bool = False
        self._sprint_tuck: float = 0.0
        self._base_waist_yaw: float | None = None
        self.stabilize_rifle_gyro: bool = bool(self.router_cfg.get("stabilize_rifle_gyro", True))
        self.fcs_upper_delta_17: np.ndarray | None = None  # optional 200/500 Hz cascaded FCS micro-gimbal delta
        self._rifle_hold_enabled: bool = True
        self._last_action = np.zeros(self.action_dof, dtype=np.float64)
        self._target_29 = np.concatenate([default_legs, self.upper_target_17])
        self._obs_history: deque[list[np.ndarray]] = deque(maxlen=self.history_len)
        self._sim_time = 0.0
        self._last_infer_time = -1.0

    def _parse_athletic_metadata(self, meta: dict[str, str]) -> None:
        """Read exact 29-DOF action_scale, PD gains, and default_joint_pos directly from ONNX metadata."""
        def _csv(key: str) -> np.ndarray | None:
            raw = meta.get(key)
            if not raw:
                return None
            vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
            return np.asarray(vals, dtype=np.float64) if vals else None

        sc = _csv("action_scale")
        if sc is not None:
            self._athletic_scale_29 = sc if sc.shape[0] == 29 else np.full(29, float(sc[0]), dtype=np.float64)
        kp = _csv("joint_stiffness")
        if kp is not None and kp.shape[0] == 29:
            self._athletic_kps_29 = kp
        kd = _csv("joint_damping")
        if kd is not None and kd.shape[0] == 29:
            self._athletic_kds_29 = kd
        dp = _csv("default_joint_pos")
        if dp is not None and dp.shape[0] == 29:
            self._athletic_default_29 = dp

    @staticmethod
    def _skill_metadata(meta: dict[str, str]):
        """(action_scale, kp, kd, default_pos) 29-vectors from an mjlab ONNX `custom_metadata_map` (None if absent)."""
        def _csv(key: str) -> np.ndarray | None:
            raw = meta.get(key)
            if not raw:
                return None
            vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
            return np.asarray(vals, dtype=np.float64) if vals else None

        sc = _csv("action_scale")
        if sc is not None and sc.shape[0] != 29:
            sc = np.full(29, float(sc[0]), dtype=np.float64)
        kp, kd, dp = _csv("joint_stiffness"), _csv("joint_damping"), _csv("default_joint_pos")
        return (sc, kp if kp is not None and kp.shape[0] == 29 else None,
                kd if kd is not None and kd.shape[0] == 29 else None, dp if dp is not None and dp.shape[0] == 29 else None)

    @property
    def is_getup_mode(self) -> bool:
        """True while the 29-DOF GET-UP skill owns all actuators (robot fell; standing itself back up)."""
        return self._getup_mode

    def _floor_below(self, mj_data: mujoco.MjData, p: np.ndarray) -> float:
        """Height of the first non-robot surface below world point `p` (robot geoms skipped)."""
        pnt = np.array([p[0], p[1], p[2]], dtype=np.float64)
        for _ in range(8):
            dist = mujoco.mj_ray(self.mj_model, mj_data, pnt, self._dir_down, None, 1, -1, self._ray_geomid)
            if dist < 0.0 or self._ray_geomid[0] < 0:
                return float(p[2]) - 0.74
            z_hit = float(pnt[2]) - dist
            if int(self.mj_model.geom_bodyid[int(self._ray_geomid[0])]) not in self._robot_bodies:
                return z_hit
            pnt[2] = z_hit - 0.02
        return float(p[2]) - 0.74

    def _enter_getup_locked(self, mj_data: mujoco.MjData) -> None:
        self._getup_mode = True
        self._getup_t = 0.0
        self._getup_ok_t = 0.0
        self._getup_last_action[:] = 0.0
        self._getup_target_29 = None
        self._getup_last_infer_t = -1.0
        self.falls_detected += 1
        if self._kick_mode:
            self._kick_mode = False
        # free both hands: the rifle goes onto the back sling at once (the get-up skill was trained hands-free)
        self._sling_anim_rem = 0.0
        self._desired_rifle_slung = True
        if not self.rifle_slung or (self._weld_eq_id >= 0 and mj_data.eq_active[self._weld_eq_id]):
            self._apply_rifle_sling_state(mj_data, True)
        self._draw_relock_rem = 0.0
        if self._offhand is not None:
            self._offhand.mode = "GRIPPED"
            self._offhand._dual_arm_active = False
        self._cmd_vel[:] = 0.0
        self._cmd_target[:] = 0.0
        print(f"[StairRouter] FALL detected (#{self.falls_detected}) -> 29-DOF GET-UP skill", flush=True)

    def _getup_torques_locked(self, mj_data: mujoco.MjData, sim_dt: float) -> np.ndarray:
        self._getup_t += sim_dt
        q = mj_data.qpos[self._qpos_adr]
        dq = mj_data.qvel[self._qvel_adr]
        def_g = self._getup_default_29 if self._getup_default_29 is not None else self.default_29
        if (self._getup_t - self._getup_last_infer_t) >= self.control_dt - 1e-6 or self._getup_target_29 is None:
            self._getup_last_infer_t = self._getup_t
            R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
            obs = np.concatenate([
                R.T @ mj_data.qvel[0:3], mj_data.qvel[3:6], R.T @ np.array([0.0, 0.0, -1.0]),
                q - def_g, dq, self._getup_last_action, np.zeros(3),
            ]).astype(np.float32)
            act = np.clip(self.getup_policy.infer(np.clip(obs, -100.0, 100.0)), -100.0, 100.0)[:29]
            self._getup_last_action = act.astype(np.float64)
            self._getup_target_29 = def_g + act * self._getup_scale_29
            # standing again? upright, pelvis at standing height above the local floor, nearly still
            pel = mj_data.xpos[self._pelvis_id]
            h = float(pel[2]) - self._floor_below(mj_data, pel)
            still = float(np.linalg.norm(mj_data.qvel[0:3])) < 0.35 and float(np.linalg.norm(mj_data.qvel[3:6])) < 0.8
            if R[2, 2] > 0.93 and h > 0.64 and still and self._getup_t > 1.0:
                self._getup_ok_t += self.control_dt
            else:
                self._getup_ok_t = 0.0
            if self._getup_ok_t >= float(self.router_cfg.get("getup_stand_hold_s", 0.6)):
                self._getup_mode = False
                self._fallen_t = 0.0
                self.getups_completed += 1
                self._athletic_last_action[:] = 0.0
                self._last_action[:] = 0.0
                print(f"[StairRouter] GET-UP complete after {self._getup_t:.2f}s -> GENERAL (rifle slung)", flush=True)
        self._target_29 = self._getup_target_29.copy()
        return self._pd(self._getup_kps_29, self._getup_target_29, q, self._getup_kds_29, dq)

    def _parse_kick_metadata(self, meta: dict[str, str]) -> None:
        """Read the KICK skill's exact 29-DOF action_scale, PD gains and default pose from ONNX metadata."""
        def _csv(key: str) -> np.ndarray | None:
            raw = meta.get(key)
            if not raw:
                return None
            vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
            return np.asarray(vals, dtype=np.float64) if vals else None

        sc = _csv("action_scale")
        if sc is not None:
            self._kick_scale_29 = sc if sc.shape[0] == 29 else np.full(29, float(sc[0]), dtype=np.float64)
        kp = _csv("joint_stiffness")
        if kp is not None and kp.shape[0] == 29:
            self._kick_kps_29 = kp
        kd = _csv("joint_damping")
        if kd is not None and kd.shape[0] == 29:
            self._kick_kds_29 = kd
        dp = _csv("default_joint_pos")
        if dp is not None and dp.shape[0] == 29:
            self._kick_default_29 = dp

    # ------------------------------------------------------------------
    # Physical KICK skill API (General Soldier breaching)
    # ------------------------------------------------------------------
    @property
    def has_kick_skill(self) -> bool:
        return self.kick_policy is not None

    @property
    def is_kick_mode(self) -> bool:
        """True while the 29-DOF physical foot-kick breaching skill owns all 29 actuators."""
        return self._kick_mode

    @property
    def active_skill(self) -> str:
        """Current high-level skill: KICK | GENERAL (rifle slung, athletic) | COMBAT (rifle in hands)."""
        if self._kick_mode:
            return "KICK"
        return "GENERAL" if self.rifle_slung else "COMBAT"

    @property
    def kick_phase(self) -> float:
        return float(np.clip((self._kick_t - self._kick_trigger_t) / max(self._kick_duration_s, 1e-3), 0.0, 1.0))

    def set_kick_target(self, target_w: np.ndarray, floor_z: float | None = None) -> None:
        """Update the world-frame strike point (e.g. door kickplate) used by the KICK skill observation."""
        with self._lock:
            self._kick_target_w = np.asarray(target_w, dtype=np.float64).copy()
            if floor_z is not None:
                self._kick_floor_z = float(floor_z)

    def start_kick(
        self,
        target_w: np.ndarray,
        *,
        floor_z: float = 0.0,
        pre_s: float = 0.35,
        duration_s: float = 1.0,
        post_s: float = 1.2,
    ) -> bool:
        """Begin a physical right-foot breaching kick toward `target_w` (requires GENERAL mode / slung rifle)."""
        with self._lock:
            if self.kick_policy is None or self._kick_mode:
                return False
            if not self.rifle_slung or self._sling_anim_rem > 0.0:
                return False
            self._kick_mode = True
            self._kick_t = 0.0
            self._kick_trigger_t = float(pre_s)
            self._kick_duration_s = float(duration_s)
            self._kick_post_s = float(post_s)
            self._kick_target_w = np.asarray(target_w, dtype=np.float64).copy()
            self._kick_target_fixed = False
            self._kick_floor_z = float(floor_z)
            self._kick_last_action[:] = 0.0
            self._kick_target_29 = None
            self._kick_last_infer_t = -1.0
            self._cmd_target[:] = 0.0
            self._cmd_vel[:] = 0.0
            print("[StairRouter] KICK skill engaged (29-DOF physical foot breach)", flush=True)
            return True

    def abort_kick(self) -> None:
        with self._lock:
            self._end_kick_locked()

    def _end_kick_locked(self) -> None:
        if self._kick_mode:
            self._kick_mode = False
            self.kicks_completed += 1
            self._athletic_last_action[:] = 0.0
            self._last_action[:] = 0.0
            print("[StairRouter] KICK skill complete -> GENERAL", flush=True)

    def _build_kick_observation(self, mj_data: mujoco.MjData) -> np.ndarray:
        """104-D KICK observation: proprio(99, athletic layout without height scan) + kick command(5)."""
        q_29 = mj_data.qpos[self._qpos_adr]
        dq_29 = mj_data.qvel[self._qvel_adr]
        def_29 = self._kick_default_29 if self._kick_default_29 is not None else self.default_29
        R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        lin_vel_body = R.T @ mj_data.qvel[0:3]
        ang_vel_body = mj_data.qvel[3:6]
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        ph = self.kick_phase
        active = 1.0 if (self._kick_trigger_t <= self._kick_t < self._kick_trigger_t + self._kick_duration_s) else 0.0
        p_pel = mj_data.xpos[self._pelvis_id]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        rel = self._kick_target_w[:2] - p_pel[:2]
        tx = cy * rel[0] + sy * rel[1]
        ty = -sy * rel[0] + cy * rel[1]
        if not self._kick_target_fixed:
            # Same contract as training (KickBreachCommand): until the trigger the target is a pelvis-frame
            # preview inside the trained reach band; at the trigger it is frozen in the world.
            tx = float(np.clip(tx, self._kick_reach_x[0], self._kick_reach_x[1]))
            ty = float(np.clip(ty, self._kick_reach_y[0], self._kick_reach_y[1]))
            if self._kick_t >= self._kick_trigger_t:
                self._kick_target_w[0] = p_pel[0] + cy * tx - sy * ty
                self._kick_target_w[1] = p_pel[1] + sy * tx + cy * ty
                self._kick_target_fixed = True
        tz = float(self._kick_target_w[2]) - self._kick_floor_z
        kick_cmd = np.array([active, ph, tx, ty, tz], dtype=np.float64)
        obs = np.concatenate([
            lin_vel_body,
            ang_vel_body,
            proj_grav,
            q_29 - def_29,
            dq_29,
            self._kick_last_action,
            np.zeros(3, dtype=np.float64),
            kick_cmd,
        ]).astype(np.float32)
        return np.clip(obs, -100.0, 100.0)

    @property
    def is_general_mode(self) -> bool:
        """True when GENERAL 29-DOF Robotics / Parkour mode (M4A1 slung on back) is the commanded mode.

        Reflects the mode switch immediately; the physical sling / draw animation may still be running
        (see `general_mode_ready` / `combat_mode_ready`).
        """
        return bool(self._desired_rifle_slung)

    @property
    def general_mode_ready(self) -> bool:
        """True once the rifle is physically slung and the sling animation has finished (GENERAL legs active)."""
        return bool(self.rifle_slung and self._desired_rifle_slung and self._sling_anim_rem <= 0.0)

    @property
    def combat_mode_ready(self) -> bool:
        """True once the rifle is physically back in hands and the draw animation has finished (COMBAT active)."""
        return bool((not self.rifle_slung) and (not self._desired_rifle_slung) and self._sling_anim_rem <= 0.0)

    @property
    def rifle_two_hand_ready(self) -> bool:
        """COMBAT ready AND the off-hand C-clamp weld engaged (palm seated on the handguard)."""
        if not self.combat_mode_ready:
            return False
        if self._weld_eq_id < 0 or self._mj_data_ref is None:
            return True
        return bool(int(self._mj_data_ref.eq_active[self._weld_eq_id]) == 1)

    def set_rifle_slung(self, slung: bool, *, manual: bool = True) -> bool:
        """Command smooth switch between COMBAT (M4A1 in hands) and GENERAL (M4A1 slung on back)."""
        with self._lock:
            want = bool(slung)
            if manual:
                self._manual_general_mode = want
                if not want:
                    self._auto_sling_parkour_rem = 0.0
            if want == self._desired_rifle_slung and self._sling_anim_rem <= 0.0:
                return self.rifle_slung
            self._desired_rifle_slung = want
            self._sling_anim_rem = self._sling_anim_dur
            self._sling_anim_swapped = False
            mode_str = "GENERAL (Rifle Slung -> 29-DOF Parkour & 2-Handed)" if want else "COMBAT (Drawing M4A1 -> Shooting/Aiming)"
            print(f"[StairRouter] Switching mode -> {mode_str}", flush=True)
            return want

    def toggle_rifle_slung(self) -> bool:
        """Toggle COMBAT <-> GENERAL mode (bound to 'H' / 'Tab' key)."""
        with self._lock:
            next_slung = not self._desired_rifle_slung
        return self.set_rifle_slung(next_slung, manual=True)

    def _apply_rifle_sling_state(self, mj_data: mujoco.MjData, slung: bool) -> None:
        """Atomically swap visual alpha, real 1.5 kg body mass, and handguard weld between hand & back mount."""
        self.rifle_slung = bool(slung)
        for gid in self._rifle_hand_geoms:
            if gid in self._rifle_col_hand:
                continue
            self.mj_model.geom_rgba[gid, 3] = 0.0 if slung else 1.0
        for gid in self._rifle_slung_geoms:
            if gid in self._rifle_col_slung:
                continue
            self.mj_model.geom_rgba[gid, 3] = 1.0 if slung else 0.0
        for gid in self._rifle_col_hand:
            self.mj_model.geom_contype[gid] = self.mj_model.geom_conaffinity[gid] = 0 if slung else 1
        for gid in self._rifle_col_slung:
            self.mj_model.geom_contype[gid] = self.mj_model.geom_conaffinity[gid] = 1 if slung else 0

        # Physically move the real 1.5 kg M4A1 mass between right_wrist_yaw_link and torso_link!
        # On a draw the weight stays on the back sling until the off-hand palm is seated on the handguard
        # and the C-clamp weld engages (see `_finish_pending_hand_mass`), so the one-handed rifle cannot
        # droop out of left-hand reach and get yanked back by the weld.
        self._pending_hand_mass = False
        self._pending_hand_mass_t = 0.0
        if (not slung) and self._weld_eq_id >= 0 and self._offhand is not None:
            self._pending_hand_mass = True
        elif self._rifle_hand_bid >= 0 and self._rifle_slung_bid >= 0:
            self._set_rifle_mass_on_hand(not slung)

        if self._weld_eq_id >= 0:
            if slung:
                mj_data.eq_active[self._weld_eq_id] = 0
                self._draw_relock_rem = 0.0
            else:
                # Delay C-clamp weld re-lock ~0.28s while left hand smoothly guides back to handguard
                mj_data.eq_active[self._weld_eq_id] = 0
                self._draw_relock_rem = 0.30

        # Reset action history cleanly across policy switch so there is zero torque discontinuity
        self._athletic_last_action[:] = 0.0
        self._last_action[:] = 0.0

    def _set_rifle_mass_on_hand(self, on_hand: bool) -> None:
        tiny_m = 0.005
        tiny_i = np.array([2.0e-5, 1.75e-4, 1.75e-4], dtype=np.float64)
        if self._rifle_hand_bid < 0 or self._rifle_slung_bid < 0:
            return
        if not on_hand:
            self.mj_model.body_mass[self._rifle_hand_bid] = tiny_m
            self.mj_model.body_inertia[self._rifle_hand_bid] = tiny_i
            self.mj_model.body_mass[self._rifle_slung_bid] = self._rifle_real_mass
            self.mj_model.body_inertia[self._rifle_slung_bid] = self._rifle_real_inertia
        else:
            self.mj_model.body_mass[self._rifle_hand_bid] = self._rifle_real_mass
            self.mj_model.body_inertia[self._rifle_hand_bid] = self._rifle_real_inertia
            self.mj_model.body_mass[self._rifle_slung_bid] = tiny_m
            self.mj_model.body_inertia[self._rifle_slung_bid] = tiny_i
        # Use scratch MjData so mj_setConst NEVER overwrites live mj_data.qpos/qvel!
        mujoco.mj_setConst(self.mj_model, self._const_tmp_data)

    def _finish_pending_hand_mass(self, mj_data: mujoco.MjData, sim_dt: float) -> None:
        """Move the rifle weight into the hands once both hands hold it (weld engaged), or after 2.5 s."""
        if not self._pending_hand_mass:
            return
        if self.rifle_slung or self._desired_rifle_slung:
            self._pending_hand_mass = False
            return
        self._pending_hand_mass_t += sim_dt
        if int(mj_data.eq_active[self._weld_eq_id]) == 1 or self._pending_hand_mass_t > 5.0:
            self._pending_hand_mass = False
            self._set_rifle_mass_on_hand(True)

    def _weld_seated_fallback(self, mj_data: mujoco.MjData) -> bool:
        """Palm-site/handguard-site proximity gate for the C-clamp weld (used when no offhand manipulator)."""
        s1 = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "left_palm_site")
        s2 = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "rifle_handguard_grasp_site")
        if s1 < 0 or s2 < 0:
            return True
        return float(np.linalg.norm(mj_data.site_xpos[s1] - mj_data.site_xpos[s2])) <= 0.025

    @property
    def has_checkpoint(self) -> bool:
        return self.policy is not None

    @property
    def is_unified_policy(self) -> bool:
        return "stance_height_cmd" in self.obs_terms

    def attach_rgbd_sensor(self, rgbd_sensor: Any) -> None:
        """Attach live HeadRGBDSensor so 50 Hz policy ticks sample its rolling map at zero latency."""
        with self._lock:
            self._rgbd_sensor = rgbd_sensor

    def attach_lidar_sensor(self, lidar_sensor: Any) -> None:
        """Attach live 360° Lidar3DSensor so 50 Hz policy ticks sample 360° terrain elevation."""
        with self._lock:
            self._lidar_sensor = lidar_sensor

    def attach_offhand_manipulator(self, offhand: Any) -> None:
        """Attach live OffhandManipulator for dynamic left-arm door/object manipulation."""
        with self._lock:
            self._offhand = offhand

    @property
    def last_sensor_coverage(self) -> float:
        """Fraction [0..1] of the 187 height_scan cells filled directly by live LiDAR/RGB-D."""
        return self._last_sensor_coverage

    def cycle_route_mode(self) -> str:
        """Cycle manual override: AUTO -> STAIR -> SONIC -> AUTO (bound to 'G' key)."""
        with self._lock:
            order = ("AUTO", "STAIR", "SONIC")
            self.route_mode = order[(order.index(self.route_mode) + 1) % len(order)]
            print(f"[StairRouter] Route mode -> {self.route_mode}", flush=True)
            return self.route_mode

    def trigger_recoil_kick(
        self,
        *,
        pitch_kick_rad: float = 0.052,
        max_pitch_rad: float = 0.24,
        yaw_jitter_rad: float = 0.016,
        max_yaw_rad: float = 0.06,
    ) -> None:
        """Inject kinematic muzzle-climb + yaw bounce when shooting while on stairs/unified mode."""
        with self._lock:
            self._last_recoil_t = self._sim_time
            self._recoil_pitch = max(-abs(max_pitch_rad), self._recoil_pitch - abs(pitch_kick_rad))
            self._recoil_yaw = float(
                np.clip(self._recoil_yaw + random.uniform(-yaw_jitter_rad, yaw_jitter_rad), -max_yaw_rad, max_yaw_rad)
            )

    def _compute_upper_target_17(
        self,
        mj_data: mujoco.MjData | None = None,
        base_waist_yaw: float | None = None,
    ) -> np.ndarray:
        """Build 17-DOF upper-body targets with aim, recoil, cover lean, sprint tuck & 2-axis IMU gyro stabilization."""
        if not self._rifle_hold_enabled:
            return self.default_upper_17.copy()

        target = self.upper_target_17.copy()
        total_pitch = self._aim_pitch + self._recoil_pitch
        pitch_bias = float(self.router_cfg.get("aim_pitch_level_bias_rad", 0.0))
        sh_ratio = float(self.router_cfg.get("aim_shoulder_ratio", 0.72))
        wp_ratio = float(self.router_cfg.get("aim_waist_pitch_ratio", 0.28))
        wp_max = float(self.router_cfg.get("max_waist_pitch_rad", 0.22))
        max_wyaw = float(self.router_cfg.get("max_aim_yaw_rad", 0.52))

        # 1. Active 2-axis IMU gyro barrel stabilization (cancels pelvis/torso pitch & roll bob on walk/sprint/stairs!)
        gyro_sh_pitch = 0.0
        gyro_w_roll = 0.0
        if self.stabilize_rifle_gyro and mj_data is not None:
            R_pel = mj_data.xmat[self._pelvis_id].reshape(3, 3)
            # Pelvis pitch (+ nose down) and roll (+ right tilt) in local frame
            pel_pitch = math.atan2(-float(R_pel[2, 0]), math.hypot(float(R_pel[2, 1]), float(R_pel[2, 2])))
            pel_roll = math.atan2(float(R_pel[2, 1]), float(R_pel[2, 2]))
            wx_body = float(mj_data.qvel[3])
            wy_body = float(mj_data.qvel[4])
            # Counter pelvis pitch bob in coordinated shoulders (+shoulder_pitch pitches barrel down; - pitches up)
            gyro_sh_pitch = float(np.clip(-0.55 * pel_pitch - 0.045 * wy_body, -0.20, 0.20))
            # Counter pelvis roll sway in waist_roll (when not intentionally leaning)
            gyro_w_roll = float(np.clip(-0.45 * pel_roll - 0.030 * wx_body, -0.14, 0.14))

        # 2. Dynamic sprint low-ready tuck (lowers yaw inertia while sprinting; snaps back when firing!)
        tuck = self._sprint_tuck
        tuck_sh = 0.14 * tuck
        tuck_el = 0.10 * tuck

        wy_base = float(target[0]) if base_waist_yaw is None else float(base_waist_yaw)
        target[0] = float(np.clip(wy_base + self._aim_yaw + self._recoil_yaw, -max_wyaw, max_wyaw))
        # Safe ergonomic cover lean: +lean = LEFT (+Y) -> -0.24 rad waist_roll; attenuated during sprint/crouch
        crouch_scale = float(np.clip((self._stance_height - 0.44) / 0.28, 0.55, 1.0))
        eff_lean = self._lean * (0.45 if self._sprinting else crouch_scale)
        target[1] = float(np.clip(-0.24 * eff_lean + gyro_w_roll * (1.0 - 0.6 * abs(eff_lean)), -0.28, 0.28))
        target[2] = float(np.clip(wp_ratio * total_pitch, -wp_max, wp_max))
        sh_delta = sh_ratio * total_pitch + pitch_bias + gyro_sh_pitch + tuck_sh
        # v2 tactical crouch: torso pitched forward via waist_pitch, shoulders keep the barrel level
        # (config `crouch_waist_pitch_rad`; absent/0.0 in v1 configs -> unchanged behaviour)
        cw_max = float(self.router_cfg.get("crouch_waist_pitch_rad", 0.0))
        if cw_max > 0.0 and self._stance_height > float(self.router_cfg.get("kneel_max_height_m", 0.45)):
            depth = float(np.clip((self._stand_h - self._stance_height) / max(self._stand_h - 0.57, 1e-3), 0.0, 1.0))
            target[2] += cw_max * depth
            sh_delta -= cw_max * depth
        target[3] = float(np.clip(self.upper_target_17[3] + sh_delta, -2.2, 0.7))   # left_shoulder_pitch
        target[10] = float(np.clip(self.upper_target_17[10] + sh_delta, -2.2, 0.7)) # right_shoulder_pitch
        if tuck_el > 1e-4:
            target[6] = float(np.clip(self.upper_target_17[6] + tuck_el, -0.5, 1.8))   # left_elbow
            target[13] = float(np.clip(self.upper_target_17[13] + tuck_el, -0.5, 1.8)) # right_elbow
        return target

    def update_perception(
        self,
        terrain_label: str,
        height_scan: np.ndarray | None,
        *,
        height_scan_valid: np.ndarray | None = None,
        move_x: float = 0.0,
        move_y: float = 0.0,
        turn: float = 0.0,
        sprint: bool = False,
        stance_height: float | None = None,
        aim_pitch: float = 0.0,
        aim_yaw: float = 0.0,
        rifle_hold: bool = True,
        lean: float = 0.0,
        jump: bool = False,
    ) -> None:
        """Called by gameplay_viewer at ~15-60 Hz with live head RGB-D perception + user commands."""
        now = time.monotonic()
        with self._lock:
            self._terrain_label = terrain_label
            if height_scan is not None:
                flat = np.asarray(height_scan, dtype=np.float32).reshape(-1)
                if flat.shape[0] == 187:
                    self._rgbd_height_scan = flat
                    if height_scan_valid is not None:
                        self._rgbd_height_valid = np.asarray(height_scan_valid, dtype=bool).reshape(-1)
                    else:
                        self._rgbd_height_valid = np.ones(187, dtype=bool)

            max_vx = float(
                self.pol_cfg.get("sprint_lin_vel_x", self.pol_cfg.get("max_lin_vel_x", 0.50))
                if (sprint and move_x > 0.0)
                else self.pol_cfg.get("max_lin_vel_x", 0.50)
            )
            # v2 crouch-run: Shift while crouched keeps the crouch and caps speed at `crouch_run_lin_vel_x`
            # (key absent in v1 configs -> unchanged behaviour)
            crouch_run_vx = self.pol_cfg.get("crouch_run_lin_vel_x", None)
            crouch_running = bool(
                crouch_run_vx is not None and sprint and move_x > 0.0 and stance_height is not None
                and float(stance_height) < float(self.router_cfg.get("crouch_max_height_m", 0.70))
            )
            if crouch_running:
                max_vx = float(crouch_run_vx)
            # v2: the 29-DOF GENERAL/athletic policy keeps its own (v1) command limits while the rifle is slung
            # (`general_cmd_limits` absent in v1 configs -> unchanged behaviour)
            gen_lim = self.pol_cfg.get("general_cmd_limits", None)
            max_vy = float(self.pol_cfg.get("max_lin_vel_y", 0.25))
            if gen_lim and (self.rifle_slung or self._desired_rifle_slung):
                crouch_running = False
                max_vx = float(gen_lim.get("sprint_lin_vel_x", 1.45)) if (sprint and move_x > 0.0) \
                    else float(self.pol_cfg.get("max_lin_vel_x", 0.50))
                max_vy = float(gen_lim.get("max_lin_vel_y", max_vy))
            self._raw_move_x = float(np.clip(move_x, -1.0, 1.0))
            self._cmd_target[0] = self._raw_move_x * max_vx
            self._cmd_target[1] = float(np.clip(move_y, -1.0, 1.0)) * max_vy
            self._cmd_target[2] = float(np.clip(turn, -1.0, 1.0)) * float(self.pol_cfg.get("max_ang_vel_z", 0.65))
            self._sprinting = bool(sprint and move_x > 0.2) and not crouch_running
            self._crouch_running = bool(crouch_running)

            if stance_height is not None:
                self._stance_height_target = float(np.clip(stance_height, 0.36, 0.78))

            max_p = float(self.router_cfg.get("max_aim_pitch_rad", 0.48))
            max_y = float(self.router_cfg.get("max_aim_yaw_rad", 0.52))
            self._aim_pitch_target = float(np.clip(aim_pitch, -max_p, max_p))
            self._aim_yaw_target = float(np.clip(aim_yaw, -max_y, max_y))
            self._rifle_hold_enabled = bool(rifle_hold)
            self._lean_target = float(np.clip(lean, -1.0, 1.0))

            # Queue rising-edge Space tap for 500 Hz physics tick (checks waist-high parkour vault first, else RL jump!)
            req_jump = bool(jump)
            if req_jump and (not self._jump_prev_req):
                self._pending_jump_req = True
            self._jump_prev_req = req_jump

            route_ramps = bool(self.router_cfg.get("route_on_ramps", True))
            is_stair_terrain = terrain_label in ("STAIRS_UP", "STAIRS_DOWN") or (
                route_ramps and terrain_label in ("RAMP_UP", "RAMP_DOWN")
            )
            if is_stair_terrain:
                self._stair_confirm_count += 1
                self._last_stair_seen_t = now
            else:
                self._stair_confirm_count = 0

            if self.policy is None:
                self.active_policy = "SONIC"
                return

            if self.route_mode == "SONIC":
                self.active_policy = "SONIC"
            elif self.route_mode == "STAIR":
                if self.active_policy != "STAIR":
                    self._obs_history.clear()
                    self._last_action[:] = 0.0
                self.active_policy = "STAIR"
            else:  # AUTO
                enter_n = int(self.router_cfg.get("enter_confirm_frames", 3))
                exit_hold = float(self.router_cfg.get("exit_flat_hold_s", 2.2))
                if self.active_policy == "SONIC" and self._stair_confirm_count >= enter_n:
                    self.active_policy = "STAIR"
                    self._obs_history.clear()
                    self._last_action[:] = 0.0
                    print(f"[StairRouter] Auto-switched SONIC -> STAIR ({terrain_label})", flush=True)
                elif self.active_policy == "STAIR" and (now - self._last_stair_seen_t) >= exit_hold:
                    self.active_policy = "SONIC"
                    print("[StairRouter] Auto-switched STAIR -> SONIC (FLAT terrain)", flush=True)

    def _compute_raycast_height_scan(self, mj_data: mujoco.MjData, mask: np.ndarray | None = None) -> np.ndarray:
        """Compute torso/pelvis-centered 17x11 height_scan via downward MuJoCo mj_ray."""
        frame_id = self._pelvis_id if self.height_scan_frame == "pelvis" else self._torso_id
        p_frame = mj_data.xpos[frame_id]
        R_pel = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(R_pel[1, 0]), float(R_pel[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        fz = float(p_frame[2])
        px = float(p_frame[0])
        py = float(p_frame[1])
        hscan = np.zeros(187, dtype=np.float32)
        clip_h = self.height_scan_clip
        hoff = self.height_scan_offset
        geomid = self._ray_geomid
        dir_down = self._dir_down
        robot_bodies = self._robot_bodies
        pnt = np.zeros(3, dtype=np.float64)

        for k in range(187):
            if mask is not None and not mask[k]:
                continue
            lx = float(self._ray_grid_xy[k, 0])
            ly = float(self._ray_grid_xy[k, 1])
            pnt[0] = px + cy * lx - sy * ly
            pnt[1] = py + sy * lx + cy * ly
            # Start ray below doorway lintels (~2.1 m) & ceilings while still above any climbable crate/stair/hurdle!
            z_cur = fz + 0.65
            hit_z = fz - 0.74
            for _ in range(8):
                pnt[2] = z_cur
                dist = mujoco.mj_ray(self.mj_model, mj_data, pnt, dir_down, None, 1, -1, geomid)
                if dist < 0.0 or geomid[0] < 0:
                    break
                z_hit = z_cur - dist
                if int(self.mj_model.geom_bodyid[int(geomid[0])]) not in robot_bodies:
                    # Full-height wall / closed door (>= 1.35 m above floor): ignore so parkour doesn't jump walls!
                    if dist > 0.04:
                        hit_z = z_hit
                    break
                z_cur = z_hit - 0.02
            hscan[k] = float(np.clip(fz - hit_z - hoff, -clip_h, clip_h))
        return hscan

    def _clamp_height_scan(self, scan: np.ndarray) -> np.ndarray:
        """Clamp terrain-relative height scan so vertical walls/handrails never inject OOD spikes."""
        # During GENERAL 29-DOF parkour (not during 2-hand IK), allow tall hurdles & crates up to ~0.69 m!
        offhand_ik = (self._offhand is not None) and self._offhand.is_active
        in_parkour = (self.rifle_slung and self.athletic_policy is not None and (not offhand_ik)) or (
            self._hurdle_mode_rem > 0.0 and self.hurdle_policy is not None
        )
        lo = 0.05 if in_parkour else self.height_scan_min_dist
        hi = self.height_scan_max_dist
        if lo is not None or hi is not None:
            return np.clip(
                scan,
                lo if lo is not None else -self.height_scan_clip,
                hi if hi is not None else self.height_scan_clip,
            )
        return scan

    def _lidar_height_scan(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Height scan from the LiDAR map alone. An unseen cell takes its nearest seen cell; with nothing seen, the
        nominal floor under a standing robot. The map is still registered with the simulator's true robot pose."""
        if self._lidar_sensor is None:
            raise RuntimeError("terrain_perception='lidar' needs attach_lidar_sensor()")
        scan, valid = self._lidar_sensor.sample_isaaclab_height_scan(
            mj_data,
            height_offset=self.height_scan_offset,
            height_clip=self.height_scan_clip,
            use_pelvis_frame=self.height_scan_frame == "pelvis",
        )
        self._last_sensor_coverage = float(np.mean(valid))
        self._scan_ticks += 1
        self._scan_coverage_sum += self._last_sensor_coverage
        if not np.any(valid):
            self._scan_blind_ticks += 1
            floor = float(np.clip(0.74 - self.height_scan_offset, -self.height_scan_clip, self.height_scan_clip))
            return np.full(187, floor, dtype=np.float32)
        if np.all(valid):
            return scan
        seen = np.flatnonzero(valid)
        return scan[seen[np.argmin(self._scan_cell_dist[:, seen], axis=1)]]

    def perception_summary(self) -> dict[str, Any]:
        n = self._scan_ticks
        return {"terrain": self.terrain_perception, "scan_ticks": n,
                "mean_coverage": round(self._scan_coverage_sum / n, 4) if n else None,
                "blind_ticks": self._scan_blind_ticks}

    def _get_height_scan(self, mj_data: mujoco.MjData) -> np.ndarray:
        # In GENERAL 29-DOF parkour mode, use crisp occlusion-free downward elevation scan
        # so tall hurdles (46 cm) and vertical crate lips never suffer 2D LiDAR shadow blur!
        offhand_ik = (self._offhand is not None) and self._offhand.is_active
        if self.rifle_slung and self.athletic_policy is not None and (not offhand_ik):
            hs = (self._lidar_height_scan(mj_data) if self.terrain_perception == "lidar"
                  else self._compute_raycast_height_scan(mj_data))
            max_rise = self.router_cfg.get("athletic_scan_max_rise_m", None)
            if self.scan_wall_cap_m is not None:  # executive override (e.g. realigning at a kick door)
                max_rise = self.scan_wall_cap_m if max_rise is None else min(float(max_rise), self.scan_wall_cap_m)
            if max_rise is not None and hs.shape[0] == 187:
                # cells rising more than `max_rise` above the floor under the robot are walls / the flank of a higher
                # flight, not something to climb: show them as floor (like the full-height-wall rule above)
                ref = float(np.median(hs.reshape(11, 17)[4:7, 7:10]))
                hs = np.where(ref - hs > float(max_rise), ref, hs).astype(np.float32)
            return self._clamp_height_scan(hs)
        if self.terrain_perception == "lidar":
            return self._clamp_height_scan(self._lidar_height_scan(mj_data))
        src = self.height_scan_source
        if src == "raycast":
            self._last_sensor_coverage = 0.0
            return self._clamp_height_scan(self._compute_raycast_height_scan(mj_data))

        use_pel = self.height_scan_frame == "pelvis"
        lidar_scan = np.zeros(187, dtype=np.float32)
        lidar_valid = np.zeros(187, dtype=bool)
        if self._lidar_sensor is not None and src in ("lidar", "lidar_only", "lidar_rgbd_fused"):
            lidar_scan, lidar_valid = self._lidar_sensor.sample_isaaclab_height_scan(
                mj_data,
                height_offset=self.height_scan_offset,
                height_clip=self.height_scan_clip,
                use_pelvis_frame=use_pel,
            )

        rgbd_scan = self._rgbd_height_scan
        rgbd_valid = self._rgbd_height_valid
        if self._rgbd_sensor is not None and src in ("rgbd_fused", "rgbd_only", "lidar_rgbd_fused"):
            rgbd_scan, rgbd_valid = self._rgbd_sensor.sample_isaaclab_height_scan(
                mj_data,
                height_offset=self.height_scan_offset,
                height_clip=self.height_scan_clip,
                use_pelvis_frame=use_pel,
            )

        if src == "lidar_rgbd_fused":
            # Fuse 360° LiDAR + Head RGB-D: average where both see terrain, otherwise take whichever sees it
            both = lidar_valid & rgbd_valid
            only_l = lidar_valid & ~rgbd_valid
            only_r = rgbd_valid & ~lidar_valid
            fused_valid = lidar_valid | rgbd_valid
            out = np.zeros(187, dtype=np.float32)
            out[both] = 0.65 * lidar_scan[both] + 0.35 * rgbd_scan[both]
            out[only_l] = lidar_scan[only_l]
            out[only_r] = rgbd_scan[only_r]
            self._last_sensor_coverage = float(np.mean(fused_valid))
            if np.all(fused_valid):
                return self._clamp_height_scan(out)
            missing = ~fused_valid
            ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
            out[missing] = ray_fill[missing]
            return self._clamp_height_scan(out)

        if src == "lidar_only":
            self._last_sensor_coverage = float(np.mean(lidar_valid))
            out = lidar_scan.copy()
            missing = ~lidar_valid
            if np.any(missing):
                out[missing] = float(np.clip(0.74 - self.height_scan_offset, -self.height_scan_clip, self.height_scan_clip))
            return self._clamp_height_scan(out)

        if src == "lidar":
            self._last_sensor_coverage = float(np.mean(lidar_valid))
            if np.all(lidar_valid):
                return self._clamp_height_scan(lidar_scan.copy())
            out = lidar_scan.copy()
            missing = ~lidar_valid
            ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
            out[missing] = ray_fill[missing]
            return self._clamp_height_scan(out)

        if src == "rgbd_only":
            self._last_sensor_coverage = float(np.mean(rgbd_valid))
            out = rgbd_scan.copy()
            missing = ~rgbd_valid
            if np.any(missing):
                out[missing] = float(np.clip(0.74 - self.height_scan_offset, -self.height_scan_clip, self.height_scan_clip))
            return self._clamp_height_scan(out)

        # Default: rgbd_fused: live head RGB-D rolling map where observed + mj_ray fill for unseen rear cells
        self._last_sensor_coverage = float(np.mean(rgbd_valid))
        if np.all(rgbd_valid):
            return self._clamp_height_scan(rgbd_scan.copy())
        out = rgbd_scan.copy()
        missing = ~rgbd_valid
        ray_fill = self._compute_raycast_height_scan(mj_data, mask=missing)
        out[missing] = ray_fill[missing]
        return self._clamp_height_scan(out)

    # v3 gait clock (must match training: gndm_train/mdp/gait_command.py)
    _GAIT_FREQ_HZ = (1.8, 2.7, 1.5)   # walk, run, tactical

    def _select_gait(self) -> int:
        """0 walk | 1 run | 2 tactical shooting walk (config `tactical_gait_max_vx`, default 0.8 m/s)."""
        vx = abs(float(self._cmd_vel[0]))
        if getattr(self, "_sprinting", False) or getattr(self, "_crouch_running", False) or vx > 1.45:
            return 1
        tac_max = float(self.router_cfg.get("tactical_gait_max_vx", 0.8))
        if (not self.rifle_slung) and self._stance_height > 0.70 and vx <= tac_max \
                and self._terrain_label not in ("STAIRS_UP", "STAIRS_DOWN"):
            return 2
        return 0

    def _gait_clock_obs(self) -> np.ndarray:
        g = self._select_gait()
        self._gait_phase = (getattr(self, "_gait_phase", 0.0) + self.control_dt * self._GAIT_FREQ_HZ[g]) % 1.0
        self._gait_id = g
        oh = np.zeros(3, dtype=np.float64)
        oh[g] = 1.0
        return np.array([*oh, math.sin(2.0 * math.pi * self._gait_phase), math.cos(2.0 * math.pi * self._gait_phase)])

    def _build_observation(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Assemble the configured observation vector from MuJoCo state + height_scan + commands."""
        q_29 = mj_data.qpos[self._qpos_adr]
        dq_29 = mj_data.qvel[self._qvel_adr]

        # MuJoCo freejoint: qvel[0:3] is world linear vel; qvel[3:6] is ALREADY body-frame angular vel!
        R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        lin_vel_body = R.T @ mj_data.qvel[0:3]
        ang_vel_body = mj_data.qvel[3:6]
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        if self.joint_order == "isaaclab_g1_37":
            q_sel = np.zeros(37, dtype=np.float64)
            dq_sel = np.zeros(37, dtype=np.float64)
            for i37, (m29, dpos) in enumerate(ISAACLAB_G1_37_SPEC):
                if m29 >= 0:
                    q_val = q_29[m29]
                    if m29 == 12 and self.preserve_upper_body and self._rifle_hold_enabled:
                        q_val = q_val - self._aim_yaw
                    q_sel[i37] = q_val - dpos
                    dq_sel[i37] = dq_29[m29]
        elif self.obs_dof == 12:
            idx = LEG_12_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(12)
            q_sel = q_29[idx] - self.default_29[idx]
            dq_sel = dq_29[idx]
        else:
            idx = BODY_29_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(29)
            q_sel = q_29[idx] - self.default_29[idx]
            dq_sel = dq_29[idx]

        upper_des_17 = (
            self._target_29[12:]
            if (self.rifle_slung or (self._offhand is not None and self._offhand.is_active))
            else self._compute_upper_target_17(mj_data=mj_data, base_waist_yaw=self._base_waist_yaw)
        )
        clip_o = float(self.pol_cfg.get("clip_obs", 100.0))
        blocks: list[np.ndarray] = []
        for term in self.obs_terms:
            if term == "base_lin_vel":
                b = lin_vel_body * float(self.obs_scales.get("base_lin_vel", 1.0))
            elif term == "ang_vel":
                b = ang_vel_body * float(self.obs_scales.get("ang_vel", 1.0))
            elif term == "projected_gravity":
                b = proj_grav * float(self.obs_scales.get("projected_gravity", 1.0))
            elif term == "commands":
                s_lin = float(self.obs_scales.get("cmd_lin_vel", self.obs_scales.get("lin_vel", 1.0)))
                s_ang = float(self.obs_scales.get("cmd_ang_vel", self.obs_scales.get("ang_vel", 1.0)))
                b = np.array([self._cmd_vel[0] * s_lin, self._cmd_vel[1] * s_lin, self._cmd_vel[2] * s_ang])
            elif term == "dof_pos":
                b = q_sel * float(self.obs_scales.get("dof_pos", 1.0))
            elif term == "dof_vel":
                b = dq_sel * float(self.obs_scales.get("dof_vel", 1.0))
            elif term == "actions":
                b = self._last_action
            elif term == "phase":
                period = float(self.pol_cfg.get("gait_period", 0.8))
                ph = (self._sim_time % period) / period
                b = np.array([math.sin(2.0 * math.pi * ph), math.cos(2.0 * math.pi * ph)])
            elif term == "height_scan":
                hscan_raw = self._get_height_scan(mj_data).astype(np.float64)
                # Detect hurdle entering the exact 0.30..0.60 m sweet-spot takeoff zone (smaller pel_z - hit_z = raised ridge!)
                if hscan_raw.shape[0] == 187:
                    g2d = hscan_raw.reshape(11, 17)
                    floor_d = float(np.median(g2d[4:7, 7:10]))
                    takeoff_d = float(np.min(g2d[4:7, 10:12]))  # front edge at +0.20..+0.30 m -> hurdle center at +0.32..+0.42 m!
                    far_d = float(np.max(g2d[4:7, 16]))         # x = +0.80 m (drops back to floor past hurdle)
                    self._hurdle_at_takeoff = ((floor_d - takeoff_d) > 0.14) and ((floor_d - far_d) < 0.08)
                b = hscan_raw * float(self.obs_scales.get("height_scan", 1.0))
            elif term == "stance_height_cmd":
                b = np.array([self._stance_height], dtype=np.float64)
            elif term == "aim_pitch_yaw_cmd":
                hold_f = 1.0 if (self._rifle_hold_enabled or self.rifle_slung) else 0.0
                p_cmd = 0.0 if self.rifle_slung else self._aim_pitch
                y_cmd = 0.0 if self.rifle_slung else self._aim_yaw
                b = np.array([p_cmd * hold_f, y_cmd * hold_f, hold_f], dtype=np.float64)
            elif term == "upper_body_target":
                b = upper_des_17 - self.default_upper_17
            elif term == "lean_cmd":
                crouch_scale = float(np.clip((self._stance_height - 0.44) / 0.28, 0.55, 1.0))
                b = np.array([self._lean * crouch_scale], dtype=np.float64)
            elif term == "jump_cmd":
                b = np.array([1.0 if self._jump_active else 0.0], dtype=np.float64)
            elif term == "gait_clock":
                b = self._gait_clock_obs()
            else:
                continue
            blocks.append(np.clip(b.astype(np.float32), -clip_o, clip_o))

        if self.history_len == 1:
            return np.concatenate(blocks)

        if not self._obs_history:
            for _ in range(self.history_len):
                self._obs_history.append(blocks)
        else:
            self._obs_history.append(blocks)

        if self.history_layout == "term_major":
            n_terms = len(blocks)
            ordered: list[np.ndarray] = []
            for ti in range(n_terms):
                for frame in self._obs_history:
                    ordered.append(frame[ti])
            return np.concatenate(ordered)

        return np.concatenate([np.concatenate(frame) for frame in self._obs_history])

    def _pd(self, kp: np.ndarray, target: np.ndarray, q: np.ndarray, kd: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Joint PD torque. With implicit_damping the -kd*dq term is left to MuJoCo joint damping (see last_kd_29)."""
        if self.implicit_damping:
            return kp * (target - q)
        return kp * (target - q) - kd * dq

    def use_strafe_combat(self, on: bool) -> None:
        """Swap the COMBAT network to the strafe variant (on) or back to the main one (off). No-op without one."""
        if self.strafe_policy is None or bool(on) == self.strafe_combat_active:
            return
        self.strafe_combat_active = bool(on)
        self._select_combat_network()

    def use_stair_skill(self, on: bool) -> None:
        """Swap the COMBAT network to the stair specialist (on) or back (off). No-op without one."""
        if self.stair_policy is None or bool(on) == self.stair_skill_active:
            return
        self.stair_skill_active = bool(on)
        self._select_combat_network()

    def _select_combat_network(self) -> None:
        if self.stair_skill_active and self.stair_policy is not None:
            pol, name = self.stair_policy, "stair specialist"
        elif self.strafe_combat_active and self.strafe_policy is not None:
            pol, name = self.strafe_policy, "strafe variant"
        else:
            pol, name = self._base_policy, "main"
        if pol is not self.policy:
            self.policy = pol
            blend_s = float(self.router_cfg.get("network_handoff_blend_s", 0.14))
            if blend_s > 0.0:
                self._net_blend_total = blend_s
                self._net_blend_rem = blend_s
                self._net_blend_from = self._last_action.copy()
            print(f"[StairRouter] COMBAT network -> {name}", flush=True)

    def set_palm_push_crate(self, body_id: int | None) -> None:
        """Route executive: crate body to push with the learned PalmPush skill (None = off)."""
        self._palm_crate_bid = None if body_id is None or body_id < 0 else int(body_id)

    @property
    def palm_push_active(self) -> bool:
        return bool(self.rifle_slung and self.palm_push_policy is not None and self._palm_crate_bid is not None)

    def _crate_observation(self, mj_data: mujoco.MjData) -> np.ndarray:
        """7-D crate state, matching training `robust_terms.crate_obs`: centre in the pelvis frame (3), sin/cos of the
        crate-vs-robot yaw, crate planar velocity in the pelvis frame (2)."""
        bid = int(self._palm_crate_bid)
        R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        rel_b = R.T @ (mj_data.xpos[bid] - mj_data.xpos[self._pelvis_id])
        Rc = mj_data.xmat[bid].reshape(3, 3)
        dy = math.atan2(Rc[1, 0], Rc[0, 0]) - math.atan2(R[1, 0], R[0, 0])
        dy = math.atan2(math.sin(dy), math.cos(dy))
        # a box is 180-degree symmetric: fold into [-pi/2, pi/2] (training crates sit at ~0 relative yaw)
        if dy > 0.5 * math.pi:
            dy -= math.pi
        elif dy < -0.5 * math.pi:
            dy += math.pi
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.mj_model, mj_data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
        v_b = R.T @ vel[3:6]
        return np.array([*rel_b, math.sin(dy), math.cos(dy), v_b[0], v_b[1]], dtype=np.float64)

    def _build_athletic_observation(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Build 286-D observation vector for 29-DOF General Robotics & Athletic Parkour policy."""
        q_29 = mj_data.qpos[self._qpos_adr]
        dq_29 = mj_data.qvel[self._qvel_adr]
        def_29 = self._athletic_default_29 if self._athletic_default_29 is not None else self.default_29

        R = mj_data.xmat[self._pelvis_id].reshape(3, 3)
        lin_vel_body = R.T @ mj_data.qvel[0:3]
        ang_vel_body = mj_data.qvel[3:6]
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        hscan = self._get_height_scan(mj_data).astype(np.float64) * 0.2

        obs = np.concatenate([
            lin_vel_body,
            ang_vel_body,
            proj_grav,
            q_29 - def_29,
            dq_29,
            self._athletic_last_action,
            self._cmd_vel,
            hscan,
        ]).astype(np.float32)
        return np.clip(obs, -100.0, 100.0)

    def blend_torques(self, mj_data: mujoco.MjData, sonic_torques_29: np.ndarray, sim_dt: float) -> np.ndarray:
        """Blend GEAR-SONIC torques with stair/unified policy torques inside 500 Hz `compute_body_torques()`.

        With implicit_damping the motor's -kd*dq is applied as joint damping on `self.mj_model` (set here)."""
        if self._base_damping_29 is None:
            self._base_damping_29 = self.mj_model.dof_damping[self._qvel_adr].copy()
        tau = self._blend_torques(mj_data, sonic_torques_29, sim_dt)
        kd = self.last_kd_29 if self.implicit_damping else 0.0
        self.mj_model.dof_damping[self._qvel_adr] = self._base_damping_29 + kd
        return tau

    def _blend_torques(self, mj_data: mujoco.MjData, sonic_torques_29: np.ndarray, sim_dt: float) -> np.ndarray:
        with self._lock:
            self._sim_time += sim_dt
            want_stair = (self.policy is not None) and (self.active_policy == "STAIR")
            target_alpha = 1.0 if want_stair else 0.0
            if self.blend_alpha < target_alpha:
                self.blend_alpha = min(1.0, self.blend_alpha + self._blend_rate * sim_dt)
            elif self.blend_alpha > target_alpha:
                self.blend_alpha = max(0.0, self.blend_alpha - self._blend_rate * sim_dt)

            alpha = self.blend_alpha
            if alpha <= 1e-4 or self.policy is None:
                self.last_kd_29 = self.last_kd_29 * 0.0
                return sonic_torques_29

            # 1. Advance animated M4A1 sling / draw transition (atomically swaps visual + 1.5 kg mass at midpoint!)
            if self._sling_anim_rem > 0.0:
                self._sling_anim_rem = max(0.0, self._sling_anim_rem - sim_dt)
                if (not self._sling_anim_swapped) and self._sling_anim_rem <= 0.55 * self._sling_anim_dur:
                    self._sling_anim_swapped = True
                    self._apply_rifle_sling_state(mj_data, self._desired_rifle_slung)
            if self._draw_relock_rem > 0.0:
                self._draw_relock_rem = max(0.0, self._draw_relock_rem - sim_dt)
                if self._weld_eq_id >= 0 and not self.rifle_slung:
                    # Weld stays off during the re-grip delay; afterwards it is engaged only once the left
                    # palm is physically seated on the handguard (offhand seating), never by timer.
                    if self._draw_relock_rem <= 0.0:
                        if self._offhand is None and self._weld_seated_fallback(mj_data):
                            mj_data.eq_active[self._weld_eq_id] = 1
                    else:
                        mj_data.eq_active[self._weld_eq_id] = 0

            self._mj_data_ref = mj_data
            self._finish_pending_hand_mass(mj_data, sim_dt)

            # 0. Fall -> 29-DOF GET-UP skill owns all actuators until the robot stands (pure actuator PD torques)
            if self.getup_policy is not None and self.auto_getup:
                if not self._getup_mode:
                    gz = float(mj_data.xmat[self._pelvis_id][8])
                    self._fallen_t = self._fallen_t + sim_dt if gz < self._fall_tilt_cos else 0.0
                    if self._fallen_t > float(self.router_cfg.get("getup_fall_confirm_s", 0.25)):
                        self._enter_getup_locked(mj_data)
                if self._getup_mode:
                    tau_g = self._getup_torques_locked(mj_data, sim_dt)
                    self.last_kd_29 = alpha * self._getup_kds_29 if self.implicit_damping else self.last_kd_29 * 0.0
                    return (1.0 - alpha) * sonic_torques_29 + alpha * tau_g

            # 1a. Physical KICK skill owns all 29 actuators (pure actuator PD torques, zero external forces)
            if self._kick_mode and self.kick_policy is not None:
                self._kick_t += sim_dt
                if (self._kick_t - self._kick_last_infer_t) >= self.control_dt - 1e-6 or self._kick_target_29 is None:
                    self._kick_last_infer_t = self._kick_t
                    obs_k = self._build_kick_observation(mj_data)
                    act_k = np.clip(self.kick_policy.infer(obs_k), -100.0, 100.0)[:29]
                    self._kick_last_action = act_k
                    def_k = self._kick_default_29 if self._kick_default_29 is not None else self.default_29
                    self._kick_target_29 = def_k + act_k * self._kick_scale_29
                q_k = mj_data.qpos[self._qpos_adr]
                dq_k = mj_data.qvel[self._qvel_adr]
                tau_k = self._pd(self._kick_kps_29, self._kick_target_29, q_k, self._kick_kds_29, dq_k)
                self._target_29 = self._kick_target_29.copy()
                if self._kick_t >= self._kick_trigger_t + self._kick_duration_s + self._kick_post_s:
                    self._end_kick_locked()
                self.last_kd_29 = alpha * self._kick_kds_29 if self.implicit_damping else self.last_kd_29 * 0.0
                return (1.0 - alpha) * sonic_torques_29 + alpha * tau_k

            # 1b. Automatic hinged-door breaching (1-arm in COMBAT, 2-arm in GENERAL) + 2-arm crate push!
            if self._offhand is not None and self._sling_anim_rem <= 0.0:
                if self.palm_push_active:
                    with self._offhand._lock:
                        if self._offhand.mode == "PUSHING_CRATE":
                            self._offhand.mode = "GRIPPED"
                            self._offhand._active_crate = None
                            self._offhand._dual_arm_active = False
                else:
                    self._offhand.check_auto_door(mj_data, self._raw_move_x, rifle_slung=self.rifle_slung)

            # 2. Handle rising-edge Space tap -> pure-RL 29-DOF Athletic Parkour (auto-slings rifle if in COMBAT!)
            if self._pending_jump_req:
                self._pending_jump_req = False
                if self.athletic_policy is not None:
                    if not self._desired_rifle_slung:
                        # Auto-sling M4A1 onto back for hands-free 29-DOF hurdling / climbing, then auto-draw!
                        self._desired_rifle_slung = True
                        self._sling_anim_rem = self._sling_anim_dur
                        self._sling_anim_swapped = False
                        self._auto_sling_parkour_rem = 2.60
                        print("[StairRouter] Space -> Auto-slinging M4A1 onto back for 29-DOF parkour!", flush=True)
                    else:
                        # Already in GENERAL mode: brief forward surge if approaching hurdle/crate from close range
                        self._hurdle_mode_rem = max(self._hurdle_mode_rem, 1.40)
                elif self.hurdle_policy is not None:
                    self._hurdle_mode_rem = 2.20
                    self._jump_runup_rem = 0.0
                    self._jump_vault_rem = 0.65
                    self._jump_follow_rem = 0.40
                elif self._jump_runup_rem <= 0.0 and self._jump_vault_rem <= 0.0:
                    if self._cmd_vel[0] >= 1.25:
                        self._jump_runup_rem = 0.0
                        self._jump_vault_rem = 0.65
                        self._jump_follow_rem = 0.35
                    else:
                        self._jump_runup_rem = 0.55
                        self._jump_vault_rem = 0.65
                        self._jump_follow_rem = 0.40

            # Auto-redraw M4A1 back to COMBAT mode after Space auto-sling hurdle/climb finishes safely upright!
            if self._auto_sling_parkour_rem > 0.0:
                self._auto_sling_parkour_rem = max(0.0, self._auto_sling_parkour_rem - sim_dt)
                if self._auto_sling_parkour_rem <= 0.0 and (not self._manual_general_mode) and self._desired_rifle_slung:
                    R_u = mj_data.xmat[self._pelvis_id].reshape(3, 3)
                    if float(R_u[2, 2]) > 0.90:
                        self._desired_rifle_slung = False
                        self._sling_anim_rem = self._sling_anim_dur
                        self._sling_anim_swapped = False
                        print("[StairRouter] Parkour clear -> Auto-drawing M4A1 back to COMBAT mode!", flush=True)
                    else:
                        # Wait briefly until landing is completely upright before drawing rifle
                        self._auto_sling_parkour_rem = 0.25

            if self._hurdle_mode_rem > 0.0:
                self._hurdle_mode_rem = max(0.0, self._hurdle_mode_rem - sim_dt)

            # 3. Advance jump command timers (purely feeds `jump_cmd` obs to RL policy!)
            in_jump_seq = (
                (self._hurdle_mode_rem > 0.0)
                or (self._auto_sling_parkour_rem > 0.0)
                or (self._jump_runup_rem > 0.0)
                or (self._jump_vault_rem > 0.0)
                or (self._jump_follow_rem > 0.0)
            )
            if self._hurdle_mode_rem > 0.0:
                self._jump_active = True
                if self._jump_vault_rem > 0.0:
                    self._jump_vault_rem = max(0.0, self._jump_vault_rem - sim_dt)
            elif self._jump_runup_rem > 0.0:
                self._jump_runup_rem = max(0.0, self._jump_runup_rem - sim_dt)
                R_p = mj_data.xmat[self._pelvis_id].reshape(3, 3)
                fwd_vx = float(R_p[:, 0] @ mj_data.qvel[0:3])
                if fwd_vx >= 1.15 and self._hurdle_at_takeoff:
                    self._jump_runup_rem = 0.0
                self._jump_active = False
            elif self._jump_vault_rem > 0.0:
                self._jump_vault_rem = max(0.0, self._jump_vault_rem - sim_dt)
                self._jump_active = True
            elif self._jump_follow_rem > 0.0:
                self._jump_follow_rem = max(0.0, self._jump_follow_rem - sim_dt)
                self._jump_active = False
            else:
                self._jump_active = False

            # Slew-limit velocity commands smoothly + gentle auto-door pacing while door clears 55 deg
            slew = float(self.pol_cfg.get("cmd_slew_rate", 2.0)) * sim_dt
            cmd_tgt = self._cmd_target.copy()
            if self._sling_anim_rem > 0.0 and self._desired_rifle_slung:
                # Gently settle forward speed during 0.18s sling handoff so 29-DOF parkour takeoff is rock-solid
                cmd_tgt[0] = min(cmd_tgt[0], 1.05)
            elif self._hurdle_mode_rem > 0.0:
                # Ensure healthy forward hurdle approach speed (at least 1.10 m/s if user is walking/standing)
                cmd_tgt[0] = max(cmd_tgt[0], 1.15)
                self._stance_height_target = self._stand_h
                self._lean_target = 0.0
            elif self._auto_sling_parkour_rem > 0.0:
                cmd_tgt[0] = max(cmd_tgt[0], 1.00)
                self._stance_height_target = self._stand_h
                self._lean_target = 0.0
            elif in_jump_seq:
                cmd_tgt[0] = max(cmd_tgt[0], 1.45)
                self._stance_height_target = self._stand_h
                self._lean_target = 0.0
            if self._offhand is not None:
                door_cap = self._offhand.door_approach_speed_cap(mj_data)
                if self._offhand.mode == "PUSHING_CRATE":
                    door_cap = 0.55 if door_cap is None else min(door_cap, 0.55)
                if door_cap is not None and cmd_tgt[0] > door_cap:
                    cmd_tgt[0] = door_cap
                    if self._cmd_vel[0] > door_cap:
                        self._cmd_vel[0] = max(door_cap, self._cmd_vel[0] - 4.5 * sim_dt)
            if self.router_cfg.get("kneel_zero_twist", False) and not self.rifle_slung and \
                    self._stance_height_target <= float(self.router_cfg.get("kneel_max_height_m", 0.45)):
                # v2: the one-knee kneel is trained as a static stance (zero twist); never feed it turn/creep commands
                cmd_tgt[:] = 0.0
            step_vx = self.router_cfg.get("turn_in_place_step_vx", None)
            if step_vx is not None and not self.rifle_slung and not in_jump_seq and \
                    self._stance_height_target > float(self.router_cfg.get("kneel_max_height_m", 0.45)) and \
                    float(np.max(np.abs(cmd_tgt[:2]))) < 1e-3 and abs(float(cmd_tgt[2])) >= 0.15:
                # v2: the checkpoint cannot pivot right on the spot in the deployment sim (left-yaw bias); turn with
                # short forward steps instead (tight ~0.5 m circle). Velocity command only; config-driven, default off.
                cmd_tgt[0] = float(step_vx) * min(1.0, abs(float(cmd_tgt[2])) / 0.5)
            fb_k = self.router_cfg.get("turn_rate_feedback_k", None)
            R_fb = mj_data.xmat[self._pelvis_id].reshape(3, 3)
            yaw_fb = math.atan2(R_fb[1, 0], R_fb[0, 0])
            prev_fb = getattr(self, "_fb_prev_yaw", None)
            wz_raw = 0.0 if prev_fb is None else math.atan2(math.sin(yaw_fb - prev_fb), math.cos(yaw_fb - prev_fb)) / max(sim_dt, 1e-6)
            self._fb_prev_yaw = yaw_fb
            self._fb_wz = 0.9 * getattr(self, "_fb_wz", 0.0) + 0.1 * wz_raw
            if fb_k is not None and not self.rifle_slung and not in_jump_seq and abs(float(cmd_tgt[2])) >= 0.15 and \
                    self._stance_height_target > float(self.router_cfg.get("kneel_max_height_m", 0.45)) and \
                    float(cmd_tgt[0]) < 1.5:
                # v2: closed-loop turn rate (the checkpoint's yaw bias depends on aim direction); velocity command
                # only, bounded by the trained yaw range. Config-driven, default off.
                w_lim = float(self.router_cfg.get("turn_rate_feedback_max", 0.95))
                want = float(cmd_tgt[2])
                cmd_tgt[2] = float(np.clip(want + float(fb_k) * (want - self._fb_wz), -w_lim, w_lim))
            idle_hold = self.router_cfg.get("idle_hold", None)
            if idle_hold:
                # v2: with no move/turn input, hold the pose where the player let go (closed-loop velocity
                # commands only -- no external forces). Not while kneeling (trained with zero velocity) or slung.
                k_max = float(self.router_cfg.get("kneel_max_height_m", 0.45))
                turning = abs(float(cmd_tgt[2])) >= 1e-3
                if turning and not bool(idle_hold.get("hold_pos_while_turning", True)):
                    turning_blocks = True
                else:
                    turning_blocks = False
                idle = (not turning_blocks and float(np.max(np.abs(cmd_tgt[:2]))) < 1e-3 and not self.rifle_slung
                        and self._stance_height_target > k_max and not in_jump_seq
                        and (self._offhand is None or not self._offhand.is_active))
                p_xy = mj_data.xpos[self._pelvis_id][:2]
                R_p = mj_data.xmat[self._pelvis_id].reshape(3, 3)
                yaw_now = math.atan2(R_p[1, 0], R_p[0, 0])
                anchor = getattr(self, "_idle_anchor", None)
                last_xy = getattr(self, "_idle_last_xy", None)
                speed = 0.0 if last_xy is None else float(np.linalg.norm(p_xy - last_xy)) / max(sim_dt, 1e-6)
                self._idle_last_xy = np.array(p_xy, dtype=np.float64)
                if anchor is not None and speed > 0.45 and self._idle_anchor_t < 1.5:
                    # still coasting out of a run: let the anchor follow instead of walking back
                    anchor = self._idle_anchor = (float(p_xy[0]), float(p_xy[1]), anchor[2])
                self._idle_anchor_t = getattr(self, "_idle_anchor_t", 0.0) + sim_dt
                if not idle:
                    self._idle_anchor = None
                else:
                    if anchor is None and float(np.linalg.norm(self._cmd_vel[:2])) < 0.15:
                        anchor = self._idle_anchor = (float(p_xy[0]), float(p_xy[1]), yaw_now)
                        self._idle_anchor_t = 0.0
                    if anchor is not None and turning:
                        # turning in place: hold position only; re-anchor the heading to where the turn ends
                        anchor = self._idle_anchor = (anchor[0], anchor[1], yaw_now)
                    if anchor is not None:
                        ex, ey = anchor[0] - float(p_xy[0]), anchor[1] - float(p_xy[1])
                        leash = idle_hold.get("leash_m", None)
                        dist = math.hypot(ex, ey)
                        if leash is not None and dist > float(leash):
                            # the policy is not following: drag the anchor along (bounded correction command)
                            f = float(leash) / dist
                            ex, ey = ex * f, ey * f
                            anchor = self._idle_anchor = (float(p_xy[0]) + ex, float(p_xy[1]) + ey, anchor[2])
                        dead = float(idle_hold.get("deadband_m", 0.0))
                        if math.hypot(ex, ey) < dead:
                            ex = ey = 0.0
                        c, s = math.cos(yaw_now), math.sin(yaw_now)
                        bx, by = c * ex + s * ey, -s * ex + c * ey
                        e_yaw = math.atan2(math.sin(anchor[2] - yaw_now), math.cos(anchor[2] - yaw_now))
                        v_max = float(idle_hold.get("max_v", 0.35))
                        kp = float(idle_hold.get("kp_pos", 1.0))
                        cmd_tgt[0] = float(np.clip(kp * bx, -v_max, v_max))
                        cmd_tgt[1] = float(np.clip(kp * by, -v_max, v_max))
                        w_max = float(idle_hold.get("max_wz", 0.5))
                        if not turning:
                            cmd_tgt[2] = float(np.clip(float(idle_hold.get("kp_yaw", 1.5)) * e_yaw, -w_max, w_max))
            yaw_bias = self.router_cfg.get("yaw_cmd_trim", None)
            if yaw_bias is not None and not self.rifle_slung and \
                    self._stance_height_target > float(self.router_cfg.get("kneel_max_height_m", 0.45)):
                # v2: cancel the deployment-sim yaw-rate bias of the checkpoint at walk/idle speeds
                # (sprint has its own `sprint_yaw_trim`; config-driven, default off)
                cmd_tgt[2] += float(yaw_bias) * max(0.0, 1.0 - max(0.0, float(cmd_tgt[0]) - 1.5) / 2.0)
            turn_k = self.router_cfg.get("sprint_turn_slowdown", None)
            if turn_k is not None and cmd_tgt[0] > 2.0 and not self.rifle_slung:
                # v2: hard crosshair turns at full sprint -> shed speed like a human (config-driven, default off);
                # evaluated on the player's (untrimmed) turn command so left/right are symmetric
                cmd_tgt[0] = max(2.0, min(cmd_tgt[0], cmd_tgt[0] - float(turn_k) * max(0.0, abs(cmd_tgt[2]) - 0.3)))
            yaw_trim = self.router_cfg.get("sprint_yaw_trim", None)
            if yaw_trim is not None and cmd_tgt[0] > 1.5 and not self.rifle_slung:
                # v2: cancel the checkpoint's small yaw-rate bias at full sprint (config-driven, default off)
                cmd_tgt[2] += float(yaw_trim) * min(1.0, (cmd_tgt[0] - 1.5) / 2.0)
            diff = cmd_tgt - self._cmd_vel
            # Dedicated smooth lateral acceleration / crisp deceleration ramp for strafing (config-driven)
            lat_acc = self.pol_cfg.get("lat_cmd_slew_rate", None)
            if lat_acc is not None:
                lat_dec = float(self.pol_cfg.get("lat_cmd_decel_rate", float(lat_acc) * 1.6))
                decelerating_y = (abs(float(cmd_tgt[1])) < abs(float(self._cmd_vel[1]))) or (float(cmd_tgt[1]) * float(self._cmd_vel[1]) < 0.0)
                slew_y = (lat_dec if decelerating_y else float(lat_acc)) * sim_dt
                self._cmd_vel[0] += float(np.clip(diff[0], -slew, slew))
                self._cmd_vel[1] += float(np.clip(diff[1], -slew_y, slew_y))
                self._cmd_vel[2] += float(np.clip(diff[2], -slew, slew))
            else:
                self._cmd_vel += np.clip(diff, -slew, slew)

            h_alpha = 1.0 - math.exp(-6.0 * sim_dt)
            self._stance_height += h_alpha * (self._stance_height_target - self._stance_height)
            # v2: the one-knee KNEEL code is a discrete mode (trained as a step), never smoothed through the
            # untrained gap between the kneel code and the crouch band (config `stance_snap_kneel`, default off)
            if self.router_cfg.get("stance_snap_kneel", False):
                k_max = float(self.router_cfg.get("kneel_max_height_m", 0.45))
                c_min = float(self.router_cfg.get("crouch_min_height_m", 0.54))
                via_s = float(self.router_cfg.get("kneel_entry_via_crouch_s", 0.0))
                if self._stance_height_target <= k_max:
                    # Enter the kneel THROUGH the crouch: from standing, hold the crouch for `via_s` first
                    t_k = getattr(self, "_kneel_entry_t", None)
                    if t_k is None:
                        crouched = self._stance_height < float(self.router_cfg.get("crouch_max_height_m", 0.70))
                        t_k = via_s if crouched else 0.0
                    t_k += sim_dt
                    self._kneel_entry_t = t_k
                    v_gate = self.router_cfg.get("kneel_entry_max_cmd_speed", None)
                    if v_gate is not None and float(np.linalg.norm(self._cmd_vel[:2])) > float(v_gate):
                        # still decelerating: keep holding the crouch until the command has slewed down
                        t_k = min(t_k, via_s - sim_dt) if via_s > 0.0 else t_k
                        self._kneel_entry_t = t_k
                    if t_k < via_s or (v_gate is not None and float(np.linalg.norm(self._cmd_vel[:2])) > float(v_gate)):
                        c_h = float(self.router_cfg.get("crouch_height_m", 0.57))
                        self._stance_height = max(c_min, self._stance_height + 2.0 * h_alpha * (c_h - self._stance_height))
                    else:
                        self._stance_height = self._stance_height_target
                else:
                    self._kneel_entry_t = None
                    if self._stance_height < c_min:
                        # Leave the kneel through the crouch band (then smooth toward the new stance)
                        self._stance_height = c_min
            aim_alpha = 1.0 - math.exp(-16.0 * sim_dt)
            aim_p_tgt = self._aim_pitch_target
            if self._stance_height <= float(self.router_cfg.get("kneel_max_height_m", 0.45)):
                # v2: trim for the upright one-knee kneel posture (config `kneel_aim_pitch_bias_rad`, default 0)
                aim_p_tgt += float(self.router_cfg.get("kneel_aim_pitch_bias_rad", 0.0))
            self._aim_pitch += aim_alpha * (aim_p_tgt - self._aim_pitch)
            self._aim_yaw += aim_alpha * (self._aim_yaw_target - self._aim_yaw)
            lean_alpha = 1.0 - math.exp(-5.5 * sim_dt)
            self._lean += lean_alpha * (self._lean_target - self._lean)
            want_tuck = 1.0 if ((self._sprinting or in_jump_seq) and (self._sim_time - self._last_recoil_t) > 0.45 and abs(self._lean) < 0.2) else 0.0
            tuck_alpha = 1.0 - math.exp(-10.0 * sim_dt)
            self._sprint_tuck += tuck_alpha * (want_tuck - self._sprint_tuck)
            self._recoil_pitch *= math.exp(-7.5 * sim_dt)
            self._recoil_yaw *= math.exp(-9.0 * sim_dt)

            # Use unified 12-DOF lower-body balance (upper_body_target-aware!) during COMBAT mode
            # or during 2-handed IK manipulation in GENERAL mode; otherwise 29-DOF Athletic RL owns all 29 DOFs!
            offhand_ik_active = (self._offhand is not None) and self._offhand.is_active
            use_athletic = self.rifle_slung and (self.athletic_policy is not None) and (not offhand_ik_active)
            if (self._sim_time - self._last_infer_time) >= self.control_dt - 1e-6:
                self._last_infer_time = self._sim_time
                palm = use_athletic and self.palm_push_active
                if palm != self._palm_active_prev and self._offhand is not None:
                    for side in ("left", "right"):
                        self._offhand._set_hand_open(side, palm)  # open palms on the crate, grip hands otherwise
                self._palm_active_prev = palm
                if use_athletic:
                    assert self.athletic_policy is not None
                    obs_a = self._build_athletic_observation(mj_data)
                    if palm:
                        obs_p = np.concatenate([obs_a, self._crate_observation(mj_data)])
                        act_29 = np.clip(self.palm_push_policy.infer(obs_p), -100.0, 100.0)[:29]
                    else:
                        act_29 = np.clip(self.athletic_policy.infer(obs_a), -100.0, 100.0)[:29]
                    self._athletic_last_action = act_29
                    def_29 = self._athletic_default_29 if self._athletic_default_29 is not None else self.default_29
                    self._target_29 = def_29 + act_29 * self._athletic_scale_29
                    self._base_waist_yaw = None
                else:
                    obs = self._build_observation(mj_data)
                    if self.policy.expected_obs_dim is not None and obs.shape[0] != self.policy.expected_obs_dim:
                        print(
                            f"[StairRouter] Obs dim mismatch: built {obs.shape[0]}, "
                            f"checkpoint expects {self.policy.expected_obs_dim}. Falling back to SONIC.",
                            flush=True,
                        )
                        self.policy = None
                        self.active_policy = "SONIC"
                        self.blend_alpha = 0.0
                        self.last_kd_29 = self.last_kd_29 * 0.0
                        return sonic_torques_29

                    active_pol = (
                        self.hurdle_policy
                        if (self._hurdle_mode_rem > 0.0 and self.hurdle_policy is not None)
                        else self.policy
                    )
                    act = active_pol.infer(obs)
                    clip_a = float(self.pol_cfg.get("clip_actions", 100.0))
                    act = np.clip(act, -clip_a, clip_a)
                    new_act = act[: self.action_dof]
                    nb_rem = float(getattr(self, "_net_blend_rem", 0.0))
                    if nb_rem > 0.0:
                        nb_tot = max(float(getattr(self, "_net_blend_total", 0.14)), 1e-4)
                        alpha = 1.0 - (nb_rem / nb_tot)
                        # Smoothstep 3a^2 - 2a^3 blend across COMBAT network handoff
                        s_a = alpha * alpha * (3.0 - 2.0 * alpha)
                        nb_from = getattr(self, "_net_blend_from", new_act)
                        if nb_from.shape == new_act.shape:
                            new_act = (1.0 - s_a) * nb_from + s_a * new_act
                        self._net_blend_rem = max(0.0, nb_rem - self.ctrl_dt)
                    self._last_action = new_act

                    if self.joint_order == "isaaclab_g1_37":
                        for i37, (m29, dpos) in enumerate(ISAACLAB_G1_37_SPEC):
                            if m29 >= 0:
                                self._target_29[m29] = dpos + self._last_action[i37] * float(self.action_scale)
                        self._target_29[13] = 0.0
                        self._target_29[14] = 0.0
                        if self.preserve_upper_body and self._rifle_hold_enabled:
                            self._base_waist_yaw = (
                                float(np.clip(self._target_29[12], -0.15, 0.15))
                                if self.allow_policy_waist_yaw
                                else float(self.upper_target_17[0])
                            )
                    elif self.action_dof == 12:
                        idx = LEG_12_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(12)
                        self._target_29[:12] = self.default_29[:12]
                        self._target_29[idx] = self.default_29[idx] + self._last_action * self.action_scale
                        self._base_waist_yaw = None
                    else:
                        idx = BODY_29_ISAACLAB_IN_MUJOCO if self.joint_order == "isaaclab" else np.arange(29)
                        self._target_29[idx] = self.default_29[idx] + self._last_action * self.action_scale
                        self._base_waist_yaw = None

            # Update upper-body target at full 500 Hz:
            #  - GENERAL (rifle slung): 29-DOF RL owns arms natively, OR neutral/2-hand IK while unified legs stabilize!
            #  - COMBAT (rifle in hands): 500 Hz IMU gyro C-clamp rifle aiming + 1-hand auto-door IK!
            weld_detached = self.rifle_slung or (self._draw_relock_rem > 0.0)
            if use_athletic:
                if self._offhand is not None:
                    u17, _ = self._offhand.step_upper_override(mj_data, self._target_29[12:], sim_dt, rifle_slung=True)
                    if self._offhand.is_active:
                        self._target_29[12:] = u17
            elif self.rifle_slung:
                # Rifle is slung on back while unified legs handle 2-hand manipulation or stairs -> neutral arms + 2-hand IK!
                upper_17 = self.default_upper_17.copy()
                if self._offhand is not None:
                    upper_17, _ = self._offhand.step_upper_override(mj_data, upper_17, sim_dt, rifle_slung=True)
                self._target_29[12:] = upper_17
            elif self.action_dof == 12 or (self.preserve_upper_body and self._rifle_hold_enabled):
                upper_17 = self._compute_upper_target_17(mj_data=mj_data, base_waist_yaw=self._base_waist_yaw)
                if self._offhand is not None:
                    upper_17, wd = self._offhand.step_upper_override(mj_data, upper_17, sim_dt, rifle_slung=self.rifle_slung)
                    weld_detached = weld_detached or wd
                self._target_29[12:] = upper_17

            # Smooth reach-over-right-shoulder visual cue during 0.28s sling/draw transition
            if self._sling_anim_rem > 0.0:
                prog = 1.0 - (self._sling_anim_rem / max(self._sling_anim_dur, 1e-4))
                peak = math.sin(math.pi * float(np.clip(prog, 0.0, 1.0)))  # 0 -> 1 -> 0
                # Right arm reaches smoothly up toward right shoulder sling point; left arm releases cleanly
                self._target_29[22] = (1.0 - peak) * self._target_29[22] + peak * (-1.75)  # right_shoulder_pitch
                self._target_29[23] = (1.0 - peak) * self._target_29[23] + peak * (-0.30)  # right_shoulder_roll
                self._target_29[25] = (1.0 - peak) * self._target_29[25] + peak * (1.35)   # right_elbow
                if self._weld_eq_id >= 0:
                    mj_data.eq_active[self._weld_eq_id] = 0
                weld_detached = True

            q_29 = mj_data.qpos[self._qpos_adr]
            dq_29 = mj_data.qvel[self._qvel_adr]
            kps = self._athletic_kps_29 if use_athletic else self._kps_29
            kds = self._athletic_kds_29 if use_athletic else self._kds_29
            # Dynamic PD impedance modulation in COMBAT mode:
            recoil_age = self._sim_time - self._last_recoil_t
            if (not use_athletic) and (weld_detached or (0.0 <= recoil_age < 0.16)):
                kps = kps.copy()
                if weld_detached and not self.rifle_slung:
                    kps[22:26] = np.minimum(kps[22:26] * 1.55, 90.0)
                    kps[26:29] = np.minimum(kps[26:29] * 1.85, 50.0)
                if 0.0 <= recoil_age < 0.16:
                    comp = 0.80 + 0.20 * (recoil_age / 0.16)
                    kps[15] *= comp
                    kps[22] *= comp
            tgt_29 = self._target_29
            if (not use_athletic) and (not self.rifle_slung) and (self.fcs_upper_delta_17 is not None):
                tgt_29 = self._target_29.copy()
                tgt_29[12:] = tgt_29[12:] + self.fcs_upper_delta_17
            stair_torques = self._pd(kps, tgt_29, q_29, kds, dq_29)
            if self.upper_gravity_comp and (not use_athletic) and self.action_dof == 12:
                # Model-based feedforward on the PD-held upper body (waist + arms): the motors also supply the
                # gravity/Coriolis torque of the robot's own model (rifle and hands included) -- ordinary actuator
                # torque, clipped by the motor limits downstream. Without it the forward-held rifle pins the waist
                # (60 N m/rad) against its 0.52 rad limit.
                stair_torques[12:] += mj_data.qfrc_bias[self._qvel_adr[12:]]
            self.last_kd_29 = alpha * kds if self.implicit_damping else self.last_kd_29 * 0.0
            return (1.0 - alpha) * sonic_torques_29 + alpha * stair_torques

    def status_summary(self) -> str:
        with self._lock:
            if self.policy is None:
                return f"SONIC ({self.route_mode} | no .onnx)"
            if self._kick_mode:
                return f"KICK 29-DOF (phase {self.kick_phase:.2f})"
            if self._sling_anim_rem > 0.0:
                return "SLINGING M4A1..." if self._desired_rifle_slung else "DRAWING M4A1..."
            if self.rifle_slung:
                if self.athletic_policy is not None:
                    return "GENERAL 29-DOF (SLUNG)"
                return "SLUNG (NO ATHLETIC .onnx)"
            if self._hurdle_mode_rem > 0.0 and self.hurdle_policy is not None:
                return "HURDLE_RL (100% torque)"
            tag = "COMBAT_ONNX" if self.is_unified_policy else "STAIR_ONNX"
            if self.blend_alpha > 0.01:
                return f"{tag} ({self.route_mode} {int(self.blend_alpha * 100)}%)"
            return f"SONIC ({self.route_mode} | {tag.lower()} ready)"
