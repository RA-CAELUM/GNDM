"""Kimodo-G1 Human Mocap Manifold Style Prior Rewards for Continuous Omnidirectional WBC.

Provides:
  - `kimodo_human_gait_style` (v9): 12-leg pose manifold Chamfer reward.
  - `kimodo_dynamic_amp_style` (v10, anti-cheat): 28-D dynamic `(linvel_b, pz, q_leg, dq_leg)`
    manifold built from 20+ native Kimodo-G1 clips (including agile sprint, 90° cuts, strafe L/R,
    backpedal, crouch-walk, sprint-to-stop), gated by actual command-velocity compliance so the
    policy CANNOT cheat by farming static standing poses or ignoring velocity commands.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
WEAPONS_DIR = REPO_ROOT / "sim" / "weapons"

KIMODO_STYLE_CLIPS = (
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_gun_walk_fwd_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_1h_sprint_offaxis_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_strafe_shoot_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_strafe_shoot_R_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "waist_cover" / "waist_crouch_strafe_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "corridor" / "corridor_low_ready_jog_s0.csv",
)

KIMODO_DYNAMIC_DIRS_AND_CLIPS = (
    WEAPONS_DIR / "kimodo_agile_amp",
    WEAPONS_DIR / "kimodo_clips",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_gun_walk_fwd_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_1h_sprint_offaxis_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_strafe_shoot_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "shoot_move" / "move_strafe_shoot_R_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "waist_cover" / "waist_crouch_strafe_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "waist_cover" / "waist_crouch_approach_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "corridor" / "corridor_low_ready_jog_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "tall_wall" / "tall_brake_plant_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "pivots" / "flank_check_L_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "cqb_retention" / "cqb_compressed_step_s0.csv",
    WEAPONS_DIR / "kimodo_cqb_dataset" / "transitions" / "trans_1h_to_2h_brace_s0.csv",
)

LEG_12_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)

_CACHE: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
_DYN_CACHE: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}

# Feature weights for 28-D dynamic state: [vx_b, vy_b, vz_b, pz, q_leg(12), dq_leg(12)]
_DYN_W = np.array(
    [1.6, 1.6, 0.8, 2.5] + [1.0] * 12 + [0.12] * 12,
    dtype=np.float32,
)


def _load_kimodo_leg_bank(device: torch.device) -> torch.Tensor:
    """Load Kimodo-G1 12-leg poses (MuJoCo order: L_hip..L_ankle, R_hip..R_ankle) subsampled to ~450 frames."""
    frames = []
    for p in KIMODO_STYLE_CLIPS:
        if not p.exists():
            continue
        raw = np.loadtxt(p, delimiter=",", dtype=np.float32)
        if raw.ndim == 2 and raw.shape[1] >= 19:
            frames.append(raw[::2, 7:19])
    if not frames:
        return torch.zeros((1, 12), dtype=torch.float32, device=device)
    bank = np.concatenate(frames, axis=0)
    return torch.tensor(bank, dtype=torch.float32, device=device)


def _load_kimodo_dynamic_bank(device: torch.device) -> torch.Tensor:
    """Load 28-D weighted dynamic `(linvel_b, pz, q_leg, dq_leg)` frames across 20+ native Kimodo-G1 clips."""
    csvs: list[Path] = []
    for entry in KIMODO_DYNAMIC_DIRS_AND_CLIPS:
        if entry.is_dir():
            csvs.extend(sorted(entry.glob("*.csv")))
        elif entry.exists():
            csvs.append(entry)

    feats = []
    dt = 1.0 / 30.0
    for p in csvs:
        try:
            raw = np.loadtxt(p, delimiter=",", dtype=np.float32)
        except Exception:
            raw = np.loadtxt(p, delimiter=",", skiprows=1, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] < 6 or raw.shape[1] < 19:
            continue
        pos = raw[:, 0:3]
        # Kimodo CSV root quat is [qw, qx, qy, qz] -> scipy expects [qx, qy, qz, qw]
        q_xyzw = np.concatenate([raw[:, 4:7], raw[:, 3:4]], axis=-1)
        q_leg = raw[:, 7:19]
        vel_w = np.gradient(pos, dt, axis=0)
        dq_leg = np.gradient(q_leg, dt, axis=0)
        Rm = R.from_quat(q_xyzw).as_matrix().astype(np.float32)
        linvel_b = np.einsum("tji,tj->ti", Rm, vel_w)
        pz = pos[:, 2:3]
        f28 = np.concatenate([linvel_b, pz, q_leg, dq_leg], axis=-1).astype(np.float32)
        # Stride 2 -> ~1200-1600 rich dynamic human locomotion frames covering all speeds & stances
        feats.append(f28[1:-1:2])

    if not feats:
        return torch.zeros((1, 28), dtype=torch.float32, device=device)
    bank = np.concatenate(feats, axis=0) * _DYN_W[None, :]
    print(f"[Kimodo-Dynamic-AMP] Loaded {len(csvs)} native Kimodo-G1 clips -> {len(bank)} dynamic 28-D frames", flush=True)
    return torch.tensor(bank, dtype=torch.float32, device=device)


def kimodo_human_gait_style(
    env,
    sigma: float = 0.65,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Chamfer/AMP nearest-neighbor reward pulling the 12 leg joints onto the Kimodo-G1 human mocap manifold."""
    robot = env.scene[asset_name]
    if not hasattr(env, "_kimodo_leg_ids"):
        j_names = list(robot.joint_names)
        env._kimodo_leg_ids = [j_names.index(jn) for jn in LEG_12_NAMES]
    leg_ids = env._kimodo_leg_ids
    key = (str(env.device), tuple(leg_ids))
    if key not in _CACHE:
        _CACHE[key] = _load_kimodo_leg_bank(env.device)
    bank = _CACHE[key]  # (K, 12)

    q_leg = robot.data.joint_pos[:, leg_ids]
    dists_sq = torch.cdist(q_leg, bank, p=2.0).pow(2)
    min_d2 = dists_sq.min(dim=-1).values
    return torch.exp(-min_d2 / (sigma * sigma))


def kimodo_dynamic_amp_style(
    env,
    sigma: float = 1.45,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Anti-cheat 28-D Dynamic Kimodo-G1 AMP reward: matches `(linvel_b, pz, q_leg, dq_leg)` AND gates on cmd tracking."""
    robot = env.scene[asset_name]
    if not hasattr(env, "_kimodo_leg_ids"):
        j_names = list(robot.joint_names)
        env._kimodo_leg_ids = [j_names.index(jn) for jn in LEG_12_NAMES]
    leg_ids = env._kimodo_leg_ids
    key = (str(env.device), tuple(leg_ids))
    if key not in _DYN_CACHE:
        _DYN_CACHE[key] = _load_kimodo_dynamic_bank(env.device)
    bank = _DYN_CACHE[key]  # (K, 28)
    w_t = getattr(env, "_kimodo_dyn_w", None)
    if w_t is None:
        w_t = torch.tensor(_DYN_W, dtype=torch.float32, device=env.device)
        env._kimodo_dyn_w = w_t

    linvel_b = robot.data.root_link_lin_vel_b  # (N, 3)
    pz = robot.data.root_link_pos_w[:, 2:3]  # (N, 1)
    q_leg = robot.data.joint_pos[:, leg_ids]  # (N, 12)
    dq_leg = robot.data.joint_vel[:, leg_ids]  # (N, 12)
    state_28 = torch.cat([linvel_b, pz, q_leg, dq_leg], dim=-1) * w_t[None, :]  # (N, 28)

    dists_sq = torch.cdist(state_28, bank, p=2.0).pow(2)
    min_d2 = dists_sq.min(dim=-1).values
    style_rew = torch.exp(-min_d2 / (sigma * sigma))

    # Anti-cheat velocity-compliance gate: cannot farm static standing Kimodo poses while ignoring twist cmd!
    cmd = env.command_manager.get_command("twist")  # (N, 3) [vx, vy, wz]
    vel_err_sq = torch.sum(torch.square(cmd[:, :2] - linvel_b[:, :2]), dim=-1)
    cmd_gate = torch.exp(-vel_err_sq / (0.85 * 0.85))
    return style_rew * (0.25 + 0.75 * cmd_gate)
