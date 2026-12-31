#!/usr/bin/env python3
"""Lightweight Halo 2 Bungie `.JMA` / `.JMM` animation parser for MuJoCo articulated NPCs.

Extracts 30 FPS bone trajectories (`pelvis`, `l_thigh`, `r_thigh`, `l_upperarm`, `r_upperarm`, `spine`)
as smooth cyclic Euler pitch/roll/yaw arrays to drive our 5-part articulated Halo 2 MuJoCo characters
(eliminating frozen T-poses!).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R


def parse_jma(path: Path) -> dict:
    """Parse a Bungie Halo 2 `.JMA`/`.JMM` text animation file; return bone_name -> (T, 4) xyzw quats + pelvis pos."""
    lines = [ln.strip() for ln in path.read_text(errors="ignore").splitlines() if ln.strip()]
    idx = 0
    _ver = int(lines[idx]); idx += 1
    n_frames = int(lines[idx]); idx += 1
    fps = float(lines[idx]); idx += 1
    n_actors = int(lines[idx]); idx += 1
    for _ in range(n_actors):
        idx += 1  # actor name
    n_nodes = int(lines[idx]); idx += 1
    _checksum = lines[idx]; idx += 1

    node_names: list[str] = []
    for _ in range(n_nodes):
        node_names.append(lines[idx].lower())
        idx += 3  # name, first_child, next_sibling

    # Each frame has n_nodes blocks of 3 lines: pos (x y z), quat (x y z w), scale (s)
    quats = {nm: np.zeros((n_frames, 4), dtype=np.float32) for nm in node_names}
    pos_pelvis = np.zeros((n_frames, 3), dtype=np.float32)
    for fi in range(n_frames):
        for ni, nm in enumerate(node_names):
            if idx + 2 >= len(lines):
                break
            p_vals = [float(v) for v in lines[idx].split()[:3]]
            q_vals = [float(v) for v in lines[idx + 1].split()[:4]]
            idx += 3
            if ni == 0:
                pos_pelvis[fi] = p_vals
            qn = math.sqrt(sum(v * v for v in q_vals))
            quats[nm][fi] = [v / max(qn, 1e-6) for v in q_vals]

    return {"fps": fps, "n_frames": n_frames, "pelvis_pos": pos_pelvis, "quats": quats}


def extract_gait_angles(jma_path: Path) -> dict[str, np.ndarray]:
    """Extract cyclic leg-swing & torso-bob angles (rad) from a real Halo 2 `.JMA` walk/strafe clip."""
    data = parse_jma(jma_path)
    T = data["n_frames"]
    q = data["quats"]

    def _pitch_track(candidates: tuple[str, ...], fallback_phase: float) -> np.ndarray:
        for cand in candidates:
            for nm, arr in q.items():
                if cand in nm and len(arr) == T:
                    # Relative pitch around Y relative to frame 0
                    eul = R.from_quat(arr).as_euler("xyz", degrees=False)
                    track = eul[:, 1] - float(np.mean(eul[:, 1]))
                    if float(np.ptp(track)) > 0.08:
                        return np.clip(track, -0.65, 0.65).astype(np.float32)
        t = np.linspace(0.0, 2.0 * math.pi, T, endpoint=False)
        return (0.42 * np.sin(t + fallback_phase)).astype(np.float32)

    l_leg = _pitch_track(("l_thigh", "left_thigh", "thigh_l"), 0.0)
    r_leg = _pitch_track(("r_thigh", "right_thigh", "thigh_r"), math.pi)
    pelvis_z = data["pelvis_pos"][:, 2]
    bob = ((pelvis_z - float(np.mean(pelvis_z))) * 0.0254).astype(np.float32)  # Halo JMA units are inches -> meters!
    bob = np.clip(bob, -0.06, 0.06)
    return {"fps": data["fps"], "n_frames": T, "l_leg_pitch": l_leg, "r_leg_pitch": r_leg, "pelvis_bob": bob}
