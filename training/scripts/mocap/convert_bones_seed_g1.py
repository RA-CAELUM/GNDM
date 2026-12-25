#!/usr/bin/env python3
"""Convert BONES-SEED G1 CSVs (120 fps, root in cm + Euler degrees, joints in degrees) to the 30 fps G1 clip layout
used by datasets/lafan1_g1 and datasets/amass_g1: x,y,z (m), qx,qy,qz,qw, 29 joint angles (rad), no header.

The selection comes from datasets/bones_seed/selection.csv (group,move_name,g1_path,...); each group becomes a
folder under datasets/bones_g1/. The root rotation uses the Maya default XYZ rotate order: R = Rz @ Ry @ Rx.

  python training/scripts/mocap/convert_bones_seed_g1.py
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets")
SRC = os.path.join(ROOT, "bones_seed")
DST = os.path.join(ROOT, "bones_g1")
SRC_FPS, DST_FPS = 120.0, 30.0
JOINTS = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)


def euler_xyz_to_quat_xyzw(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(rx / 2), np.sin(rx / 2), np.cos(ry / 2), np.sin(ry / 2), np.cos(rz / 2), np.sin(rz / 2)
    # q = qz * qy * qx
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    q = np.stack([x, y, z, w], axis=1)
    for i in range(1, len(q)):  # keep the hemisphere continuous for interpolation
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def convert(path: str) -> np.ndarray:
    with open(path) as f:
        rd = csv.reader(f)
        hdr = next(rd)
        a = np.array([[float(v) for v in r] for r in rd if r], dtype=np.float64)
    col = {h: i for i, h in enumerate(hdr)}
    jcols = [col[f"{j}_joint_dof"] for j in JOINTS]
    pos = a[:, [col["root_translateX"], col["root_translateY"], col["root_translateZ"]]] / 100.0
    rot = np.radians(a[:, [col["root_rotateX"], col["root_rotateY"], col["root_rotateZ"]]])
    quat = euler_xyz_to_quat_xyzw(rot[:, 0], rot[:, 1], rot[:, 2])
    q = np.radians(a[:, jcols])
    t_src = np.arange(len(a)) / SRC_FPS
    t = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / DST_FPS)
    lerp = lambda m: np.stack([np.interp(t, t_src, m[:, c]) for c in range(m.shape[1])], axis=1)
    qq = lerp(quat)
    qq /= np.linalg.norm(qq, axis=1, keepdims=True)
    return np.concatenate([lerp(pos), qq, lerp(q)], axis=1)


def trim_push_contact(min_s: float = 1.0) -> None:
    """push_box -> push_box_contact: only the stretches with both arms reaching forward (shoulder pitch < -0.6 rad
    on both sides), i.e. the hands on the box, without the walk-up and set-down."""
    src, dst = os.path.join(DST, "push_box"), os.path.join(DST, "push_box_contact")
    if not os.path.isdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    ls, rs = 7 + JOINTS.index("left_shoulder_pitch"), 7 + JOINTS.index("right_shoulder_pitch")
    n = 0
    for f in sorted(os.listdir(src)):
        a = np.loadtxt(os.path.join(src, f), delimiter=",")
        on = (a[:, ls] < -0.6) & (a[:, rs] < -0.6)
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for k, (i, j) in enumerate(zip(edges[::2], edges[1::2])):
            if j - i >= min_s * DST_FPS:
                np.savetxt(os.path.join(dst, f"{f[:-4]}_seg{k}.csv"), a[i:j], delimiter=",", fmt="%.6f")
                n += 1
    print(f"push contact segments: {n} -> {os.path.normpath(dst)}")


def main() -> int:
    n = 0
    with open(os.path.join(SRC, "selection.csv")) as f:
        for r in csv.DictReader(f):
            src = os.path.join(SRC, r["g1_path"])
            if not os.path.exists(src):
                print(f"missing {src}", file=sys.stderr)
                continue
            out_dir = os.path.join(DST, r["group"])
            os.makedirs(out_dir, exist_ok=True)
            np.savetxt(os.path.join(out_dir, r["move_name"] + ".csv"), convert(src), delimiter=",", fmt="%.6f")
            n += 1
    print(f"converted {n} clips -> {os.path.normpath(DST)}")
    trim_push_contact()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
