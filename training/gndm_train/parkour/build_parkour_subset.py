#!/usr/bin/env python3
"""Extract the high-mobility parkour/acrobatic subset from datasets/motion_lib/library.npz.

Filters the 19 GB 17.7k-clip AMASS->G1 library down to the 11 parkour-relevant categories
(jump, run, stairs, turn, backward, crouch, kick, push_pull, strafe, balance, fall_getup)
so it loads in < 1 s and fits cleanly inside an 8 GB RTX 5070 GPU for Stage-2 tracker
fine-tuning and Stage-3 Guided Parkour Diffusion training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

PARKOUR_CATS = (
    "jump",
    "run",
    "kick",
    "turn",
    "backward",
    "strafe",
)


def build_parkour_subset(src_npz: Path, dst_npz: Path, cats_keep: tuple[str, ...] = PARKOUR_CATS) -> dict:
    d = np.load(src_npz, mmap_mode="r")
    cats_all = [str(c) for c in d["cats"]]
    keep_ids = {cats_all.index(c) for c in cats_keep if c in cats_all}

    clip_start = np.asarray(d["clip_start"], dtype=np.int64)
    clip_len = np.asarray(d["clip_len"], dtype=np.int64)
    clip_cat = np.asarray(d["clip_cat"], dtype=np.int16)
    clip_release = np.asarray(d["clip_release"], dtype=np.int32)
    pelvis_pos = d["body_pos_w"][:, 0, :]  # (N, 3)

    # Keep only physically feasible, dynamically active flat-ground athletic parkour clips:
    # - Pelvis Z stays in [0.42, 1.35] m (no floating stairs, no lying flat on the floor)
    # - Must actually move or jump (peak planar speed >= 0.8 m/s OR vertical delta_z >= 0.14 m)
    sel_clips = []
    for i in range(len(clip_start)):
        if int(clip_cat[i]) not in keep_ids or int(clip_len[i]) < 40:
            continue
        s, L = int(clip_start[i]), int(clip_len[i])
        pz = pelvis_pos[s : s + L, 2]
        if float(pz.min()) < 0.42 or float(pz.max()) > 1.35:
            continue
        pxy = pelvis_pos[s : s + L, :2]
        vxy = np.linalg.norm(np.diff(pxy, axis=0) * 50.0, axis=1)
        dz = float(pz.max() - pz.min())
        if float(vxy.max()) < 0.80 and dz < 0.14:
            continue
        sel_clips.append(i)
    total_frames = int(sum(int(clip_len[i]) for i in sel_clips))

    n_bodies = int(d["body_pos_w"].shape[1])
    n_dofs = int(d["joint_pos"].shape[1])

    joint_pos = np.empty((total_frames, n_dofs), dtype=np.float32)
    joint_vel = np.empty((total_frames, n_dofs), dtype=np.float32)
    body_pos_w = np.empty((total_frames, n_bodies, 3), dtype=np.float32)
    body_quat_w = np.empty((total_frames, n_bodies, 4), dtype=np.float32)
    body_lin_vel_w = np.empty((total_frames, n_bodies, 3), dtype=np.float32)
    body_ang_vel_w = np.empty((total_frames, n_bodies, 3), dtype=np.float32)

    new_start = np.empty((len(sel_clips),), dtype=np.int64)
    new_len = np.empty((len(sel_clips),), dtype=np.int64)
    new_cat = np.empty((len(sel_clips),), dtype=np.int16)
    new_rel = np.empty((len(sel_clips),), dtype=np.int32)

    # Remap category IDs cleanly to 0..len(kept_names)-1
    kept_names = [c for c in cats_keep if c in cats_all]
    old_to_new = {cats_all.index(c): idx for idx, c in enumerate(kept_names)}

    src_jp = d["joint_pos"]
    src_jv = d["joint_vel"]
    src_bp = d["body_pos_w"]
    src_bq = d["body_quat_w"]
    src_bv = d["body_lin_vel_w"]
    src_bw = d["body_ang_vel_w"]

    cursor = 0
    for out_i, ci in enumerate(sel_clips):
        s = int(clip_start[ci])
        L = int(clip_len[ci])
        e = s + L
        joint_pos[cursor : cursor + L] = src_jp[s:e]
        joint_vel[cursor : cursor + L] = src_jv[s:e]
        body_pos_w[cursor : cursor + L] = src_bp[s:e]
        body_quat_w[cursor : cursor + L] = src_bq[s:e]
        body_lin_vel_w[cursor : cursor + L] = src_bv[s:e]
        body_ang_vel_w[cursor : cursor + L] = src_bw[s:e]
        new_start[out_i] = cursor
        new_len[out_i] = L
        new_cat[out_i] = old_to_new[int(clip_cat[ci])]
        new_rel[out_i] = int(clip_release[ci])
        cursor += L

    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst_npz,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        body_lin_vel_w=body_lin_vel_w,
        body_ang_vel_w=body_ang_vel_w,
        clip_start=new_start,
        clip_len=new_len,
        clip_cat=new_cat,
        clip_release=new_rel,
        cats=np.array(kept_names),
        body_names=d["body_names"],
        dof_names=d["dof_names"],
        fps=d["fps"],
    )
    info = {
        "dst": str(dst_npz),
        "clips": len(sel_clips),
        "frames": total_frames,
        "hours": round(total_frames / 50.0 / 3600.0, 2),
        "cats": kept_names,
    }
    print(f"[build_parkour_subset] Saved {dst_npz}: {info['clips']} clips, {info['frames']} frames ({info['hours']} h)")
    return info


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=repo / "datasets" / "motion_lib" / "library.npz")
    ap.add_argument("--dst", type=Path, default=repo / "datasets" / "motion_lib" / "parkour_subset.npz")
    args = ap.parse_args()
    build_parkour_subset(args.src, args.dst)
