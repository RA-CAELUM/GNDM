#!/usr/bin/env python3
"""Select a focused 30-clip dynamic parkour core pack from parkour_subset.npz.

Picks the cleanest, most athletic flat-ground clips (10 jump, 10 run, 6 kick, 4 turn/backward)
so 1,024 envs on a local RTX 5070 give ~34 envs per clip for rapid convergence proof before
scaling to the full 985-clip parkour library on H100.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np


def build_core30(src_npz: Path, dst_npz: Path) -> None:
    d = np.load(src_npz, mmap_mode="r")
    cats = [str(c) for c in d["cats"]]
    starts = np.asarray(d["clip_start"], dtype=np.int64)
    lens = np.asarray(d["clip_len"], dtype=np.int64)
    ccat = np.asarray(d["clip_cat"], dtype=np.int16)
    crel = np.asarray(d["clip_release"], dtype=np.int32)
    pel = d["body_pos_w"][:, 0, :]

    quotas = {"jump": 10, "run": 10, "kick": 6, "turn": 2, "backward": 2}
    chosen: list[int] = []

    for cname, k in quotas.items():
        if cname not in cats:
            continue
        cid = cats.index(cname)
        scored = []
        for i in range(len(starts)):
            if int(ccat[i]) != cid:
                continue
            s, L = int(starts[i]), int(lens[i])
            if L < 80 or L > 450:  # 1.6s to 9.0s crisp clips
                continue
            pz = pel[s : s + L, 2]
            pxy = pel[s : s + L, :2]
            dz = float(pz.max() - pz.min())
            vxy = np.linalg.norm(np.diff(pxy, axis=0) * 50.0, axis=1)
            # Score by vertical arc for jumps, planar speed for runs/turns, balanced for kicks
            if cname == "jump":
                score = dz * 5.0 + float(np.percentile(vxy, 90)) * 0.5
            elif cname in ("run", "backward"):
                score = float(np.percentile(vxy, 85))
            else:
                score = float(np.percentile(vxy, 85)) + dz * 2.0
            scored.append((score, i))
        scored.sort(reverse=True)
        picked = [idx for _, idx in scored[:k]]
        chosen.extend(picked)
        print(f"  {cname:10s}: picked {len(picked):2d} / {len(scored):3d} candidates (top score={scored[0][0]:.2f})" if scored else f"  {cname}: 0")

    total_frames = int(sum(int(lens[i]) for i in chosen))
    n_bodies = int(d["body_pos_w"].shape[1])
    n_dofs = int(d["joint_pos"].shape[1])

    jp = np.empty((total_frames, n_dofs), dtype=np.float32)
    jv = np.empty((total_frames, n_dofs), dtype=np.float32)
    bp = np.empty((total_frames, n_bodies, 3), dtype=np.float32)
    bq = np.empty((total_frames, n_bodies, 4), dtype=np.float32)
    bv = np.empty((total_frames, n_bodies, 3), dtype=np.float32)
    bw = np.empty((total_frames, n_bodies, 3), dtype=np.float32)
    ns = np.empty((len(chosen),), dtype=np.int64)
    nl = np.empty((len(chosen),), dtype=np.int64)
    nc = np.empty((len(chosen),), dtype=np.int16)
    nr = np.empty((len(chosen),), dtype=np.int32)

    cur = 0
    for oi, ci in enumerate(chosen):
        s, L = int(starts[ci]), int(lens[ci])
        jp[cur : cur + L] = d["joint_pos"][s : s + L]
        jv[cur : cur + L] = d["joint_vel"][s : s + L]
        bp[cur : cur + L] = d["body_pos_w"][s : s + L]
        bq[cur : cur + L] = d["body_quat_w"][s : s + L]
        bv[cur : cur + L] = d["body_lin_vel_w"][s : s + L]
        bw[cur : cur + L] = d["body_ang_vel_w"][s : s + L]
        ns[oi] = cur
        nl[oi] = L
        nc[oi] = ccat[ci]
        nr[oi] = crel[ci]
        cur += L

    np.savez(
        dst_npz,
        joint_pos=jp,
        joint_vel=jv,
        body_pos_w=bp,
        body_quat_w=bq,
        body_lin_vel_w=bv,
        body_ang_vel_w=bw,
        clip_start=ns,
        clip_len=nl,
        clip_cat=nc,
        clip_release=nr,
        cats=d["cats"],
        body_names=d["body_names"],
        dof_names=d["dof_names"],
        fps=d["fps"],
    )
    print(f"[build_core30] Saved {dst_npz}: {len(chosen)} clips, {total_frames} frames ({total_frames / 50.0:.1f} s)")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[3]
    build_core30(
        repo / "datasets" / "motion_lib" / "parkour_subset.npz",
        repo / "datasets" / "motion_lib" / "parkour_core30.npz",
    )
