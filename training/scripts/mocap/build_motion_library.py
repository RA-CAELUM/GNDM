#!/usr/bin/env python3
"""Build the whole-body motion library for the general motion tracker (GNDM-Tracking-AllMotions-G1).

Source: ember-lab-berkeley/AMASS_Retargeted_for_G1 on Hugging Face (all 17.7k AMASS clips retargeted to the 29-DOF
Unitree G1, 30 FPS, joint + 30-body kinematics). Every clip is kept; each gets a category from its file name
(first matching regex, else "other"). Clips are resampled to the tracker's 50 Hz control rate (linear for positions
/ joints, normalised-lerp for quaternions; velocities recomputed by finite differences) and packed into one file:

  datasets/motion_lib/library.npz    joint_pos/joint_vel [F, 29], body_pos_w/body_quat_w/body_lin_vel_w/
                                     body_ang_vel_w [F, 30, ...], clip_start/clip_len [C], clip_cat [C], cats, body_names
  datasets/motion_lib/manifest.json  per clip: source file, category, frames, seconds, throw release frame

Throw clips get a release frame (peak right-hand speed) used by the placeholder sphere in the tracking task.

  python training/scripts/mocap/build_motion_library.py                 # everything (~4 GB download, cached)
  python training/scripts/mocap/build_motion_library.py --limit 200     # quick subset for smoke tests
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = "ember-lab-berkeley/AMASS_Retargeted_for_G1"
API = f"https://huggingface.co/api/datasets/{REPO}"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
ROOT = Path(__file__).resolve().parents[3]
OUT_HZ = 50.0

# category -> file-name regex; first match wins (specific skills before generic gaits)
CATEGORIES = (
    ("throw", r"throw|toss|catch|pitch|bowl"),
    ("pick_lift", r"pick|lift|grab|reach|take|place|put"),
    ("kick", r"kick"),
    ("punch", r"punch|box|jab|hook|uppercut|fight|martial|karate|kung"),
    ("fall_getup", r"fall|get.?up|lie.?down|lying|getting.?up|lietocrouch"),
    ("sit", r"sit|chair|stand.?up|bench"),
    ("crouch", r"crouch|squat|kneel|crawl|duck|prone"),
    ("push_pull", r"push|shove|pull|drag"),
    ("door", r"open|door|close"),
    ("dance", r"danc|salsa|waltz|ballet|jive"),
    ("stairs", r"stair|step.?up|steps|climb"),
    ("jump", r"jump|hop|leap|skip"),
    ("strafe", r"side.?step|strafe|sideways|lateral|side_?walk|walk.?side"),
    ("backward", r"backward|back.?walk|walk.?back|backwards|retreat"),
    ("turn", r"turn|pivot|spin"),
    ("run", r"run|jog|sprint"),
    ("walk", r"walk|stroll|march|step"),
    ("balance", r"balanc|stand|idle|wait|t.?pose"),
)
CAT_NAMES = tuple(c for c, _ in CATEGORIES) + ("other",)


def clip_label(rel: str) -> str:
    """Subject dir + clip name without the retargeting suffixes (every file ends in _poses_<fps>_jpos.npz)."""
    parts = rel.split("/")
    name = re.sub(r"(_stageii)?(_poses)?(_\d+)?(_jpos)?\.npz$", "", parts[-1].lower())
    return "/".join(p.lower() for p in parts[-3:-1]) + "/" + name


def categorize(rel: str) -> str:
    name = clip_label(rel)
    for cat, rx in CATEGORIES:
        if re.search(rx, name):
            return cat
    return "other"


def _auth() -> dict[str, str]:
    """Hugging Face token (raises the anonymous rate limit): $HF_TOKEN or ~/.cache/huggingface/token."""
    tok = os.environ.get("HF_TOKEN", "")
    p = Path.home() / ".cache" / "huggingface" / "token"
    if not tok and p.exists():
        tok = p.read_text().strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def list_files() -> list[str]:
    with urllib.request.urlopen(urllib.request.Request(API, headers=_auth()), timeout=120) as r:
        sib = json.load(r)["siblings"]
    return sorted(s["rfilename"] for s in sib if s["rfilename"].endswith(".npz"))


def fetch(rel: str, cache: Path) -> Path:
    dst = cache / rel
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(10):  # Hugging Face rate-limits bursts (HTTP 429): back off and retry
        try:
            req = urllib.request.Request(RAW + rel, headers=_auth())
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fo:
                fo.write(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 9:
                raise
            time.sleep(min(120.0, 2.0 * 2 ** attempt) * (0.5 + random.random()))
    os.replace(tmp, dst)
    return dst


def _nlerp(q0: np.ndarray, q1: np.ndarray, a: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    q = q0 * (1 - a) + q1 * a
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _quat_to_rotvec_rate(q: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity from consecutive wxyz quaternions (finite difference)."""
    w = np.zeros(q.shape[:-1] + (3,), dtype=np.float32)
    q0, q1 = q[:-1], q[1:]
    # dq = q1 * conj(q0)
    w0, x0, y0, z0 = q0[..., 0], -q0[..., 1], -q0[..., 2], -q0[..., 3]
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dw = w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0
    dx = w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0
    dy = w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0
    dz = w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0
    sign = np.where(dw < 0, -1.0, 1.0)
    v = np.stack([dx, dy, dz], -1) * sign[..., None]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s[..., 0], np.abs(dw))[..., None]
    axis = np.divide(v, s, out=np.zeros_like(v), where=s > 1e-9)
    w[:-1] = axis * ang / dt
    w[-1] = w[-2] if len(w) > 1 else 0
    return w


def resample(d: dict, out_hz: float = OUT_HZ) -> dict:
    src_hz = float(np.asarray(d["fps"]).reshape(-1)[0])
    n = d["dof_positions"].shape[0]
    dur = (n - 1) / src_hz
    m = max(2, int(np.floor(dur * out_hz)) + 1)
    t = np.arange(m) / out_hz * src_hz
    i0 = np.clip(np.floor(t).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    a = (t - i0).astype(np.float32)
    lerp = lambda x: x[i0] * (1 - a.reshape((-1,) + (1,) * (x.ndim - 1))) + x[i1] * a.reshape((-1,) + (1,) * (x.ndim - 1))
    jp = lerp(d["dof_positions"]).astype(np.float32)
    bp = lerp(d["body_positions"]).astype(np.float32)
    bq = _nlerp(d["body_rotations"][i0], d["body_rotations"][i1], a[:, None, None]).astype(np.float32)
    dt = 1.0 / out_hz
    jv = np.gradient(jp, dt, axis=0).astype(np.float32)
    bv = np.gradient(bp, dt, axis=0).astype(np.float32)
    bw = _quat_to_rotvec_rate(bq, dt)
    return {"joint_pos": jp, "joint_vel": jv, "body_pos_w": bp, "body_quat_w": bq, "body_lin_vel_w": bv,
            "body_ang_vel_w": bw}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "motion_lib")
    ap.add_argument("--cache", type=Path, default=ROOT / "datasets" / ".cache" / "amass_g1_npz")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips per category (0 = all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-seconds", type=float, default=0.5)
    args = ap.parse_args()

    files = list_files()
    by_cat: dict[str, list[str]] = {c: [] for c in CAT_NAMES}
    for f in files:
        by_cat[categorize(f)].append(f)
    if args.limit:
        by_cat = {c: v[: args.limit] for c, v in by_cat.items()}
    sel = [f for c in CAT_NAMES for f in by_cat[c]]
    print(f"[motion_lib] {len(files)} clips listed, {len(sel)} selected:",
          {c: len(v) for c, v in by_cat.items() if v})

    args.cache.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, f, args.cache): f for f in sel}
        for k, fu in enumerate(cf.as_completed(futs), 1):
            f = futs[fu]
            try:
                paths[f] = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f"[motion_lib] download failed {f}: {e}")
            if k % 1000 == 0:
                print(f"[motion_lib] downloaded {k}/{len(sel)}")

    chunks: dict[str, list[np.ndarray]] = {k: [] for k in
                                           ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
                                            "body_ang_vel_w")}
    manifest, starts, lens, cats = [], [], [], []
    body_names = dof_names = None
    total = 0
    for f in sel:
        if f not in paths:
            continue
        try:
            with np.load(paths[f]) as z:
                d = {k: z[k] for k in z.files}
        except Exception as e:  # noqa: BLE001
            print(f"[motion_lib] unreadable {f}: {e}")
            continue
        if body_names is None:
            body_names = [str(x) for x in d["body_names"]]
            dof_names = [str(x) for x in d["dof_names"]]
        elif [str(x) for x in d["body_names"]] != body_names or [str(x) for x in d["dof_names"]] != dof_names:
            print(f"[motion_lib] skip {f}: different body / joint order")
            continue
        r = resample(d)
        n = r["joint_pos"].shape[0]
        if n / OUT_HZ < args.min_seconds or not np.all(np.isfinite(r["body_pos_w"])):
            continue
        cat = categorize(f)
        entry = {"file": f, "category": cat, "frames": n, "seconds": round(n / OUT_HZ, 2)}
        if cat == "throw":
            rh = body_names.index("right_wrist_yaw_link")
            speed = np.linalg.norm(r["body_lin_vel_w"][:, rh], axis=-1)
            entry["release_frame"] = int(np.argmax(speed))
        for k in chunks:
            chunks[k].append(r[k])
        starts.append(total)
        lens.append(n)
        cats.append(CAT_NAMES.index(cat))
        manifest.append(entry)
        total += n

    args.out.mkdir(parents=True, exist_ok=True)
    release = np.array([e.get("release_frame", -1) for e in manifest], dtype=np.int32)
    np.savez(args.out / "library.npz", **{k: np.concatenate(v, 0) for k, v in chunks.items()},
             clip_start=np.array(starts, dtype=np.int64), clip_len=np.array(lens, dtype=np.int64),
             clip_cat=np.array(cats, dtype=np.int16), clip_release=release, cats=np.array(CAT_NAMES),
             body_names=np.array(body_names), dof_names=np.array(dof_names), fps=np.array([OUT_HZ]))
    per = {c: sum(1 for e in manifest if e["category"] == c) for c in CAT_NAMES}
    hours = {c: round(sum(e["seconds"] for e in manifest if e["category"] == c) / 3600, 2) for c in CAT_NAMES}
    (args.out / "manifest.json").write_text(json.dumps(
        {"source": REPO, "hz": OUT_HZ, "clips": len(manifest), "frames": total, "per_category": per,
         "hours_per_category": hours, "entries": manifest}, indent=1))
    print(f"[motion_lib] {len(manifest)} clips, {total} frames ({total / OUT_HZ / 3600:.1f} h) -> {args.out}")
    print("[motion_lib] per category:", per)


if __name__ == "__main__":
    main()
