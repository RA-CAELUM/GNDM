"""Download a GNDM-relevant subset of AMASS retargeted to the Unitree G1 and convert it to the LAFAN1-G1 CSV layout.

  .venv_train/bin/python training/scripts/mocap/fetch_amass_g1.py [--out datasets/amass_g1] [--cap walk=300 ...]

Source: huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1 (IsaacLab AMP npz, 30 FPS, G1 joint
order; retarget from fleaven/Retargeted_AMASS_for_robotics). Licence: the retargeted data is CC BY 4.0; the
underlying AMASS motion capture is for NON-COMMERCIAL research only (amass.is.tue.mpg.de licence).

Clips are picked by keywords in their file names (categories below), spread evenly across the AMASS sub-datasets,
capped per category. Output: <out>/<category>/<subset>__<subject>__<clip>.csv (30 FPS, 36 columns: root xyz, root quat
x y z w, 29 joints in amp_style.CSV_JOINTS order) + <out>/manifest.json. Re-running skips finished clips.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import os
import re
import urllib.request

import numpy as np

REPO = "ember-lab-berkeley/AMASS_Retargeted_for_G1"
API = f"https://huggingface.co/api/datasets/{REPO}"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
CSV_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# category -> (file-name regex, default cap). First match wins, so specific skills come before generic gaits.
CATEGORIES = {
    "kick":       (r"kick", 266),
    "fall_getup": (r"fall|get.?up|stand.?up|lie.?down|lying|getting.?up", 100),
    "crouch":     (r"crouch|squat|kneel|crawl|duck|prone", 174),
    "strafe":     (r"side.?step|strafe|sideways|lateral|side_?walk|walk.?side", 100),
    "backward":   (r"backward|back.?walk|walk.?back|backwards|retreat", 156),
    "turn":       (r"turn|pivot", 250),
    "stairs":     (r"stair|step.?up|steps|climb", 199),
    "jump":       (r"jump|hop|leap", 200),
    "push":       (r"push|shove", 150),
    "run":        (r"run|jog|sprint", 300),
    "walk":       (r"walk", 300),
}


def list_files() -> list[str]:
    with urllib.request.urlopen(API, timeout=60) as r:
        sib = json.load(r)["siblings"]
    return sorted(s["rfilename"] for s in sib if s["rfilename"].endswith(".npz"))


def categorize(files: list[str], caps: dict[str, int]) -> dict[str, list[str]]:
    by_cat: dict[str, dict[str, list[str]]] = {c: {} for c in CATEGORIES}
    for f in files:
        name = f.lower().split("/", 2)[-1]
        for c, (rx, _) in CATEGORIES.items():
            if re.search(rx, name):
                by_cat[c].setdefault(f.split("/")[1], []).append(f)
                break
    out = {}
    for c, subsets in by_cat.items():
        cap = caps[c]
        pick: list[str] = []
        # round-robin over sub-datasets so one large source (KIT, CMU) does not dominate a category
        queues = [list(v) for _, v in sorted(subsets.items())]
        while len(pick) < cap and any(queues):
            for q in queues:
                if q and len(pick) < cap:
                    pick.append(q.pop(0))
        out[c] = pick
    return out


def convert(npz_bytes: bytes) -> tuple[np.ndarray, dict]:
    z = np.load(io.BytesIO(npz_bytes))
    names = [str(n) for n in z["dof_names"]]
    q = z["dof_positions"][:, [names.index(j) for j in CSV_JOINTS]]
    pos = z["body_positions"][:, 0]
    rot = z["body_rotations"][:, 0]                  # IsaacLab convention: w x y z
    # sanity: with w-first, the pelvis z axis should point up for most of a clip (fall clips excepted)
    w, x, y, zz = rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]
    up_z = 1 - 2 * (x * x + y * y)
    out = np.concatenate([pos, np.stack([x, y, zz, w], axis=1), q], axis=1)
    fps = float(np.asarray(z["fps"]).reshape(-1)[0])
    return out, {"frames": int(out.shape[0]), "fps": fps, "upright_frac": round(float(np.mean(up_z > 0.7)), 3)}


def clip_rel(cat: str, parts: list[str], stem: str) -> str:
    """<cat>/<subset>__<subject>__<clip>.csv -- the subject folder keeps same-named clips of different
    performers (e.g. BMLrub 0016_kicking1) from overwriting each other."""
    safe = lambda x: re.sub(r"[^A-Za-z0-9_.-]+", "_", x)  # noqa: E731
    return os.path.join(cat, "__".join([parts[1], *(safe(x) for x in parts[2:-1]), safe(stem)]) + ".csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets", "amass_g1"))
    ap.add_argument("--cap", nargs="*", default=[], help="per-category caps, e.g. walk=500 kick=0")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    caps = {c: v[1] for c, v in CATEGORIES.items()}
    for kv in a.cap:
        k, v = kv.split("=")
        caps[k] = int(v)
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    picks = categorize(list_files(), caps)
    jobs = []
    for c, fs in picks.items():
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
        for f in fs:
            parts = f.split("/")
            stem = re.sub(r"_poses_\d+_jpos|_stageii.*_jpos|_jpos", "", parts[-1][:-4])
            rel = clip_rel(c, parts, stem)
            if rel in manifest and os.path.exists(os.path.join(out_dir, rel)):
                continue
            jobs.append((c, f, rel))
    print(f"[amass_g1] {sum(len(v) for v in picks.values())} clips selected, {len(jobs)} to fetch")

    def work(job):
        c, f, rel = job
        with urllib.request.urlopen(RAW + urllib.request.quote(f), timeout=120) as r:
            data = r.read()
        arr, info = convert(data)
        np.savetxt(os.path.join(out_dir, rel), arr, delimiter=",", fmt="%.6f")
        return rel, dict(info, category=c, source=f)

    done = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for fut in cf.as_completed([ex.submit(work, j) for j in jobs]):
            try:
                rel, info = fut.result()
                manifest[rel] = info
            except Exception as e:  # noqa: BLE001 -- one bad clip must not stop the batch
                print(f"[amass_g1] failed: {e}")
            done += 1
            if done % 100 == 0:
                print(f"[amass_g1] {done}/{len(jobs)}")
                json.dump(manifest, open(mpath, "w"), indent=0)
    json.dump(manifest, open(mpath, "w"), indent=0)
    per = {c: sum(1 for v in manifest.values() if v["category"] == c) for c in CATEGORIES}
    print(f"[amass_g1] done: {len(manifest)} clips {per}")


if __name__ == "__main__":
    main()
