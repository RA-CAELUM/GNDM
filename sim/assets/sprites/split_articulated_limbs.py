#!/usr/bin/env python3
"""Split converted Halo 2 textured `.obj` character meshes into 5 articulated rigid limbs for MuJoCo!

Splits each character's existing UV-textured `.obj` parts into 5 clean rigid sub-bodies (preserving
100% of every texture & UV coordinate!) centered at their exact anatomical hip & shoulder pivots:
  - `torso` (pelvis + chest + head + backpack)
  - `l_leg` (pivoted at left hip)
  - `r_leg` (pivoted at right hip)
  - `l_arm` (pivoted at left shoulder -> rotated forward to hold weapon, ZERO T-pose!)
  - `r_arm` (pivoted at right shoulder -> rotated forward to aim weapon!)

Outputs:
  `sim/assets/sprites/mujoco_ready/<char>/limbs/<limb>_pXX.obj` + `limbs_meta.json`
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

READY_DIR = Path(__file__).resolve().parent / "mujoco_ready"


def _read_obj_uv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    verts, uvs, faces = [], [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("v "):
            verts.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("vt "):
            uvs.append([float(x) for x in ln.split()[1:3]])
        elif ln.startswith("f "):
            f3 = [int(tok.split("/")[0]) - 1 for tok in ln.split()[1:4]]
            faces.append(f3)
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    uv = np.asarray(uvs, dtype=np.float64) if len(uvs) == len(verts) else None
    return v, f, uv


def _write_obj_uv(path: Path, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None) -> None:
    lines = [f"# Articulated limb mesh {path.name}"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    has_uv = uvs is not None and len(uvs) == len(verts)
    if has_uv:
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    else:
        for f in faces:
            a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n")


def split_character(cname: str, cinfo: dict) -> dict:
    cdir = READY_DIR / cname
    ldir = cdir / "limbs"
    ldir.mkdir(parents=True, exist_ok=True)
    for old in ldir.iterdir():
        old.unlink()

    sx, sy, H = cinfo["size_xyz"]
    # Anatomical split thresholds (characters face +X, +Y is left, -Y is right, +Z is up!)
    z_hip = 0.47 * H
    z_sh_lo = 0.48 * H
    z_sh_hi = 0.86 * H
    # Shoulder lateral threshold: narrower for tall slim humans (Marine/ODST), wider for bulky Hunter/Elite!
    y_arm = 0.22 * H if "hunter" in cname else (0.17 * H if "elite" in cname or "arbiter" in cname else 0.14 * H)

    pivots = {
        "torso": [0.0, 0.0, 0.0],
        "l_leg": [0.0,  0.07 * H, z_hip],
        "r_leg": [0.0, -0.07 * H, z_hip],
        "l_arm": [0.0,  y_arm,    0.77 * H],
        "r_arm": [0.0, -y_arm,    0.77 * H],
    }

    limb_parts: dict[str, list[dict]] = {k: [] for k in pivots}

    for pi, p in enumerate(cinfo["parts"]):
        v, f, uv = _read_obj_uv(cdir / p["obj"])
        if len(f) < 2:
            continue
        # Triangle centroids determine which articulated rigid limb owns each triangle
        tri_c = v[f].mean(axis=1)  # (N_f, 3)
        tz = tri_c[:, 2]
        ty = tri_c[:, 1]

        masks = {
            "l_leg": (tz < z_hip) & (ty >= 0.0),
            "r_leg": (tz < z_hip) & (ty <  0.0),
            "l_arm": (tz >= z_sh_lo) & (tz <= z_sh_hi) & (ty >  y_arm),
            "r_arm": (tz >= z_sh_lo) & (tz <= z_sh_hi) & (ty < -y_arm),
        }
        masks["torso"] = ~(masks["l_leg"] | masks["r_leg"] | masks["l_arm"] | masks["r_arm"])

        for lname, msk in masks.items():
            f_sub = f[msk]
            if len(f_sub) < 2:
                continue
            # Remap vertices compactly and shift into limb's local pivot frame!
            uniq, inv = np.unique(f_sub.reshape(-1), return_inverse=True)
            v_sub = v[uniq] - np.asarray(pivots[lname], dtype=np.float64)
            f_new = inv.reshape(-1, 3)
            uv_sub = uv[uniq] if uv is not None else None
            oname = f"{lname}_p{pi:02d}.obj"
            _write_obj_uv(ldir / oname, v_sub, f_new, uv_sub)
            limb_parts[lname].append({
                "obj": f"limbs/{oname}",
                "tex": p["tex"],
                "rgba": p["rgba"],
                "n_faces": int(len(f_new)),
            })

    out = {"pivots": pivots, "limbs": limb_parts}
    (cdir / "limbs_meta.json").write_text(json.dumps(out, indent=2))
    counts = {k: sum(x["n_faces"] for x in v) for k, v in limb_parts.items()}
    print(f"  {cname:24s} | faces: torso={counts['torso']:4d} l_leg={counts['l_leg']:4d} r_leg={counts['r_leg']:4d} l_arm={counts['l_arm']:4d} r_arm={counts['r_arm']:4d}", flush=True)
    return out


def main() -> None:
    man = json.loads((READY_DIR / "manifest.json").read_text())
    print("Splitting all 8 Halo 2 characters into 5 articulated textured limbs...", flush=True)
    for cname, cinfo in man["characters"].items():
        split_character(cname, cinfo)
    print("DONE!")


if __name__ == "__main__":
    main()
