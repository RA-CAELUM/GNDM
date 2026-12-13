#!/usr/bin/env python3
"""Convert `sim/assets/Low-Poly_M4a1 (Copy 1).usdz/scene.usdc` into MuJoCo-ready OBJ meshes.

Applies a proper (det = +1) 3D rotation from the raw Sketchfab USD frame to standard
robotics frame:
  +X : forward (toward muzzle)
  +Y : left
  +Z : up (toward top rail / optics)
and shifts the mesh origin (0, 0, 0) to the center of the pistol grip so attaching
the rifle to a humanoid's right palm requires minimal offset tweaking.

Outputs per-material OBJ files + `manifest.json` into `sim/assets/m4a1/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "sim" / "assets" / "Low-Poly_M4a1 (Copy 1).usdz" / "scene.usdc"
DEFAULT_OUTPUT = REPO_ROOT / "sim" / "assets" / "m4a1"


def _triangulate_faces(face_counts: np.ndarray, face_indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate arbitrary polygon faces into (N, 3) triangle indices."""
    tris: list[tuple[int, int, int]] = []
    offset = 0
    for count in face_counts:
        c = int(count)
        if c >= 3:
            v0 = int(face_indices[offset])
            for k in range(1, c - 1):
                tris.append((v0, int(face_indices[offset + k]), int(face_indices[offset + k + 1])))
        offset += c
    return np.asarray(tris, dtype=np.int32)


def _write_obj(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = [f"# Exported from M4A1 USDC ({len(verts)} verts, {len(tris)} tris)\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for t in tris:
        lines.append(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def convert(
    usdc_path: Path,
    out_dir: Path,
    target_length: float = 0.74,
    grip_frac_from_stock: float = 0.315,
    grip_z_offset: float = -0.042,
) -> dict:
    stage = Usd.Stage.Open(str(usdc_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usdc_path}")

    xcache = UsdGeom.XformCache()
    raw_meshes: list[dict] = []

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts_attr = mesh.GetPointsAttr().Get()
        fvc_attr = mesh.GetFaceVertexCountsAttr().Get()
        fvi_attr = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts_attr or not fvc_attr or not fvi_attr:
            continue

        pts = np.asarray(pts_attr, dtype=np.float64)
        xf = np.asarray(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pts_w = (np.hstack([pts, np.ones((len(pts), 1))]) @ xf)[:, :3]
        tris = _triangulate_faces(np.asarray(fvc_attr), np.asarray(fvi_attr))

        # Proper rotation (det = +1): raw (-Y=muzzle, -Z=up, -X=left) -> (+X=muzzle, +Y=left, +Z=up)
        pts_rot = np.column_stack([-pts_w[:, 1], -pts_w[:, 0], -pts_w[:, 2]])

        # Extract diffuse color from bound USD material (brightened slightly for dark metal legibility)
        rgba = [0.16, 0.17, 0.19, 1.0]
        binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if binding:
            for child in binding.GetPrim().GetChildren():
                inp = UsdShade.Shader(child).GetInput("diffuseColor")
                if inp and inp.Get() is not None:
                    c = [float(x) for x in inp.Get()]
                    # Lift very dark Sketchfab PBR metals slightly so silhouette is clear in MuJoCo
                    rgba = [min(1.0, max(0.08, x * 1.4 + 0.06)) for x in c] + [1.0]
                    break

        raw_meshes.append({"name": prim.GetName(), "verts": pts_rot, "tris": tris, "rgba": rgba})

    if not raw_meshes:
        raise RuntimeError(f"No UsdGeom.Mesh prims found in {usdc_path}")

    all_verts = np.vstack([m["verts"] for m in raw_meshes])
    bmin = all_verts.min(axis=0)
    bmax = all_verts.max(axis=0)
    raw_len = float(bmax[0] - bmin[0])
    scale = target_length / raw_len

    # Center Y (left/right), normalize length along X, then shift origin to pistol grip!
    scaled_all = (all_verts - 0.5 * (bmin + bmax)) * scale
    smin = scaled_all.min(axis=0)
    smax = scaled_all.max(axis=0)

    # Pistol grip lies ~31.5% forward from the buttstock end (smin[0]) and below receiver center
    grip_x = float(smin[0] + grip_frac_from_stock * (smax[0] - smin[0]))
    grip_y = 0.0
    grip_z = float(grip_z_offset)
    origin_shift = np.array([grip_x, grip_y, grip_z], dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale part OBJs
    for old in out_dir.glob("m4a1_part_*.obj"):
        old.unlink()

    parts_meta = []
    combined_verts = []
    for idx, m in enumerate(raw_meshes):
        v = (m["verts"] - 0.5 * (bmin + bmax)) * scale - origin_shift
        combined_verts.append(v)
        fname = f"m4a1_part_{idx:02d}.obj"
        _write_obj(out_dir / fname, v, m["tris"])
        parts_meta.append(
            {
                "name": f"m4a1_part_{idx:02d}",
                "source_prim": m["name"],
                "file": fname,
                "rgba": [round(x, 4) for x in m["rgba"]],
                "n_verts": int(len(v)),
                "n_tris": int(len(m["tris"])),
            }
        )

    cat = np.vstack(combined_verts)
    manifest = {
        "source": str(usdc_path.relative_to(REPO_ROOT)),
        "target_length_m": target_length,
        "bbox_min": [round(float(x), 4) for x in cat.min(axis=0)],
        "bbox_max": [round(float(x), 4) for x in cat.max(axis=0)],
        "landmarks": {
            "grip": [0.0, 0.0, 0.0],
            "foregrip": [round(float(cat[:, 0].min() + 0.62 * target_length), 4), 0.0, 0.045],
            "muzzle": [round(float(cat[:, 0].max()), 4), 0.0, 0.078],
            "stock": [round(float(cat[:, 0].min()), 4), 0.0, 0.065],
        },
        "parts": parts_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Exported {len(parts_meta)} OBJ parts to {out_dir}")
    print(f"     Length={target_length:.3f} m | bbox_min={manifest['bbox_min']} | bbox_max={manifest['bbox_max']}")
    print(f"     Landmarks: {manifest['landmarks']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert M4A1 USDC rifle to MuJoCo OBJ meshes.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--length", type=float, default=0.74, help="Total rifle length in meters (default: 0.74 for G1)")
    args = parser.parse_args()
    convert(args.input, args.output_dir, target_length=args.length)


if __name__ == "__main__":
    main()
