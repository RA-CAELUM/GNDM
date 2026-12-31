#!/usr/bin/env python3
"""Convert Halo 2 `.glb` characters & weapons in `sim/assets/sprites/` to texture-preserved MuJoCo `.obj` + `.png`.

Preserves EVERY embedded glTF baseColor texture (and fallback baseColorFactor) by exporting
each sub-mesh with its own UV-mapped `.obj` and `.png` texture, normalized to:
  - Upright Z-up (auto-detected from glTF Y-up)
  - Feet resting flush on `z = 0.0` (characters) or centered at origin (weapons)
  - Scaled to canonical Halo 2 lore heights / lengths
  - Facing `+X` (front of character / barrel muzzle of weapon)

Outputs:
  `sim/assets/sprites/mujoco_ready/<model_stem>/part_XX.obj` + `tex_XX.png` + `manifest.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import trimesh

SPRITES_DIR = Path(__file__).resolve().parent
OUT_DIR = SPRITES_DIR / "mujoco_ready"

# Canonical Halo 2 lore heights (meters), up-axis mode, Z-yaw (deg) to face +X, and optional sub-mesh filter!
CHAR_SPECS = {
    "hunter_halo_2":        {"src": "hunter_halo_2.glb",        "height_m": 2.95, "role": "hostile",  "up": "y", "yaw_deg": 180.0, "weapon": None},
    "heretic_elite_halo_2": {"src": "heretic_elite_halo_2.glb", "height_m": 2.25, "role": "hostile",  "up": "y", "yaw_deg": 180.0, "weapon": "weaponscovenantcarbine"},
    "arbiter_halo_2":       {"src": "arbiter_halo_2.glb",       "height_m": 2.25, "role": "friendly", "up": "y", "yaw_deg": 180.0, "weapon": "weaponscovenantplasma_rifle", "exclude": ["nude"]},
    "halo_2_unsc_marine":   {
        "src": "halo_2_unsc_marine.glb", "height_m": 1.80, "role": "friendly", "up": "x", "yaw_deg": 0.0,
        "weapon": "weaponshumanbattle_rifle",
        "include": ["body:standard_marine_standard", "helmet:on_helmet_standard", "head:banks_", "packs_"],
    },
    "halo_2_sgt_johnson":   {
        "src": "halo_2_unsc_marine.glb", "height_m": 1.83, "role": "friendly", "up": "x", "yaw_deg": 0.0,
        "weapon": "weaponshumanbattle_rifle",
        "include": ["body:standard_marine_standard", "helmet:hat_hat", "head:johnson_", "packs_"],
    },
    "halo_2_odst":          {"src": "halo_2_odst.glb",          "height_m": 1.80, "role": "friendly", "up": "x", "yaw_deg":   0.0, "weapon": "weaponshumansmg"},
    "jackal_halo_2":        {"src": "jackal_halo_2.glb",        "height_m": 1.68, "role": "hostile",  "up": "y", "yaw_deg": 180.0, "weapon": "weaponscovenantplasma_pistol"},
}

WEAPON_SPECS = {
    "weaponscovenantcarbine":       {"length_m": 0.92},
    "weaponscovenantplasma_pistol": {"length_m": 0.34},
    "weaponscovenantplasma_rifle":  {"length_m": 0.62},
    "weaponshumanbattle_rifle":     {"length_m": 0.90},
    "weaponshumansmg":              {"length_m": 0.50},
    "weaponshumanshotgun":          {"length_m": 0.95},
    "weaponshumanassault_rifle":    {"length_m": 0.88},
}


def _extract_tex_and_rgba(mesh: trimesh.Trimesh, tex_out: Path) -> tuple[str | None, list[float]]:
    """Extract baseColor PIL image (if present) and base RGBA factor from a trimesh PBR material."""
    rgba = [0.75, 0.75, 0.75, 1.0]
    vis = getattr(mesh, "visual", None)
    mat = getattr(vis, "material", None) if vis is not None else None
    img = None
    if mat is not None:
        img = getattr(mat, "baseColorTexture", None)
        if img is None:
            img = getattr(mat, "image", None)
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            arr = np.asarray(bcf, dtype=np.float64).reshape(-1)
            if arr.max() > 1.5:
                arr = arr / 255.0
            if len(arr) >= 3:
                rgba = [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]) if len(arr) >= 4 else 1.0]
    if img is not None:
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        # Resize very large 4K textures down to max 1024px so MuJoCo loads fast while staying razor-sharp!
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024), Image.LANCZOS)
        img.save(tex_out)
        # When textured, use neutral white material tint so texture colors stay 100% faithful!
        return tex_out.name, [1.0, 1.0, 1.0, 1.0]
    return None, rgba


def _write_obj_uv(path: Path, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None) -> None:
    lines = [f"# MuJoCo textured mesh {path.name}"]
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


def convert_glb(
    glb_path: Path,
    target_size: float,
    is_character: bool,
    yaw_deg: float = 0.0,
    up_axis: str = "y",
    out_stem: str | None = None,
    include_substrs: list[str] | None = None,
    exclude_substrs: list[str] | None = None,
) -> dict:
    stem = out_stem or glb_path.stem
    out_sub = OUT_DIR / stem
    out_sub.mkdir(parents=True, exist_ok=True)
    for f in out_sub.iterdir():
        f.unlink()

    scene = trimesh.load(str(glb_path), force="scene")
    raw_meshes: list[trimesh.Trimesh] = []
    for node_name in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node_name]
        name_l = f"{node_name} {geom_name}".lower()
        if exclude_substrs and any(ex.lower() in name_l for ex in exclude_substrs):
            continue
        if include_substrs and not any(inc.lower() in name_l for inc in include_substrs):
            continue
        g = scene.geometry[geom_name].copy()
        g.apply_transform(tf)
        if len(g.vertices) > 0 and len(g.faces) > 0:
            raw_meshes.append(g)

    # Concatenate vertices to compute bounding box & auto-detect Y-up vs Z-up
    all_v = np.vstack([m.vertices for m in raw_meshes])
    ext = all_v.max(axis=0) - all_v.min(axis=0)

    # glTF standard is Y-up (+Y up, +Z forward). Rotate +90 deg around X -> +Z up, -Y forward.
    # For characters: if Y extent > Z extent, definitely Y-up -> rotate Rx(+90 deg).
    # Then apply `yaw_deg` around Z so character faces +X!
    if is_character:
        if up_axis == "x":
            # Mixamo X-up -> Ry(-90 deg) maps +X -> +Z (upright!)
            R_up = trimesh.transformations.rotation_matrix(math.radians(-90.0), [0, 1, 0])
        else:
            # Standard glTF Y-up -> Rx(+90 deg) maps +Y -> +Z (upright!)
            R_up = trimesh.transformations.rotation_matrix(math.radians(90.0), [1, 0, 0])
    else:
        # Halo 2 weapons have length along -Z, height along +X -> Ry(-90 deg) maps length -> +X, height -> +Z!
        R_up = trimesh.transformations.rotation_matrix(math.radians(-90.0), [0, 1, 0])

    R_yaw = trimesh.transformations.rotation_matrix(math.radians(yaw_deg), [0, 0, 1])
    T_orient = R_yaw @ R_up

    oriented_meshes = []
    for m in raw_meshes:
        mc = m.copy()
        mc.apply_transform(T_orient)
        oriented_meshes.append(mc)

    all_vo = np.vstack([m.vertices for m in oriented_meshes])
    vmin, vmax = all_vo.min(axis=0), all_vo.max(axis=0)
    ext_o = vmax - vmin

    if is_character:
        scale = target_size / max(float(ext_o[2]), 1e-6)
        cx = 0.5 * (vmin[0] + vmax[0])
        cy = 0.5 * (vmin[1] + vmax[1])
        cz = vmin[2]  # feet flush on z = 0!
    else:
        scale = target_size / max(float(ext_o.max()), 1e-6)
        cx, cy, cz = 0.5 * (vmin + vmax)

    parts_meta = []
    # Group sub-meshes by identical texture/material? Keep each sub-mesh cleanly (skip tiny <4 face debris)
    for idx, m in enumerate(oriented_meshes):
        verts = (m.vertices - np.array([cx, cy, cz])) * scale
        faces = np.asarray(m.faces, dtype=np.int32)
        if len(faces) < 2:
            continue
        uvs = None
        vis = getattr(m, "visual", None)
        if vis is not None and hasattr(vis, "uv") and vis.uv is not None and len(vis.uv) == len(verts):
            uvs = np.asarray(vis.uv, dtype=np.float64)

        obj_name = f"part_{idx:02d}.obj"
        tex_name, rgba = _extract_tex_and_rgba(m, out_sub / f"tex_{idx:02d}.png")
        _write_obj_uv(out_sub / obj_name, verts, faces, uvs)
        parts_meta.append({
            "obj": obj_name,
            "tex": tex_name,
            "rgba": rgba,
            "n_faces": int(len(faces)),
        })

    final_ext = (ext_o * scale).tolist()
    meta = {
        "stem": stem,
        "is_character": is_character,
        "size_xyz": [round(v, 3) for v in final_ext],
        "n_parts": len(parts_meta),
        "parts": parts_meta,
    }
    (out_sub / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  {stem:32s} | parts={len(parts_meta):2d} | size=({final_ext[0]:.2f}, {final_ext[1]:.2f}, {final_ext[2]:.2f})m | tex={sum(1 for p in parts_meta if p['tex'])}", flush=True)
    return meta


def convert_dae_character(dae_path: Path, out_stem: str, height_m: float, yaw_deg: float = 90.0) -> dict:
    """Parse Blender COLLADA 1.4.1 `.dae` (e.g. Halo 2 Grunt) into texture-preserved MuJoCo `.obj` + `.png`."""
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(dae_path).getroot()
    src_dir = dae_path.parent
    out_sub = OUT_DIR / out_stem
    out_sub.mkdir(parents=True, exist_ok=True)
    for f in out_sub.iterdir():
        f.unlink()

    # Map image_id -> filename, effect_id -> image_id, material_id -> image_filename
    img_map: dict[str, str] = {}
    for im in root.findall(".//c:library_images/c:image", ns):
        init = im.find("c:init_from", ns)
        if init is not None and init.text:
            img_map[im.attrib["id"]] = init.text.strip()

    eff_to_img: dict[str, str] = {}
    for eff in root.findall(".//c:library_effects/c:effect", ns):
        for np_el in eff.findall(".//c:newparam", ns):
            surf = np_el.find("c:surface/c:init_from", ns)
            if surf is not None and surf.text and surf.text.strip() in img_map:
                eff_to_img[eff.attrib["id"]] = img_map[surf.text.strip()]
                break

    mat_to_img: dict[str, str] = {}
    for mat in root.findall(".//c:library_materials/c:material", ns):
        ie = mat.find("c:instance_effect", ns)
        if ie is not None:
            eid = ie.attrib.get("url", "").lstrip("#")
            if eid in eff_to_img:
                mat_to_img[mat.attrib["id"]] = eff_to_img[eid]

    # Collect per-material triangle groups across all geometries
    raw_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, str | None]] = []
    for geom in root.findall(".//c:library_geometries/c:geometry", ns):
        mesh = geom.find("c:mesh", ns)
        if mesh is None:
            continue
        sources: dict[str, np.ndarray] = {}
        for src in mesh.findall("c:source", ns):
            fa = src.find("c:float_array", ns)
            acc = src.find(".//c:accessor", ns)
            if fa is not None and fa.text and acc is not None:
                stride = int(acc.attrib.get("stride", "3"))
                sources[src.attrib["id"]] = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, stride)

        verts_el = mesh.find("c:vertices", ns)
        pos_id = None
        if verts_el is not None:
            for inp in verts_el.findall("c:input", ns):
                if inp.attrib.get("semantic") == "POSITION":
                    pos_id = inp.attrib["source"].lstrip("#")
        if pos_id not in sources:
            continue
        v_pos = sources[pos_id]

        for tri in mesh.findall("c:triangles", ns):
            mat_sym = tri.attrib.get("material", "")
            p_el = tri.find("c:p", ns)
            if p_el is None or not p_el.text:
                continue
            inputs = tri.findall("c:input", ns)
            n_inp = max(int(inp.attrib.get("offset", "0")) for inp in inputs) + 1
            v_off = next((int(inp.attrib["offset"]) for inp in inputs if inp.attrib.get("semantic") == "VERTEX"), 0)
            uv_inp = next((inp for inp in inputs if inp.attrib.get("semantic") == "TEXCOORD"), None)
            uv_off = int(uv_inp.attrib["offset"]) if uv_inp is not None else -1
            uv_arr = sources.get(uv_inp.attrib["source"].lstrip("#")) if uv_inp is not None else None

            idx_all = np.fromstring(p_el.text, sep=" ", dtype=np.int32).reshape(-1, n_inp)
            n_tri = len(idx_all) // 3
            if n_tri < 2:
                continue
            # Expand unique (v_idx, uv_idx) pairs so UVs stay 100% exact!
            vs_out, uvs_out, fs_out = [], [], []
            pair_map: dict[tuple[int, int], int] = {}
            for t_i in range(n_tri):
                f3 = []
                for k in range(3):
                    row = idx_all[t_i * 3 + k]
                    vi = int(row[v_off])
                    ui = int(row[uv_off]) if (uv_off >= 0 and uv_arr is not None) else -1
                    key = (vi, ui)
                    if key not in pair_map:
                        pair_map[key] = len(vs_out)
                        vs_out.append(v_pos[vi])
                        if uv_arr is not None and ui >= 0:
                            uvs_out.append(uv_arr[ui][:2])
                    f3.append(pair_map[key])
                fs_out.append(f3)
            tex_file = mat_to_img.get(mat_sym)
            raw_groups.append((
                np.asarray(vs_out, dtype=np.float64),
                np.asarray(fs_out, dtype=np.int32),
                np.asarray(uvs_out, dtype=np.float64) if len(uvs_out) == len(vs_out) else None,
                tex_file,
            ))

    # Rotate around Z by `yaw_deg` so Grunt faces +X, scale to `height_m`, feet flush on z=0!
    c_y, s_y = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
    rot_groups = [(v @ Rz.T, f, uv, tf) for (v, f, uv, tf) in raw_groups]
    all_v = np.vstack([v for v, _, _, _ in rot_groups])
    vmin, vmax = all_v.min(axis=0), all_v.max(axis=0)
    ext = vmax - vmin
    scale = height_m / max(float(ext[2]), 1e-6)
    origin = np.array([0.5 * (vmin[0] + vmax[0]), 0.5 * (vmin[1] + vmax[1]), vmin[2]])

    parts_meta = []
    for idx, (v, f, uv, tf) in enumerate(rot_groups):
        vs = (v - origin) * scale
        obj_name = f"part_{idx:02d}.obj"
        _write_obj_uv(out_sub / obj_name, vs, f, uv)
        tex_name = None
        if tf and (src_dir / tf).exists():
            tex_name = f"tex_{idx:02d}.png"
            Image.open(src_dir / tf).convert("RGB").save(out_sub / tex_name)
        parts_meta.append({
            "obj": obj_name, "tex": tex_name, "rgba": [1.0, 1.0, 1.0, 1.0], "n_faces": int(len(f)),
        })

    final_ext = (ext * scale).tolist()
    meta = {
        "stem": out_stem, "is_character": True, "role": "hostile", "weapon": "weaponscovenantplasma_pistol",
        "size_xyz": [round(v, 3) for v in final_ext], "n_parts": len(parts_meta), "parts": parts_meta,
    }
    (out_sub / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  {out_stem:32s} | parts={len(parts_meta):2d} | size=({final_ext[0]:.2f}, {final_ext[1]:.2f}, {final_ext[2]:.2f})m | tex={sum(1 for p in parts_meta if p['tex'])}", flush=True)
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"characters": {}, "weapons": {}}
    print("Converting 7 Halo 2 character variants (preserving all textures)...", flush=True)
    for stem, spec in CHAR_SPECS.items():
        p = SPRITES_DIR / spec["src"]
        if p.exists():
            m = convert_glb(
                p, spec["height_m"], is_character=True, yaw_deg=spec["yaw_deg"], up_axis=spec["up"],
                out_stem=stem, include_substrs=spec.get("include"), exclude_substrs=spec.get("exclude"),
            )
            m["role"] = spec["role"]
            m["weapon"] = spec["weapon"]
            manifest["characters"][stem] = m

    grunt_dae = SPRITES_DIR / "Xbox - Halo 2 - Enemies - Grunt" / "Grunt" / "Grunt.dae"
    if grunt_dae.exists():
        manifest["characters"]["grunt_halo_2"] = convert_dae_character(grunt_dae, "grunt_halo_2", height_m=1.38, yaw_deg=0.0)

    print("Converting 7 Halo 2 weapon GLBs (preserving all textures)...", flush=True)
    for stem, spec in WEAPON_SPECS.items():
        p = SPRITES_DIR / "weapons" / f"{stem}.glb"
        if p.exists():
            manifest["weapons"][stem] = convert_glb(p, spec["length_m"], is_character=False, yaw_deg=0.0)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE! Saved manifest -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
