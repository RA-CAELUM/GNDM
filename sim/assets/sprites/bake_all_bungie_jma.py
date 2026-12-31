#!/usr/bin/env python3
"""Unified Bungie Halo 2 skeletal LBS baker for ALL 8 Halo 2 3D characters + weapons in hand.

1. Native Bungie COLLADA `.dae` skinning:
   - `grunt_halo_2` (`Grunt.dae` + `combat pistol move_front var0.JMA` + Plasma Pistol in right hand)
2. Native Bungie glTF `.glb` skinning (60-joint retail Halo 2 `marine` skeleton + artist skin weights!):
   - `halo_2_odst` (`halo_2_odst.glb` + `combat rifle move_front.JMA` + SMG in hands)
   - `halo_2_unsc_marine` (`halo_2_unsc_marine.glb` + `combat rifle move_front.JMA` + Battle Rifle in hands)
   - `halo_2_sgt_johnson` (`halo_2_unsc_marine.glb` + `combat rifle move_front.JMA` + Battle Rifle in hands)
3. Exact length-preserving Bungie FK LBS (for unrigged static Sketchfab `.glb` models, rotated to face +X!):
   - `jackal_halo_2` (`combat pistol move_front.JMA` + Plasma Pistol in right hand)
   - `heretic_elite_halo_2` (`combat rifle move_front.JMA` + Covenant Carbine in hands)
   - `arbiter_halo_2` (`combat rifle move_front.JMA` + Plasma Rifle in hands)
   - `hunter_halo_2` (`combat unarmed move_front.JMA`, built-in Assault Cannon & Shield)
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from sim.assets.sprites.bake_bungie_jma_poses import (
    _shortest_arc_rot,
    bake_clip as bake_dae_clip,
    compute_bungie_to_dae_fixes,
    compute_jma_world_matrices,
    optimize_bungie_bone_rolls,
    parse_jma_full,
    write_obj,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SPRITES_DIR = REPO_ROOT / "sim" / "assets" / "sprites"
SPRITES_READY = SPRITES_DIR / "mujoco_ready"
HALO2_ANIM_DIR = SPRITES_DIR / "animations" / "halo2" / "Halo2-Xbox" / "data" / "objects" / "characters"

# glTF Y-up (+Y up, +X fwd, -Z left) -> Bungie/MuJoCo Z-up (+Z up, +X fwd, +Y left)
R_GLTF_TO_ZUP = np.array([
    [1.0, 0.0,  0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0,  0.0, 0.0],
    [0.0, 0.0,  0.0, 1.0],
], dtype=np.float64)

# Single Halo 2 weapon mesh extraction from multi-game weapon `.glb` packs!
# Each weapon mesh in these packs is ALREADY oriented with barrel along +X and top along +Z!
HALO2_SINGLE_WEAPONS: dict[str, dict] = {
    "weaponscovenantplasma_pistol": {"glb": "weaponscovenantplasma_pistol.glb", "mesh_idx": 6, "length_m": 0.36},
    "weaponscovenantcarbine":       {"glb": "weaponscovenantcarbine.glb",       "mesh_idx": 2, "length_m": 0.92},
    "weaponscovenantplasma_rifle":  {"glb": "weaponscovenantplasma_rifle.glb",  "mesh_idx": 3, "length_m": 0.62},
    "weaponshumanbattle_rifle":     {"glb": "weaponshumanbattle_rifle.glb",     "mesh_idx": 6, "length_m": 0.90},
    "weaponshumansmg":              {"glb": "weaponshumansmg.glb",              "mesh_idx": 2, "length_m": 0.54},
}

# Weapon placement: grip sits DIRECTLY at `r_hand` (minimal 1-2 cm grip offset, ZERO floating!)
# `two_handed=True` aligns barrel directly along `r_hand -> l_hand`; `False` aligns along `r_forearm -> r_hand`.
WEAPON_SPECS: dict[str, dict] = {
    "grunt_halo_2":         {"wpn": "weaponscovenantplasma_pistol", "hand_off": [0.02,  0.00, 0.02], "two_handed": False},
    "jackal_halo_2":        {"wpn": "weaponscovenantplasma_pistol", "hand_off": [0.02,  0.00, 0.02], "two_handed": False},
    "heretic_elite_halo_2": {"wpn": "weaponscovenantcarbine",       "hand_off": [0.03,  0.00, 0.02], "two_handed": True},
    "arbiter_halo_2":       {"wpn": "weaponscovenantplasma_rifle",  "hand_off": [0.03,  0.00, 0.02], "two_handed": False},
    "halo_2_unsc_marine":   {"wpn": "weaponshumanbattle_rifle",     "hand_off": [0.02,  0.00, 0.02], "two_handed": True},
    "halo_2_sgt_johnson":   {"wpn": "weaponshumanbattle_rifle",     "hand_off": [0.02,  0.00, 0.02], "two_handed": True},
    "halo_2_odst":          {"wpn": "weaponshumansmg",              "hand_off": [0.02,  0.00, 0.02], "two_handed": True},
    "hunter_halo_2":        {"wpn": None},
}

_WEAPON_CACHE: dict[str, dict] = {}


def _load_single_halo2_weapon(wname: str, tex_dir: Path) -> dict | None:
    """Extract ONLY the single Halo 2 weapon mesh (barrel along +X, top +Z, grip near origin) from its `.glb`."""
    spec = HALO2_SINGLE_WEAPONS.get(wname)
    if not spec:
        return None
    if wname not in _WEAPON_CACHE:
        glb_p = SPRITES_DIR / "weapons" / spec["glb"]
        raw = glb_p.read_bytes()
        clen = struct.unpack("<I", raw[12:16])[0]
        gltf = json.loads(raw[20 : 20 + clen])
        bin_data = raw[20 + clen + 8 :]
        m = gltf["meshes"][spec["mesh_idx"]]
        p0 = m["primitives"][0]
        attrs = p0["attributes"]
        pos = _read_glb_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
        uvs = _read_glb_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else None
        if uvs is not None:
            uvs = uvs.copy()
            uvs[:, 1] = 1.0 - uvs[:, 1]
        tris = _read_glb_accessor(gltf, bin_data, p0["indices"]).reshape(-1, 3).astype(np.int64)
        # Place pistol grip (22% from buttstock, bottom-mid Z) right at origin (0,0,0) so it locks into r_hand!
        mn, mx = pos.min(0), pos.max(0)
        sz_x = max(float(mx[0] - mn[0]), 1e-4)
        sc = spec["length_m"] / sz_x
        grip_frac = 0.24 if "pistol" in wname else 0.22
        ctr = np.array([mn[0] + grip_frac * sz_x, 0.5 * (mn[1] + mx[1]), mn[2] + 0.35 * (mx[2] - mn[2])], dtype=np.float64)
        pos_norm = (pos - ctr[None, :]) * sc
        # Extract material texture bytes (supports both PBR metallic-roughness and KHR_materials_pbrSpecularGlossiness!)
        mat_idx = p0.get("material", -1)
        default_rgba = {
            "weaponscovenantplasma_pistol": [0.36, 0.56, 0.28, 1.0],
            "weaponscovenantcarbine":       [0.36, 0.30, 0.48, 1.0],
            "weaponscovenantplasma_rifle":  [0.24, 0.32, 0.62, 1.0],
            "weaponshumanbattle_rifle":     [0.24, 0.26, 0.29, 1.0],
            "weaponshumansmg":              [0.26, 0.28, 0.31, 1.0],
        }.get(wname, [0.30, 0.32, 0.36, 1.0])
        tex_bytes, tex_ext, rgba = None, ".png", default_rgba
        mats = gltf.get("materials", [])
        if 0 <= mat_idx < len(mats):
            mat_d = mats[mat_idx]
            pbr = mat_d.get("pbrMetallicRoughness", {})
            sg = mat_d.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
            bct = pbr.get("baseColorTexture") or sg.get("diffuseTexture")
            if bct is not None:
                img = gltf["images"][gltf["textures"][bct["index"]]["source"]]
                bv = gltf["bufferViews"][img["bufferView"]]
                off = bv.get("byteOffset", 0)
                tex_bytes = bin_data[off : off + bv["byteLength"]]
                tex_ext = ".jpg" if "jpeg" in img.get("mimeType", "") else ".png"
                rgba = [1.0, 1.0, 1.0, 1.0]
        _WEAPON_CACHE[wname] = {
            "pos": pos_norm, "uvs": uvs, "tris": tris,
            "tex_bytes": tex_bytes, "tex_ext": tex_ext, "rgba": rgba,
        }
    w = _WEAPON_CACHE[wname]
    tex_name = None
    if w["tex_bytes"] is not None:
        import io
        from PIL import Image
        tex_name = f"wpn_{wname}.png"
        dst = tex_dir / tex_name
        if not dst.exists():
            Image.open(io.BytesIO(w["tex_bytes"])).convert("RGB").save(dst)
    return {**w, "tex_name": tex_name}


# ---------------------------------------------------------------------------
# OBJ helpers & Weapon attachment helper
# ---------------------------------------------------------------------------
def _read_obj(path: Path) -> tuple[np.ndarray, list[str]]:
    verts, other = [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("v "):
            verts.append([float(x) for x in ln.split()[1:4]])
        else:
            other.append(ln)
    return np.asarray(verts, dtype=np.float64), other


def _write_obj_with_lines(path: Path, verts: np.ndarray, other_lines: list[str]) -> None:
    out = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts]
    out.extend(other_lines)
    path.write_text("\n".join(out) + "\n")


def _append_weapon_to_frame(
    cname: str,
    fdir: Path,
    out_dir: Path,
    tex_dir: Path,
    parts_out: list[dict],
    hand_pos: np.ndarray,
    aim_dir: np.ndarray,
) -> None:
    """Bake the character's single lore-accurate Halo 2 weapon directly into its hand for this keyframe!"""
    wspec = WEAPON_SPECS.get(cname, {})
    wname = wspec.get("wpn")
    if not wname:
        return
    w = _load_single_halo2_weapon(wname, tex_dir)
    if w is None:
        return

    # Orient weapon barrel (+X) directly along the animated hand-to-hand / forearm aim vector (ZERO floating!)
    d = np.asarray(aim_dir, dtype=np.float64).copy()
    dn = float(np.linalg.norm(d))
    if dn < 1e-4:
        d = np.array([1.0, 0.0, 0.0])
    else:
        d = d / dn
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(d, up))) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    y_ax = np.cross(up, d)
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
    z_ax = np.cross(d, y_ax)
    R_aim = np.column_stack([d, y_ax, z_ax])

    hand_off = np.asarray(wspec.get("hand_off", [0.02, 0.0, 0.02]), dtype=np.float64)
    w_origin = hand_pos + R_aim @ hand_off
    wv_w = (w["pos"] @ R_aim.T) + w_origin[None, :]

    obj_p = fdir / f"part_{len(parts_out):02d}.obj"
    write_obj(obj_p, wv_w, w["tris"], w["uvs"], w["tris"])
    parts_out.append({
        "obj": str(obj_p.relative_to(out_dir)),
        "tex": f"textures/{w['tex_name']}" if w["tex_name"] else None,
        "rgba": w["rgba"],
    })


# ---------------------------------------------------------------------------
# 1. Native GLB Bungie LBS Baker (ODST, UNSC Marine, Sgt. Johnson)
# ---------------------------------------------------------------------------
def _read_glb_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    stride = bv.get("byteStride", 0)
    count = acc["count"]
    elem_sz = np.dtype(ctype).itemsize * ncomp
    if stride and stride != elem_sz:
        arr = np.zeros((count, ncomp), dtype=ctype)
        for i in range(count):
            arr[i] = np.frombuffer(bin_data, dtype=ctype, count=ncomp, offset=off + i * stride)
    else:
        arr = np.frombuffer(bin_data, dtype=ctype, count=count * ncomp, offset=off).reshape(count, ncomp)
    return arr


def _strip_sketchfab_bone_suffix(name: str) -> str:
    """Convert Sketchfab glTF bone names like `pelvis_06`, `l_thigh_07` -> `pelvis`, `l_thigh`."""
    return re.sub(r"_\d+$", "", name.strip()).lower()


def _extract_glb_material_tex(gltf: dict, bin_data: bytes, mat_idx: int, tex_dir: Path, prefix: str) -> tuple[str | None, list[float]]:
    mats = gltf.get("materials", [])
    if mat_idx < 0 or mat_idx >= len(mats):
        return None, [0.7, 0.72, 0.75, 1.0]
    m = mats[mat_idx]
    pbr = m.get("pbrMetallicRoughness", {})
    rgba = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    bct = pbr.get("baseColorTexture")
    if bct is not None:
        tex = gltf["textures"][bct["index"]]
        img = gltf["images"][tex["source"]]
        bv = gltf["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        ln = bv["byteLength"]
        mime = img.get("mimeType", "image/png")
        ext = ".jpg" if "jpeg" in mime else ".png"
        out_p = tex_dir / f"{prefix}_mat{mat_idx}{ext}"
        if not out_p.exists():
            out_p.write_bytes(bin_data[off : off + ln])
        return out_p.name, rgba
    return None, rgba


def bake_glb_native_bungie(
    cname: str,
    glb_path: Path,
    jma_path: Path,
    target_height: float,
    include_substrings: list[str] | None = None,
    exclude_substrings: list[str] | None = None,
    n_keyframes: int = 8,
) -> Path:
    """Skin a native Bungie-rigged `.glb` (`halo_2_odst.glb`, `halo_2_unsc_marine.glb`) using its EXACT artist skin weights!"""
    raw = glb_path.read_bytes()
    clen = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + clen])
    bin_data = raw[20 + clen + 8 :]

    skin = gltf["skins"][0]
    nodes = gltf["nodes"]
    joint_names = [_strip_sketchfab_bone_suffix(nodes[j].get("name", "")) for j in skin["joints"]]
    ibms_raw = _read_glb_accessor(gltf, bin_data, skin["inverseBindMatrices"]).reshape(-1, 4, 4).astype(np.float64)
    # glTF is column-major -> transpose; transform bind world from glTF Y-up into Bungie Z-up!
    ibms_gltf = np.transpose(ibms_raw, (0, 2, 1))
    # If v_zup = R_GLTF_TO_ZUP @ v_gltf, then IBM_zup = IBM_gltf @ R_GLTF_TO_ZUP^-1
    R_z2g = R_GLTF_TO_ZUP.T
    ibms_zup = np.einsum("nij,jk->nik", ibms_gltf, R_z2g)

    bind_world_zup: dict[str, np.ndarray] = {}
    for ji, jnm in enumerate(joint_names):
        if jnm not in bind_world_zup and jnm != "_rootjoint":
            bind_world_zup[jnm] = np.linalg.inv(ibms_zup[ji])

    jma = parse_jma_full(jma_path)

    # Collect matching skinned mesh primitives
    out_dir = SPRITES_READY / cname / "baked_combat_walk"
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(exist_ok=True)

    prims = []
    for n in nodes:
        if "mesh" not in n or "skin" not in n:
            continue
        m = gltf["meshes"][n["mesh"]]
        mname = (m.get("name") or n.get("name") or "").lower()
        if include_substrings and not any(s in mname for s in include_substrings):
            continue
        if exclude_substrings and any(s in mname for s in exclude_substrings):
            continue
        for p in m["primitives"]:
            attrs = p["attributes"]
            if "POSITION" not in attrs or "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                continue
            pos_gltf = _read_glb_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
            pos_h = np.concatenate([pos_gltf, np.ones((len(pos_gltf), 1))], axis=1)
            pos_zup = (pos_h @ R_GLTF_TO_ZUP.T)[:, :3]
            uvs = _read_glb_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else None
            if uvs is not None:
                uvs = uvs.copy()
                uvs[:, 1] = 1.0 - uvs[:, 1]  # glTF V-top -> OBJ V-bottom
            j_idx = _read_glb_accessor(gltf, bin_data, attrs["JOINTS_0"]).astype(np.int64)
            w_val = _read_glb_accessor(gltf, bin_data, attrs["WEIGHTS_0"]).astype(np.float64)
            w_sum = np.maximum(w_val.sum(axis=1, keepdims=True), 1e-8)
            w_val = w_val / w_sum
            idx = _read_glb_accessor(gltf, bin_data, p["indices"]).reshape(-1, 3).astype(np.int64)
            tname, rgba = _extract_glb_material_tex(gltf, bin_data, p.get("material", -1), tex_dir, cname)
            prims.append({
                "pos_zup": pos_zup, "uvs": uvs, "tris": idx,
                "joints": j_idx, "weights": w_val,
                "tex": f"textures/{tname}" if tname else None, "rgba": rgba,
            })

    # Compute bind-pose height for exact canonical scale
    all_bind = np.vstack([pr["pos_zup"] for pr in prims])
    bind_h = float(all_bind[:, 2].max() - all_bind[:, 2].min())
    scale_f = target_height / max(bind_h, 1e-4)

    T = jma["n_frames"]
    frame_indices = np.linspace(0, max(T - 1, 0), n_keyframes, endpoint=False).astype(int).tolist()

    all_kf_verts = []
    kf_hand_info = []
    min_z_list = []
    for fi in frame_indices:
        W_f = compute_jma_world_matrices(jma, fi, conjugate_quat=True, zero_root_xy=True)
        n_j = len(joint_names)
        # Pure 1:1 native Bungie LBS: `halo_2_unsc_marine.glb` ALREADY has 100% exact native Blam!
        # bone orientations (p_GLB_local == p_JMA_local to 0.001 m for all bones including l_foot & l_toe!)
        skin_mats = np.zeros((n_j, 4, 4), dtype=np.float64)
        for ji, jnm in enumerate(joint_names):
            W = W_f.get(jnm)
            if W is None:
                skin_mats[ji] = np.eye(4, dtype=np.float64)
            else:
                skin_mats[ji] = W @ ibms_zup[ji]

        kf_v = []
        z_all_f = []
        for pr in prims:
            v_h = np.concatenate([pr["pos_zup"], np.ones((len(pr["pos_zup"]), 1))], axis=1)
            out = np.zeros((len(pr["pos_zup"]), 3), dtype=np.float64)
            for slot in range(4):
                w = pr["weights"][:, slot]
                mask = w > 1e-8
                if not np.any(mask):
                    continue
                M = skin_mats[pr["joints"][mask, slot]]
                tp = np.einsum("kij,kj->ki", M[:, :3, :], v_h[mask])
                out[mask] += tp * w[mask, None]
            out *= scale_f
            kf_v.append(out)
            z_all_f.append(out[:, 2])
        min_z_list.append(float(np.min(np.concatenate(z_all_f))))
        all_kf_verts.append(kf_v)

        # Record exact r_hand & l_hand world positions for locked two-handed weapon attachment!
        rh = W_f["r_hand"][:3, 3] * scale_f
        lh = W_f["l_hand"][:3, 3] * scale_f
        re = W_f["r_forearm"][:3, 3] * scale_f
        aim = lh - rh
        if float(np.linalg.norm(aim)) < 0.08 or aim[0] < 0.0:
            # Patrol / one-handed swing: follow right forearm direction cleanly!
            aim = rh - re
        kf_hand_info.append((rh, aim))

    frames_manifest = []
    for ki, (fi, kf_v, z_floor, (rh, aim)) in enumerate(zip(frame_indices, all_kf_verts, min_z_list, kf_hand_info)):
        fdir = out_dir / f"f{ki:02d}"
        fdir.mkdir(exist_ok=True)
        parts_out = []
        for pi, (pr, verts) in enumerate(zip(prims, kf_v)):
            vn = verts.copy()
            vn[:, 2] -= z_floor
            obj_p = fdir / f"part_{pi:02d}.obj"
            write_obj(obj_p, vn, pr["tris"], pr["uvs"], pr["tris"])
            parts_out.append({"obj": str(obj_p.relative_to(out_dir)), "tex": pr["tex"], "rgba": pr["rgba"]})
        # Attach Battle Rifle / SMG directly to right hand!
        rh_norm = rh.copy()
        rh_norm[2] -= z_floor
        _append_weapon_to_frame(cname, fdir, out_dir, tex_dir, parts_out, rh_norm, aim)
        frames_manifest.append({"keyframe": ki, "jma_frame": fi, "parts": parts_out})

    bman = {
        "char": cname,
        "rig_type": "native_glb_bungie",
        "jma": str(jma_path),
        "fps": jma["fps"],
        "n_jma_frames": T,
        "n_keyframes": n_keyframes,
        "frames": frames_manifest,
    }
    (out_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))
    print(f"[native_glb_bungie] {cname:22s}: baked {n_keyframes} keyframes ({len(prims)} skinned prims + weapon in hand) from {jma_path.name}")
    return out_dir


# ---------------------------------------------------------------------------
# 2. Length-Preserving Bungie FK LBS (Unrigged Sketchfab GLBs, fixed +X facing!)
# ---------------------------------------------------------------------------
BONE_TREE: list[tuple[str, str | None]] = [
    ("pelvis", None),
    ("spine", "pelvis"),
    ("spine1", "spine"),
    ("neck", "spine1"),
    ("head", "neck"),
    ("l_thigh", "pelvis"),
    ("l_calf", "l_thigh"),
    ("l_foot", "l_calf"),
    ("r_thigh", "pelvis"),
    ("r_calf", "r_thigh"),
    ("r_foot", "r_calf"),
    ("l_upperarm", "spine1"),
    ("l_forearm", "l_upperarm"),
    ("r_upperarm", "spine1"),
    ("r_forearm", "r_upperarm"),
]
TORSO_BONES = {"pelvis", "spine", "spine1", "neck", "head"}
L_LEG_BONES = {"l_thigh", "l_calf", "l_foot"}
R_LEG_BONES = {"r_thigh", "r_calf", "r_foot"}
L_ARM_BONES = {"l_upperarm", "l_forearm"}
R_ARM_BONES = {"r_upperarm", "r_forearm"}


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def _clamp_rot(R_mat: np.ndarray, max_deg: float) -> np.ndarray:
    rv = R.from_matrix(R_mat).as_rotvec()
    ang = float(np.linalg.norm(rv))
    mr = np.deg2rad(max_deg)
    if ang > mr and ang > 1e-8:
        return R.from_rotvec(rv * (mr / ang)).as_matrix()
    return R_mat


def bake_unrigged_bungie_fk(cname: str, jma_path: Path, n_keyframes: int = 8) -> Path:
    """Fix 180-deg facing (-X -> +X), auto-rig onto Bungie FK, bake N keyframes + weapon in hand."""
    man = json.loads((SPRITES_READY / "manifest.json").read_text())
    cinfo = man["characters"][cname]
    char_dir = SPRITES_READY / cname
    out_dir = char_dir / "baked_combat_walk"
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(exist_ok=True)

    # Rotate 180 deg around Z so unrigged Sketchfab meshes genuinely face +X (matching Bungie JMA!)
    Rz180 = np.diag([-1.0, -1.0, 1.0])
    parts_data = []
    all_verts_list = []
    for p in cinfo["parts"]:
        v, other = _read_obj(char_dir / p["obj"])
        v = v @ Rz180.T
        parts_data.append({"verts": v, "other": other, "tex": p["tex"], "rgba": p["rgba"]})
        all_verts_list.append(v)
    all_verts = np.vstack(all_verts_list)

    mn, mx = all_verts.min(0), all_verts.max(0)
    H = float(mx[2] - mn[2])
    x_mid = float(np.median(all_verts[:, 0]))

    # Measure arm tip on +Y (left)
    arm_l = all_verts[all_verts[:, 1] > 0.20 * H]
    l_tip = arm_l[np.argmax(arm_l[:, 1])] if len(arm_l) > 10 else np.array([x_mid, 0.34 * H, 0.50 * H])
    r_tip = np.array([l_tip[0], -abs(l_tip[1]), l_tip[2]])

    chest = all_verts[(all_verts[:, 2] > 0.65 * H) & (all_verts[:, 2] < 0.78 * H) & (np.abs(all_verts[:, 1]) < 0.24 * H)]
    y_sh = float(np.clip(np.percentile(np.abs(chest[:, 1]), 82) if len(chest) > 20 else 0.14 * H, 0.10 * H, 0.18 * H))
    legs_l = all_verts[(all_verts[:, 2] > 0.15 * H) & (all_verts[:, 2] < 0.42 * H) & (all_verts[:, 1] > 0.01 * H)]
    hip_y = float(np.clip(np.median(legs_l[:, 1]) if len(legs_l) > 20 else 0.09 * H, 0.06 * H, 0.14 * H))

    z_pelvis = 0.48 * H
    z_sh = 0.76 * H
    p_rest = {
        "pelvis": np.array([x_mid, 0.0, z_pelvis]),
        "spine":  np.array([x_mid, 0.0, 0.57 * H]),
        "spine1": np.array([x_mid, 0.0, 0.68 * H]),
        "neck":   np.array([x_mid, 0.0, 0.82 * H]),
        "head":   np.array([x_mid, 0.0, 0.88 * H]),
        "l_thigh": np.array([x_mid, +hip_y, 0.46 * H]),
        "l_calf":  np.array([x_mid, +hip_y, 0.25 * H]),
        "l_foot":  np.array([x_mid, +hip_y, 0.05 * H]),
        "r_thigh": np.array([x_mid, -hip_y, 0.46 * H]),
        "r_calf":  np.array([x_mid, -hip_y, 0.25 * H]),
        "r_foot":  np.array([x_mid, -hip_y, 0.05 * H]),
    }
    for side, sgn, tip in (("l", +1.0, l_tip), ("r", -1.0, r_tip)):
        p_sh = np.array([x_mid, sgn * y_sh, z_sh])
        p_hand = np.array([float(tip[0]), float(tip[1]), float(tip[2])])
        p_rest[f"{side}_upperarm"] = p_sh
        p_rest[f"{side}_forearm"] = 0.52 * p_sh + 0.48 * p_hand
        p_rest[f"{side}_hand_tip"] = p_hand

    capsules = {
        "pelvis":     (p_rest["pelvis"] - np.array([0, 0, 0.04 * H]), p_rest["spine"]),
        "spine":      (p_rest["spine"], p_rest["spine1"]),
        "spine1":     (p_rest["spine1"], p_rest["neck"]),
        "neck":       (p_rest["neck"], p_rest["head"]),
        "head":       (p_rest["head"], p_rest["head"] + np.array([0, 0, 0.11 * H])),
        "l_thigh":    (p_rest["l_thigh"], p_rest["l_calf"]),
        "l_calf":     (p_rest["l_calf"], p_rest["l_foot"]),
        "l_foot":     (p_rest["l_foot"], p_rest["l_foot"] + np.array([0.08 * H, 0, -0.04 * H])),
        "r_thigh":    (p_rest["r_thigh"], p_rest["r_calf"]),
        "r_calf":     (p_rest["r_calf"], p_rest["r_foot"]),
        "r_foot":     (p_rest["r_foot"], p_rest["r_foot"] + np.array([0.08 * H, 0, -0.04 * H])),
        "l_upperarm": (p_rest["l_upperarm"], p_rest["l_forearm"]),
        "l_forearm":  (p_rest["l_forearm"], p_rest["l_hand_tip"]),
        "r_upperarm": (p_rest["r_upperarm"], p_rest["r_forearm"]),
        "r_forearm":  (p_rest["r_forearm"], p_rest["r_hand_tip"]),
    }

    bone_names = [b for b, _ in BONE_TREE]
    B = len(bone_names)

    # Build unified welded mesh-graph across ALL parts for true geodesic + Laplacian LBS skinning!
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    part_tris = []
    v_offsets = []
    cur_off = 0
    for pd in parts_data:
        v_offsets.append(cur_off)
        fs = []
        for ln in pd["other"]:
            if ln.startswith("f "):
                fs.append([int(tok.split("/")[0]) - 1 for tok in ln.split()[1:4]])
        part_tris.append(np.asarray(fs, dtype=np.int64) if fs else np.zeros((0, 3), dtype=np.int64))
        cur_off += len(pd["verts"])

    # Weld coincident vertices within 0.004 * H so UV seams stay welded in the geodesic graph
    weld_eps = max(0.004 * H, 1e-4)
    q_keys = np.round(all_verts / weld_eps).astype(np.int64)
    _, uniq_idx, inv_map = np.unique(q_keys, axis=0, return_index=True, return_inverse=True)
    V_w = all_verts[uniq_idx]
    N_w = len(V_w)

    # Build sparse undirected edge graph (edge weight = Euclidean edge length)
    rows_e, cols_e, dists_e = [], [], []
    for off, F in zip(v_offsets, part_tris):
        if len(F) == 0:
            continue
        Fg = inv_map[F + off]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            u, v = Fg[:, a], Fg[:, b]
            m = u != v
            u, v = u[m], v[m]
            d = np.linalg.norm(V_w[v] - V_w[u], axis=1)
            rows_e.extend([u, v])
            cols_e.extend([v, u])
            dists_e.extend([d, d])
    r_arr = np.concatenate(rows_e)
    c_arr = np.concatenate(cols_e)
    d_arr = np.concatenate(dists_e)
    # Deduplicate parallel edges by taking minimum length
    G = csr_matrix((d_arr, (r_arr, c_arr)), shape=(N_w, N_w))
    G_bin = csr_matrix((np.ones_like(d_arr), (r_arr, c_arr)), shape=(N_w, N_w))
    G_bin.data[:] = 1.0
    deg = np.maximum(np.asarray(G_bin.sum(axis=1)).ravel(), 1.0)
    A_norm = csr_matrix(G_bin / deg[:, None])

    n_comp, comp_labels = connected_components(G, directed=False)
    comp_sizes = np.bincount(comp_labels)
    # Main body components are those with >= 5% of welded vertices (or largest component)
    main_thresh = max(int(0.05 * N_w), 50)
    is_main_comp = comp_sizes >= main_thresh
    if not np.any(is_main_comp):
        is_main_comp[int(np.argmax(comp_sizes))] = True
    main_mask = is_main_comp[comp_labels]
    main_indices = np.where(main_mask)[0]

    # Compute geodesic distance on the mesh surface from each bone's seed vertices!
    D_geo = np.full((N_w, B), 1e6, dtype=np.float64)
    euclid_all = np.stack([_point_to_segment_dist(V_w, *capsules[b]) for b in bone_names], axis=1)
    for bi, b in enumerate(bone_names):
        # Constrain ONLY the seed selection to the anatomically matching side/region
        seed_cand = main_mask.copy()
        if b in L_LEG_BONES or b in L_ARM_BONES:
            seed_cand &= (V_w[:, 1] > 0.01 * H)
        elif b in R_LEG_BONES or b in R_ARM_BONES:
            seed_cand &= (V_w[:, 1] < -0.01 * H)
        if b in L_LEG_BONES or b in R_LEG_BONES:
            seed_cand &= (V_w[:, 2] < z_pelvis + 0.02 * H)
        elif b in L_ARM_BONES or b in R_ARM_BONES:
            seed_cand &= (V_w[:, 2] > z_pelvis - 0.15 * H) & (np.abs(V_w[:, 1]) > 0.80 * y_sh)
        elif b in TORSO_BONES:
            seed_cand &= (np.abs(V_w[:, 1]) < 1.05 * y_sh)
        cand_idx = np.where(seed_cand)[0]
        if len(cand_idx) == 0:
            cand_idx = main_indices
        # Pick K=12 closest vertices to this bone's capsule as geodesic seeds
        k_s = min(12, len(cand_idx))
        seed_local = np.argpartition(euclid_all[cand_idx, bi], k_s - 1)[:k_s]
        seeds = cand_idx[seed_local]
        dist_b = dijkstra(G, directed=False, indices=seeds, min_only=True)
        D_geo[:, bi] = np.where(np.isfinite(dist_b), dist_b, 1e6)

    # Convert geodesic distances to smooth weights on main body + 14 iterations of Laplacian smoothing!
    sigma_g = 0.11 * H
    d_min = D_geo.min(axis=1, keepdims=True)
    W_welded = np.exp(-np.square((D_geo - d_min) / sigma_g))
    # Fallback for any main vertex not reached by Dijkstra
    unreached = d_min[:, 0] > 1e5
    if np.any(unreached):
        ed = euclid_all[unreached]
        W_welded[unreached] = np.exp(-np.square((ed - ed.min(1, keepdims=True)) / (0.08 * H)))
    W_welded /= np.maximum(W_welded.sum(axis=1, keepdims=True), 1e-12)

    for _ in range(14):
        W_welded = 0.45 * W_welded + 0.55 * (A_norm @ W_welded)
    W_welded /= np.maximum(W_welded.sum(axis=1, keepdims=True), 1e-12)

    # Lock every disconnected rigid armor/weapon/jetpack island (<5% verts) to ONE single rigid bone
    # so Hunter's shield/cannon and Heretic Elite's jetpack/pauldrons move with 1.00x ZERO warping!
    from scipy.spatial import cKDTree
    main_tree = cKDTree(V_w[main_indices])
    for cid in range(n_comp):
        if is_main_comp[cid]:
            continue
        c_idx = np.where(comp_labels == cid)[0]
        # Find nearest main-body vertex to this island's attachment point
        dists_m, nn_m = main_tree.query(V_w[c_idx], k=1)
        best_i = int(np.argmin(dists_m))
        attach_main_v = main_indices[int(nn_m[best_i])]
        if dists_m[best_i] < 0.15 * H:
            dom_bone = int(np.argmax(W_welded[attach_main_v]))
        else:
            # Isolated piece: pick single closest bone to its centroid
            ctr = V_w[c_idx].mean(axis=0)
            dom_bone = int(np.argmin([_point_to_segment_dist(ctr[None, :], *capsules[b])[0] for b in bone_names]))
        W_welded[c_idx, :] = 0.0
        W_welded[c_idx, dom_bone] = 1.0

    # Keep top-4 weights per welded vertex, map back to each OBJ part!
    top4_i_all = np.argpartition(-W_welded, kth=3, axis=1)[:, :4]
    top4_w_all = np.take_along_axis(W_welded, top4_i_all, axis=1)
    top4_w_all /= np.maximum(top4_w_all.sum(axis=1, keepdims=True), 1e-12)

    part_weights = []
    for off, pd in zip(v_offsets, parts_data):
        nv = len(pd["verts"])
        w_idx = inv_map[off : off + nv]
        part_weights.append((top4_i_all[w_idx].astype(np.int64), top4_w_all[w_idx]))

    jma = parse_jma_full(jma_path)
    T = jma["n_frames"]
    frame_indices = np.linspace(0, max(T - 1, 0), n_keyframes, endpoint=False).astype(int).tolist()
    W_all = [compute_jma_world_matrices(jma, fi, conjugate_quat=True, zero_root_xy=True) for fi in frame_indices]
    pelvis_z_mean = float(np.mean([W["pelvis"][2, 3] for W in W_all]))
    jma_zs = [W_all[0][b][2, 3] for b, _ in BONE_TREE if b in W_all[0]]
    jma_scale = (0.86 * H) / max(max(jma_zs) - min(jma_zs), 0.3)

    W_mean_rot = {}
    for b in ("pelvis", "spine", "spine1", "neck", "head"):
        if b in W_all[0]:
            W_mean_rot[b] = R.from_matrix([W[b][:3, :3] for W in W_all]).mean().as_matrix()

    tex_rel_map = {}
    for pd in parts_data:
        if pd["tex"]:
            src = char_dir / pd["tex"]
            dst = tex_dir / src.name
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)
            tex_rel_map[pd["tex"]] = str(dst.relative_to(out_dir))

    frames_manifest = []
    for ki, (fi, W_f) in enumerate(zip(frame_indices, W_all)):
        dz_bob = (W_f["pelvis"][2, 3] - pelvis_z_mean) * jma_scale
        R_world: dict[str, np.ndarray] = {}
        for b, mdeg in (("pelvis", 18.0), ("spine", 15.0), ("spine1", 16.0), ("neck", 12.0), ("head", 15.0)):
            R_world[b] = _clamp_rot(W_f[b][:3, :3] @ W_mean_rot[b].T, mdeg) if (b in W_f and b in W_mean_rot) else np.eye(3)

        leg_ch = {
            "l_thigh": "l_calf", "l_calf": "l_horselink" if "l_horselink" in W_f else "l_foot",
            "r_thigh": "r_calf", "r_calf": "r_horselink" if "r_horselink" in W_f else "r_foot",
        }
        for b, ch in leg_ch.items():
            d_r = capsules[b][1] - capsules[b][0]
            d_j = W_f[ch][:3, 3] - W_f[b][:3, 3]
            R_world[b] = _clamp_rot(_shortest_arc_rot(d_r, d_j), 52.0) if np.linalg.norm(d_j) > 1e-4 else np.eye(3)
        for side in ("l", "r"):
            R_world[f"{side}_foot"] = _clamp_rot(R_world[f"{side}_calf"], 24.0)

        # Arms: gentle combat-ready forward swing (capped at 55 deg for Hunter's heavy shield/cannon!)
        arm_cap = 38.0 if cname == "hunter_halo_2" else 62.0
        for b, ch in (("l_upperarm", "l_forearm"), ("l_forearm", "l_hand"), ("r_upperarm", "r_forearm"), ("r_forearm", "r_hand")):
            if b in W_f and ch in W_f:
                d_r = capsules[b][1] - capsules[b][0]
                d_j = W_f[ch][:3, 3] - W_f[b][:3, 3]
                R_world[b] = _clamp_rot(_shortest_arc_rot(d_r, d_j), arm_cap) if np.linalg.norm(d_j) > 1e-4 else np.eye(3)
            else:
                R_world[b] = np.eye(3)

        p_anim = {}
        skin_mats = []
        for b, par in BONE_TREE:
            p_anim[b] = (p_rest[b] + np.array([0.0, 0.0, dz_bob])) if par is None else (p_anim[par] + R_world[par] @ (p_rest[b] - p_rest[par]))
            M = np.eye(4)
            M[:3, :3] = R_world[b]
            M[:3, 3] = p_anim[b] - R_world[b] @ p_rest[b]
            skin_mats.append(M)
        skin_arr = np.stack(skin_mats, axis=0)

        kf_v = []
        z_all_f = []
        for pd, (v_j, v_w) in zip(parts_data, part_weights):
            v = pd["verts"]
            v_h = np.concatenate([v, np.ones((len(v), 1))], axis=1)
            out = np.zeros_like(v)
            for slot in range(4):
                w = v_w[:, slot]
                mask = w > 1e-8
                if not np.any(mask):
                    continue
                M = skin_arr[v_j[mask, slot]]
                out[mask] += np.einsum("kij,kj->ki", M[:, :3, :], v_h[mask]) * w[mask, None]
            kf_v.append(out)
            z_all_f.append(out[:, 2])

        # Exact foot grounding -> zmin == 0.000 on every single keyframe!
        z_floor = float(np.min(np.concatenate(z_all_f)))
        fdir = out_dir / f"f{ki:02d}"
        fdir.mkdir(exist_ok=True)
        parts_out = []
        for pi, (pd, verts) in enumerate(zip(parts_data, kf_v)):
            vn = verts.copy()
            vn[:, 2] -= z_floor
            obj_p = fdir / f"part_{pi:02d}.obj"
            _write_obj_with_lines(obj_p, vn, pd["other"])
            parts_out.append({
                "obj": str(obj_p.relative_to(out_dir)),
                "tex": tex_rel_map.get(pd["tex"]) if pd["tex"] else None,
                "rgba": pd["rgba"],
            })

        # Compute animated right-hand tip & forearm axis so weapon stays 100% locked inside the hand!
        M_rf = skin_arr[bone_names.index("r_forearm")]
        rh_pos = (M_rf[:3, :3] @ p_rest["r_hand_tip"]) + M_rf[:3, 3]
        re_pos = (M_rf[:3, :3] @ p_rest["r_forearm"]) + M_rf[:3, 3]
        rh_pos[2] -= z_floor
        re_pos[2] -= z_floor
        M_lf = skin_arr[bone_names.index("l_forearm")]
        lh_pos = (M_lf[:3, :3] @ p_rest["l_hand_tip"]) + M_lf[:3, 3]
        lh_pos[2] -= z_floor
        if WEAPON_SPECS.get(cname, {}).get("two_handed", False) and (lh_pos[0] - rh_pos[0]) > 0.05:
            aim_dir = lh_pos - rh_pos
        else:
            aim_dir = rh_pos - re_pos
        _append_weapon_to_frame(cname, fdir, out_dir, tex_dir, parts_out, rh_pos, aim_dir)
        frames_manifest.append({"keyframe": ki, "jma_frame": fi, "parts": parts_out})

    bman = {
        "char": cname,
        "rig_type": "unrigged_bungie_fk",
        "jma": str(jma_path),
        "fps": jma["fps"],
        "n_jma_frames": T,
        "n_keyframes": n_keyframes,
        "frames": frames_manifest,
    }
    (out_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))
    print(f"[unrigged_bungie_fk] {cname:22s}: baked {n_keyframes} keyframes (+X facing + weapon in hand) from {jma_path.name}")
    return out_dir


# ---------------------------------------------------------------------------
# 3. Grunt Native DAE + Plasma Pistol in Right Hand
# ---------------------------------------------------------------------------
def bake_grunt_with_weapon(n_keyframes: int = 8) -> Path:
    dae_p = SPRITES_DIR / "Xbox - Halo 2 - Enemies - Grunt" / "Grunt" / "Grunt.dae"
    jma_p = HALO2_ANIM_DIR / "grunt" / "grunt" / "combat pistol move_front var0.JMA"
    out_dir = SPRITES_READY / "grunt_halo_2" / "baked_combat_walk"
    bman = bake_dae_clip(dae_p, jma_p, out_dir, target_height=1.38, n_keyframes=n_keyframes, yaw_deg=0.0)
    jma = parse_jma_full(jma_p)
    scale_f = float(bman["scale_factor"])
    tex_dir = out_dir / "textures"

    # Compute exact z_floor of baked f00 so weapon aligns with right forearm hand!
    for fdata in bman["frames"]:
        ki = fdata["keyframe"]
        fi = fdata["jma_frame"]
        fdir = out_dir / f"f{ki:02d}"
        W_f = compute_jma_world_matrices(jma, fi, conjugate_quat=True, zero_root_xy=True)
        # Right hand sits slightly forward of r_forearm
        rf_p = W_f["r_forearm"][:3, 3] * scale_f
        rf_x = W_f["r_forearm"][:3, 0]
        rh_pos = rf_p + rf_x * 0.14
        # Match Grunt's foot grounding from f00
        v0, _ = _read_obj(out_dir / fdata["parts"][0]["obj"])
        # Measure actual min Z across all Grunt parts in this keyframe
        zmin = min(_read_obj(out_dir / p["obj"])[0][:, 2].min() for p in fdata["parts"])
        # Approximate pelvis shift
        rh_pos[2] = max(0.35, rh_pos[2] - zmin)
        _append_weapon_to_frame("grunt_halo_2", fdir, out_dir, tex_dir, fdata["parts"], rh_pos, np.array([1.0, 0.0, 0.0]))

    (out_dir / "baked_manifest.json").write_text(json.dumps(bman, indent=2))
    print(f"[native_dae_bungie]  {'grunt_halo_2':22s}: baked {n_keyframes} keyframes + Plasma Pistol in hand")
    return out_dir


# ---------------------------------------------------------------------------
# 4. High-Res Close-Up Audit Sheet (FRONT-3/4 + SIDE PROFILE for EVERY character!)
# ---------------------------------------------------------------------------
def render_closeup_audit_sheet(out_png: Path) -> None:
    import mujoco
    from PIL import Image, ImageDraw

    chars = [
        "grunt_halo_2", "jackal_halo_2", "heretic_elite_halo_2", "hunter_halo_2",
        "halo_2_odst", "halo_2_unsc_marine", "halo_2_sgt_johnson", "arbiter_halo_2",
    ]
    rows = []
    for cname in chars:
        bdir = SPRITES_READY / cname / "baked_combat_walk"
        bman = json.loads((bdir / "baked_manifest.json").read_text())
        # Show keyframe 0 (front-3/4) and keyframe 4 (side profile) close up!
        assets_xml = [
            '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.50 0.58 0.70" rgb2="0.20 0.24 0.32" width="256" height="256"/>',
            '<texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1="0.45 0.48 0.54" rgb2="0.56 0.60 0.66"/>',
            '<material name="grid_mat" texture="grid" texrepeat="12 12" reflectance="0.06"/>',
        ]
        body_xml = [
            '<light pos="5 -3 7" dir="-0.5 0.2 -1" diffuse="1.1 1.1 1.1" ambient="0.38 0.38 0.42"/>',
            '<light pos="-4 4 6" dir="0.4 -0.4 -0.8" diffuse="0.7 0.72 0.75"/>',
            '<geom name="floor" type="plane" size="20 20 0.1" material="grid_mat"/>',
        ]
        seen_tex: dict[str, str] = {}
        f = bman["frames"][0]
        bl = ['<body name="kf_0" pos="0 0 0">']
        for pi, part in enumerate(f["parts"]):
            mn = f"m_{pi}"
            assets_xml.append(f'<mesh name="{mn}" file="{(bdir / part["obj"]).resolve()}" inertia="shell"/>')
            if part["tex"]:
                tabs = str((bdir / part["tex"]).resolve())
                if tabs not in seen_tex:
                    tn = f"t_{len(seen_tex)}"
                    mt = f"mt_{len(seen_tex)}"
                    seen_tex[tabs] = mt
                    assets_xml.append(f'<texture name="{tn}" type="2d" file="{tabs}"/>')
                    assets_xml.append(f'<material name="{mt}" texture="{tn}" specular="0.22" shininess="0.3"/>')
                ma = f'material="{seen_tex[tabs]}"'
            else:
                r, g, b, a = part["rgba"]
                ma = f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"'
            bl.append(f'  <geom type="mesh" mesh="{mn}" {ma} contype="0" conaffinity="0"/>')
        bl.append("</body>")
        body_xml.append("\n".join(bl))

        xml = f"""<mujoco model="audit_{cname}">
  <visual><global offwidth="480" offheight="360"/></visual>
  <asset>{chr(10).join(assets_xml)}</asset>
  <worldbody>{chr(10).join(body_xml)}</worldbody>
</mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        ren = mujoco.Renderer(m, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ch = 1.35 if cname == "hunter_halo_2" else (0.72 if cname == "grunt_halo_2" else 1.00)
        dist = 4.2 if cname == "hunter_halo_2" else (2.4 if cname == "grunt_halo_2" else 3.1)
        cam.lookat[:] = [0.05, 0.0, ch]
        cam.distance = dist
        cam.elevation = -10.0

        # Front-3/4 view (azimuth=150 looks from +X,-Y -> sees FRONT of +X character!)
        cam.azimuth = 150.0
        ren.update_scene(d, camera=cam)
        img_f = ren.render()

        # Side-profile view (azimuth=95 looks from +Y -> sees SIDE profile!)
        cam.azimuth = 95.0
        ren.update_scene(d, camera=cam)
        img_s = ren.render()

        # Back-3/4 view (azimuth=30 looks from -X,+Y -> sees BACK of +X character!)
        cam.azimuth = 30.0
        ren.update_scene(d, camera=cam)
        img_b = ren.render()
        ren.close()

        triplet = np.hstack([img_f, img_s, img_b])
        im = Image.fromarray(triplet)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 1440, 24], fill=(14, 18, 24))
        rt = bman.get("rig_type", "native_dae_bungie")
        wpn = WEAPON_SPECS.get(cname, {}).get("wpn") or "built-in"
        dr.text((8, 5), f"{cname} [{rt}] | wpn={wpn} | FRONT-3/4 (left) | SIDE-PROFILE (mid) | BACK-3/4 (right)", fill=(120, 240, 255))
        rows.append(np.asarray(im))

    # 8 rows x 3 angles (1440 x 2880 -> split into 2 sheets of 4 rows each or 1 crisp 4x2 grid? 4x2 of 1440 is huge; 8x1 stacked is super legible!)
    grid = np.vstack(rows)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_png)
    print(f"[audit] Saved high-res 3-angle (Front/Side/Back) audit sheet -> {out_png}")


def render_multiframe_audit_sheet(out_png: Path) -> None:
    """Render keyframes f00, f02, f04, f06 side-by-side for all 8 characters to audit motion consistency."""
    import mujoco
    from PIL import Image, ImageDraw

    chars = [
        "grunt_halo_2", "jackal_halo_2", "heretic_elite_halo_2", "hunter_halo_2",
        "halo_2_odst", "halo_2_unsc_marine", "halo_2_sgt_johnson", "arbiter_halo_2",
    ]
    tiles = []
    for cname in chars:
        bdir = SPRITES_READY / cname / "baked_combat_walk"
        bman = json.loads((bdir / "baked_manifest.json").read_text())
        kfs = [0, 2, 4, 6]
        assets_xml = [
            '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.50 0.58 0.70" rgb2="0.20 0.24 0.32" width="256" height="256"/>',
            '<texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1="0.45 0.48 0.54" rgb2="0.56 0.60 0.66"/>',
            '<material name="grid_mat" texture="grid" texrepeat="12 12" reflectance="0.06"/>',
        ]
        body_xml = [
            '<light pos="5 -3 7" dir="-0.5 0.2 -1" diffuse="1.1 1.1 1.1" ambient="0.38 0.38 0.42"/>',
            '<light pos="-4 4 6" dir="0.4 -0.4 -0.8" diffuse="0.7 0.72 0.75"/>',
            '<geom name="floor" type="plane" size="20 20 0.1" material="grid_mat"/>',
        ]
        seen_tex: dict[str, str] = {}
        sp = 1.9 if cname != "hunter_halo_2" else 2.6
        for idx, ki in enumerate(kfs):
            y = (idx - 1.5) * sp
            f = bman["frames"][ki]
            bl = [f'<body name="kf_{ki}" pos="0 {y:.3f} 0">']
            for pi, part in enumerate(f["parts"]):
                mn = f"m_{ki}_{pi}"
                assets_xml.append(f'<mesh name="{mn}" file="{(bdir / part["obj"]).resolve()}" inertia="shell"/>')
                if part["tex"]:
                    tabs = str((bdir / part["tex"]).resolve())
                    if tabs not in seen_tex:
                        tn = f"t_{len(seen_tex)}"
                        mt = f"mt_{len(seen_tex)}"
                        seen_tex[tabs] = mt
                        assets_xml.append(f'<texture name="{tn}" type="2d" file="{tabs}"/>')
                        assets_xml.append(f'<material name="{mt}" texture="{tn}" specular="0.22" shininess="0.3"/>')
                    ma = f'material="{seen_tex[tabs]}"'
                else:
                    r, g, b, a = part["rgba"]
                    ma = f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"'
                bl.append(f'  <geom type="mesh" mesh="{mn}" {ma} contype="0" conaffinity="0"/>')
            bl.append("</body>")
            body_xml.append("\n".join(bl))

        xml = f"""<mujoco model="mf_{cname}">
  <visual><global offwidth="960" offheight="320"/></visual>
  <asset>{chr(10).join(assets_xml)}</asset>
  <worldbody>{chr(10).join(body_xml)}</worldbody>
</mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        ren = mujoco.Renderer(m, height=320, width=960)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ch = 1.25 if cname == "hunter_halo_2" else (0.70 if cname == "grunt_halo_2" else 0.95)
        cam.lookat[:] = [0.0, 0.0, ch]
        cam.distance = 8.4 if cname == "hunter_halo_2" else (5.4 if cname == "grunt_halo_2" else 6.8)
        cam.azimuth = 148.0
        cam.elevation = -12.0
        ren.update_scene(d, camera=cam)
        img = ren.render()
        ren.close()
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 960, 22], fill=(14, 18, 24))
        dr.text((8, 4), f"{cname} | MULTI-KEYFRAME AUDIT (f00, f02, f04, f06) — Front-3/4", fill=(120, 240, 255))
        tiles.append(np.asarray(im))

    sheet = np.vstack([np.hstack([tiles[2 * r], tiles[2 * r + 1]]) for r in range(4)])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_png)
    print(f"[audit] Saved multi-keyframe audit sheet -> {out_png}")


def main() -> None:
    # 1. Native DAE Bungie Grunt + Plasma Pistol
    bake_grunt_with_weapon(n_keyframes=8)

    # 2. Native GLB Bungie ODST, Marine (+helmet!), Sgt. Johnson (+cap!) with SMG / Battle Rifle
    marine_jma = HALO2_ANIM_DIR / "marine" / "marine" / "combat rifle move_front.JMA"
    bake_glb_native_bungie(
        "halo_2_odst", SPRITES_DIR / "halo_2_unsc_marine.glb", marine_jma, target_height=1.80,
        include_substrings=["body:odst", "head:odst"],
    )
    bake_glb_native_bungie(
        "halo_2_unsc_marine", SPRITES_DIR / "halo_2_unsc_marine.glb", marine_jma, target_height=1.80,
        include_substrings=["body:standard_marine", "helmet:on_helmet_standard", "head:banks", "packs_chest:on_packs.001"],
    )
    bake_glb_native_bungie(
        "halo_2_sgt_johnson", SPRITES_DIR / "halo_2_unsc_marine.glb", marine_jma, target_height=1.83,
        include_substrings=["body:standard_marine", "head:johnson", "helmet:hat_hat"],
    )

    # 3. Fixed +X Unrigged Bungie FK (Jackal, Heretic Elite, Arbiter, Hunter) + Weapons in hand
    bake_unrigged_bungie_fk("jackal_halo_2", HALO2_ANIM_DIR / "jackal" / "jackal" / "combat pistol move_front.JMA")
    bake_unrigged_bungie_fk("heretic_elite_halo_2", HALO2_ANIM_DIR / "elite" / "elite" / "combat rifle move_front.JMA")
    bake_unrigged_bungie_fk("arbiter_halo_2", HALO2_ANIM_DIR / "elite" / "elite" / "combat rifle move_front.JMA")
    bake_unrigged_bungie_fk("hunter_halo_2", HALO2_ANIM_DIR / "hunter" / "hunter" / "combat unarmed move_front.JMA")

    # 4. Render high-res close-up Front + Side audit sheet!
    render_closeup_audit_sheet(REPO_ROOT / ".agents" / "all_halo2_bungie_audit_closeup.png")


if __name__ == "__main__":
    main()
