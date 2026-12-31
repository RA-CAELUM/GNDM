#!/usr/bin/env python3
"""Pure-Python Bungie Halo 2 COLLADA (.dae) + .JMA/.JMM Linear-Blend Skinning (LBS) baker.

Works on any Models Resource / Reclaimer Halo 2 `.dae` with a native Bungie Blam! skeleton
(e.g. `Grunt.dae` with 18 joints, or any future Elite / Jackal / Hunter / Marine `.dae`)
and any official Bungie Halo 2 `.JMA` / `.JMM` animation clip.

Outputs N smooth pre-deformed `.obj` keyframes (preserving all original UV-mapped textures)
ready for zero-seam animated rendering in MuJoCo.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
HALO_UNIT_TO_METERS = 0.03048  # 1 Blam! unit = 0.03048 m (1/100th of 10 ft)


def parse_jma_full(jma_path: Path) -> dict:
    """Parse a Bungie `.JMA`/`.JMM` file including full parent hierarchy, per-frame pos & quat."""
    lines = [ln.strip() for ln in jma_path.read_text(errors="ignore").splitlines() if ln.strip()]
    idx = 0
    _ver = int(lines[idx]); idx += 1
    n_frames = int(lines[idx]); idx += 1
    fps = float(lines[idx]); idx += 1
    n_actors = int(lines[idx]); idx += 1
    idx += n_actors  # actor names
    n_nodes = int(lines[idx]); idx += 1
    _checksum = lines[idx]; idx += 1

    node_names: list[str] = []
    first_child: list[int] = []
    next_sibling: list[int] = []
    for _ in range(n_nodes):
        node_names.append(lines[idx].strip().lower())
        first_child.append(int(lines[idx + 1]))
        next_sibling.append(int(lines[idx + 2]))
        idx += 3

    parent = [-1] * n_nodes
    for i in range(n_nodes):
        c = first_child[i]
        while c != -1 and 0 <= c < n_nodes:
            parent[c] = i
            c = next_sibling[c]

    pos = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    quat = np.zeros((n_frames, n_nodes, 4), dtype=np.float64)
    scale = np.ones((n_frames, n_nodes), dtype=np.float64)

    for fi in range(n_frames):
        for ni in range(n_nodes):
            if idx + 2 >= len(lines):
                break
            p_vals = [float(v) for v in lines[idx].split()[:3]]
            q_vals = [float(v) for v in lines[idx + 1].split()[:4]]
            s_val = float(lines[idx + 2].split()[0])
            idx += 3
            pos[fi, ni] = p_vals
            qn = math.sqrt(sum(v * v for v in q_vals))
            if qn > 1e-8:
                quat[fi, ni] = [v / qn for v in q_vals]
            else:
                quat[fi, ni] = [0.0, 0.0, 0.0, 1.0]
            scale[fi, ni] = s_val

    return {
        "fps": fps,
        "n_frames": n_frames,
        "node_names": node_names,
        "parent": parent,
        "pos": pos,
        "quat": quat,
        "scale": scale,
    }


def compute_jma_world_matrices(
    jma: dict,
    frame_idx: int,
    conjugate_quat: bool = True,
    zero_root_xy: bool = True,
) -> dict[str, np.ndarray]:
    """Compute 4x4 world matrices for every bone at `frame_idx` in meters."""
    n_nodes = len(jma["node_names"])
    parent = jma["parent"]
    W: list[np.ndarray | None] = [None] * n_nodes

    for i in range(n_nodes):
        p = jma["pos"][frame_idx, i] * HALO_UNIT_TO_METERS
        if i == 0 and zero_root_xy:
            p = np.array([0.0, 0.0, p[2]], dtype=np.float64)
        q = jma["quat"][frame_idx, i].copy()
        if conjugate_quat:
            q[:3] = -q[:3]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R.from_quat(q).as_matrix()
        M[:3, 3] = p
        W[i] = M if parent[i] == -1 else (W[parent[i]] @ M)

    return {nm: W[i] for i, nm in enumerate(jma["node_names"]) if W[i] is not None}


def _resolve_material_textures(root: ET.Element, dae_dir: Path) -> dict[str, dict]:
    """Map COLLADA material id -> {'tex': Path | None, 'rgba': [r,g,b,a]}."""
    images: dict[str, Path] = {}
    for img in root.findall(".//c:library_images/c:image", NS):
        init = img.find("c:init_from", NS)
        if init is not None and init.text:
            p = dae_dir / init.text.strip()
            if p.exists():
                images[img.attrib["id"]] = p

    effects: dict[str, dict] = {}
    for eff in root.findall(".//c:library_effects/c:effect", NS):
        eid = eff.attrib["id"]
        newparams: dict[str, str] = {}
        for np_el in eff.findall(".//c:newparam", NS):
            sid = np_el.attrib.get("sid", "")
            surf = np_el.find("c:surface/c:init_from", NS)
            samp = np_el.find("c:sampler2D/c:source", NS)
            if surf is not None and surf.text:
                newparams[sid] = surf.text.strip()
            elif samp is not None and samp.text:
                newparams[sid] = samp.text.strip()

        tex_path: Path | None = None
        rgba = [0.75, 0.78, 0.80, 1.0]
        diff = eff.find(".//c:diffuse", NS)
        if diff is not None:
            tex_el = diff.find("c:texture", NS)
            col_el = diff.find("c:color", NS)
            if tex_el is not None:
                ref = tex_el.attrib.get("texture", "")
                for _ in range(4):
                    if ref in images:
                        tex_path = images[ref]
                        break
                    if ref in newparams:
                        ref = newparams[ref]
                    else:
                        break
            elif col_el is not None and col_el.text:
                vals = [float(v) for v in col_el.text.split()[:4]]
                if len(vals) == 3:
                    vals.append(1.0)
                if len(vals) == 4:
                    rgba = vals
        # Check emission for emissive accents like grunt_illum
        emis = eff.find(".//c:emission/c:color", NS)
        if tex_path is None and emis is not None and emis.text:
            ev = [float(v) for v in emis.text.split()[:4]]
            if sum(ev[:3]) > 0.2:
                rgba = [min(1.0, ev[0] + 0.1), min(1.0, ev[1] + 0.35), min(1.0, ev[2] + 0.45), 1.0]
        effects[eid] = {"tex": tex_path, "rgba": rgba}

    mats: dict[str, dict] = {}
    for mat in root.findall(".//c:library_materials/c:material", NS):
        mid = mat.attrib["id"]
        ie = mat.find("c:instance_effect", NS)
        if ie is not None:
            ref = ie.attrib.get("url", "").lstrip("#")
            mats[mid] = effects.get(ref, {"tex": None, "rgba": [0.75, 0.78, 0.80, 1.0]})
    return mats


def parse_dae_skinned_meshes(dae_path: Path) -> tuple[list[dict], dict[str, dict]]:
    """Parse all skinned geometries, vertex weights, UVs, triangles, and materials from a COLLADA `.dae`."""
    tree = ET.parse(dae_path)
    root = tree.getroot()
    materials = _resolve_material_textures(root, dae_path.parent)

    # Index geometries by id
    geom_map: dict[str, dict] = {}
    for g in root.findall(".//c:library_geometries/c:geometry", NS):
        gid = g.attrib["id"]
        mesh = g.find("c:mesh", NS)
        if mesh is None:
            continue
        sources: dict[str, np.ndarray] = {}
        for src in mesh.findall("c:source", NS):
            fa = src.find("c:float_array", NS)
            acc = src.find(".//c:accessor", NS)
            if fa is not None and acc is not None and fa.text:
                stride = int(acc.attrib.get("stride", "3"))
                arr = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, stride)
                sources[src.attrib["id"]] = arr

        # Vertex position source
        verts_el = mesh.find("c:vertices", NS)
        pos_src_id = ""
        if verts_el is not None:
            for inp in verts_el.findall("c:input", NS):
                if inp.attrib.get("semantic") == "POSITION":
                    pos_src_id = inp.attrib["source"].lstrip("#")
        positions = sources[pos_src_id]

        prim_groups = []
        for prim in mesh.findall("c:triangles", NS) + mesh.findall("c:polylist", NS):
            mat_sym = prim.attrib.get("material", "")
            inputs = prim.findall("c:input", NS)
            max_off = max(int(inp.attrib["offset"]) for inp in inputs) + 1
            v_off = None
            uv_off = None
            uv_arr = None
            for inp in inputs:
                sem = inp.attrib.get("semantic", "")
                off = int(inp.attrib["offset"])
                if sem == "VERTEX":
                    v_off = off
                elif sem == "TEXCOORD" and uv_off is None:
                    uv_off = off
                    uv_arr = sources.get(inp.attrib["source"].lstrip("#"))
            p_el = prim.find("c:p", NS)
            if p_el is None or not p_el.text or v_off is None:
                continue
            p_vals = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
            vcount_el = prim.find("c:vcount", NS)
            tris_v: list[tuple[int, int, int]] = []
            tris_uv: list[tuple[int, int, int]] = []
            if vcount_el is not None and vcount_el.text:
                vcounts = np.fromstring(vcount_el.text, sep=" ", dtype=np.int64)
                cursor = 0
                for vc in vcounts:
                    poly_v = [int(p_vals[(cursor + k) * max_off + v_off]) for k in range(vc)]
                    poly_uv = [int(p_vals[(cursor + k) * max_off + uv_off]) for k in range(vc)] if uv_off is not None else [0] * vc
                    for k in range(1, vc - 1):
                        tris_v.append((poly_v[0], poly_v[k], poly_v[k + 1]))
                        tris_uv.append((poly_uv[0], poly_uv[k], poly_uv[k + 1]))
                    cursor += vc
            else:
                n_tri = len(p_vals) // (3 * max_off)
                p_mat = p_vals[: n_tri * 3 * max_off].reshape(n_tri, 3, max_off)
                tris_v = [tuple(row) for row in p_mat[:, :, v_off].tolist()]
                if uv_off is not None:
                    tris_uv = [tuple(row) for row in p_mat[:, :, uv_off].tolist()]
                else:
                    tris_uv = [(0, 0, 0)] * n_tri
            prim_groups.append({
                "material": mat_sym,
                "tris_v": np.asarray(tris_v, dtype=np.int64),
                "tris_uv": np.asarray(tris_uv, dtype=np.int64),
                "uvs": uv_arr,
            })

        geom_map[gid] = {"id": gid, "positions": positions, "prim_groups": prim_groups}

    # Parse controllers (skin weights + inv bind matrices)
    skinned_meshes = []
    for ctrl in root.findall(".//c:library_controllers/c:controller", NS):
        skin = ctrl.find("c:skin", NS)
        if skin is None:
            continue
        geom_id = skin.attrib["source"].lstrip("#")
        if geom_id not in geom_map:
            continue
        gdata = geom_map[geom_id]

        bsm_el = skin.find("c:bind_shape_matrix", NS)
        bsm = (
            np.fromstring(bsm_el.text, sep=" ", dtype=np.float64).reshape(4, 4)
            if (bsm_el is not None and bsm_el.text)
            else np.eye(4, dtype=np.float64)
        )

        # Sources inside skin
        joint_names: list[str] = []
        inv_bind: np.ndarray | None = None
        weights: np.ndarray | None = None
        skin_sources: dict[str, ET.Element] = {s.attrib["id"]: s for s in skin.findall("c:source", NS)}

        joints_el = skin.find("c:joints", NS)
        if joints_el is not None:
            for inp in joints_el.findall("c:input", NS):
                sem = inp.attrib.get("semantic", "")
                sid = inp.attrib["source"].lstrip("#")
                s_el = skin_sources[sid]
                if sem == "JOINT":
                    na = s_el.find("c:Name_array", NS)
                    if na is None:
                        na = s_el.find("c:IDREF_array", NS)
                    joint_names = [nm.strip().lower() for nm in na.text.split()]
                elif sem == "INV_BIND_MATRIX":
                    fa = s_el.find("c:float_array", NS)
                    inv_bind = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, 4, 4)

        vw_el = skin.find("c:vertex_weights", NS)
        j_off, w_off = 0, 1
        for inp in vw_el.findall("c:input", NS):
            sem = inp.attrib.get("semantic", "")
            if sem == "JOINT":
                j_off = int(inp.attrib["offset"])
            elif sem == "WEIGHT":
                w_off = int(inp.attrib["offset"])
                sid = inp.attrib["source"].lstrip("#")
                fa = skin_sources[sid].find("c:float_array", NS)
                weights = np.fromstring(fa.text, sep=" ", dtype=np.float64)
        vw_stride = max(j_off, w_off) + 1
        vcount = np.fromstring(vw_el.find("c:vcount", NS).text, sep=" ", dtype=np.int64)
        v_raw = np.fromstring(vw_el.find("c:v", NS).text, sep=" ", dtype=np.int64)

        n_verts = len(gdata["positions"])
        # Store up to 4 influences per vertex (standard LBS)
        v_joints = np.zeros((n_verts, 4), dtype=np.int64)
        v_weights = np.zeros((n_verts, 4), dtype=np.float64)
        cursor = 0
        for vi in range(n_verts):
            cnt = int(vcount[vi])
            pairs = []
            for k in range(cnt):
                ji = int(v_raw[(cursor + k) * vw_stride + j_off])
                wi = int(v_raw[(cursor + k) * vw_stride + w_off])
                if ji >= 0:
                    pairs.append((ji, float(weights[wi])))
            cursor += cnt
            pairs.sort(key=lambda x: -x[1])
            pairs = pairs[:4]
            wsum = sum(w for _, w in pairs)
            if wsum > 1e-8:
                for slot, (ji, w) in enumerate(pairs):
                    v_joints[vi, slot] = ji
                    v_weights[vi, slot] = w / wsum
            else:
                v_joints[vi, 0] = 0
                v_weights[vi, 0] = 1.0

        skinned_meshes.append({
            "geom_id": geom_id,
            "positions": gdata["positions"],
            "prim_groups": gdata["prim_groups"],
            "bsm": bsm,
            "joint_names": joint_names,
            "inv_bind": inv_bind,
            "v_joints": v_joints,
            "v_weights": v_weights,
        })

    return skinned_meshes, materials


def _shortest_arc_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R such that R @ u == v (both unit vectors)."""
    u = u / max(np.linalg.norm(u), 1e-12)
    v = v / max(np.linalg.norm(v), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        # 180 deg around any orthogonal axis
        orth = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, orth)
        axis /= np.linalg.norm(axis)
        return R.from_rotvec(math.pi * axis).as_matrix()
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    axis /= s
    ang = math.atan2(s, dot)
    return R.from_rotvec(ang * axis).as_matrix()


def compute_bungie_to_dae_fixes(
    jma: dict,
    bind_world_dae: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute per-bone 4x4 local frame alignment M_dae_to_bungie[b] = R_bungie_bind[b]^T @ R_dae_bind[b].

    Maps a point `v_dae_local = IBM_dae[b] @ v_bind` from DAE bone-local coordinates into
    Bungie bone-local coordinates (`v_bungie_local = M_dae_to_bungie[b] @ v_dae_local`),
    so that `p_dae -> p_jma` and `W_jma[b] @ M_dae_to_bungie[b] @ IBM_dae[b]` produces
    exact, distortion-free Bungie LBS!
    """
    node_names = jma["node_names"]
    parent = jma["parent"]
    children: dict[int, list[int]] = {i: [] for i in range(len(node_names))}
    for i, pi in enumerate(parent):
        if pi >= 0:
            children[pi].append(i)

    # First pass: solve R_d2b such that R_d2b @ p_dae == p_jma for every bone with >= 1 child
    fixes: dict[str, np.ndarray] = {}
    for i, nm in enumerate(node_names):
        if nm not in bind_world_dae:
            fixes[nm] = np.eye(4, dtype=np.float64)
            continue
        p_jma_list = []
        p_dae_list = []
        M_p_inv = np.linalg.inv(bind_world_dae[nm])
        for ci in children[i]:
            cnm = node_names[ci]
            if cnm not in bind_world_dae:
                continue
            pj = jma["pos"][0, ci] * HALO_UNIT_TO_METERS
            pd = (M_p_inv @ bind_world_dae[cnm])[:3, 3]
            if np.linalg.norm(pj) > 1e-4 and np.linalg.norm(pd) > 1e-4:
                p_jma_list.append(pj)
                p_dae_list.append(pd)

        R_d2b = np.eye(3, dtype=np.float64)
        if len(p_jma_list) >= 2:
            # Exact Kabsch / Procrustes SVD: find R_d2b minimizing ||R_d2b @ pd - pj||^2
            A = np.asarray(p_dae_list, dtype=np.float64)  # source: DAE
            B = np.asarray(p_jma_list, dtype=np.float64)  # target: Bungie JMA
            H = A.T @ B
            U, S, Vt = np.linalg.svd(H)
            if S[1] > 1e-5:
                Rm = Vt.T @ U.T
                if np.linalg.det(Rm) < 0:
                    Vt[-1, :] *= -1
                    Rm = Vt.T @ U.T
                R_d2b = Rm
            else:
                R_d2b = _shortest_arc_rot(A[0], B[0])
        elif len(p_jma_list) == 1:
            R_d2b = _shortest_arc_rot(p_dae_list[0], p_jma_list[0])
        else:
            R_d2b = None  # type: ignore

        if R_d2b is not None:
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = R_d2b
            fixes[nm] = M

    # Second pass: resolve leaf bones (`head`, `l_foot`, `r_foot`, `l_forearm`, `r_forearm`)
    # Parent's Bungie bind world rotation is R_p_bungie = R_p_dae @ R_d2b[p]^T.
    # For a leaf bone, its Bungie bind orientation continues from R_p_bungie, so:
    # R_d2b[leaf] = R_p_bungie^T @ R_leaf_dae.
    for i, nm in enumerate(node_names):
        if nm in fixes:
            continue
        pi = parent[i]
        if pi >= 0 and node_names[pi] in bind_world_dae and nm in bind_world_dae:
            pnm = node_names[pi]
            R_p_dae = bind_world_dae[pnm][:3, :3]
            R_p_d2b = fixes.get(pnm, np.eye(4))[:3, :3]
            R_p_bungie = R_p_dae @ R_p_d2b.T
            R_leaf_dae = bind_world_dae[nm][:3, :3]
            R_d2b = R_p_bungie.T @ R_leaf_dae
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = R_d2b
            fixes[nm] = M
        else:
            fixes[nm] = np.eye(4, dtype=np.float64)

    return fixes


def optimize_bungie_bone_rolls(
    jma: dict,
    bind_world: dict[str, np.ndarray],
    fixes: dict[str, np.ndarray],
    cross_edges: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]],
) -> dict[str, np.ndarray]:
    """Refine the 1D roll angle around each bone's JMA +X axis in topological order to eliminate candy-wrapper twist!

    `cross_edges[(bone, parent)]` is a list of `(p_bone_bind, p_parent_bind, rest_len)` across the joint seam.
    """
    W0 = compute_jma_world_matrices(jma, 0, conjugate_quat=True, zero_root_xy=True)
    parent = jma["parent"]
    nnames = jma["node_names"]
    has_child = set(pi for pi in parent if pi >= 0)
    inv_bw = {k: np.linalg.inv(v) for k, v in bind_world.items()}

    for i, b in enumerate(nnames):
        pi = parent[i]
        if pi < 0 or b not in bind_world or b not in W0:
            continue
        pnm = nnames[pi]
        if pnm not in bind_world or pnm not in W0:
            continue
        elist = cross_edges.get((b, pnm), [])
        if len(elist) < 2:
            continue
        sample = elist[:100]
        p1s = np.asarray([e[0] for e in sample], dtype=np.float64)
        p2s = np.asarray([e[1] for e in sample], dtype=np.float64)
        L0s = np.asarray([e[2] for e in sample], dtype=np.float64)

        Mp = W0[pnm] @ fixes[pnm] @ inv_bw[pnm]
        q2s = (p2s @ Mp[:3, :3].T) + Mp[:3, 3][None, :]

        R_base = fixes[b][:3, :3].copy()
        best_deg, best_err = 0.0, 1e9
        for deg in np.linspace(-180.0, 180.0, 72, endpoint=False):
            Rx = R.from_euler("x", deg, degrees=True).as_matrix()
            M_fix = np.eye(4, dtype=np.float64)
            M_fix[:3, :3] = Rx @ R_base
            Mb = W0[b] @ M_fix @ inv_bw[b]
            q1s = (p1s @ Mb[:3, :3].T) + Mb[:3, 3][None, :]
            lens = np.linalg.norm(q2s - q1s, axis=1)
            err = float(np.mean(np.abs(lens / L0s - 1.0)))
            if err < best_err:
                best_err = err
                best_deg = float(deg)
        fixes[b][:3, :3] = R.from_euler("x", best_deg, degrees=True).as_matrix() @ R_base
    return fixes


def deform_skinned_mesh(
    sm: dict,
    world_mats: dict[str, np.ndarray],
    bone_fixes: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply exact Linear-Blend Skinning: v' = sum_k w_k * (W[j_k] @ R_fix[j_k] @ IBM[j_k] @ BSM @ v)."""
    pos = sm["positions"]
    n_v = len(pos)
    pos_h = np.concatenate([pos, np.ones((n_v, 1), dtype=np.float64)], axis=1)
    # Transform by bind_shape_matrix once
    pos_bind = pos_h @ sm["bsm"].T  # (N, 4)

    n_j = len(sm["joint_names"])
    skin_mats = np.zeros((n_j, 4, 4), dtype=np.float64)
    for ji, jname in enumerate(sm["joint_names"]):
        ibm = sm["inv_bind"][ji]
        W = world_mats.get(jname)
        if W is None:
            # Fallback to bind world pose if bone is not in JMA
            W = np.linalg.inv(ibm)
            R_fix = np.eye(4, dtype=np.float64)
        else:
            R_fix = bone_fixes.get(jname, np.eye(4, dtype=np.float64)) if bone_fixes else np.eye(4, dtype=np.float64)
        skin_mats[ji] = W @ R_fix @ ibm

    out = np.zeros((n_v, 3), dtype=np.float64)
    for slot in range(4):
        w = sm["v_weights"][:, slot]
        mask = w > 1e-8
        if not np.any(mask):
            continue
        jidx = sm["v_joints"][mask, slot]
        M = skin_mats[jidx]  # (K, 4, 4)
        p = pos_bind[mask]   # (K, 4)
        tp = np.einsum("kij,kj->ki", M[:, :3, :], p)
        out[mask] += tp * w[mask, None]
    return out


def write_obj(path: Path, verts: np.ndarray, tris_v: np.ndarray, uvs: np.ndarray | None, tris_uv: np.ndarray) -> None:
    """Write a clean Wavefront OBJ with vertex positions and UVs."""
    lines = ["# Baked Bungie Halo 2 LBS frame\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    has_uv = uvs is not None and len(uvs) > 0
    if has_uv:
        for uv in uvs:
            lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for tv, tuv in zip(tris_v, tris_uv):
            lines.append(
                f"f {tv[0]+1}/{tuv[0]+1} {tv[1]+1}/{tuv[1]+1} {tv[2]+1}/{tuv[2]+1}\n"
            )
    else:
        for tv in tris_v:
            lines.append(f"f {tv[0]+1} {tv[1]+1} {tv[2]+1}\n")
    path.write_text("".join(lines))


def bake_clip(
    dae_path: Path,
    jma_path: Path,
    out_dir: Path,
    target_height: float = 1.38,
    n_keyframes: int = 8,
    yaw_deg: float = 0.0,
) -> dict:
    """Bake `n_keyframes` evenly spaced frames from `jma_path` onto `dae_path` via Bungie LBS."""
    skinned_meshes, materials = parse_dae_skinned_meshes(dae_path)
    jma = parse_jma_full(jma_path)
    T = jma["n_frames"]
    frame_indices = np.linspace(0, max(T - 1, 0), n_keyframes, endpoint=False).astype(int).tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy textures once into out_dir/textures/
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(exist_ok=True)
    mat_tex_rel: dict[str, str | None] = {}
    mat_rgba: dict[str, list[float]] = {}
    for mid, minfo in materials.items():
        mat_rgba[mid] = minfo["rgba"]
        if minfo["tex"] is not None:
            dst = tex_dir / minfo["tex"].name
            if not dst.exists():
                shutil.copy2(minfo["tex"], dst)
            mat_tex_rel[mid] = str(dst.relative_to(out_dir))
        else:
            mat_tex_rel[mid] = None

    # Compute bind-pose reference height and per-bone Bungie->DAE local axis fixes!
    bind_world = {}
    for sm in skinned_meshes:
        for ji, jname in enumerate(sm["joint_names"]):
            if jname not in bind_world:
                bind_world[jname] = np.linalg.inv(sm["inv_bind"][ji])
    bone_fixes = compute_bungie_to_dae_fixes(jma, bind_world)
    bind_meshes = [deform_skinned_mesh(sm, bind_world, None) for sm in skinned_meshes]
    # Collect cross-joint seam edges and optimize 1D bone roll to eliminate shoulder/hip twist!
    cross_edges: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for sm, vb in zip(skinned_meshes, bind_meshes):
        dom_j = [sm["joint_names"][sm["v_joints"][vi, 0]] for vi in range(len(vb))]
        for pg in sm["prim_groups"]:
            F = pg["tris_v"]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                for vi, vj in zip(F[:, a], F[:, b]):
                    ja, jb = dom_j[vi], dom_j[vj]
                    if ja != jb:
                        L0 = float(np.linalg.norm(vb[vj] - vb[vi]))
                        if L0 > 1e-4:
                            cross_edges.setdefault((ja, jb), []).append((vb[vi], vb[vj], L0))
                            cross_edges.setdefault((jb, ja), []).append((vb[vj], vb[vi], L0))
    bone_fixes = optimize_bungie_bone_rolls(jma, bind_world, bone_fixes, cross_edges)
    bind_verts = np.vstack(bind_meshes)
    bind_h = float(bind_verts[:, 2].max() - bind_verts[:, 2].min())
    scale_factor = target_height / max(bind_h, 1e-4)

    # First pass: deform all keyframes to get consistent foot Z floor across the cycle
    all_frame_meshes: list[list[np.ndarray]] = []
    min_z_all = 1e9
    for fi in frame_indices:
        W = compute_jma_world_matrices(jma, fi, conjugate_quat=True, zero_root_xy=True)
        f_verts = [deform_skinned_mesh(sm, W, bone_fixes) * scale_factor for sm in skinned_meshes]
        zmin = min(float(v[:, 2].min()) for v in f_verts)
        min_z_all = min(min_z_all, zmin)
        all_frame_meshes.append(f_verts)

    Rz = R.from_euler("z", yaw_deg, degrees=True).as_matrix()

    frames_manifest = []
    for ki, (fi, f_verts) in enumerate(zip(frame_indices, all_frame_meshes)):
        fdir = out_dir / f"f{ki:02d}"
        fdir.mkdir(exist_ok=True)
        parts = []
        p_idx = 0
        for sm, verts in zip(skinned_meshes, f_verts):
            v_norm = verts.copy()
            v_norm[:, 2] -= min_z_all
            if abs(yaw_deg) > 1e-3:
                v_norm = v_norm @ Rz.T
            for pg in sm["prim_groups"]:
                obj_path = fdir / f"part_{p_idx:02d}.obj"
                write_obj(obj_path, v_norm, pg["tris_v"], pg["uvs"], pg["tris_uv"])
                mid = pg["material"]
                parts.append({
                    "obj": str(obj_path.relative_to(out_dir)),
                    "tex": mat_tex_rel.get(mid),
                    "rgba": mat_rgba.get(mid, [0.75, 0.78, 0.80, 1.0]),
                })
                p_idx += 1
        frames_manifest.append({"keyframe": ki, "jma_frame": fi, "parts": parts})

    manifest = {
        "dae": str(dae_path),
        "jma": str(jma_path),
        "fps": jma["fps"],
        "n_jma_frames": T,
        "n_keyframes": n_keyframes,
        "target_height": target_height,
        "scale_factor": scale_factor,
        "frames": frames_manifest,
    }
    (out_dir / "baked_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[bake_bungie] Baked {n_keyframes} keyframes ({len(frames_manifest[0]['parts'])} parts/frame) from {jma_path.name} -> {out_dir}")
    return manifest


def render_verify_sheet(out_dir: Path, out_png: Path) -> None:
    """Render all baked keyframes side-by-side in MuJoCo to verify smooth Bungie LBS deformation."""
    import mujoco
    from PIL import Image, ImageDraw

    manifest = json.loads((out_dir / "baked_manifest.json").read_text())
    frames = manifest["frames"]
    n = len(frames)

    # Build a clean, well-lit MuJoCo scene with all N keyframes lined up along Y, facing +X
    assets_xml = ['<texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.55 0.70" rgb2="0.18 0.22 0.30" width="256" height="256"/>',
                  '<texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1="0.42 0.46 0.52" rgb2="0.52 0.56 0.62"/>',
                  '<material name="grid_mat" texture="grid" texrepeat="12 12" reflectance="0.08"/>']
    body_xml = ['<light pos="6 -3 7" dir="-0.5 0.2 -1" diffuse="1.1 1.1 1.1" specular="0.25 0.25 0.25" ambient="0.35 0.35 0.38"/>',
                '<light pos="-4 4 6" dir="0.4 -0.4 -0.8" diffuse="0.7 0.72 0.78"/>',
                '<geom name="floor" type="plane" size="20 20 0.1" material="grid_mat"/>']

    seen_tex: dict[str, str] = {}
    spacing = 1.55
    for ki, f in enumerate(frames):
        y = (ki - (n - 1) / 2.0) * spacing
        b_lines = [f'<body name="kf_{ki}" pos="0 {y:.3f} 0">']
        for pi, part in enumerate(f["parts"]):
            mname = f"m_{ki}_{pi}"
            obj_abs = (out_dir / part["obj"]).resolve()
            assets_xml.append(f'<mesh name="{mname}" file="{obj_abs}" inertia="shell"/>')
            if part["tex"]:
                tex_abs = str((out_dir / part["tex"]).resolve())
                if tex_abs not in seen_tex:
                    tname = f"tex_{len(seen_tex)}"
                    matname = f"mat_{len(seen_tex)}"
                    seen_tex[tex_abs] = matname
                    assets_xml.append(f'<texture name="{tname}" type="2d" file="{tex_abs}"/>')
                    assets_xml.append(f'<material name="{matname}" texture="{tname}" specular="0.25" shininess="0.3"/>')
                mat_attr = f'material="{seen_tex[tex_abs]}"'
            else:
                r, g, b, a = part["rgba"]
                mat_attr = f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"'
            b_lines.append(f'  <geom type="mesh" mesh="{mname}" {mat_attr} contype="0" conaffinity="0"/>')
        b_lines.append("</body>")
        body_xml.append("\n".join(b_lines))

    xml = f"""<mujoco model="bungie_lbs_verify">
  <visual><global offwidth="1920" offheight="640"/></visual>
  <asset>
    {chr(10).join(assets_xml)}
  </asset>
  <worldbody>
    {chr(10).join(body_xml)}
  </worldbody>
</mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Render 2 angles: front-3/4 view + side-profile view stacked vertically
    rend = mujoco.Renderer(model, height=480, width=1600)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Top row: Front-3/4 view of all 8 keyframes
    cam.lookat[:] = [0.0, 0.0, 0.65]
    cam.distance = 8.2
    cam.azimuth = 155.0
    cam.elevation = -14.0
    rend.update_scene(data, camera=cam)
    img_front = rend.render()

    # Bottom row: Side-profile view (clear stride & arm swing)
    cam.lookat[:] = [0.0, 0.0, 0.65]
    cam.distance = 8.2
    cam.azimuth = 105.0
    cam.elevation = -10.0
    rend.update_scene(data, camera=cam)
    img_side = rend.render()
    rend.close()

    stacked = np.vstack([img_front, img_side])
    im = Image.fromarray(stacked)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 1600, 28], fill=(12, 16, 22))
    draw.text((12, 6), f"BUNGIE HALO 2 LBS: {Path(manifest['jma']).name} ({n} keyframes, Front-3/4 top, Side-profile bottom)", fill=(120, 240, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)
    print(f"[bake_bungie] Saved verification contact sheet -> {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dae", type=Path, default=Path("sim/assets/sprites/Xbox - Halo 2 - Enemies - Grunt/Grunt/Grunt.dae"))
    ap.add_argument("--jma", type=Path, default=Path("sim/assets/sprites/animations/halo2/Halo2-Xbox/data/objects/characters/grunt/grunt/combat pistol move_front var0.JMA"))
    ap.add_argument("--out", type=Path, default=Path("sim/assets/sprites/mujoco_ready/grunt_halo_2/baked_combat_walk"))
    ap.add_argument("--height", type=float, default=1.38)
    ap.add_argument("--keyframes", type=int, default=8)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--verify-png", type=Path, default=Path(".agents/grunt_bungie_lbs_verify.png"))
    args = ap.parse_args()

    bake_clip(args.dae, args.jma, args.out, target_height=args.height, n_keyframes=args.keyframes, yaw_deg=args.yaw_deg)
    if args.verify_png:
        render_verify_sheet(args.out, args.verify_png)


if __name__ == "__main__":
    main()
