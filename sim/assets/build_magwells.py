"""Box-decomposed collision for box-magazine weapons (rifles + pistols).

MuJoCo collides a mesh through its convex hull, so a receiver's hull fills its own magwell: a separate magazine body
gets pushed out with 25-35 mm of penetration and can never seat. This script keeps the original meshes as visuals and
writes a collision model made only of boxes:

  gun      voxel boxes of the gun parts (greedy-merged), with the magwell volume carved out, plus precise wall boxes
           lining the well (inner clearance per side) and a stop box at the seat
  magazine two boxes in the magazine frame: the part that slides into the well, and the part below it

Frames: weapon frame of the part OBJs (+X muzzle, +Z up, origin at the main grip). The magazine frame has its origin at
the seat point (top centre of the seated magazine), z along the insertion axis (bottom -> top) and x along the muzzle
direction made orthogonal to z. Output: sim/assets/<id>/magwell.yaml. Run with the sim python (trimesh, numpy, yaml).
"""
import glob
import os
import sys

import numpy as np
import trimesh
import yaml

ASSETS = os.path.dirname(os.path.abspath(__file__))

# weapon -> magazine part indices (seated magazine; visual check in .agents/tmp/pistol_mags.png / rifle renders),
# voxel pitch, wall clearance per side, wall thickness, magazine-release side (+1 left / -1 right of the gun)
WEAPONS = {
    "sig_mcx_spear": dict(mag=[35], pitch=0.008, clr=0.0015, wall=0.005, release_side=+1),
    "m4a1": dict(mag=[8], pitch=0.008, clr=0.0015, wall=0.005, release_side=-1),
    "gd_rm277": dict(mag=[13], pitch=0.008, clr=0.0015, wall=0.005, release_side=+1, exclude=[1]),
    "glock_17": dict(mag=[4, 5], pitch=0.004, clr=0.001, wall=0.0025, release_side=+1),
    "glock_34": dict(mag=[3, 4], pitch=0.004, clr=0.001, wall=0.0025, release_side=+1),
}


def _parts(wid):
    files = sorted(glob.glob(f"{ASSETS}/{wid}/{wid}_part_*.obj"))
    return {int(f[-6:-4]): trimesh.load(f, force="mesh") for f in files}


def _greedy_boxes(occ):
  """Merge a boolean voxel grid into axis-aligned boxes (grow along x, then y, then z). Returns [(lo_idx, hi_idx)]."""
  occ = occ.copy(); boxes = []
  nx, ny, nz = occ.shape
  for i, j, k in zip(*np.nonzero(occ)):
    if not occ[i, j, k]:
      continue
    i1 = i + 1
    while i1 < nx and occ[i1, j, k]:
      i1 += 1
    j1 = j + 1
    while j1 < ny and occ[i:i1, j1, k].all():
      j1 += 1
    k1 = k + 1
    while k1 < nz and occ[i:i1, j:j1, k1].all():
      k1 += 1
    occ[i:i1, j:j1, k:k1] = False
    boxes.append(((i, j, k), (i1, j1, k1)))
  return boxes


def build(wid, cfg):
  parts = _parts(wid)
  ex = set(cfg.get("exclude", []))
  mag = trimesh.util.concatenate([parts[i] for i in cfg["mag"]])
  gun_ids = [i for i in parts if i not in cfg["mag"] and i not in ex]

  # --- magazine frame
  v = mag.vertices; lo, hi = mag.bounds; h = hi[2] - lo[2]
  top = v[v[:, 2] > hi[2] - 0.25 * h]; bot = v[v[:, 2] < lo[2] + 0.25 * h]
  z = top.mean(0) - bot.mean(0); z /= np.linalg.norm(z)
  x = np.array([1.0, 0, 0]) - z[0] * z; x /= np.linalg.norm(x); y = np.cross(z, x)
  R = np.stack([x, y, z], 1)                                   # columns = magazine axes in the weapon frame
  loc = (v - 0) @ R                                            # coordinates in the rotated (not yet shifted) frame
  seat_loc = np.array([np.median(loc[loc[:, 2] > loc[:, 2].max() - 0.01, 0]),
                       0.5 * (loc[:, 1].min() + loc[:, 1].max()), loc[:, 2].max()])
  seat = R @ seat_loc
  ml = loc - seat_loc                                          # magazine vertices in the magazine frame (c <= 0)

  # --- well depth: walk down the magazine centreline until it leaves every gun part's hull
  hulls = []
  for i in gun_ids:
    if parts[i].extents.min() > 1e-3:
      hh = parts[i].convex_hull; hulls.append((hh.face_normals, hh.triangles[:, 0]))
  inside = lambda pt, H: bool(np.all(np.einsum("ij,ij->i", H[0], pt[None] - H[1]) <= 1e-6))
  depth = 0.0
  for c in np.arange(-0.002, ml[:, 2].min(), -0.002):
    p = seat + R @ np.array([0.0, 0.0, c])
    if not any(inside(p, H) for H in hulls):
      break
    depth = -c
  depth = min(max(depth, 0.02), -ml[:, 2].min() - 0.01)   # at least 1 cm of magazine stays out to grab

  def _box(sel):
    a = ml[sel]; l, u = a.min(0), a.max(0)
    return {"center": [round(float(t), 5) for t in 0.5 * (l + u)], "half": [round(float(t), 5) for t in 0.5 * (u - l)]}

  top_box = _box(ml[:, 2] >= -depth)
  bot_box = _box(ml[:, 2] < -depth) if (ml[:, 2] < -depth).any() else None
  # the sliding box is centred on the axis (x, y centre of the top section) so the walls fit it exactly
  ha, hb = top_box["half"][0], top_box["half"][1]; ca, cb = top_box["center"][0], top_box["center"][1]

  # --- walls (magazine frame): inner faces at half + clr, thickness wall, from the seat down to the well mouth
  clr, wt, p = cfg["clr"], cfg["wall"], cfg["pitch"]
  wall_len = depth + 0.004; wc = -0.5 * depth + 0.002 - 0.002
  ia, ib = ha + clr, hb + clr
  walls = [
    {"name": "wall_front", "center": [ca + ia + wt / 2, cb, wc], "half": [wt / 2, ib + wt, wall_len / 2]},
    {"name": "wall_back", "center": [ca - ia - wt / 2, cb, wc], "half": [wt / 2, ib + wt, wall_len / 2]},
    {"name": "wall_left", "center": [ca, cb + ib + wt / 2, wc], "half": [ia, wt / 2, wall_len / 2]},
    {"name": "wall_right", "center": [ca, cb - ib - wt / 2, wc], "half": [ia, wt / 2, wall_len / 2]},
    {"name": "stop", "center": [ca, cb, wt / 2], "half": [ia + wt, ib + wt, wt / 2]},
  ]
  for w in walls:
    w["center"] = [round(float(t), 5) for t in w["center"]]; w["half"] = [round(float(t), 5) for t in w["half"]]

  # --- voxelise the gun parts in the weapon frame
  glo = np.min([parts[i].bounds[0] for i in gun_ids], 0) - p; ghi = np.max([parts[i].bounds[1] for i in gun_ids], 0) + p
  shape = np.ceil((ghi - glo) / p).astype(int); occ = np.zeros(shape, bool)
  for i in gun_ids:
    m = parts[i]
    if m.extents.max() < 1.5 * p:
      continue                                                  # pins / screws: no collision
    try:
      vg = m.voxelized(p).fill()
    except Exception:
      vg = m.voxelized(p)
    pts = vg.points
    idx = np.floor((pts - glo) / p).astype(int)
    idx = idx[(idx >= 0).all(1) & (idx < shape).all(1)]
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
  # carve the well: voxel centres inside the wall outer boundary, from below the mouth to the top of the stop
  gi = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
  ctr = glo + (gi + 0.5) * p
  cl = (ctr - seat) @ R
  oa, ob = ia + wt + 0.5 * p, ib + wt + 0.5 * p
  carve = (np.abs(cl[:, 0] - ca) < oa) & (np.abs(cl[:, 1] - cb) < ob) & (cl[:, 2] < wt + 0.5 * p) & (cl[:, 2] > -depth - 0.2)
  occ.reshape(-1)[carve] = False
  boxes = []
  for (l, u) in _greedy_boxes(occ):
    l = glo + np.array(l) * p; u = glo + np.array(u) * p
    boxes.append({"center": [round(float(t), 5) for t in 0.5 * (l + u)], "half": [round(float(t), 5) for t in 0.5 * (u - l)]})

  # magazine release: a small button on the gun at the front-top corner of the well, on the release side
  rel_loc = np.array([ca + ia + wt, cb + cfg["release_side"] * (ib + wt + 0.002), -0.15 * depth])
  out = {
    "magazine_parts": cfg["mag"], "exclude_parts": sorted(ex),
    "seat_m": [round(float(t), 5) for t in seat],
    "frame_R": [[round(float(t), 5) for t in r] for r in R],    # rows of R; magazine axes are its columns
    "well_depth_m": round(float(depth), 4), "clearance_m": clr, "voxel_pitch_m": p,
    "magazine_boxes": [b for b in (top_box, bot_box) if b],
    "magwell_walls": walls,
    "release_button_m": [round(float(t), 5) for t in (seat + R @ rel_loc)],
    "gun_boxes": boxes,
  }
  yaml.safe_dump(out, open(f"{ASSETS}/{wid}/magwell.yaml", "w"), sort_keys=False, default_flow_style=None)
  print(f"{wid:14s} depth {depth*100:4.1f} cm | mag box half {[round(t*1000,1) for t in top_box['half']]} mm | "
        f"{len(boxes)} gun boxes | axis {np.round(z, 3)}")


if __name__ == "__main__":
  for w in (sys.argv[1:] or WEAPONS):
    build(w, WEAPONS[w])
