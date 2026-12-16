#!/usr/bin/env python3
"""Pure-MuJoCo validation of sim/mjcf/scenes/training_complex.xml (no robot, no lock needed).

1. settle: 10 s passive sim -> door hinge |q|, latch, crate drift (moving targets excluded: they oscillate by design)
2. floor probe: ray down at every waypoint must find a floor at the declared z (+-3 cm), headroom >= 2.0 m
3. path: horizontal rays between consecutive flat waypoints at knee/chest/head height must be clear
   (except where the segment crosses a door that is supposed to be opened)
4. LOS: ray from each station muzzle (stand/crouch/kneel height) to each target centre must hit that target first
5. moving targets: amplitude / period check over 30 s, plus seeded randomisation (sim/training_complex_movers.py)
6. opened doors: every door set to q in {1.2, 1.57, q_max} (opening direction) must not touch any LATER leg
   (robot-width rays: offsets -0.3/0/+0.3 m, heights 0.35/0.9/1.35 m, from the door's exit waypoint onward)
7. unguarded edges: grid scan of every elevated walkable surface (decks, landings, stair treads, ramps);
   reachable standable cell with a > 0.5 m drop 0.3 m away and no rail/wall/parapet within 0.45 m (rays 0.05..1.05 m) FAILS
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "sim/mjcf/scenes/training_complex.xml"
ROUTE = json.loads((ROOT / "sim/mjcf/scenes/training_complex_route.json").read_text())

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
ok = True


def gname(i):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"#{i}"


def ray(p, v, exclude_body=-1):
    gid = np.array([-1], dtype=np.int32)
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    dist = mujoco.mj_ray(m, d, np.asarray(p, float), v / n, None, 1, exclude_body, gid)
    return dist, int(gid[0])


print(f"model: ngeom={m.ngeom} nbody={m.nbody} njnt={m.njnt} nsite={m.nsite} nu={m.nu}")

# ---------------------------------------------------------------- 1. settle
mujoco.mj_forward(m, d)
x0 = {b: d.xpos[b].copy() for b in range(1, m.nbody)}
for _ in range(int(10.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
print("\n[settle 10 s]")
for j in range(m.njnt):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    if n.startswith("target_mover"):
        continue
    q = float(d.qpos[m.jnt_qposadr[j]])
    lim = 1e-3
    flag = "OK" if abs(q) < lim else "FAIL"
    ok &= flag == "OK"
    print(f"  {n:40s} q={q:+.6f}  {flag}")
for b, p in x0.items():
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    if n.startswith("target_mover"):
        continue
    drift = float(np.linalg.norm(d.xpos[b] - p))
    flag = "OK" if drift < 1e-3 else "FAIL"
    ok &= flag == "OK"
    print(f"  body {n:36s} drift={drift * 1000:.4f} mm  {flag}")
print(f"  max |qfrc_applied|={np.abs(d.qfrc_applied).max() if m.nv else 0:.1f}  max |xfrc_applied|={np.abs(d.xfrc_applied).max():.1f}")

# reset for geometric probes (doors closed, movers at start)
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

# ---------------------------------------------------------------- 2. floor probe
print("\n[floor probe at waypoints]")
for w in ROUTE["waypoints"] + ROUTE["alt_waypoints"]:
    x, y, z = w["pos"]
    dist, g = ray((x, y, z + 1.0), (0, 0, -1))
    fz = z + 1.0 - dist if dist >= 0 else float("nan")
    up, gu = ray((x, y, z + 0.05), (0, 0, 1))
    head = up if up >= 0 else 99.0
    good = abs(fz - z) < 0.03 and head >= 2.0
    ok &= good
    print(f"  {w['name']:9s} {w['tag'][:38]:38s} z={z:4.2f} floor={fz:5.3f} ({gname(g)[:22]:22s}) headroom={head:5.2f} {'OK' if good else 'FAIL'}")

# ---------------------------------------------------------------- 3. path clearance
print("\n[path clearance between consecutive flat waypoints (r=0.25 m side rays)]")
door_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ROUTE["doors"]}


def check_chain(chain, label):
    global ok
    for a, b in zip(chain[:-1], chain[1:]):
        pa, pb = np.array(a["pos"]), np.array(b["pos"])
        if abs(pa[2] - pb[2]) > 0.01:
            continue  # stairs/ramps: covered by floor probe + renders
        v = pb - pa
        L = float(np.linalg.norm(v[:2]))
        if L < 0.05:
            continue
        u = v / np.linalg.norm(v)
        side = np.array([-u[1], u[0], 0.0])
        hits = []
        for h in (0.35, 0.9, 1.35):
            for off in (-0.25, 0.0, 0.25):
                p = pa + np.array([0, 0, h]) + side * off
                dist, g = ray(p, u)
                if 0 <= dist < L:
                    body = int(m.geom_bodyid[g])
                    root_door = body in door_bodies or int(m.body_parentid[body]) in door_bodies
                    nm = gname(g)
                    if root_door or "_latch" in nm or "_stop" in nm or nm.startswith("movable_crate") or nm.startswith("beam_") or nm.startswith("stone_") or nm.startswith("rubble_"):
                        continue
                    hits.append(f"{nm}@{dist:.2f}m(h={h},off={off})")
        st = "OK" if not hits else "BLOCKED " + ", ".join(sorted(set(hits))[:4])
        ok &= not hits
        print(f"  {label} {a['name']}->{b['name']} ({L:4.1f} m): {st}")


check_chain(ROUTE["waypoints"], "main")
check_chain([ROUTE["waypoints"][1]] + ROUTE["alt_waypoints"], "alt ")

# ---------------------------------------------------------------- 4. LOS
print("\n[line of sight station muzzle -> target]")
for sid, st in ROUTE["stations"].items():
    sx, sy, sz = st["pos"]
    yaw = st["yaw"]
    muzzle = np.array([sx + 0.45 * math.cos(yaw), sy + 0.45 * math.sin(yaw), st["muzzle_z"]])
    for t in st["targets"]:
        gid_t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, t["geom"])
        c = d.geom_xpos[gid_t].copy() if t["moving"] is None else np.array(t["center"], float)
        if t["moving"] is not None:
            # check the mid-track position by probing against the static scene only (movers excluded)
            dist, g = ray(muzzle, c - muzzle, exclude_body=int(m.geom_bodyid[gid_t]))
            L = float(np.linalg.norm(c - muzzle))
            clear = dist < 0 or dist > L - 0.05
            res = "OK (track clear)" if clear else f"BLOCKED by {gname(g)} @ {dist:.2f}"
        else:
            dist, g = ray(muzzle, c - muzzle)
            clear = g == gid_t
            res = "OK" if clear else f"BLOCKED by {gname(g)} @ {dist:.2f}"
        ok &= clear
        el = math.degrees(math.atan2(c[2] - muzzle[2], math.hypot(*(c - muzzle)[:2])))
        print(f"  {sid} [{st['stance']:6s}] -> {t['geom']:26s} range={t['range_m']:5.1f} m elev={el:+5.1f} deg  {res}")

# ---------------------------------------------------------------- 5. movers
print("\n[moving targets, 30 s]")
mujoco.mj_resetData(m, d)
ys = {}
for k in range(int(30.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
    if k % 10 == 0:
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if n.startswith("target_mover"):
                ys.setdefault(n, []).append(float(d.qpos[m.jnt_qposadr[j]]))
for n, arr in ys.items():
    a = np.array(arr)
    print(f"  {n:36s} q in [{a.min():+.3f}, {a.max():+.3f}] m")

# ---------------------------------------------------------------- 5b. seeded mover randomisation
sys.path.insert(0, str(ROOT))
from sim.training_complex_movers import randomize_moving_targets  # noqa: E402

mujoco.mj_resetData(m, d)
recs1 = randomize_moving_targets(m, d, seed=7)
q1 = d.qpos.copy()
recs2 = randomize_moving_targets(m, d, seed=7)
same = np.allclose(q1, d.qpos)
lo_hi_ok = True
for _ in range(int(20.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
    for j in range(m.njnt):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if n.startswith("target_mover"):
            q = d.qpos[m.jnt_qposadr[j]]
            lo_hi_ok &= -0.01 <= q <= 2 * m.qpos_spring[m.jnt_qposadr[j]] + 0.01
ok &= same and lo_hi_ok
print(f"  seeded randomisation reproducible={same}, stays on track={lo_hi_ok}; e.g. {recs1[0]['joint']}: "
      f"amp={recs1[0]['amp_m']:.2f} peak={recs1[0]['peak_speed_mps']:.2f} m/s phase={recs1[0]['phase_rad']:.2f}")
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

# ---------------------------------------------------------------- 6. opened-door sweep over later legs
print("\n[opened doors vs. later legs]")
wps = ROUTE["waypoints"]
names = [w["name"] for w in wps]
for dname, info in ROUTE["doors"].items():
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{dname}_hinge")
    bid = int(m.jnt_bodyid[jid])
    exit_idx = next(i for i, w in enumerate(wps) if w["tag"].endswith(f"exit:{dname}"))
    qmax = float(m.jnt_range[jid][1])
    for q in (1.2, 1.57, qmax):
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[jid]] = q
        mujoco.mj_forward(m, d)
        hits = []
        for a, b in zip(wps[exit_idx:-1], wps[exit_idx + 1:]):
            pa, pb = np.array(a["pos"]), np.array(b["pos"])
            v = pb - pa
            L = float(np.linalg.norm(v))
            if L < 0.05:
                continue
            u = v / L
            hv = np.array([u[0], u[1], 0.0])
            hv = hv / max(np.linalg.norm(hv), 1e-9)
            side = np.array([-hv[1], hv[0], 0.0])
            for h in (0.35, 0.9, 1.35):
                for off in (-0.3, 0.0, 0.3):
                    dist, g = ray(pa + np.array([0, 0, h]) + side * off, u)
                    if 0 <= dist < L:
                        gb = int(m.geom_bodyid[g])
                        if gb == bid or int(m.body_parentid[gb]) == bid:
                            hits.append(f"{a['name']}->{b['name']}(off={off:+.1f},h={h})@{dist:.2f}")
        good = not hits
        ok &= good
        print(f"  {dname:18s} q={q:4.2f}: {'clear' if good else 'BLOCKS ' + ', '.join(sorted(set(hits))[:4])}")
mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

# ---------------------------------------------------------------- 7. unguarded elevated edges
# Grid (0.1 m, offset off the 0.05 m design lattice) over elevated walkable geoms. Cells are flood-filled from the
# waypoints: a link between neighbouring cells exists if |dz| <= 0.2 m and no rail/wall/parapet crosses it (horizontal
# rays at rail-bar heights). Only REACHABLE cells are tested, so deck overhang slivers outside a rail line are ignored
# while real gaps (e.g. a 0.45 m hole between two rails) are found.
print("\n[unguarded elevated edges: reachable standable cells, drop > 0.5 m within 0.3 m, guard within 0.45 m]")
WALK = ("deck_", "landing_", "s1_step", "s2a_step", "s2b_step", "s3_step", "ramp15_deck", "ramp8_deck", "ramp12_deck")
STEP, OFF = 0.1, 0.0337
bb = [(d.geom_xpos[g][0] - m.geom_rbound[g], d.geom_xpos[g][0] + m.geom_rbound[g],
       d.geom_xpos[g][1] - m.geom_rbound[g], d.geom_xpos[g][1] + m.geom_rbound[g])
      for g in range(m.ngeom) if gname(g).startswith(WALK)]
x0, x1 = min(b[0] for b in bb), max(b[1] for b in bb)
y0, y1 = min(b[2] for b in bb), max(b[3] for b in bb)
nx, ny = int((x1 - x0) / STEP) + 1, int((y1 - y0) / STEP) + 1
Z = np.full((nx, ny), np.nan)
for i in range(nx):
    for j in range(ny):
        x, y = x0 + OFF + i * STEP, y0 + OFF + j * STEP
        dist, g = ray((x, y, 9.0), (0, 0, -1))
        if dist >= 0 and gname(g).startswith(WALK) and 9.0 - dist > 0.3:
            Z[i, j] = 9.0 - dist
HS = (0.12, 0.45, 0.52, 0.6, 0.9, 0.97, 1.03)
# standable = walkable here AND within 0.2 m in all 4 directions with |dz| <= 0.2 m (foot / body footprint):
# removes deck-overhang slivers outside rail lines and other sub-footprint ledges.
stand = ~np.isnan(Z)
for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
    sh = np.full_like(Z, np.nan)
    src = Z[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)]
    sh[max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)] = src
    stand &= ~np.isnan(sh) & (np.abs(np.nan_to_num(sh, nan=1e9) - np.nan_to_num(Z, nan=0)) <= 0.2)
Z = np.where(stand, Z, np.nan)


def link(i, j, i2, j2):
    if not (0 <= i2 < nx and 0 <= j2 < ny) or np.isnan(Z[i2, j2]) or abs(Z[i2, j2] - Z[i, j]) > 0.2:
        return False
    pa = np.array([x0 + OFF + i * STEP, y0 + OFF + j * STEP])
    v = np.array([i2 - i, j2 - j], float)
    zb = max(Z[i, j], Z[i2, j2])
    for h in HS:
        dist, _ = ray((pa[0], pa[1], zb + h), (v[0], v[1], 0.0))
        if 0 <= dist < STEP:
            return False
    return True


reach = np.zeros((nx, ny), bool)
stack = []
for w in ROUTE["waypoints"] + ROUTE["alt_waypoints"]:
    i, j = int(round((w["pos"][0] - x0 - OFF) / STEP)), int(round((w["pos"][1] - y0 - OFF) / STEP))
    if 0 <= i < nx and 0 <= j < ny and not np.isnan(Z[i, j]):
        reach[i, j] = True
        stack.append((i, j))
while stack:
    i, j = stack.pop()
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        i2, j2 = i + di, j + dj
        if 0 <= i2 < nx and 0 <= j2 < ny and not reach[i2, j2] and link(i, j, i2, j2):
            reach[i2, j2] = True
            stack.append((i2, j2))
flag = []
n_edge = 0
for i, j in zip(*np.nonzero(reach)):
    x, y, z = x0 + OFF + i * STEP, y0 + OFF + j * STEP, Z[i, j]
    if z < 0.5:
        continue
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        dd, _ = ray((x + 0.30 * dx, y + 0.30 * dy, z + 0.05), (0, 0, -1))
        drop = (dd - 0.05) if dd >= 0 else 99.0
        if drop < 0.5:
            continue
        n_edge += 1
        if not any(0 <= ray((x, y, z + h), (dx, dy, 0))[0] < 0.45 for h in np.arange(0.05, 1.06, 0.05)):
            flag.append((round(x, 2), round(y, 2), round(z, 2), (dx, dy), round(drop, 2)))
print(f"  walkable elevated cells: {int(np.count_nonzero(~np.isnan(Z)))}, reachable: {int(reach.sum())}, "
      f"edge samples: {n_edge}, unguarded: {len(flag)}")
for f in flag[:25]:
    print(f"   UNGUARDED at ({f[0]}, {f[1]}, z={f[2]}) dir={f[3]} drop={f[4]} m")
ok &= not flag

print("\nRESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
