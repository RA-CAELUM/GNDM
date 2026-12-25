#!/usr/bin/env python3
"""Live 3D MuJoCo Interactive 100v100 Hybrid Wargame (Humanoid Squads + UMBTs + ISR Drones).

Generates the REAL 3D procedural theater MJCF (`sim/mjcf/generate_theater.py`: heightfield
hills, rivers, roads, forests, buildings), populates all 228 units (100v100 humanoids,
8v8 UMBTs, 6v6 drones) + objective beacons as live 3D mocap models driven by
`WargameEngine` + async Gemini vs. Gemini commanders, and opens MuJoCo's native 3D
interactive viewer (`mujoco.viewer.launch_passive`) at 30-60 fps.

Usage:
  GEMINI_API_KEY="..." just wargame-3d
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.mjcf.generate_theater import write_mjcf  # noqa: E402
from sim.wargame.engine import InfantryRole, UnitKind, WargameConfig, WargameEngine  # noqa: E402
from sim.wargame.llm_commander import LLMCommander  # noqa: E402
from sim.wargame.viewer import AsyncCommanderRunner  # noqa: E402


def _yaw_quat(yaw: float) -> np.ndarray:
    hy = 0.5 * float(yaw)
    return np.array([math.cos(hy), 0.0, 0.0, math.sin(hy)], dtype=np.float64)


DECAL_DIR = REPO_ROOT / "sim" / "assets" / "class_decals"
ROLE_KEYS = {
    int(InfantryRole.RIFLEMAN): "assault",
    int(InfantryRole.SHOTGUN): "breacher",
    int(InfantryRole.SNIPER): "recon",
    int(InfantryRole.LAUNCHER): "launcher",
}


def ensure_class_decals(out_dir: Path = DECAL_DIR) -> dict[tuple[int, int], Path]:
    """Generate crisp Battlefield-style class icon PNG decals (Blue & Red variants) for G1 chest/back patches."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[tuple[int, int], Path] = {}
    sz = 256
    for tid, tname, bg, border in (
        (0, "blue", (16, 48, 96), (70, 175, 255)),
        (1, "red",  (92, 18, 20), (255, 95, 85)),
    ):
        for role_id, rname in ROLE_KEYS.items():
            p = out_dir / f"{tname}_{rname}.png"
            paths[(tid, role_id)] = p
            im = Image.new("RGB", (sz, sz), bg)
            dr = ImageDraw.Draw(im)
            # Outer tactical patch frame
            dr.rectangle([8, 8, sz - 9, sz - 9], outline=border, width=14)
            fg = (245, 248, 255)
            cx, cy = sz // 2, sz // 2

            if role_id == int(InfantryRole.RIFLEMAN):
                # Assault: bold double chevron + vertical bolt
                dr.polygon([(cx, 44), (206, 128), (176, 128), (cx, 78), (80, 128), (50, 128)], fill=fg)
                dr.polygon([(cx, 114), (206, 198), (176, 198), (cx, 148), (80, 198), (50, 198)], fill=fg)
            elif role_id == int(InfantryRole.SHOTGUN):
                # Breacher / CQB: 4-pellet starburst diamond + breech bars
                dr.polygon([(cx, 44), (208, cy), (cx, 212), (48, cy)], outline=fg, width=14)
                for ox, oy in ((-28, -28), (28, -28), (-28, 28), (28, 28)):
                    dr.ellipse([cx + ox - 16, cy + oy - 16, cx + ox + 16, cy + oy + 16], fill=fg)
            elif role_id == int(InfantryRole.SNIPER):
                # Recon / Sniper: precision crosshair reticle
                dr.ellipse([54, 54, sz - 54, sz - 54], outline=fg, width=14)
                dr.line([(cx, 32), (cx, 96)], fill=fg, width=14)
                dr.line([(cx, sz - 96), (cx, sz - 32)], fill=fg, width=14)
                dr.line([(32, cy), (96, cy)], fill=fg, width=14)
                dr.line([(sz - 96, cy), (sz - 32, cy)], fill=fg, width=14)
                dr.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=border)
            else:
                # Anti-Armor / AA Launcher: upward missile silhouette + lock-on corner brackets
                dr.polygon([(cx, 42), (cx + 28, 92), (cx + 18, 92), (cx + 18, 178), (cx + 42, 206),
                            (cx + 14, 196), (cx - 14, 196), (cx - 42, 206), (cx - 18, 178),
                            (cx - 18, 92), (cx - 28, 92)], fill=fg)
                for bx, by, sx, sy in ((40, 40, 1, 1), (216, 40, -1, 1), (40, 216, 1, -1), (216, 216, -1, -1)):
                    dr.line([(bx, by), (bx + sx * 30, by)], fill=border, width=10)
                    dr.line([(bx, by), (bx, by + sy * 30)], fill=border, width=10)

            im.save(p)
    return paths


def _add_unit_mocap_bodies(worldbody: ET.Element, eng: WargameEngine) -> tuple[list[str], list[str]]:
    """Append lightweight 3D mocap bodies for all 228 units + objective beacons into <worldbody>."""
    unit_names: list[str] = []
    for uid in range(eng.n_units):
        tid = int(eng.team[uid])
        knd = int(eng.kind[uid])
        bname = f"u_{uid}"
        unit_names.append(bname)
        b = ET.SubElement(worldbody, "body", name=bname, mocap="true", pos="0 0 -50")
        c_main = "0.18 0.52 0.95 1" if tid == 0 else "0.92 0.22 0.20 1"
        c_dark = "0.10 0.22 0.38 1" if tid == 0 else "0.38 0.10 0.10 1"
        if knd == UnitKind.INFANTRY:
            role = int(eng.role[uid])
            rkey = ROLE_KEYS.get(role, "assault")
            tkey = "blue" if tid == 0 else "red"
            decal_mat = f"mat_decal_{tkey}_{rkey}"
            # Authentic Unitree G1 chassis (silver-titanium + dark carbon joints + dark visor head, NO colored helmet)
            g1_shell = "0.68 0.71 0.75 1"
            g1_joint = "0.16 0.18 0.20 1"
            g1_visor = "0.08 0.09 0.11 1"
            ET.SubElement(b, "geom", type="capsule", fromto="0 -0.10 0.05 0 -0.10 0.64", size="0.060", rgba=g1_joint, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="capsule", fromto="0 0.10 0.05 0 0.10 0.64", size="0.060", rgba=g1_joint, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="0 0 0.92", size="0.13 0.17 0.23", rgba=g1_shell, contype="0", conaffinity="0")
            # G1 head (sleek titanium skull + dark front sensor visor, no helmet)
            ET.SubElement(b, "geom", type="sphere", pos="0 0 1.24", size="0.095", rgba=g1_shell, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="0.065 0 1.24", size="0.045 0.072 0.052", rgba=g1_visor, contype="0", conaffinity="0")
            # Battlefield-style class icon decals on BOTH chest (+X) and back (-X) + subtle shoulder team strips
            ET.SubElement(b, "geom", type="box", pos="0.135 0 0.95", size="0.006 0.13 0.13", material=decal_mat, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="-0.135 0 0.95", size="0.006 0.13 0.13", material=decal_mat, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="0 0.175 1.06", size="0.08 0.015 0.045", rgba=c_main, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="0 -0.175 1.06", size="0.08 0.015 0.045", rgba=c_main, contype="0", conaffinity="0")
            if role == InfantryRole.SNIPER:
                # Long 1.15 m Barrett MRAD sniper barrel
                ET.SubElement(b, "geom", type="capsule", fromto="0.05 -0.16 0.98 1.20 -0.16 1.00", size="0.025", rgba="0.18 0.22 0.16 1", contype="0", conaffinity="0")
            elif role == InfantryRole.SHOTGUN:
                # Chunky twin-tube UTS-15 breacher shotgun
                ET.SubElement(b, "geom", type="box", pos="0.34 -0.16 0.96", size="0.28 0.045 0.055", rgba="0.16 0.16 0.18 1", contype="0", conaffinity="0")
            elif role == InfantryRole.LAUNCHER:
                # Shoulder-mounted MK153 SMAW AT/AA/Laser-Designated tube
                ET.SubElement(b, "geom", type="cylinder", fromto="-0.38 -0.22 1.16 0.58 -0.22 1.22", size="0.068", rgba="0.30 0.36 0.22 1", contype="0", conaffinity="0")
            else:
                # Standard M4A1 / XM29 carbine
                ET.SubElement(b, "geom", type="capsule", fromto="0.10 -0.16 0.96 0.72 -0.16 0.98", size="0.028", rgba="0.12 0.12 0.14 1", contype="0", conaffinity="0")
        elif knd == UnitKind.MBT:
            # 7 m UMBT hull + tracks + turret + 120 mm barrel
            ET.SubElement(b, "geom", type="box", pos="0 0 0.85", size="3.3 1.75 0.65", rgba=c_dark, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="box", pos="0 0 1.75", size="1.7 1.35 0.45", rgba=c_main, contype="0", conaffinity="0")
            ET.SubElement(b, "geom", type="capsule", fromto="1.5 0 1.80 6.2 0 1.85", size="0.11", rgba="0.18 0.18 0.20 1", contype="0", conaffinity="0")
        else:
            # X2 ISR Quadrotor
            ET.SubElement(b, "geom", type="box", pos="0 0 0", size="0.9 0.45 0.18", rgba=c_main, contype="0", conaffinity="0")
            for sx, sy in ((0.9, 0.9), (0.9, -0.9), (-0.9, 0.9), (-0.9, -0.9)):
                ET.SubElement(b, "geom", type="cylinder", pos=f"{sx} {sy} 0.12", size="0.48 0.04", rgba="1.0 0.92 0.35 0.85", contype="0", conaffinity="0")

    obj_geom_names: list[str] = []
    for i in range(eng.obj_xy.shape[0]):
        ox, oy = float(eng.obj_xy[i, 0]), float(eng.obj_xy[i, 1])
        oz = float(eng.terrain_z(np.array([ox], dtype=np.float32), np.array([oy], dtype=np.float32))[0])
        gname = f"obj_beacon_{i}"
        obj_geom_names.append(gname)
        ET.SubElement(
            worldbody,
            "geom",
            name=gname,
            type="cylinder",
            pos=f"{ox:.2f} {oy:.2f} {oz + 22.0:.2f}",
            size="3.0 22.0",
            rgba="0.85 0.85 0.85 0.30",
            contype="0",
            conaffinity="0",
        )
    return unit_names, obj_geom_names


def build_live_3d_model(eng: WargameEngine, out_dir: Path) -> tuple[mujoco.MjModel, list[int], list[int]]:
    """Build procedural 3D theater MJCF + all 228 mocap units and compile to MjModel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_xml = out_dir / f"theater_seed_{eng.cfg.seed}.xml"
    write_mjcf(eng.layout, base_xml)

    tree = ET.parse(base_xml)
    root = tree.getroot()
    # Register Battlefield-style class icon decal textures & materials in <asset>
    decal_paths = ensure_class_decals()
    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    for (tid, role_id), png_path in decal_paths.items():
        tkey = "blue" if tid == 0 else "red"
        rkey = ROLE_KEYS[role_id]
        tname = f"tex_decal_{tkey}_{rkey}"
        mname = f"mat_decal_{tkey}_{rkey}"
        ET.SubElement(asset_el, "texture", name=tname, type="2d", file=str(png_path.resolve()))
        ET.SubElement(asset_el, "material", name=mname, texture=tname, texuniform="false", reflectance="0.1")

    # Tune visual znear/zfar so 1-2 km theater renders cleanly without clipping
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    mp = vis.find("map")
    if mp is None:
        mp = ET.SubElement(vis, "map")
    mp.set("znear", "0.002")
    mp.set("zfar", "60.0")

    wb = root.find("worldbody")
    assert wb is not None
    unit_names, obj_geom_names = _add_unit_mocap_bodies(wb, eng)

    live_xml = out_dir / f"theater_live_3d_seed_{eng.cfg.seed}.xml"
    tree.write(live_xml, encoding="utf-8", xml_declaration=True)

    m = mujoco.MjModel.from_xml_path(str(live_xml))
    mocap_ids = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)]) for nm in unit_names]
    obj_gids = [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)) for nm in obj_geom_names]
    return m, mocap_ids, obj_gids


def sync_state_to_mujoco(
    eng: WargameEngine,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    mocap_ids: list[int],
    obj_gids: list[int],
) -> None:
    """Copy all 228 unit 3D poses & objective colors from WargameEngine into MuJoCo mocap."""
    for uid in range(eng.n_units):
        mid = mocap_ids[uid]
        x, y, z = float(eng.pos[uid, 0]), float(eng.pos[uid, 1]), float(eng.pos[uid, 2])
        if eng.alive[uid]:
            vx, vy = float(eng.vel[uid, 0]), float(eng.vel[uid, 1])
            yaw = math.atan2(vy, vx) if (vx * vx + vy * vy) > 0.04 else (0.0 if int(eng.team[uid]) == 0 else math.pi)
            d.mocap_pos[mid] = [x, y, z]
            d.mocap_quat[mid] = _yaw_quat(yaw)
        else:
            # Eliminated unit lies flat on ground
            d.mocap_pos[mid] = [x, y, z - 0.15]
            d.mocap_quat[mid] = [0.7071, 0.7071, 0.0, 0.0]

    for i, gid in enumerate(obj_gids):
        own = int(eng.obj_owner[i])
        if own == 0:
            m.geom_rgba[gid] = [0.20, 0.62, 1.0, 0.35]
        elif own == 1:
            m.geom_rgba[gid] = [1.0, 0.25, 0.22, 0.35]
        else:
            m.geom_rgba[gid] = [0.85, 0.85, 0.85, 0.28]

    mujoco.mj_forward(m, d)


def draw_3d_tracers(viewer: Any, eng: WargameEngine) -> None:
    """Draw live 3D weapon tracers (120mm tank, sniper, shotgun, AA-lock, manual AT, drone-designated NLOS)."""
    scn = viewer.user_scn
    scn.ngeom = 0
    max_g = scn.maxgeom
    for sx0, sy0, ex1, ey1, tid, tag in eng.last_tracers:
        if scn.ngeom >= max_g:
            break
        z0 = float(eng.terrain_z(np.array([sx0], dtype=np.float32), np.array([sy0], dtype=np.float32))[0]) + (2.0 if tag == 1 else 1.3)
        z1_base = float(eng.terrain_z(np.array([ex1], dtype=np.float32), np.array([ey1], dtype=np.float32))[0])
        z1 = z1_base + (75.0 if tag == 10 else (1.8 if tag == 1 else 1.1))
        p0 = np.array([sx0, sy0, z0], dtype=np.float64)
        p1 = np.array([ex1, ey1, z1], dtype=np.float64)
        g = scn.geoms[scn.ngeom]
        if tag == 1:      # UMBT 120mm
            rgba, rad = np.array([1.0, 0.88, 0.25, 0.95], dtype=np.float32), 0.22
        elif tag == 10:   # Launcher Mode 2: AA Drone Lock missile (rising magenta/white)
            rgba, rad = np.array([1.0, 0.30, 0.95, 0.98], dtype=np.float32), 0.20
        elif tag == 11:   # Launcher Mode 3: Manual AT HEAT rocket (bright orange)
            rgba, rad = np.array([1.0, 0.50, 0.10, 0.98], dtype=np.float32), 0.20
        elif tag == 12:   # Launcher Mode 1: Drone Laser-Designated NLOS missile (glowing red-gold)
            rgba, rad = np.array([1.0, 0.22, 0.15, 0.98], dtype=np.float32), 0.24
        elif tag == 20:   # Sniper (Barrett MRAD ELR)
            rgba, rad = np.array([0.55, 1.0, 0.45, 0.95], dtype=np.float32), 0.11
        elif tag == 21:   # Breacher Shotgun (UTS-15)
            rgba, rad = np.array([1.0, 0.82, 0.35, 0.90], dtype=np.float32), 0.15
        else:             # Standard Rifle
            rgba = np.array([0.35, 0.88, 1.0, 0.85], dtype=np.float32) if tid == 0 else np.array([1.0, 0.55, 0.30, 0.85], dtype=np.float32)
            rad = 0.08
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, p0, p1)
        scn.ngeom += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infantry", type=int, default=100)
    ap.add_argument("--mbt", type=int, default=8)
    ap.add_argument("--drones", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--speed", type=float, default=1.0, help="Sim speed multiplier")
    ap.add_argument("--match-seconds", type=float, default=3600.0, help="Match duration in sim seconds (default 3600 = 1 hour)")
    ap.add_argument("--tickets", type=int, default=2500, help="Starting Conquest reinforcement tickets per side")
    ap.add_argument("--no-respawn", action="store_true", help="Disable unit respawns (elimination mode)")
    ap.add_argument("--llm-interval", type=float, default=6.0)
    ap.add_argument("--blue-provider", default="offline_aggressive")
    ap.add_argument("--blue-model", default="gemini-2.5-flash")
    ap.add_argument("--red-provider", default="offline_defensive")
    ap.add_argument("--red-model", default="gemini-2.5-flash")
    ap.add_argument("--headless-check", action="store_true", help="Compile & step 5 frames headlessly then exit")
    args = ap.parse_args()

    cfg = WargameConfig(
        seed=args.seed,
        infantry_per_side=args.infantry,
        mbt_per_side=args.mbt,
        drones_per_side=args.drones,
        dt=0.10,
        max_steps=int(round(args.match_seconds / 0.10)),
        respawn_enabled=not args.no_respawn,
        starting_tickets=args.tickets,
    )
    eng = WargameEngine(cfg)
    blue = LLMCommander(0, provider=args.blue_provider, model=args.blue_model)
    red = LLMCommander(1, provider=args.red_provider, model=args.red_model)

    print(f"[Wargame 3D] Generating procedural 3D theater MJCF (seed={args.seed}, {eng.n_units} units)...", flush=True)
    m, mocap_ids, obj_gids = build_live_3d_model(eng, REPO_ROOT / ".agents" / "theater_live")
    d = mujoco.MjData(m)
    sync_state_to_mujoco(eng, m, d, mocap_ids, obj_gids)

    if args.headless_check:
        for _ in range(5):
            eng.step()
            sync_state_to_mujoco(eng, m, d, mocap_ids, obj_gids)
        print(f"LIVE_3D_BUILD_OK: nbody={m.nbody}, ngeom={m.ngeom}, nmocap={m.nmocap}, units={eng.n_units}")
        return 0

    blue_async = AsyncCommanderRunner(blue)
    red_async = AsyncCommanderRunner(red)
    last_plan_t = -999.0
    last_log_t = -999.0

    print(
        f"[Wargame 3D LIVE] Launching native MuJoCo 3D viewer!\n"
        f"  Units: {args.infantry}v{args.infantry} Humanoids + {args.mbt}v{args.mbt} UMBTs + {args.drones}v{args.drones} Drones\n"
        f"  Blue : {blue.label}\n"
        f"  Red  : {red.label}\n"
        f"  Mouse: Left-drag orbit | Right-drag pan | Scroll zoom | Double-click unit to track",
        flush=True,
    )

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Start camera overlooking the whole procedural battlefield
        viewer.cam.lookat[:] = [0.0, 0.0, 20.0]
        viewer.cam.distance = 480.0
        viewer.cam.elevation = -34.0
        viewer.cam.azimuth = 135.0

        last_wall = time.perf_counter()
        sim_accum = 0.0
        while viewer.is_running():
            now = time.perf_counter()
            wall_dt = min(now - last_wall, 0.1)
            last_wall = now

            for runner, side in ((blue_async, "BLUE"), (red_async, "RED")):
                orders = runner.pop_orders()
                if orders:
                    eng.apply_orders(orders)
                    rec = runner.commander.history[-1] if runner.commander.history else None
                    if rec is not None:
                        print(f"[{side} {runner.commander.label} @ t={eng.t:5.1f}s] {rec.rationale}", flush=True)

            if eng.t - last_plan_t >= args.llm_interval:
                if blue_async.trigger(eng) or red_async.trigger(eng):
                    last_plan_t = eng.t

            sim_accum += wall_dt * args.speed
            steps = 0
            while sim_accum >= cfg.dt and steps < 4:
                eng.step()
                sim_accum -= cfg.dt
                steps += 1

            with viewer.lock():
                sync_state_to_mujoco(eng, m, d, mocap_ids, obj_gids)
                draw_3d_tracers(viewer, eng)
            viewer.sync()

            if eng.t >= args.match_seconds or eng.tickets[0] <= 0 or eng.tickets[1] <= 0:
                winner = "BLUE" if eng.tickets[0] > eng.tickets[1] else ("RED" if eng.tickets[1] > eng.tickets[0] else "DRAW")
                print(
                    f"\n=== MATCH COMPLETE ({eng.t/60.0:.1f} min) — WINNER: {winner} ===\n"
                    f"  BLUE: Tickets={eng.tickets[0]} Kills={eng.kills[0]} Respawns={eng.respawns[0]}\n"
                    f"  RED : Tickets={eng.tickets[1]} Kills={eng.kills[1]} Respawns={eng.respawns[1]}",
                    flush=True,
                )
                break

            if eng.t - last_log_t >= 5.0:
                last_log_t = eng.t
                b_inf = int(np.sum(eng.alive & (eng.team == 0) & (eng.kind == 0)))
                r_inf = int(np.sum(eng.alive & (eng.team == 1) & (eng.kind == 0)))
                b_mbt = int(np.sum(eng.alive & (eng.team == 0) & (eng.kind == 1)))
                r_mbt = int(np.sum(eng.alive & (eng.team == 1) & (eng.kind == 1)))
                mm, ss = divmod(int(eng.t), 60)
                t_mm = int(args.match_seconds) // 60
                print(
                    f"[{mm:02d}:{ss:02d}/{t_mm:02d}:00] "
                    f"BLUE TKT={eng.tickets[0]:4d} INF={b_inf:3d} UMBT={b_mbt} OBJ={int(np.sum(eng.obj_owner == 0))} RSP={eng.respawns[0]} | "
                    f"RED TKT={eng.tickets[1]:4d} INF={r_inf:3d} UMBT={r_mbt} OBJ={int(np.sum(eng.obj_owner == 1))} RSP={eng.respawns[1]}",
                    flush=True,
                )

            time.sleep(max(0.0, 0.025 - (time.perf_counter() - now)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
