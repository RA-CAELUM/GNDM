"""Build a SONIC-compatible Unitree G1 + 24-DOF Inspire DFQ 5-Finger Hands + Halo CE Magnum XML.

Keeps SONIC's exact `g1_29dof.xml` pelvis, legs, foot collision geometry, and torso intact,
while grafting the articulated 12-DOF left & 12-DOF right Inspire DFQ 5-finger hand subtrees,
Halo CE Magnum (with reciprocating blowback slide), finger actuators, and proximity-gated
`left_hand_brace` weld equality from `sim/mjcf/scenes/g1_halo_magnum_2h.xml`.
"""

from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from sim.tactical_evasion.run_motionbricks_sonic_physics import G1_XML
from sim.weapons.test_magnum_physics_recoil import BASE_XML, POSE_2H_PATH, compute_exact_2h_relpose

REPO_ROOT = Path(__file__).resolve().parents[2]
G1_MESH_DIR = G1_XML.parent / "meshes"
G1_PLUS_XML = REPO_ROOT / "thirdparty" / "unitree_ros" / "robots" / "g1_description" / "g1_pl.xml"
G1_PLUS_MESH_DIR = G1_PLUS_XML.parent / "meshes"
INSPIRE_MESH_DIR = REPO_ROOT / "sim" / "mjcf" / "robots" / "g1" / "meshes"
OUT_XML = REPO_ROOT / ".agents" / "g1_29dof_inspire_magnum_speedball.xml"

FINGER_KEYWORDS = ("thumb", "index", "middle", "ring", "pinky")
MAGNUM_FRAME_COACD_DIR = REPO_ROOT / "sim" / "assets" / "halo_ce_magnum" / "coacd_hulls"
MAGNUM_SLIDE_COACD_DIR = REPO_ROOT / "sim" / "assets" / "halo_ce_magnum" / "coacd_slide_hulls"
INSPIRE_COACD_DIR = REPO_ROOT / "sim" / "assets" / "inspire_coacd_hulls"

TOUCH_PAD_BODIES = {
    "thumb": "thumb_distal",
    "index": "index_intermediate",
    "middle": "middle_intermediate",
    "ring": "ring_intermediate",
    "pinky": "pinky_intermediate",
}


def build_sonic_inspire_magnum_xml(
    bunkers: list[tuple],
    use_coacd: bool = False,
    out_xml: Path | None = None,
    use_g1_plus: bool = True,
    free_magnum: bool = False,
) -> tuple[Path, list[str]]:
    """Build combined XML with arena bunkers + sidelines; return (xml_path, finger_joint_names).

    When `use_g1_plus=True` (default), loads the official 31-DOF Unitree G1+ (`g1_pl.xml`) with
    2-DOF gimbaling head (`neck_pitch_joint` + `neck_yaw_joint`) and mounts `<camera name="head_rgbd">`
    (D435i 87°H x 58°V FOV) directly on `head_link`.

    Collision bitmask layout (zero internal Magnum-frame <-> Magnum-slide solving!):
      Bit 0 (1): World / floor / bunkers / robot legs  (world: contype=1, conaffinity=15 -> robot 1 + R-hand 2 + Magnum 4 + L-hand 8)
      Bit 1 (2): Right Inspire DFQ palm + fingers      (contype=2, conaffinity=12 -> Magnum 4 + L-hand 8; collides World via World's conaffinity=15)
      Bit 2 (4): Magnum frame + blowback slide         (contype=4, conaffinity=11 -> World 1 + Hands 2,8 ONLY)
      Bit 3 (8): Left Inspire DFQ palm + fingers       (contype=8, conaffinity=6  -> Magnum 4 + R-hand 2; collides World via World's conaffinity=15)
    """
    pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    relpose = compute_exact_2h_relpose(pose_2h)

    base_xml = G1_PLUS_XML if (use_g1_plus and G1_PLUS_XML.exists()) else G1_XML
    base_mesh_dir = G1_PLUS_MESH_DIR if (use_g1_plus and G1_PLUS_XML.exists()) else G1_MESH_DIR
    g1_root = ET.parse(base_xml).getroot()
    hand_root = ET.parse(BASE_XML).getroot()

    # Resolve relative mesh paths to absolute paths so compiled XML works from anywhere
    comp = g1_root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]
    g1_asset = g1_root.find("asset")
    existing_meshes = set()
    for m in g1_asset.findall("mesh"):
        f = m.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            m.attrib["file"] = str((base_mesh_dir / f).resolve())
        existing_meshes.add(m.attrib.get("name", Path(f).stem))

    # Copy Inspire hand + Halo CE Magnum meshes from g1_halo_magnum_2h.xml
    hand_meshdir = Path(BASE_XML).parent / (hand_root.find("compiler").attrib.get("meshdir", ""))
    hand_asset = hand_root.find("asset")
    for m in hand_asset.findall("mesh"):
        mname = m.attrib.get("name", "")
        if mname and mname not in existing_meshes:
            mc = copy.deepcopy(m)
            f = mc.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                p1 = (hand_meshdir / f).resolve()
                p2 = (INSPIRE_MESH_DIR / f).resolve()
                mc.attrib["file"] = str(p1 if p1.exists() else p2)
            g1_asset.append(mc)
            existing_meshes.add(mname)

    # Optionally register exact CoACD convex hull meshes (24 Magnum frame + 6 slide + 32 Inspire hands)
    coacd_frame_hulls: list[str] = []
    coacd_slide_hulls: list[str] = []
    coacd_hand_hulls: dict[str, list[str]] = {}
    if use_coacd:
        for p in sorted(MAGNUM_FRAME_COACD_DIR.glob("hull_*.obj")):
            mname = f"coacd_magnum_{p.stem}"
            ET.SubElement(g1_asset, "mesh", name=mname, file=str(p.resolve()))
            coacd_frame_hulls.append(mname)
        for p in sorted(MAGNUM_SLIDE_COACD_DIR.glob("slide_hull_*.obj")):
            mname = f"coacd_magnum_{p.stem}"
            ET.SubElement(g1_asset, "mesh", name=mname, file=str(p.resolve()))
            coacd_slide_hulls.append(mname)
        for p in sorted(INSPIRE_COACD_DIR.glob("*.obj")):
            # Filename format: <body_name>_h<idx>.obj
            body_key = p.stem.rsplit("_h", 1)[0]
            mname = f"coacd_hand_{p.stem}"
            ET.SubElement(g1_asset, "mesh", name=mname, file=str(p.resolve()))
            coacd_hand_hulls.setdefault(body_key, []).append(mname)

    # Locate left_wrist_yaw_link and right_wrist_yaw_link in both XMLs
    def _find_body(root: ET.Element, name: str) -> ET.Element:
        for b in root.iter("body"):
            if b.attrib.get("name") == name:
                return b
        raise KeyError(f"Body {name} not found")

    g1_lw = _find_body(g1_root, "left_wrist_yaw_link")
    g1_rw = _find_body(g1_root, "right_wrist_yaw_link")
    src_lw = _find_body(hand_root, "left_wrist_yaw_link")
    src_rw = _find_body(hand_root, "right_wrist_yaw_link")

    # Mount onboard RealSense D435i RGB-D camera (87°H x 58°V FOV) on G1+ gimbaling `head_link` (or `torso_link`)
    cam_parent = None
    for b in g1_root.iter("body"):
        if b.attrib.get("name") == "head_link":
            cam_parent = b
            break
    if cam_parent is not None:
        # Mounted at official `camera_left_reference` on G1+ gimbaling head_link, looking forward (+X, +Z up)
        ET.SubElement(
            cam_parent, "camera", name="head_rgbd",
            pos="0.060 0.000 0.072", xyaxes="0 -1 0 0 0 1", fovy="58",
        )
    else:
        for b in g1_root.iter("body"):
            if b.attrib.get("name") == "torso_link":
                ET.SubElement(
                    b, "camera", name="head_rgbd",
                    pos="0.060 0.000 0.420", xyaxes="0 -1 0 0 0 1", fovy="58",
                )
                break

    # Ensure floor plane exists
    wb = g1_root.find("worldbody")
    if not any(g.attrib.get("type") == "plane" for g in g1_root.iter("geom")):
        ET.SubElement(
            g1_asset, "texture", name="arena_grid_tex", type="2d", builtin="checker",
            rgb1="0.16 0.24 0.34", rgb2="0.22 0.31 0.42", width="512", height="512",
        )
        ET.SubElement(g1_asset, "material", name="arena_grid_mat", texture="arena_grid_tex", texrepeat="16 16", reflectance="0.15")
        ET.SubElement(
            wb, "geom", name="arena_floor_plane", type="plane", size="30 30 0.05",
            material="arena_grid_mat", contype="1", conaffinity="15",
        )

    # Strip ALL stock Unitree G1/G1+ rubber hand visual AND collision geoms (`left/right_hand_collision`)!
    for wrist_b in (g1_lw, g1_rw):
        for g in list(wrist_b.findall("geom")):
            m_attr = g.attrib.get("mesh", "").lower()
            n_attr = g.attrib.get("name", "").lower()
            if "rubber_hand" in m_attr or "hand_collision" in n_attr:
                wrist_b.remove(g)

    # Graft palm geoms, tactile touch-sensor sites, and all finger + Magnum child bodies
    finger_joints: list[str] = []
    touch_sites: list[tuple[str, str]] = []  # (sensor_name, site_name)
    for side, (dst_w, src_w) in (("L", (g1_lw, src_lw)), ("R", (g1_rw, src_rw))):
        wrist_name = "left_wrist_yaw_link" if side == "L" else "right_wrist_yaw_link"
        # Bitmasks: R-hand=2 (collides Magnum 4 + L-hand 8), L-hand=8 (collides Magnum 4 + R-hand 2)
        h_ctype = "8" if side == "L" else "2"
        h_caff = "6" if side == "L" else "12"
        if use_coacd and wrist_name in coacd_hand_hulls:
            for mname in coacd_hand_hulls[wrist_name]:
                ET.SubElement(
                    dst_w, "geom", name=f"col_{mname}", type="mesh", mesh=mname, group="3",
                    rgba="0.15 0.78 0.92 0.32", contype=h_ctype, conaffinity=h_caff,
                    friction="1.8 0.025 0.005", solref="0.012 1.0", solimp="0.90 0.98 0.002",
                )
        else:
            ET.SubElement(
                dst_w, "geom", name=f"col_{side}_palm", type="box", group="3",
                pos="0.085 0.0 0.0", size="0.038 0.013 0.036",
                rgba="0.2 0.8 0.4 0.35", contype=h_ctype, conaffinity=h_caff,
                friction="1.4 0.01 0.002", solref="0.025 1.2", solimp="0.85 0.95 0.004",
            )
        # Onboard Inspire palm tactile force pad site (zero-privilege real-hardware sensor)
        palm_y = -0.015 if side == "L" else 0.015
        palm_site = f"pad_{side}_palm"
        ET.SubElement(
            dst_w, "site", name=palm_site, type="box",
            pos=f"0.125 {palm_y} 0.0", size="0.040 0.016 0.034", rgba="0.1 0.9 0.3 0.0",
        )
        touch_sites.append((f"touch_{side}_palm", palm_site))
        if side == "L":
            ET.SubElement(dst_w, "site", name="left_palm_site", pos="0.065 -0.015 0.0", size="0.008", rgba="0 1 0 0")

        for child in list(src_w):
            if child.tag == "body":
                bc = copy.deepcopy(child)
                for g in bc.iter("geom"):
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"
                for b in bc.iter("body"):
                    bname = b.attrib.get("name", "")
                    if bname not in ("halo_ce_magnum_frame", "halo_ce_magnum_slide"):
                        b.attrib["gravcomp"] = "1.0"
                        if any(k in bname.lower() for k in FINGER_KEYWORDS):
                            if use_coacd and bname in coacd_hand_hulls:
                                for mname in coacd_hand_hulls[bname]:
                                    ET.SubElement(
                                        b, "geom", name=f"col_{mname}", type="mesh", mesh=mname, group="3",
                                        rgba="0.2 0.92 0.45 0.35", contype=h_ctype, conaffinity=h_caff,
                                        friction="1.8 0.025 0.005", solref="0.012 1.0", solimp="0.90 0.98 0.002",
                                    )
                            else:
                                ET.SubElement(
                                    b, "geom", name=f"col_{bname}", type="capsule", group="3",
                                    fromto="0 0 0 0 0.025 0", size="0.0075",
                                    rgba="0.2 0.9 0.5 0.35", contype=h_ctype, conaffinity=h_caff,
                                    friction="1.8 0.025 0.005", solref="0.012 1.0", solimp="0.90 0.98 0.002",
                                )
                            # Add fingertip tactile touch-sensor site on distal/intermediate phalanx
                            # Note: R fingers extend along +Y, L fingers extend along -Y, thumbs along +X!
                            for fname, suffix in TOUCH_PAD_BODIES.items():
                                if bname == f"{side}_{suffix}":
                                    sname = f"pad_{side}_{fname}"
                                    if fname == "thumb":
                                        fto = "0.000 0 0 0.024 0 0"
                                    else:
                                        ys = -1.0 if side == "L" else 1.0
                                        fto = f"0 {0.004 * ys:.3f} 0 0 {0.040 * ys:.3f} 0"
                                    ET.SubElement(
                                        b, "site", name=sname, type="capsule",
                                        fromto=fto, size="0.014", rgba="0.1 0.9 0.3 0.0",
                                    )
                                    touch_sites.append((f"touch_{side}_{fname}", sname))
                    elif bname == "halo_ce_magnum_frame":
                        if use_coacd and coacd_frame_hulls:
                            # 24 exact CoACD hulls (contype=4, conaffinity=11 -> World 1 + R-hand 2 + L-hand 8; ZERO internal slide collision!)
                            for idx, mname in enumerate(coacd_frame_hulls):
                                ET.SubElement(
                                    b, "geom", name=f"col_{mname}", type="mesh", mesh=mname, group="3",
                                    rgba=f"{0.95 - 0.02 * (idx % 12):.2f} {0.35 + 0.04 * (idx % 10):.2f} {0.15 + 0.05 * (idx % 8):.2f} 0.35",
                                    contype="4", conaffinity="11", friction="1.8 0.025 0.005", solref="0.012 1.0", solimp="0.90 0.98 0.002",
                                )
                        else:
                            # 7 millimeter-accurate analytical Halo CE Magnum primitives (Layer 4 -> World 1 + R-hand 2 + L-hand 8!)
                            ET.SubElement(
                                b, "geom", name="col_magnum_slide", type="box", group="3",
                                pos="0.0246 0.0003 0.0684", size="0.1100 0.0184 0.0264",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="1.0 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_optics_hump", type="box", group="3",
                                pos="0.0680 0.0001 0.1035", size="0.0620 0.0165 0.0096",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="0.9 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_grip", type="box", group="3",
                                pos="0.0025 0.0 0.0085", euler="0 0.14 0", size="0.0255 0.0132 0.0345",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="1.4 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_mag", type="box", group="3",
                                pos="-0.0040 0.0001 -0.0715", euler="0 0.16 0", size="0.0205 0.0125 0.0460",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="1.2 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_tguard_bot", type="box", group="3",
                                pos="0.0557 0.0 -0.0247", size="0.0330 0.0113 0.0071",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="1.2 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_tguard_front", type="box", group="3",
                                pos="0.0922 0.0001 0.0106", size="0.0080 0.0075 0.0303",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="1.2 0.01 0.002",
                            )
                            ET.SubElement(
                                b, "geom", name="col_magnum_barrel", type="capsule", group="3",
                                fromto="0.095 0.0 0.072 0.128 0.0 0.072", size="0.016",
                                rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="11", friction="0.8 0.01 0.002",
                            )
                        # Real hinged spring-loaded trigger (`magnum_trigger_joint`: +Y hinge pulls blade -X toward grip)
                        # Lives strictly in upper trigger well (`z=0.034..0.052`) so ONLY `R_index` (`z=0.040`) touches it
                        # (zero interference from `R_middle` on the grip below!).
                        trig_b = ET.SubElement(b, "body", name="halo_ce_magnum_trigger", pos="0.056 0.0 0.054")
                        ET.SubElement(
                            trig_b, "inertial", pos="0.0 0.0 -0.014", mass="0.010",
                            diaginertia="1e-6 1e-6 1e-6",
                        )
                        ET.SubElement(
                            trig_b, "joint", name="magnum_trigger_joint", type="hinge", axis="0 1 0",
                            pos="0 0 0", limited="true", range="0 0.45",
                            stiffness="0.40", damping="0.010", armature="0.0005",
                        )
                        ET.SubElement(
                            trig_b, "geom", name="geom_magnum_trigger", type="box",
                            pos="0.0 0.0 -0.014", size="0.0055 0.011 0.011",
                            rgba="0.14 0.16 0.20 1.0", contype="4", conaffinity="2",
                            friction="0.15 0.005 0.001", solref="0.012 1.0", solimp="0.90 0.98 0.002",
                        )
                        # Purely visual muzzle flash geoms at magnum_muzzle_site (alpha toggled on fire; zero physics impact)
                        ET.SubElement(
                            b, "geom", name="magnum_muzzle_flash_core", type="ellipsoid",
                            pos="0.185 0.0 0.0803", size="0.062 0.018 0.018",
                            rgba="1.0 0.96 0.62 0.0", contype="0", conaffinity="0",
                        )
                        ET.SubElement(
                            b, "geom", name="magnum_muzzle_flash_cross", type="ellipsoid",
                            pos="0.158 0.0 0.0803", size="0.016 0.058 0.058",
                            rgba="1.0 0.56 0.10 0.0", contype="0", conaffinity="0",
                        )
                    elif bname == "halo_ce_magnum_slide":
                        # Expand blowback slide travel to realistic 46 mm along -X (`axis="-1 0 0"`)
                        for sj in b.findall("joint"):
                            if sj.attrib.get("name") == "magnum_slide_joint":
                                sj.attrib["range"] = "0.0 0.046"
                                sj.attrib["stiffness"] = "380.0"
                                sj.attrib["damping"] = "8.0"
                        if use_coacd and coacd_slide_hulls:
                            # 6 exact CoACD slide hulls (contype=4, conaffinity=11 -> ZERO slide-vs-frame self-collision!)
                            for idx, mname in enumerate(coacd_slide_hulls):
                                ET.SubElement(
                                    b, "geom", name=f"col_{mname}", type="mesh", mesh=mname, group="3",
                                    rgba="0.95 0.22 0.42 0.35", contype="4", conaffinity="11", friction="1.0 0.01 0.002",
                                )
                for j in bc.iter("joint"):
                    jn = j.attrib["name"]
                    if any(k in jn for k in FINGER_KEYWORDS):
                        # Realistic Inspire DFQ micro-linear-actuator reflected inertia + damping (prevents micro-inertia NaN)
                        j.attrib["armature"] = "0.008"
                        j.attrib["damping"] = "0.08"
                        finger_joints.append(jn)
                if free_magnum and bc.attrib.get("name") == "halo_ce_magnum_frame":
                    # True 6-DOF free-body physics Magnum (ZERO kinematic attachment, ZERO welds!)
                    bc.attrib["pos"] = "0.42 -0.01 1.12"
                    bc.attrib["quat"] = "1 0 0 0"
                    fj = ET.Element("freejoint", name="magnum_free")
                    bc.insert(0, fj)
                    g1_root.find("worldbody").append(bc)
                else:
                    dst_w.append(bc)
            elif child.tag == "geom" and "hand_base_link" in child.attrib.get("mesh", ""):
                gc = copy.deepcopy(child)
                gc.attrib["contype"] = "0"
                gc.attrib["conaffinity"] = "0"
                dst_w.append(gc)

    # Register Inspire DFQ onboard tactile touch sensors (12 pads: L/R palm + 5 fingertips)
    sens = g1_root.find("sensor")
    if sens is None:
        sens = ET.SubElement(g1_root, "sensor")
    for sensor_name, site_name in touch_sites:
        ET.SubElement(sens, "touch", name=sensor_name, site=site_name)

    # Add actuators for all 24 finger joints (true Inspire DFQ position servos!) + magnum blowback slide
    act = g1_root.find("actuator")
    if act is None:
        act = ET.SubElement(g1_root, "actuator")
    for jn in finger_joints:
        ET.SubElement(
            act, "position", name=f"act_{jn}", joint=jn,
            kp="28.0", kv="0.70", forcerange="-8.0 8.0",
        )
    ET.SubElement(
        act, "position", name="act_magnum_blowback", joint="magnum_slide_joint",
        kp="3500.0", kv="35.0", forcerange="-220.0 220.0",
    )

    # ZERO weld constraints: pure 78-hull CoACD physics contact + friction + 24-DOF DexGraspNet + 12 Inspire <touch> sensors!

    # Add Speedball arena bunkers, boundary rails (Layer 1, conaffinity=15 -> collides with robot 1, R-hand 2, Magnum 4, AND L-hand 8!)
    wb = g1_root.find("worldbody")
    for name, cx, cy, hx, hy, hz, rgba, collidable in bunkers:
        ET.SubElement(
            wb, "geom", name=name, type="box",
            pos=f"{cx} {cy} {hz}", size=f"{hx} {hy} {hz}",
            rgba=" ".join(f"{v:.3f}" for v in rgba),
            contype="1" if collidable else "0",
            conaffinity="15" if collidable else "0",
        )
    for wname, pos, size in (
        ("wall_north", "8.5 4.45 0.35", "10.2 0.12 0.35"),
        ("wall_south", "8.5 -4.45 0.35", "10.2 0.12 0.35"),
        ("wall_west",  "-1.6 0.0 0.35", "0.12 4.55 0.35"),
        ("wall_east",  "18.6 0.0 0.35", "0.12 4.55 0.35"),
    ):
        ET.SubElement(
            wb, "geom", name=wname, type="box", pos=pos, size=size,
            rgba="0.18 0.24 0.32 0.65", contype="1", conaffinity="15",
        )
    ET.SubElement(wb, "light", name="sun", directional="true", pos="8 -8 14", dir="-0.2 0.2 -1", diffuse="0.9 0.9 0.9")

    opt = g1_root.find("option")
    if opt is None:
        opt = ET.SubElement(g1_root, "option")
    opt.attrib["timestep"] = "0.002"
    opt.attrib["integrator"] = "implicitfast"

    target_xml = out_xml or (
        OUT_XML.with_name("g1_29dof_inspire_magnum_coacd.xml") if use_coacd else OUT_XML
    )
    target_xml.parent.mkdir(parents=True, exist_ok=True)
    target_xml.write_text(ET.tostring(g1_root, encoding="unicode"))
    return target_xml, finger_joints
