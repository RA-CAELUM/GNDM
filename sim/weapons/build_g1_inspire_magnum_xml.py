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
INSPIRE_MESH_DIR = REPO_ROOT / "sim" / "mjcf" / "robots" / "g1" / "meshes"
OUT_XML = REPO_ROOT / ".agents" / "g1_29dof_inspire_magnum_speedball.xml"

FINGER_KEYWORDS = ("thumb", "index", "middle", "ring", "pinky")


def build_sonic_inspire_magnum_xml(bunkers: list[tuple]) -> tuple[Path, list[str]]:
    """Build combined XML with arena bunkers + sidelines; return (xml_path, finger_joint_names)."""
    pose_2h = yaml.safe_load(POSE_2H_PATH.read_text())["joint_angles"]
    relpose = compute_exact_2h_relpose(pose_2h)

    g1_root = ET.parse(G1_XML).getroot()
    hand_root = ET.parse(BASE_XML).getroot()

    # Resolve relative mesh paths in g1_29dof.xml to absolute paths so compiled XML works from anywhere
    comp = g1_root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]
    g1_asset = g1_root.find("asset")
    existing_meshes = set()
    for m in g1_asset.findall("mesh"):
        f = m.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            m.attrib["file"] = str((G1_MESH_DIR / f).resolve())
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

    # Graft palm geoms & all finger + Magnum child bodies
    # Bitmask separation for maximum FPS + realistic grasp & wall collision:
    #   Layer 1 = arena floor/bunkers/robot legs
    #   Layer 2 = Inspire DFQ finger capsules + palm boxes (contype=2, conaffinity=4 -> Magnum only)
    #   Layer 4 = Halo CE Magnum 5 analytical primitives (contype=4, conaffinity=3 -> bunkers + fingers)
    finger_joints: list[str] = []
    for side, (dst_w, src_w) in (("L", (g1_lw, src_lw)), ("R", (g1_rw, src_rw))):
        # Add analytical palm collision box (Layer 2) + left_palm_site for 2H proximity gate
        ET.SubElement(
            dst_w, "geom", name=f"col_{side}_palm", type="box", group="3",
            pos="0.085 0.0 0.0", size="0.038 0.013 0.036",
            rgba="0.2 0.8 0.4 0.35", contype="2", conaffinity="4", friction="1.4 0.01 0.002",
        )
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
                        # Add 1 slim analytical capsule per finger phalanx (Layer 2 -> Magnum only!)
                        if any(k in bname.lower() for k in FINGER_KEYWORDS):
                            ET.SubElement(
                                b, "geom", name=f"col_{bname}", type="capsule", group="3",
                                fromto="0 0 0 0 0.025 0", size="0.0075",
                                rgba="0.2 0.9 0.5 0.35", contype="2", conaffinity="4", friction="1.4 0.01 0.002",
                            )
                    elif bname == "halo_ce_magnum_frame":
                        # 5 exact analytical Halo CE Magnum collision primitives (Layer 4 -> bunkers + fingers!)
                        ET.SubElement(
                            b, "geom", name="col_magnum_grip", type="box", group="3",
                            pos="-0.028 0.0 -0.042", euler="0 0.24 0", size="0.025 0.016 0.056",
                            rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="3", friction="1.4 0.01 0.002",
                        )
                        ET.SubElement(
                            b, "geom", name="col_magnum_slide", type="box", group="3",
                            pos="0.018 0.0 0.072", size="0.095 0.017 0.024",
                            rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="3", friction="1.0 0.01 0.002",
                        )
                        ET.SubElement(
                            b, "geom", name="col_magnum_barrel", type="capsule", group="3",
                            fromto="0.035 0.0 0.074 0.132 0.0 0.074", size="0.018",
                            rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="3", friction="0.8 0.01 0.002",
                        )
                        ET.SubElement(
                            b, "geom", name="col_magnum_tguard_bot", type="box", group="3",
                            pos="0.048 0.0 -0.002", size="0.038 0.012 0.006",
                            rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="3", friction="1.2 0.01 0.002",
                        )
                        ET.SubElement(
                            b, "geom", name="col_magnum_tguard_front", type="box", group="3",
                            pos="0.084 0.0 0.026", size="0.006 0.012 0.028",
                            rgba="1.0 0.4 0.1 0.35", contype="4", conaffinity="3", friction="1.2 0.01 0.002",
                        )
                for j in bc.iter("joint"):
                    jn = j.attrib["name"]
                    if any(k in jn for k in FINGER_KEYWORDS):
                        finger_joints.append(jn)
                dst_w.append(bc)
            elif child.tag == "geom" and "hand_base_link" in child.attrib.get("mesh", ""):
                gc = copy.deepcopy(child)
                gc.attrib["contype"] = "0"
                gc.attrib["conaffinity"] = "0"
                dst_w.append(gc)

    # Add actuators for all 24 finger joints + magnum blowback slide
    act = g1_root.find("actuator")
    if act is None:
        act = ET.SubElement(g1_root, "actuator")
    for jn in finger_joints:
        ET.SubElement(act, "motor", name=f"act_{jn}", joint=jn, gear="1.0")
    ET.SubElement(act, "motor", name="act_magnum_blowback", joint="magnum_slide_joint", gear="1.0")

    # Add proximity-gated `left_hand_brace` weld equality (disabled at runtime until left hand arrives!)
    eq = g1_root.find("equality")
    if eq is None:
        eq = ET.SubElement(g1_root, "equality")
    ET.SubElement(
        eq,
        "weld",
        name="left_hand_brace",
        body1="left_wrist_yaw_link",
        body2="halo_ce_magnum_frame",
        relpose=relpose,
        solref="0.012 1.0",
        solimp="0.90 0.96 0.002",
        active="false",
    )

    # Add Speedball arena bunkers, boundary rails (Layer 1 -> collides with robot 1 AND Magnum 4!)
    wb = g1_root.find("worldbody")
    for name, cx, cy, hx, hy, hz, rgba, _ in bunkers:
        ET.SubElement(
            wb, "geom", name=name, type="box",
            pos=f"{cx} {cy} {hz}", size=f"{hx} {hy} {hz}",
            rgba=" ".join(f"{v:.3f}" for v in rgba),
            contype="1", conaffinity="5",
        )
    for wname, pos, size in (
        ("wall_north", "8.5 4.45 0.35", "10.2 0.12 0.35"),
        ("wall_south", "8.5 -4.45 0.35", "10.2 0.12 0.35"),
        ("wall_west",  "-1.6 0.0 0.35", "0.12 4.55 0.35"),
        ("wall_east",  "18.6 0.0 0.35", "0.12 4.55 0.35"),
    ):
        ET.SubElement(
            wb, "geom", name=wname, type="box", pos=pos, size=size,
            rgba="0.18 0.24 0.32 0.65", contype="1", conaffinity="5",
        )
    ET.SubElement(wb, "light", name="sun", directional="true", pos="8 -8 14", dir="-0.2 0.2 -1", diffuse="0.9 0.9 0.9")

    opt = g1_root.find("option")
    if opt is None:
        opt = ET.SubElement(g1_root, "option")
    opt.attrib["timestep"] = "0.002"
    opt.attrib["integrator"] = "implicitfast"

    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(ET.tostring(g1_root, encoding="unicode"))
    return OUT_XML, finger_joints
