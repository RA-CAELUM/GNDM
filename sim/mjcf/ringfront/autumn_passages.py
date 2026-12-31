"""Single-deck service and crew passages for the Autumn engineering interior."""
from math import atan2, hypot, pi
import xml.etree.ElementTree as ET

from .model import fmt


# Both polylines are ordered in walking-loop order, from bow to stern and back.
PORT_RETURN = [(-8.3, 9.7), (-8.3, 7.35), (-9.35, 5.75),
               (-9.35, -4.75), (-8.3, -6.45), (-8.3, -9.7)]
AFT_TRANSIT = [(-8.3, -11.0), (-8.3, -15.1), (-2.9, -15.1),
               (-1.0, -13.2), (8.3, -13.2), (8.3, -11.0)]


def passage_signs(s):
    ET.SubElement(s.asset, "texture", type="2d", name="passage_labels",
                  file=s.slug+"_passages.png")
    ET.SubElement(s.asset, "material", name="sign_enamel", texture="passage_labels",
                  emission=".26", specular=".08")
    for row, name in enumerate(("port_return", "aft_transit")):
        top, bottom = row/2, (row+1)/2
        ET.SubElement(s.asset, "mesh", name=name+"_label",
                      vertex="-.87 0 -.15  .87 0 -.15  .87 0 .15  -.87 0 .15  0 .01 0",
                      texcoord=fmt((0,bottom,1,bottom,1,top,0,top,.5,(top+bottom)/2)),
                      face="0 1 2 0 2 3 0 4 1 1 4 2 2 4 3 3 4 0")


def passage(s, name, path, width, height, service):
    radius = width/2
    wall = "steel" if service else "plate"
    accent = "alert" if service else "signal"
    segments = list(zip(path, path[1:]))
    lengths = [hypot(b[0]-a[0], b[1]-a[1]) for a,b in segments]
    normals = [((a[1]-b[1])/length, (b[0]-a[0])/length)
               for (a,b),length in zip(segments, lengths)]

    # Miter adjoining cross sections so the colliders meet at both sides of a bend.
    joins = []
    for incoming, outgoing in zip([normals[0]]+normals, normals+[normals[-1]]):
        scale = 1 + incoming[0]*outgoing[0] + incoming[1]*outgoing[1]
        joins.append(tuple((a+b)/scale for a,b in zip(incoming, outgoing)))
    s.group(name+"_pressure_shell", 0, 0)
    sections = [
        (-radius-.18, -radius, 0, height, wall),
        (radius, radius+.18, 0, height, wall),
        (-radius-.18, radius+.18, height, height+.17, "iron"),
    ]
    for i in range(len(segments)):
        for left, right, base, top, mat in sections:
            rings = []
            for end in (i, i+1):
                x,y = path[end]
                nx,ny = joins[end]
                rings.append([(x+nx*u, y+ny*u, z) for u,z in
                              ((left,base),(left,top),(right,top),(right,base))])
            s.loft(rings, mat, solid=True)

    for side in (-1, 1):
        # Reflective lines follow the entire bend, including its short inner face.
        guide = [(x+nx*side*(radius-.015), y+ny*side*(radius-.015), .20)
                 for (x,y),(nx,ny) in zip(path, joins)]
        s.tube(guide, [.023]*len(guide), accent, 8)
    if service:
        for offset, mat in ((.36,"oxide"),(.55,"copper")):
            centers = [(x+nx*offset,y+ny*offset,height-.17)
                       for (x,y),(nx,ny) in zip(path,joins)]
            for start, end in zip(centers, centers[1:]):
                s.bar(start, end, .067, mat, True)

    for i, ((a,b), length) in enumerate(zip(segments, lengths)):
        angle = atan2(b[1]-a[1], b[0]-a[0])
        s.group(f"{name}_bay_{i+1}", (a[0]+b[0])/2, (a[1]+b[1])/2, angle)
        # Sills stay flush. An overhead pressure-door housing marks each open end.
        if i == 0 or i == len(segments)-1:
            end = (-1 if i == 0 else 1)*(length/2-.19)
            s.box(end,0,height-.16,.32,width,.32,"steel",True)
            s.box(end,0,height-.335,.34,width*.62,.03,accent)
            for side in (-1,1):
                s.box(end,side*(radius-.035),1.15,.31,.07,2.30,"iron",True)
        # Keep the ends of the fittings behind the miters at inside corners.
        usable = length - 2*radius
        if usable < .4:
            continue
        count = max(1, round(usable/2.45))
        pitch = usable/count
        for j in range(count):
            x = pitch*(j+.5-count/2)
            for side in (-1, 1):
                y = side*(radius-.035)
                s.box(x,y,1.13,.14,.07,2.26,"iron",True)
                s.bar((x,y,2.20), (x,side*(radius-.20),height-.11), .066, "iron", True)
                s.box(x,side*(radius-.02),.35,pitch-.05,.07,.105,accent)
                s.box(x,side*(radius-.12),.012,pitch-.14,.065,.018,"brass")
            s.box(x,0,height-.075,.16,width-.16,.15,"iron",True)
            s.box(x+.19,0,height-.035,.22,width*.48,.065,"lamp")
            if service:
                s.box(x+.24,-radius+.075,1.98,.29,.15,.16,"seam")
                s.oval(x+.24,-radius+.15,1.98,.105,.055,.057,"alert")
            elif pitch > 1.2:
                # Flush inspection hatches give the crew passage a different profile.
                s.box(x+.32,-radius+.02,1.40,.77,.07,1.37,"iron")
                s.box(x+.32,-radius+.06,1.40,.68,.04,1.26,"steel")
                for dz in (-.38,-.28,-.18):
                    s.box(x+.32,-radius+.09,1.40+dz,.43,.025,.033,"seam")
            if pitch >= 1.1:
                # A removable, gasketed panel and its four quarter-turn fasteners.
                face = radius-.041
                panel_span = pitch-.34
                s.box(x+.04,face,1.16,panel_span,.06,1.42,"seam")
                s.box(x+.04,face-.036,1.16,panel_span-.10,.035,1.31,
                      "oxide" if service else "alloy")
                for dx in (-1,1):
                    for dz in (-1,1):
                        s.oval(x+.04+dx*(panel_span/2-.13),face-.06,1.16+dz*.51,
                               .04,.018,.04,"brass")
                for k in range(4):
                    s.box(x+pitch*.16,-radius+.079,.88+k*.085,pitch*.27,.04,.037,"iron")
                # A sheltered luminaire at the wall/ceiling junction.
                s.box(x-pitch*.18,-radius+.13,height-.38,pitch*.44,.25,.18,"seam")
                s.box(x-pitch*.18,-radius+.265,height-.38,pitch*.38,.027,.09,
                      "amber" if service else "lamp")
        if usable >= 2.0:
            s.box(0,radius-.091,1.58,1.8,.064,.36,"seam")
            s.geom("mesh", (0,radius-.129,1.58), None, "sign_enamel", mesh=name+"_label")


def autumn_passages(s):
    ET.SubElement(s.asset, "material", name="alert", rgba="1 .24 .075 1",
                  emission=".65", specular=".2")
    passage_signs(s)
    passage(s, "port_return", PORT_RETURN, 1.95, 2.68, service=True)
    passage(s, "aft_transit", AFT_TRANSIT, 2.30, 2.86, service=False)
    # A closed utility locker sits against the outer wall at the last turn.
    s.group("transit_lock_panel", 9.45, -13.07, -pi/2)
    s.box(0,.07,1.24,1.87,.24,2.48,"iron",True)
    for side in (-1,1):
        s.box(side*.425,-.065,1.18,.81,.045,2.16,"steel")
        for z in (.47,.65,1.75):
            s.bar((side*.10,-.105,z+.14),(side*.74,-.105,z),.035,"seam")
        s.box(side*.67,-.11,1.93,.17,.035,.07,"alert")
    s.box(0,-.08,2.38,.76,.04,.095,"amber")
    for pos, color in (((-9.35,1.1,2.36),(.98,.52,.29)), ((3.65,-13.2,2.55),(.59,.78,.87))):
        ET.SubElement(s.world, "light", pos=fmt(pos), dir="0 0 -1", diffuse=fmt(color),
                      specular=".22 .21 .19", cutoff="85", attenuation="1 .06 .11",
                      castshadow="false")
    s.camera("port_tunnel", (-9.39,4.46,1.54), (-9.32,-4.55,1.43), 73)
    s.camera("aft_passage", (3.6,-13.30,1.49), (9.43,-13.02,1.39), 72)
