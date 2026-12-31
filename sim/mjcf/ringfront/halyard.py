"""Halyard Deck: an original single-floor courier ship level. Dimensions are metres."""
from math import cos, pi, sin, tau
import xml.etree.ElementTree as ET

from .model import Scene, fmt
from .starships import interior_lighting, wall_segment


WALL_H, WALL_T, DOOR_H = 3.3, .3, 2.35
BRIDGE_X, BRIDGE_R, BRIDGE_H = 29, 7, 4.2
BAY_AFT, BAY_FORE, BAY_H = -42, -20, 6.8
AISLE = 8.25  # centre line of the two long corridors


def bulkhead(s, axis, at, start, end, doors=(), mat="hull", height=WALL_H):
    """Wall along x or y at a fixed coordinate, with framed (centre, width) doorways."""
    def panel(a, b, z, h, thick, material, solid=True):
        mid, length = (a+b)/2, b-a
        if axis == "x":
            s.box(mid, at, z, length, thick, h, material, solid)
        else:
            s.box(at, mid, z, thick, length, h, material, solid)

    cursor = start
    for centre, width in sorted(doors):
        a, b = centre-width/2, centre+width/2
        panel(cursor, a, height/2, height, WALL_T, mat)
        panel(cursor, a, .06, .12, WALL_T+.06, "iron", False)
        panel(a, b, (DOOR_H+height)/2, height-DOOR_H, WALL_T, mat)
        # Coral frame sits on the wall faces, outside the clear opening.
        for lo, hi in ((a-.14, a-.005), (b+.005, b+.14)):
            panel(lo, hi, DOOR_H/2, DOOR_H, WALL_T+.10, "coral")
        panel(a-.14, b+.14, DOOR_H+.085, .16, WALL_T+.10, "coral")
        cursor = b
    panel(cursor, end, height/2, height, WALL_T, mat)
    # Dark skirting; it also traces the walls in the cutaway plan camera.
    panel(cursor, end, .06, .12, WALL_T+.06, "iron", False)


def bridge(s):
    """Round command bridge: a 48-sided wall with a wraparound bow window."""
    s.group("bridge", BRIDGE_X, 0)
    n = 48
    ring = [(BRIDGE_R*cos(tau*j/n), BRIDGE_R*sin(tau*j/n)) for j in range(n+1)]
    for j in range(n):
        if j not in range(22, 26):  # aft opening for the approach corridor
            wall_segment(s, ring[j], ring[j+1], BRIDGE_H, WALL_T, "hull")
            a = tau*(j+.5)/n
            s.box(BRIDGE_R*cos(a), BRIDGE_R*sin(a), .06, WALL_T+.06, tau*BRIDGE_R/n+.02,
                  .12, "iron", yaw=a)
    s.box(-6.8, 0, (WALL_H+BRIDGE_H)/2, WALL_T, 3.8, BRIDGE_H-WALL_H, "hull", True)
    s.drum(0, 0, BRIDGE_H+.1, BRIDGE_R+.2, .2, "cream", True)

    # The panorama lines the inside of the solid wall, so the window cannot be walked through.
    ET.SubElement(s.asset, "texture", name="sky_view", type="2d", file=s.slug+"_view.png")
    ET.SubElement(s.asset, "material", name="window_view", texture="sky_view",
                  emission=".62", specular="0", shininess="0")
    steps, span, low, high = 20, 5*pi/12, 1.0, 3.1
    verts, uv, faces = [], [], []
    for j in range(steps+1):
        a = span-2*span*j/steps
        for z, v in ((low, 1), (high, 0)):
            verts += [6.78*cos(a), 6.78*sin(a), z]
            uv += [j/steps, v]
        if j:
            q = 2*j-2
            faces += [q, q+2, q+3, q, q+3, q+1]
    ET.SubElement(s.asset, "mesh", name="bow_panorama", inertia="shell", vertex=fmt(verts),
                  texcoord=fmt(uv), face=" ".join(map(str, faces)))
    s.geom("mesh", (0, 0, 0), None, "window_view", mesh="bow_panorama")
    for j in range(steps):
        a, b = (span-2*span*i/steps for i in (j, j+1))
        for z in (low, high):
            s.bar((6.74*cos(a), 6.74*sin(a), z), (6.74*cos(b), 6.74*sin(b), z), .06, "alloy")
    for j in range(0, steps+1, 4):
        a = span-2*span*j/steps
        s.bar((6.74*cos(a), 6.74*sin(a), low), (6.74*cos(a), 6.74*sin(a), high), .06, "alloy")

    # Concentric floor inlay and ceiling light repeat the round plan.
    for radius, z, thick, mat in ((2.2, .008, .035, "coral"), (4.1, 4.12, .08, "lamp")):
        for j in range(n):
            a = tau*(j+.5)/n
            s.box(radius*cos(a), radius*sin(a), z, thick*2, tau*radius/n+.02,
                  .012 if z < 1 else .08, mat, yaw=a)
    s.drum(0, 0, .42, .75, .84, "iron", True)
    s.drum(0, 0, .92, 1.45, .16, "teal", True)
    s.drum(0, 0, 1.01, 1.22, .03, "signal")
    for j in range(8):
        a = pi*j/4
        s.box(.8*cos(a), .8*sin(a), 1.04, .5, .035, .03, "glass", yaw=a)
    for k, a in enumerate((-1.15, -.69, -.23, .23, .69, 1.15)):
        s.group(f"watch_desk_{k}", BRIDGE_X+5.6*cos(a), 5.6*sin(a), a)
        s.box(0, 0, .45, .75, 1.8, .9, "teal", True)
        s.box(.2, 0, 1.08, .12, 1.6, .4, "iron", True)
        for dy in (-.4, .4):
            s.box(.13, dy, 1.09, .04, .66, .28, "signal")
        s.drum(-.9, 0, .24, .24, .48, "coral", True)


def approach(s):
    """Straight ten-metre corridor from the forward lobby to the bridge."""
    for side in (-1, 1):
        bulkhead(s, "x", side*1.65, 12.15, 22.4)
    bulkhead(s, "y", 22.05, -1.5, 1.5, ((0, 2.2),))
    s.box(17.25, 0, 3.4, 10.2, 3.6, .2, "cream", True)
    for x in (13.8, 16.2, 18.6, 21):
        for side in (-1, 1):
            s.box(x, side*1.45, WALL_H/2, .22, .1, WALL_H, "teal", True)
        s.box(x, 0, 3.22, .22, 3.0, .12, "teal")
    for side in (-1, 1):
        s.box(17.1, side*1.485, 1.05, 9.6, .03, .1, "signal")
        s.box(17.1, side*1.15, .006, 9.6, .07, .008, "coral")
    for x in (15, 17.4, 19.8):
        s.box(x, 0, 3.26, 1.3, .3, .08, "lamp")


def shuttle(s):
    """Halyard's tender: a blunt cargo pod slung between two ducted lift rings."""
    s.group("tender", -31, 0)
    rings = []
    for x, ry, rz, z in ((-3.6, .75, .6, 1.75), (-3.0, 1.25, 1.0, 1.7), (1.6, 1.3, 1.05, 1.7),
                         (3.1, 1.0, .75, 1.55), (3.9, .45, .3, 1.4)):
        rings.append([(x, ry*cos(tau*j/12), z+rz*sin(tau*j/12)) for j in range(12)])
    s.loft(rings, "cream", solid=True)
    s.oval(2.45, 0, 2.05, .95, .72, .48, "glass")
    s.box(-.8, 0, 2.73, 3.2, .5, .14, "coral")
    for side in (-1, 1):
        s.box(-.6, side*1.55, 1.75, 1.0, .9, .22, "teal", True)
        s.drum(-.6, side*2.7, 1.75, .95, .4, "teal", True)
        s.drum(-.6, side*2.7, 1.96, .78, .04, "seam")
        for a in (0, pi/3, 2*pi/3):
            s.box(-.6, side*2.7, 1.99, 1.5, .1, .03, "alloy", yaw=a)
        for x in (-2.3, 1.7):
            s.bar((x, side*.75, .95), (x, side*1.15, .12), .07, "iron", True)
            s.box(x, side*1.15, .06, .6, .35, .12, "iron", True)


def hangar_bay(s):
    s.part = s.world
    for side in (-1, 1):
        bulkhead(s, "x", side*10, BAY_AFT-.15, BAY_FORE+.15, height=BAY_H)
        for x in (-38, -33.5, -29, -24.5):
            s.box(x, side*9.72, BAY_H/2, .4, .26, BAY_H, "teal", True)
            s.box(x, side*7.6, BAY_H-.12, .35, 4.0, .24, "teal")
        for x in (-35.8, -31.2, -26.7):
            s.box(x, side*4.5, BAY_H-.05, 2.6, .5, .1, "lamp")
        s.box(-31, side*3.0, BAY_H-.35, 20, .25, .4, "iron")
    bulkhead(s, "y", BAY_AFT, -9.85, 9.85, height=BAY_H)
    s.box(-31, 0, BAY_H+.1, 22.3, 20.3, .2, "cream", True)
    # Closed stern door, built from four sliding leaves.
    for j in range(4):
        y = -5.25+3.5*j
        s.box(-41.76, y, 2.6, .16, 3.42, 5.2, "alloy", True)
        for z in (1.2, 2.6, 4.0):
            s.box(-41.66, y, z, .06, 3.1, .12, "iron")
        s.box(-41.65, y, .35, .06, 3.3, .3, "coral")
    for y in (-7.2, 7.2):
        s.box(-41.7, y, 2.75, .4, .36, 5.5, "coral", True)
    s.box(-41.7, 0, 5.4, .4, 14.7, .4, "coral", True)
    # Travelling hoist, high above the clear walking height.
    s.box(-34.8, 0, BAY_H-.7, .5, 6.6, .35, "coral")
    s.bar((-34.8, 0, BAY_H-.8), (-34.8, 0, 4.6), .035, "iron")
    s.box(-34.8, 0, 4.5, .35, .35, .3, "brass")
    # Landing ring and cargo cover, inside the outer walking lane.
    for j in range(48):
        a = tau*(j+.5)/48
        s.box(-31+5*cos(a), 5*sin(a), .007, .12, .5, .01, "coral", yaw=a)
    shuttle(s)
    s.part = s.world
    for x, y, h in ((-25, -5.7, 1.3), (-26.4, -5.7, .85), (-24.2, 5.5, 1.3),
                    (-36, 5.8, 1.3), (-37, -5.6, .85), (-35.6, -5.8, 1.7)):
        s.box(x, y, h/2, 1.2, 1.2, h, "wood", True)
        s.box(x, y, h*.55, 1.24, 1.24, .1, "teal")
    for y in (-2.2, 2.2):
        s.drum(-21, y, .5, .38, 1.0, "brass", True)
        s.box(-20.55, y*2, 1.0, .7, 1.5, 2.0, "teal", True)


def mess_hall(s):
    for k, (x, y) in enumerate(((-14.2, -6), (-14.2, 0), (-14.2, 6),
                                (-17, -3.2), (-17, 3.2))):
        s.group(f"mess_table_{k}", x, y)
        s.box(0, 0, .74, .9, 2.6, .09, "wood", True)
        for dy in (-.8, .8):
            s.box(0, dy, .35, .3, .2, .69, "iron", True)
        for side in (-1, 1):
            s.box(side*.85, 0, .42, .36, 2.4, .08, "coral", True)
            s.box(side*.85, 0, .19, .2, 1.8, .38, "iron", True)
    s.group("galley", -19.35, 0)
    s.box(0, 0, .5, .85, 7.5, 1.0, "teal", True)
    s.box(.02, 0, 1.03, .95, 7.6, .07, "alloy", True)
    s.box(-.2, 0, 2.35, .5, 7.5, .7, "cream", True)
    for y in (-2.6, 0, 2.6):
        s.drum(0, y, 1.23, .24, .33, "brass", True)


def side_rooms(s):
    s.group("chart_store", 5.25, 0)
    for y in (-4.3, 4.3):
        s.box(0, y, 1.0, 3.6, .7, 2.0, "teal", True)
        for j in range(5):
            s.box(-1.4+j*.7, y-(.38 if y > 0 else -.38), 1.0, .58, .05, 1.7, "cream")
    s.box(0, 1.9, .5, 1.6, .8, 1.0, "wood", True)
    s.group("bunk_room", -5.25, 4)
    for x in (-2.7, 2.7):
        for z in (.45, 1.55):
            s.box(x, .7, z, .95, 2.1, .16, "iron", True)
            s.box(x, .7, z+.14, .85, 2.0, .12, "coral", True)
        for y in (-.32, 1.72):
            s.box(x, y, 1.0, .95, .07, 2.0, "alloy", True)
    s.group("stores", -5.25, -4)
    for x, y, h in ((-2.6, -1.4, 1.2), (-1.4, -1.5, .8), (2.5, -1.2, 1.6), (2.5, .3, .8)):
        s.box(x, y, h/2, 1.05, 1.05, h, "wood", True)
        s.box(x, y, h*.55, 1.09, 1.09, .1, "teal")


def corridors(s):
    s.part = s.world
    for side in (-1, 1):
        # Shallow lockers and a hull-side bench give cover without closing the aisle.
        for x in (-6.2, 4.2):
            s.box(x, side*6.9, 1.0, 1.8, .45, 2.0, "teal", True)
            for dx in (-.6, 0, .6):
                s.box(x+dx, side*7.14, 1.0, .52, .04, 1.8, "cream")
        for x in (-3, 7):
            s.box(x, side*9.55, .4, 1.6, .5, .8, "wood", True)
        s.box(0, side*9.82, 1.05, 18, .05, .12, "coral")
        for x in range(-8, 9, 4):
            s.box(x, side*AISLE, 3.26, 1.5, .3, .08, "lamp")
        s.box(0, side*(AISLE-1), .006, 17.5, .08, .008, "coral")
    for y in (-4, 4):
        s.box(0, y, 3.26, .3, 1.5, .08, "lamp")
    for x in (-17, -13, 10.5):
        for y in (-5, 0, 5):
            s.box(x, y, 3.26, .5, 1.8, .08, "lamp")


def halyard_deck():
    s = Scene("halyard_deck", "Halyard Deck", 911, (42.3, 10.3), ("152a30", "2b464a"),
              dict(ground="8f8a7c", hull="d8cfb8", cream="efe6cf", teal="2f7476",
                   coral="d9694f", wood="a9825a", lamp="fff1d2", signal="86e6cf"))
    s.root.find("visual/headlight").set("ambient", ".50 .50 .50")
    interior_lighting(s, [((BRIDGE_X, 0, 4.0), (.55, .60, .60)), ((10.5, 0, 3.1), (.45, .43, .38)),
                          ((0, 0, 3.1), (.45, .43, .38)), ((-14.5, 0, 3.1), (.55, .50, .42)),
                          ((-26, 0, 6.5), (.55, .55, .52)), ((-37, 0, 6.5), (.55, .55, .52))])
    aisle_doors = ((-AISLE, 2.2), (AISLE, 2.2))
    for side in (-1, 1):
        bulkhead(s, "x", side*10, -19.85, 12.15)
        bulkhead(s, "y", side*9, -9.85, 9.85, (*aisle_doors, (0, 1.8)))
        # Core rooms stop at the fore-aft and cross-ship passages.
        bulkhead(s, "x", side*6.5, 1.5, 8.85)
        bulkhead(s, "x", side*6.5, -8.85, -1.5)
        bulkhead(s, "y", -1.5, *sorted((side*1.65, side*6.35)))
        bulkhead(s, "x", side*1.5, -8.85, -1.35, ((-5.25, 1.7),))
    bulkhead(s, "y", 1.5, -6.35, 6.35, ((0, 1.8),))
    bulkhead(s, "y", 12, -9.85, 9.85, ((0, 2.2),))
    bulkhead(s, "y", BAY_FORE, -9.85, 9.85, aisle_doors, height=BAY_H)
    s.box(-3.85, 0, 3.4, 32, 20.3, .2, "cream", True)
    bridge(s)
    s.part = s.world
    approach(s)
    mess_hall(s)
    side_rooms(s)
    corridors(s)
    hangar_bay(s)
    # MuJoCo 4.1 samples image rows bottom-up; flip V so the sign is upright.
    for mesh in s.asset.findall("mesh"):
        if mesh.get("name") == "plaque_face":
            mesh.set("texcoord", "0 1 1 1 1 0 0 0 .5 .5")
    s.group("identification", 0, 9.76)
    s.plaque(0, 0, 2.05)
    s.camera("bridge", (23.2, -2.6, 2.7), (31, 1, 1.1), 78)
    s.camera("approach", (12.6, 0, 1.65), (25, 0, 1.4), 65)
    s.camera("hangar", (-21, -8.9, 4.4), (-33, 1, 1.3), 75)
    s.camera("mess", (-9.8, -8.6, 2.3), (-17, 3, .8), 70)
    s.camera("corridor", (-8.2, -AISLE, 1.65), (5, -AISLE, 1.35), 68)
    # Down the starboard aisle, around the chart table, then aft around the hangar.
    orbit = [(BRIDGE_X+3.2*cos(a), 3.2*sin(a)) for a in (pi+j*pi/4 for j in range(9))]
    route = [(0, 0), (0, -AISLE), (10.5, -AISLE), (10.5, 0), *orbit, (10.5, 0),
             (10.5, AISLE), (-38.5, AISLE), (-38.5, -AISLE), (0, -AISLE)]
    xml = s.finish(route, (0, -7.5, 1.7), (0, 9, 1.5),
                   overview=((-40.8, 9, 5.6), (-28, -2, .8), 75), plan_height=3.25)
    # The hull is long and narrow; frame its length instead of a square around it.
    wide = 'fovy="91.368"'
    assert xml.count(wide) == 1
    return xml.replace(wide, 'fovy="55"')
