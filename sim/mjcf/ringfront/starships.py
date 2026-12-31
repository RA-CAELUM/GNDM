"""Two original, enclosed cruiser decks. All traversable compartments share z=0."""
from math import atan2, cos, hypot, pi, sin, tau
import xml.etree.ElementTree as ET

from .autumn_passages import AFT_TRANSIT, PORT_RETURN, autumn_passages
from .landmarks import inlay_arc, stripe
from .model import Scene, fmt


def interior_lighting(s, lamps):
    # Fill from above; local lights pick out the machinery inside the closed hull.
    s.world.find("light").set("castshadow", "false")
    for position, color in lamps:
        ET.SubElement(s.world, "light", pos=fmt(position), dir="0 0 -1",
                      diffuse=fmt(color), specular=".30 .30 .34", cutoff="82",
                      attenuation="1 .014 .006", castshadow="false")


def wall_segment(s, a, b, height, thickness, material):
    dx, dy = b[0] - a[0], b[1] - a[1]
    s.box((a[0]+b[0])/2, (a[1]+b[1])/2, height/2,
          hypot(dx, dy)+.07, thickness, height, material, True, yaw=atan2(dy, dx))


def viewport(s, y, width, bottom, top):
    """Set a continuous astronomical panorama behind the window mullions."""
    ET.SubElement(s.asset, "texture", name="sky_view", type="2d", file=s.slug+"_view.png")
    ET.SubElement(s.asset, "material", name="window_view", texture="sky_view",
                  emission=".62", specular="0", shininess="0")
    w = width/2
    corners = [(-w,y,bottom), (w,y,bottom), (w,y,top), (-w,y,top), (0,y+.03,(bottom+top)/2)]
    ET.SubElement(s.asset, "mesh", name="viewport_glass", vertex=fmt(n for p in corners for n in p),
                  texcoord="0 0 1 0 1 1 0 1 .5 .5",
                  face="0 1 2 0 2 3 0 4 1 1 4 2 2 4 3 3 4 0")
    s.geom("mesh", (0,0,0), None, "window_view", mesh="viewport_glass")
    for z in (bottom, top):
        s.box(0,y-.06,z,width+.24,.22,.16,"alloy")


def compressor(s, x):
    """Horizontal coolant drum with flanges, pitched impeller blades and pipe saddles."""
    s.group("port_compressor" if x < 0 else "starboard_compressor", x, 0)
    z = 2.27
    s.geom("cylinder", (0,0,0), (1.5,), "iron", solid=True,
           fromto=fmt((0,-4.7,z,0,4.7,z)))
    for y in (-4.78, -3.35, -1.55, .35, 2.25, 4.77):
        s.geom("cylinder", (0,0,0), (1.59,), "alloy",
               fromto=fmt((0,y-.12,z,0,y+.12,z)))
    for side in (-1,1):
        yy = side*4.99
        s.oval(0,yy,z,1.43,.13,1.43,"seam")
        for j in range(13):
            a = tau*j/13
            blade = [(r*cos(a+da), yy+side*dy, z+r*sin(a+da)) for r,da,dy in
                     ((.36,0,.07),(1.30,.22,.08),(1.33,.48,.02),(.4,.33,.23))]
            s.loft([blade, [(px,py+side*.07,pz) for px,py,pz in blade]], "steel")
        s.oval(0, yy+side*.16, z, .45,.21,.45,"amber")
    for y in (-3.5,3.5):
        s.box(0,y,.58,2.7,.81,1.16,"steel",True)
        for sign in (-1,1):
            s.bar((sign*1.34,y,.74), (sign*1.48,y,2.3),.11,"amber")
    for j in range(5):
        y = -3+j*1.45
        s.tube([(0,y,3.55),(0,y,4.22),(.22,y,4.5),(1.4,y,4.50)],
               [.145]*4,"copper")
    # Longitudinal header couples all five coolant risers to the aft manifold.
    s.bar((1.41,-4.0,4.50),(1.41,4.2,4.50),.24,"oxide")
    s.tube([(1.41,4.18,4.5),(1.41,4.65,4.5),(1.41,4.92,4.25),
            (1.41,4.92,3.42),(1.18,4.78,3.15)], [.22]*5, "copper")
    for y in (-3.75,-2.15,-.6,.9,2.42,3.88):
        s.geom("cylinder", (0,0,0), (.28,), "brass",
               fromto=fmt((1.41,y,4.5,1.41,y+.11,4.5)))
    for sign in (-1,1):
        for y in (-2.7,-.6,1.45,3.35):
            s.box(sign*1.5,y,z,.14,1.18,.67,"steel")
            for k in range(5):
                s.box(sign*1.58,y-.42+.21*k,z,.045,.08,.45,"seam")



def autumn_engineering():
    s = Scene("autumn_engineering", "Autumn Engineering Deck", 708, (12,22),
              ("111d2a","283647"), dict(ground="818982", steel="6b797c", plate="a2a9a0",
              amber="e9aa38", oxide="9f5c44", copper="bf855f", lamp="fff4c8", signal="8df7ec"))
    interior_lighting(s, [((0,-8,5.6),(.75,.77,.8)), ((0,4,5.6),(.75,.74,.63)),
                          ((0,17,5.5),(.45,.70,.84))])
    outline = [(-8,-22),(8,-22),(12,-17),(12,15),(8,22),(-8,22),(-12,15),(-12,-17)]
    for a,b in zip(outline, outline[1:]+outline[:1]):
        wall_segment(s,a,b,6.6,.38,"steel")
    s.box(0,0,6.72,24.5,44.5,.3,"plate",True)
    # Main frame stations run the length of the hull. Paired service pipes hug the walls.
    for side in (-1,1):
        for j in range(8):
            y = -14+j*4
            s.box(side*11.73,y,2.8,.62,.55,5.6,"iron",True)
            s.bar((side*11.6,y,4.3),(side*9.55,y,6.31),.28,"steel")
            s.box(side*10.12,y,5.72,.8,.58,.17,"lamp")
            s.box(side*11.70,y+1.55,2.04,.25,2.44,2.85,"plate")
            for k in range(6):
                s.box(side*11.54,y+.73+k*.31,2.85,.1,.15,.61,"seam")
        for z, mat in ((3.8,"copper"),(4.15,"alloy"),(4.48,"oxide")):
            s.bar((side*11.28,-15,z),(side*11.28,14.8,z),.115,mat)
        for y in range(-18,19,3):
            stripe(s,side*2.05,y,2.45,pi/2,"amber",.095)
        for x in (3.7,7.9):
            s.box(side*x,0,6.32,.38,34,.25,"iron")
    for y in range(-18,19,4):
        s.box(0,y,6.31,20,.36,.25,"steel")
        s.box(0,y,6.16,5,.26,.09,"lamp")

    # Three door openings across each transverse bulkhead connect the machinery bays.
    for y in (-10,10):
        for x, width in ((-10.8,2.4),(-4.7,4.6),(4.7,4.6),(10.8,2.4)):
            s.box(x,y,2.85,width,.46,5.7,"plate",True)
            s.box(x,y,1.15,width+.03,.50,.26,"oxide")
        s.box(0,y,4.87,24,.6,2.74,"steel",True)
        for x in (-8.3,0,8.3):
            s.box(x,y,3.50,2.6,.74,.17,"lamp")
        for x in (-4.7,4.7):
            for side in (-1,1):
                face = y+side*.27
                s.box(x,face,2.25,2.83,.10,1.32,"iron")
                s.box(x-.53,face+side*.076,2.25,1.32,.06,.92,"glass")
                for j in range(5):
                    s.box(x-.97+j*.22,face+side*.116,2.15,.08,.025,.17+.51*(1+sin(j))*.5,
                          "signal")
                for j in range(4):
                    s.box(x+.74,face+side*.07,1.92+j*.23,.78,.06,.07,"alloy")
        for x in (-8.3,0,8.3):
            for sign in (-1,1):
                s.bar((x+sign*.82,y,3.57),(x+sign*1.35,y,3.05),.13,"amber")
    s.plaque(0,9.62,4.45)
    for x in (-5.65,5.65):
        compressor(s,x)
    s.group("aft_thermal_exchange",0,-18)
    for x in (-6,-3,3,6):
        s.box(x,0,1.93,1.75,1.48,3.86,"iron",True)
        for z in range(9):
            s.box(x,.76,.42+z*.36,1.56,.14,.105,"alloy")
        s.bar((x,-.14,3.74),(x,-.14,5.89),.26,"oxide")
    s.group("forward_observation",0,0)
    viewport(s,21.72,14.7,.91,5.62)
    for x in (-6,-3,0,3,6):
        s.bar((x-.60,21.46,.91),(x+.60,21.46,5.62),.095,"steel")
    for side in (-1,1):
        s.box(side*6.5,17.65,.87,1.25,3.4,1.74,"steel",True)
        s.box(side*6.5,17.65,1.77,1.12,3.17,.08,"glass")
        for j in range(6):
            s.box(side*6.5,16.45+j*.45,1.823,.82,.12,.02,"signal" if j%3 else "amber")
    autumn_passages(s)
    route = [(0,0),(0,13),(0,18.8),(-3.6,18.8),(-3.8,14.5),(-8.3,13.5),
             *PORT_RETURN, *AFT_TRANSIT,
             (8.3,-6),(9,4),(8.3,12.5),(3.3,14.4),(0,12.5)]
    return s.finish(route,(1.3,-8.7,1.68),(-2.6,3.2,2.9),
                    overview=((-9.4,-8.1,5.38),(2.9,3,2.0),72),plan_height=6.07)


def rib(s, y, span, crown):
    """Split wishbone ribs leave the axial light trough visible between their tips."""
    for side in (-1,1):
        section = [(1,0,.52), (.97,1.6,.62), (.82,3.7,.50), (.60,crown-.7,.40),
                   (.33,crown,.24), (.11,crown-.15,.09)]
        points = [(side*span*u, y+.42*sin(pi*u), z) for u,z,_ in section]
        s.tube(points, [r for _,_,r in section], "pearl", 12)
        s.oval(side*span,y,.91,.72,.84,.96,"shell",True)
        s.tube([(x,y0-.37,z+.04) for x,y0,z in points[1:]],
               [.085,.075,.060,.044,.022], "signal", 8)


def ribbon_wall(s, side, y1, y2):
    """Faceted lower hull panels, with a continuous sweep along their upper seam."""
    def edge(y):
        return side*(6.25 + 1.1*cos(.22*y))
    segments = 10
    points = []
    for j in range(segments+1):
        y = y1+(y2-y1)*j/segments
        height = 2.55+.45*sin(pi*j/segments)
        points.append((edge(y),y,height))
    for a,b in zip(points,points[1:]):
        wall_segment(s,a[:2],b[:2],min(a[2],b[2]),.36,"shell")
    for j in range(1,segments,2):
        x,y,z = points[j]
        # Thin, tapered reliefs moulded into the inboard face of the shell.
        s.tube([(x-side*.23,y-.19,.31),(x-side*.26,y-.13,.91),
                (x-side*.24,y+.13,z-.62)], [.06,.095,.035],"pearl")
    s.tube(points, [.20]*len(points), "lilac")
    s.tube([(x-side*.13,y,z-.32) for x,y,z in points], [.055]*len(points), "signal")


def covenant_gallery():
    s = Scene("covenant_gallery","Covenant Resonance Gallery", 809, (15,19),
              ("201c3c","424264"),dict(ground="666783", shell="574874", lilac="b491c9",
              pearl="a498bd", cobalt="484c78", gold="d3aa73", signal="53f4e6", lamp="ffc3f1"))
    interior_lighting(s, [((0,-7,6.7),(.66,.56,.84)), ((1,6,6.7),(.42,.81,.79)),
                          ((-10,1,5.4),(.64,.50,.77)), ((8,10,5.4),(.65,.57,.82))])
    # Rounded side galleries narrow into two chord-shaped observation bays.
    outline = [(15*cos(tau*j/32), max(-17,min(17,19*sin(tau*j/32)))) for j in range(32)]
    for a,b in zip(outline,outline[1:]+outline[:1]):
        wall_segment(s,a,b,7.85,.44,"cobalt")
        for z,mat,r in ((.34,"lilac",.11),(4.35,"shell",.21),(6.64,"pearl",.18)):
            s.bar((*a,z),(*b,z),r,mat)
    s.oval(0,0,8.37,17.8,21.3,.42,"shell")
    # Close the hull above the transverse ribs, including the flat chord ends.
    s.box(0,0,8.02,30.5,38.4,.35,"cobalt",True)
    for y,span in ((-13,10.3),(-7,13.6),(0,14.3),(7,13.6),(13,10.3)):
        rib(s,y,span,7.05)
    for side in (-1,1):
        for start,end in ((-12,-5),(-.9,4.5),(9.5,13.1)):
            ribbon_wall(s,side,start,end)
        for x,y in ((10.7,-5),(12.4,2.8),(9.2,10.7)):
            s.oval(side*x,y,1.14,.92,1.38,1.34,"shell",True)
            s.oval(side*x,y,1.85,.87,1.08,.72,"lilac")
            s.oval(side*x,y,2.17,.19,.27,.42,"signal")
    # Parallel vault tracery fans out above the two side galleries.
    for side in (-1,1):
        for k in range(4):
            pts = []
            for j in range(21):
                t = j/20
                x = side*(1.3+.38*k+(5.7+.33*k)*sin(pi*t)**1.2)
                pts.append((x,-14+28*t,7.48-.60*sin(pi*t)+.07*k))
            s.tube(pts,[.10]*len(pts),"lilac" if k%2 else "pearl")
    for j in range(32):
        a = tau*j/32
        # Carved, fluted jambs articulate the pressure hull between rib stations.
        x, y = 14.54*cos(a), max(-16.5,min(16.5,18.5*sin(a)))
        if abs(y) > 15.3 and abs(x) < 6.5:
            continue
        s.tube([(x*.99,y*.99,.42),(x*.978,y*.978,1.9),(x*.98,y*.98,4.18),
                (x*.945,y*.945,5.13),(x*.91,y*.91,6.59)],
               [.19,.13,.105,.18,.24],"pearl",8)
    s.group("resonance_instrument",0,4)
    s.vessel(0,0,[(0,1.63,1.63,0),(.31,1.77,1.77,0),(.78,1.15,1.15,0),
                  (1.02,.56,.56,0)],"shell",24,solid=True)
    # A suspended lens is cradled by tapering, helically swept ceramic leaves.
    for j in range(7):
        a=tau*j/7
        rings=[]
        for z,r,w,twist in ((.58,1.26,.14,0),(1.55,1.58,.30,.13),
                             (2.45,1.51,.27,.37),(3.25,1.03,.15,.59),(3.52,.8,.025,.77)):
            phi=a+twist
            rings.append([((r+dr)*cos(phi)-dw*sin(phi),(r+dr)*sin(phi)+dw*cos(phi),z)
                          for dr,dw in ((-.12,-w),(.12,-w),(.12,w),(-.12,w))])
        s.loft(rings,"pearl" if j%2 else "lilac")
    s.oval(0,0,2.5,.78,.78,1.08,"signal")
    for k in range(3):
        pts=[]
        for j in range(65):
            a=tau*j/64
            pts.append(((2.13+.18*k)*cos(a),(2.13+.18*k)*sin(a),
                        4.7+.25*k+.68*sin(a+k*1.9)))
        s.tube(pts,[.075]*len(pts),"gold" if k==1 else "lamp")
    for r in (2.17,2.39,3.91):
        inlay_arc(s,0,0,r,.13,6.12,"lilac",.06)
    s.group("observation_aperture",0,0)
    viewport(s,16.70,12.5,1.4,6.20)
    for x in (-5.1,-2.8,2.8,5.1):
        s.tube([(x,16.46,1.36),(x*.86,16.42,3.20),(x*1.07,16.46,6.24)],
               [.16,.09,.16],"pearl",10)
    s.group("acoustic_archive",0,-16.4)
    for j in range(19):
        x = (j-9)*.48
        h = 2.4+1.4*(1+cos(x*.98))
        s.vessel(x,0,[(.20,.16,.22,0),(h-.31,.16,.22,0),(h,.09,.13,0)],"gold",8)
    s.group("entry_cartouche",0,-13.4,pi)
    s.box(0,0,4.87,5.85,.39,1.52,"shell")
    s.plaque(0,-.27,4.87)
    for x in (-2.65,2.65):
        s.bar((x,0,5.48),(x,0,7.82),.13,"pearl")
    route = [(0,0),(-3.4,2),(-3.8,6.5),(-1.5,10),(0,14.5),(3.7,13.6),(3.3,9.0),
             (5.8,7.4),(8.5,7.2),(9.15,3.5),(9.2,-2.9),(5.7,-3.2),
             (4,-8.5),(1,-13.2),(-3.9,-13.5),(-4.4,-8.4),(-2.5,-4)]
    return s.finish(route,(-2.65,-8.8,1.62),(.65,5,3.35),
                    overview=((9.2,-6,5.45),(-1.3,4.1,2.3),72),plan_height=7.64)
