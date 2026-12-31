"""An arid meridian survey court and a polar radio relay."""
from math import cos, pi, sin, tau

from .landmarks import hall, hoop, inlay_arc, stripe
from .model import Scene


def meridian():
    s = Scene("meridian_wash","Meridian Wash",321,(26,20),("6787a6","efd2ab"),
              dict(ground="dfb989", mesa="b77552", strata="d39a69", flint="836354",
                   shell="596874", enamel="abc2be", core="376c77"))
    s.boundary("strata",1)
    s.hills(("strata","mesa","flint"),9)
    # Layered remnants outside the course, each with an undercut and a caprock.
    s.group("erosion_shelves",0,0)
    for j in range(17):
        x,y = s.rng.uniform(-35,35), s.rng.choice((-1,1))*s.rng.uniform(23,32)
        r,h = s.rng.uniform(2.2,5.3),s.rng.uniform(2.8,7)
        phase = s.rng.uniform(0,pi)
        for low,high,ratio,top,mat in [(0,.58,.97,.72,"mesa"),(.58,.7,.75,.71,"flint"),
                                       (.7,.91,.9,.88,"mesa"),(.91,1,.93,.82,"strata")]:
            s.vessel(x,y,[(low*h,r*ratio,r*.67*ratio,0),
                          (high*h,r*top,r*.67*top,0)],mat,8,phase)
    # Paired fins taper in opposite directions. Each entrance has an 8 m opening.
    for idx,(x,y,yaw) in enumerate([(-11,3,-.32),(9,8,.56),(10,-9,1.4)]):
        s.group(f"meridian_gate_{idx}",x,y,yaw)
        for side in (-1,1):
            dx=side*4.8
            s.vessel(dx,0,[(0,1.55,2.1,0),(1.1,1.66,2.1,0),
                           (3.7,1.2,1.45,side*.28),(8,.43,.86,-side*1.0),
                           (9.5,.12,.44,-side*1.55)],"shell",4,pi/4,True)
            s.vessel(dx,-.28,[(1,1.04,1.65,0),(3.45,.94,1.39,side*.23),
                               (7.8,.22,.62,-side*1.08)],"enamel",4,pi/4)
            s.bar((dx,-1.51,1.63),(dx+side*.14,-1.17,3.4),.071,"signal")
        for j in range(4):
            stripe(s,0,-1.8+j*1.15,4-.44*j,0,"enamel",.075)
    s.group("astrolabe_court",-2,11)
    s.drum(0,0,.52,2.15,1.04,"shell",True)
    s.drum(0,0,1.13,1.74,.21,"brass")
    s.drum(0,0,1.56,.42,.86,"core",True)
    hoop(s,(0,0,4.03),2.38,.16,"brass",.22)
    hoop(s,(0,0,4.03),1.96,.13,"enamel",1.46)
    s.oval(0,0,4.03,.58,.58,.58,"signal")
    s.group("shaded_archive",-13,-10)
    hall(s,8,7.4,3.8,"shell","enamel","core")
    s.box(0,-3.78,3.7,8.5,.36,1.22,"core")
    s.plaque(0,-4.02,3.7)
    for x in (-2.3,0,2.3):
        s.vessel(x,0,[(4,.82,2.8,0),(4.9,.2,2.35,.39)],"enamel",4,pi/4)
    s.group("survey_transect",0,0)
    for i in range(12):
        stripe(s,-4.2+i*.76,-3.3, .45 if i%3 else .85,pi/2,"core",.09)
    for radius,mat in [(3.3,"brass"),(3.65,"enamel"),(5.4,"enamel")]:
        inlay_arc(s,-2,11,radius,.24,5.85,mat,.11)
    # Sandstone outcrops merge the perimeter with its larger eroded shelves.
    for side in (-1,1):
        for j in range(9):
            x,y=side*(24.7+.3*sin(j)), -17+j*3.7
            r,h=s.rng.uniform(1.3,2.4),s.rng.uniform(1.2,3.4)
            for z,cap,q,mat in ((0,.42,1,"mesa"),(.42,.53,.91,"flint"),
                                (.53,.78,.98,"strata"),(.78,1,.86,"mesa")):
                s.vessel(x,y,[(h*z,r*q,1.6*q,0),(h*cap,r*q*.9,1.5*q,.08)],
                         mat,7,.3,solid=True)
    route = [(0,0),(-9,-2),(-11,3),(-14,10),(-12,15),(4,16),(9,8),(17,2),
             (18,-8),(10,-9),(3,-10),(-5,-16),(-13,-16),(-13,-4),(-5,-2)]
    return s.finish(route,(-5,-5,1.8),(-5,9,3.7))


def hoarfrost():
    s = Scene("hoarfrost","Hoarfrost Array",422,(21,22),("466c9b","dce9ee"),
              dict(ground="d6e4e8", ice="8ec1ce", snow="e1e9e8", glacier="84a6b9",
                   bedrock="596e85", orange="d26a3c", teal="3d697a"))
    s.boundary("glacier",1.1)
    s.hills(("snow","glacier","snow"),10,spiky=True)
    s.group("radome",-9,8)
    s.vessel(0,0,[(0,2.7,2.7,0),(.9,2.5,2.5,0),(1.5,1.9,1.9,0),
                  (4,1,1,0)],"teal",12,solid=True)
    s.drum(0,0,2.4,1.55,.4,"orange")
    # Offset-feed parabolic reflector, tilted toward the main yard.
    def dish(radius,a,depth=0):
        x = radius*cos(a)
        v = radius*sin(a)
        w = .09*radius**2+depth
        return (x, .60*v-.80*w, 5.3+.8*v+.60*w)
    for j in range(16):
        a,b = tau*j/16,tau*(j+1)/16
        rings = []
        for r in (.15,1.35,2.6,3.65):
            rings.append([dish(r,a),dish(r,b),dish(r,b,-.14),dish(r,a,-.14)])
        s.loft(rings,"snow" if j%4 else "glacier")
        s.tube([dish(r,a,.04) for r in (.25,1.35,2.6,3.65)],[.048]*4,"alloy")
        s.bar(dish(3.65,a),dish(3.65,b),.09,"teal")
        if j%5==0:
            s.bar(dish(3.5,a),(0,-2.8,7.35),.063,"iron")
    s.oval(0,-2.8,7.35,.33,.3,.38,"orange")
    s.group("weather_lab",9,4)
    hall(s,7.2,11,3.65,"teal","orange","snow")
    s.box(0,-5.65,3.59,7.8,.31,1.15,"teal")
    s.plaque(0,-5.88,3.59)
    for x in (-3.97,3.97):
        for j in range(3):
            s.box(x,-3+j*2.45,1.8,.32,1.65,1.2,"iron",True)
            for k in range(5):
                s.box(x*1.046,-3+j*2.45,1.39+.19*k,.06,1.5,.06,"alloy")
    s.group("ice_garden",0,0)
    for x,y in [(-13,-9),(-5,-11),(8,-13),(15,13),(-2,17)]:
        for j in range(7):
            a = tau*j/7
            dx,dy = s.rng.uniform(.2,1.4)*cos(a),s.rng.uniform(.2,1.4)*sin(a)
            h,r = s.rng.uniform(1.1,4),s.rng.uniform(.35,.96)
            s.vessel(x+dx,y+dy,[(0,r,r*.73,0),(.70*h,r*.77,r*.57,dx*.36),
                                 (h,.06,.08,dx*.68)],"ice" if j%3 else "snow",5,a,True)
    # Wind socks, cross booms, antenna insulators and signal lamps.
    for x,y in [(-16,1),(1,12),(3,-7)]:
        s.drum(x,y,.32,.63,.64,"bedrock",True)
        s.bar((x,y,.5),(x,y,5.5),.115,"orange",True)
        s.bar((x-1.1,y,4.1),(x+1.1,y,4.1),.078,"iron")
        for z in (2.1,3.3,4.55):
            s.drum(x,y,z,.17,.33,"chalk")
        s.tube([(x,y,5.45),(x+.52,y+.05,5.4),(x+1.29,y+.16,5.18),
                (x+1.65,y+.29,4.98)],[.26,.29,.19,.07],"orange")
    s.group("drift_line",0,0)
    for j in range(14):
        y=-19+j*2.9
        for side in (-1,1):
            x=side*(20.8+.45*sin(j+side))
            s.oval(x,y,.18,1.45+.6*cos(j),2.55,.85+.42*sin(2*j),"snow",True,yaw=.25*j)
    # The elevated cable tray links the receiver and the ground-floor instrument lab.
    for x in (-4,2,6):
        s.bar((x,11.2,0),(x,11.2,4.8),.13,"teal",True)
        s.box(x,11.2,4.73,.35,1.1,.15,"orange")
    for y in (10.86,11.2,11.55):
        s.tube([(-4,y,4.82),(-1,y,4.31),(2,y,4.82),(4,y,4.43),(6,y,4.82)],
               [.045]*5,"iron")
    route = [(0,0),(-6,-2),(-13,-3),(-14,6),(-13,15),(-5,15),(-1.5,10),(2,6),
             (2,-3.8),(9,-4),(9,12.5),(13,11.7),(16,9),(17,-6),(13,-10),(4,-10),(0,-6)]
    return s.finish(route,(-2,-5,1.95),(-8,8,4.8))
