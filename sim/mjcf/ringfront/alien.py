"""Two alien architectural landscapes, before and after biological overgrowth."""
from math import cos, pi, sin, tau

from .landmarks import arch, hoop, inlay_arc
from .model import Scene


def vesper():
    s = Scene("vesper_lens","Vesper Lens",529,(22,19),("292a5c","b093ba"),
              dict(ground="85849b", shell="695683", violet="926d9e", nacre="c9afcc",
                   dark="393953", copper="cf936c", lamp="ffbc9d", signal="88fbf3"))
    s.boundary("dark",1.25)
    s.hills(("shell","dark","violet"),4.3)
    # A crown of freestanding elliptical towers makes the horizon read as a city.
    s.group("distant_crown",0,0)
    for j in range(30):
        a = tau*j/30
        x,y = 39*cos(a),34*sin(a)
        h,r = s.rng.uniform(6,20),s.rng.uniform(1,2.6)
        s.vessel(x,y,[(0,r,r*.75,0),(.32*h,r*.92,r*.69,0),
                      (.64*h,r*1.08,r*.79,.27*r),(.86*h,r*.55,r*.42,.6*r),
                      (h,r*.055,r*.03,.77*r)],"shell" if j%3 else "violet",10,a)
        s.oval(x+.28*r,y,h*.65,r*1.15,r*.86,.21,"copper")
    # Scalloped canopies surround the lens; each one has a clear through-passage.
    for idx,(x,y,r,angle) in enumerate([(-9,5,6.1,.08),(10,-6,4.7,.4),(9,10,4.3,.32)]):
        s.group(f"petal_pavilion_{idx}",x,y,angle)
        for j in range(6):
            a = tau*j/6
            dx,dy = cos(a),sin(a)
            s.oval(r*dx,r*dy,1.58,.54,.54,1.68,"shell",True)
            s.tube([(r*dx,r*dy,1.5),((r+.2)*dx,(r+.2)*dy,3.3),
                    ((r-.5)*dx,(r-.5)*dy,4.65),((r-1.4)*dx,(r-1.4)*dy,5.3)],
                   [.43,.37,.28,.16],"copper",10)
            for side in (-1,1):
                # One tapering wing on each side of the petal's spine.
                c = a+side*.49
                rings = []
                for t,w,z in ((.18,.10,5.9),(.45,.77,5.84),(.78,1,5.2),(1.08,.27,4.63)):
                    pts=[]
                    for angle2,off in ((a,0),(a+(c-a)*w,-.28),(a+(c-a)*w,-.48),(a,-.2)):
                        pts.append((r*t*cos(angle2),r*t*sin(angle2),z+off))
                    rings.append(pts)
                s.loft(rings,"nacre" if j%2==0 else "violet")
            s.oval(r*dx,r*dy,2.8,.28,.28,.29,"signal")
        s.oval(0,0,5.86,r*.26,r*.26,.45,"copper")
    s.group("mercury_lens",2,6)
    s.vessel(0,0,[(0,2.32,2.32,0),(.52,2.45,2.45,0),(.84,1.87,1.87,0),
                  (1.34,.76,.76,0)],"dark",20,solid=True)
    for a,r,material in ((.2,2.58,"copper"),(1.2,2.3,"nacre"),(2.45,2,"violet")):
        hoop(s,(0,0,3.98),r,.105,material,a)
    s.oval(0,0,3.98,.94,.94,.94,"signal")
    s.group("southern_colonnade",-11,-11)
    for x in (-5,-2.5,0,2.5,5):
        s.vessel(x,0,[(0,.76,.91,0),(.65,.77,.94,0),(2,.38,.52,0),
                      (3.66,.79,1.14,.32)],"shell",8,solid=True)
        s.oval(x,0,3.67,.85,1.15,.13,"copper")
    s.oval(0,0,4.05,6.65,1.45,.58,"violet")
    s.plaque(0,-.53,3.89)
    s.group("processional_mosaic",0,0)
    for x,y,r in [(-9,5,6.1),(10,-6,4.7),(9,10,4.3),(2,6,2.6)]:
        for offset,mat in ((.15,"copper"),(.48,"nacre")):
            inlay_arc(s,x,y,r+offset,.23,5.98,mat,.085)
    for j in range(12):
        a = tau*j/12
        s.oval(2+3.6*cos(a),6+3.6*sin(a),.009,.34,.11,.008,"nacre",yaw=a)
    route = [(0,0),(-4,-4),(-9,-3),(-9,1),(-9,8),(-10,14),(0,15),(8,14),(9,10),
             (10.4,5.5),(15,4),(16,-1.8),(12,-1.7),(10,-6),(6,-10),(3,-14),(-3,-14),(-3,-6)]
    return s.finish(route,(-3,-7,1.7),(0,7,3.6))


def mycelium():
    s = Scene("umber_vault","Umber Vault",631,(20,20),("393745","9e8172"),
              dict(ground="82736b", ceramic="73717e", bone="c7ac84", husk="795547",
                   rust="a55e4d", gill="d49662", cap="9b6754", lamp="ffbc72",
                   signal="a8e1c2", shell="595466"))
    # The enclosing hull is intact on two sides and ruptured at its ends.
    s.boundary("shell",2.55)
    s.hills(("husk","shell","rust"),6.6)
    s.group("pressure_hull",0,0)
    for side in (-1,1):
        for j in range(9):
            x = -17.6+j*4.4
            s.box(x,side*20,3.2,4.28,.67,6.4,"ceramic",True)
            s.box(x,side*19.6,3.65,3.82,.15,2.2,"shell")
            for k in range(4):
                s.box(x-1.32+k*.89,side*19.49,3.6,.09,.1,1.73,"brass")
            s.tube([(x-1.6,side*19.45,0),(x-.9,side*19.43,2.4),
                    (x+1.2,side*19.42,4.6),(x+.7,side*19.4,6.45)],
                   [.37,.27,.21,.075],"husk")
    s.group("west_nave",-9,1)
    for y in (-9,-5,-1,3,7,11):
        arch(s,0,y,8,5.15,.36,"bone")
        for side in (-1,1):
            s.bar((side*4,y,0),(side*4,y,1.6),.53,"husk",True)
        s.oval(0,y,5.15,.62,.53,.29,"gill")
    s.box(0,-9,4.44,4.35,.55,1.18,"shell")
    s.plaque(0,-9.35,4.44)
    for x in (-2.5,0,2.5):
        s.tube([(x,-9,4.75),(x+.16,-6,4.58),(x,-3,4.87),(x+.3,1,4.54),
                (x,4,4.81),(x-.18,8,4.64),(x,11,4.8)],[.13]*7,"rust")
    s.group("culture_chambers",0,0)
    for idx,(x,y,r,h) in enumerate([(4,7,2.6,5.2),(12,0,2.05,4.2),(2,-9,1.8,3.6),
                                    (13,13,1.75,3.7),(-15,-12,1.45,3.3)]):
        s.vessel(x,y,[(0,r,r,0),(.45,r*1.08,r*1.08,0),
                      (h-.4,r*.87,r*.87,0),(h,r*.67,r*.67,0)],"ceramic",14,solid=True)
        for j in range(9):
            a = tau*j/9
            dx,dy=cos(a),sin(a)
            pts = [(x+(r+1.2)*dx,y+(r+1.2)*dy,.09),
                   (x+(r+.16)*dx,y+(r+.16)*dy,.66),
                   (x+.98*r*cos(a+.2),y+.98*r*sin(a+.2),h*.49),
                   (x+.88*r*cos(a-.12),y+.88*r*sin(a-.12),h*.77),
                   (x+.63*r*dx,y+.63*r*dy,h+.08)]
            s.tube(pts,[.08,.24,.21,.18,.065],"husk",8)
            if j%2==idx%2:
                z = h*(.4+.09*(j%4))
                s.oval(x+r*dx,y+r*dy,z,.69,.54,.18,"gill",yaw=a)
                s.oval(x+r*dx,y+r*dy,z+.11,.73,.58,.24,"cap",yaw=a)
        # Tall hyphae curve towards a cluster of luminous fruiting bodies.
        for j in range(7):
            a = tau*j/7
            dx,dy = cos(a),sin(a)
            rise = .78+1.35*(1+sin(2*a))*.5
            tip = (x+1.02*r*dx,y+1.02*r*dy,h+rise)
            s.tube([(x+.36*r*dx,y+.36*r*dy,h-.05),(x+.6*r*dx,y+.6*r*dy,h+.54),
                    tip],[.19,.13,.065],"bone",8)
            s.oval(*tip,.36,.28,.51,"lamp" if j%3 else "signal")
    s.group("spore_gallery",12,-11)
    for y in (-3,0,3):
        arch(s,0,y,5.8,3.85,.29,"ceramic")
        s.oval(0,y,3.89,3.55,1.65,.52,"husk")
        for x in (-2.8,2.8):
            s.oval(x,y,2.12,.38,.35,.24,"lamp")
    s.group("fractured_roof",0,0)
    # Torn roof segments leave a diagonal skylight above the fungal chambers.
    for j in range(8):
        x=-17.5+5*j
        for side in (-1,1):
            reach=4.4+2.2*sin(1.6*j+side)
            path=[(x,side*19.8,5.6),(x,side*17.8,7.1),
                  (x+.36,side*(17.8-reach),7.9)]
            s.tube(path,[.46,.38,.19],"bone",8)
            for k in range(2):
                s.box(x+1.4+k*1.6,side*(19.5-reach/2),6.64,1.58,reach+1.5,
                      .26,"shell",yaw=.035*sin(j))
            for k in range(3):
                xx=x+.36+k*.29
                yy=side*(17.8-reach)+.3*k
                s.tube([(xx,yy,7.85),(xx+.18,yy,6.65),(xx+.05,yy+.2,5.45+.3*k)],
                       [.1,.068,.027],"rust",6)
    route = [(0,0),(-2.8,-4),(-3,-10.6),(-9,-11),(-9,0),(-9,14),(-2,15),(5,14),(9,9),
             (8,3),(5,0),(6,-5),(12,-6),(12,-15),(4,-16),(-2,-12),(-3,-4)]
    return s.finish(route,(-8,-13,1.7),(-6,6,2.8))
