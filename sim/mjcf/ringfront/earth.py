"""Two terrestrial sites: a river-basin pumping station and an intermodal freight yard."""
from math import cos, pi, sin, tau

from .landmarks import hall, palm, rock, stripe
from .model import Scene


def reedwater():
    s = Scene("reedwater", "Reedwater Intake", 137, (23,18), ("598b8b","dae1b5"),
              dict(ground="958c69", wall="91aaa0", roof="3d6861", leaf="477347", fern="81a349",
                   bark="705745", shale="687565", ridge="54755b", water="4e9b99", clay="bb7e51"))
    s.boundary("shale")
    s.hills(("ridge","shale","leaf"),8)
    s.group("pump_house",-9,8)
    hall(s,7.5,9,4.2,"wall","iron","roof")
    s.box(0,-4.61,4.03,7.8,.26,1.13,"roof")
    s.plaque(0,-4.79,4.03)
    for x in (-4.45,4.45):
        s.bar((x,-4,1.13),(x,4,1.13),.33,"roof",True)
        for y in range(-4,5):
            s.box(x,y,1.13,.74,.12,.74,"brass")
    # The settling basin is enclosed at the edge; the water surface is purely visual.
    s.group("settling_basin",9,4)
    s.box(0,0,.39,8,8,.78,"shale",True)
    s.box(0,0,.79,7.7,7.7,.06,"water")
    for i in range(6):
        s.box(0, -3.05+i*1.2,.827,7.3,.036,.01,"wall")
    for x in (-3.9,3.9):
        s.box(x,0,.9,.23,8.1,.25,"wall",True)
    for y in (-3.9,3.9):
        s.box(0,y,.9,8.1,.23,.25,"wall",True)
    for x in (-2.3,0,2.3):
        s.tube([(x,4,2.7),(x,3.5,2.7),(x,3,2.5),(x,2.8,2.1)],
               [.29,.29,.28,.27],"brass")
        s.bar((x,2.8,.85),(x,2.8,2.1),.17,"signal")
    s.group("intake_header",9,10)
    s.box(0,0,1.4,8.8,3,2.8,"wall",True)
    s.box(0,0,2.89,9.2,3.4,.25,"roof")
    for x in (-2.7,0,2.7):
        s.oval(x,-1.51,1.48,.97,.13,.97,"iron")
        for j in range(7):
            a = tau*j/7
            s.bar((x,-1.67,1.48),(x+.82*cos(a),-1.67,1.48+.82*sin(a)),.055,"brass")
    s.group("grove",0,0)
    for x,y,h in [(-18,10,6),(-17,-4,7),(-8,-6,5.7),(5,-9,6.2),(18,-3,7.2),
                  (18,13,7.7),(1,12,5),(-14,-12,6.7)]:
        palm(s,x,y,h)
        for j in range(4):
            a = tau*j/4+.4
            rock(s,x+1.35*cos(a),y+1.35*sin(a),s.rng.uniform(.35,.7),s.rng.uniform(.45,.9),"shale")
    for j in range(24):
        y = -23 if j%2 else 23
        palm(s,-31+2.7*j,y+s.rng.uniform(-2,2),s.rng.uniform(5,10))
    # A winding drainage channel occupies the eastern margin. A continuous bank
    # separates the flat walking surface from the reeds and shallow water.
    s.group("reed_channel",0,0)
    for i in range(16):
        y = -16+i*2.12
        edge = 20+.62*sin(i*.65)
        s.box((23+edge)/2,y,.16,23-edge,2.17,.32,"water",True)
        rock(s,edge,y,.69,.68+.15*cos(i),"shale")
        for j in range(5):
            xx,yy=edge+s.rng.uniform(.2,1.7),y+s.rng.uniform(-.9,.9)
            h=s.rng.uniform(.54,1.41)
            s.bar((xx,yy,.32),(xx+.12,yy+.09,h),.029,"fern")
            s.oval(xx+.12,yy+.09,h,.055,.055,.14,"bark")
    # Broad layered crowns contrast with the split palm fronds at the intake.
    for x,y,h in [(-19,14,6.2),(-20,-11,6.8),(19,-13,5),(1,18.8,7.7)]:
        s.bar((x,y,.2),(x+.3,y,h*.75),.38,"bark",True)
        for j in range(7):
            a = tau*j/7
            xx,yy=x+2.4*cos(a),y+2.4*sin(a)
            s.bar((x+.2,y,h*.54),(xx,yy,h-.55),.14,"bark")
            s.oval(xx,yy,h+.35*sin(2*a),2.1,1.45,.92,"leaf" if j%2 else "fern",yaw=a)
            s.tube([(xx,yy,h-.22),(xx+.17,yy,h-1.48),(xx+.12,yy+.11,h-2.2)],
                   [.07,.044,.018],"leaf",5)
    # Ferric survey stakes along the return path.
    for x in range(-16,19,4):
        s.box(x,-15, .61,.16,.16,1.22,"clay",True)
        s.box(x,-15,1.19,.18,.18,.12,"lamp")
    route = [(0,0),(-9,0),(-9,14),(-2,15),(4,14),(15,14),(15,-5),(11,-12),
             (-3,-12),(-3,-3)]
    return s.finish(route,(-1,-12,2.15),(0,6,2.25))


def freight():
    s = Scene("kiln_quay","Kiln Quay",213,(27,16),("567684","e9c494"),
              dict(ground="93968b", rust="b35435", ochre="e6af52", enamel="427a80",
                   siding="afb7aa", ridge="887960", ridge2="616d70"))
    s.boundary("iron",1.5)
    s.hills(("ridge","ridge2","ridge"),4.8)
    s.group("customs_shed",-16,2)
    hall(s,9,14,4.8,"siding","enamel","iron")
    for i in range(8):
        s.box(-4.71,-6+i*1.7,1.55,.11,.09,2.9,"alloy")
    s.group("freight_gantry",5,1)
    for x in (-6.5,6.5):
        for y in (-3.6,3.6):
            s.box(x,y,.38,1.55,1.8,.76,"iron",True)
            s.box(x,y,4.7,.65,.75,8.6,"ochre",True)
        for i in range(4):
            z = 1.1+i*1.9
            s.bar((x,-3.5,z),(x,3.5,z+1.85),.13,"rust")
            s.bar((x,3.5,z),(x,-3.5,z+1.85),.13,"rust")
        s.box(x,0,8.9,.9,9,.55,"ochre")
    for y in (-3.6,3.6):
        for z in (8.7,10):
            s.box(1,y,z,18,.45,.4,"ochre")
        for i in range(9):
            x = -7.6+i*1.94
            s.bar((x,y,8.8),(x+.96,y,9.94),.11,"brass")
            s.bar((x+.96,y,9.94),(x+1.92,y,8.8),.11,"brass")
    s.plaque(.1,-3.91,9.35)
    s.box(2,0,8.73,2.6,8,.55,"iron")
    s.box(2,0,8.19,2.1,2.4,.64,"rust")
    for x in (1.3,2.7):
        s.bar((x,0,7.94),(x,0,5.25),.045,"seam")
    s.box(2,0,5.19,2.9,.8,.3,"ochre")
    s.group("marshalling_lanes",0,0)
    for x,y,w,mat in [(-7,-9,6,"rust"),(8,-10,7,"enamel"),(16,10,7,"ochre"),
                      (-4,11,7,"enamel"),(22,0,5.6,"rust"),(-22,-11,5.2,"ochre")]:
        s.box(x,y,1.42,w,2.75,2.84,mat,True)
        for side in (-1,1):
            for j in range(15):
                s.box(x+w*(j/15-.46),y+side*1.39,1.42,.09,.08,2.65,mat)
            s.box(x,y+side*1.4,2.76,w+.12,.14,.12,"iron")
        for dx in (-w*.48,w*.48):
            s.box(x+dx,y,1.42,.15,2.87,2.9,"iron")
    for y in (-6.1,-13.2):
        for x in range(-17,22,4):
            stripe(s,x,y,2.2,0,"chalk")
    for i in range(10):
        stripe(s,17+i*.65,-5.6,.98,.82,"ochre",.24)
    # Loading apron, slotted trench drains and recessed inspection hatches.
    for x in (-23,-10,1,13,23):
        s.box(x,-14.7,.011,2.6,.68,.018,"iron")
        for k in range(16):
            s.box(x-1.18+k*.156,-14.7,.024,.055,.54,.014,"alloy")
    s.group("gantry_winch",5,1)
    for x in (-6.5,6.5):
        for y in (-3.6,3.6):
            s.box(x,y,2.35,.71,.8,.92,"iron")
            for k in range(3):
                s.box(x,y-.416,2.04+k*.25,.67,.035,.084,"ochre")
    for i in range(9):
        s.bar((1.12+i*.22,-.56,8.02),(1.12+i*.22,.56,8.02),.14,"brass")
    s.group("kiln_skyline",-9,22)
    for x,h in [(-15,9),(-11,13),(0,10.5),(13,12.4),(21,9.5)]:
        s.vessel(x,0,[(0,2.5,2.5,0),(h*.57,2.4,2.4,0),(h*.75,1,1,0),
                      (h,.95,.95,0)],"siding",18)
        for z in (.81*h,.92*h):
            s.drum(x,0,z,1,.48,"rust")
    route = [(0,0),(0,-5),(17,-5),(17,4.7),(12,6.55),(2,7.2),(-8,7.1),(-9,12),
             (-16,12),(-16,-7),(-13,-13),(-1,-13),(0,-5)]
    return s.finish(route,(-10,-5.4,2.05),(6,2.8,4.35))
