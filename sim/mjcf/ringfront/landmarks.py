"""Reusable architecture and vegetation. Each builder works in a scene's current local frame."""
from math import ceil, cos, pi, sin, tau


def hall(s, width, depth, height, wall, edge, roof):
    """Pass-through workshop with open ends, clerestory panes, ribbed roof and services."""
    for side in (-1,1):
        x = side*width/2
        s.box(x,0,height*.32,.32,depth,height*.64,wall,True)
        s.box(x,0,height*.78,.28,depth,height*.28,"glass",True)
        s.box(x,0,height*.96,.4,depth,height*.08,edge,True)
        for j in range(6):
            y = depth*(j/5-.5)
            s.box(x,y,height*.5,.5,.22,height,edge,True)
        for y in (-depth*.5,depth*.5):
            s.box(x*.85,y,height*.48,width*.15,.55,height*.96,wall,True)
            s.box(x*.74,y,height*.45,.12,.57,height*.8,"lamp")
    s.box(0,0,height,width+.8,depth+.75,.34,roof,True)
    for j in range(9):
        s.box(0,depth*(j/8-.5),height+.24,width+.76,.12,.14,edge)
    for side in (-1,1):
        s.bar((side*width*.37,-depth*.44,height-.46),
              (side*width*.37,depth*.44,height-.46),.07,"lamp")


def palm(s, x,y,h, mat="leaf"):
    rng = s.rng
    lean = rng.uniform(-.7,.7)
    s.bar((x,y,.28),(x+lean,y+.2,h-.45),h*.055,"bark",True)
    for i in range(6):
        a = i*tau/6
        s.tube([(x+lean*.2,y,h*.28),(x+.45*cos(a),y+.45*sin(a),.38),
                (x+1.15*cos(a),y+1.15*sin(a),.04)],[.21,.18,.04],"bark",5)
    for i in range(11):
        a = tau*(i/11 + rng.uniform(-.024,.024))
        span = h*rng.uniform(.34,.56)
        base = (x+lean,y+.2,h-.4)
        # A folded blade gives each frond a midrib and a drooping, pointed end.
        rings = []
        for t,width,z in ((0,.025,0),(.3,.13,.16),(.62,.12,.13),(1,.004,-.12)):
            px,py = base[0]+span*t*cos(a),base[1]+span*t*sin(a)
            w = span*width
            rings.append([(px-w*sin(a),py+w*cos(a),base[2]+h*z),
                          (px,py,base[2]+h*z+w*.32),
                          (px+w*sin(a),py-w*cos(a),base[2]+h*z),
                          (px,py,base[2]+h*z-w*.09)])
        s.loft(rings,mat if i%3 else "fern")


def rock(s,x,y,r,h,mat):
    phase = s.rng.uniform(0,tau)
    s.vessel(x,y,[(-.18,r*.84,r*.77,0),(.27*h,r,r*.8,0),
                  (.84*h,r*.74,r*.64,.12*r),(h,r*.38,r*.32,-.05*r)],
             mat,7,phase,solid=True)


def arch(s,x,y,width,height,thickness,mat):
    # The arch is in the XZ plane. Uprights provide ground contacts.
    for side in (-1,1):
        s.drum(x+side*width/2,y,height*.19,thickness,height*.38,mat,True)
    points = [(x+width/2*cos(i*pi/20),y,height*.38+height*.62*sin(i*pi/20))
              for i in range(21)]
    s.tube(points,[thickness]*(len(points)),mat,10)


def hoop(s,center,r,thickness,mat,tilt=0):
    """Vertical meridian hoop that can rotate around its vertical axis."""
    x,y,z = center
    a = [tau*i/48 for i in range(49)]
    s.tube([(x+r*cos(t)*cos(tilt), y+r*cos(t)*sin(tilt), z+r*sin(t)) for t in a],
           [thickness]*len(a),mat,8)


def stripe(s,x,y,length,angle,mat,width=.13):
    s.box(x,y,.004,length,width,.007,mat,yaw=angle)


def inlay_arc(s, x, y, radius, start, end, mat, width=.09):
    # Ground markings have no contact geometry.
    segments = ceil(abs(end-start)*radius/.85)
    for i in range(segments):
        a = start+(end-start)*(i+.5)/segments
        stripe(s,x+radius*cos(a),y+radius*sin(a),2*radius*sin(abs(end-start)/(2*segments)),
               a+pi/2,mat,width)
