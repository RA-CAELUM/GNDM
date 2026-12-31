"""Static MJCF geometry for the Ringfront walking environments. Dimensions are metres."""
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
import random
import xml.etree.ElementTree as ET


OUT = Path(__file__).resolve().parents[1] / "scenes" / "ringfront"
COMMON = {
    "iron": "34414b", "seam": "202c34", "alloy": "9bafaf", "chalk": "e0dec9",
    "brass": "c28b4e", "lamp": "ffdb8d", "signal": "73ebea", "glass": "325b70",
}


def fmt(values):
    return " ".join(f"{v:.6g}" for v in values)


def rgb(hexcode):
    return [v / 255 for v in bytes.fromhex(hexcode)]


def norm(v):
    length = sqrt(sum(x*x for x in v))
    return tuple(x / length for x in v)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


class Scene:
    def __init__(self, slug, title, seed, half_size, sky, palette):
        self.slug = slug
        self.rx, self.ry = half_size
        self.rng = random.Random(seed)
        self.root = ET.Element("mujoco", model=title)
        ET.SubElement(self.root, "compiler", angle="radian")
        ET.SubElement(self.root, "statistic", center="0 0 2", extent=str(max(half_size)*2))
        vis = ET.SubElement(self.root, "visual")
        ET.SubElement(vis, "global", offwidth="1440", offheight="900")
        ET.SubElement(vis, "map", znear=".0006", zfar="7", fogstart="1.15", fogend="3.1")
        ET.SubElement(vis, "rgba", fog=fmt([*rgb(sky[1]), 1]), haze=fmt([*rgb(sky[1]), 1]))
        ET.SubElement(vis, "headlight", ambient=".34 .36 .40", diffuse=".26 .26 .26",
                      specular=".08 .08 .08")
        self.asset = ET.SubElement(self.root, "asset")
        ET.SubElement(self.asset, "texture", type="skybox", builtin="gradient",
                      rgb1=fmt(rgb(sky[0])), rgb2=fmt(rgb(sky[1])), width="256", height="1536")
        ET.SubElement(self.asset, "texture", type="2d", name="ground_tex", file=slug+".png")
        for name, color in {**COMMON, **palette}.items():
            attrs = {}
            if name == "ground":
                attrs.update(texture="ground_tex", texrepeat=".19 .19", texuniform="true")
            metal = name in ("iron", "alloy", "brass", "glass", "shell")
            ET.SubElement(self.asset, "material", name=name, rgba=fmt([*rgb(color), 1]),
                          shininess=".48" if metal else ".08", specular=".38" if metal else ".08",
                          emission=".58" if name in ("signal", "lamp") else "0", **attrs)
        ET.SubElement(self.asset, "texture", type="2d", name="plaque_tex", file=slug+"_sign.png")
        ET.SubElement(self.asset, "material", name="plaque_ink", texture="plaque_tex",
                      rgba="1 1 1 1", specular=".05", emission=".14")
        ET.SubElement(self.asset, "mesh", name="plaque_face",
                      vertex="-2 0 -.5  2 0 -.5  2 0 .5  -2 0 .5  0 .02 0",
                      texcoord="0 0  1 0  1 1  0 1  .5 .5",
                      face="0 1 2  0 2 3  0 4 1  1 4 2  2 4 3  3 4 0")
        self.world = ET.SubElement(self.root, "worldbody")
        ET.SubElement(self.world, "light", directional="true", pos="-8 -12 20", dir=".35 .5 -1",
                      diffuse=".64 .60 .52", specular=".25 .24 .21", castshadow="true")
        self.part = self.world
        self.mesh_id = 0
        self.geom("plane", (0,0,0), (self.rx, self.ry, 1), "ground", solid=True, name="floor")

    def group(self, name, x, y, yaw=0):
        """Local coordinates for a landmark or building."""
        self.part = ET.SubElement(self.world, "body", name=name, pos=fmt((x,y,0)),
                                  quat=fmt((cos(yaw/2),0,0,sin(yaw/2))))

    def geom(self, shape, pos, size, mat, *, solid=False, name=None, **attrs):
        if not solid:
            attrs.update(contype="0", conaffinity="0", group="2")
        if name:
            attrs["name"] = name
        if size:
            attrs["size"] = fmt(size)
        return ET.SubElement(self.part, "geom", type=shape, pos=fmt(pos), material=mat, **attrs)

    def box(self, x, y, z, w, d, h, mat, solid=False, yaw=0, **attrs):
        self.geom("box", (x,y,z), (w/2,d/2,h/2), mat, solid=solid,
                  quat=fmt((cos(yaw/2),0,0,sin(yaw/2))), **attrs)

    def oval(self, x,y,z, rx,ry,rz, mat, solid=False, yaw=0):
        self.geom("ellipsoid", (x,y,z), (rx,ry,rz), mat, solid=solid,
                  quat=fmt((cos(yaw/2),0,0,sin(yaw/2))))

    def drum(self, x,y,z,r,h,mat,solid=False):
        self.geom("cylinder", (x,y,z), (r,h/2), mat, solid=solid)

    def bar(self, a, b, r, mat, solid=False):
        self.geom("capsule", (0,0,0), (r,), mat, solid=solid, fromto=fmt((*a,*b)))

    def mesh(self, vertices, faces, mat, *, pos=(0,0,0), solid=False, smooth=False):
        name = f"form_{self.mesh_id}"
        self.mesh_id += 1
        ET.SubElement(self.asset, "mesh", name=name, vertex=fmt(n for p in vertices for n in p),
                      face=" ".join(str(n) for f in faces for n in f),
                      smoothnormal="true" if smooth else "false")
        self.geom("mesh", pos, None, mat, solid=solid, mesh=name)

    def loft(self, rings, mat, **attrs):
        """Skin a sequence of equally sized cross sections, closed at both ends."""
        count = len(rings[0])
        faces = []
        for i in range(len(rings)-1):
            for j in range(count):
                a, b = i*count+j, i*count+(j+1)%count
                faces += [(a,b,b+count), (a,b+count,a+count)]
        end = (len(rings)-1)*count
        for j in range(1,count-1):
            faces += [(0,j+1,j), (end,end+j,end+j+1)]
        self.mesh([p for ring in rings for p in ring], faces, mat, **attrs)

    def vessel(self, x, y, levels, mat, sides=12, angle=0, solid=False):
        # Each level is (z, x radius, y radius, horizontal offset).
        angles = [angle + tau*j/sides for j in range(sides)]
        rings = [[(dx+rx*cos(a),ry*sin(a),z) for a in angles] for z,rx,ry,dx in levels]
        self.loft(rings, mat, pos=(x,y,0), solid=solid)

    def tube(self, points, radii, mat, sides=8):
        rings = []
        for i, (p,r) in enumerate(zip(points,radii)):
            a,b = points[max(0,i-1)], points[min(len(points)-1,i+1)]
            tangent = norm(tuple(v-u for u,v in zip(a,b)))
            # Transport the previous section axis across bends to avoid twisting.
            ref = axis if i else ((0,0,1) if abs(tangent[2]) < .9 else (0,1,0))
            side = norm(cross(ref, tangent))
            axis = cross(tangent, side)
            rings.append([tuple(p[k]+r*(axis[k]*cos(tau*j/sides)-side[k]*sin(tau*j/sides))
                                for k in range(3)) for j in range(sides)])
        self.loft(rings, mat, smooth=True)

    def plaque(self, x, y, z):
        """Four-metre identification panel facing local -Y."""
        self.box(x,y,z,4.14,.13,1.13,"iron")
        self.geom("mesh", (x,y-.075,z), None, "plaque_ink", mesh="plaque_face")

    def camera(self, name, eye, target, fovy):
        back = norm(tuple(v-u for u,v in zip(target, eye)))
        right = norm(cross((0,0,1), back))
        ET.SubElement(self.world, "camera", name=name, pos=fmt(eye), fovy=str(fovy),
                      xyaxes=fmt((*right, *cross(back,right))))

    def finish(self, route, eye, target, *, overview=None, plan_height=None):
        self.part = self.world
        for i, (x,y) in enumerate(route):
            ET.SubElement(self.world, "site", name="spawn" if i==0 else f"waypoint_{i:02}",
                          pos=fmt((x,y,0)), size=".05", group="4", rgba="0 0 0 0")
        self.camera("field", eye, target, 62)
        overview = overview or ((self.rx*.85,-self.ry*1.85,self.rx*1.8), (0,1,0), 49)
        self.camera("overview", *overview)
        if plan_height is None:
            self.camera("plan", (0,-.001,2.8*max(self.rx,self.ry)), (0,0,0), 44)
        else:
            # Look down from inside the hull so the roof never blocks the deck plan.
            ET.SubElement(self.world, "camera", name="plan", pos=fmt((0, 0, plan_height)),
                          xyaxes="1 0 0 0 1 0", projection="orthographic",
                          fovy=str(2.16 * max(self.rx, self.ry)))
        ET.indent(self.root)
        return ET.tostring(self.root, encoding="unicode")+"\n"

    def boundary(self, mat, h=1.25):
        self.part = self.world
        for s in (-1,1):
            self.box(0,s*self.ry,h/2,2*self.rx+.3,.35,h,mat,True)
            self.box(s*self.rx,0,h/2,.35,2*self.ry,h,mat,True)

    def hills(self, mats, height, *, spiky=False):
        """A continuous triangulated belt outside the boundary, with a second distant ridge."""
        self.part = self.world
        n = 68
        angles = [tau*i/n for i in range(n)]
        wave = [1+.3*cos(5*a)+.17*sin(9*a)+self.rng.uniform(-.22,.22) for a in angles]
        for belt, (inner,crest,outer) in enumerate(((1.05,1.42,1.85),(1.84,2.55,3.15))):
            rings = []
            for j, radius in enumerate((inner,(inner+crest)/2,crest,outer)):
                ring = []
                for i,a in enumerate(angles):
                    # Rounded rectangle follows the field edges without entering the playable area.
                    edge = min(self.rx/max(.001,abs(cos(a))),self.ry/max(.001,abs(sin(a))))
                    rad = edge*radius
                    z = (-.35, .32*height, height, -.5)[j]
                    if j in (1,2):
                        z *= wave[(i+belt*5)%n]*(1+belt*.8)
                        if spiky and j==2 and i%3==0:
                            z *= 1.55
                    ring.append((rad*cos(a),rad*sin(a),z))
                rings.append(ring)
            # Per-strip meshes with a buried base give both sides a finite volume.
            for j,mat in enumerate(mats):
                lower,upper = rings[j:j+2]
                verts = lower + upper + [(x,y,-4) for x,y,_ in lower+upper]
                faces = []
                for i in range(n):
                    k = (i+1)%n
                    for a,b,c,d in ((i,i+n,k+n,k), (k,k+2*n,i+2*n,i),
                                    (i+n,i+3*n,k+3*n,k+n), (k+2*n,k+3*n,i+3*n,i+2*n)):
                        faces.extend(((a,b,c),(a,c,d)))
                self.mesh(verts,faces,mat)
