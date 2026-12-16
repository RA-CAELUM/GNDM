"""Build Skylight Court, an invented three-storey multiplayer hall."""
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
import xml.etree.ElementTree as ET

SCENE = Path(__file__).with_name("scenes") / "skylight.xml"
RISE = 5.4
COLORS = {
    "stone": "b9b6b1", "chalk": "eeeae1", "steel": "344455", "ink": "202834",
    "cedar": "ba7950", "linen": "e1c599", "jade": "318e87", "clay": "c35539",
    "moss": "44652f", "fern": "7b973e", "leaf": "284832", "blue": "416c99",
    "light": "fff4cc", "glass": "95c7ce", "sky": "abd7ed", "rug": "546170",
}


def fmt(values):
    return " ".join(f"{v:.7g}" for v in values)


def build():
    root = ET.Element("mujoco", model="Skylight Court")
    sub = ET.SubElement
    sub(root, "compiler", angle="radian")
    sub(root, "option", timestep=".002")
    sub(root, "statistic", center="0 0 6", extent="122")
    visual = sub(root, "visual")
    sub(visual, "global", offwidth="1600", offheight="900")
    sub(visual, "headlight", ambient=".45 .45 .45", diffuse=".38 .38 .38")
    sub(visual, "map", znear=".0007", zfar="5")
    asset = sub(root, "asset")
    sub(asset, "texture", type="skybox", builtin="gradient", width="512", height="512",
        rgb1=".32 .58 .84", rgb2=".93 .96 1")
    for name, color in COLORS.items():
        rgb = [c / 255 for c in bytes.fromhex(color)]
        sub(asset, "material", name=name, rgba=fmt([*rgb, .27 if name == "glass" else 1]),
            emission=".55" if name in ("light", "sky") else ".06")
    world = sub(root, "worldbody")
    sub(world, "light", type="directional", pos="0 0 24", dir=".25 .36 -1",
        diffuse=".36 .34 .31", castshadow="false")

    # Each wing uses tangential x and outward y. Keep furniture and trim out of contacts.
    def box(x, y, z, w, d, h, mat, solid=False, tilt=0, yaw=0, name=None, shape="box"):
        a = wing * pi / 2
        loc = (x*cos(a)-y*sin(a), x*sin(a)+y*cos(a), z)
        c, s = cos((a+yaw)/2), sin((a+yaw)/2)
        t, u = cos(tilt/2), sin(tilt/2)
        attrs = {} if name is None else {"name": name}
        if not solid:
            attrs.update(contype="0", conaffinity="0", group="2")
        sub(world, "geom", type=shape, pos=fmt(loc), size=fmt((w/2, d/2, h/2)),
            quat=fmt((c*t, -s*u, c*u, s*t)), material=mat, **attrs)

    wing = 0
    box(0, 0, -.2, 108, 108, .4, "stone", True, name="court")
    # A planted square and slender piers give the atrium a visible ground datum.
    box(0, 0, .37, 13, 13, .74, "cedar", True)
    box(0, 0, .76, 13.3, 13.3, .12, "linen")
    box(0, 0, .88, 11, 11, .25, "moss")
    for wing in range(4):
        accent = ("jade", "clay", "blue", "cedar")[wing]
        box(21, 21, 5.2, .72, .72, 10.4, "chalk", True)
        for j in range(11):
            x = j-5
            box(x, 4.85, 1.16, .96, 1.3, .6+.27*sin(j), "fern" if j % 2 else "leaf")
        box(3, 3, 2.7, .45, .45, 4, "cedar")
        for j in range(8):
            a = j*pi/4
            box(3+1.1*cos(a), 3+1.1*sin(a), 4.5+.55*sin(3*a), 2.4, 1.8, 1.7,
                ("moss", "leaf", "fern")[j%3], tilt=.22*sin(a), yaw=a, shape="ellipsoid")
        box(0, 54, 8, 108, .35, 16, "chalk", True)
        # Green wall panels in the corner lounges, with alternating planted bands.
        for x in (-45, 45):
            box(x, 53.5, 8, 14, .5, 15.9, "leaf")
            for j in range(24):
                box(x + .45*sin(j), 53.1, .45+j*.65, 11+2*cos(j), .4, .48,
                    ("fern", "moss", "leaf")[j % 3])
        for level in range(3):
            z = level * RISE
            if level:
                # A millimetre of overlap keeps vertical rays on shared slab edges supported.
                box(-16, 38, z-.2, 76.002, 32.002, .4, "stone", True)
                box(0, 22, z-.26, 44, .22, .42, "chalk")
                box(0, 21.85, z-.36, 44, .08, .055, "light")
            for side in (-1, 1):
                if level:
                    # The positive end owns the shared six-metre corner.
                    box(18.5 if side > 0 else -15.5, 19, z-.18,
                        7 if side > 0 else 1, 6, .36, "stone", True)
                if level:
                    box(side*15.5, 15.96, z+.54, 1, .12, 1.08, "steel", True)
            if level:
                box(0, 22, z+.55, 30, .14, 1.1, "glass", True)
                box(0, 22, z+1.12, 30, .18, .09, "chalk")
                for x in range(-15, 16, 3):
                    box(x, 22, z+.55, .08, .18, 1.1, "steel")
            if level == 2:
                box(-15, 19, z+.55, .15, 6, 1.1, "steel", True)
            if level:
                box(0, 22.4, z+.28, 26, .67, .56, "steel", True)
                for j in range(26):
                    box(j-12.5, 22.4, z+.67, .98, .56, .48+.24*sin(j),
                        ("leaf", "moss", "fern")[j % 3])
            if level < 2:
                # Centre the top surface on the two landings, including the pitch offset.
                slope = atan2(RISE, 30)
                length = hypot(30, RISE)
                box(.14*sin(slope), 19, z+RISE/2-.14*cos(slope), length, 6, .28,
                    "cedar", True, -slope, name=f"incline_{wing}_{level}")
                for y in (16.08, 21.92):
                    box(0, y, z+RISE/2+.55, length, .13, 1.1, "steel", True, -slope)
                    box(0, y, z+RISE/2+1.11, length, .17, .065, "light", tilt=-slope)
            for x in (-37, 37):
                box(x, 30, z+2.5, .65, .65, 5, "chalk", True)
            # Each room has two broad front openings and a shared opening to its neighbour.
            for j in range(7):
                x = -36 + 12*j
                for y in (40.9, 51.1):
                    box(x, y, z+2.5, .24, 5.8, 5, "chalk", True)
                box(x, 46, z+4.3, .24, 4.4, 1.4, "chalk", True)
            for j in range(6):
                x = -30 + 12*j
                box(x, 38, z+1.75, 4.8, .26, 3.5, "steel", True)
                box(x, 37.84, z+1.8, 4.3, .07, 2.9, accent)
                box(x, 38, z+4.25, 12, .29, 1.5, "chalk", True)
                for k in range(level+1):
                    box(x-1.55+.48*k, 37.78, z+2.64, .23, .06, .62, "light")
                box(x, 37.8, z+3.6, 11.98, .1, .14, accent)
                box(x, 46, z+4.92, 8, .25, .09, "light")
                box(x, 46, z+.012, 8, 9, .02, "rug")
                box(x, 53.75, z+2.3, 7, .18, 2.5, accent)
                box(x, 53.62, z+2.3, 6.5, .08, 2.1, "ink")
                for dx in (-4.5, 4.5):
                    box(x+dx, 53.38, z+1.8, 1.2, .71, 3.6, "cedar")
                    for h in (1.1, 2.2, 3.3):
                        box(x+dx, 52.96, z+h, 1.31, .18, .12, "linen")
                style = (j + level + wing) % 3
                for y in ((42, 50) if style != 1 else (50,)):
                    box(x, y, z+.41, 4, 1.25, .78, "cedar", True)
                    box(x, y, z+.82, 4.2, 1.4, .085, "linen")
                    for sign in (-1, 1):
                        if style == 0:
                            box(x+sign, y, z+1.18, 1.18, .13, .66, "ink")
                        else:
                            box(x+sign, y-1.2, z+.27, 1.8, .8, .5, accent)
                            box(x+sign, y-1.55, z+.75, 1.8, .14, .62, "steel")
            for x in range(-34, 35, 4):
                box(x, 30, z+4.79, .19, 15.8, .23, "cedar")
            for x in range(-30, 31, 12):
                box(x, 30, z+4.94, 9, .28, .08, "light")
                box(x, 29, z+.012, 11.88, 1, .02, accent)
        # White ribs and diagonal skylight frames leave the central volume open to daylight.
        box(-16, 38, 16, 76, 32, .4, "chalk", True)
        for x in range(-20, 21, 8):
            box(x, 11, 16.25, .34, 22, .56, "chalk")
            box(x, 11, 15.95, .1, 21, .04, "light")
        for x in range(-16, 17, 8):
            box(x, 11, 16.22, .25, hypot(8, 22), .44, "chalk", yaw=atan2(8, 22))
    box(0, 0, 16.65, 44, 44, .2, "glass", True)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    SCENE.write_text(build())
