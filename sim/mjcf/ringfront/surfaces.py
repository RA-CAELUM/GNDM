"""Generate seamless ground materials, using periodic noise in texture space."""
import numpy as np
from PIL import Image


def make_surface(kind, seed, output):
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[:512,:512] / 512
    def noise(frequency):
        grid = rng.uniform(-1,1,(frequency,frequency))
        ix,iy = (x*frequency).astype(int), (y*frequency).astype(int)
        fx,fy = x*frequency-ix, y*frequency-iy
        fx,fy = fx*fx*(3-2*fx), fy*fy*(3-2*fy)
        return sum(grid[(iy+j)%frequency,(ix+i)%frequency] *
                   (fx if i else 1-fx)*(fy if j else 1-fy)
                   for i in (0,1) for j in (0,1))

    broad,grain,grit = noise(4),noise(19),rng.normal(0,1,x.shape)
    value = 211 + 15*broad + 8*grain + 3*grit
    if kind == "loam":
        value += 15*noise(47) + 8*grit + 15*(grain>.53)
    elif kind == "slab":
        value -= 41*((x<.007)|(y<.007)) + 17*((x>.985)|(y>.985))
        value += 11*(grain*broad>.28)
    elif kind == "sand":
        value += 10*np.cos(2*np.pi*(y*18 + 1.6*broad + .35*np.sin(2*np.pi*x)))
    elif kind == "frost":
        value += 17*np.cos(2*np.pi*(y*5+x*2+.7*broad)) + 13*noise(9)
    elif kind == "tile":
        u,v = (x+y)%1, (x-y)%1
        seam = (u<.014)|(v<.014)
        value -= 64*seam + 15*((u>.965)|(v>.965))
        value += 5*np.cos(2*np.pi*u*24)
    elif kind == "vein":
        wave = np.abs(np.sin(np.pi*(3*x+2*y+1.7*broad+.24*grain)))
        value -= 53*np.exp(-wave*11) + 6*noise(34)
    Image.fromarray(value.clip(0,255).astype("uint8")).convert("RGB").save(output)


def make_plaque(title, function, accent, output):
    from PIL import ImageDraw, ImageFont

    image = Image.new("RGB", (768, 192), "#1d2a31")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 13, 192), fill=accent)
    draw.line((42, 67, 731, 67), fill="#52636a", width=3)
    draw.text((40, 19), function, font=ImageFont.load_default(size=28), fill=accent)
    draw.text((37, 77), title.upper(), font=ImageFont.load_default(size=60), fill="#fcf6e5")
    for i in range(13):
        draw.rectangle((42+i*12, 164, 49+i*12, 172), fill=accent if i<9 else "#52636a")
    image.save(output)


def make_viewport(seed, output):
    """Procedural star field with a lit planetary limb across the forward windows."""
    rng = np.random.default_rng(seed)
    height, width = 512, 1536
    yy, xx = np.mgrid[:height, :width]
    clouds = np.zeros((height, width))
    for scale, weight in ((6,.55),(15,.27),(32,.13),(79,.05)):
        coarse = Image.fromarray(rng.normal(0, 1, (scale, 3*scale)).astype("float32"))
        clouds += weight*np.asarray(coarse.resize((width,height), Image.Resampling.BICUBIC))
    band = np.exp(-((yy-170-90*np.sin(xx/510))/115)**2)
    background = np.array([9,14,31]) + (band*(clouds+.95)).clip(0)[...,None]*[15,12,28]
    for _ in range(1900):
        x, y = rng.integers(width), rng.integers(height)
        background[y,x] += rng.uniform(42,160)*np.array([.88,.94,1])
    cx = width*rng.uniform(.57,.89)
    radius = 1040
    dx, dy = xx-cx, yy-(height+radius*.78)
    dist = np.hypot(dx,dy)
    depth = np.sqrt(np.maximum(0,1-(dist/radius)**2))
    sunlight = np.maximum(0,-.49*dx/radius-.66*dy/radius+.41*depth)
    belts = np.sin(dy*.052 + .000007*dx**2 + 3*clouds)
    surface = (np.array([37,87,136]) + belts[...,None]*[9,13,15] +
               clouds[...,None]*[22,27,24])*sunlight[...,None]
    result = np.where((dist<=radius)[...,None],surface,background)
    result += np.exp(-abs(dist-radius)/4.4)[...,None]*[73,144,192]
    Image.fromarray(result.clip(0,255).astype("uint8")).save(output)


def make_passage_labels(output):
    """An enamel wayfinding plate for each enclosed Autumn passage."""
    from PIL import ImageDraw, ImageFont

    image = Image.new("RGB", (768, 256), "#26343c")
    draw = ImageDraw.Draw(image)
    for row, (code, title, line, accent) in enumerate((
        ("P4", "COOLANT RETURN", "PORT    /    THERMAL SERVICES", "#ff986d"),
        ("A2", "CREW TRANSIT", "AFT    /    ENGINEERING", "#82dbce"),
    )):
        y = 128*row
        draw.rectangle((5,y+5,762,y+122), outline="#93a1a5", width=3)
        draw.rectangle((12,y+13,116,y+115), fill=accent)
        draw.text((24,y+34), code, font=ImageFont.load_default(size=48), fill="#253039")
        draw.text((141,y+12), line, font=ImageFont.load_default(size=23), fill=accent)
        draw.text((137,y+44), title, font=ImageFont.load_default(size=47), fill="#fff5dc")
    image.save(output)
