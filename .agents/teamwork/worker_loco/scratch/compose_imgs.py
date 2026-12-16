"""Compose labeled side-by-side comparison PNG from eval_combat_locomotion stance renders."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
src = Path(sys.argv[1]); out = Path(sys.argv[2]); title = sys.argv[3] if len(sys.argv) > 3 else ""
meta = {}
if len(sys.argv) > 4:
    import json
    meta = json.loads(Path(sys.argv[4]).read_text()).get("stance", {})
def lab(name):
    if name.startswith("stand"): return f"STAND  pelvis {meta.get('stand_pelvis_m', 0):.2f} m"
    if name.startswith("crouch_run"): r = meta.get("crouch_run", {}); return f"CROUCH-RUN {r.get('fwd_mps', 0):.2f} m/s  pelvis {r.get('pelvis_m', 0):.2f} m"
    if name.startswith("crouch"): r = meta.get("crouch_static", {}); return f"CROUCH  pelvis {r.get('pelvis_m', 0):.2f} m  knee contact {100*r.get('right_knee_contact_frac', 0):.0f}%  torso {r.get('torso_pitch_deg', 0):.0f} deg"
    if name.startswith("kneel"): r = meta.get("kneel_static", {}); return f"KNEEL  pelvis {r.get('pelvis_m', 0):.2f} m  R-knee contact {100*r.get('right_knee_contact_frac', 0):.0f}%  torso {r.get('torso_pitch_deg', 0):.0f} deg"
    return name
rows = [["stand_side.png", "crouch_side.png", "kneel_side.png", "crouch_run_side.png"], ["crouch_front.png", "kneel_front.png"]]
font = ImageFont.load_default()
imgs = []
for row in rows:
    ims = [Image.open(src / f).convert("RGB") for f in row if (src / f).exists()]
    names = [f for f in row if (src / f).exists()]
    W = sum(i.width for i in ims); H = ims[0].height
    o = Image.new("RGB", (W, H + 24), (20, 20, 20)); x = 0
    d = ImageDraw.Draw(o)
    for i, n in zip(ims, names):
        o.paste(i, (x, 24)); d.text((x + 6, 6), lab(n), fill=(255, 255, 255), font=font); x += i.width
    imgs.append(o)
W = max(i.width for i in imgs); H = sum(i.height for i in imgs) + 28
o = Image.new("RGB", (W, H), (20, 20, 20)); d = ImageDraw.Draw(o); d.text((8, 8), title, fill=(255, 220, 120), font=font)
y = 28
for i in imgs: o.paste(i, (0, y)); y += i.height
out.parent.mkdir(parents=True, exist_ok=True); o.save(out); print(out)
