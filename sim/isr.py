"""ISR layer for the Ops Compound: simulated detections and the commander's common operating picture (COP).

DetectionModel  a sensor (drone camera or robot head camera) detects a target when it is inside the camera frustum,
                within range, and has an unobstructed line of sight (MuJoCo ray test against the world, ignoring
                the sensor's own body). Each report carries a position with range-dependent noise, a confidence,
                and a miss probability; thermal sensors see through smoke-free darkness and get higher confidence on
                people. Targets inside ISR-denied zones (the underpass) are never seen from the air.
COP             fuses reports from all sensors into tracks (nearest-neighbour association), ages them, and keeps
                friendly positions, drone battery and the semantic map. It renders to a top-down image for the
                commander (and for footage), and serialises to a dict for a learned or LLM commander.

Training uses these detection lists directly (fast, no rendering); evaluation can swap in an image detector on the
rendered camera feeds to measure the sim-to-real perception gap.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np


@dataclass
class Target:
  id: str
  team: str
  body: str | None = None        # MuJoCo body to track, or None with a fixed pos
  pos: np.ndarray | None = None
  kind: str = "infantry"


@dataclass
class Report:
  sensor: str
  target: str
  pos: np.ndarray
  conf: float
  t: float
  team: str


class DetectionModel:
  def __init__(self, model: mujoco.MjModel, camera: str, owner_body: str, max_range: float = 60.0,
               thermal: bool = True, noise_per_m: float = 0.01, p_miss: float = 0.05, denied_zones=(), seed: int = 0, pose_fn=None):
    self.m = model; self.cam = model.camera(camera).id; self.camera = camera
    self.owner = model.body(owner_body).id
    self.max_range = max_range; self.thermal = thermal; self.noise_per_m = noise_per_m; self.p_miss = p_miss
    self.denied = list(denied_zones); self.rng = np.random.default_rng(seed)
    fovy = math.radians(model.cam_fovy[self.cam]); self.tan_y = math.tan(fovy / 2); self.tan_x = self.tan_y * 16 / 9
    self._geomid = np.zeros(1, np.int32)
    self.pose_fn = pose_fn     # optional d -> (pos, R) for a stabilised gimbal instead of the body-fixed camera

  def _in_denied(self, p) -> bool:
    for z in self.denied:
      x0, y0, x1, y1 = z["box"]
      if x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z["z"][0] <= p[2] <= z["z"][1] and z.get("isr_denied"):
        return True
    return False

  def sense(self, d: mujoco.MjData, targets: list[Target], t: float) -> list[Report]:
    cp, R = self.pose_fn(d) if self.pose_fn else (d.cam_xpos[self.cam], d.cam_xmat[self.cam].reshape(3, 3))
    out = []
    for tg in targets:
      p = d.xpos[self.m.body(tg.body).id] + np.array([0, 0, 0.9]) if tg.body else tg.pos
      rel = R.T @ (p - cp)                       # camera frame: looks along -z
      depth = -rel[2]
      if depth <= 0.5 or depth > self.max_range:
        continue
      if abs(rel[0]) > depth * self.tan_x or abs(rel[1]) > depth * self.tan_y:
        continue
      if self._in_denied(p):
        continue
      dvec = p - cp; dist = float(np.linalg.norm(dvec))
      hit = mujoco.mj_ray(self.m, d, cp, dvec / dist, None, 1, self.owner, self._geomid)
      if 0 <= hit < dist - 0.6:                  # something closer than the target blocks the view
        hb = self.m.geom_bodyid[self._geomid[0]]
        if tg.body is None or hb != self.m.body(tg.body).id:
          continue
      if self.rng.random() < self.p_miss * (1 + dist / self.max_range):
        continue
      conf = float(np.clip((0.95 if self.thermal else 0.8) * (1 - 0.6 * dist / self.max_range), 0.05, 0.99))
      noisy = p + self.rng.normal(0, self.noise_per_m * dist, 3) * np.array([1, 1, 0.3])
      out.append(Report(self.camera, tg.id, noisy, conf, t, tg.team))
    return out


@dataclass
class Track:
  id: int
  pos: np.ndarray
  conf: float
  last_t: float
  team: str
  n: int = 1


class COP:
  """Common operating picture: fused enemy tracks, friendly states, drone states, semantic map."""

  def __init__(self, semantic_path: str | Path, gate: float = 3.0, half_life_s: float = 30.0):
    self.sem = json.loads(Path(semantic_path).read_text())
    self.tracks: list[Track] = []; self._next = 0; self.gate = gate; self.half_life = half_life_s
    self.friendlies: dict[str, dict] = {}; self.drones: dict[str, dict] = {}; self.t = 0.0

  def update(self, reports: list[Report], t: float):
    self.t = t
    for r in reports:
      best = min(self.tracks, key=lambda k: np.linalg.norm(k.pos[:2] - r.pos[:2]), default=None)
      if best is not None and np.linalg.norm(best.pos[:2] - r.pos[:2]) < self.gate:
        w = r.conf / (best.conf + r.conf)
        best.pos = (1 - w) * best.pos + w * r.pos; best.conf = min(0.99, 1 - (1 - best.conf) * (1 - r.conf))
        best.last_t = t; best.n += 1
      else:
        self.tracks.append(Track(self._next, r.pos.copy(), r.conf, t, r.team)); self._next += 1

  def age_conf(self, k: Track) -> float:
    return k.conf * 0.5 ** ((self.t - k.last_t) / self.half_life)

  def to_dict(self) -> dict:
    return {"t": round(self.t, 2),
            "tracks": [{"id": k.id, "pos": k.pos.round(2).tolist(), "conf": round(self.age_conf(k), 3),
                        "age_s": round(self.t - k.last_t, 1), "team": k.team} for k in self.tracks],
            "friendlies": self.friendlies, "drones": self.drones}

  def render(self, size: int = 540, extent=(-62, -40, 50, 40)):
    """Top-down COP image (PIL): buildings, regions, pads, objectives, tracks (fading with age), drones + FOV."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = extent
    W = size; H = int(size * (y1 - y0) / (x1 - x0))
    im = Image.new("RGB", (W, H), (24, 28, 26)); dr = ImageDraw.Draw(im)
    S = lambda x, y: (int((x - x0) / (x1 - x0) * W), int((y1 - y) / (y1 - y0) * H))
    for r in self.sem["regions"]:
      a, b = S(r["box"][0], r["box"][3]), S(r["box"][2], r["box"][1]); dr.rectangle([a, b], outline=(52, 60, 56))
    for z in self.sem["denied_zones"]:
      a, b = S(z["box"][0], z["box"][3]), S(z["box"][2], z["box"][1]); dr.rectangle([a, b], fill=(60, 30, 30))
    for bd in self.sem["buildings"]:
      fx0, fy0, fx1, fy1 = bd["footprint"]
      dr.rectangle([S(fx0, fy1), S(fx1, fy0)], fill=(70, 78, 74), outline=(150, 160, 150))
      dr.text((S(fx0, fy1)[0] + 3, S(fx0, fy1)[1] + 2), f"{bd['id']} x{bd['floors']}", fill=(220, 230, 220))
    for pd in self.sem["pads"]:
      c = S(*pd["pos"][:2]); dr.rectangle([c[0] - 3, c[1] - 3, c[0] + 3, c[1] + 3], outline=(255, 150, 40))
    for o in self.sem["objectives"]:
      c = S(*o["pos"][:2]); dr.polygon([(c[0], c[1] - 6), (c[0] + 6, c[1]), (c[0], c[1] + 6), (c[0] - 6, c[1])],
                                      outline=(250, 220, 40)); dr.text((c[0] + 7, c[1] - 6), o["id"][4:], fill=(250, 220, 40))
    for k in self.tracks:
      a = self.age_conf(k); col = (int(60 + 195 * a), int(40 + 20 * a), int(40 + 20 * a)); c = S(*k.pos[:2])
      dr.ellipse([c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5], fill=col)
      dr.text((c[0] + 6, c[1] - 4), f"{self.t - k.last_t:.0f}s", fill=col)
    for f in self.friendlies.values():
      c = S(*f["pos"][:2]); dr.rectangle([c[0] - 4, c[1] - 4, c[0] + 4, c[1] + 4], fill=(70, 140, 255))
    for name, dn in self.drones.items():
      c = S(*dn["pos"][:2])
      if "fov" in dn:
        dr.polygon([S(*p) for p in dn["fov"]], outline=(90, 200, 255))
      dr.ellipse([c[0] - 4, c[1] - 4, c[0] + 4, c[1] + 4], fill=(90, 200, 255))
      dr.text((c[0] + 6, c[1] + 2), f"{name} {dn['alt']:.0f}m {dn['batt']:.0f}%", fill=(90, 200, 255))
    dr.text((6, 4), f"COMMON OPERATING PICTURE  t={self.t:5.1f}s  tracks={len(self.tracks)}", fill=(230, 230, 230))
    return im


def camera_ground_footprint(d: mujoco.MjData, m: mujoco.MjModel, camera: str, aspect: float = 16 / 9, z: float = 0.0,
                            pose=None, max_range: float = 80.0):
  """Corners of a camera's view on the ground plane (for drawing drone coverage), clipped at max_range."""
  cid = m.camera(camera).id
  cp, R = pose if pose is not None else (d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3))
  ty = math.tan(math.radians(m.cam_fovy[cid]) / 2); tx = ty * aspect
  pts = []
  for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
    ray = R @ np.array([sx * tx, sy * ty, -1.0])
    if ray[2] >= -1e-3:
      ray[2] = -1e-3
    s = (z - cp[2]) / ray[2]; s = min(s, max_range / np.linalg.norm(ray))
    pts.append((cp + s * ray)[:2])
  return pts
