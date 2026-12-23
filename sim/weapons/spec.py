"""Weapon registry: every `sim/assets/<id>/` folder with a `specs.yaml` and an OBJ `manifest.json` is a weapon.

All weapons share one frame convention (specs `coordinate_frame`): origin at the main (pistol) grip, +x toward the
muzzle, +y left, +z up, metres. Landmarks (main_grip, support_grip, buttstock, muzzle, top_rail) are in that frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"
PROFILES_YAML = Path(__file__).with_name("profiles.yaml")

GRASP_STYLES = ("rifle_two_hand", "pistol_two_hand", "pistol_foregrip", "shoulder_launcher")
REQUIRED_LANDMARKS = ("main_grip", "support_grip", "muzzle", "top_rail")


@dataclass(frozen=True)
class WeaponSpec:
    id: str
    name: str
    category: str
    slot: str
    grasp_style: str
    asset_dir: Path
    mass_kg: float
    landmarks: dict[str, tuple[float, float, float] | None]
    ballistics: dict[str, Any]
    recoil: dict[str, Any]
    fire_control_mount: dict[str, Any]
    behaviour: dict[str, Any] = field(default_factory=dict)  # category profile + per-weapon overrides

    @property
    def fire_modes(self) -> list[str]:
        return list(self.ballistics.get("fire_modes") or [])

    @property
    def rate_of_fire_rpm(self) -> float:
        return float(self.ballistics.get("rate_of_fire_rpm") or 600.0)

    @property
    def magazine_capacity(self) -> int:
        return int(self.ballistics.get("magazine_capacity") or 1)

    @property
    def muzzle_velocity_mps(self) -> float:
        return float(self.ballistics.get("muzzle_velocity_mps") or 300.0)

    @property
    def recoil_impulse_ns(self) -> float:
        return float(self.recoil.get("recoil_impulse_ns") or 0.0)

    @property
    def is_long_gun(self) -> bool:
        return self.grasp_style in ("rifle_two_hand", "shoulder_launcher")


@lru_cache(maxsize=1)
def _profiles() -> dict[str, Any]:
    return yaml.safe_load(PROFILES_YAML.read_text(encoding="utf-8")) or {}


def behaviour_for(wid: str, category: str, specs: dict[str, Any] | None = None) -> dict[str, Any]:
    prof = _profiles()
    out = dict(prof.get("categories", {}).get(category, {}))
    out.update(prof.get("weapons", {}).get(wid, {}) or {})
    if specs:
        out.update(specs.get("behaviour", {}) or {})
    return out


def list_weapons() -> list[str]:
    return sorted(p.name for p in ASSETS_DIR.iterdir()
                  if p.is_dir() and (p / "specs.yaml").exists() and (p / "manifest.json").exists())


@lru_cache(maxsize=None)
def load_weapon(wid: str) -> WeaponSpec:
    wdir = ASSETS_DIR / wid
    spec_path, man_path = wdir / "specs.yaml", wdir / "manifest.json"
    if not spec_path.exists() or not man_path.exists():
        raise FileNotFoundError(f"weapon '{wid}': need {spec_path} and {man_path} (known: {', '.join(list_weapons())})")
    s = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    man = json.loads(man_path.read_text(encoding="utf-8"))
    lm_src = {**(man.get("landmarks") or {}), **{k: v for k, v in (s.get("landmarks") or {}).items() if v is not None}}
    landmarks = {k: (tuple(float(x) for x in v) if v is not None else None) for k, v in lm_src.items()}
    cat = str(s.get("category", "assault_rifle"))
    return WeaponSpec(
        id=str(s.get("id", wid)), name=str(s.get("name", wid)), category=cat, slot=str(s.get("slot", "primary")),
        grasp_style=str(s.get("grasp_style", "rifle_two_hand")), asset_dir=wdir,
        mass_kg=float((s.get("physics") or {}).get("mass_kg") or 1.5), landmarks=landmarks,
        ballistics=dict(s.get("ballistics") or {}), recoil=dict(s.get("recoil") or {}),
        fire_control_mount=dict(s.get("fire_control_mount") or {}), behaviour=behaviour_for(wid, cat, s),
    )


def validate(w: WeaponSpec) -> list[str]:
    """Problems that stop a weapon from running in the course (empty list = usable)."""
    errs = []
    if w.grasp_style not in GRASP_STYLES:
        errs.append(f"grasp_style '{w.grasp_style}' not in {GRASP_STYLES}")
    for k in REQUIRED_LANDMARKS:
        if w.landmarks.get(k) is None:
            errs.append(f"missing landmark '{k}'")
    if w.is_long_gun and w.landmarks.get("buttstock") is None:
        errs.append("long gun without a 'buttstock' landmark")
    if not (0.1 <= w.mass_kg <= 6.0):
        errs.append(f"mass {w.mass_kg} kg outside 0.1..6.0")
    if not w.behaviour:
        errs.append(f"no behaviour profile for category '{w.category}' (sim/weapons/profiles.yaml)")
    if w.behaviour.get("projectile") not in ("bullet", "pellets", "rocket", "grenade"):
        errs.append(f"unknown projectile '{w.behaviour.get('projectile')}'")
    return errs
