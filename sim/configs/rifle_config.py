"""Loader and schema defaults for `sim/configs/rifle_config.yaml`."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RIFLE_CONFIG_YAML = REPO_ROOT / "sim" / "configs" / "rifle_config.yaml"

DEFAULT_RIFLE_CONFIG: dict[str, Any] = {
    "name": "m4a1_paintball",
    "pose_yaml": "sim/configs/rifle_stance_pose.yaml",
    "physics": {
        "mass_kg": 0.02,
        "grip_pos": [0.142, 0.034, 0.004],
        "grip_euler_deg": [0.0, 22.0, 0.0],
        "handguard_weld": {
            "enabled": True,
            "left_palm_anchor": [0.154, -0.025, 0.004],
            "handguard_pos": [0.265, 0.008, 0.091],
            "handguard_quat": [0.944660, -0.266535, 0.189087, -0.028679],
            "solref": [0.018, 1.0],
            "solimp": [0.92, 0.97, 0.004],
        },
    },
    "firing": {
        "default_mode": "AUTO",
        "rpm": 650.0,
        "muzzle_velocity_mps": 78.0,
        "gravity_mps2": 9.81,
        "spread_deg": 0.25,
        "max_flight_time_s": 1.6,
    },
    "recoil": {
        "physics_duration_s": 0.032,
        "rifle_kick_back_n": 20.0,
        "rifle_kick_up_n": 7.5,
        "rifle_pitch_torque_nm": 1.6,
        "torso_kick_back_n": 16.0,
        "torso_kick_up_n": 2.5,
        "kinematic_pitch_kick_rad": 0.052,
        "kinematic_max_pitch_rad": 0.24,
        "kinematic_yaw_jitter_rad": 0.016,
        "kinematic_max_yaw_rad": 0.06,
        "kinematic_shoulder_ratio": 0.35,
        "kinematic_pitch_recovery_rate": 7.5,
        "kinematic_yaw_recovery_rate": 9.0,
        "camera_pitch_kick_deg": 1.35,
        "camera_max_pitch_deg": 5.5,
        "camera_yaw_jitter_deg": 0.45,
        "camera_recovery_rate": 10.0,
    },
    "visuals": {
        "trail_lifetime_s": 0.34,
        "trail_radius_m": 0.0085,
        "bullet_head_radius_m": 0.015,
        "bullet_head_rgba": [1.0, 0.96, 0.72, 1.0],
        "muzzle_flash_duration_s": 0.048,
        "muzzle_flash_radius_m": 0.052,
        "muzzle_flash_length_m": 0.19,
        "splat_radius_m": 0.048,
        "splat_rgba": [1.0, 0.36, 0.06, 0.95],
        "splat_max_count": 80,
        "splash_particles": 5,
        "splash_lifetime_s": 0.28,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def resolve_repo_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_rifle_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load `rifle_config.yaml`, deep-merged over safe defaults."""
    path = DEFAULT_RIFLE_CONFIG_YAML if config_path is None else Path(config_path)
    if not path.exists():
        return deepcopy(DEFAULT_RIFLE_CONFIG)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in rifle config YAML: {path}")
    return _deep_merge(DEFAULT_RIFLE_CONFIG, raw)
