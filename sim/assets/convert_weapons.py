#!/usr/bin/env python3
"""Convert all weapon GLB assets in `sim/assets/` into MuJoCo-ready folders.

For every weapon, creates `sim/assets/<weapon_id>/` containing:
  - Per-material OBJ meshes oriented to standard robotics frame:
      +X : forward (toward muzzle)
      +Y : left
      +Z : up (toward top rail / optics)
    with origin (0, 0, 0) at `main_grip` (pistol grip center).
  - `<weapon_id>_marked.glb`: oriented/scaled mesh with named marker nodes
    (`marker_main_grip`, `marker_support_grip`, `marker_buttstock`,
    `marker_muzzle`, `marker_top_rail`).
  - `manifest.json`: mesh part list + bounding box + landmark coordinates.
  - `specs.yaml`: class assignment, G1-scaled mass/length/ballistics/recoil,
    landmark coordinates, and top-rail fire-control mount metadata.

Also updates `sim/assets/m4a1/` with `specs.yaml`, `m4a1_marked.glb`, and
`top_rail` in `manifest.json` (preserving backward compatibility).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "sim" / "assets"

# Unitree G1 reference constants for realistic scaling
G1_HEIGHT_M = 1.32
G1_MASS_KG = 35.0
G1_ARM_PAYLOAD_NOMINAL_KG = 2.0
G1_ARM_PAYLOAD_PEAK_KG = 3.0

# Landmark marker colors (RGBA 0..255) for *_marked.glb
MARKER_COLORS = {
    "main_grip": [40, 230, 60, 255],      # Green
    "support_grip": [20, 210, 240, 255],  # Cyan
    "buttstock": [245, 210, 30, 255],     # Yellow
    "muzzle": [245, 45, 45, 255],         # Red
    "top_rail": [230, 50, 230, 255],      # Magenta
}

# Weapon catalog:
#   muzzle_axis / up_axis: signed raw GLB axes mapped to (+X, +Z); +Y = up x muzzle (det = +1)
#   landmarks_uv: normalized (u_along_length [0=rear, 1=muzzle], v_along_height [0=bottom, 1=top])
#                 used as initial placement before exact bbox projection; y=0 unless specified.
#   exclude_nodes: optional list of Sketchfab prop nodes (e.g. loose spare mags) to omit.
WEAPONS: dict[str, dict[str, Any]] = {
    # ==================== ASSAULT ====================
    "sig_mcx_spear": {
        "display_name": "SIG MCX Spear (XM7)",
        "glb": "low-poly_sig_mcx_spear.glb",
        "class": "Assault",
        "slot": "primary",
        "category": "assault_rifle",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        # Exclude detached spare magazine, loose cartridge, and detached suppressor
        "exclude_nodes": [
            "Object_4", "Object_5", "Object_6",
            "Object_13", "Object_14", "Object_15",
            "Object_63", "Object_64",
        ],
        "target_length_m": 0.74,
        "real_length_m": 0.914,
        "real_mass_kg": 4.46,
        "g1_mass_kg": 1.85,
        "caliber_real": "6.8x51mm SIG Fury",
        "caliber_g1": "5.0mm G1-Reduced",
        "projectile_mass_kg": 0.0042,
        "muzzle_velocity_mps": 680.0,
        "gas_recoil_factor": 1.30,
        "recoil_duration_s": 0.012,
        "rate_of_fire_rpm": 650,
        "magazine_capacity": 20,
        "fire_modes": ["semi", "auto"],
        "landmarks_uv": {
            "main_grip": (0.355, 0.25),
            "support_grip": (0.710, 0.62),
            "buttstock": (0.015, 0.56),
            "muzzle": (1.000, 0.60),
            "top_rail": (0.520, 0.80),
        },
    },
    "m4a1": {
        "display_name": "M4A1 Carbine",
        "glb": None,  # Already converted in sim/assets/m4a1/
        "class": "Assault",
        "slot": "primary",
        "category": "assault_rifle",
        "grasp_style": "rifle_two_hand",
        "target_length_m": 0.74,
        "real_length_m": 0.838,
        "real_mass_kg": 3.40,
        "g1_mass_kg": 1.65,
        "caliber_real": "5.56x45mm NATO",
        "caliber_g1": "4.6mm G1-Reduced",
        "projectile_mass_kg": 0.0034,
        "muzzle_velocity_mps": 650.0,
        "gas_recoil_factor": 1.28,
        "recoil_duration_s": 0.012,
        "rate_of_fire_rpm": 750,
        "magazine_capacity": 30,
        "fire_modes": ["semi", "auto"],
        # Relative to existing m4a1 OBJ frame (already origin at main_grip)
        "fixed_landmarks_m": {
            "main_grip": [0.0, 0.0, 0.0],
            "support_grip": [0.2257, 0.0, 0.045],
            "buttstock": [-0.2331, 0.0, 0.065],
            "muzzle": [0.5069, 0.0, 0.078],
            "top_rail": [0.095, 0.0, 0.128],
        },
    },
    "gd_rm277": {
        "display_name": "General Dynamics RM277",
        "glb": "low-poly_gd_rm277.glb",
        "class": "Assault",
        "slot": "primary",
        "category": "assault_rifle",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "-Y",
        "up_axis": "+X",
        # The Sketchfab GLB exports the NGSW-FC scope rotated 90 deg vertically under the grip;
        # remount it upright onto the top rail instead of discarding it.
        "remount_nodes": {
            "nodes": ["Object_29", "Object_30", "Object_31", "Object_32", "Object_34"],
            "rot_y_deg": 90.0,
            "target_u": 0.48,
            "mount_on_top_rail": True,
        },
        "target_length_m": 0.68,
        "real_length_m": 0.825,
        "real_mass_kg": 4.30,
        "g1_mass_kg": 1.78,
        "caliber_real": "6.8mm TVCM",
        "caliber_g1": "5.0mm G1-Composite",
        "projectile_mass_kg": 0.0040,
        "muzzle_velocity_mps": 665.0,
        "gas_recoil_factor": 1.28,
        "recoil_duration_s": 0.012,
        "rate_of_fire_rpm": 600,
        "magazine_capacity": 20,
        "fire_modes": ["semi", "auto"],
        "landmarks_uv": {
            "main_grip": (0.385, 0.44),
            "support_grip": (0.650, 0.72),
            "buttstock": (0.015, 0.56),
            "muzzle": (1.000, 0.72),
            "top_rail": (0.580, 0.96),
        },
    },
    "xm29_oicw": {
        "display_name": "XM29 OICW",
        "glb": "low-poly_xm-29_oicw.glb",
        "class": "Assault",
        "slot": "primary",
        "category": "assault_rifle",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "-Y",
        "up_axis": "-Z",
        # Original GLB's Object_11 has non-uniform width scale 9.267 / 25.802 = 0.3592
        # which trimesh drops on load, making the raw mesh 2.78x too wide.
        "y_scale": 0.3592,
        "target_length_m": 0.70,
        "real_length_m": 0.890,
        "real_mass_kg": 6.80,
        "g1_mass_kg": 2.15,
        "caliber_real": "5.56mm + 20mm HEAB",
        "caliber_g1": "4.6mm G1 + 15mm Micro-HE",
        "projectile_mass_kg": 0.0036,
        "muzzle_velocity_mps": 640.0,
        "gas_recoil_factor": 1.28,
        "recoil_duration_s": 0.012,
        "rate_of_fire_rpm": 700,
        "magazine_capacity": 30,
        "fire_modes": ["semi", "burst", "auto"],
        "landmarks_uv": {
            "main_grip": (0.456, 0.30),
            "support_grip": (0.785, 0.49),
            "buttstock": (0.015, 0.52),
            "muzzle": (1.000, 0.52),
            "top_rail": (0.450, 0.94),
        },
    },
    # ==================== PISTOLS (Assault / Support / Recon) ====================
    "sig_sauer_m17": {
        "display_name": "SIG Sauer M17",
        "glb": "low-poly_sig_sauer_m17.glb",
        "class": "Assault",
        "secondary_classes": ["Recon", "Support"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        # Exclude detached spare magazine & loose cartridges in the Sketchfab scene
        "exclude_nodes": [
            "Object_7", "Object_8", "Object_10",
            "Object_12", "Object_13", "Object_14", "Object_15",
        ],
        "target_length_m": 0.19,
        "real_length_m": 0.203,
        "real_mass_kg": 0.84,
        "g1_mass_kg": 0.44,
        "caliber_real": "9x19mm Parabellum",
        "caliber_g1": "7.5mm G1-Sub",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 310.0,
        "gas_recoil_factor": 1.15,
        "recoil_duration_s": 0.008,
        "rate_of_fire_rpm": 360,
        "magazine_capacity": 17,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.22, 0.30),
            "support_grip": (0.32, 0.28),
            "buttstock": None,
            "muzzle": (1.00, 0.80),
            "top_rail": (0.58, 0.96),
        },
    },
    "glock_17": {
        "display_name": "Glock 17 Gen5 MOS",
        "glb": "low-poly_g17_gen_5_mos.glb",
        "class": "Assault",
        "secondary_classes": ["Recon", "Support"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        # spare magazine (10-13) and two loose cartridges (22, 23, 25) lie beside the pistol in the scene; the seated
        # magazine (19 / 20) stays as its own part for reload training
        "exclude_nodes": ["Object_10", "Object_11", "Object_12", "Object_13", "Object_22", "Object_23", "Object_25"],
        "target_length_m": 0.19,
        "real_length_m": 0.202,
        "real_mass_kg": 0.905,
        "g1_mass_kg": 0.47,
        "caliber_real": "9x19mm Parabellum",
        "caliber_g1": "7.5mm G1-Sub",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 310.0,
        "gas_recoil_factor": 1.15,
        "recoil_duration_s": 0.008,
        "rate_of_fire_rpm": 360,
        "magazine_capacity": 17,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.22, 0.30),
            "support_grip": (0.32, 0.28),
            "buttstock": None,
            "muzzle": (1.00, 0.80),
            "top_rail": (0.58, 0.96),
        },
    },
    "halo_ce_magnum": {
        "display_name": "UNSC M6D Magnum (Halo CE)",
        "glb": "halo_ce_magnum/halo_ce_-_unsc_pistol.glb",
        "class": "Assault",
        "secondary_classes": ["Recon", "Support"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_one_hand_parkour",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        "target_length_m": 0.22,
        "real_length_m": 0.267,
        "real_mass_kg": 1.40,
        "g1_mass_kg": 0.52,
        "caliber_real": "12.7x40mm Sci-Fi Dart/Sim",
        "caliber_g1": "12.7mm Sim-Dart",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 310.0,
        "gas_recoil_factor": 1.15,
        "recoil_duration_s": 0.008,
        "rate_of_fire_rpm": 210,
        "magazine_capacity": 12,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.388, 0.508),
            "support_grip": (0.480, 0.450),
            "buttstock": None,
            "muzzle": (1.000, 0.854),
            "top_rail": (0.747, 0.992),
        },
    },
    "glock_34": {
        "display_name": "Glock 34 Gen6",
        "glb": "low-poly_g34_gen6.glb",
        "class": "Recon",
        "secondary_classes": ["Assault"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        "exclude_nodes": ["Object_10", "Object_11", "Object_12", "Object_13", "Object_22", "Object_23", "Object_25"],
        "target_length_m": 0.21,
        "real_length_m": 0.224,
        "real_mass_kg": 0.94,
        "g1_mass_kg": 0.49,
        "caliber_real": "9x19mm Parabellum",
        "caliber_g1": "7.5mm G1-Sub",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 330.0,
        "gas_recoil_factor": 1.15,
        "recoil_duration_s": 0.008,
        "rate_of_fire_rpm": 360,
        "magazine_capacity": 17,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.20, 0.30),
            "support_grip": (0.30, 0.28),
            "buttstock": None,
            "muzzle": (1.00, 0.80),
            "top_rail": (0.58, 0.96),
        },
    },
    "beretta_93r": {
        "display_name": "Beretta 93R",
        "glb": "low-poly_beretta_93r.glb",
        "class": "Support",
        "secondary_classes": ["Assault"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_foregrip",
        "muzzle_axis": "-Y",
        "up_axis": "-Z",
        "target_length_m": 0.23,
        "real_length_m": 0.240,
        "real_mass_kg": 1.17,
        "g1_mass_kg": 0.54,
        "caliber_real": "9x19mm Parabellum",
        "caliber_g1": "7.5mm G1-Sub",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 325.0,
        "gas_recoil_factor": 1.16,
        "recoil_duration_s": 0.008,
        "rate_of_fire_rpm": 1100,
        "magazine_capacity": 20,
        "fire_modes": ["semi", "3-round_burst"],
        "landmarks_uv": {
            "main_grip": (0.16, 0.36),
            "support_grip": (0.64, 0.56),
            "buttstock": None,
            "muzzle": (1.00, 0.90),
            "top_rail": (0.52, 0.98),
        },
    },
    "rsh_12": {
        "display_name": "RSh-12 Heavy Revolver",
        "glb": "low-poly_rsh-12.glb",
        "class": "Recon",
        "secondary_classes": ["Support"],
        "slot": "secondary",
        "category": "pistol",
        "grasp_style": "pistol_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        "target_length_m": 0.29,
        "real_length_m": 0.357,
        "real_mass_kg": 2.20,
        "g1_mass_kg": 0.68,
        "caliber_real": "12.7x55mm STs-130",
        "caliber_g1": "9.0mm G1-Heavy",
        "projectile_mass_kg": 0.0085,
        "muzzle_velocity_mps": 295.0,
        "gas_recoil_factor": 1.20,
        "recoil_duration_s": 0.009,
        "rate_of_fire_rpm": 140,
        "magazine_capacity": 5,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.14, 0.24),
            "support_grip": (0.19, 0.24),
            "buttstock": None,
            "muzzle": (1.00, 0.68),
            "top_rail": (0.66, 0.98),
        },
    },
    # ==================== SUPPORT ====================
    "uts_15": {
        "display_name": "UTAS UTS-15 Shotgun",
        "glb": "low-poly_uts-15.glb",
        "class": "Support",
        "slot": "primary",
        "category": "shotgun",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        # Exclude 3 loose 12-gauge shotgun shells floating behind the buttstock
        "exclude_nodes": ["Cube.007_3", "Cube.007_4", "Cube.007_5"],
        "target_length_m": 0.64,
        "real_length_m": 0.720,
        "real_mass_kg": 3.10,
        "g1_mass_kg": 1.80,
        "caliber_real": "12-Gauge Buckshot",
        "caliber_g1": "20-Gauge G1-Reduced",
        "projectile_mass_kg": 0.0140,
        "muzzle_velocity_mps": 320.0,
        "gas_recoil_factor": 1.22,
        "recoil_duration_s": 0.015,
        "rate_of_fire_rpm": 75,
        "magazine_capacity": 14,
        "fire_modes": ["pump"],
        "landmarks_uv": {
            "main_grip": (0.315, 0.22),
            "support_grip": (0.760, 0.50),
            "buttstock": (0.015, 0.60),
            "muzzle": (1.000, 0.60),
            "top_rail": (0.620, 0.85),
        },
    },
    "sig_sauer_mg338": {
        "display_name": "SIG Sauer MG 338",
        "glb": "low-poly_sig_sauer_mg-338.glb",
        "class": "Support",
        "slot": "primary",
        "category": "lmg",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        "target_length_m": 0.92,
        "real_length_m": 1.340,
        "real_mass_kg": 9.66,
        "g1_mass_kg": 2.75,
        "caliber_real": ".338 Norma Magnum",
        "caliber_g1": "6.0mm G1-Sustained",
        "projectile_mass_kg": 0.0058,
        "muzzle_velocity_mps": 690.0,
        "gas_recoil_factor": 1.32,
        "recoil_duration_s": 0.013,
        "rate_of_fire_rpm": 600,
        "magazine_capacity": 50,
        "fire_modes": ["auto"],
        "landmarks_uv": {
            "main_grip": (0.245, 0.26),
            "support_grip": (0.580, 0.55),
            "buttstock": (0.015, 0.50),
            "muzzle": (1.000, 0.58),
            "top_rail": (0.360, 0.84),
        },
    },
    # ==================== ENGINEER ====================
    "kriss_vector": {
        "display_name": "KRISS Vector SMG",
        "glb": "low-poly_kriss_vector.glb",
        "class": "Engineer",
        "slot": "primary",
        "category": "smg",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "+X",
        "up_axis": "+Y",
        "target_length_m": 0.54,
        "real_length_m": 0.617,
        "real_mass_kg": 2.70,
        "g1_mass_kg": 1.30,
        "caliber_real": ".45 ACP / 9mm",
        "caliber_g1": "7.5mm G1-SMG",
        "projectile_mass_kg": 0.0052,
        "muzzle_velocity_mps": 330.0,
        "gas_recoil_factor": 1.12,  # Super V recoil mitigation
        "recoil_duration_s": 0.009,
        "rate_of_fire_rpm": 1000,
        "magazine_capacity": 30,
        "fire_modes": ["semi", "2-round_burst", "auto"],
        "landmarks_uv": {
            "main_grip": (0.440, 0.42),
            "support_grip": (0.760, 0.44),
            "buttstock": (0.025, 0.48),
            "muzzle": (1.000, 0.65),
            "top_rail": (0.620, 0.86),
        },
    },
    "bt_apc9": {
        "display_name": "B&T APC9 SMG",
        "glb": "low-poly_bt_apc9.glb",
        "class": "Engineer",
        "slot": "primary",
        "category": "smg",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "-Y",
        "up_axis": "-Z",
        "target_length_m": 0.52,
        "real_length_m": 0.597,
        "real_mass_kg": 2.50,
        "g1_mass_kg": 1.22,
        "caliber_real": "9x19mm Parabellum",
        "caliber_g1": "7.5mm G1-SMG",
        "projectile_mass_kg": 0.0048,
        "muzzle_velocity_mps": 345.0,
        "gas_recoil_factor": 1.15,
        "recoil_duration_s": 0.009,
        "rate_of_fire_rpm": 900,
        "magazine_capacity": 30,
        "fire_modes": ["semi", "auto"],
        "landmarks_uv": {
            "main_grip": (0.460, 0.34),
            "support_grip": (0.790, 0.66),
            "buttstock": (0.020, 0.58),
            "muzzle": (1.000, 0.74),
            "top_rail": (0.550, 0.90),
        },
    },
    "mk153_smaw": {
        "display_name": "Mk 153 SMAW Launcher",
        "glb": "mk_153_smaw_low-poly.glb",
        "class": "Engineer",
        "slot": "secondary",
        "category": "launcher",
        "grasp_style": "shoulder_launcher",
        "muzzle_axis": "+Z",
        "up_axis": "+Y",
        "target_length_m": 0.98,
        "real_length_m": 1.370,
        "real_mass_kg": 7.52,
        "g1_mass_kg": 2.60,
        "caliber_real": "83mm Rocket",
        "caliber_g1": "50mm G1-Recoilless Micro-Rocket",
        "projectile_mass_kg": 0.350,
        "muzzle_velocity_mps": 135.0,
        "gas_recoil_factor": 0.16,  # Recoilless rear venturi cancels ~84% impulse
        "recoil_duration_s": 0.045,
        "rate_of_fire_rpm": 6,
        "magazine_capacity": 1,
        "fire_modes": ["single"],
        "landmarks_uv": {
            "main_grip": (0.635, 0.14),
            "support_grip": (0.760, 0.24),
            "buttstock": (0.440, 0.45),  # Shoulder-rest saddle pad
            "muzzle": (1.000, 0.68),
            "top_rail": (0.600, 0.92),
        },
    },
    "milkor_mgl_mk_1s": {
        "display_name": "Milkor MGL Mk 1S Launcher",
        "glb": "low-poly_milkor_mgl_mk_1s.glb",
        "class": "Engineer",
        "slot": "secondary",
        "category": "launcher",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "-Y",
        "up_axis": "-Z",
        "target_length_m": 0.64,
        "real_length_m": 0.778,
        "real_mass_kg": 5.30,
        "g1_mass_kg": 2.25,
        "caliber_real": "40x46mm LV Grenade",
        "caliber_g1": "25mm G1-LV Grenade",
        "projectile_mass_kg": 0.075,
        "muzzle_velocity_mps": 68.0,
        "gas_recoil_factor": 1.18,
        "recoil_duration_s": 0.022,
        "rate_of_fire_rpm": 120,
        "magazine_capacity": 6,
        "fire_modes": ["semi"],
        "landmarks_uv": {
            "main_grip": (0.330, 0.26),
            "support_grip": (0.780, 0.22),
            "buttstock": (0.020, 0.56),
            "muzzle": (1.000, 0.62),
            "top_rail": (0.540, 0.92),
        },
    },
    # ==================== RECON ====================
    "barrett_mrad_elr": {
        "display_name": "Barrett MRAD ELR",
        "glb": "low-poly_barrett_mradelr.glb",
        "class": "Recon",
        "slot": "primary",
        "category": "sniper",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "-Y",
        "up_axis": "-Z",
        "target_length_m": 0.96,
        "real_length_m": 1.440,
        "real_mass_kg": 10.40,
        "g1_mass_kg": 2.65,
        "caliber_real": ".416 Barrett",
        "caliber_g1": "6.5mm G1-Precision",
        "projectile_mass_kg": 0.0068,
        "muzzle_velocity_mps": 760.0,
        "gas_recoil_factor": 1.25,  # High-efficiency muzzle brake
        "recoil_duration_s": 0.015,
        "rate_of_fire_rpm": 24,
        "magazine_capacity": 5,
        "fire_modes": ["bolt"],
        "landmarks_uv": {
            "main_grip": (0.205, 0.24),
            "support_grip": (0.540, 0.65),
            "buttstock": (0.015, 0.64),
            "muzzle": (1.000, 0.78),
            "top_rail": (0.380, 0.95),
        },
    },
    "m200_intervention": {
        "display_name": "CheyTac M200 Intervention",
        "glb": "m200_intervention_low-poly.glb",
        "class": "Recon",
        "slot": "primary",
        "category": "sniper",
        "grasp_style": "rifle_two_hand",
        "muzzle_axis": "+Z",
        "up_axis": "+Y",
        "target_length_m": 0.96,
        "real_length_m": 1.346,
        "real_mass_kg": 14.10,
        "g1_mass_kg": 2.80,
        "caliber_real": ".408 CheyTac",
        "caliber_g1": "6.5mm G1-LongRange",
        "projectile_mass_kg": 0.0072,
        "muzzle_velocity_mps": 780.0,
        "gas_recoil_factor": 1.25,  # Muzzle brake
        "recoil_duration_s": 0.015,
        "rate_of_fire_rpm": 20,
        "magazine_capacity": 7,
        "fire_modes": ["bolt"],
        "landmarks_uv": {
            "main_grip": (0.212, 0.23),
            "support_grip": (0.460, 0.34),
            "buttstock": (0.015, 0.48),
            "muzzle": (1.000, 0.54),
            "top_rail": (0.340, 0.92),
        },
    },
}


def _axis_vec(spec: str) -> np.ndarray:
    sign = -1.0 if spec.startswith("-") else 1.0
    ch = spec[-1].upper()
    idx = {"X": 0, "Y": 1, "Z": 2}[ch]
    v = np.zeros(3, dtype=np.float64)
    v[idx] = sign
    return v


def _build_rotation(muzzle_axis: str, up_axis: str) -> np.ndarray:
    """Return 3x3 proper rotation matrix R (det=+1) mapping raw -> (+X muzzle, +Y left, +Z up)."""
    x_new = _axis_vec(muzzle_axis)
    z_new = _axis_vec(up_axis)
    y_new = np.cross(z_new, x_new)
    R = np.vstack([x_new, y_new, z_new])  # v_new = v_raw @ R.T
    assert abs(np.linalg.det(R) - 1.0) < 1e-6, f"Non-proper rotation: det={np.linalg.det(R)}"
    return R


def _extract_rgba(mesh: trimesh.Trimesh) -> list[float]:
    rgba = [0.22, 0.23, 0.26, 1.0]
    vis = getattr(mesh, "visual", None)
    if vis is not None:
        mat = getattr(vis, "material", None)
        base = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if base is not None:
            c = np.asarray(base, dtype=np.float64).flatten()
            if len(c) >= 3:
                if c[:3].max() > 1.0:
                    c = c / 255.0
                # Lift dark PBR metals slightly for crisp MuJoCo legibility
                rgba = [min(1.0, max(0.10, float(x) * 1.35 + 0.06)) for x in c[:3]] + [1.0]
        elif hasattr(vis, "main_color") and vis.main_color is not None:
            c = np.asarray(vis.main_color, dtype=np.float64) / 255.0
            if len(c) >= 3:
                rgba = [min(1.0, max(0.10, float(x) * 1.35 + 0.06)) for x in c[:3]] + [1.0]
    return [round(x, 4) for x in rgba]


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, label: str) -> None:
    lines = [f"# {label} ({len(verts)} verts, {len(faces)} tris)\n"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    for f in faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _export_marked_glb(
    out_path: Path,
    parts: list[dict[str, Any]],
    landmarks: dict[str, list[float] | None],
) -> None:
    """Export oriented weapon mesh + named marker spheres as a single GLB."""
    scene = trimesh.Scene()
    for part in parts:
        mesh = trimesh.Trimesh(vertices=part["verts"], faces=part["faces"], process=False)
        color_u8 = [int(round(c * 255)) for c in part["rgba"]]
        mesh.visual.face_colors = np.tile(color_u8, (len(part["faces"]), 1))
        scene.add_geometry(mesh, node_name=part["name"], geom_name=part["name"])

    for lm_name, coord in landmarks.items():
        if coord is None:
            continue
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
        sphere.apply_translation(coord)
        c = MARKER_COLORS.get(lm_name, [255, 255, 255, 255])
        sphere.visual.face_colors = np.tile(c, (len(sphere.faces), 1))
        node = f"marker_{lm_name}"
        scene.add_geometry(sphere, node_name=node, geom_name=node)

    scene.export(str(out_path))


def _compute_specs_dict(
    weapon_id: str,
    cfg: dict[str, Any],
    bbox_min: list[float],
    bbox_max: list[float],
    landmarks: dict[str, list[float] | None],
) -> dict[str, Any]:
    m_proj = float(cfg["projectile_mass_kg"])
    v0 = float(cfg["muzzle_velocity_mps"])
    k_gas = float(cfg["gas_recoil_factor"])
    dt = float(cfg["recoil_duration_s"])
    m_w = float(cfg["g1_mass_kg"])

    muzzle_energy_j = 0.5 * m_proj * v0 * v0
    recoil_impulse_ns = k_gas * m_proj * v0
    avg_recoil_force_n = recoil_impulse_ns / dt
    peak_recoil_force_n = 1.6 * avg_recoil_force_n  # Smooth half-sine / triangular pulse
    free_recoil_energy_j = (recoil_impulse_ns ** 2) / (2.0 * m_w)

    # Approximate center of mass and box inertia from bbox
    ext = [bbox_max[i] - bbox_min[i] for i in range(3)]
    com = [round(0.5 * (bbox_min[i] + bbox_max[i]), 4) for i in range(3)]
    ixx = round(m_w * (ext[1] ** 2 + ext[2] ** 2) / 12.0, 6)
    iyy = round(m_w * (ext[0] ** 2 + ext[2] ** 2) / 12.0, 6)
    izz = round(m_w * (ext[0] ** 2 + ext[1] ** 2) / 12.0, 6)

    classes = [cfg["class"]] + list(cfg.get("secondary_classes", []))

    return {
        "id": weapon_id,
        "name": cfg["display_name"],
        "class": cfg["class"],
        "eligible_classes": classes,
        "slot": cfg["slot"],
        "category": cfg["category"],
        "grasp_style": cfg["grasp_style"],
        "coordinate_frame": {
            "origin": "main_grip",
            "x_axis": "forward (toward muzzle)",
            "y_axis": "left",
            "z_axis": "up (toward top rail / optics)",
            "units": "meters",
        },
        "g1_scaling": {
            "robot_model": "Unitree G1 (1.32 m, 35 kg)",
            "real_length_m": round(float(cfg["real_length_m"]), 3),
            "scaled_length_m": round(float(cfg["target_length_m"]), 3),
            "length_scale_ratio": round(float(cfg["target_length_m"]) / float(cfg["real_length_m"]), 3),
            "real_mass_kg": round(float(cfg["real_mass_kg"]), 3),
            "scaled_mass_kg": round(m_w, 3),
            "mass_scale_ratio": round(m_w / float(cfg["real_mass_kg"]), 3),
        },
        "physics": {
            "mass_kg": round(m_w, 3),
            "center_of_mass_m": com,
            "diag_inertia_kgm2": [ixx, iyy, izz],
            "bbox_min_m": [round(x, 4) for x in bbox_min],
            "bbox_max_m": [round(x, 4) for x in bbox_max],
        },
        "ballistics": {
            "caliber_real": cfg["caliber_real"],
            "caliber_g1": cfg["caliber_g1"],
            "projectile_mass_kg": m_proj,
            "muzzle_velocity_mps": v0,
            "muzzle_energy_j": round(muzzle_energy_j, 1),
            "rate_of_fire_rpm": int(cfg["rate_of_fire_rpm"]),
            "magazine_capacity": int(cfg["magazine_capacity"]),
            "fire_modes": cfg["fire_modes"],
        },
        "recoil": {
            "gas_recoil_factor": k_gas,
            "recoil_impulse_ns": round(recoil_impulse_ns, 3),
            "recoil_duration_s": dt,
            "avg_recoil_force_n": round(avg_recoil_force_n, 1),
            "peak_recoil_force_n": round(peak_recoil_force_n, 1),
            "free_recoil_energy_j": round(free_recoil_energy_j, 2),
        },
        "landmarks": landmarks,
        "fire_control_mount": {
            "mount_point": "top_rail",
            "position_m": landmarks["top_rail"],
            "sensors": ["gun_camera_rgb", "laser_rangefinder"],
            "boresight_axis": [1.0, 0.0, 0.0],
        },
    }


def convert_glb_weapon(weapon_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    glb_path = ASSETS_DIR / cfg["glb"]
    out_dir = ASSETS_DIR / weapon_id
    out_dir.mkdir(parents=True, exist_ok=True)

    R = _build_rotation(cfg["muzzle_axis"], cfg["up_axis"])
    exclude = set(cfg.get("exclude_nodes", []))

    scene = trimesh.load(str(glb_path), force="scene")
    raw_parts: list[dict[str, Any]] = []
    for node_name in scene.graph.nodes_geometry:
        if node_name in exclude:
            continue
        T, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.vertices) == 0 or len(geom.faces) == 0:
            continue
        v_world = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), T)
        v_rot = v_world @ R.T
        raw_parts.append(
            {
                "source_node": node_name,
                "verts": v_rot,
                "faces": np.asarray(geom.faces, dtype=np.int32),
                "rgba": _extract_rgba(geom),
            }
        )

    if not raw_parts:
        raise RuntimeError(f"No valid meshes found in {glb_path}")

    # Optional: restore non-uniform width scale dropped by trimesh on skinned GLBs
    y_scale = float(cfg.get("y_scale", 1.0))
    if abs(y_scale - 1.0) > 1e-6:
        all_y = np.concatenate([p["verts"][:, 1] for p in raw_parts])
        yc = 0.5 * (float(all_y.min()) + float(all_y.max()))
        for p in raw_parts:
            v = p["verts"].copy()
            v[:, 1] = yc + (v[:, 1] - yc) * y_scale
            p["verts"] = v

    # Optional: remount detached/rotated scope nodes cleanly onto the weapon's top rail
    remount_cfg = cfg.get("remount_nodes")
    if remount_cfg:
        rm_set = set(remount_cfg["nodes"])
        body_v = np.vstack([p["verts"] for p in raw_parts if p["source_node"] not in rm_set])
        scope_parts = [p for p in raw_parts if p["source_node"] in rm_set]
        if scope_parts and len(body_v) > 0:
            body_min, body_max = body_v.min(axis=0), body_v.max(axis=0)
            scope_v = np.vstack([p["verts"] for p in scope_parts])
            sc_center = 0.5 * (scope_v.min(axis=0) + scope_v.max(axis=0))
            ang = math.radians(float(remount_cfg.get("rot_y_deg", 90.0)))
            cy, sy = math.cos(ang), math.sin(ang)
            Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
            rot_scope_v = (scope_v - sc_center) @ Ry.T
            rmin, rmax = rot_scope_v.min(axis=0), rot_scope_v.max(axis=0)
            target_x = body_min[0] + float(remount_cfg.get("target_u", 0.50)) * (body_max[0] - body_min[0])
            target_y = 0.5 * (body_min[1] + body_max[1])
            target_z = body_max[2] - 0.02 * (body_max[2] - body_min[2])  # Seat base flush on top rail
            shift = np.array([
                target_x - 0.5 * (rmin[0] + rmax[0]),
                target_y - 0.5 * (rmin[1] + rmax[1]),
                target_z - rmin[2],
            ])
            for p in scope_parts:
                p["verts"] = (p["verts"] - sc_center) @ Ry.T + shift

    # Compute scale & landmarks from main weapon body (excluding remounted scope height so landmarks stay exact)
    rm_set_for_bbox = set(remount_cfg["nodes"]) if remount_cfg else set()
    ref_v = np.vstack([p["verts"] for p in raw_parts if p["source_node"] not in rm_set_for_bbox])
    bmin = ref_v.min(axis=0)
    bmax = ref_v.max(axis=0)
    raw_len = float(bmax[0] - bmin[0])
    scale = float(cfg["target_length_m"]) / raw_len

    # Scale with temporary Y midpoint, then snap Y origin precisely to the actual pistol-grip vertices
    # (prevents asymmetric side optics/bolts/ejection housings from shifting the pistol grip out of the palm!)
    y_mid = 0.5 * (bmin[1] + bmax[1])
    scaled_all = np.column_stack([
        (ref_v[:, 0] - bmin[0]) * scale,
        (ref_v[:, 1] - y_mid) * scale,
        (ref_v[:, 2] - bmin[2]) * scale,
    ])
    smax = scaled_all.max(axis=0)
    L_m = float(smax[0])
    H_m = float(smax[2])

    uv = cfg["landmarks_uv"]
    mg_u, mg_v = uv["main_grip"]
    mg_x, mg_z = mg_u * L_m, mg_v * H_m
    grip_mask = (np.abs(scaled_all[:, 0] - mg_x) < 0.03) & (np.abs(scaled_all[:, 2] - mg_z) < 0.03)
    grip_y_offset = float(0.5 * (scaled_all[grip_mask, 1].min() + scaled_all[grip_mask, 1].max())) if grip_mask.sum() > 10 else 0.0
    origin_shift = np.array([mg_x, grip_y_offset, mg_z], dtype=np.float64)

    landmarks: dict[str, list[float] | None] = {}
    for k in ("main_grip", "support_grip", "buttstock", "muzzle", "top_rail"):
        val = uv.get(k)
        if val is None:
            landmarks[k] = None
        else:
            u, v = val
            # Keep all landmarks along the grip/bore centerline (y = 0 after grip_y_offset shift)
            pt = np.array([u * L_m, grip_y_offset, v * H_m], dtype=np.float64) - origin_shift
            landmarks[k] = [round(float(x), 4) for x in pt]
    landmarks["main_grip"] = [0.0, 0.0, 0.0]

    # Remove stale part OBJs
    for old in out_dir.glob(f"{weapon_id}_part_*.obj"):
        old.unlink()

    parts_meta = []
    marked_parts = []
    final_verts_list = []

    for idx, p in enumerate(raw_parts):
        v = np.column_stack([
            (p["verts"][:, 0] - bmin[0]) * scale,
            (p["verts"][:, 1] - y_mid) * scale,
            (p["verts"][:, 2] - bmin[2]) * scale,
        ]) - origin_shift
        final_verts_list.append(v)
        part_name = f"{weapon_id}_part_{idx:02d}"
        fname = f"{part_name}.obj"
        _write_obj(out_dir / fname, v, p["faces"], f"{weapon_id} {p['source_node']}")
        parts_meta.append(
            {
                "name": part_name,
                "source_node": p["source_node"],
                "file": fname,
                "rgba": p["rgba"],
                "n_verts": int(len(v)),
                "n_tris": int(len(p["faces"])),
            }
        )
        marked_parts.append(
            {
                "name": part_name,
                "verts": v,
                "faces": p["faces"],
                "rgba": p["rgba"],
            }
        )

    cat = np.vstack(final_verts_list)
    fmin = [round(float(x), 4) for x in cat.min(axis=0)]
    fmax = [round(float(x), 4) for x in cat.max(axis=0)]

    # Export marked GLB with named marker nodes
    _export_marked_glb(out_dir / f"{weapon_id}_marked.glb", marked_parts, landmarks)

    # Write manifest.json (compatible with build_g1_rifle_pose.py + full 5 landmarks)
    manifest = {
        "id": weapon_id,
        "source": f"sim/assets/{cfg['glb']}",
        "target_length_m": float(cfg["target_length_m"]),
        "bbox_min": fmin,
        "bbox_max": fmax,
        "landmarks": {
            "main_grip": landmarks["main_grip"],
            "support_grip": landmarks["support_grip"],
            "buttstock": landmarks["buttstock"],
            "muzzle": landmarks["muzzle"],
            "top_rail": landmarks["top_rail"],
            # Aliases for backward compatibility with m4a1 scripts
            "grip": landmarks["main_grip"],
            "foregrip": landmarks["support_grip"],
            "stock": landmarks["buttstock"],
        },
        "marked_glb": f"{weapon_id}_marked.glb",
        "parts": parts_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Write specs.yaml
    specs = _compute_specs_dict(weapon_id, cfg, fmin, fmax, landmarks)
    (out_dir / "specs.yaml").write_text(
        yaml.safe_dump(specs, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    print(f"[OK] {weapon_id:20s} ({cfg['class']:8s} {cfg['category']:13s}) | {len(parts_meta):2d} parts | L={cfg['target_length_m']:.2f}m | m={cfg['g1_mass_kg']:.2f}kg | E={specs['ballistics']['muzzle_energy_j']:6.1f}J | J={specs['recoil']['recoil_impulse_ns']:.3f}Ns")
    return specs


def update_m4a1(cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir = ASSETS_DIR / "m4a1"
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    landmarks = cfg["fixed_landmarks_m"]

    # Preserve existing keys and add full 5-landmark keys
    manifest["landmarks"]["main_grip"] = landmarks["main_grip"]
    manifest["landmarks"]["support_grip"] = landmarks["support_grip"]
    manifest["landmarks"]["buttstock"] = landmarks["buttstock"]
    manifest["landmarks"]["muzzle"] = landmarks["muzzle"]
    manifest["landmarks"]["top_rail"] = landmarks["top_rail"]
    manifest["marked_glb"] = "m4a1_marked.glb"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Export m4a1_marked.glb from existing OBJ parts
    marked_parts = []
    for part in manifest["parts"]:
        m = trimesh.load(str(out_dir / part["file"]), force="mesh", process=False)
        marked_parts.append(
            {
                "name": part["name"],
                "verts": np.asarray(m.vertices, dtype=np.float64),
                "faces": np.asarray(m.faces, dtype=np.int32),
                "rgba": part["rgba"],
            }
        )
    _export_marked_glb(out_dir / "m4a1_marked.glb", marked_parts, landmarks)

    specs = _compute_specs_dict("m4a1", cfg, manifest["bbox_min"], manifest["bbox_max"], landmarks)
    (out_dir / "specs.yaml").write_text(
        yaml.safe_dump(specs, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    print(f"[OK] {'m4a1':20s} ({cfg['class']:8s} {cfg['category']:13s}) | {len(manifest['parts']):2d} parts | L={cfg['target_length_m']:.2f}m | m={cfg['g1_mass_kg']:.2f}kg | E={specs['ballistics']['muzzle_energy_j']:6.1f}J | J={specs['recoil']['recoil_impulse_ns']:.3f}Ns")
    return specs


def main() -> None:
    catalog: dict[str, Any] = {"classes": {"Assault": [], "Support": [], "Engineer": [], "Recon": []}}
    for wid, cfg in WEAPONS.items():
        if cfg["glb"] is None:
            specs = update_m4a1(cfg)
        else:
            specs = convert_glb_weapon(wid, cfg)
        catalog["classes"][cfg["class"]].append(
            {
                "id": wid,
                "name": cfg["display_name"],
                "slot": cfg["slot"],
                "category": cfg["category"],
                "mass_kg": specs["physics"]["mass_kg"],
                "muzzle_energy_j": specs["ballistics"]["muzzle_energy_j"],
                "recoil_impulse_ns": specs["recoil"]["recoil_impulse_ns"],
            }
        )
    print("\n[DONE] Converted/updated all", len(WEAPONS), "weapons.")


if __name__ == "__main__":
    main()
