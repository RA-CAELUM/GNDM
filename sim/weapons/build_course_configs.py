"""Generate a course rifle config for every weapon in sim/assets/ (or the ones named).

    python -m sim.weapons.build_course_configs                 # all weapons
    python -m sim.weapons.build_course_configs uts_15 bt_apc9  # some
    python -m sim.weapons.build_course_configs --hold ik uts_15  # force the solved hold (default: see default_hold)

For each weapon this solves the same landmark IK as sim/assets/render_weapon_grasps.py (right hand on the main grip,
buttstock in the shoulder pocket, left palm on the support grip) and writes

    sim/weapons/configs/<id>.yaml       full rifle config: rifle_config.yaml deep-merged with the weapon's mass, grip
                                        transform, foregrip weld, firing and recoil parameters
    sim/weapons/configs/<id>_pose.yaml  upper-body + finger joint angles of the solved hold (`joint_angles:`)

The foregrip weld (left palm site <-> weapon site) is set to the solved relative pose, so it starts with zero strain.
The M4A1 keeps the hand-tuned sim/configs/rifle_config.yaml (its config only adds the weapon fields).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

from sim.weapons.mechanism import recoil_scale
from sim.weapons.spec import REPO_ROOT, list_weapons, load_weapon, validate

CONFIG_DIR = Path(__file__).with_name("configs")
BASE_RIFLE_CONFIG = REPO_ROOT / "sim" / "configs" / "rifle_config.yaml"
UPPER_PREFIXES = ("waist_", "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist",
                  "L_", "R_")
M4A1_BARREL_YAW = 0.33  # rad: barrel yaw left of the torso in the tuned M4A1 hold (= -RouteSoldierCfg.aim_yaw_bias)
LEFT_PALM_SITE = (0.160, -0.024, 0.004)  # render_weapon_grasps left_palm_site (left_wrist_yaw_link frame)


def _rwg():
    spec = importlib.util.spec_from_file_location("render_weapon_grasps", REPO_ROOT / "sim/assets/render_weapon_grasps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _grip_transform(style: str, wid: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Weapon body pose in right_wrist_yaw_link (same table as render_weapon_grasps._build_g1_weapon_model)."""
    if style in ("pistol_two_hand", "pistol_foregrip"):
        return (0.165, 0.022, 0.004), (0.0, 26.0, 0.0)
    if style == "shoulder_launcher":
        return (0.164, 0.022, 0.012), (0.0, 32.0, 0.0)
    if wid == "xm29_oicw":
        return (0.148, 0.018, 0.010), (0.0, 22.0, 0.0)
    return (0.164, 0.024, 0.004), (0.0, 22.0, 0.0)


def _mat_to_quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return [round(float(v), 6) for v in q]


def solve_hold(rwg, g1_base, wid: str) -> dict:
    w = load_weapon(wid)
    specs = yaml.safe_load((w.asset_dir / "specs.yaml").read_text(encoding="utf-8"))
    import json

    manifest = json.loads((w.asset_dir / "manifest.json").read_text(encoding="utf-8"))
    m = rwg._build_g1_weapon_model(g1_base, w.asset_dir, manifest, specs, show_sites=False)
    d = mujoco.MjData(m)
    style = w.grasp_style
    stance = dict(rwg.PISTOL_STANCE if style in ("pistol_two_hand", "pistol_foregrip")
                  else rwg.LAUNCHER_STANCE if style == "shoulder_launcher" else rwg.RIFLE_STANCE)
    if wid == "beretta_93r":
        stance.update({"right_shoulder_pitch_joint": -1.00, "right_shoulder_yaw_joint": 0.42,
                       "right_elbow_joint": 0.38, "right_wrist_yaw_joint": -0.25})
    for jn, q in stance.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            d.qpos[m.jnt_qposadr[jid]] = q
    s_err = aim_err = 0.0
    if wid in rwg.SHOULDER_IK_TARGETS:
        s_err, aim_err = rwg._solve_right_arm_shoulder_ik(m, d, *rwg.SHOULDER_IK_TARGETS[wid])
    l_err = rwg._solve_left_hand_ik(m, d, weapon_id=wid)
    mujoco.mj_forward(m, d)

    angles = {}
    for j in range(m.njnt):
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if jn.startswith(UPPER_PREFIXES) and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            angles[jn] = round(float(d.qpos[m.jnt_qposadr[j]]), 4)

    wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "weapon_body")
    lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    Rw, pw = d.xmat[wb].reshape(3, 3), d.xpos[wb]
    Rl = d.xmat[lb].reshape(3, 3)
    p_palm = d.xpos[lb] + Rl @ np.array(LEFT_PALM_SITE)
    hg_pos = Rw.T @ (p_palm - pw)
    hg_R = Rw.T @ Rl
    # barrel direction in the torso frame at zero aim (the executive closes the residual on the muzzle frame)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    fwd_t = d.xmat[tb].reshape(3, 3).T @ Rw[:, 0]
    return {"angles": angles, "handguard_pos": [round(float(v), 4) for v in hg_pos], "handguard_quat": _mat_to_quat(hg_R),
            "l_err_cm": 100.0 * l_err, "stock_err_cm": 100.0 * s_err, "aim_err_deg": aim_err,
            "barrel_yaw_deg": math.degrees(math.atan2(fwd_t[1], fwd_t[0])),
            "barrel_pitch_deg": math.degrees(math.atan2(fwd_t[2], math.hypot(fwd_t[0], fwd_t[1])))}


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def firing_block(wid: str) -> dict:
    w = load_weapon(wid)
    b = w.behaviour
    proj = str(b.get("projectile", "bullet"))
    cap = float(b.get("sim_velocity_cap", 900.0))
    return {
        "weapon_id": wid,
        "rpm": w.rate_of_fire_rpm,
        "muzzle_velocity_mps": min(w.muzzle_velocity_mps, cap),
        "spread_deg": float(b.get("spread_deg", 0.07)),
        "pellets": int(b.get("pellets", 1)),
        "projectile": proj,
        "blast_radius_m": float(b.get("blast_radius_m", 0.0)),
        "max_flight_time_s": 3.0 if proj in ("rocket", "grenade") else 0.6,
        "magazine_rounds": w.magazine_capacity,
        "reload_time_s": float(b.get("reload_s", 2.0)),
        "fire_modes": w.fire_modes,
        "cycle": str(b.get("cycle", "semi")),
        **({"alt_fire": _alt_block(w)} if b.get("alt_fire") else {}),
    }


def _alt_block(w) -> dict:
    a = w.behaviour["alt_fire"]
    proj = str(a.get("projectile", "grenade"))
    return {"name": str(a.get("name", "alt")), "projectile": proj, "pellets": int(a.get("pellets", 1)),
            "rpm": float(a.get("rate_of_fire_rpm", 60)), "muzzle_velocity_mps": float(a.get("muzzle_velocity_mps", 200)),
            "spread_deg": float(a.get("spread_deg", 0.2)), "blast_radius_m": float(a.get("blast_radius_m", 0.0)),
            "max_flight_time_s": 3.0, "magazine_rounds": int(a.get("magazine_capacity", 1)),
            "reload_time_s": float(a.get("reload_s", 3.0)), "recoil_scale": float(a.get("recoil_scale", 1.0))}


def default_hold(w) -> str:
    """`m4a1`: long guns reuse the tuned M4A1 arm pose (in the combat policy's training distribution; the weapon's pistol
    grip sits where the M4A1's does). `ik`: the weapon's own solved hold (pistols, shoulder launcher) -- needs a combat
    policy trained across holds (GNDM multi-weapon fine-tune)."""
    return "m4a1" if w.grasp_style == "rifle_two_hand" else "ik"


def build(wid: str, rwg=None, g1_base=None, hold: str | None = None) -> dict:
    w = load_weapon(wid)
    hold = hold or default_hold(w)
    errs = validate(w)
    if errs:
        raise ValueError(f"{wid}: " + "; ".join(errs))
    base = yaml.safe_load(BASE_RIFLE_CONFIG.read_text(encoding="utf-8")) or {}
    rs = recoil_scale(w)
    over: dict = {"name": wid, "weapon_id": wid, "weapon_category": w.category, "grasp_style": w.grasp_style,
                  "firing": firing_block(wid), "recoil_scale": round(rs, 3)}
    report: dict = {"weapon": wid, "category": w.category, "hold": hold, "recoil_scale": round(rs, 2)}
    over["hold"] = hold
    if wid != "m4a1":
        hold_mode = hold
        hold = solve_hold(rwg, g1_base, wid)  # always written: the multi-weapon training samples these holds
        gpos, geul = _grip_transform(w.grasp_style, wid)
        pose_path = CONFIG_DIR / f"{wid}_pose.yaml"
        pose_path.write_text(yaml.safe_dump({"units": "radians", "weapon_id": wid, "grasp_style": w.grasp_style,
                                             "mass_kg": w.mass_kg, "joint_angles": hold["angles"]},
                                            sort_keys=False), encoding="utf-8")
    if wid != "m4a1" and hold_mode == "m4a1":
        over["physics"] = {"mass_kg": w.mass_kg}
    elif wid != "m4a1":
        over["pose_yaml"] = str(pose_path.relative_to(REPO_ROOT))
        over["physics"] = {"mass_kg": w.mass_kg, "grip_pos": list(gpos), "grip_euler_deg": list(geul),
                           "handguard_weld": {"left_palm_anchor": list(LEFT_PALM_SITE),
                                              "handguard_pos": hold["handguard_pos"],
                                              "handguard_quat": hold["handguard_quat"]}}
        report.update({k: round(v, 2) for k, v in hold.items() if isinstance(v, float)})
        # Executive aim geometry: the barrel at zero aim points `b` left of the torso. The M4A1 hold points
        # M4A1_BARREL_YAW left and the executive cancels it in the waist (aim_yaw_bias). Keep the waist in that same
        # range and let the body turn by the rest, so wide holds do not run the waist into its +-0.52 rad limit.
        b = math.radians(hold["barrel_yaw_deg"])
        over["executive"] = {"aim_yaw_bias": round(-M4A1_BARREL_YAW, 4),
                             "body_yaw_offset": round(b - M4A1_BARREL_YAW, 4),
                             "aim_pitch_bias": round(math.radians(hold["barrel_pitch_deg"]), 4)}
    cfg = _deep_merge(base, over)
    out = CONFIG_DIR / f"{wid}.yaml"
    head = (f"# GENERATED by `python -m sim.weapons.build_course_configs {wid}` from sim/assets/{wid}/specs.yaml,\n"
            f"# sim/weapons/profiles.yaml and sim/configs/rifle_config.yaml. Edit those, then regenerate.\n")
    out.write_text(head + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return report


def main(argv: list[str]) -> int:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    hold = None
    if "--hold" in argv:
        i = argv.index("--hold")
        hold = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    ids = argv or list_weapons()
    rwg = _rwg()
    g1_base = rwg._compile_inspire_urdf_to_mjcf_tree()
    bad = 0
    for wid in ids:
        try:
            r = build(wid, rwg, g1_base, hold)
            print("  ".join(f"{k}={v}" for k, v in r.items()), flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{wid}: FAILED {e}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
