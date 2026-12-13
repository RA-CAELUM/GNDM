#!/usr/bin/env python3
"""Interactive MuJoCo Viewer posing tool for Unitree G1 + welded M4A1 rifle.

Opens MuJoCo Viewer with the right-hand "Control" panel enabled so you can
manually drag joint-angle sliders (radians) to dial in a rifle grasp & stance,
then export the exact joint angles to terminal + YAML.

Viewer hotkeys:
  P  -> Print & save current joint angles to `sim/configs/rifle_stance_pose.yaml`
  R  -> Reset to initial `rifle_stance` keyframe
  0  -> Reset all joints to 0.0 (neutral standing)
  G  -> Toggle right-hand finger grasp curl (closed <-> open)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML = REPO_ROOT / "sim" / "mjcf" / "scenes" / "g1_rifle_pose.xml"
DEFAULT_SAVE = REPO_ROOT / "sim" / "configs" / "rifle_stance_pose.yaml"

RIGHT_HAND_CLOSED: dict[str, float] = {
    "R_thumb_proximal_yaw_joint": 0.95,
    "R_thumb_proximal_pitch_joint": 0.35,
    "R_thumb_intermediate_joint": 0.40,
    "R_thumb_distal_joint": 0.45,
    "R_index_proximal_joint": 0.45,
    "R_index_intermediate_joint": 0.55,
    "R_middle_proximal_joint": 1.15,
    "R_middle_intermediate_joint": 1.25,
    "R_ring_proximal_joint": 1.25,
    "R_ring_intermediate_joint": 1.30,
    "R_pinky_proximal_joint": 1.25,
    "R_pinky_intermediate_joint": 1.30,
}

LEFT_HAND_CLOSED: dict[str, float] = {
    "L_thumb_proximal_yaw_joint": 0.85,
    "L_thumb_proximal_pitch_joint": 0.30,
    "L_thumb_intermediate_joint": 0.35,
    "L_thumb_distal_joint": 0.40,
    "L_index_proximal_joint": 0.95,
    "L_index_intermediate_joint": 0.95,
    "L_middle_proximal_joint": 1.00,
    "L_middle_intermediate_joint": 1.00,
    "L_ring_proximal_joint": 1.00,
    "L_ring_intermediate_joint": 1.00,
    "L_pinky_proximal_joint": 0.95,
    "L_pinky_intermediate_joint": 0.95,
}


def _group_joints(model: mujoco.MjModel, qpos: np.ndarray) -> dict[str, dict[str, float]]:
    groups: dict[str, dict[str, float]] = {
        "waist": {},
        "right_arm": {},
        "right_hand": {},
        "left_arm": {},
        "left_hand": {},
        "legs": {},
    }
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        qaddr = model.jnt_qposadr[jid]
        val = round(float(qpos[qaddr]), 4)
        if jname.startswith("waist_"):
            groups["waist"][jname] = val
        elif any(k in jname for k in ("hip", "knee", "ankle")):
            groups["legs"][jname] = val
        elif jname.startswith(("R_", "right_hand_")):
            groups["right_hand"][jname] = val
        elif jname.startswith("right_"):
            groups["right_arm"][jname] = val
        elif jname.startswith(("L_", "left_hand_")):
            groups["left_hand"][jname] = val
        elif jname.startswith("left_"):
            groups["left_arm"][jname] = val
        else:
            groups["legs"][jname] = val
    return groups


def dump_pose(model: mujoco.MjModel, data: mujoco.MjData, save_path: Path) -> None:
    groups = _group_joints(model, data.qpos)
    flat_rad = {k: v for g in groups.values() for k, v in g.items()}

    # Useful alignment metrics: left palm <-> foregrip, buttstock <-> right shoulder
    mujoco.mj_forward(model, data)
    lp = data.site("left_palm_site").xpos
    fg = data.site("rifle_foregrip_site").xpos
    lp_fg_dist = float(np.linalg.norm(lp - fg))

    print("\n" + "=" * 70)
    print(" UNITREE G1 RIFLE STANCE JOINT ANGLES (radians | degrees)")
    print("=" * 70)
    for gname in ("waist", "right_arm", "right_hand", "left_arm", "left_hand"):
        print(f"\n[{gname}]")
        for jname, rad in groups[gname].items():
            print(f"  {jname:30s}: {rad:+8.4f} rad  ({np.rad2deg(rad):+7.2f} deg)")
    print(f"\n[alignment] left_palm <-> rifle_foregrip distance: {lp_fg_dist * 100:.1f} cm")

    payload = {
        "units": "radians",
        "groups": groups,
        "joint_angles": flat_rad,
        "qpos": [round(float(x), 5) for x in data.qpos],
        "alignment": {
            "left_palm_to_foregrip_m": round(lp_fg_dist, 4),
        },
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"[OK] Saved pose to {save_path}")
    print("=" * 70 + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive MuJoCo posing tool for G1 + welded M4A1 rifle.")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML, help="Path to g1_rifle_pose.xml")
    parser.add_argument("--save", type=Path, default=DEFAULT_SAVE, help="YAML file written when pressing P")
    parser.add_argument("--load", type=Path, default=None, help="Optional saved YAML pose to load on startup")
    args = parser.parse_args()

    if not args.xml.exists():
        raise FileNotFoundError(f"Scene not found: {args.xml}. Run `python sim/mjcf/build_g1_rifle_pose.py` first.")

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    # Map actuator name -> ctrl index for quick finger toggling
    act_name_to_id = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(model.nu)
    }

    # Initialize from saved YAML or built-in `rifle_stance` keyframe
    if args.load and args.load.exists():
        saved = yaml.safe_load(args.load.read_text(encoding="utf-8"))
        q = np.asarray(saved["qpos"], dtype=float)
        data.qpos[:] = q
        data.ctrl[:] = q
        print(f"[INFO] Loaded saved pose from {args.load}")
    else:
        mujoco.mj_resetDataKeyframe(model, data, 0)  # rifle_stance
    mujoco.mj_forward(model, data)

    state = {"dump": False, "reset_stance": False, "reset_zero": False, "toggle_grip": False, "grip_closed": True}

    def on_key(keycode: int) -> None:
        if keycode == glfw.KEY_P:
            state["dump"] = True
        elif keycode == glfw.KEY_R:
            state["reset_stance"] = True
        elif keycode == glfw.KEY_0:
            state["reset_zero"] = True
        elif keycode == glfw.KEY_G:
            state["toggle_grip"] = True

    print("=" * 70)
    print(" Unitree G1 + Welded M4A1 Rifle Posing Studio (MuJoCo Viewer)")
    print("----------------------------------------------------------------------")
    print("  • Expand 'Control' in the right sidebar to drag ANY joint slider (rad)")
    print("  • Cyan dots = left palm & rifle foregrip | Yellow = stock | Red = muzzle")
    print("  • Press [P] in viewer -> print & save pose to sim/configs/rifle_stance_pose.yaml")
    print("  • Press [R] -> reset to rifle_stance  |  [0] -> zero pose")
    print("  • Press [G] -> toggle right-hand finger grasp curl")
    print("=" * 70, flush=True)

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=on_key,
        show_left_ui=False,
        show_right_ui=True,
    ) as viewer:
        viewer.cam.lookat[:] = [0.20, -0.05, 0.95]
        viewer.cam.distance = 1.45
        viewer.cam.elevation = -14.0
        viewer.cam.azimuth = 135.0

        while viewer.is_running():
            if state["reset_stance"]:
                state["reset_stance"] = False
                mujoco.mj_resetDataKeyframe(model, data, 0)
                state["grip_closed"] = True
                print("[INFO] Reset to rifle_stance keyframe", flush=True)
            if state["reset_zero"]:
                state["reset_zero"] = False
                mujoco.mj_resetDataKeyframe(model, data, 1)
                state["grip_closed"] = False
                print("[INFO] Reset to zero pose", flush=True)
            if state["toggle_grip"]:
                state["toggle_grip"] = False
                state["grip_closed"] = not state["grip_closed"]
                for jname, closed_val in {**RIGHT_HAND_CLOSED, **LEFT_HAND_CLOSED}.items():
                    aname = jname.replace("_joint", "")
                    if aname in act_name_to_id:
                        data.ctrl[act_name_to_id[aname]] = closed_val if state["grip_closed"] else 0.0
                print(f"[INFO] Both hands grip {'CLOSED' if state['grip_closed'] else 'OPEN'}", flush=True)
            if state["dump"]:
                state["dump"] = False
                dump_pose(model, data, args.save)

            # Directly track ctrl sliders cleanly (kinematic + damped position step)
            for _ in range(4):
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.015)

    # Always dump final pose on exit so work is never lost
    dump_pose(model, data, args.save)


if __name__ == "__main__":
    main()
