"""Extract per-frame world positions of the key Mixamo bones from FBX files (run with .venv_mocap: headless bpy).

  .venv_mocap/bin/python training/scripts/mocap/fbx_extract.py datasets/mixamo/raw datasets/mixamo/joints

Writes one <clip>.npz per FBX: fps (float), bones (B,) names without the "mixamorig:" prefix, pos (T, B, 3) in
metres, Blender world frame (Z up). Clips with no animation (e.g. the bare character file) are skipped.
"""
from __future__ import annotations

import os
import sys

import bpy
import numpy as np

BONES = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End",
         "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle1",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandMiddle1",
         "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase", "LeftToe_End",
         "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase", "RightToe_End")


def extract(fbx: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx, automatic_bone_orientation=False)
    arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not arms:
        return None
    arm = arms[0]
    if arm.animation_data is None or arm.animation_data.action is None:
        return None
    act = arm.animation_data.action
    f0, f1 = (int(round(v)) for v in act.frame_range)
    if f1 - f0 < 2:
        return None
    sc = bpy.context.scene
    fps = sc.render.fps / sc.render.fps_base
    by_short = {pb.name.split(":")[-1]: pb for pb in arm.pose.bones}
    names = [b for b in BONES if b in by_short]
    missing = [b for b in BONES if b not in by_short]
    pos = np.zeros((f1 - f0 + 1, len(names), 3))
    for i, f in enumerate(range(f0, f1 + 1)):
        sc.frame_set(f)
        mw = arm.matrix_world
        for j, b in enumerate(names):
            pos[i, j] = np.array(mw @ by_short[b].head)
    return fps, names, pos, missing


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for fn in sorted(os.listdir(src)):
        if not fn.lower().endswith(".fbx"):
            continue
        r = extract(os.path.join(src, fn))
        if r is None:
            print(f"[fbx] {fn}: no animation, skipped")
            continue
        fps, names, pos, missing = r
        np.savez(os.path.join(dst, fn[:-4] + ".npz"), fps=np.float64(fps), bones=np.array(names), pos=pos)
        hip_h = float(np.median(pos[:, names.index("Hips"), 2]))
        print(f"[fbx] {fn}: {pos.shape[0]} frames @ {fps:.0f} fps, hips height {hip_h:.2f} m"
              + (f", missing {missing}" if missing else ""))


if __name__ == "__main__":
    main()
