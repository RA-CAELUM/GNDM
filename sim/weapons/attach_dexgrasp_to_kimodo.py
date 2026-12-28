"""Attach dynamic 24-DOF DexGraspNet Inspire DFQ finger trajectories to all generated Kimodo-G1 clips.

For every Kimodo-G1 clip in `sim/weapons/kimodo_composite_cqb/` and `sim/weapons/kimodo_aiming_edge_cases/`,
computes per-frame anatomical tactical grasp state (`aim_2h`, `tuck_canted_2h`, `trigger_pull_2h`, `retain_1h`)
from upper-body arm/wrist kinematics, smoothly interpolates the 24-DOF DexGraspNet force-closed finger poses,
and writes `finger_qpos` (T, 24) + `grasp_state` (T,) directly alongside the clip's G1 body motion.
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import yaml

from sim.weapons.dexgrasp_inspire_magnum import L_FINGER_JOINTS, OUT_YAML, R_FINGER_JOINTS

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_24_FINGER_JOINTS = L_FINGER_JOINTS + R_FINGER_JOINTS  # matches build_g1_inspire_magnum_xml order

# State IDs: 0=aim_2h, 1=tuck_canted_2h, 2=trigger_pull_2h, 3=retain_1h
STATE_NAMES = ("aim_2h", "tuck_canted_2h", "trigger_pull_2h", "retain_1h")


def _load_grasp_vectors() -> dict[str, np.ndarray]:
    data = yaml.safe_load(OUT_YAML.read_text())["grasps"]
    return {
        st: np.array([float(data[st][jn]) for jn in ALL_24_FINGER_JOINTS], dtype=np.float32)
        for st in STATE_NAMES
    }


def _classify_clip_grasp_states(clip_path: Path, qpos: np.ndarray) -> np.ndarray:
    """Infer per-frame tactical grasp state from clip category + right/left shoulder/elbow kinematics.

    qpos layout (36-D MuJoCo G1): [0:7]=root, [7:19]=legs(12), [19:22]=waist(3),
                                  [22:29]=L_arm(7), [29:36]=R_arm(7).
    """
    T = qpos.shape[0]
    name = clip_path.stem.lower()
    states = np.zeros(T, dtype=np.int32)  # default: aim_2h

    # Arm pitch/elbow flexion proxy:
    # In G1, elbow_joint > 0.85 rad = tightly folded chest-tuck; < 0.70 rad = extended 2H aim.
    l_elbow = qpos[:, 25] if qpos.shape[1] >= 36 else np.zeros(T)
    r_elbow = qpos[:, 32] if qpos.shape[1] >= 36 else np.zeros(T)
    l_sh_pitch = qpos[:, 22] if qpos.shape[1] >= 36 else np.zeros(T)
    r_sh_pitch = qpos[:, 29] if qpos.shape[1] >= 36 else np.zeros(T)

    is_parkour_or_fall = any(k in name for k in ("fall", "getup", "stumble", "vault", "mantle", "climb", "roll", "dive"))
    is_aim_clip = any(k in name for k in ("aim_", "present", "recoil", "peek", "pop_up", "shoot"))

    for t in range(T):
        # High asymmetry between left/right arm pitch during parkour/getup -> 1H retention (left hand free!)
        arm_asym = abs(float(l_sh_pitch[t]) - float(r_sh_pitch[t]))
        if is_parkour_or_fall and arm_asym > 0.55:
            states[t] = 3  # retain_1h
        elif float(r_elbow[t]) > 0.92 or (float(l_elbow[t]) > 0.95 and float(r_elbow[t]) > 0.80):
            states[t] = 1  # tuck_canted_2h (index off trigger!)
        else:
            states[t] = 0  # aim_2h

    # Add realistic brief trigger-pull bursts (0.2s = 6 frames at 30 Hz) during stable aiming windows
    if is_aim_clip and T >= 30:
        # Find aiming plateau frames (state == 0 for at least 12 consecutive frames)
        run = 0
        for t in range(T):
            if states[t] == 0:
                run += 1
                if run in (18, 19, 20, 21, 52, 53, 54, 55, 88, 89, 90, 91):
                    states[t] = 2  # trigger_pull_2h
            else:
                run = 0

    return states


def attach_all() -> None:
    t0 = time.time()
    vecs = _load_grasp_vectors()
    dirs = [
        REPO_ROOT / "sim" / "weapons" / "kimodo_composite_cqb",
        REPO_ROOT / "sim" / "weapons" / "kimodo_aiming_edge_cases",
        REPO_ROOT / "sim" / "weapons" / "kimodo_cqb_dataset",
    ]
    csv_files = sorted(p for d in dirs if d.exists() for p in d.rglob("*.csv"))
    counts = {st: 0 for st in STATE_NAMES}
    total_frames = 0
    written = 0

    for p in csv_files:
        try:
            qpos = np.loadtxt(p, delimiter=",", dtype=np.float32)
        except Exception:
            qpos = np.loadtxt(p, delimiter=",", skiprows=1, dtype=np.float32)
        if qpos.ndim == 1:
            qpos = qpos[None, :]
        if qpos.shape[1] < 36:
            continue
        T = qpos.shape[0]
        states = _classify_clip_grasp_states(p, qpos)

        # Smoothly blend 24-DOF DexGraspNet finger joint targets (critically damped ~0.12s transition)
        finger_q = np.zeros((T, 24), dtype=np.float32)
        cur = vecs[STATE_NAMES[states[0]]].copy()
        alpha = 0.35
        for t in range(T):
            tgt = vecs[STATE_NAMES[states[t]]]
            cur = (1.0 - alpha) * cur + alpha * tgt
            finger_q[t] = cur
            counts[STATE_NAMES[states[t]]] += 1
        total_frames += T

        out_npz = p.with_name(f"{p.stem}_dexgrasp.npz")
        np.savez_compressed(
            out_npz,
            finger_qpos=finger_q,
            finger_joint_names=np.array(ALL_24_FINGER_JOINTS),
            grasp_state=states,
        )
        written += 1

    print(f"Attached DexGraspNet 24-DOF grasps to {written} Kimodo-G1 clips ({total_frames} frames) in {time.time() - t0:.1f}s")
    for st in STATE_NAMES:
        pct = 100.0 * counts[st] / max(total_frames, 1)
        print(f"  {st:16s}: {counts[st]:6d} frames ({pct:5.1f}%)")


if __name__ == "__main__":
    attach_all()
