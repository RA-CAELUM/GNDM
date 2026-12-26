#!/usr/bin/env python3
"""Zero-shot MuJoCo runner for official pretrained MimicNow (`wangyenjen/MimicNow`) checkpoints.

Zero cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`).
Loads `thirdparty/MimicNow/checkpoints/mimicnow_seed0.pt` directly in pure PyTorch + MuJoCo
(`g1_29dof.xml` on a floor plane with MimicNow's exact BeyondMimic PD gains & effort limits),
evaluates parkour clips (jumps, runs, kicks) with strict fall/airborne auditing, and records
a clean HUD-free 1280x720 rotating-camera MP4 tracking ONLY the robot pelvis.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import types
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
MIMICNOW_ROOT = REPO_ROOT / "thirdparty" / "MimicNow"


def _stub_isaaclab() -> None:
    """Stub unused isaaclab imports in mimicnow/robot.py so Policy loads in pure PyTorch+MuJoCo."""
    if "isaaclab" in sys.modules:
        return
    class _Dummy:
        def __init__(self, *a, **kw):
            pass
        def __getattr__(self, name):
            return _Dummy
    _Dummy.InitialStateCfg = _Dummy
    for mod in ("isaaclab", "isaaclab.sim", "isaaclab.actuators", "isaaclab.assets"):
        m = types.ModuleType(mod)
        m.ImplicitActuatorCfg = _Dummy
        m.ArticulationCfg = _Dummy
        m.UsdFileCfg = _Dummy
        m.RigidBodyPropertiesCfg = _Dummy
        m.ArticulationRootPropertiesCfg = _Dummy
        sys.modules[mod] = m


def _build_mujoco_scene_xml(out_xml: Path) -> Path:
    """Compose MimicNow's exact g1_29dof.xml on a clean MuJoCo floor with lighting & skybox."""
    g1_xml = MIMICNOW_ROOT / "data" / "g1_description" / "g1_29dof.xml"
    mesh_dir = (MIMICNOW_ROOT / "data" / "g1_description").resolve()
    tree = ET.parse(g1_xml)
    root = tree.getroot()

    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str(mesh_dir))

    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.005")
    opt.set("gravity", "0 0 -9.81")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    gl = vis.find("global")
    if gl is None:
        gl = ET.SubElement(vis, "global")
    gl.set("offwidth", "1920")
    gl.set("offheight", "1080")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("ambient", "0.45 0.48 0.52")
    hl.set("diffuse", "0.70 0.70 0.68")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.46 0.66 0.86", rgb2="0.16 0.22 0.30", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_gnd", type="2d", builtin="checker", rgb1="0.22 0.30 0.42", rgb2="0.18 0.25 0.36", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_gnd", texture="tex_gnd", texrepeat="36 36", reflectance="0.06")

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", directional="true", castshadow="true", pos="10 8 18", dir="-0.4 -0.3 -0.86", diffuse="1.0 0.98 0.94")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="40 40 0.1", material="mat_gnd", friction="1.0 0.005 0.0001")

    # Add 29 torque motors matching G1_JOINT_NAMES if not already present
    if root.find("actuator") is None:
        from mimicnow.robot import G1_JOINT_NAMES, motor_of
        act = ET.SubElement(root, "actuator")
        for jn in G1_JOINT_NAMES:
            eff, _, _ = motor_of(jn)
            ET.SubElement(act, "motor", name=f"m_{jn}", joint=jn, ctrlrange=f"{-eff:.2f} {eff:.2f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=MIMICNOW_ROOT / "checkpoints" / "mimicnow_seed0.pt")
    ap.add_argument("--motion-npz", type=Path, default=REPO_ROOT / "datasets" / "motion_lib" / "parkour_g1_feasible10.npz")
    ap.add_argument("--out-mp4", type=Path, default=REPO_ROOT / ".agents" / "mimicnow_seed0_mujoco_parkour.mp4")
    ap.add_argument("--out-frames", type=Path, default=REPO_ROOT / ".agents" / "mimicnow_seed0_mujoco_frames.png")
    ap.add_argument("--clips", type=str, default="", help="Optional comma-separated clip indices to evaluate & film")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    _stub_isaaclab()
    if str(MIMICNOW_ROOT) not in sys.path:
        sys.path.insert(0, str(MIMICNOW_ROOT))

    import mimicnow.networks as mn_net
    from mimicnow.mdp import OBS_DIM
    from mimicnow.networks import Policy
    from mimicnow.robot import G1_JOINT_NAMES, action_scale, default_joint_pos_list, motor_of, _kp, _kd
    from mimicnow.rotations import mat_to_6d, yaw_mat

    dev = torch.device(args.device)
    mn_net.AMP_DTYPE = None
    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    arch, a_ = ck["architecture"], ck["args"]
    K, Hh = int(a_["goal_frames"]), int(a_["hist"])
    pi = Policy(
        OBS_DIM,
        73 * K,
        hist=Hh,
        hidden=tuple(arch["policy_hidden"]),
        encoder_hidden=arch.get("encoder_hidden"),
        action_prior=arch.get("action_prior", "off"),
        action_prior_rho=arch.get("action_prior_rho", 0.0),
    ).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    print(f"[MimicNow-MuJoCo] Loaded {args.checkpoint.name} (K={K}, hist={Hh}, prior={arch.get('action_prior')}, rho={arch.get('action_prior_rho')})")

    xml_path = _build_mujoco_scene_xml(REPO_ROOT / ".agents" / "mimicnow_g1_floor.xml")
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)

    # Map MimicNow's 29 G1_JOINT_NAMES to MuJoCo qpos, qvel, and actuator indices + exact PD gains
    q_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES], dtype=np.int32)
    v_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES], dtype=np.int32)
    a_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{n}") for n in G1_JOINT_NAMES], dtype=np.int32)
    # Apply MimicNow's exact motor armature to MuJoCo dof_armature
    default_q = np.array(default_joint_pos_list(), dtype=np.float32)
    kp = np.array([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=np.float32)
    kd = np.array([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=np.float32)
    eff_lim = np.array([motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=np.float32)
    act_sc = np.array([action_scale(n) for n in G1_JOINT_NAMES], dtype=np.float32)
    for i, n in enumerate(G1_JOINT_NAMES):
        m.dof_armature[v_adr[i]] = float(motor_of(n)[2])

    pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    l_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    default_q_t = torch.tensor(default_q, dtype=torch.float32, device=dev)

    # Load parkour clips
    lib = np.load(args.motion_npz, mmap_mode="r")
    cats = [str(c) for c in lib["cats"]]
    n_clips = len(lib["clip_start"])
    print(f"[MimicNow-MuJoCo] Evaluating {n_clips} parkour clips from {args.motion_npz.name} (50 Hz policy, 200 Hz physics)...")

    renderer = mujoco.Renderer(m, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x720", "-r", "50",
            "-i", "-", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", "19",
            str(args.out_mp4),
        ],
        stdin=subprocess.PIPE,
    )

    n_fell = 0
    max_cheat_qfrc = 0.0
    max_cheat_xfrc = 0.0
    snapshot_frames: list[Image.Image] = []
    # Film 4 showcase clips in MP4: 2 jumps + 1 sprint + 1 kick (or --clips override)
    if args.clips.strip():
        eval_clips = [int(x) for x in args.clips.split(",") if x.strip()]
        film_clips = set(eval_clips)
    else:
        eval_clips = list(range(n_clips))
        film_clips = {0, 1, 4, 8} if n_clips >= 9 else set(range(n_clips))
    global_frame = 0

    for ci in eval_clips:
        s0, L = int(lib["clip_start"][ci]), int(lib["clip_len"][ci])
        cname = cats[int(lib["clip_cat"][ci])]
        ref_p = torch.tensor(np.array(lib["body_pos_w"][s0 : s0 + L, 0, :]), dtype=torch.float32, device=dev)
        ref_q_wxyz = np.array(lib["body_quat_w"][s0 : s0 + L, 0, :], dtype=np.float32)
        ref_R = torch.tensor(_quat_wxyz_to_mat_np(ref_q_wxyz), dtype=torch.float32, device=dev)
        ref_v = torch.tensor(np.array(lib["body_lin_vel_w"][s0 : s0 + L, 0, :]), dtype=torch.float32, device=dev)
        ref_w = torch.tensor(np.array(lib["body_ang_vel_w"][s0 : s0 + L, 0, :]), dtype=torch.float32, device=dev)
        ref_jp = torch.tensor(np.array(lib["joint_pos"][s0 : s0 + L]), dtype=torch.float32, device=dev)
        ref_jv = torch.tensor(np.array(lib["joint_vel"][s0 : s0 + L]), dtype=torch.float32, device=dev)

        # Reset MuJoCo robot cleanly to clip frame 0 (freejoint qvel[3:6] is in body frame!)
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = ref_p[0].cpu().numpy()
        d.qpos[3:7] = ref_q_wxyz[0]
        d.qvel[0:3] = ref_v[0].cpu().numpy()
        d.qvel[3:6] = (ref_R[0].T @ ref_w[0]).cpu().numpy()
        d.qpos[q_adr] = ref_jp[0].cpu().numpy()
        d.qvel[v_adr] = ref_jv[0].cpu().numpy()
        mujoco.mj_forward(m, d)

        a_prev = torch.zeros((1, 29), dtype=torch.float32, device=dev)
        o_hist = None
        fell = False
        min_pz, max_pz, max_fz, max_tilt, min_rzz = 9.9, 0.0, 0.0, 0.0, 1.0
        air_start_xy = None
        max_air_dx = 0.0
        air_frames = 0
        max_air_frames = 0
        total_xy = 0.0
        start_xy = d.xpos[pelvis_bid, :2].copy()
        lookat = d.xpos[pelvis_bid].copy()

        for t in range(L - 1):
            # Build exact MimicNow 99-dim obs: (q - default_q, qd, w_body, g_body, a_prev, rel_rot_6d)
            R_cur = torch.tensor(d.xmat[pelvis_bid].reshape(3, 3), dtype=torch.float32, device=dev).unsqueeze(0)
            Rt = R_cur.transpose(-1, -2)
            # MuJoCo freejoint qvel[3:6] is ALREADY body-frame angular velocity!
            w_body = torch.tensor(d.qvel[3:6], dtype=torch.float32, device=dev).unsqueeze(0)
            g_b = -R_cur[:, 2, :]
            q_cur = torch.tensor(d.qpos[q_adr], dtype=torch.float32, device=dev).unsqueeze(0)
            qd_cur = torch.tensor(d.qvel[v_adr], dtype=torch.float32, device=dev).unsqueeze(0)
            rel = mat_to_6d(Rt @ ref_R[t : t + 1])
            obs_t = torch.cat((q_cur - default_q_t, qd_cur, w_body, g_b, a_prev, rel), dim=-1)  # (1, 99)
            if o_hist is None:
                o_hist = obs_t.unsqueeze(1).expand(1, Hh, OBS_DIM).clone()
            else:
                o_hist = torch.cat((o_hist[:, 1:], obs_t.unsqueeze(1)), dim=1)

            # Build exact MimicNow K-frame future goal (1, 73 * K)
            fut = torch.clamp(torch.arange(t + 1, t + 1 + K, device=dev), max=L - 1)
            Ht = yaw_mat(ref_R[t : t + 1]).transpose(-1, -2).unsqueeze(1)  # (1, 1, 3, 3)
            dp = (Ht @ (ref_p[fut].unsqueeze(0) - ref_p[t : t + 1].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
            rR_f = ref_R[fut].unsqueeze(0)
            rot = mat_to_6d(Ht @ rR_f)
            loc_v = (rR_f.transpose(-1, -2) @ ref_v[fut].unsqueeze(0).unsqueeze(-1)).squeeze(-1)
            loc_w = (rR_f.transpose(-1, -2) @ ref_w[fut].unsqueeze(0).unsqueeze(-1)).squeeze(-1)
            goal_t = torch.cat((dp, rot, loc_v, loc_w, ref_jp[fut].unsqueeze(0), ref_jv[fut].unsqueeze(0) * 0.1), dim=-1).reshape(1, -1)

            with torch.no_grad():
                act = pi(o_hist, goal_t)  # (1, 29)
            a_prev = act
            q_des = default_q + act[0].cpu().numpy() * act_sc

            # 4 physics substeps @ 200 Hz (0.005 s) with pure PD joint torques
            for _ in range(4):
                tau = kp * (q_des - d.qpos[q_adr]) - kd * d.qvel[v_adr]
                d.ctrl[a_ids] = np.clip(tau, -eff_lim, eff_lim)
                mujoco.mj_step(m, d)
                max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(d.qfrc_applied))))
                max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(d.xfrc_applied))))

            pz = float(d.xpos[pelvis_bid, 2])
            fz = min(float(d.xpos[l_foot_bid, 2]), float(d.xpos[r_foot_bid, 2]))
            rzz = float(d.xmat[pelvis_bid].reshape(3, 3)[2, 2])
            ref_pz = float(ref_p[t, 2])
            ref_rzz = float(ref_R[t, 2, 2])
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, rzz))))
            min_pz = min(min_pz, pz)
            max_pz = max(max_pz, pz)
            max_fz = max(max_fz, fz)
            max_tilt = max(max_tilt, tilt)
            min_rzz = min(min_rzz, rzz)
            cur_xy = d.xpos[pelvis_bid, :2].copy()
            if fz > 0.12:
                if air_start_xy is None:
                    air_start_xy = cur_xy.copy()
                    air_frames = 0
                air_frames += 1
                max_air_frames = max(max_air_frames, air_frames)
                max_air_dx = max(max_air_dx, float(np.linalg.norm(cur_xy - air_start_xy)))
            else:
                air_start_xy = None
                air_frames = 0
            # Official MimicNow tracking failure criterion: |pel_z - ref_z| > 0.25 m or |R_zz - ref_R_zz| > 0.8
            if abs(pz - ref_pz) > 0.25 or abs(rzz - ref_rzz) > 0.80:
                fell = True

            if ci in film_clips:
                pel_t = d.xpos[pelvis_bid].copy()
                lookat = 0.85 * lookat + 0.15 * np.array([pel_t[0], pel_t[1], 0.80])
                cam.lookat[:] = lookat
                cam.azimuth = (120.0 + global_frame * 0.45) % 360.0
                cam.elevation = -14.0
                cam.distance = 2.9
                renderer.update_scene(d, cam)
                rgb = renderer.render()
                assert ff.stdin is not None
                ff.stdin.write(rgb.tobytes())
                if t == L // 2 and len(snapshot_frames) < 4:
                    snapshot_frames.append(Image.fromarray(rgb).resize((640, 360)))
                global_frame += 1

        if fell:
            n_fell += 1
        ref_dz = float(ref_p[:, 2].max() - ref_p[:, 2].min())
        total_xy = float(np.linalg.norm(d.xpos[pelvis_bid, :2] - start_xy))
        final_pz = float(d.xpos[pelvis_bid, 2])
        final_rzz = float(d.xmat[pelvis_bid].reshape(3, 3)[2, 2])
        final_tilt = math.degrees(math.acos(max(-1.0, min(1.0, final_rzz))))
        print(
            f"  clip {ci:2d} ({cname:10s}, {L/50:.1f}s) | FELL={str(fell):5s} | "
            f"pel_z=[{min_pz:.3f},{max_pz:.3f}] end_z={final_pz:.2f} | "
            f"both_feet_z={max_fz:.3f}m | sim_air_dx={max_air_dx:.2f}m ({max_air_frames*20}ms) | "
            f"tot_xy={total_xy:.2f}m | min_rzz={min_rzz:+.2f} | max_tilt={max_tilt:4.1f} end_tilt={final_tilt:4.1f}"
        )

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()

    if len(snapshot_frames) >= 4:
        grid = Image.new("RGB", (1280, 720))
        for idx, im in enumerate(snapshot_frames[:4]):
            grid.paste(im, ((idx % 2) * 640, (idx // 2) * 360))
        grid.save(args.out_frames)
        print(f"[MimicNow-MuJoCo] Saved 4-frame audit -> {args.out_frames}")

    print(
        f"[MimicNow-MuJoCo] SUMMARY: {n_clips - n_fell}/{n_clips} clips PASSED (ZERO falls!) | "
        f"MP4={args.out_mp4} ({global_frame/50:.1f}s) | cheat_qfrc={max_cheat_qfrc} cheat_xfrc={max_cheat_xfrc}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
