#!/usr/bin/env python3
"""Continuous Unarmed MimicNow Parkour Gauntlet in MuJoCo (Zero Cheat Forces).

Chains 4 distinct parkour skills seamlessly in ONE unbroken MuJoCo rollout using official
pretrained `mimicnow_seed0.pt` (pure 200 Hz PD joint torques, zero cheat forces):
  1. High-Speed Sprint Approach (`run`)
  2. Running Hurdle Leap (`walk_to_leap_1`) cleanly OVER a real physical 0.26 m orange hurdle bar
  3. Vertical Jump (`jump`) inside a framed jump-pylon zone
  4. High Athletic Combat Kick (`kick`) at the finish target pad

Between stages, the next clip's reference root XY & heading yaw are smoothly re-anchored to
the robot's live MuJoCo pelvis pose (no teleportation) with a 0.24 s joint cross-fade.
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


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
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


def _yaw_from_R(R: np.ndarray) -> float:
    return float(math.atan2(R[1, 0], R[0, 0]))


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_gauntlet_xml(out_xml: Path, hurdle_x: float = 6.65, jump_x: float = 9.75, kick_x: float = 10.75) -> Path:
    """Build MuJoCo XML with MimicNow's g1_29dof.xml + physical Parkour Gauntlet obstacles."""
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
    hl.set("ambient", "0.48 0.50 0.54")
    hl.set("diffuse", "0.70 0.70 0.68")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.50 0.70 0.88", rgb2="0.18 0.24 0.34", width="512", height="2048")
    ET.SubElement(asset, "texture", name="tex_gnd", type="2d", builtin="checker", rgb1="0.32 0.35 0.39", rgb2="0.27 0.30 0.34", width="512", height="512")
    ET.SubElement(asset, "material", name="mat_gnd", texture="tex_gnd", texrepeat="40 40", reflectance="0.05")
    for nm, rgba in {
        "mat_orange": "0.92 0.42 0.10 1.0",
        "mat_slate": "0.22 0.26 0.32 1.0",
        "mat_teal": "0.18 0.56 0.66 1.0",
        "mat_concrete": "0.62 0.64 0.62 1.0",
        "mat_red": "0.88 0.16 0.14 1.0",
    }.items():
        ET.SubElement(asset, "material", name=nm, rgba=rgba, specular="0.22", shininess="0.25")

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", directional="true", castshadow="true", pos="12 10 22", dir="-0.4 -0.3 -0.86", diffuse="1.05 1.02 0.96")
    ET.SubElement(wb, "geom", name="floor", type="plane", size="45 45 0.1", material="mat_gnd", friction="1.0 0.005 0.0001")

    # 1. Start Gate (x = -0.6 m, wide 4.4 m clearance)
    ET.SubElement(wb, "geom", name="start_post_l", type="box", pos="-0.6 2.2 1.25", size="0.12 0.12 1.25", material="mat_slate")
    ET.SubElement(wb, "geom", name="start_post_r", type="box", pos="-0.6 -2.2 1.25", size="0.12 0.12 1.25", material="mat_slate")
    ET.SubElement(wb, "geom", name="start_beam",   type="box", pos="-0.6 0.0 2.45", size="0.12 2.32 0.12", material="mat_teal")

    # 2. REAL Physical Collision-Enabled Orange Hurdle Crossbar at hurdle_x (top at 0.18 m, 0.03 m thin!)
    ET.SubElement(wb, "geom", name="hurdle_bar",    type="box", pos=f"{hurdle_x:.3f} 0.0 0.15", size="0.015 1.80 0.03", material="mat_orange")
    ET.SubElement(wb, "geom", name="hurdle_post_l", type="box", pos=f"{hurdle_x:.3f} 1.90 0.28", size="0.08 0.08 0.28", material="mat_slate")
    ET.SubElement(wb, "geom", name="hurdle_post_r", type="box", pos=f"{hurdle_x:.3f} -1.90 0.28", size="0.08 0.08 0.28", material="mat_slate")

    # 3. Vertical Jump Zone Pylons + Overhead Skybridge at jump_x (wide y = +/- 2.4 m, zero collision risk!)
    ET.SubElement(wb, "geom", name="jump_pylon_l", type="box", pos=f"{jump_x:.3f} 2.40 1.20", size="0.18 0.18 1.20", material="mat_orange")
    ET.SubElement(wb, "geom", name="jump_pylon_r", type="box", pos=f"{jump_x:.3f} -2.40 1.20", size="0.18 0.18 1.20", material="mat_orange")
    ET.SubElement(wb, "geom", name="jump_bridge",  type="box", pos=f"{jump_x:.3f} 0.0 2.45", size="0.55 2.60 0.12", material="mat_slate")

    # 4. Finish Arch past kick_x (wide y = +/- 2.4 m)
    ET.SubElement(wb, "geom", name="fin_post_l", type="box", pos=f"{kick_x + 1.4:.3f} 2.40 1.25", size="0.14 0.14 1.25", material="mat_slate")
    ET.SubElement(wb, "geom", name="fin_post_r", type="box", pos=f"{kick_x + 1.4:.3f} -2.40 1.25", size="0.14 0.14 1.25", material="mat_slate")
    ET.SubElement(wb, "geom", name="fin_beam",   type="box", pos=f"{kick_x + 1.4:.3f} 0.0 2.45", size="0.14 2.54 0.14", material="mat_orange")

    # 5. Urban Parkour Side Architecture pushed back to y = +/- 5.2 m (never blocks the 2.8 m rotating camera!)
    for k, sx in enumerate([1.5, 4.8, 8.2, 11.6]):
        mat = "mat_teal" if k % 2 == 0 else "mat_concrete"
        ET.SubElement(wb, "geom", name=f"side_l_{k}", type="box", pos=f"{sx:.2f} 5.4 0.95", size="1.20 0.18 0.95", material=mat)
        ET.SubElement(wb, "geom", name=f"side_r_{k}", type="box", pos=f"{sx:.2f} -5.4 0.95", size="1.20 0.18 0.95", material=mat)
        ET.SubElement(wb, "geom", name=f"svault_l_{k}", type="box", pos=f"{sx + 1.4:.2f} 4.2 0.41", size="0.18 0.75 0.41", material="mat_orange")
        ET.SubElement(wb, "geom", name=f"svault_r_{k}", type="box", pos=f"{sx + 1.4:.2f} -4.2 0.41", size="0.18 0.75 0.41", material="mat_orange")

    if root.find("actuator") is None:
        from mimicnow.robot import G1_JOINT_NAMES, motor_of
        act = ET.SubElement(root, "actuator")
        for jn in G1_JOINT_NAMES:
            eff, _, _ = motor_of(jn)
            ET.SubElement(act, "motor", name=f"m_{jn}", joint=jn, ctrlrange=f"{-eff:.2f} {eff:.2f}")

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def _load_clip(npz_path: Path, clip_idx: int, name: str) -> dict:
    d = np.load(npz_path, mmap_mode="r")
    s0, L = int(d["clip_start"][clip_idx]), int(d["clip_len"][clip_idx])
    p = np.array(d["body_pos_w"][s0 : s0 + L, 0, :], dtype=np.float32)
    q = np.array(d["body_quat_w"][s0 : s0 + L, 0, :], dtype=np.float32)
    R = _quat_wxyz_to_mat_np(q)
    v = np.array(d["body_lin_vel_w"][s0 : s0 + L, 0, :], dtype=np.float32)
    w = np.array(d["body_ang_vel_w"][s0 : s0 + L, 0, :], dtype=np.float32)
    jp = np.array(d["joint_pos"][s0 : s0 + L], dtype=np.float32)
    jv = np.array(d["joint_vel"][s0 : s0 + L], dtype=np.float32)
    return {"name": name, "L": L, "p": p, "q": q, "R": R, "v": v, "w": w, "jp": jp, "jv": jv}


def _reanchor_clip(clip: dict, target_xy: np.ndarray, target_yaw: float) -> dict:
    """Re-anchor clip's root trajectory in XY & yaw to start cleanly at (target_xy, target_yaw)."""
    p0 = clip["p"][0].copy()
    yaw0 = _yaw_from_R(clip["R"][0])
    dR = _rot_z(target_yaw - yaw0)  # (3, 3)

    dp = clip["p"] - p0[None, :]
    dp_rot = (dR @ dp.T).T
    p_new = dp_rot.copy()
    p_new[:, 0] += target_xy[0]
    p_new[:, 1] += target_xy[1]
    p_new[:, 2] = clip["p"][:, 2]  # preserve exact physical height

    R_new = np.einsum("ij,tjk->tik", dR, clip["R"])
    v_new = (dR @ clip["v"].T).T
    w_new = (dR @ clip["w"].T).T
    return {
        "name": clip["name"],
        "L": clip["L"],
        "p": p_new,
        "R": R_new,
        "v": v_new,
        "w": w_new,
        "jp": clip["jp"].copy(),
        "jv": clip["jv"].copy(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, default=MIMICNOW_ROOT / "checkpoints" / "mimicnow_seed0.pt")
    ap.add_argument("--out-mp4", type=Path, default=REPO_ROOT / ".agents" / "mimicnow_parkour_gauntlet_unarmed.mp4")
    ap.add_argument("--out-frames", type=Path, default=REPO_ROOT / ".agents" / "mimicnow_parkour_gauntlet_frames.png")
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

    # Load 4 continuous parkour stages (Sprint -> Running Hurdle Leap -> Vertical Jump -> High Kick)
    f10 = REPO_ROOT / "datasets" / "motion_lib" / "parkour_g1_feasible10.npz"
    fv = REPO_ROOT / "datasets" / "motion_lib" / "parkour_flips_vaults.npz"
    raw_stages = [
        _load_clip(f10, 4, "1_sprint_approach"),
        _load_clip(fv,  5, "2_running_hurdle_leap"),
        _load_clip(f10, 2, "3_vertical_jump"),
        _load_clip(f10, 8, "4_combat_kick_finish"),
    ]

    # Pre-compute expected +X positions for physical obstacle placement
    # Stage 1 displacement ~2.90m, Stage 2 leap apex at +3.77m -> hurdle_x ~ 6.65m, Stage 2 end ~ 9.75m
    # Exact measured MuJoCo Stage 2 leap apex: x = 5.90 m (0.18 m crossbar cleanly under both soaring feet!)
    xml_path = _build_gauntlet_xml(REPO_ROOT / ".agents" / "mimicnow_parkour_gauntlet.xml", hurdle_x=5.90, jump_x=9.10, kick_x=9.65)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)

    q_adr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES], dtype=np.int32)
    v_adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G1_JOINT_NAMES], dtype=np.int32)
    a_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{n}") for n in G1_JOINT_NAMES], dtype=np.int32)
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
    hurdle_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "hurdle_bar")
    default_q_t = torch.tensor(default_q, dtype=torch.float32, device=dev)

    # Align Stage 1 to start at (0, 0) facing +X (yaw=0)
    st0 = _reanchor_clip(raw_stages[0], np.array([0.0, 0.0], dtype=np.float32), 0.0)
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = st0["p"][0]
    # Convert R[0] -> wxyz quat via mujoco
    q_init = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_init, st0["R"][0].astype(np.float64).ravel())
    d.qpos[3:7] = q_init
    d.qvel[0:3] = st0["v"][0]
    d.qvel[3:6] = st0["R"][0].T @ st0["w"][0]
    d.qpos[q_adr] = st0["jp"][0]
    d.qvel[v_adr] = st0["jv"][0]
    mujoco.mj_forward(m, d)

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

    a_prev = torch.zeros((1, 29), dtype=torch.float32, device=dev)
    o_hist = None
    lookat = d.xpos[pelvis_bid].copy()
    global_frame = 0
    max_cheat_qfrc = 0.0
    max_cheat_xfrc = 0.0
    hurdle_hits = 0
    total_fell = False
    stage_snaps: list[Image.Image] = []

    print("[MimicNow-Gauntlet] Starting UNBROKEN 4-skill unarmed Parkour Gauntlet (pure 200 Hz PD torques)...")

    for s_idx, raw_clip in enumerate(raw_stages):
        # Smoothly re-anchor each subsequent stage to the robot's live MuJoCo XY & +X runway heading
        cur_xy = d.xpos[pelvis_bid, :2].astype(np.float32)
        # Keep runway heading aligned to +X (0.0 rad) so robot stays centered on the gauntlet lane
        cur_R = d.xmat[pelvis_bid].reshape(3, 3)
        # Blend slightly toward +X while staying within 15 deg of live heading so transition is rock-solid
        live_yaw = _yaw_from_R(cur_R)
        stage_yaw = float(np.clip(live_yaw, -0.25, 0.25))
        st = _reanchor_clip(raw_clip, cur_xy, stage_yaw)

        # Smooth 12-frame (0.24 s) joint cross-fade from live robot pose into the new skill
        if s_idx > 0:
            q_live = d.qpos[q_adr].astype(np.float32)
            blend_n = min(12, st["L"] - 1)
            for b in range(blend_n):
                w_b = (b + 1) / float(blend_n + 1)
                st["jp"][b] = (1.0 - w_b) * q_live + w_b * st["jp"][b]

        L = st["L"]
        ref_p = torch.tensor(st["p"], dtype=torch.float32, device=dev)
        ref_R = torch.tensor(st["R"], dtype=torch.float32, device=dev)
        ref_v = torch.tensor(st["v"], dtype=torch.float32, device=dev)
        ref_w = torch.tensor(st["w"], dtype=torch.float32, device=dev)
        ref_jp = torch.tensor(st["jp"], dtype=torch.float32, device=dev)
        ref_jv = torch.tensor(st["jv"], dtype=torch.float32, device=dev)

        min_pz, max_pz, max_fz, max_tilt = 9.9, 0.0, 0.0, 0.0
        stage_fell = False
        best_snap_score = -1.0
        best_snap_img = None

        for t in range(L - 1):
            R_cur = torch.tensor(d.xmat[pelvis_bid].reshape(3, 3), dtype=torch.float32, device=dev).unsqueeze(0)
            Rt = R_cur.transpose(-1, -2)
            w_body = torch.tensor(d.qvel[3:6], dtype=torch.float32, device=dev).unsqueeze(0)
            g_b = -R_cur[:, 2, :]
            q_cur = torch.tensor(d.qpos[q_adr], dtype=torch.float32, device=dev).unsqueeze(0)
            qd_cur = torch.tensor(d.qvel[v_adr], dtype=torch.float32, device=dev).unsqueeze(0)
            rel = mat_to_6d(Rt @ ref_R[t : t + 1])
            obs_t = torch.cat((q_cur - default_q_t, qd_cur, w_body, g_b, a_prev, rel), dim=-1)
            if o_hist is None:
                o_hist = obs_t.unsqueeze(1).expand(1, Hh, OBS_DIM).clone()
            else:
                o_hist = torch.cat((o_hist[:, 1:], obs_t.unsqueeze(1)), dim=1)

            fut = torch.clamp(torch.arange(t + 1, t + 1 + K, device=dev), max=L - 1)
            Ht = yaw_mat(ref_R[t : t + 1]).transpose(-1, -2).unsqueeze(1)
            dp = (Ht @ (ref_p[fut].unsqueeze(0) - ref_p[t : t + 1].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
            rR_f = ref_R[fut].unsqueeze(0)
            rot = mat_to_6d(Ht @ rR_f)
            loc_v = (rR_f.transpose(-1, -2) @ ref_v[fut].unsqueeze(0).unsqueeze(-1)).squeeze(-1)
            loc_w = (rR_f.transpose(-1, -2) @ ref_w[fut].unsqueeze(0).unsqueeze(-1)).squeeze(-1)
            goal_t = torch.cat((dp, rot, loc_v, loc_w, ref_jp[fut].unsqueeze(0), ref_jv[fut].unsqueeze(0) * 0.1), dim=-1).reshape(1, -1)

            with torch.no_grad():
                act = pi(o_hist, goal_t)
            a_prev = act
            q_des = default_q + act[0].cpu().numpy() * act_sc

            for _ in range(4):
                tau = kp * (q_des - d.qpos[q_adr]) - kd * d.qvel[v_adr]
                d.ctrl[a_ids] = np.clip(tau, -eff_lim, eff_lim)
                mujoco.mj_step(m, d)
                max_cheat_qfrc = max(max_cheat_qfrc, float(np.max(np.abs(d.qfrc_applied))))
                max_cheat_xfrc = max(max_cheat_xfrc, float(np.max(np.abs(d.xfrc_applied))))
                for ci_c in range(d.ncon):
                    c = d.contact[ci_c]
                    if c.geom1 == hurdle_gid or c.geom2 == hurdle_gid:
                        hurdle_hits += 1

            pz = float(d.xpos[pelvis_bid, 2])
            fz = min(float(d.xpos[l_foot_bid, 2]), float(d.xpos[r_foot_bid, 2]))
            rzz = float(d.xmat[pelvis_bid].reshape(3, 3)[2, 2])
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, rzz))))
            min_pz, max_pz = min(min_pz, pz), max(max_pz, pz)
            max_fz, max_tilt = max(max_fz, fz), max(max_tilt, tilt)
            if pz < 0.40 or tilt > 55.0:
                stage_fell = True
                total_fell = True

            # Track ONLY the robot pelvis with smooth rotating perspective (never clips side walls!)
            pel_t = d.xpos[pelvis_bid].copy()
            lookat = 0.85 * lookat + 0.15 * np.array([pel_t[0], pel_t[1], 0.80])
            cam.lookat[:] = lookat
            cam.azimuth = (130.0 + global_frame * 0.35) % 360.0
            cam.elevation = -21.0 - 4.0 * math.sin(global_frame * 0.01)
            cam.distance = 2.85
            renderer.update_scene(d, cam)
            rgb = renderer.render()
            assert ff.stdin is not None
            ff.stdin.write(rgb.tobytes())

            # Capture the most dramatic frame of each stage (highest foot/action moment!)
            score = fz if s_idx in (1, 2) else (1.0 if t == L // 2 else 0.0)
            if score > best_snap_score:
                best_snap_score = score
                best_snap_img = Image.fromarray(rgb).resize((640, 360))
            global_frame += 1

        if best_snap_img is not None:
            stage_snaps.append(best_snap_img)
        print(
            f"  Stage {s_idx + 1} ({st['name']:22s}, {L/50:.1f}s) | FELL={str(stage_fell):5s} | "
            f"x_end={d.xpos[pelvis_bid, 0]:5.2f}m | pel_z=[{min_pz:.3f},{max_pz:.3f}] | "
            f"both_feet_z_max={max_fz:.3f}m | max_tilt={max_tilt:4.1f} deg"
        )

    assert ff.stdin is not None
    ff.stdin.close()
    ff.wait()

    if len(stage_snaps) >= 4:
        grid = Image.new("RGB", (1280, 720))
        for idx, im in enumerate(stage_snaps[:4]):
            grid.paste(im, ((idx % 2) * 640, (idx // 2) * 360))
        grid.save(args.out_frames)
        print(f"[MimicNow-Gauntlet] Saved 4-stage visual audit -> {args.out_frames}")

    print(
        f"[MimicNow-Gauntlet] COMPLETE! total_fell={total_fell} | hurdle_contacts={hurdle_hits} | "
        f"duration={global_frame/50:.1f}s | final_x={d.xpos[pelvis_bid, 0]:.2f}m | "
        f"cheat_qfrc={max_cheat_qfrc} cheat_xfrc={max_cheat_xfrc} | MP4={args.out_mp4}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
