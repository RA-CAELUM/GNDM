"""Retarget extracted Mixamo bone positions (fbx_extract.py) to the 29-DOF Unitree G1 with damped least-squares IK.

  .venv_train/bin/python training/scripts/mocap/retarget_g1.py datasets/mixamo/joints datasets/mixamo_g1 [--preview DIR]

Output: one CSV per clip in the LAFAN1-G1 layout used by gndm_train.mdp.amp_style (30 FPS, 36 columns: root xyz,
root quat x y z w, 29 joints in CSV_JOINTS order) + manifest.json (frames, fit errors, joint-limit hits).

Method (per frame, warm-started from the previous frame):
  * pelvis position = human hips * s (s = G1 leg length / human leg length), pelvis + torso orientation from the
    hip / shoulder lines and the spine;
  * limbs by DIRECTION: knee = G1 hip + u(thigh) * G1 thigh length, ankle = knee + u(shin) * shin length, toe from the
    foot vector (pitch-calibrated on contact frames); elbow / wrist the same from the G1 shoulder;
  * joint limits clamped every iteration; afterwards the clip is shifted so its feet touch z = 0.
Kinematic only (no dynamics): a style prior for AMP, like the LAFAN1 G1 data.
"""
from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

G1_XML = os.path.join(os.path.dirname(mujoco.__file__), "..", "mjlab", "asset_zoo", "robots", "unitree_g1", "xmls",
                      "g1.xml")
CSV_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
SOLE_Z = -0.035                       # foot capsules: centre z -0.025, radius 0.01 (ankle_roll frame)
TOE_LOCAL = np.array([0.13, 0.0, SOLE_Z])
HEEL_LOCAL = np.array([-0.05, 0.0, SOLE_Z])
OUT_FPS = 30.0
# Retargeted (kept for later), but marked "train": false in manifest.json so AMP/style configs skip them.
NO_TRAIN = {
    "hit_reaction": "damage-taking reaction: not a behaviour the policy should imitate",
    "reloading": "reload deferred to a future manipulation skill",
}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _frame(y_vec: np.ndarray, up_vec: np.ndarray) -> np.ndarray:
    """Rotation (columns x fwd, y left, z up) from a left-pointing lateral vector and an approximate up vector."""
    y = _unit(y_vec)
    z = _unit(up_vec - (up_vec @ y) * y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def _rot_err(R_t: np.ndarray, R_c: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R_t @ R_c.T).reshape(-1))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class G1Retargeter:
    def __init__(self, xml: str = G1_XML):
        self.m = mujoco.MjModel.from_xml_path(os.path.abspath(xml))
        self.d = mujoco.MjData(self.m)
        m = self.m
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.b = {k: bid(k) for k in ("pelvis", "torso_link",
                                      "left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link",
                                      "right_hip_pitch_link", "right_knee_link", "right_ankle_roll_link",
                                      "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_roll_link",
                                      "right_shoulder_pitch_link", "right_elbow_link", "right_wrist_roll_link")}
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in CSV_JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.lo = m.jnt_range[jid, 0]
        self.hi = m.jnt_range[jid, 1]
        mujoco.mj_resetData(m, self.d)
        mujoco.mj_forward(m, self.d)
        x = lambda k: self.d.xpos[self.b[k]].copy()  # noqa: E731
        self.L = {}
        for s in ("left", "right"):
            self.L[f"{s}_thigh"] = np.linalg.norm(x(f"{s}_knee_link") - x(f"{s}_hip_pitch_link"))
            self.L[f"{s}_shin"] = np.linalg.norm(x(f"{s}_ankle_roll_link") - x(f"{s}_knee_link"))
            self.L[f"{s}_upper"] = np.linalg.norm(x(f"{s}_elbow_link") - x(f"{s}_shoulder_pitch_link"))
            self.L[f"{s}_fore"] = np.linalg.norm(x(f"{s}_wrist_roll_link") - x(f"{s}_elbow_link"))
        self.leg = self.L["left_thigh"] + self.L["left_shin"]
        self.toe_pitch_g1 = float(np.arctan2(-TOE_LOCAL[2], TOE_LOCAL[0]))   # ankle -> toe points down this much
        self.prior_w = np.full(29, 0.02)
        for i, j in enumerate(CSV_JOINTS):
            if "hip_yaw" in j or "hip_roll" in j:
                self.prior_w[i] = 0.3
            elif "waist_roll" in j or "waist_yaw" in j:
                self.prior_w[i] = 0.1
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))

    def _pt(self, body: str, local: np.ndarray | None = None) -> np.ndarray:
        b = self.b[body]
        if local is None:
            return self.d.xpos[b].copy()
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ local

    def _jac(self, body: str, point: np.ndarray, rot: bool = False) -> np.ndarray:
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, point, self.b[body])
        return (self.jacr if rot else self.jacp).copy()

    def solve_frame(self, tg: dict, iters: int) -> float:
        m, d = self.m, self.d
        err_pos = 0.0
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs, ws = [], [], []

            def add(J, e, w):
                rows.append(J); errs.append(e); ws.append(np.full(len(e), w))

            pel = self._pt("pelvis")
            add(self._jac("pelvis", pel), tg["pelvis_pos"] - pel, 10.0)
            add(self._jac("pelvis", pel, rot=True), _rot_err(tg["pelvis_R"], d.xmat[self.b["pelvis"]].reshape(3, 3)), 4.0)
            tor = self._pt("torso_link")
            add(self._jac("torso_link", tor, rot=True),
                _rot_err(tg["torso_R"], d.xmat[self.b["torso_link"]].reshape(3, 3)), 2.0)
            err_pos = 0.0
            for s in ("left", "right"):
                hip = self._pt(f"{s}_hip_pitch_link")
                knee_t = hip + tg[f"{s}_thigh_u"] * self.L[f"{s}_thigh"]
                ankle_t = knee_t + tg[f"{s}_shin_u"] * self.L[f"{s}_shin"]
                for body, local, t, w in ((f"{s}_knee_link", None, knee_t, 3.0),
                                          (f"{s}_ankle_roll_link", None, ankle_t, 5.0)):
                    p = self._pt(body, local)
                    add(self._jac(body, p), t - p, w)
                    err_pos = max(err_pos, float(np.linalg.norm(t - p)))
                fb = f"{s}_ankle_roll_link"
                add(self._jac(fb, self._pt(fb), rot=True),
                    _rot_err(tg[f"{s}_foot_R"], d.xmat[self.b[fb]].reshape(3, 3)), tg[f"{s}_foot_w"])
                sh = self._pt(f"{s}_shoulder_pitch_link")
                elbow_t = sh + tg[f"{s}_upper_u"] * self.L[f"{s}_upper"]
                wrist_t = elbow_t + tg[f"{s}_fore_u"] * self.L[f"{s}_fore"]
                for body, t, w in ((f"{s}_elbow_link", elbow_t, 1.0), (f"{s}_wrist_roll_link", wrist_t, 1.5)):
                    p = self._pt(body)
                    add(self._jac(body, p), t - p, w)
            # posture prior: weak pull to the zero pose (G1 standing), stronger on hip yaw / roll, which are free
            # when the knee is straight and otherwise drift into twisted local minima
            Jp = np.zeros((29, m.nv))
            Jp[np.arange(29), self.dadr] = 1.0
            add(Jp[self.prior_w > 0], -d.qpos[self.qadr][self.prior_w > 0], 1.0)
            ws[-1] = self.prior_w[self.prior_w > 0]
            J = np.concatenate(rows, axis=0)
            e = np.concatenate(errs)
            W = np.concatenate(ws)
            JW = J.T * W
            dq = np.linalg.solve(JW @ J + 1e-3 * np.eye(m.nv), JW @ e)
            dq *= min(1.0, 0.3 / max(float(np.abs(dq).max()), 1e-9))   # trust region: <= 0.3 rad / m per step
            mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr], self.lo, self.hi)
            if np.abs(dq).max() < 1e-4:
                break
        return err_pos

    def retarget(self, bones: list[str], pos: np.ndarray, fps: float) -> tuple[np.ndarray, dict]:
        P = {b: pos[:, i] for i, b in enumerate(bones)}
        T = pos.shape[0]
        human_leg = float(np.median(np.linalg.norm(P["LeftLeg"] - P["LeftUpLeg"], axis=1)
                                    + np.linalg.norm(P["LeftFoot"] - P["LeftLeg"], axis=1)))
        s = self.leg / human_leg
        # foot pitch calibration: on contact frames the human foot is flat; G1 ankle->toe pitch differs
        calib = {}
        for side, S in (("left", "Left"), ("right", "Right")):
            f = P[f"{S}ToeBase"] - P[f"{S}Foot"]
            pitch = np.arctan2(-f[:, 2], np.linalg.norm(f[:, :2], axis=1))
            toe_z = P[f"{S}ToeBase"][:, 2]
            contact = toe_z < np.percentile(toe_z, 20) + 0.02
            calib[side] = self.toe_pitch_g1 - float(np.median(pitch[contact]))
            calib[side + "_contact"] = toe_z < np.percentile(toe_z, 20) + 0.04
        mujoco.mj_resetData(self.m, self.d)
        out = np.zeros((T, 7 + 29))
        errs = []
        for t in range(T):
            hips = P["Hips"][t]
            lat_h = P["LeftUpLeg"][t] - P["RightUpLeg"][t]
            tg = {"pelvis_pos": hips * s,
                  "pelvis_R": _frame(lat_h, P["Spine"][t] - hips),
                  "torso_R": _frame(P["LeftArm"][t] - P["RightArm"][t], P["Neck"][t] - P["Spine1"][t])}
            for side, S in (("left", "Left"), ("right", "Right")):
                tg[f"{side}_thigh_u"] = _unit(P[f"{S}Leg"][t] - P[f"{S}UpLeg"][t])
                tg[f"{side}_shin_u"] = _unit(P[f"{S}Foot"][t] - P[f"{S}Leg"][t])
                f = P[f"{S}ToeBase"][t] - P[f"{S}Foot"][t]
                # rotate the foot vector about the foot's lateral axis by the contact calibration
                ax = _unit(np.cross(f, np.array([0.0, 0.0, 1.0])))
                c, sn = np.cos(-calib[side]), np.sin(-calib[side])
                fu = _unit(f)
                fu = fu * c + np.cross(ax, fu) * sn + ax * (ax @ fu) * (1 - c)
                # foot frame: heading from the toe vector's horizontal part (pelvis heading if the foot points
                # nearly straight down/up), pitch from the calibrated toe vector, no roll; the G1 ankle frame's x is
                # level when the sole is flat, so undo the ankle->toe pitch of TOE_LOCAL
                xf = _unit(fu)
                hz = np.array([xf[0], xf[1], 0.0])
                if np.linalg.norm(hz) < 0.25:
                    hz = tg["pelvis_R"][:, 0] * np.array([1.0, 1.0, 0.0])
                yf = _unit(np.cross(np.array([0.0, 0.0, 1.0]), _unit(hz)))
                xf = _unit(xf - (xf @ yf) * yf)
                zf = np.cross(xf, yf)
                c2, s2 = np.cos(self.toe_pitch_g1), np.sin(self.toe_pitch_g1)
                x_lvl = xf * c2 + zf * s2
                tg[f"{side}_foot_R"] = np.stack([x_lvl, yf, np.cross(x_lvl, yf)], axis=1)
                # flat-foot orientation matters on the ground; in swing the human foot can point further down than
                # the G1 ankle allows, and a strong target there twists the whole leg
                tg[f"{side}_foot_w"] = 1.0 if calib[side + "_contact"][t] else 0.1
                tg[f"{side}_upper_u"] = _unit(P[f"{S}ForeArm"][t] - P[f"{S}Arm"][t])
                tg[f"{side}_fore_u"] = _unit(P[f"{S}Hand"][t] - P[f"{S}ForeArm"][t])
            if t == 0:
                self.d.qpos[:3] = tg["pelvis_pos"]
                q = np.zeros(4); mujoco.mju_mat2Quat(q, tg["pelvis_R"].reshape(-1)); self.d.qpos[3:7] = q
            q_warm = self.d.qpos.copy()
            e = self.solve_frame(tg, 80 if t == 0 else 25)
            if e > 0.06:
                # local minimum (e.g. hip splayed out instead of flexed): re-solve from neutral legs, keep the better
                q_bad, e_bad = self.d.qpos.copy(), e
                self.d.qpos[:] = q_warm
                self.d.qpos[self.qadr[:12]] = 0.0
                self.d.qpos[self.qadr[[3, 9]]] = 0.3          # slight knee bend: the knee's preferred side
                e = self.solve_frame(tg, 120)
                if e > e_bad:
                    self.d.qpos[:], e = q_bad, e_bad
            errs.append(e)
            qp = self.d.qpos
            out[t, :3] = qp[:3]
            out[t, 3:7] = [qp[4], qp[5], qp[6], qp[3]]          # wxyz -> xyzw
            out[t, 7:] = qp[self.qadr]
        # ground: per frame lowest sole point; shift the clip so its low percentile sits at z = 0
        soles = np.zeros(T)
        for t in range(T):
            self.d.qpos[:3] = out[t, :3]
            self.d.qpos[3:7] = [out[t, 6], out[t, 3], out[t, 4], out[t, 5]]
            self.d.qpos[self.qadr] = out[t, 7:]
            mujoco.mj_kinematics(self.m, self.d)
            soles[t] = min(self._pt(f"{s}_ankle_roll_link", loc)[2] for s in ("left", "right")
                           for loc in (TOE_LOCAL, HEEL_LOCAL))
        out[:, 2] -= float(np.percentile(soles, 5))
        # resample to 30 FPS
        if abs(fps - OUT_FPS) > 1e-3:
            t_src = np.arange(T) / fps
            t_new = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / OUT_FPS)
            out = np.stack([np.interp(t_new, t_src, out[:, c]) for c in range(out.shape[1])], axis=1)
            out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
        q = out[:, 7:]
        info = {"frames": int(out.shape[0]), "src_fps": float(fps), "scale": round(s, 4),
                "fit_err_max_m": round(float(np.max(errs)), 4), "fit_err_mean_m": round(float(np.mean(errs)), 4),
                "limit_hits": int(np.sum((q <= self.lo + 1e-4) | (q >= self.hi - 1e-4))),
                "pelvis_height_median_m": round(float(np.median(out[:, 2])), 3)}
        return out, info


def preview(out: np.ndarray, path: str, n: int = 6) -> None:
    """Contact sheet of n evenly spaced frames (side view), MuJoCo offscreen renderer."""
    rt = G1Retargeter()
    m, d = rt.m, rt.d
    r = mujoco.Renderer(m, 320, 320)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.6, -10.0, 90.0
    tiles = []
    for t in np.linspace(0, len(out) - 1, n).astype(int):
        d.qpos[:3] = out[t, :3]
        d.qpos[3:7] = [out[t, 6], out[t, 3], out[t, 4], out[t, 5]]
        d.qpos[rt.qadr] = out[t, 7:]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]
        r.update_scene(d, cam)
        tiles.append(r.render())
    img = np.concatenate(tiles, axis=1)
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        np.save(path + ".npy", img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--preview", default=None, help="directory for contact-sheet PNGs")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    rt = G1Retargeter()
    manifest = {}
    for fn in sorted(os.listdir(a.src)):
        if not fn.endswith(".npz"):
            continue
        z = np.load(os.path.join(a.src, fn))
        out, info = rt.retarget([str(b) for b in z["bones"]], z["pos"], float(z["fps"]))
        name = fn[:-4]
        np.savetxt(os.path.join(a.dst, name + ".csv"), out, delimiter=",", fmt="%.6f")
        info["train"] = name not in NO_TRAIN
        if name in NO_TRAIN:
            info["exclude_reason"] = NO_TRAIN[name]
        manifest[name] = info
        if a.preview:
            preview(out, os.path.join(a.preview, name + ".png"))
        print(f"[retarget] {name}: {info}")
    with open(os.path.join(a.dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
