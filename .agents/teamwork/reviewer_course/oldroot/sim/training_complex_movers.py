"""Reset-time randomisation of the Training Complex moving targets (no actuators, no applied forces).

Each mover is a frictionless, undamped spring-mass slider `target_mover_<station>_mv_<nn>_slide` (slide joint,
q in [0, 2A] spans the track, spring equilibrium `springref = A`). Its motion is fully determined by the initial
state, so the phase, amplitude and speed can be randomised at reset by writing only that joint's qpos and qvel.
For speed, the spring stiffness (a model parameter of a scene object) is scaled.

    q(t) = A - a cos(w t + phi),   qdot(t) = a w sin(w t + phi),   w = s * w0,   0 < a <= A

Usage (RL env reset, or eval with a fixed seed):
    from sim.training_complex_movers import randomize_moving_targets
    randomize_moving_targets(model, data, seed=123)          # or rng=np.random.Generator
    mujoco.mj_forward(model, data)
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

PREFIX = "target_mover_"
_BASE_STIFFNESS: dict[tuple[int, int], float] = {}


def mover_joints(model: mujoco.MjModel) -> list[int]:
    out = []
    for j in range(model.njnt):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if n.startswith(PREFIX) and n.endswith("_slide"):
            out.append(j)
    return out


def randomize_moving_targets(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator | None = None,
    *,
    seed: int | None = None,
    amplitude_frac: tuple[float, float] = (0.6, 1.0),
    speed_scale: tuple[float, float] = (0.8, 1.25),
    randomize_phase: bool = True,
) -> list[dict]:
    """Randomise the phase, amplitude and speed of every mover. Returns a per-mover record for logging."""
    if rng is None:
        rng = np.random.default_rng(seed)
    records = []
    for j in mover_joints(model):
        key = (id(model), j)
        k0 = _BASE_STIFFNESS.setdefault(key, float(model.jnt_stiffness[j]))
        A = float(model.qpos_spring[model.jnt_qposadr[j]])
        mass = float(model.body_mass[model.jnt_bodyid[j]])
        s = float(rng.uniform(*speed_scale))
        model.jnt_stiffness[j] = k0 * s * s
        w = math.sqrt(model.jnt_stiffness[j] / max(mass, 1e-9))
        a = A * float(rng.uniform(*amplitude_frac))
        phi = float(rng.uniform(0.0, 2.0 * math.pi)) if randomize_phase else 0.0
        data.qpos[model.jnt_qposadr[j]] = A - a * math.cos(phi)
        data.qvel[model.jnt_dofadr[j]] = a * w * math.sin(phi)
        records.append({"joint": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j), "amp_m": a,
                        "peak_speed_mps": a * w, "period_s": 2 * math.pi / w, "phase_rad": phi})
    return records
