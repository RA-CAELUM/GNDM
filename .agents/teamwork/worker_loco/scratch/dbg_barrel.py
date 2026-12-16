import sys, math, numpy as np, mujoco
sys.path.insert(0, "/workspace")
from pathlib import Path
from sim.runners.eval_combat_locomotion import Harness, _settle
cfg = Path(sys.argv[1])
for st in ("STAND", "CROUCH", "KNEEL"):
    h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.0), seed=1); _settle(h, 1.0)
    h.stance = st; h.run(4.0)
    bid = mujoco.mj_name2id(h.m, mujoco.mjtObj.mjOBJ_BODY, "m4a1_rifle")
    R = h.d.xmat[bid].reshape(3, 3)
    # report pitch of each body axis (deg above horizontal)
    p = [math.degrees(math.asin(np.clip(R[2, i], -1, 1))) for i in range(3)]
    print(f"BARREL {st:<6} axis pitch x={p[0]:+.0f} y={p[1]:+.0f} z={p[2]:+.0f}  pelvis={h.pelvis_height():.2f}", flush=True)
