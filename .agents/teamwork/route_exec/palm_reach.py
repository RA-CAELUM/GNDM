"""Kinematic reachability of a flat-palm push pose (pelvis fixed upright at 0.73 m, facing +x)."""
import sys, math; sys.path.insert(0,'/workspace')
import numpy as np, mujoco
from sim.runners.run_paintball_sim import compose_g1_arena_xml
from pathlib import Path
xml = compose_g1_arena_xml(Path('/workspace/sim/mjcf/scenes/training_complex.xml'), (0,0,0.8), 0.0, Path('/tmp/palm_reach.xml'), with_rifle=True)
m = mujoco.MjModel.from_xml_path(str(xml))
d = mujoco.MjData(m)
from policies.offhand_manipulator import OffhandManipulator
off = OffhandManipulator(m)
d.qpos[:3] = [0, 0, 0.73]; d.qpos[3:7] = [1, 0, 0, 0]
mujoco.mj_forward(m, d)
off._dual_arm_active = True
for side in ('left', 'right'):
  for fwd in (0.35, 0.45, 0.55):
    for dz in (-0.05, 0.05, 0.15, 0.25):
      for fo in (0.35, 1.15):
        off.palm_push_finger_out_rad = fo
        adr = off._qpos_adr if side=='left' else off._rqpos_adr
        d.qpos[adr] = [-0.55, 0.2 if side=='left' else -0.2, 0, 0.75, 0, 0, 0]
        mujoco.mj_forward(m, d)
        off._left_q_target = d.qpos[off._qpos_adr].copy(); off._right_q_target = d.qpos[off._rqpos_adr].copy()
        tgt = np.array([fwd, 0.17 if side=='left' else -0.17, 0.73 + dz])
        for _ in range(400):
            e = off._palm_push_ik(d, side, tgt, np.array([1.0, 0.0]), 0.01, gain=10, max_qdot=3)
            d.qpos[adr] = off._left_q_target if side=='left' else off._right_q_target
            mujoco.mj_forward(m, d)
        bid = off._lhand_body_id if side=='left' else off._rhand_body_id
        R = d.xmat[bid].reshape(3,3); n = off._palm_normal_sign[side]*R[:,1]
        print(f"{side:5s} fwd={fwd:.2f} z=pel{dz:+.2f} fo={fo:.2f} -> pos_err={e:.3f} normal={math.degrees(math.acos(np.clip(n[0],-1,1))):5.1f}deg finger_z={R[2,0]:+.2f} q={np.round(d.qpos[adr],2)}")
