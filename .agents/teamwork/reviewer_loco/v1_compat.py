"""Run identical v1-config scenario with HEAD router vs working-tree router; compare trajectories bitwise."""
import importlib.util, sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, "/workspace")
which = sys.argv[1]
if which == "head":
    spec = importlib.util.spec_from_file_location("policies.stair_policy_router", "/workspace/.agents/teamwork/reviewer_loco/router_head.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["policies.stair_policy_router"] = mod; spec.loader.exec_module(mod)
from sim.runners.eval_combat_locomotion import Harness
cfg = Path("/workspace/sim/configs/gndm_unified_policy_config.yaml")
h = Harness(cfg, scene="open", spawn=(0, 0, 0, 0.4), seed=1)
traj = []
rec = lambda x: traj.append(np.r_[x.d.qpos[:7], x.pelvis_height()])
h.run(1.0, rec)
for st, cmd, s in [("STAND", dict(move_x=1.0, sprint=True), 4), ("STAND", dict(move_x=0.0, sprint=False), 2),
                   ("CROUCH", dict(), 3), ("CROUCH", dict(move_x=1.0, sprint=True), 3), ("CROUCH", dict(move_x=0.0, sprint=False), 1),
                   ("KNEEL", dict(aim_pitch=0.2, aim_yaw=0.3), 4), ("STAND", dict(move_y=1.0), 2), ("STAND", dict(move_y=0.0, turn=1.0), 2)]:
    h.stance = st; h.cmd.update(cmd); h.run(s, rec)
    if st == "KNEEL":
        for _ in range(5): h.router.trigger_recoil_kick(); h.run(0.1, rec)
np.save(f"/workspace/.agents/teamwork/reviewer_loco/v1traj_{which}.npy", np.array(traj))
print(which, len(traj), h.fell, np.array(traj)[-1])
