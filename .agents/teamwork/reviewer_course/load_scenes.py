import sys, math, mujoco
from pathlib import Path
sys.path.insert(0, "/workspace/sim/runners")
import run_paintball_sim as R
for k in ("flat","course","santa-clara","training-complex"):
    p = R.SCENE_FILES[k]; m = mujoco.MjModel.from_xml_path(str(p))
    out = Path(f"/workspace/.agents/teamwork/reviewer_course/composed_{k}.xml")
    R.compose_g1_arena_xml(p, (0,0,0), 0.0, out, with_rifle=True)
    mc = mujoco.MjModel.from_xml_path(str(out))
    print(f"{k:18s} arena ngeom={m.ngeom} | composed nq={mc.nq} nu={mc.nu} ok")
