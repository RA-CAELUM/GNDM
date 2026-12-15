import sys; sys.path.insert(0,"/workspace")
import mujoco, glob
from pathlib import Path
import sim.runners.run_paintball_sim as rp
print([n for n in dir(rp) if "xml" in n.lower() or "build" in n.lower() or "merge" in n.lower()])
