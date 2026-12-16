#!/bin/bash
# Each sim run holds the shared exclusive sim lock (other agents share the container).
cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl flock /workspace/.agents/sim.lock /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless "$@" 2>&1 | grep -v "Channel\|cyclone\|multicast\|Note:\|Loaded"
