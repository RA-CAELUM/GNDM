# GNDM development task runner (works on both host and inside the Docker container)
set shell := ["bash", "-euo", "pipefail", "-c"]

# Show all available recipes
default:
    @just --list

# ---------------------------------------------------------------------------
# Docker lifecycle (run from host)
# ---------------------------------------------------------------------------

# Build the Ubuntu 24.04 / ROS 2 Jazzy / CUDA 12.8 dev image
docker-build *args:
    ./scripts/dev.sh build {{args}}

# Start the dev container in the background
docker-up *args:
    ./scripts/dev.sh up {{args}}

# Stop and remove the dev container
docker-down *args:
    ./scripts/dev.sh down {{args}}

# Open an interactive bash shell inside the dev container
docker-shell:
    ./scripts/dev.sh shell

# Attach to (or create) a persistent tmux session inside the dev container
docker-tmux session="gndm":
    ./scripts/dev.sh tmux {{session}}

# Open a multi-pane tmux workspace (MuJoCo sim/policy + ROS 2 windows) in the dev container
docker-sim-tmux session="gndm-sim":
    ./scripts/dev.sh sim-tmux {{session}}

# Execute an arbitrary command inside the dev container
docker-exec *cmd:
    ./scripts/dev.sh exec {{cmd}}

# Show dev container status
docker-ps:
    ./scripts/dev.sh ps

# Follow dev container logs
docker-logs:
    ./scripts/dev.sh logs

# ---------------------------------------------------------------------------
# Workspace & GR00T workflows (work from host OR inside the container)
# ---------------------------------------------------------------------------

# Import third-party repos (GR00T-WholeBodyControl + Git LFS assets) via vcstool
import:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/setup_thirdparty.sh; \
    else \
        ./scripts/dev.sh import; \
    fi

# Install ALL GR00T-WholeBodyControl dependencies (Python venv, TensorRT 10.13, ONNX Runtime, C++ deploy, models)
setup-sim *args:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/setup_gr00t_sim.sh {{args}}; \
    else \
        ./scripts/dev.sh setup-sim {{args}}; \
    fi

# ---------------------------------------------------------------------------
# GR00T simulation examples (pure MuJoCo / C++ / Python, no ROS 2 needed)
# ---------------------------------------------------------------------------

# Run GEAR-SONIC MuJoCo simulator loop (Pane 1 of Sim2Sim)
gr00t-sim *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace/thirdparty/GR00T-WholeBodyControl && \
        source .venv_sim/bin/activate && \
        LD_LIBRARY_PATH="/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/cyclonedds/lib:/usr/local/cuda/lib64" \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python gear_sonic/scripts/run_sim_loop.py {{args}}; \
    else \
        ./scripts/dev.sh exec just gr00t-sim {{args}}; \
    fi

# Run GEAR-SONIC C++ policy deployment in sim mode (Pane 2 of Sim2Sim)
gr00t-deploy *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace/thirdparty/GR00T-WholeBodyControl/gear_sonic_deploy && \
        LD_LIBRARY_PATH="/workspace/thirdparty/GR00T-WholeBodyControl/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/x86_64:${TensorRT_ROOT:-/opt/TensorRT}/lib:/opt/onnxruntime/lib:/opt/ros/jazzy/lib:/usr/local/cuda/lib64" \
        RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
        ./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx reference/example/ \
            --obs-config policy/release/observation_config.yaml \
            --encoder-file policy/release/model_encoder.onnx \
            --planner-file planner/target_vel/V2/planner_sonic.onnx \
            --input-type keyboard --output-type all --zmq-host localhost --disable-crc-check {{args}}; \
    else \
        ./scripts/dev.sh exec just gr00t-deploy {{args}}; \
    fi

# Run Decoupled WBC G1 MuJoCo walking/control example (single process, keyboard-driven)
gr00t-decoupled *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace/thirdparty/GR00T-WholeBodyControl && \
        source .venv_sim/bin/activate && \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python decoupled_wbc/control/main/teleop/run_g1_control_loop.py {{args}}; \
    else \
        ./scripts/dev.sh exec just gr00t-decoupled {{args}}; \
    fi

# Run MotionBricks interactive G1 generative locomotion MuJoCo demo
gr00t-motionbricks *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace/thirdparty/GR00T-WholeBodyControl/motionbricks && \
        source ../.venv_sim/bin/activate && \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python scripts/interactive_demo_g1.py {{args}}; \
    else \
        ./scripts/dev.sh exec just gr00t-motionbricks {{args}}; \
    fi

# ---------------------------------------------------------------------------
# Procedural MJCF paintball scenes (sim/mjcf/scenes)
# ---------------------------------------------------------------------------

# Procedurally regenerate paintball MJCF scenes (pass e.g. --seed 123)
generate-scenes *args:
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        python /workspace/sim/mjcf/generate_scenes.py {{args}}; \
    else \
        ./scripts/dev.sh exec just generate-scenes {{args}}; \
    fi

# Open a generated paintball scene in the MuJoCo viewer ('flat' or 'two-level')
view-scene scene="flat":
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python /workspace/sim/mjcf/view_scene.py {{scene}}; \
    else \
        ./scripts/dev.sh exec just view-scene {{scene}}; \
    fi

# Spawn GR00T G1 in a paintball arena (scene: flat|two-level, spawn: red|blue|center|open|stairs|ramp|upper)
paintball-sim scene="flat" spawn="red" *args:
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        LD_LIBRARY_PATH="/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/cyclonedds/lib:/usr/local/cuda/lib64" \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python /workspace/sim/runners/run_paintball_sim.py --scene {{scene}} --spawn {{spawn}} {{args}}; \
    else \
        ./scripts/dev.sh exec just paintball-sim {{scene}} {{spawn}} {{args}}; \
    fi

# Launch GR00T GEAR-SONIC controller with ARROW KEY controls (Pane 2 alongside paintball-sim)
paintball-control *args:
    @if [ -f /.dockerenv ]; then \
        python3 /workspace/sim/runners/run_gr00t_arrow_control.py {{args}}; \
    else \
        ./scripts/dev.sh exec just paintball-control {{args}}; \
    fi

# Open a 2-pane tmux session running paintball-sim + arrow-key GR00T controller (works on host & inside container)
paintball-tmux scene="flat" spawn="red":
    @if [ -f /.dockerenv ]; then \
        touch "${HOME}/.sudo_as_admin_successful"; \
        cp -f /workspace/docker/tmux.conf "${HOME}/.tmux.conf"; \
        tmux kill-session -t gndm-paintball 2>/dev/null || true; \
        tmux new-session -d -s gndm-paintball -n paintball -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-sim {{scene}} {{spawn}}; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux split-window -h -t gndm-paintball:paintball -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-control; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux select-pane -t gndm-paintball:paintball.2; \
        if [ -n "${TMUX:-}" ]; then \
            tmux switch-client -t gndm-paintball; \
        else \
            tmux attach-session -t gndm-paintball; \
        fi; \
    else \
        ./scripts/dev.sh paintball-tmux {{scene}} {{spawn}}; \
    fi

# Interactive MuJoCo Viewer to manually pose Unitree G1 + welded M4A1 rifle and export joint angles
pose-rifle *args:
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python /workspace/sim/runners/pose_rifle_stance.py {{args}}; \
    else \
        ./scripts/dev.sh exec just pose-rifle {{args}}; \
    fi

# Spawn GR00T G1 equipped with M4A1 rifle + 5-finger Inspire hands in a paintball arena (Pane 1)
paintball-rifle-sim scene="flat" spawn="red" *args:
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        LD_LIBRARY_PATH="/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/cyclonedds/lib:/usr/local/cuda/lib64" \
        __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        python /workspace/sim/runners/run_paintball_sim.py --scene {{scene}} --spawn {{spawn}} --rifle {{args}}; \
    else \
        ./scripts/dev.sh exec just paintball-rifle-sim {{scene}} {{spawn}} {{args}}; \
    fi

# Launch WASD + Crouch + Rifle-Stance ZMQ controller for GEAR-SONIC (Pane 2)
paintball-rifle-control *args:
    @if [ -f /.dockerenv ]; then \
        source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate && \
        python /workspace/sim/runners/run_rifle_zmq_controller.py {{args}}; \
    else \
        ./scripts/dev.sh exec just paintball-rifle-control {{args}}; \
    fi

# Open a 2-pane tmux session for G1 + M4A1 Rifle + WASD + Crouch in a paintball arena (default: flat)
paintball-rifle scene="flat" spawn="red":
    @if [ -f /.dockerenv ]; then \
        touch "${HOME}/.sudo_as_admin_successful"; \
        cp -f /workspace/docker/tmux.conf "${HOME}/.tmux.conf"; \
        tmux kill-session -t gndm-paintball-rifle 2>/dev/null || true; \
        tmux new-session -d -s gndm-paintball-rifle -n rifle -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-rifle-sim {{scene}} {{spawn}}; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux split-window -h -t gndm-paintball-rifle:rifle -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-rifle-control; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux select-pane -t gndm-paintball-rifle:rifle.2; \
        if [ -n "${TMUX:-}" ]; then \
            tmux switch-client -t gndm-paintball-rifle; \
        else \
            tmux attach-session -t gndm-paintball-rifle; \
        fi; \
    else \
        ./scripts/dev.sh paintball-rifle {{scene}} {{spawn}}; \
    fi

# Download pretrained Unitree G1 rough-terrain / stair-climbing ONNX policy (~1.3 MB from HuggingFace)
fetch-stair-policy *args:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/scripts/fetch_stair_policy.py {{args}}; \
    else \
        ./scripts/dev.sh exec just fetch-stair-policy {{args}}; \
    fi

# Shortcut: spawn G1 + M4A1 + Head RGB-D + Stair Policy Router right at the two-level staircase
paintball-stairs:
    @just paintball-rifle two-level stairs

# Launch G1 + M4A1 teleop with latest combat stack (soldier_2026-12-22e) + 500 Hz Stabilized FCS
paintball-unified scene="flat" spawn="open" *args:
    @just paintball-rifle-sim {{scene}} {{spawn}} --stair-config /workspace/sim/configs/stacks/soldier_2026-12-22e.yaml --fcs {{args}}

# Alias for interactive teleop (latest combat policy + 500 Hz gyro-stabilized FCS)
teleop scene="flat" spawn="open" *args:
    @just paintball-unified {{scene}} {{spawn}} {{args}}

# REAL-PHYSICS Multi-Robot Red vs Blue MuJoCo Stream (8 real 29-DOF G1s + 2 real UMBTs + 2 real X2 Drones, Contacts & Joints live!)
wargame-physics-stream port="8765" *args:
    @if [ -f /.dockerenv ]; then \
        if [ -x /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ]; then \
            PY=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python; \
        else \
            PY=/workspace/.venv_train/bin/python; \
        fi; \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        $PY /workspace/sim/wargame/live_physics_battle.py --stream-port {{port}} {{args}}; \
    else \
        ./scripts/dev.sh exec just wargame-physics-stream {{port}} {{args}}; \
    fi

# Live headless 3D MuJoCo EGL interactive web stream (orbit/pan/zoom + follow any individual unit on H100 -> laptop browser)
wargame-3d-stream port="8765" *args:
    @if [ -f /.dockerenv ]; then \
        if [ -x /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ]; then \
            PY=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python; \
        else \
            PY=/workspace/.venv_train/bin/python; \
        fi; \
        if [ -n "${GEMINI_API_KEY:-}" ]; then \
            PROV_ARGS="--blue-provider gemini --blue-model gemini-2.5-flash --red-provider gemini --red-model gemini-2.5-flash"; \
        else \
            PROV_ARGS="--blue-provider offline_aggressive --blue-model gemini-2.5-flash --red-provider offline_defensive --red-model gemini-2.5-flash"; \
        fi; \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        $PY /workspace/sim/wargame/live_mujoco_3d.py \
            --stream-port {{port}} --infantry 100 --mbt 8 --drones 6 $PROV_ARGS {{args}}; \
    else \
        ./scripts/dev.sh exec just wargame-3d-stream {{port}} {{args}}; \
    fi

# Live headless HTTP/MJPEG stream for remote H100 -> laptop browser (open http://localhost:8765 over SSH tunnel)
wargame-stream port="8765" *args:
    @if [ -f /.dockerenv ]; then \
        if [ -x /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python ]; then \
            PY=/workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python; \
        else \
            PY=/workspace/.venv_train/bin/python; \
        fi; \
        if [ -n "${GEMINI_API_KEY:-}" ]; then \
            PROV_ARGS="--blue-provider gemini --blue-model gemini-2.5-flash --red-provider gemini --red-model gemini-2.5-flash"; \
        else \
            PROV_ARGS="--blue-provider offline_aggressive --blue-model gemini-2.5-flash --red-provider offline_defensive --red-model gemini-2.5-flash"; \
        fi; \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        $PY /workspace/sim/wargame/viewer.py \
            --stream-port {{port}} --infantry 100 --mbt 8 --drones 6 $PROV_ARGS {{args}}; \
    else \
        ./scripts/dev.sh exec just wargame-stream {{port}} {{args}}; \
    fi

# Real-time interactive 100v100 hybrid wargame in native 3D MuJoCo viewer (procedural terrain + 228 3D units + Gemini vs Gemini)
wargame-3d *args:
    @if [ -f /.dockerenv ]; then \
        if [ -n "${GEMINI_API_KEY:-}" ]; then \
            PROV_ARGS="--blue-provider gemini --blue-model gemini-2.5-flash --red-provider gemini --red-model gemini-2.5-flash"; \
        else \
            PROV_ARGS="--blue-provider offline_aggressive --blue-model gemini-2.5-flash --red-provider offline_defensive --red-model gemini-2.5-flash"; \
        fi; \
        cd /workspace && LD_LIBRARY_PATH="" \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/wargame/live_mujoco_3d.py \
            --infantry 100 --mbt 8 --drones 6 $PROV_ARGS {{args}}; \
    else \
        ./scripts/dev.sh exec just wargame-3d {{args}}; \
    fi

# Real-time interactive 100v100 hybrid wargame (top-down map + live MuJoCo unit cams)
# Uses Gemini vs Gemini automatically when GEMINI_API_KEY is set, otherwise offline tactical commanders.
wargame-live *args:
    @if [ -f /.dockerenv ]; then \
        if [ -n "${GEMINI_API_KEY:-}" ]; then \
            PROV_ARGS="--blue-provider gemini --blue-model gemini-2.5-flash --red-provider gemini --red-model gemini-2.5-flash"; \
        else \
            PROV_ARGS="--blue-provider offline_aggressive --blue-model gemini-2.5-flash --red-provider offline_defensive --red-model gemini-2.5-flash"; \
        fi; \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/wargame/viewer.py \
            --live --infantry 100 --mbt 8 --drones 6 $PROV_ARGS {{args}}; \
    else \
        ./scripts/dev.sh exec just wargame-live {{args}}; \
    fi

# Create isolated `.venv_train` (mjlab / MuJoCo-Warp + RSL-RL) for unified G1 paintball RL training
setup-train:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/training/scripts/setup_train_env.sh; \
    else \
        ./scripts/dev.sh exec just setup-train; \
    fi

# Train unified perceptive G1 paintball policy (stairs + ramps + crouch + aiming + recoil)
train-paintball task="GNDM-Paintball-Decoupled-G1-v0" *args:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" WANDB_MODE=disabled \
        /workspace/.venv_train/bin/python /workspace/training/scripts/train_gndm.py train {{task}} --env.scene.num-envs 1024 --agent.max-iterations 4500 --agent.save-interval 250 --agent.logger tensorboard {{args}}; \
    else \
        ./scripts/dev.sh exec just train-paintball {{task}} {{args}}; \
    fi

# Train 29-DOF General Robotics & Athletic Parkour policy (back-slung rifle: hurdles, box climbing, 2-handed tasks)
train-athletic *args:
    @just train-paintball GNDM-Athletic-G1-v0 {{args}}

# Export 29-DOF athletic/general ONNX checkpoint into policies/checkpoints/gndm_athletic/policy.onnx
export-athletic-policy run_dir:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -c "import shutil, pathlib; src = next(pathlib.Path('{{run_dir}}').rglob('*.onnx')); dst = pathlib.Path('/workspace/policies/checkpoints/gndm_athletic/policy.onnx'); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); print('[export] Copied', src, '->', dst)"; \
    else \
        ./scripts/dev.sh exec just export-athletic-policy {{run_dir}}; \
    fi

# Autonomous General Soldier run of the Combat Obstacle Course (no elastic band, zero cheat forces; exit 0 = completed)
#   e.g. `just soldier-course --telemetry-out /workspace/soldier_course_telemetry.json`
soldier-course *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/run_soldier_course.py \
            --scene combat_obstacle_course --no-band --headless {{args}}; \
    else \
        ./scripts/dev.sh exec just soldier-course {{args}}; \
    fi

# Warm-start the 29-DOF kick skill from a GENERAL athletic checkpoint (height-scan folded into bias, kick obs appended)
warmstart-soldier-kick athletic_ckpt:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python /workspace/training/scripts/warmstart_kick_from_athletic.py \
            {{athletic_ckpt}} /workspace/training/logs/rsl_rl/gndm_g1_soldier_kick/warmstart_athletic/model_0.pt; \
    else \
        ./scripts/dev.sh exec just warmstart-soldier-kick {{athletic_ckpt}}; \
    fi

# Stage 1: train the physical right-foot breaching kick (GNDM-Soldier-Kick-G1-v0) from the warm start
train-soldier-kick *args:
    @just train-paintball GNDM-Soldier-Kick-G1-v0 --env.scene.num-envs 4096 --agent.max-iterations 2500 --agent.save-interval 100 \
        --agent.resume True --agent.load-run warmstart_athletic --agent.load-checkpoint model_0.pt --agent.run-name kick_stage1 {{args}}

# Stage 2: robust fine-tune (straight front kick, entered from locomotion) resuming a stage-1 run/checkpoint
train-soldier-kick-robust load_run checkpoint="model_1700.pt" *args:
    @just train-paintball GNDM-Soldier-Kick-Robust-G1-v0 --env.scene.num-envs 4096 --agent.max-iterations 1200 --agent.save-interval 100 \
        --agent.resume True --agent.load-run {{load_run}} --agent.load-checkpoint {{checkpoint}} --agent.run-name kick_stage2_robust {{args}}

# Export the newest kick ONNX of a run dir into policies/checkpoints/gndm_soldier_kick/policy.onnx (+ progression CSV)
export-soldier-kick run_dir:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -c "import shutil, pathlib; srcs = sorted(pathlib.Path('{{run_dir}}').rglob('*.onnx'), key=lambda p: p.stat().st_mtime); dst = pathlib.Path('/workspace/policies/checkpoints/gndm_soldier_kick/policy.onnx'); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(srcs[-1], dst); print('[export] Copied', srcs[-1], '->', dst)"; \
        LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python /workspace/training/scripts/export_training_metrics.py {{run_dir}} \
            --out /workspace/training/logs/soldier_kick_progression_$(basename {{run_dir}}).csv; \
    else \
        ./scripts/dev.sh exec just export-soldier-kick {{run_dir}}; \
    fi

# Convert intermediate kick checkpoints (model_<iter>.pt) to deployable ONNX for the training-progression GIF
export-kick-progression *iters:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python /workspace/training/scripts/export_kick_progression_onnx.py \
            {{ if iters == "" { "" } else { "--iters " + iters } }}; \
    else \
        ./scripts/dev.sh exec just export-kick-progression {{iters}}; \
    fi

#   e.g. `just capture-gifs` | `just capture-gifs --only course` | `just capture-gifs --only training_progression`
# Capture the 5 process GIFs (+ keyframe PNGs, capture_manifest.json) into docs/assets/gifs/ from real EGL rollouts
capture-gifs *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/capture_gifs.py {{args}}; \
    else \
        ./scripts/dev.sh exec just capture-gifs {{args}}; \
    fi

# Run the 4-tier E2E test suite (General Soldier, course, zero cheat forces, GIFs/README, R5)
test-e2e tier="all":
    @if [ -f /.dockerenv ]; then \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier {{tier}} -v; \
    else \
        ./scripts/dev.sh exec just test-e2e {{tier}}; \
    fi

# Visualize a trained GNDM paintball checkpoint in mjlab's viewer (and export policy.onnx)
play-paintball task="GNDM-Paintball-Decoupled-G1-v0" *args:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
        /workspace/.venv_train/bin/python /workspace/training/scripts/train_gndm.py play {{task}} {{args}}; \
    else \
        ./scripts/dev.sh exec just play-paintball {{task}} {{args}}; \
    fi

# Export trained mjlab ONNX checkpoint + GNDM router YAML into policies/checkpoints/gndm_unified/
export-paintball-policy run_dir *args:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/training/scripts/export_to_gndm.py {{run_dir}} {{args}}; \
    else \
        ./scripts/dev.sh exec just export-paintball-policy {{run_dir}} {{args}}; \
    fi

# ---- COMBAT v2 (distinct crouch vs kneel, crouch-run, ~4 m/s sprint) -- v0 recipes/checkpoints untouched ----
# Fine-tune GNDM-Paintball-Decoupled-G1-v2 warm-started from the deployed v0 checkpoint (model_14000.pt)
train-paintball-v2 *args:
    @if [ -f /.dockerenv ]; then \
        mkdir -p /workspace/training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/warmstart_v0_14000 && \
        cp -n /workspace/training/logs/rsl_rl/gndm_g1_paintball_decoupled/2026-12-14_03-48-54/model_14000.pt \
            /workspace/training/logs/rsl_rl/gndm_g1_paintball_decoupled_v2/warmstart_v0_14000/ ; \
        LD_LIBRARY_PATH="" WANDB_MODE=disabled \
        /workspace/.venv_train/bin/python /workspace/training/scripts/train_gndm.py train GNDM-Paintball-Decoupled-G1-v2 \
            --env.scene.num-envs 1024 --agent.max-iterations 4000 --agent.save-interval 100 --agent.logger tensorboard \
            --agent.resume True --agent.load-run warmstart_v0_14000 --agent.load-checkpoint model_14000.pt --agent.run-name v2 {{args}}; \
    else \
        ./scripts/dev.sh exec just train-paintball-v2 {{args}}; \
    fi

# Export a v2 checkpoint (`.../model_<iter>.pt` or a run dir / .onnx) to policies/checkpoints/gndm_unified_v2/ + v2 YAML
export-paintball-v2-policy ckpt sprint="4.0":
    @if [ -f /.dockerenv ]; then \
        set -e; src="{{ckpt}}"; \
        if [ "${src##*.}" = "pt" ]; then \
            LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python /workspace/training/scripts/export_ckpt_onnx.py "$src" --out /tmp/gndm_v2_export/policy.onnx; \
            src=/tmp/gndm_v2_export/policy.onnx; \
        fi; \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/training/scripts/export_to_gndm.py "$src" --v2 \
            --sprint-lin-vel-x {{sprint}} \
            --out-dir /workspace/policies/checkpoints/gndm_unified_v2 \
            --config-out /workspace/sim/configs/gndm_unified_v2_policy_config.yaml; \
    else \
        ./scripts/dev.sh exec just export-paintball-v2-policy {{ckpt}} {{sprint}}; \
    fi

# Launch G1 + M4A1 with the COMBAT v2 policy (Shift sprint ~4 m/s, C crouch / Shift+C crouch-run, K one-knee kneel)
paintball-unified-v2 scene="flat" spawn="open":
    @just paintball-rifle-sim {{scene}} {{spawn}} --stair-config /workspace/sim/configs/gndm_unified_v2_policy_config.yaml

#   e.g. `just eval-combat-v2` | `just eval-combat-v2 --suite stance --render-dir /workspace/docs/combat_v2`
# Headless COMBAT locomotion gate: sprint trials, crouch vs kneel metrics (+ PNGs), stairs, ramp, aim/lean
eval-combat-v2 *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && LD_LIBRARY_PATH="" MUJOCO_GL=egl \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/eval_combat_locomotion.py \
            --config /workspace/sim/configs/gndm_unified_v2_policy_config.yaml {{args}}; \
    else \
        ./scripts/dev.sh exec just eval-combat-v2 {{args}}; \
    fi

# Build ROS 2 packages in src/ using colcon
colcon-build *args:
    @if [ -f /.dockerenv ]; then \
        set +u && source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash && set -u && \
        colcon build --symlink-install {{args}}; \
    else \
        ./scripts/dev.sh exec bash -c "set +u && source /opt/ros/jazzy/setup.bash && set -u && colcon build --symlink-install {{args}}"; \
    fi

# Kill running GR00T / MuJoCo / ROS 2 processes (pass --tmux to also kill tmux sessions, --dry-run to preview)
kill *args:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/kill_procs.sh {{args}}; \
    else \
        ./scripts/dev.sh kill {{args}}; \
    fi

# Verify GPU (CUDA/nvidia-smi), ROS 2 Jazzy, vcstool, git-lfs, uv, tmux, and just inside the container
check-env:
    @if [ -f /.dockerenv ]; then \
        set +u && source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash && set -u && \
        nvidia-smi --query-gpu=name,driver_version --format=csv,noheader && \
        nvcc --version | tail -n 1 && \
        ros2 --help | head -n 1 && \
        echo "ROS_DISTRO=${ROS_DISTRO} | RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}" && \
        vcs --version && \
        git lfs version && \
        uv --version && \
        tmux -V && \
        just --version; \
    else \
        ./scripts/dev.sh exec just check-env; \
    fi

# Generate the Ops Compound (5 buildings with enclosed stairwells, rooftop pads, underpass, semantic map for the commander)
generate-ops-compound *args:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/generate_ops_compound.py {{args}}; \
    else \
        ./scripts/dev.sh exec just generate-ops-compound {{args}}; \
    fi

# Ops Compound ISR demo: two Skydio X2 scouts + detections + commander COP -> MP4
ops-isr-demo out="/workspace/.agents/tmp/ops/isr_demo.mp4" seconds="60":
    @if [ -f /.dockerenv ]; then \
        mkdir -p "$(dirname {{out}})"; \
        MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/run_ops_compound_demo.py {{out}} --seconds {{seconds}}; \
    else \
        ./scripts/dev.sh exec just ops-isr-demo {{out}} {{seconds}}; \
    fi

# Breach footage: RPG / grenade strikes on pre-cut walls (builds sim/mjcf/scenes/ops_compound_breach.xml on first run)
ops-breach-demo out="/workspace/.agents/tmp/ops/breach.mp4":
    @if [ -f /.dockerenv ]; then \
        mkdir -p "$(dirname {{out}})"; \
        MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/run_breach_demo.py {{out}}; \
    else \
        ./scripts/dev.sh exec just ops-breach-demo {{out}}; \
    fi

# Unmanned MBT test footage: tracks + suspension, stabilised gun, roof gun pod tracking a drone
ops-mbt-demo out="/workspace/.agents/tmp/mbt_demo.mp4":
    @if [ -f /.dockerenv ]; then \
        MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/runners/run_mbt_demo.py {{out}}; \
    else \
        ./scripts/dev.sh exec just ops-mbt-demo {{out}}; \
    fi

# Procedural theater sized to the force mix (per side), e.g. just generate-theater 7 "--infantry 256 --mbt 16 --drones 24"
generate-theater seed="0" args="":
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/generate_theater.py --seed {{seed}} {{args}}; \
    else \
        ./scripts/dev.sh exec just generate-theater {{seed}} "{{args}}"; \
    fi

# Play the Ops Compound with the G1 stack: 2-pane tmux (policies + WASD/mouse controller)
# spawn: west | east | b-door | b-stairs | t-door | t-stairs | c-bay
ops-compound spawn="west":
    @if [ -f /.dockerenv ]; then \
        touch "${HOME}/.sudo_as_admin_successful"; \
        cp -f /workspace/docker/tmux.conf "${HOME}/.tmux.conf"; \
        tmux kill-session -t gndm-ops 2>/dev/null || true; \
        tmux new-session -d -s gndm-ops -n ops -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-unified ops-compound {{spawn}}; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux split-window -h -t gndm-ops:ops -c /workspace "bash --rcfile /workspace/docker/sim_bashrc -ic 'just paintball-rifle-control; exec bash --rcfile /workspace/docker/sim_bashrc'"; \
        tmux select-pane -t gndm-ops:ops.2; \
        if [ -n "${TMUX:-}" ]; then \
            tmux switch-client -t gndm-ops; \
        else \
            tmux attach-session -t gndm-ops; \
        fi; \
    else \
        ./scripts/dev.sh exec just ops-compound {{spawn}}; \
    fi

# Generate the multi-level "Training Complex" (3 floors, stairs/switchback/ramps, doors, crate, 6 firing stations, sprint/zig-zag/beam/stones)
generate-training-complex *args:
    @if [ -f /.dockerenv ]; then \
        /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/generate_training_complex.py {{args}}; \
    else \
        ./scripts/dev.sh exec just generate-training-complex {{args}}; \
    fi

# Geometry checks for the Training Complex (10 s settle, waypoint floors, path clearance, station line-of-sight, movers)
check-training-complex:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/check_training_complex.py; \
    else \
        ./scripts/dev.sh exec just check-training-complex; \
    fi

# Render Training Complex previews (top-down route overlay + perspectives) into docs/assets/training_complex/
render-training-complex *views:
    @if [ -f /.dockerenv ]; then \
        LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/sim/mjcf/render_training_complex.py {{views}}; \
    else \
        ./scripts/dev.sh exec just render-training-complex {{views}}; \
    fi

# ---------------------------------------------------------------------------
# Multi-machine training (docs/MULTI_MACHINE.md)
# ---------------------------------------------------------------------------

# Select this checkout's machine profile (configs/machines/<name>.env), or show the active one
machine name="":
    @if [ -n "{{name}}" ]; then \
        test -f configs/machines/{{name}}.env || { echo "unknown profile {{name}}"; ls configs/machines/*.env; exit 1; }; \
        echo "{{name}}" > .gndm_machine; \
    fi; \
    bash -c 'source scripts/machine_env.sh && echo "machine=$GNDM_MACHINE role=$GNDM_ROLE num_envs=$NUM_ENVS max_concurrent=$MAX_CONCURRENT_TRAININGS"'

# Queue training stages: just train-queue 'TASK|EXP|RESUME_GLOB|RUN|ITERS' ['STAGE' ...]  (see scripts/train_queue.sh)
[positional-arguments]
train-queue +stages:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/train_queue.sh "$@"; \
    else \
        ./scripts/dev.sh exec bash /workspace/scripts/train_queue.sh "$@"; \
    fi

# Pull / push git-ignored artifacts over SSH: just sync pull user@host:/path/GNDM policies
sync direction remote *what:
    @bash scripts/sync_artifacts.sh {{direction}} {{remote}} {{what}}

# Download motion datasets: LAFAN1 -> G1, AMASS subset -> G1 (by category); reports Mixamo status
fetch-datasets:
    @if [ -f /.dockerenv ]; then \
        bash /workspace/scripts/fetch_datasets.sh; \
    else \
        ./scripts/dev.sh exec bash /workspace/scripts/fetch_datasets.sh; \
    fi

# Rebuild the Mixamo -> G1 clips from datasets/mixamo/raw/*.fbx (headless bpy venv + IK retarget + previews)
mixamo-build:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && bash training/scripts/mocap/setup_mocap_env.sh && \
        .venv_mocap/bin/python training/scripts/mocap/fbx_extract.py datasets/mixamo/raw datasets/mixamo/joints && \
        LD_LIBRARY_PATH= MUJOCO_GL=egl .venv_train/bin/python training/scripts/mocap/retarget_g1.py \
            datasets/mixamo/joints datasets/mixamo_g1 --preview datasets/mixamo/preview; \
    else \
        ./scripts/dev.sh exec just mixamo-build; \
    fi

# Check local policies against policies/registry.yaml (optionally one stack)
registry-verify stack="":
    @if [ -f /.dockerenv ]; then \
        /workspace/.venv_train/bin/python /workspace/scripts/policy_registry.py verify {{ if stack != "" { "--stack " + stack } else { "" } }}; \
    else \
        ./scripts/dev.sh exec /workspace/.venv_train/bin/python /workspace/scripts/policy_registry.py verify {{ if stack != "" { "--stack " + stack } else { "" } }}; \
    fi

# Regenerate per-weapon course configs + solved holds (sim/weapons/configs/) from sim/assets/*/specs.yaml
weapon-configs *ids:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && PYTHONPATH=/workspace /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m sim.weapons.build_course_configs {{ids}}; \
    else \
        ./scripts/dev.sh exec just weapon-configs {{ids}}; \
    fi

# Firing benchmark: every course station per weapon (yardstick for the fire-control system, docs/FIRE_CONTROL.md)
fc-benchmark stack weapons="m4a1" *args:
    @if [ -f /.dockerenv ]; then \
        cd /workspace && flock /workspace/.agents/sim.lock env MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/fire_control/benchmark.py --policy-config {{stack}} --weapons {{weapons}} {{args}}; \
    else \
        ./scripts/dev.sh exec just fc-benchmark {{stack}} "{{weapons}}" {{args}}; \
    fi
