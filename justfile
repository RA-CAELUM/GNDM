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
# GR00T simulation examples (pure MuJoCo / C++ / Python — no ROS 2 needed)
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

# Launch G1 + M4A1 with our trained unified mjlab ONNX policy (flat, sprint, crouch-walk, aim & shoot)
paintball-unified scene="flat" spawn="open":
    @just paintball-rifle-sim {{scene}} {{spawn}} --stair-config /workspace/sim/configs/gndm_unified_policy_config.yaml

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
