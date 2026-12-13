# Ubuntu 24.04 + CUDA 12.8.1 (Blackwell sm_120 ready) + ROS 2 Jazzy + MuJoCo / GR00T dev environment
ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04

ARG ROS_DISTRO=jazzy
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    ROS_DISTRO=${ROS_DISTRO} \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    __NV_PRIME_RENDER_OFFLOAD=1 \
    __GLX_VENDOR_LIBRARY_NAME=nvidia \
    CUDA_HOME=/usr/local/cuda \
    TensorRT_ROOT=/opt/TensorRT \
    onnxruntime_DIR=/opt/onnxruntime/lib/cmake/onnxruntime \
    LD_LIBRARY_PATH=/opt/TensorRT/lib:/opt/onnxruntime/lib:/usr/local/cuda/lib64 \
    MUJOCO_GL=glfw

# Configure apt retries for resilience against flaky networks
RUN printf 'Acquire::Retries "5";\nAcquire::http::Timeout "30";\n' > /etc/apt/apt.conf.d/80-retries

# Base utilities, locales, git, git-lfs, and C++/build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash-completion \
    build-essential \
    ca-certificates \
    clang \
    clang-format \
    cmake \
    curl \
    ffmpeg \
    gdb \
    git \
    git-lfs \
    gnupg2 \
    iproute2 \
    iputils-ping \
    less \
    libasound2-dev \
    libboost-all-dev \
    libeigen3-dev \
    libespeak-ng1 \
    libgtest-dev \
    libmsgpack-dev \
    libssl-dev \
    libusb-1.0-0-dev \
    libyaml-cpp-dev \
    libzmq3-dev \
    locales \
    lsb-release \
    nano \
    net-tools \
    ninja-build \
    nlohmann-json3-dev \
    patchelf \
    pkg-config \
    python3-dev \
    python3-pip \
    software-properties-common \
    sudo \
    tmux \
    tree \
    unzip \
    vim \
    wget \
    zlib1g-dev \
    && locale-gen en_US.UTF-8 \
    && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

# OpenGL / EGL / GLFW / X11 / Wayland / Vulkan libraries for MuJoCo & RViz2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libegl-dev \
    libgl1 \
    libgl1-mesa-dev \
    libgles2 \
    libglew-dev \
    libglfw3 \
    libglfw3-dev \
    libglvnd0 \
    libglvnd-dev \
    libglx-mesa0 \
    libosmesa6-dev \
    libvulkan1 \
    libwayland-dev \
    libx11-dev \
    libxcursor-dev \
    libxi-dev \
    libxinerama-dev \
    libxkbcommon-dev \
    libxrandr-dev \
    mesa-utils \
    vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

# Add ROS 2 Jazzy apt repository and install ROS 2 Desktop + tooling
RUN add-apt-repository -y universe \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME}") main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-desktop \
        ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
        ros-${ROS_DISTRO}-ros2-control \
        ros-${ROS_DISTRO}-ros2-controllers \
        ros-${ROS_DISTRO}-xacro \
        ros-${ROS_DISTRO}-robot-state-publisher \
        ros-${ROS_DISTRO}-joint-state-publisher \
        ros-${ROS_DISTRO}-joint-state-publisher-gui \
        ros-${ROS_DISTRO}-foxglove-bridge \
        python3-colcon-common-extensions \
        python3-rosdep \
        python3-vcstool \
    && rm -rf /var/lib/apt/lists/* \
    && (rosdep init || true)

# TensorRT 10.13 (required by GR00T gear_sonic_deploy) + ONNX Runtime 1.16.3 C++ + cppzmq
ARG TRT_VERSION=10.13.3.9-1+cuda12.9
ARG ONNX_VERSION=1.16.3
RUN apt-get update && apt-get install -y --no-install-recommends \
    libnvinfer10=${TRT_VERSION} \
    libnvinfer-lean10=${TRT_VERSION} \
    libnvinfer-dispatch10=${TRT_VERSION} \
    libnvinfer-vc-plugin10=${TRT_VERSION} \
    libnvinfer-headers-dev=${TRT_VERSION} \
    libnvinfer-dev=${TRT_VERSION} \
    libnvinfer-plugin10=${TRT_VERSION} \
    libnvinfer-headers-plugin-dev=${TRT_VERSION} \
    libnvinfer-plugin-dev=${TRT_VERSION} \
    libnvonnxparsers10=${TRT_VERSION} \
    libnvonnxparsers-dev=${TRT_VERSION} \
    libnvinfer-bin=${TRT_VERSION} \
    && mkdir -p /opt/TensorRT \
    && ln -sfn /usr/include/x86_64-linux-gnu /opt/TensorRT/include \
    && ln -sfn /usr/lib/x86_64-linux-gnu /opt/TensorRT/lib \
    && ln -sfn /usr/src/tensorrt/bin /opt/TensorRT/bin \
    && curl -fL --retry 3 --retry-delay 2 \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-x64-${ONNX_VERSION}.tgz" \
        -o /tmp/onnxruntime.tgz \
    && tar -xzf /tmp/onnxruntime.tgz -C /tmp \
    && mv "/tmp/onnxruntime-linux-x64-${ONNX_VERSION}" /opt/onnxruntime \
    && ln -sf /opt/onnxruntime/lib/libonnxruntime.so /usr/local/lib/ \
    && ln -sfn /opt/onnxruntime/include /usr/local/include/onnxruntime \
    && echo "/opt/onnxruntime/lib" > /etc/ld.so.conf.d/onnxruntime.conf \
    && ldconfig \
    && git clone --depth 1 https://github.com/zeromq/cppzmq.git /tmp/cppzmq \
    && cp /tmp/cppzmq/zmq.hpp /tmp/cppzmq/zmq_addon.hpp /usr/local/include/ \
    && rm -rf /tmp/cppzmq /tmp/onnxruntime.tgz /var/lib/apt/lists/*

# Install uv for fast, isolated Python 3.11 venvs (GR00T gear_sonic / decoupled_wbc)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Install just command runner
RUN curl --proto '=https' --tlsv1.2 -fsSL https://just.systems/install.sh \
    | bash -s -- --to /usr/local/bin

# Create a non-root user matching the host UID/GID (handles existing Ubuntu 24.04 UID 1000 & GID 100)
RUN set -eux; \
    existing_user="$(getent passwd "${USER_UID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USERNAME}" ]; then \
        userdel -r "${existing_user}" || true; \
    fi; \
    existing_group="$(getent group "${USER_GID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_group}" ]; then \
        TARGET_GROUP="${existing_group}"; \
    else \
        groupadd --gid "${USER_GID}" "${USERNAME}"; \
        TARGET_GROUP="${USERNAME}"; \
    fi; \
    if ! id -u "${USERNAME}" >/dev/null 2>&1; then \
        useradd --uid "${USER_UID}" --gid "${TARGET_GROUP}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    usermod -aG sudo "${USERNAME}"; \
    for grp in video render plugdev; do \
        if getent group "${grp}" >/dev/null 2>&1; then usermod -aG "${grp}" "${USERNAME}"; fi; \
    done; \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}"; \
    chmod 0440 "/etc/sudoers.d/${USERNAME}"; \
    mkdir -p /workspace "/home/${USERNAME}/.cache/uv" "/home/${USERNAME}/.local/share/uv" "/home/${USERNAME}/.cache/huggingface"; \
    chown -R "${USER_UID}:${USER_GID}" /workspace "/home/${USERNAME}"

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/tmux.conf /tmp/tmux.conf
RUN chmod +x /usr/local/bin/entrypoint.sh \
    && mv /tmp/tmux.conf "/home/${USERNAME}/.tmux.conf" \
    && chown "${USER_UID}:${USER_GID}" "/home/${USERNAME}/.tmux.conf"

USER ${USERNAME}
WORKDIR /workspace

# Configure shell defaults for interactive terminals
RUN touch "/home/${USERNAME}/.sudo_as_admin_successful" \
    && rosdep update || true \
    && { \
        echo ""; \
        echo "# ROS 2 Jazzy + GNDM workspace setup"; \
        echo "source /opt/ros/${ROS_DISTRO}/setup.bash"; \
        echo "if [ -f /workspace/install/setup.bash ]; then source /workspace/install/setup.bash; fi"; \
        echo "export PATH=\"\$HOME/.local/bin:\$PATH\""; \
        echo "alias gr00t-sim='source /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/activate'"; \
    } >> "/home/${USERNAME}/.bashrc"

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
