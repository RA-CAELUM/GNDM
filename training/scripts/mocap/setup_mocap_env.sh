#!/usr/bin/env bash
# Python 3.11 venv with Blender-as-a-module (bpy, headless; ~520 MB) for reading FBX animation files.
# Only needed to (re)convert Mixamo FBX -> joint positions; the retarget step runs in .venv_train.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
V="${ROOT}/.venv_mocap"
[ -x "${V}/bin/python" ] || uv venv -q -p 3.11 "${V}"
VIRTUAL_ENV="${V}" uv pip install -q "bpy==4.2.0" "numpy<2"
"${V}/bin/python" -c "import bpy; print('bpy', bpy.app.version_string)"
