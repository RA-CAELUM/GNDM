#!/bin/bash
# prep12.sh <model.pt> <tag>: export ckpt + copy tuned r10_21300b router config
PT=$1; TAG=$2; F=/workspace/.agents/teamwork/worker_loco/fix1; D=$F/$TAG; mkdir -p $D; cd /workspace
LD_LIBRARY_PATH="" /workspace/.venv_train/bin/python training/scripts/export_ckpt_onnx.py $PT --out $D/src.onnx >/dev/null 2>&1
LD_LIBRARY_PATH="" /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python training/scripts/export_to_gndm.py $D/src.onnx --v2 --out-dir $D --config-out $D/config_gen.yaml >/dev/null 2>&1
sed "s#^checkpoint_path:.*#checkpoint_path: .agents/teamwork/worker_loco/fix1/$TAG/policy.onnx#" $F/r10_21300b/config.yaml > $D/config.yaml
ls -la $D/policy.onnx
