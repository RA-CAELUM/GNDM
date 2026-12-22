#!/usr/bin/env bash
# Download the git-ignored motion datasets (see datasets/*/README.md for provenance and licences).
#   lafan1_g1: LAFAN1 retargeted to Unitree G1 (HF lvhaidong/LAFAN1_Retargeting_Dataset, g1/*.csv, 87 MB)
#              retarget BSD-3 (Unitree); underlying LAFAN1 mocap CC BY-NC-ND 4.0 -> non-commercial only.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
D="${ROOT}/datasets/lafan1_g1"; mkdir -p "${D}"
REPO="https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset"
files=$(curl -sf -m 30 "https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset" | python3 -c "
import json, sys
print(' '.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']
               if s['rfilename'].startswith('g1/') and s['rfilename'].endswith('.csv')))")
n=0
for f in ${files}; do
    out="${D}/$(basename "${f}")"
    [ -s "${out}" ] && continue
    curl -sfL -m 300 -o "${out}" "${REPO}/resolve/main/${f}"; n=$((n + 1))
done
[ -s "${D}/LICENSE_retarget_BSD3" ] || curl -sfL -m 30 -o "${D}/LICENSE_retarget_BSD3" "${REPO}/resolve/main/LICENSE"
echo "[datasets] lafan1_g1: $(ls "${D}"/*.csv | wc -l) clips (${n} downloaded now)"

# amass_g1: AMASS subset retargeted to G1 (HF ember-lab-berkeley/AMASS_Retargeted_for_G1), converted to the same
#           CSV layout by category. Needs numpy -> runs with the training venv (inside the dev container).
PY="${GNDM_TRAIN_PY:-${ROOT}/.venv_train/bin/python}"
if [ "${SKIP_AMASS:-0}" = 1 ]; then
    echo "[datasets] amass_g1: skipped (SKIP_AMASS=1)"
elif [ -x "${PY}" ]; then
    LD_LIBRARY_PATH= "${PY}" "${ROOT}/training/scripts/mocap/fetch_amass_g1.py" --out "${ROOT}/datasets/amass_g1" | tail -2
else
    echo "[datasets] amass_g1: no ${PY} (run inside the dev container after 'just setup-train')"
fi

# mixamo_g1: licensed FBX cannot be downloaded here. Converted clips come from your bucket
# (scripts/artifacts_gcs.sh pull datasets) or are rebuilt from datasets/mixamo/raw/*.fbx with `just mixamo-build`.
n_mx=$( (ls "${ROOT}"/datasets/mixamo_g1/*.csv 2>/dev/null || true) | wc -l)
n_fbx=$( (ls "${ROOT}"/datasets/mixamo/raw/*.fbx 2>/dev/null || true) | wc -l)
echo "[datasets] mixamo_g1: ${n_mx} clips (raw FBX present: ${n_fbx})$([ "${n_mx}" = 0 ] && echo ' -> pull from your bucket or just mixamo-build')"
