#!/usr/bin/env bash
# Source me: loads the active machine profile (configs/machines/<name>.env) into the environment.
# Order: $GNDM_MACHINE, then the per-checkout .gndm_machine file, else rtx5070_laptop.
_gndm_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${GNDM_MACHINE:-}" ] && [ -f "${_gndm_root}/.gndm_machine" ]; then
    GNDM_MACHINE="$(tr -d '[:space:]' < "${_gndm_root}/.gndm_machine")"
fi
GNDM_MACHINE="${GNDM_MACHINE:-rtx5070_laptop}"
_gndm_profile="${_gndm_root}/configs/machines/${GNDM_MACHINE}.env"
if [ ! -f "${_gndm_profile}" ]; then
    echo "[machine] unknown profile '${GNDM_MACHINE}' (see configs/machines/)" >&2
    return 1 2>/dev/null || exit 1
fi
set -a
# shellcheck disable=SC1090
source "${_gndm_profile}"
set +a
export GNDM_MACHINE
# short host tag for run names / logs: profile name unless GNDM_HOST_TAG is set
export GNDM_HOST_TAG="${GNDM_HOST_TAG:-${GNDM_MACHINE}}"
