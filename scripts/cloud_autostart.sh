#!/usr/bin/env bash
# Boot-time autostart for an unattended cloud VM (GCE startup-script runs it as the repo owner on every boot):
#   1. git pull, dev container up, pull resume checkpoints from the bucket
#   2. start the training plan ONCE per disk (marker training/logs/queue/autostart.done) with a fresh MAX_HOURS budget
#   3. start the AI supervisors (claude,gemini) if .env.agents exists, installing their CLIs if missing
# Settings come from ~/.gndm_env (not in git):
#   GNDM_BUCKET=gs://...   AUTOSTART_PLAN=configs/cloud/plan.txt   AUTOSTART_MAX_HOURS=24   SUPERVISORS=claude,gemini
# Startup-script metadata (set once when the VM is created):
#   #!/bin/bash
#   sudo -iu <user> bash /home/<user>/GNDM/scripts/cloud_autostart.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
exec >>"${HOME}/autostart.log" 2>&1
echo "== autostart $(date -u +%FT%TZ) on $(hostname)"
# shellcheck disable=SC1091
[ -f "${HOME}/.gndm_env" ] && { set -a; . "${HOME}/.gndm_env"; set +a; }

git pull --ff-only -q || echo "git pull failed (continuing with the checked-out version)"
./scripts/dev.sh up || { echo "dev container failed to start"; exit 1; }
[ -n "${GNDM_BUCKET:-}" ] && bash scripts/artifacts_gcs.sh pull resume-set | grep '^\[gcs\]'

mkdir -p training/logs/queue
if [ -f training/logs/queue/autostart.done ]; then
    echo "plan was already autostarted on this disk: leaving resumption to the supervisors"
else
    touch training/logs/queue/autostart.done
    PLAN="${AUTOSTART_PLAN:-configs/cloud/plan.txt}" MAX_HOURS="${AUTOSTART_MAX_HOURS:-24}" SHUTDOWN_WHEN_DONE=1 \
        ./scripts/cloud_train.sh
fi

if [ -f .env.agents ] && [ -f scripts/supervise.sh ] && ! tmux has-session -t gndm-sup 2>/dev/null; then
    if ! command -v claude >/dev/null || ! command -v gemini >/dev/null; then
        command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash - \
                                        && sudo apt-get install -y -qq nodejs; }
        sudo npm install -g -s @anthropic-ai/claude-code @google/gemini-cli
    fi
    sleep 300   # let the first stage get going before the first wake-up
    tmux new -d -s gndm-sup "./scripts/supervise.sh ${SUPERVISORS:-claude,gemini} 30"
    echo "supervisors started (${SUPERVISORS:-claude,gemini})"
else
    [ -f .env.agents ] && [ -f scripts/supervise.sh ] || echo "no .env.agents or scripts/supervise.sh: supervisors not started"
fi
