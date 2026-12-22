#!/usr/bin/env bash
# Wake an AI coding agent every N minutes to supervise cloud training (playbook: AGENTS.md, prompt:
# .agents/supervisor/prompt.md, memory: .agents/supervisor/journal.md). One agent acts at a time (flock).
#
#   ./scripts/supervise.sh AGENTS [INTERVAL_MIN]          e.g.  ./scripts/supervise.sh claude 30
#     AGENTS        one name, or a comma list to rotate per wake-up: claude,codex,gemini
#                   Fallback: if the scheduled agent fails or reports a usage/rate limit (e.g. Claude's 5-hour
#                   window), the next agent in the list takes the same wake-up, so `claude,gemini` alternates
#                   and covers for whichever one is out of quota.
#     INTERVAL_MIN  minutes between wake-ups (default 30)
#   Run it in tmux:  tmux new -d -s gndm-sup './scripts/supervise.sh claude 30'
#
# Built-in agents (headless flags as of late 2026; check `<cli> --help` if one changed):
#   claude   Claude Code      claude -p ... with an allow-list of tools
#   codex    OpenAI Codex CLI codex exec ... (sandbox bypassed: it must reach Docker; this VM is disposable)
#   gemini   Gemini CLI       gemini -p ... --yolo   (Google's headless option; Antigravity is a desktop IDE)
#   custom   any other CLI:   SUPERVISOR_CMD='<command that reads the prompt from "$PROMPT_FILE">'
#            e.g. Kimi or Grok through their own CLI or a multi-model CLI (see docs/CLOUD.md)
# API keys: put them in .env.agents (git-ignored), e.g. ANTHROPIC_API_KEY=..., OPENAI_API_KEY=...; it is sourced.
# The loop ends one wake-up after the plan is done (train_status exit 2).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}" || exit 1
IFS=',' read -r -a AGENTS <<< "${1:?agent name(s): claude|codex|gemini|custom}"
INTERVAL=$(( ${2:-30} * 60 ))
SUP=.agents/supervisor; mkdir -p "${SUP}/logs"
export PROMPT_FILE="${ROOT}/${SUP}/prompt.md"
[ -f .env.agents ] && { set -a; . ./.env.agents; set +a; }

run_agent() {  # run_agent <name>
    local prompt; prompt="$(cat "${PROMPT_FILE}") Your agent name: $1."
    case "$1" in
        claude)
            claude -p "${prompt}" --max-turns 25 --allowedTools \
                "Read" "Grep" "Glob" \
                "Bash(./scripts/train_status.sh:*)" "Bash(./scripts/cloud_train.sh:*)" \
                "Bash(bash scripts/artifacts_gcs.sh:*)" "Bash(./scripts/dev.sh exec:*)" \
                "Bash(tail:*)" "Bash(grep:*)" "Bash(cp configs/cloud/plan.txt:*)" \
                "Edit(.agents/supervisor/journal.md)" "Write(configs/cloud/plan_*.txt)" "Edit(configs/cloud/plan_*.txt)" ;;
        codex)  codex exec --dangerously-bypass-approvals-and-sandbox "${prompt}" ;;
        gemini) gemini -p "${prompt}" --yolo ;;
        custom) bash -c "${SUPERVISOR_CMD:?set SUPERVISOR_CMD}" ;;
        *) echo "unknown agent $1"; return 2 ;;
    esac
}

k=0; last=0
while :; do
    a="${AGENTS[$(( k % ${#AGENTS[@]} ))]}"; k=$((k + 1))
    ./scripts/train_status.sh >/dev/null 2>&1; st=$?
    ts=$(date -u +%Y%m%dT%H%MZ)
    echo "[supervise] ${ts} wake ${a} (status ${st})"
    for j in $(seq 0 $(( ${#AGENTS[@]} - 1 ))); do
        b="${AGENTS[$(( (k - 1 + j) % ${#AGENTS[@]} ))]}"
        log="${SUP}/logs/${ts}-${b}.log"
        flock -w 600 "${SUP}/.lock" timeout 20m bash -c "$(declare -f run_agent); run_agent '${b}'" > "${log}" 2>&1
        rc=$?
        if [ "${rc}" = 0 ] && ! tail -n 20 "${log}" | grep -qiE "usage limit|limit reached|rate.?limit|quota|resource.?exhausted|\b429\b|credit balance"; then
            break
        fi
        echo "[supervise] ${b} failed or is out of quota (exit ${rc}, see ${log}); handing this wake-up to the next agent"
    done
    if [ "${st}" = 2 ]; then
        [ "${last}" = 1 ] && { echo "[supervise] plan done, final wake-up finished"; exit 0; }
        last=1
    fi
    sleep "${INTERVAL}"
done
