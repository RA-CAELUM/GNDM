#!/usr/bin/env bash
# Milestone media: record one Training Complex run and publish MP4 + GIF + PNG stills to the GNDMF footage repo.
#
#   scripts/milestone_media.sh NAME ["one-line note"]
#
# Env:
#   POLICY_CFG   policy config for the run        (default: the runner's default, the deployed stack)
#   SEED         rollout seed                      (default 0)
#   MP4          use this existing MP4 instead of running the sim (skips the rollout)
#   GIF_START    GIF start, seconds into the MP4   (default: 25% of the video)
#   GIF_LEN      GIF length in seconds             (default 12)
#   GNDMF_DIR    footage repo checkout             (default: ../GNDMF next to this repo; cloned if missing)
#   GNDMF_URL    clone URL                         (default git@github.com:RA-CAELUM/GNDMF.git)
#   PUSH=0       commit in GNDMF but do not push
#
# The rollout is the normal zero-cheat-force harness (sim/runners/run_training_complex.py --record); rendering only
# reads state. It runs inside the gndm-dev container under the sim lock, one sim at a time.
set -euo pipefail

NAME="${1:?usage: scripts/milestone_media.sh NAME [\"note\"]}"
NOTE="${2:-}"
SLUG="$(date -u +%Y-%m-%d)_$(echo "$NAME" | tr -c 'A-Za-z0-9._-' '_' | sed 's/_*$//')"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/.agents/milestones/$SLUG"
GNDMF_DIR="${GNDMF_DIR:-$(dirname "$ROOT")/GNDMF}"
GNDMF_URL="${GNDMF_URL:-git@github.com:RA-CAELUM/GNDMF.git}"
GIF_LEN="${GIF_LEN:-12}"
mkdir -p "$WORK"

# ---- 1. rollout -> MP4 + telemetry --------------------------------------------------------------------------
if [[ -n "${MP4:-}" ]]; then
    cp "$MP4" "$WORK/run.mp4"
else
    REL="${WORK#"$ROOT"/}"
    ARGS="--seed ${SEED:-0} --quiet --record /workspace/$REL/run.mp4 --telemetry-out /workspace/$REL/telemetry.json"
    [[ -n "${POLICY_CFG:-}" ]] && ARGS="$ARGS --policy-config $POLICY_CFG"
    CMD="cd /workspace && flock /workspace/.agents/sim.lock env LD_LIBRARY_PATH='' MUJOCO_GL=egl \
        thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python sim/runners/run_training_complex.py $ARGS"
    echo "[milestone] rollout -> $WORK/run.mp4"
    if [[ -f /.dockerenv ]]; then bash -c "$CMD"; else docker exec gndm-dev bash -c "$CMD"; fi || \
        echo "[milestone] rollout exited non-zero (a failed run is still footage; continuing)"
fi
[[ -s "$WORK/run.mp4" ]] || { echo "[milestone] no MP4 produced" >&2; exit 1; }

# ---- 2. GIF + stills -----------------------------------------------------------------------------------------
DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WORK/run.mp4")"
GIF_START="${GIF_START:-$(awk -v d="$DUR" 'BEGIN{printf "%.1f", d*0.25}')}"
MID="$(awk -v s="$GIF_START" -v l="$GIF_LEN" 'BEGIN{printf "%.1f", s+l/2}')"
ffmpeg -y -loglevel error -ss "$GIF_START" -t "$GIF_LEN" -i "$WORK/run.mp4" \
    -vf "fps=12,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" \
    "$WORK/preview.gif"
ffmpeg -y -loglevel error -ss "$MID" -i "$WORK/run.mp4" -frames:v 1 "$WORK/still.png"
ffmpeg -y -loglevel error -sseof -1 -i "$WORK/run.mp4" -update 1 -frames:v 1 "$WORK/result.png"

# GitHub rejects files > 100 MB: re-encode smaller if needed.
if (( $(stat -c %s "$WORK/run.mp4") > 90*1024*1024 )); then
    echo "[milestone] MP4 > 90 MB, re-encoding at 720p / crf 30"
    ffmpeg -y -loglevel error -i "$WORK/run.mp4" -vf scale=-2:540 -c:v libx264 -crf 30 -preset slow \
        -pix_fmt yuv420p -movflags +faststart "$WORK/run_small.mp4" && mv "$WORK/run_small.mp4" "$WORK/run.mp4"
fi

# ---- 3. publish to GNDMF ------------------------------------------------------------------------------------
[[ -d "$GNDMF_DIR/.git" ]] || git clone "$GNDMF_URL" "$GNDMF_DIR"
DEST="$GNDMF_DIR/milestones/$SLUG"
mkdir -p "$DEST"
cp "$WORK"/{run.mp4,preview.gif,still.png,result.png} "$DEST/"
[[ -f "$WORK/telemetry.json" ]] && cp "$WORK/telemetry.json" "$DEST/"
SUMMARY="$(python3 - "$WORK/telemetry.json" <<'EOF' 2>/dev/null || true
import json, sys
t = json.load(open(sys.argv[1]))
keys = ("score", "completed", "route_fraction", "sim_time_s", "exit_reason")
print(", ".join(f"{k}={t[k]}" for k in keys if k in t))
EOF
)"
GNDM_REV="$(git -C "$ROOT" rev-parse --short HEAD)"
cat > "$DEST/README.md" <<EOF
# $NAME

$NOTE

![preview](preview.gif)

| | |
|---|---|
| Date (UTC) | $(date -u +%Y-%m-%dT%H:%MZ) |
| GNDM commit | \`$GNDM_REV\` |
| Policy config | \`${POLICY_CFG:-default (deployed stack)}\` |
| Seed | ${SEED:-0} |
| Result | ${SUMMARY:-see telemetry.json} |

Full run: [run.mp4](run.mp4) · still: [still.png](still.png) · final frame: [result.png](result.png)

Zero \`qfrc_applied\` / \`xfrc_applied\`: the robot moves only through its own joint torques.
EOF

IDX="$GNDMF_DIR/README.md"
if [[ ! -f "$IDX" ]]; then
    cat > "$IDX" <<'EOF'
# GNDMF: GNDM milestone footage

Footage of the GNDM Unitree G1 general soldier policy in MuJoCo, one folder per milestone (newest first).
Every clip is a real rollout with zero cheat forces.

| Date | Milestone | Preview | Result |
|---|---|---|---|
EOF
fi
ROW="| ${SLUG%%_*} | [$NAME](milestones/$SLUG/) | <img src=\"milestones/$SLUG/preview.gif\" width=\"240\"> | ${SUMMARY:-} |"
python3 - "$IDX" "$ROW" <<'EOF'
import sys
p, row = sys.argv[1], sys.argv[2]
lines = open(p).read().splitlines()
i = next(k for k, l in enumerate(lines) if l.startswith("|---")) + 1
lines.insert(i, row)
open(p, "w").write("\n".join(lines) + "\n")
EOF

cd "$GNDMF_DIR"
git add -A "milestones/$SLUG" README.md
git commit -q -m "milestone: $NAME" && echo "[milestone] committed in $GNDMF_DIR"
if [[ "${PUSH:-1}" == 1 ]]; then
    git push -q -u origin HEAD:main && echo "[milestone] pushed to $(git remote get-url origin)"
fi
echo "[milestone] done: $DEST"
