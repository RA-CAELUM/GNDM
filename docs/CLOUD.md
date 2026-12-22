# Training on a cloud GPU (Google Cloud)

From a fresh VM to training in three commands, with optional AI agents watching the run.
Target: GCP `g2-standard-8` / `g2-standard-16` (one NVIDIA L4, 24 GB) on a Deep Learning VM image.
Profile: `configs/machines/gcp_l4.env` (4096 envs, no thermal pauses).

## 0. Once: project, bucket, VM

The $300 free trial cannot use GPUs. Activate the full account first (the remaining credit is kept), add a budget
alert, and request quota `GPUs (all regions) = 1` and `NVIDIA L4 GPUs = 1` in your region.

```bash
BUCKET=gs://gndm-$RANDOM            # pick a globally unique name; note it
gcloud storage buckets create $BUCKET --location=us-central1

gcloud compute images list --project deeplearning-platform-release \
  --filter="family~common-cu12[89]|common-cu13" --format="value(family)" | sort -u
# pick a CUDA 12.8+ family: the dev image is CUDA 12.8 and MuJoCo-Warp JIT-compiles kernels, which needs driver >= 570

gcloud compute instances create gndm-l4 --zone=us-central1-a \
  --machine-type=g2-standard-8 --maintenance-policy=TERMINATE \
  --image-project=deeplearning-platform-release --image-family=<family> \
  --boot-disk-size=150GB --boot-disk-type=pd-balanced \
  --metadata=install-nvidia-driver=True --scopes=storage-rw
# cheaper, can be preempted:  --provisioning-model=SPOT --instance-termination-action=STOP
```

## 1. Laptop: upload what the cloud resumes from

Code moves through git: commit and push first. Checkpoints move through the bucket:

```bash
export GNDM_BUCKET=$BUCKET
scripts/artifacts_gcs.sh push policies
scripts/artifacts_gcs.sh push resume-set          # runs listed in configs/cloud/resume_runs.txt (newest .pt only)
scripts/artifacts_gcs.sh push datasets            # Mixamo FBX + all converted motion clips (licensed: private bucket)
```

## 2. VM: clone, bootstrap, train

```bash
gcloud compute ssh gndm-l4 --zone=us-central1-a
# GitHub access for a private repo: `gh auth login`, or add a deploy key
git clone git@github.com:RA-CAELUM/GNDM.git && cd GNDM
export GNDM_BUCKET=gs://<bucket>
./scripts/cloud_bootstrap.sh                      # checks, container, venv, datasets, artifacts, smoke test
SHUTDOWN_WHEN_DONE=1 ./scripts/cloud_train.sh     # runs configs/cloud/plan.txt in tmux; pushes runs; powers off
./scripts/train_status.sh                         # any time
```

Edit `configs/cloud/plan.txt` (and `resume_runs.txt`) on the laptop, commit, push and `git pull` on the VM to change
what runs. Run names get `-gcp_l4` appended.

## 3. Laptop: bring results back

```bash
scripts/artifacts_gcs.sh pull mine gcp_l4         # every run the VM trained (newest checkpoint each)
```

Then export and evaluate locally (course runs, forward-walk gate) as usual.

## AI supervisors

`scripts/supervise.sh` wakes an agent CLI every N minutes. The agent runs `scripts/train_status.sh`, reads
`.agents/supervisor/journal.md`, acts only as the playbook in `AGENTS.md` allows (restart a crashed or hung stage,
halve envs after OOM, re-push artifacts) and appends one journal entry. The journal is the shared memory, so
different agents can take turns.

```bash
cat > .env.agents <<'EOF'          # git-ignored; give each key a spending limit at the provider
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
EOF
tmux new -d -s gndm-sup './scripts/supervise.sh claude 30'          # one agent, every 30 min
tmux new -d -s gndm-sup './scripts/supervise.sh claude,codex 30'    # rotate agents per wake-up
```

| Agent | Install on the VM | How `supervise.sh` runs it |
|---|---|---|
| Claude Code | `npm i -g @anthropic-ai/claude-code` | `claude -p` with a tool allow-list (built in) |
| OpenAI Codex | `npm i -g @openai/codex` | `codex exec` (built in) |
| Google: Gemini CLI | `npm i -g @google/gemini-cli` | `gemini -p --yolo` (built in) |
| Google Antigravity | desktop IDE, no headless mode | open the VM over Remote-SSH from your laptop and watch interactively; for unattended runs use Gemini CLI |
| Kimi (Moonshot) | Kimi's own CLI, or Claude Code pointed at Moonshot's Anthropic-compatible API | `custom`, e.g. `SUPERVISOR_CMD='ANTHROPIC_BASE_URL=https://api.moonshot.ai/anthropic ANTHROPIC_AUTH_TOKEN=$MOONSHOT_API_KEY claude -p "$(cat "$PROMPT_FILE")" --max-turns 25 --allowedTools "Read" "Bash(./scripts/train_status.sh:*)" "Bash(tail:*)" "Edit(.agents/supervisor/journal.md)"'` |
| Grok (xAI) | a multi-model CLI with an xAI key (e.g. opencode, aider) | `custom`, e.g. `SUPERVISOR_CMD='opencode run --model xai/<grok model> "$(cat "$PROMPT_FILE")"'` |

CLI flags and endpoints change. Check each tool's `--help` and docs before relying on the `custom` examples.

### Recommendations

- **One supervisor at a time.** Training only needs checking every 30-60 min. Several agents at once cost several
  times as much and can fight (two restarts of the same stage). `supervise.sh` serialises wake-ups with a lock;
  rotating agents is fine, running parallel loops is not.
- **Least privilege.** The VM's service account should only reach the bucket (`--scopes=storage-rw`), so an agent
  cannot create machines or touch billing. Use separate API keys with spending caps.
- **The VM is disposable**: no personal credentials beyond a read-only deploy key and the agent keys.
- **Shut down when done.** `SHUTDOWN_WHEN_DONE=1` powers the VM off after the plan and the bucket push; a stopped
  VM bills only its disk.

## 24-hour runs: Claude and Gemini taking turns

`./scripts/supervise.sh claude,gemini 30` alternates the two agents on every wake-up, and if one fails or reports a
usage/rate limit (Claude's 5-hour window, Gemini's daily quota), the other takes that same wake-up. They share
context through `.agents/supervisor/journal.md`, so neither needs the other's chat history.

One-time setup on the VM host (not in the container):

```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash - && sudo apt-get install -y nodejs
sudo npm install -g @anthropic-ai/claude-code @google/gemini-cli
# Claude: on the laptop run `claude setup-token` (subscription login), then on the VM:
echo 'CLAUDE_CODE_OAUTH_TOKEN=<token>' >> .env.agents
# Gemini: free API key from https://aistudio.google.com/apikey
echo 'GEMINI_API_KEY=<key>' >> .env.agents
chmod 600 .env.agents
tmux new -d -s gndm-sup './scripts/supervise.sh claude,gemini 30'
```

Each wake-up costs a few thousand tokens, so 48 wake-ups a day fit comfortably. The Claude wake-ups count against
the same subscription limit as your interactive Claude sessions.
