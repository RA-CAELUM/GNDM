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
