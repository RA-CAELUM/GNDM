# Machine profiles

Each `*.env` file describes one training machine. Select one per checkout with

    just machine rtx4060_laptop        # writes .gndm_machine (git-ignored)

or `export GNDM_MACHINE=<name>`. `scripts/train_queue.sh`, `scripts/sync_artifacts.sh` and the `just` recipes read it.

| Profile | GPU | Role (default) |
|---|---|---|
| rtx5070_laptop | RTX 5070 Laptop, 8 GB | soldier (locomotion / skills) |
| rtx4060_laptop | RTX 4060 Laptop, 8 GB | commander / behaviour |
| h100 | H100, 80 GB | soldier at scale, many parallel envs / battles |
| gcp_l4 | Google Cloud g2-standard-16, L4 24 GB | soldier (cloud, 24/7) |

Keys: `GNDM_ROLE`, `NUM_ENVS` (default per training run), `NUM_ENVS_SMALL` (manipulation / skill envs),
`MAX_CONCURRENT_TRAININGS`, `SAVE_INTERVAL`, `TRAIN_TIMEOUT`, `THERMAL_PAUSE_S` (sleep between queued stages so a
laptop can cool; 0 on servers).
