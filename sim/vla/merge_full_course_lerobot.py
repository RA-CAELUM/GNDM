#!/usr/bin/env python3
"""Merge the 4 full-course shards (48 episodes) + 81 bimanual recovery episodes into one
unified-prompt LeRobot v2 dataset (`datasets/g1_plus_full_course_vla_lerobot/`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

from sim.vla.collect_full_course_vla_dataset import UNIFIED_PROMPT
from sim.vla.collect_g1_sonic_lerobot_dataset import build_modality_json

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "datasets" / "g1_plus_full_course_vla_lerobot"
SHARDS = [REPO_ROOT / "datasets" / f"g1_fc_shard_{i}" for i in range(4)]
REC_SRC = REPO_ROOT / "datasets" / "g1_plus_cqb_sonic_lerobot"


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "meta").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "videos" / "chunk-000" / "observation.images.ego_view").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "videos" / "chunk-000" / "observation.images.foveated_crop").mkdir(parents=True, exist_ok=True)

    sources: list[tuple[Path, int]] = []
    # 1. All 48 full-course sequential episodes (4 shards x 12)
    for sh in SHARDS:
        for pq_p in sorted((sh / "data" / "chunk-000").glob("episode_*.parquet")):
            src_ep = int(pq_p.stem.split("_")[1])
            sources.append((sh, src_ep))
    # 2. All 81 live-SONIC bimanual recovery episodes (task_index == 0 in v1 dataset)
    for pq_p in sorted((REC_SRC / "data" / "chunk-000").glob("episode_*.parquet")):
        tbl_t = pq.read_table(pq_p, columns=["task_index"])
        if int(tbl_t["task_index"][0].as_py()) == 0:
            src_ep = int(pq_p.stem.split("_")[1])
            sources.append((REC_SRC, src_ep))

    ep_idx = 0
    global_idx = 0
    episodes_meta = []

    for src_dir, src_ep in sources:
        src_pq = src_dir / "data" / "chunk-000" / f"episode_{src_ep:06d}.parquet"
        tbl = pq.read_table(src_pq)
        n = len(tbl)
        # Re-index episode_index, index, and unify task_index / annotation to 0 (UNIFIED_PROMPT)
        new_tbl = pa.table({
            "observation.state": tbl["observation.state"],
            "action": tbl["action"],
            "timestamp": tbl["timestamp"],
            "annotation.human.task_description": pa.array([0] * n, type=pa.int64()),
            "task_index": pa.array([0] * n, type=pa.int64()),
            "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
            "next.reward": tbl["next.reward"],
            "next.done": tbl["next.done"],
        })
        pq.write_table(new_tbl, OUT_DIR / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        for vid_key in ("observation.images.ego_view", "observation.images.foveated_crop"):
            shutil.copy2(
                src_dir / "videos" / "chunk-000" / vid_key / f"episode_{src_ep:06d}.mp4",
                OUT_DIR / "videos" / "chunk-000" / vid_key / f"episode_{ep_idx:06d}.mp4",
            )
        episodes_meta.append({"episode_index": ep_idx, "tasks": [UNIFIED_PROMPT], "length": n})
        ep_idx += 1
        global_idx += n

    (OUT_DIR / "meta" / "modality.json").write_text(json.dumps(build_modality_json(), indent=2))
    (OUT_DIR / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": UNIFIED_PROMPT}) + "\n")
    with (OUT_DIR / "meta" / "episodes.jsonl").open("w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")

    info = {
        "codebase_version": "v2.0",
        "robot_type": "unitree_g1_plus_sonic",
        "total_episodes": ep_idx,
        "total_frames": global_idx,
        "total_tasks": 1,
        "total_videos": ep_idx * 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 25,
        "splits": {"train": f"0:{ep_idx}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [70]},
            "action": {"dtype": "float32", "shape": [104]},
            "observation.images.ego_view": {"dtype": "video", "shape": [240, 320, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
            "observation.images.foveated_crop": {"dtype": "video", "shape": [240, 320, 3], "video_info": {"video.fps": 25.0, "video.codec": "h264"}},
        },
    }
    (OUT_DIR / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(f"MERGED UNIFIED DATASET -> {OUT_DIR} | episodes={ep_idx} | total_frames={global_idx}", flush=True)


if __name__ == "__main__":
    main()
