#!/usr/bin/env python3
"""Download the pretrained Unitree G1 rough-terrain / stair-climbing ONNX policy.

Downloads `cagataydev/strands-isaaclab-g1-rough-policy` (Isaac-Velocity-Rough-G1,
trained in NVIDIA Isaac Lab on pyramid stairs [5-23 cm], inverted stairs, boxes,
slopes, and rough terrain with a 17x11 perceptive height_scan) into:
    policies/checkpoints/g1_rough_isaaclab/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "cagataydev/strands-isaaclab-g1-rough-policy"
DEFAULT_OUT_DIR = REPO_ROOT / "policies" / "checkpoints" / "g1_rough_isaaclab"

FILES = [
    ("exported/policy.onnx", "policy.onnx"),
    ("exported/policy.onnx.data", "policy.onnx.data"),
    ("params/env.yaml", "env.yaml"),
    ("record.json", "record.json"),
    ("LICENSE.md", "LICENSE.md"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HuggingFace repo ID")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination directory")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[fetch-stair-policy] Repo : {args.repo_id}")
    print(f"[fetch-stair-policy] Dest : {out_dir}")

    for remote_path, local_name in FILES:
        dest = out_dir / local_name
        if dest.exists() and not args.force:
            print(f"  [ok] {local_name} ({dest.stat().st_size / 1024:.1f} KiB, cached)")
            continue
        cached = Path(hf_hub_download(repo_id=args.repo_id, filename=remote_path))
        shutil.copy2(cached, dest)
        print(f"  [dl] {local_name} ({dest.stat().st_size / 1024:.1f} KiB)")

    print("[fetch-stair-policy] Ready! Verify with `just paintball-stairs`.")


if __name__ == "__main__":
    main()
