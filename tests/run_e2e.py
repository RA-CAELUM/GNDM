#!/usr/bin/env python3
"""Tiered E2E `unittest` runner for GNDM General Soldier Policy & Obstacle Course.

Usage:
    LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier all -v
    LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 1 -v
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TIER_PATTERNS = {
    "1": "test_tier1_*.py",
    "2": "test_tier2_*.py",
    "3": "test_tier3_*.py",
    "4": "test_tier4_*.py",
    "all": "test_*.py",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GNDM 4-tier opaque-box E2E tests.")
    parser.add_argument(
        "--tier",
        default="all",
        choices=("1", "2", "3", "4", "all"),
        help="Test tier to execute (1, 2, 3, 4, or all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose unittest output")
    parser.add_argument("--failfast", action="store_true", help="Stop on first failure/error")
    args = parser.parse_args()

    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=str(TESTS_DIR),
        pattern=TIER_PATTERNS[args.tier],
        top_level_dir=str(REPO_ROOT),
    )
    runner = unittest.TextTestRunner(
        verbosity=2 if args.verbose else 1,
        failfast=args.failfast,
    )
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
