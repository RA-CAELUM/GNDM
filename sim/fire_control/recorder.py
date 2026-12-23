"""Engagement recorder: per-tick aim / sensor / truth log of every target engagement, plus every shot.

Output: JSONL, one record per line (kind = "tick" | "shot" | "outcome"). This is the dataset for
  * the per-target miss diagnosis (was there ever a firing solution? aim error vs tolerance, range error),
  * fitting sensor noise models against truth, and
  * offline replay / evaluation of a future FireControl implementation (sim/fire_control/interfaces.py).

Enable on the course runner with `--fc-log PATH` (sim/runners/run_training_complex.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class EngagementRecorder:
    def __init__(self, path: str | Path, *, every_n_ticks: int = 5) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self.every = max(1, int(every_n_ticks))
        self._n = 0
        self.n_records = 0

    def _write(self, rec: dict[str, Any]) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.n_records += 1

    def tick(self, *, t: float, station: str, target: str, moving: bool, truth_w, muzzle_w, fwd_w,
             yaw_err: float, pit_err: float, fire_tol: float, aim_yaw_cmd: float, aim_pitch_cmd: float,
             laser_range: float | None, truth_range: float, gun_cam_px: tuple[float, float] | None,
             weapon: dict[str, Any] | None, settled: bool, blocked: bool) -> None:
        self._n += 1
        if self._n % self.every:
            return
        self._write({
            "kind": "tick", "t": round(t, 3), "station": station, "target": target, "moving": moving,
            "truth_w": [round(float(v), 4) for v in truth_w], "muzzle_w": [round(float(v), 4) for v in muzzle_w],
            "fwd_w": [round(float(v), 5) for v in fwd_w],
            "yaw_err_deg": round(math.degrees(yaw_err), 3), "pit_err_deg": round(math.degrees(pit_err), 3),
            "fire_tol_deg": round(math.degrees(fire_tol), 3), "aim_cmd": [round(aim_yaw_cmd, 4), round(aim_pitch_cmd, 4)],
            "laser_range_m": None if laser_range is None else round(laser_range, 3), "truth_range_m": round(truth_range, 3),
            "gun_cam_px": None if gun_cam_px is None else [round(gun_cam_px[0], 1), round(gun_cam_px[1], 1)],
            "weapon": weapon, "settled": settled, "blocked": blocked,
        })

    def shot(self, shot: dict[str, Any]) -> None:
        self._write({"kind": "shot", **{k: v for k, v in shot.items() if not k.startswith("_")}})

    def outcome(self, station: str, target: str, rec: dict[str, Any]) -> None:
        self._write({"kind": "outcome", "station": station, "target": target, **rec})

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()
