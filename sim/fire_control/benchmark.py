"""Firing benchmark: every course station in isolation, per weapon (the yardstick for a future fire-control system).

    python sim/fire_control/benchmark.py --policy-config <stack> --weapons m4a1 uts_15 --stations c1 c2 \
        --out .agents/fc_bench [--fire-mode alt] [--fc-log]

Each (weapon, station) run spawns on the station pad, engages its plates with the current executive and stops after
`--seconds`. Output: one course result JSON per run plus `summary.json` / `summary.md` with plates hit, first-shot
hits, rounds, time to first shot, angular error at the trigger and miss distance. Runs are sequential; wrap the
whole call in `flock /workspace/.agents/sim.lock` (robot sims run one at a time).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUTE = REPO / "sim" / "mjcf" / "scenes" / "training_complex_route.json"


def station_starts() -> dict[str, tuple[str, list[float], float]]:
    r = json.loads(ROUTE.read_text(encoding="utf-8"))
    wp = {str(w.get("tag", "")).split(":")[0].replace("station_", ""): w["name"] for w in r["waypoints"]
          if str(w.get("tag", "")).startswith("station_")}
    return {sid: (wp[sid], s["pos"], float(s["yaw"])) for sid, s in r["stations"].items() if sid in wp}


def run_one(args, weapon: str, sid: str, start: tuple[str, list[float], float], out: Path) -> dict:
    wp, pos, yaw = start
    tag = f"{weapon}_{sid}" + (f"_{args.fire_mode}" if args.fire_mode else "")
    res = out / f"{tag}.json"
    cmd = [sys.executable, str(REPO / "sim/runners/run_training_complex.py"), "--quiet", "--seed", "0",
           "--policy-config", args.policy_config, "--weapon", weapon, "--start-wp", wp,
           "--spawn-pose", f"{pos[0]},{pos[1]},{pos[2]},{yaw}", "--max-steps", str(int(args.seconds / 0.005)),
           "--telemetry-out", str(res)]
    if args.fire_mode:
        cmd += ["--fire-mode", args.fire_mode]
    if args.fc_log:
        cmd += ["--fc-log", str(out / f"{tag}.fc.jsonl")]
    subprocess.run(cmd, cwd=REPO, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not res.exists():
        return {"weapon": weapon, "station": sid, "error": "no result"}
    j = json.loads(res.read_text(encoding="utf-8"))
    ex = j.get("executive", {})
    rec = (ex.get("stations") or {}).get(sid, {})
    shots = [s for s in ex.get("shots", []) if s.get("station") == sid]
    tg = rec.get("targets", {})
    first = [s["t"] for s in shots]
    return {
        "weapon": weapon, "station": sid, "targets": len(tg), "hit": sum(1 for t in tg.values() if t.get("hit")),
        "first_shot_hits": sum(1 for t in tg.values() if t.get("first_shot_hit")),
        "trigger_pulls": len(shots), "rounds": (j.get("weapon") or {}).get("modes", {}),
        "t_first_shot": round(min(first) - rec["t_arrive"], 2) if first and rec.get("t_arrive") is not None else None,
        "ang_err_deg_mean": round(st.mean(s["ang_err_deg"] for s in shots), 3) if shots else None,
        "miss_m_mean": round(st.mean(s["miss_dist_m"] for s in shots), 4) if shots else None,
        "no_solution": sum(1 for t in tg.values() if t.get("note") == "never got a firing solution"),
        "falls": j.get("metrics", {}).get("falls"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-config", required=True)
    ap.add_argument("--weapons", nargs="+", default=["m4a1"])
    ap.add_argument("--stations", nargs="+", default=None)
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--fire-mode", default=None, choices=["primary", "alt", "alt_first"])
    ap.add_argument("--fc-log", action="store_true")
    ap.add_argument("--out", default=".agents/fc_bench")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    starts = station_starts()
    sids = args.stations or list(starts)
    rows = []
    for w in args.weapons:
        for sid in sids:
            r = run_one(args, w, sid, starts[sid], out)
            rows.append(r)
            print(json.dumps(r), flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = ["| weapon | station | hit | first-shot | pulls | t first (s) | ang err (deg) | miss (m) | no solution |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['weapon']} | {r['station']} | error | | | | | | |")
            continue
        lines.append(f"| {r['weapon']} | {r['station']} | {r['hit']}/{r['targets']} | {r['first_shot_hits']} | "
                     f"{r['trigger_pulls']} | {r['t_first_shot']} | {r['ang_err_deg_mean']} | {r['miss_m_mean']} | "
                     f"{r['no_solution']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
