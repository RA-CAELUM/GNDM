#!/usr/bin/env python3
"""Headless autonomous General Soldier Policy rollout on the GNDM Combat Obstacle Course.

Runs the full course end-to-end with ZERO cheat forces (`qfrc_applied == 0`, `xfrc_applied == 0`,
elastic band disabled): combat shooting at `wp_start`, physical one-hand door push, hurdle,
two-hand movable-crate shove, 2-tier crate climb, physical foot-kick door breach (29-DOF RL
KICK skill), ramp ascent to the elevated finish deck and final target engagement.

Usage:
    python sim/runners/run_soldier_course.py --scene combat_obstacle_course --no-band --headless \
        --telemetry-out /tmp/course.json

Exit codes:
    0  course completed (all stages + all 7 waypoints, no fall, zero cheat forces)
    2  invalid CLI arguments / scene (argparse)
    3  robot fell
    4  cheat external force detected (qfrc_applied / xfrc_applied != 0)
    5  stall / executive failure
    6  incomplete (step budget exhausted before completion)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COURSE_SCENES = ("combat_obstacle_course", "course")
DEFAULT_POLICY_CONFIG = REPO_ROOT / "sim" / "configs" / "gndm_unified_policy_config.yaml"

EXIT_OK = 0
EXIT_FELL = 3
EXIT_CHEAT = 4
EXIT_STALL = 5
EXIT_INCOMPLETE = 6


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Autonomous General Soldier Policy rollout on the Combat Obstacle Course (zero cheat forces)."
    )
    ap.add_argument("--scene", default="combat_obstacle_course", choices=list(COURSE_SCENES),
                    help="Course scene key (default: combat_obstacle_course)")
    ap.add_argument("--no-band", action="store_true",
                    help="Disable the virtual elastic support band (always enforced for autonomous evaluation)")
    ap.add_argument("--with-band", action="store_true",
                    help="DEBUG ONLY: keep the elastic band enabled (injects xfrc_applied -> run is reported as cheat)")
    ap.add_argument("--headless", action="store_true",
                    help="Run without any GUI (offscreen/EGL safe). The runner is always headless.")
    ap.add_argument("--max-steps", type=int, default=60000,
                    help="Physics step budget (dt = 5 ms; default 60000 = 300 s simulated)")
    ap.add_argument("--telemetry-out", type=Path, default=None,
                    help="Write the PhysicsTelemetryRecorder + executive summary JSON here")
    ap.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG,
                    help="StairPolicyRouter YAML (COMBAT/GENERAL/KICK checkpoints)")
    ap.add_argument("--seed", type=int, default=0, help="Seed for projectile spread RNG (and --spawn-jitter)")
    ap.add_argument("--spawn-jitter", type=float, default=0.0,
                    help="Robustness testing: perturb the start spawn by U(-j, j) m in x/y and U(-j, j) rad yaw "
                         "(seeded by --seed; max 0.25)")
    ap.add_argument("--quiet", action="store_true", help="Less console output")
    ap.add_argument("--dev-start-stage", default=None,
                    help="DEVELOPMENT ONLY: begin at this executive stage from --dev-spawn (never 'completed')")
    ap.add_argument("--dev-spawn", default=None, help="DEVELOPMENT ONLY: x,y,yaw spawn override")
    ap.add_argument("--debug-every", type=float, default=0.0, help="Print executive/robot state every N sim seconds")
    return ap


def run_course(
    *,
    scene: str = "combat_obstacle_course",
    with_band: bool = False,
    max_steps: int = 60000,
    policy_config: Path = DEFAULT_POLICY_CONFIG,
    seed: int = 0,
    quiet: bool = False,
    step_callback: Callable[[dict[str, Any]], None] | None = None,
    dev_start_stage: str | None = None,
    dev_spawn: tuple[float, float, float] | None = None,
    debug_every: float = 0.0,
    spawn_jitter: float = 0.0,
) -> tuple[int, dict[str, Any]]:
    """Run the General Soldier course rollout. Returns `(exit_code, summary_dict)`.

    `step_callback(ctx)` (optional) is invoked after every physics step with
    `{"step", "sim_env", "soldier", "router", "bullets", "telemetry"}` (e.g. for GIF capture).
    """
    import random

    random.seed(seed)
    np.random.seed(seed)

    from policies.general_soldier import GeneralSoldierPolicy
    from sim.runners.run_paintball_sim import create_paintball_runtime

    log = (lambda _m: None) if quiet else (lambda m: print(m, flush=True))
    spawn_override = None if dev_spawn is None else (dev_spawn[0], dev_spawn[1], 0.0, dev_spawn[2])
    jitter = float(np.clip(spawn_jitter, 0.0, 0.25))
    if spawn_override is None and jitter > 0.0:
        from sim.runners.run_paintball_sim import SCENE_FILES, _resolve_spawn

        sx, sy, sz, syaw = _resolve_spawn("course", SCENE_FILES["course"], "start")
        rng = np.random.default_rng(seed)
        dx, dy, dyaw = rng.uniform(-jitter, jitter, size=3)
        spawn_override = (sx + float(dx), sy + float(dy), sz, syaw + float(dyaw))
        log(f"[run_soldier_course] spawn jitter: dx={dx:+.3f} m dy={dy:+.3f} m dyaw={dyaw:+.3f} rad (seed {seed})")
    rt = create_paintball_runtime(
        scene=scene,
        spawn="start",
        spawn_override=spawn_override,
        no_band=not with_band,
        with_rifle=True,
        headless=True,
        stair_config=policy_config,
        enable_telemetry=True,
    )
    sim = rt["sim"]
    sim_env = rt["sim_env"]
    router = rt["stair_router"]
    offhand = rt["offhand"]
    bullets = rt["bullets"]
    tel = rt["telemetry"]
    m = sim_env.mj_model
    d = sim_env.mj_data
    dt = float(m.opt.timestep)

    soldier = GeneralSoldierPolicy(m, router, offhand, bullets, sim_dt=dt, log=log)
    if dev_start_stage:
        soldier.dev_jump_to_stage(dev_start_stage)
    dbg_every = max(1, int(round(debug_every / dt))) if debug_every > 0 else 0
    log(
        f"[run_soldier_course] scene={rt['arena_xml'].name} dt={dt} band={'ON (cheat!)' if with_band else 'OFF'} "
        f"kick_skill={router.has_kick_skill} athletic={router.athletic_policy is not None} max_steps={max_steps}"
    )

    exit_code = EXIT_INCOMPLETE
    reason = "step budget exhausted"
    t_wall = time.time()
    steps = 0
    try:
        for steps in range(1, max_steps + 1):
            soldier.step(d)
            sim_env.sim_step()
            if dbg_every and steps % dbg_every == 0:
                log(soldier.debug_line(d))
            if step_callback is not None:
                step_callback({"step": steps, "sim_env": sim_env, "soldier": soldier, "router": router,
                               "bullets": bullets, "telemetry": tel})
            if tel.max_abs_qfrc_applied > 0.0 or tel.max_abs_xfrc_applied > 0.0:
                exit_code, reason = EXIT_CHEAT, "cheat external force detected"
                break
            if tel.fell:
                exit_code, reason = EXIT_FELL, f"robot fell during {soldier.stage}"
                break
            if soldier.failed:
                exit_code, reason = EXIT_STALL, soldier.fail_reason
                break
            if soldier.done:
                # Let the last projectiles land before scoring
                for _ in range(60):
                    soldier.step(d)
                    sim_env.sim_step()
                    steps += 1
                    if step_callback is not None:
                        step_callback({"step": steps, "sim_env": sim_env, "soldier": soldier, "router": router,
                                       "bullets": bullets, "telemetry": tel})
                exit_code, reason = EXIT_OK, "course complete"
                break
    finally:
        wall = time.time() - t_wall

    tel.shots_fired = int(bullets.shots_fired)
    tel.bullet_impacts = int(bullets.hits)
    tel.targets_hit = int(getattr(bullets, "target_hits", 0))
    tel.target_hit_names = list(getattr(bullets, "target_hit_names", []))

    reached = set(tel.waypoints_reached)
    all_wp = all(w in reached for w in
                 ("wp_start", "wp_hand_door", "wp_after_hand_door", "wp_obstacles",
                  "wp_kick_door", "wp_after_kick_door", "wp_finish"))
    zero_cheat = tel.max_abs_qfrc_applied == 0.0 and tel.max_abs_xfrc_applied == 0.0
    if dev_start_stage or dev_spawn is not None:
        if exit_code == EXIT_OK:
            exit_code, reason = EXIT_INCOMPLETE, "development partial run (dev start) never counts as completion"
    if exit_code == EXIT_OK and not (all_wp and zero_cheat and not tel.fell):
        exit_code, reason = EXIT_INCOMPLETE, "executive finished but waypoint/zero-cheat/fall criteria not met"
    tel.completed = bool(exit_code == EXIT_OK)

    summary = tel.summary()
    summary.update(
        {
            "scene": rt["arena_xml"].name,
            "exit_code": exit_code,
            "exit_reason": reason,
            "elastic_band": bool(with_band),
            "seed": int(seed),
            "spawn_jitter": float(jitter),
            "wall_time_s": round(wall, 2),
            "realtime_factor": round(summary["duration_s"] / max(wall, 1e-6), 2),
            "general_soldier": soldier.summary(),
            "skills": {
                "combat": str(router.checkpoint_path.relative_to(REPO_ROOT)) if router.policy is not None else None,
                "general_athletic": router.athletic_policy is not None,
                "kick": router.has_kick_skill,
                "kicks_completed": int(router.kicks_completed),
            },
        }
    )
    try:
        sim.close()
    except Exception:
        pass
    return exit_code, summary


def main() -> int:
    args = build_parser().parse_args()
    exit_code, summary = run_course(
        scene=args.scene,
        with_band=bool(args.with_band),
        max_steps=int(args.max_steps),
        policy_config=args.policy_config,
        seed=int(args.seed),
        quiet=bool(args.quiet),
        dev_start_stage=args.dev_start_stage,
        dev_spawn=None if args.dev_spawn is None else tuple(float(v) for v in args.dev_spawn.split(",")),
        debug_every=float(args.debug_every),
        spawn_jitter=float(args.spawn_jitter),
    )
    if args.telemetry_out is not None:
        out = Path(args.telemetry_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keys = (
        "completed", "exit_reason", "fell", "min_pelvis_z_m", "max_abs_qfrc_applied", "max_abs_xfrc_applied",
        "hand_door_max_force_n", "hand_door_max_angle_rad", "foot_door_max_force_n", "foot_door_max_angle_rad",
        "hand_crate_max_force_n", "max_robot_object_penetration_m", "max_arm_object_penetration_m", "crate_max_displacement_m", "shots_fired",
        "targets_hit", "waypoints_reached",
        "duration_s", "wall_time_s",
    )
    print("[run_soldier_course] RESULT " + json.dumps({k: summary.get(k) for k in keys}), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
