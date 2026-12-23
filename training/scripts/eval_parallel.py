"""GPU-parallel checkpoint evaluator (laptop RTX 5070 or any CUDA GPU).

Runs N envs of an mjlab task with a trained RSL-RL checkpoint under *training* conditions (same
terrain generator, domain randomisation, terminations) and reports, per terrain type:
  fall rate (non-timeout terminations / episodes), mean distance per episode, mean terrain level,
  pelvis / torso pitch (deg, + = forward lean) and velocity-tracking error.

Usage (inside gndm-dev, from /workspace/training, under the sim lock):
  /workspace/.venv_train/bin/python scripts/eval_parallel.py GNDM-StairSoldier-G1-v0 \
      /path/model_3200.pt --num-envs 512 --steps 2000 --out /workspace/.agents/milestones/eval/x.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import torch


def _pitch_deg(q: torch.Tensor) -> torch.Tensor:
  """Forward pitch of the body x-axis (deg, + = nose down) from wxyz quaternions [..., 4]."""
  w, x, y, z = q.unbind(-1)
  s = (2.0 * (w * y - x * z)).clamp(-1.0, 1.0)
  return torch.rad2deg(torch.asin(s))


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("checkpoint")
  ap.add_argument("--num-envs", type=int, default=512)
  ap.add_argument("--steps", type=int, default=2000)
  ap.add_argument("--out", default="")
  ap.add_argument("--no-push", action="store_true", help="disable push/perturbation events")
  ap.add_argument("--level", type=int, default=-1, help="pin every env to this terrain row (curriculum off)")
  args = ap.parse_args()

  from gndm_train.tasks import register_gndm_tasks

  register_gndm_tasks()
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  device = "cuda:0"
  env_cfg = load_env_cfg(args.task, play=False)
  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  if args.no_push:
    for k in [k for k in list(env_cfg.events) if "push" in k]:
      env_cfg.events.pop(k)

  if args.level >= 0:
    env_cfg.curriculum = {k: v for k, v in env_cfg.curriculum.items() if "terrain" not in k}
  gen = env_cfg.scene.terrain.terrain_generator if env_cfg.scene.terrain else None
  type_names = list(gen.sub_terrains.keys()) if gen is not None and gen.curriculum else ["all"]

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot = env.scene["robot"]
  pel = robot.find_bodies(["pelvis"])[0][0]
  tor = robot.find_bodies(["torso_link"])[0][0]
  terrain = env.scene.terrain
  if args.level >= 0 and terrain is not None and terrain.terrain_origins is not None:
    terrain.terrain_levels[:] = min(args.level, terrain.terrain_origins.shape[0] - 1)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.reset()
  n, T = args.num_envs, len(type_names)

  def ttype() -> torch.Tensor:
    if terrain is None or len(type_names) == 1:
      return torch.zeros(n, dtype=torch.long, device=device)
    return terrain.terrain_types.long().clamp(0, T - 1)

  z = lambda: torch.zeros(T, device=device, dtype=torch.float64)  # noqa: E731
  acc = {k: z() for k in ("steps", "pel", "tor", "pel2", "verr", "eps", "falls", "dist", "lvl", "dz", "prog", "peps", "pidx")}
  start = robot.data.root_link_pos_w[:, :3].clone()
  cmd_term = env.command_manager.get_term("twist") if "twist" in env_cfg.commands else None

  obs = venv.get_observations()
  t0 = time.time()
  with torch.inference_mode():
    for _ in range(args.steps):
      tt = ttype()
      q = robot.data.body_link_quat_w
      pp, tp = _pitch_deg(q[:, pel]), _pitch_deg(q[:, tor])
      acc["steps"].index_add_(0, tt, torch.ones(n, device=device, dtype=torch.float64))
      acc["pel"].index_add_(0, tt, pp.double())
      acc["pel2"].index_add_(0, tt, (pp.double() ** 2))
      acc["tor"].index_add_(0, tt, tp.double())
      if cmd_term is not None:
        vb = robot.data.root_link_lin_vel_b[:, :2]
        ve = (vb - cmd_term.command[:, :2]).norm(dim=-1)
        acc["verr"].index_add_(0, tt, ve.double())
      pos = robot.data.root_link_pos_w[:, :3].clone()
      lvl = terrain.terrain_levels.double() if terrain is not None else torch.zeros(n, device=device)

      has_path = hasattr(cmd_term, "path_progress")
      if has_path:
        prog_now = cmd_term.path_progress.clone().double()
        pidx_now = cmd_term.path_idx.clone().double()
        ispath = cmd_term.is_path_env.clone()
      actions = policy(obs)
      obs, _, dones, _ = venv.step(actions)

      d = dones.bool()
      if d.any():
        fell = env.termination_manager.terminated & d
        idx = d.nonzero().squeeze(-1)
        one = torch.ones(len(idx), device=device, dtype=torch.float64)
        acc["eps"].index_add_(0, tt[idx], one)
        acc["falls"].index_add_(0, tt[idx], fell[idx].double())
        acc["dist"].index_add_(0, tt[idx], (pos[idx, :2] - start[idx, :2]).norm(dim=-1).double())
        acc["dz"].index_add_(0, tt[idx], (pos[idx, 2] - start[idx, 2]).abs().double())
        acc["lvl"].index_add_(0, tt[idx], lvl[idx])
        if has_path:
          pi = idx[ispath[idx]]
          if len(pi):
            acc["peps"].index_add_(0, tt[pi], torch.ones(len(pi), device=device, dtype=torch.float64))
            acc["prog"].index_add_(0, tt[pi], prog_now[pi])
            acc["pidx"].index_add_(0, tt[pi], pidx_now[pi])
        start[idx] = robot.data.root_link_pos_w[idx, :3]
  wall = time.time() - t0
  if os.environ.get("EVAL_DUMP_PATH") and hasattr(cmd_term, "path_progress"):
    rel = (robot.data.root_link_pos_w[:, :3] - torch.cat([terrain.env_origins[:, :2], torch.zeros(n, 1, device=device)], 1))
    want = type_names.index(os.environ["EVAL_DUMP_PATH"])
    sel = (ttype() == want) & cmd_term.is_path_env
    for i in sel.nonzero().squeeze(-1)[:24].tolist():
      print(f"DUMP env {i} rel=({rel[i,0]:+.2f},{rel[i,1]:+.2f},{rel[i,2]:.2f}) idx={int(cmd_term.path_idx[i])} "
            f"prog={float(cmd_term.path_progress[i]):.2f} head={float(robot.data.heading_w[i]):+.2f} "
            f"tgt={float(cmd_term.heading_target[i]):+.2f} cmd=({float(cmd_term.command[i,0]):+.2f},{float(cmd_term.command[i,2]):+.2f}) t={int(env.episode_length_buf[i])}")

  res = {"task": args.task, "checkpoint": args.checkpoint, "num_envs": n, "steps": args.steps,
         "env_steps_per_s": round(n * args.steps / wall), "types": {}}
  for i, name in enumerate(type_names):
    s, e = acc["steps"][i].item(), acc["eps"][i].item()
    if s == 0:
      continue
    m = acc["pel"][i].item() / s
    res["types"][name] = {
      "episodes": int(e),
      "fall_rate": round(acc["falls"][i].item() / e, 3) if e else None,
      "dist_per_ep_m": round(acc["dist"][i].item() / e, 2) if e else None,
      "mean_level": round(acc["lvl"][i].item() / e, 2) if e else None,
      "abs_dz_per_ep_m": round(acc["dz"][i].item() / e, 2) if e else None,
      "path_progress": round(acc["prog"][i].item() / acc["peps"][i].item(), 3) if acc["peps"][i].item() else None,
      "path_wp_reached": round(acc["pidx"][i].item() / acc["peps"][i].item(), 2) if acc["peps"][i].item() else None,
      "pelvis_pitch_deg": round(m, 1),
      "pelvis_pitch_sd": round(math.sqrt(max(acc["pel2"][i].item() / s - m * m, 0.0)), 1),
      "torso_pitch_deg": round(acc["tor"][i].item() / s, 1),
      "vel_err_mps": round(acc["verr"][i].item() / s, 3),
    }
  txt = json.dumps(res, indent=1)
  print(txt)
  if args.out:
    with open(args.out, "w") as f:
      f.write(txt)
  env.close()


if __name__ == "__main__":
  main()
