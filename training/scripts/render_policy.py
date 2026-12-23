"""Record an MP4 of a trained checkpoint in its training environment (headless, EGL).

Physics runs on the GPU (MuJoCo-Warp, a few envs); each frame copies one env's state into a CPU MjData and renders it
with a camera that follows the robot from above the terrain walls. Works on the laptop and on the cloud VM.

  MUJOCO_GL=egl python training/scripts/render_policy.py GNDM-StairSoldier-G1-v1 /path/model_12000.pt out.mp4 \
      --terrain tc_switchback --level 6 --seconds 20
  MUJOCO_GL=egl python training/scripts/render_policy.py GNDM-MagInsert-Inspire-G1-v0 /path/model_3000.pt out.mp4 \
      --fixed-camera 0.35,-0.15,0.9 --distance 1.1 --azimuth 200 --elevation -15
"""

from __future__ import annotations

import argparse
import math
import subprocess
from dataclasses import asdict

import mujoco
import numpy as np
import torch


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task"); ap.add_argument("checkpoint"); ap.add_argument("out")
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--env", type=int, default=0, help="which env to film")
  ap.add_argument("--episodes", type=int, default=1, help="film this many consecutive episodes of the env (resets cut)")
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--terrain", default="", help="pin every env to this sub-terrain type")
  ap.add_argument("--level", type=int, default=-1, help="pin every env to this terrain row")
  ap.add_argument("--fixed-camera", default="", help="x,y,z lookat in the filmed env's frame (else follow the pelvis)")
  ap.add_argument("--distance", type=float, default=3.2)
  ap.add_argument("--azimuth", type=float, default=135.0, help="relative to the robot heading when following")
  ap.add_argument("--elevation", type=float, default=-28.0)
  ap.add_argument("--width", type=int, default=960); ap.add_argument("--height", type=int, default=540)
  ap.add_argument("--fps", type=int, default=25)
  ap.add_argument("--label", default="")
  args = ap.parse_args()

  from gndm_train.tasks import register_gndm_tasks
  register_gndm_tasks()
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

  dev = "cuda:0"
  cfg = load_env_cfg(args.task, play=False)
  agent = load_rl_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  for k in [k for k in list(cfg.events) if "push" in k]:
    cfg.events.pop(k)
  if args.level >= 0 or args.terrain:
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items() if "terrain" not in k}
  env = ManagerBasedRlEnv(cfg=cfg, device=dev)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(venv, asdict(agent), device=dev)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)

  terrain = env.scene.terrain
  if terrain is not None and terrain.terrain_origins is not None and (args.level >= 0 or args.terrain):
    gen = cfg.scene.terrain.terrain_generator
    if args.terrain:
      names = list(gen.sub_terrains.keys())
      ti = names.index(args.terrain)
      if gen.curriculum:
        terrain.terrain_types[:] = ti
      else:
        raise SystemExit("--terrain needs a curriculum terrain grid")
    if args.level >= 0:
      terrain.terrain_levels[:] = min(args.level, terrain.terrain_origins.shape[0] - 1)
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  obs, _ = venv.reset()

  m = env.sim.mj_model
  m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
  m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
  d = mujoco.MjData(m)
  r = mujoco.Renderer(m, args.height, args.width)
  cam = mujoco.MjvCamera(); cam.distance = args.distance; cam.elevation = args.elevation
  opt = mujoco.MjvOption()
  robot = env.scene["robot"]
  pel = robot.find_bodies(["pelvis"])[0][0] if robot.find_bodies(["pelvis"])[0] else 0
  origin = env.scene.env_origins[args.env].cpu().numpy()
  fixed = np.array([float(x) for x in args.fixed_camera.split(",")]) if args.fixed_camera else None

  dt = env.step_dt
  skip = max(1, round(1.0 / (args.fps * dt)))
  steps = int(args.seconds / dt)
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                         f"{args.width}x{args.height}", "-r", str(round(1 / (dt * skip))), "-i", "-", "-pix_fmt",
                         "yuv420p", "-c:v", "libx264", "-crf", "21", args.out], stdin=subprocess.PIPE)
  smooth = None; episodes = 0
  import PIL.Image, PIL.ImageDraw
  with torch.inference_mode():
    for k in range(steps):
      act = policy(obs)
      obs, _, dones, _ = venv.step(act)
      if bool(dones[args.env]):
        episodes += 1
        if episodes >= args.episodes:
          break
      if k % skip:
        continue
      i = args.env
      d.qpos[:] = env.sim.data.qpos[i].cpu().numpy(); d.qvel[:] = 0
      if m.nmocap:
        d.mocap_pos[:] = env.sim.data.mocap_pos[i].cpu().numpy(); d.mocap_quat[:] = env.sim.data.mocap_quat[i].cpu().numpy()
      mujoco.mj_forward(m, d)
      if fixed is not None:
        cam.lookat[:] = origin + fixed; cam.azimuth = args.azimuth
      else:
        p = robot.data.body_link_pos_w[i, pel].cpu().numpy()
        q = robot.data.body_link_quat_w[i, pel].cpu().numpy()
        yaw = math.degrees(math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        smooth = p if smooth is None else 0.85 * smooth + 0.15 * p
        cam.lookat[:] = smooth + np.array([0, 0, 0.1]); cam.azimuth = yaw + args.azimuth
      r.update_scene(d, cam, opt)
      im = PIL.Image.fromarray(r.render())
      if args.label:
        PIL.ImageDraw.Draw(im).text((10, 10), args.label, fill=(255, 255, 255))
      ff.stdin.write(np.asarray(im).tobytes())
  ff.stdin.close(); ff.wait()
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
