"""Evaluate a kick checkpoint in the mjlab training env: strike accuracy, yaw drift, pelvis drift."""
import sys, os, math
from dataclasses import asdict
sys.path.insert(0, "/home/sgk/Projects/GNDM/training")
import torch
from gndm_train import register_gndm_tasks
register_gndm_tasks()
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
TASK = "GNDM-Soldier-Kick-G1-v0"
ckpt = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
play = (len(sys.argv) > 3 and sys.argv[3] == "play")
env_cfg = load_env_cfg(TASK, play=play)
agent_cfg = load_rl_cfg(TASK)
env_cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped
cmd = u.command_manager.get_term("kick")
robot = u.scene["robot"]
def yaw_of(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
env.reset()
obs = env.get_observations()
y0 = yaw_of(robot.data.root_link_quat_w).clone(); p0 = robot.data.root_link_pos_w.clone()
maxyaw = torch.zeros(n, device="cuda:0"); maxdxy = torch.zeros(n, device="cuda:0")
fwd = torch.full((n,), -9.0, device="cuda:0"); mind = torch.ones(n, device="cuda:0")
done_any = torch.zeros(n, dtype=torch.bool, device="cuda:0")
for k in range(int(4.4 / u.step_dt)):
    with torch.no_grad():
        a = policy(obs)
    obs, rew, dones, extras = env.step(a)
    done_any |= dones.bool()
    alive = ~done_any
    yaw = yaw_of(robot.data.root_link_quat_w)
    dy = torch.atan2(torch.sin(yaw - y0), torch.cos(yaw - y0)).abs()
    maxyaw = torch.where(alive, torch.maximum(maxyaw, dy), maxyaw)
    dxy = torch.linalg.norm(robot.data.root_link_pos_w[:, :2] - p0[:, :2], dim=1)
    maxdxy = torch.where(alive, torch.maximum(maxdxy, dxy), maxdxy)
    act = cmd.active > 0.5
    d = torch.linalg.norm(cmd.toe_pos_w() - cmd.target_w, dim=1)
    mind = torch.where(act & alive, torch.minimum(mind, d), mind)
alive = ~done_any
print(f"n={n} terminated={done_any.float().mean():.3f}")
print(f"min_strike_dist mean={mind[alive].mean():.3f} median={mind[alive].median():.3f} frac<0.06={(mind[alive]<0.06).float().mean():.2f}")
print(f"max |dyaw| mean={maxyaw[alive].mean():.3f} p90={maxyaw[alive].quantile(0.9):.3f}")
print(f"max pelvis xy drift mean={maxdxy[alive].mean():.3f} p90={maxdxy[alive].quantile(0.9):.3f}")
sys.stdout.flush(); os._exit(0)
