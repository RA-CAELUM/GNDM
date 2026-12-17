"""Headless rollout of a PalmPush checkpoint in its own training env (play cfg): contact fractions + crate travel.
usage (in container, cwd /workspace/training): palm_play_eval.py <task> <model.pt> [steps] [num_envs]"""
import sys
from dataclasses import asdict

import torch

sys.path.insert(0, "/workspace/training")
from gndm_train import register_gndm_tasks  # noqa: E402

register_gndm_tasks()
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

task, pt = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
agent = load_rl_cfg(task)
wenv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(wenv, asdict(agent), device="cuda:0")
runner.load(pt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")

obs = wenv.get_observations()
crate = env.scene["crate"]
p0 = crate.data.root_link_pos_w[:, :2].clone()
acc = {k: 0.0 for k in ("palm_crate_contact", "finger_crate_contact", "body_crate_contact")}
for _ in range(steps):
    with torch.no_grad():
        obs, _, _, _ = wenv.step(policy(obs))
    for k in acc:
        if k in env.scene.sensors:
            acc[k] += float(env.scene[k].data.found.reshape(n, -1).amax(dim=-1).gt(0).float().mean())
d = torch.norm(crate.data.root_link_pos_w[:, :2] - p0, dim=1)
print("PLAY", task, {k: round(v / steps, 3) for k, v in acc.items()},
      f"crate_travel mean={d.mean():.2f} m median={d.median():.2f} m (episode resets ignored)")
