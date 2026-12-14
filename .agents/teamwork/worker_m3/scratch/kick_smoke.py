import sys
sys.path.insert(0, "/workspace/training")
from gndm_train import register_gndm_tasks
register_gndm_tasks()
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
import torch
cfg = load_env_cfg("GNDM-Soldier-Kick-G1-v0")
cfg.scene.num_envs = 8
env = ManagerBasedRlEnv(cfg, device="cuda:0")
obs, _ = env.reset()
print({k: v.shape for k, v in obs.items()})
for i in range(120):
    act = torch.zeros(8, 29, device="cuda:0")
    obs, rew, term, trunc, extras = env.step(act)
    if i % 20 == 0:
        print(i, rew[:3], obs["actor"][0, -5:])
print(env.observation_manager.active_terms if hasattr(env.observation_manager,'active_terms') else '')
