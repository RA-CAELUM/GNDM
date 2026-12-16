import sys, torch
sys.path.insert(0, "/workspace/training")
from gndm_train import register_gndm_tasks
register_gndm_tasks()
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
cfg = load_env_cfg("GNDM-Paintball-Decoupled-G1-v2")
cfg.scene.num_envs = 256
env = ManagerBasedRlEnv(cfg, device="cuda:0")
term = env.command_manager.get_term("rifle_aim")
print("sprint type ids", term._sprint_type_ids, "terrain_types", env.scene.terrain.terrain_types[:10])
obs, _ = env.reset()
for i in range(400):
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    obs, rew, term_, trunc, extras = env.step(act)
    if i % 50 == 0:
        t = env.command_manager.get_term("rifle_aim")
        tw = env.command_manager.get_term("twist")
        print(i, "sprint", int(t.is_sprint.sum()), "crun", int(t.is_crouch_run.sum()), "kneel", int(t.is_kneel.sum()),
              "max vx cmd", float(tw.vel_command_b[:,0].max()), "mode speeds", float(t._mode_speed.max()))
