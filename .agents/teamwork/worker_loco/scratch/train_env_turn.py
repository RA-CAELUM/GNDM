import sys, torch, math
sys.path.insert(0, "/workspace/training")
from gndm_train import register_gndm_tasks
register_gndm_tasks()
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
pt = sys.argv[1]; ap = float(sys.argv[2]); ay = float(sys.argv[3]); wz = float(sys.argv[4]); vx = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
cfg = load_env_cfg("GNDM-Paintball-Decoupled-G1-v2")
cfg.scene.num_envs = 128
aim = cfg.commands["rifle_aim"]
aim.sprint_prob = 0.0; aim.crouch_run_prob = 0.0; aim.turn_in_place_prob = 0.0; aim.aim_extreme_prob = 0.0
aim.rel_standing_height_envs = 1.0; aim.rel_kneel_envs = 0.0
aim.aim_pitch_range = (ap, ap); aim.aim_yaw_range = (ay, ay); aim.lean_prob = 0.0; aim.offhand_reach_prob = 0.0
aim.rifle_hold_prob = 1.0; aim.enable_jump_pulses = False; aim.resampling_time_range = (1e6, 1e6)
tw = cfg.commands["twist"]; tw.rel_standing_envs = 0.0; tw.rel_heading_envs = 0.0
tw.ranges.lin_vel_x = (vx, vx); tw.ranges.lin_vel_y = (0.0, 0.0); tw.ranges.ang_vel_z = (wz, wz)
for k in ("rel_world_envs", "rel_forward_envs", "init_velocity_prob"):
    if hasattr(tw, k): setattr(tw, k, 0.0)
tw.resampling_time_range = (1e6, 1e6)
cfg.events.pop("rifle_recoil", None); cfg.events.pop("push_robot", None)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
sd = torch.load(pt, map_location="cuda:0", weights_only=False)["actor_state_dict"]
mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
W = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
def act(o):
    x = (o - mean) / std
    for j, (w, b) in enumerate(W):
        x = x @ w.T + b
        if j < 3: x = torch.nn.functional.elu(x)
    return x
obs, _ = env.reset(); robot = env.scene["robot"]; ws = []; vs = []
for i in range(400):
    with torch.no_grad():
        obs, *_ = env.step(act(obs["actor"] if isinstance(obs, dict) else obs))
    if i > 100: ws.append(robot.data.root_link_ang_vel_b[:, 2]); vs.append(robot.data.root_link_lin_vel_b[:, 0])
t = env.command_manager.get_term("twist")
print(f"TURNENV aim=({ap},{ay}) wz_cmd={wz} vx_cmd={vx}: cmd_obs={t.vel_command_b[0].tolist()} wz_meas={float(torch.stack(ws).mean()):.2f} vx_meas={float(torch.stack(vs).mean()):.2f}", flush=True)
