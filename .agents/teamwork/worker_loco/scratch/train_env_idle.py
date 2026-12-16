"""Roll out a v2 .pt actor in the TRAINING env with every env commanded to stand still (cmd 0) at a fixed aim."""
import sys, torch, math
sys.path.insert(0, "/workspace/training")
from gndm_train import register_gndm_tasks
register_gndm_tasks()
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
pt = sys.argv[1]; ap = float(sys.argv[2]); ay = float(sys.argv[3]); kneel = len(sys.argv) > 4 and sys.argv[4] == "kneel"
cfg = load_env_cfg("GNDM-Paintball-Decoupled-G1-v2")
cfg.scene.num_envs = 128
aim = cfg.commands["rifle_aim"]
aim.sprint_prob = 0.0; aim.crouch_run_prob = 0.0; aim.turn_in_place_prob = 0.0; aim.aim_extreme_prob = 0.0
aim.rel_standing_height_envs = 0.0 if kneel else 1.0; aim.rel_kneel_envs = 1.0 if kneel else 0.0
aim.aim_pitch_range = (ap, ap); aim.aim_yaw_range = (ay, ay); aim.lean_prob = 0.0; aim.offhand_reach_prob = 0.0
aim.rifle_hold_prob = 1.0; aim.enable_jump_pulses = False; aim.resampling_time_range = (1e6, 1e6)
cfg.commands["twist"].rel_standing_envs = 1.0
cfg.events.pop("rifle_recoil", None); cfg.events.pop("push_robot", None)
env = ManagerBasedRlEnv(cfg, device="cuda:0")
sd = torch.load(pt, map_location="cuda:0", weights_only=False)["actor_state_dict"]
mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
W = [(sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
def act(o):
    x = (o - mean) / (std + 1e-2 * 0)
    for j, (w, b) in enumerate(W):
        x = x @ w.T + b
        if j < 3: x = torch.nn.functional.elu(x)
    return x
obs, _ = env.reset()
robot = env.scene["robot"]
p0 = None; vs = []; ws = []
for i in range(400):
    o = obs["actor"] if isinstance(obs, dict) else obs
    with torch.no_grad():
        obs, *_ = env.step(act(o))
    if i == 100:
        p0 = robot.data.root_link_pos_w[:, :2].clone(); h0 = robot.data.heading_w.clone()
    if i > 100:
        vs.append(torch.norm(robot.data.root_link_lin_vel_b[:, :2], dim=1)); ws.append(robot.data.root_link_ang_vel_b[:, 2].abs())
tw = env.command_manager.get_term("twist")
d = torch.norm(robot.data.root_link_pos_w[:, :2] - p0, dim=1); dh = torch.atan2(torch.sin(robot.data.heading_w - h0), torch.cos(robot.data.heading_w - h0)).abs()
print(f"TRAINENV aim=({ap},{ay}) kneel={kneel}: cmd|max|={float(tw.vel_command_b.abs().max()):.3f} drift6s median={float(d.median()):.2f} p90={float(d.quantile(0.9)):.2f} dyaw median={math.degrees(float(dh.median())):.0f} p90={math.degrees(float(dh.quantile(0.9))):.0f} mean|v|={float(torch.stack(vs).mean()):.3f}", flush=True)
