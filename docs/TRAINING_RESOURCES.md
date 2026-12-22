# Training resources: repos, datasets and how they plug into GNDM

Collected 2026-12-22 while setting up the general motion tracker (`GNDM-Tracking-AllMotions-G1-v0`).

## How research / production humanoid policies are trained (and where GNDM stands)

1. **Retarget a large human-motion library to the robot** (AMASS, LAFAN1, BONES-SEED, OMOMO): GMR, ProtoMotions.
   GNDM: `training/scripts/mocap/build_motion_library.py` packs all 17.7k AMASS -> G1 clips.
2. **Train one general motion tracker** that can imitate any clip (BeyondMimic, GMT, TWIST, SONIC, YAHMP,
   UniTracker). Thousands of motions, failure-adaptive sampling, 4k-8k envs, ~20k PPO iterations, domain
   randomisation. GNDM: `GNDM-Tracking-AllMotions-G1-v0` (mjlab tracking task + multi-clip command).
3. **Build task skills on top**: fine-tune from the tracker, use it as a motion prior (AMP) or command it with
   reference motions from a planner / VLA. GNDM today: task policies trained with velocity commands
   (stairs, kick, get-up, palm push, combat) + AMP priors from AMASS clips (stairs v13, get-up v3).
4. **Object interaction** needs the object in simulation plus hand-object data (OMOMO, HUMOTO, CORE4D,
   UnifoLM-WBT teleoperation): body-only mocap teaches the motion, not the grasp.
5. **Evaluate in a sim matching training physics** (GNDM: the course runner now uses mjlab's `implicitfast`
   integrator; the scene default Euler diverged in hard contacts).

## Repos

| Repo | What it gives GNDM | License |
|---|---|---|
| [GMR](https://github.com/YanjieZe/GMR) | general motion retargeting (SMPL-X / BVH -> G1) for new datasets | MIT |
| [TWIST](https://github.com/YanjieZe/TWIST) | teleoperated whole-body imitation, motion-tracking RL code | see repo |
| [YAHMP](https://github.com/hucebot/yahmp) | general G1 motion tracker on mjlab: 8192 envs, 20k PPO iterations, 10-step obs history, residual actions, hand-force randomisation; trained on AMASS + OMOMO | Apache-2.0 |
| [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Unitree's official mjlab G1 velocity / tracking tasks | see repo |
| [ProtoMotions](https://nvlabs.github.io/ProtoMotions/tutorials/workflows/g1_deployment.html) | NVIDIA pipeline: BONES-SEED CSV -> G1 whole-body tracker -> real robot | see repo |
| [Humanoid-GPT](https://github.com/GalaxyGeneralRobotics/Humanoid-GPT) | zero-shot motion tracking (CVPR 2026) | see repo |
| [GR00T-WholeBodyControl](https://nvlabs.github.io/GR00T-WholeBodyControl/user_guide/training_data.html) | SONIC training-data guide (already vendored in thirdparty/, read-only) | see repo |

## Datasets

| Dataset | Content | Status in GNDM |
|---|---|---|
| [AMASS -> G1](https://huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1) | 17.7k clips, body only, wrists zero | all clips in `datasets/motion_lib` (bucket) |
| LAFAN1 -> G1 | 41 clips (walk, run, jumps, fight, dance, fall-and-get-up) | `datasets/lafan1_g1`, get-up AMP prior |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | 142k motions, 288 h, G1 CSVs (23.5 GB) | **gated**: the owner must accept the BONES-SEED license on Hugging Face (shares contact info); then `huggingface-cli download bones-studio/seed --repo-type dataset` |
| [UnifoLM-WBT](https://huggingface.co/unitreerobotics) | 300+ h G1 teleoperation, 213 tasks incl. manipulation | candidate for manipulation / VLA stage |
| OMOMO, HUMOTO, CORE4D, BEHAVE | human-object interaction (boxes, pushing, carrying) | need SMPL-X (registration) + GMR retargeting |
