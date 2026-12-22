# Mixamo tactical animations -> Unitree G1

Source: Adobe Mixamo (mixamo.com), "Basic Shooter Pack" + Rifle Turn, Rifle Turn And Kick, Sprint Backward,
downloaded as FBX by the project owner.

**Licence:** Mixamo animations may be used in your own projects, but the raw animation files must not be
redistributed. So `raw/*.fbx` and the converted CSVs are **git-ignored** and move between machines only through
your private bucket (`scripts/artifacts_gcs.sh push|pull datasets`). The preview PNGs (G1 renders) are tracked.

## Pipeline

```bash
just mixamo-build          # = the three steps below, inside the dev container
training/scripts/mocap/setup_mocap_env.sh                                    # .venv_mocap: headless bpy 4.2 (~520 MB)
.venv_mocap/bin/python training/scripts/mocap/fbx_extract.py datasets/mixamo/raw datasets/mixamo/joints
.venv_train/bin/python training/scripts/mocap/retarget_g1.py datasets/mixamo/joints datasets/mixamo_g1 \
    --preview datasets/mixamo/preview
```

1. `fbx_extract.py`: world positions of the key `mixamorig:` bones per frame (Blender as a Python module; nothing
   is rendered in Blender).
2. `retarget_g1.py`: damped least-squares IK on the G1 MJCF (pelvis + torso orientation, limb directions scaled to
   G1 segment lengths, contact-weighted flat-foot orientation, posture prior, neutral-leg restarts), ground
   alignment, resample to 30 FPS. Output `datasets/mixamo_g1/<clip>.csv` in the LAFAN1-G1 layout +
   `manifest.json` (fit error, joint-limit hits per clip).

Quality (first build): mean fit error 2.5-8 cm, worst frame 16 cm (kick). Remaining limit hits are mostly ankle
roll (the G1's range is only +-0.26 rad). Kinematic only: an AMP style prior, not a tracking reference.

## Clips by use

| Use | Clips (`datasets/mixamo_g1/*.csv`) |
|---|---|
| Rifle locomotion | `walking`, `rifle_run` |
| Backward | `walking_backwards`, `run_backwards`, `sprint_backward` |
| Strafe | `strafe`, `strafe_2`, `strafe_left`, `strafe_right` |
| Turn in place | `turn_left`, `turning_right_45_degrees`, `rifle_turn` |
| Kick | `rifle_turn_and_kick` |
| Jump | `rifle_jump` |
| Upper body / idle | `rifle_aiming_idle`, `firing_rifle`, `toss_grenade` |
| **Not for training** (`"train": false` in `manifest.json`) | `hit_reaction` (damage-taking), `reloading` (deferred to a future skill) |

`x_bot.fbx` is the character in T-pose (no animation); it is skipped.

Use in an AMP term: `params={"dataset_dir": "<repo>/datasets/mixamo_g1", "clips": ("walking*.csv", "strafe*.csv")}`.
