# Weapons

Every weapon in `sim/assets/<id>/` (a `specs.yaml` plus OBJ parts and `manifest.json`) runs on the course. Nothing
in the course code is specific to one gun: mass, hold, sensor mount, ballistics, rate of fire, magazine and recoil
all come from data.

```
just weapon-configs                      # regenerate sim/weapons/configs/ (after adding or editing a weapon)
python sim/runners/run_training_complex.py --policy-config <stack> --weapon uts_15
python sim/runners/run_training_complex.py --policy-config <stack> --weapon xm29_oicw --fire-mode alt
```

## Pieces

| File | Role |
|---|---|
| `sim/assets/<id>/specs.yaml` | Physical data per weapon: G1-scaled mass, landmarks (grip, support grip, stock, muzzle, top rail), ballistics, recoil impulse, fire modes, fire-control mount |
| `sim/weapons/profiles.yaml` | Behaviour per category (pistol, smg, assault_rifle, lmg, shotgun, sniper, launcher) with per-weapon overrides: projectile model, pellets, dispersion, action cycle, burst length, reload time, alternate action |
| `sim/weapons/spec.py` | Registry and validation (`list_weapons`, `load_weapon`, `validate`) |
| `sim/weapons/mechanism.py` | Action state machine: trigger request -> rounds at the cyclic rate, pump / bolt cycling, magazine, timed reload, alternate action |
| `sim/weapons/build_course_configs.py` | Generates `sim/weapons/configs/<id>.yaml` (full rifle config) and `<id>_pose.yaml` (solved hold) |

## Holds

The hold is solved with the same landmark IK as the grasp renders (`sim/assets/render_weapon_grasps.py`): right hand
on the pistol grip, stock in the shoulder pocket, left palm on the support grip. The foregrip weld is set to the
solved relative pose, so it starts with zero strain.

The combat policy observes the arm joint angles. A hold far from the one it was trained on can make the legs fail,
so there are two hold modes:

- `m4a1`: rifle-type weapons reuse the tuned M4A1 arm pose; the weapon's pistol grip sits where the M4A1's does.
  The default for `rifle_two_hand` weapons.
- `ik`: the weapon's own solved hold. The default for pistols and the shoulder launcher.

`GNDM-Combat-MultiWeapon-G1-v0` fine-tunes the combat policy across all 16 solved holds, a 0.3-3.0 kg hand payload
and pistol-to-sniper recoil, so every weapon can move to its own hold.

## Behaviour

| Category | Projectile | Action | Engagement |
|---|---|---|---|
| pistol | bullet | semi (Beretta 93R: 3-round burst) | single shots |
| smg | bullet | auto | 3-round bursts at the cyclic rate |
| assault_rifle | bullet | semi | single aimed shots |
| lmg | bullet | auto | 5-round bursts |
| shotgun | 9 pellets, 1.6 deg spread | pump, 0.55 s stroke | single shots |
| sniper | bullet, 0.02 deg spread | bolt, 1.2 s cycle | single shots |
| launcher | rocket (SMAW) or grenade (MGL), blast radius | single / revolver | single shots |

The XM29 OICW has a second action: the 20 mm airburst module (`alt_fire`: grenade, 6-round magazine, 1.0 m blast
radius). `--fire-mode alt` uses it, `alt_first` empties it before switching to the rifle.

Recoil scales the kinematic muzzle climb by the weapon's recoil impulse relative to the M4A1. The SMAW is a
recoilless weapon and kicks lightly. The executive aims with a gravity holdover from the active action's muzzle
velocity, which matters for the slow grenades.

## Reloading

Reloading is a timed state, not a motion (see `docs/RELOADING.md`): when the magazine is empty the weapon is
unavailable for `reload_s` (1.6 s pistol to 7 s revolver launcher), then the magazine is full again. Rounds fired and
reloads appear in the course result under `weapon`.

## Adding a weapon

1. Convert the model: `sim/assets/convert_weapons.py` (writes the OBJ parts, `manifest.json` and landmarks).
2. Fill in `specs.yaml`: category, grasp style, mass, ballistics, recoil.
3. If the category's defaults in `sim/weapons/profiles.yaml` do not fit, add a `weapons.<id>` override (or a
   `behaviour:` block in the specs).
4. For a rifle-type hold, add shoulder IK targets in `render_weapon_grasps.SHOULDER_IK_TARGETS`.
5. `just weapon-configs <id>`, then run the course with `--weapon <id>`.
