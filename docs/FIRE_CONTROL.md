# Fire control (prepared, not implemented)

The course executive aims with a simple loop today. This document describes what is in place for a fire-control
system (FCS) to replace it, and the plan for building one.

## What aims today

`policies/route_soldier.py` (`_engage`), every 50 Hz tick of a station:

1. target position from ground truth (plus a finite-difference velocity estimate for moving plates);
2. lead for moving plates and gravity holdover, both from the active weapon action's muzzle velocity;
3. feed-forward bearing to the target, plus a slow integrator on the error measured in the muzzle frame;
4. fire when the angular error is inside 60 % of the plate's half-angle and the barrel's line of sight reaches the
   plate (never into the robot's own cover).

It uses ground truth, not sensors. Known limits: no range sensing, no sensor noise or latency, a fixed per-stack
pitch bias. With `upper_gravity_comp` on, the old -0.55 rad bias aimed about 15 deg high and the robot never got a
firing solution; it is now set per stack.

## What is in place

| Piece | Where |
|---|---|
| Interface types: `TargetTrack`, `RangeMeasurement`, `WeaponState`, `MuzzleState`, `FireControlInputs`, `AimSolution`, `FireControlOutput`, and the `FireControl` protocol (`reset`, `select_target`, `update`) | `sim/fire_control/interfaces.py` |
| Hook in the executive: set `RouteSoldierPolicy.fire_control` and its `update()` output replaces the aim commands, body turn and fire permission; the weapon mechanism still decides when rounds leave the muzzle | `policies/route_soldier.py` (`_fire_control_step`) |
| Gun sensors on every weapon, at the spec's `fire_control_mount` (top rail): laser rangefinder `fc_laser_range` along the bore, gun cameras `fc_gun_camera` (12 deg) and `fc_gun_camera_wide` (45 deg) | `sim/runners/run_paintball_sim.py` |
| Sensor readers: rangefinder, mount pose, ground-truth projection of a point into the gun camera (labels for a detector), offscreen gun-camera RGB / depth | `sim/fire_control/sensors.py` |
| Engagement recorder: per-tick truth, muzzle frame, aim errors, tolerance, rangefinder vs true range, gun-camera pixel offset and weapon state; every shot; every target outcome (JSONL) | `sim/fire_control/recorder.py`, `--fc-log PATH` on the course runner |
| Weapon state the FCS needs: projectile, muzzle velocity, dispersion, pellets, blast radius, rounds, readiness, reload | `sim/weapons/mechanism.py`, `WeaponState` |

```
python sim/runners/run_training_complex.py --policy-config <stack> --weapon m4a1 --fc-log out/c1.jsonl \
    --start-wp wp_08 --spawn-pose 34.0,-4.2,0,1.5708
```

## Planned design

- **Head RGB-D camera** finds and tracks targets (`TargetTrack.source = head_rgbd`).
- **Gun camera, aligned with the bore**, closes the final aim loop on the pixel offset between the target and the
  bore point in the image. The robot does not need to look down the barrel.
- **Laser rangefinder on the gun** is the main range source (time of flight, lead, holdover).
- **Head / gun-camera triangulation** is a backup and a cross-check, with the baseline taken from the joint angles
  each frame. Range error grows roughly as range² x angle error / baseline, so it is only useful at short range.
- **Weapon-aware solutions**: muzzle velocity and drop per action (rifle vs 20 mm grenade on the XM29), blast radius
  for explosive rounds (aim point between clustered targets), pellet pattern for the shotgun, burst length for
  automatic weapons, and holding fire while the action cycles or reloads.
- **Windage** is deferred to real-world testing.

### Sensor models (to add with the FCS)

Image noise and blur on the cameras, rangefinder noise and dropouts, and latency on every channel. The recorder
logs truth next to every reading, so the noise models can be fitted and checked against it.

## Benchmark

`sim/fire_control/benchmark.py` runs every station of the course in isolation for a list of weapons and aggregates
hits, first-shot hits, time to first shot, angular error at the trigger and miss distance. It is the yardstick the
FCS has to beat against the current executive. The planned bullseye targets (logging every impact relative to the
centre, for accuracy and precision) come last in the work queue.

## Next steps

1. Run the benchmark on the current executive for all weapons, with `--fc-log`.
2. Per-target miss diagnosis from the logs.
3. Implement `FireControl` with truth tracks and the laser range; then swap in the gun-camera loop; then head-camera
   tracking.
4. Add the sensor noise and latency models, and re-run the benchmark.
