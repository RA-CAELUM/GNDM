# Magazine reloading: future work

Reloading is parked. In the course and the large-scale sims, a reload is simplified to a timed state: the soldier
holds, the reload takes a fixed number of seconds, then the magazine count resets. The manipulation pieces below
exist and are kept, but no reload policy is trained or claimed.

## What is built

- **Magwell collision** (`sim/assets/build_magwells.py`). MuJoCo collides meshes through their convex hulls, so a
  receiver would fill its own magwell. Each gun is voxelised into boxes with the well carved out, and lined with wall
  boxes. The magazine is two boxes, with 1.0–1.5 mm clearance per side, so it only goes in when it is lined up. This
  covers the M4A1, SIG MCX SPEAR, GD RM277, Glock 17 and Glock 34.
- **Magazine catch.** A weld between gun and magazine switches on once the magazine is within 3 mm and 5 degrees of
  its seat. It is part of the weapon, not a force on the robot.
- **Loadout** (`training/gndm_train/tasks/g1_loadout_draw_env_cfg.py`):
  - three magazine pouches across the chest;
  - a pistol-magazine pouch on the left hip;
  - a holster on the right hip, with the pistol muzzle down.

  Stowed items are free bodies held by a retention weld. The weld lets go only when the hand grips the item, and the
  item then has to be pulled out of the open-top shell.
- **Tasks:**
  - draw tasks for all five weapons, plus a holster draw for both Glocks;
  - an insertion task (`GNDM-MagInsert-*`).

  The tasks are registered, but there are no trained policies for them.

## Why it is parked

- **Reach.** With a fixed base and straight legs, the G1's hand reaches down to about 0.55 m. A thigh rig sits below
  that, so the pouches had to move to the hips. The support hand can only turn its palm up within about 10–33 cm in
  front of the torso, so the rifle has to be brought to it. Doing that properly needs both arms and the waist working
  together.
- **Grip.** The Inspire hand's fingers are limited to 1 N·m. Closing them on a magazine tends to flick it out, and
  with the hand closed the gap between thumb and fingers is about 2.5 cm. A stable grasp of the magazine is a project
  of its own.
- **Seating depth varies by weapon.** The M4 and SPEAR leave 8–9 cm of magazine below the gun, so the hand can hold
  the magazine's body. The RM277 and both Glocks leave only 1–2 cm, so the magazine has to be pushed home from the
  base with the palm.
- **A full reload is a chain of skills.** Each one has its own failure modes:
  1. drop the empty magazine;
  2. draw a fresh one;
  3. bring it to the well;
  4. seat it and tug-check it;
  5. release the bolt or slide.
- **Compute.** Contact-rich, tight-tolerance insertion with two hands is expensive to train. The remaining budget
  (one 8 GB laptop GPU) is better spent on locomotion, posture, tracking and fire control.
- **An early mistake, recorded for the next attempt.** The first insertion task started the magazine on a table, with
  the right hand's start pose inside the mounted rifle's collision boxes. The policy learned to slide the magazine
  under the gun and never lifted it.

## Plan when it is picked up again

1. **Weld grasp, both arms.** Weld the gun to the right hand and the magazine to the left. Use a body grip for the M4
   and SPEAR, and a palm push from the base for the RM277 and the pistols. Train one policy to bring the hands
   together, seat the magazine and pass a tug check. The hand weld releases when the catch locks.
2. **Curriculum.** Start with the magazine close to the well and widen the start range. Randomise how far the gun is
   canted and how far it is held from the body.
3. **Real grasp.** Replace the weld with finger contact, starting each episode where draw-task episodes end.
4. **Chain the skills:** release button, then draw, insert and bolt release, run in sequence by the commander layer.
