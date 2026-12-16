# course_complex progress

- [x] Read conventions (ArenaBuilder doors/crate, santa-clara add_door/add_spawn, run_paintball_sim compose).
      Finding: compose_g1_arena_xml merges arena <actuator> BEFORE robot actuators -> no arena actuators; movers are passive springs.
- [x] sim/mjcf/generate_training_complex.py -> scenes/training_complex.xml + training_complex_route.json (533 geoms, 0 actuators)
- [x] sim/mjcf/check_training_complex.py: settle 10 s, floor probes, path clearance, LOS, movers -> PASS
      (fixed: wp_alt_01 was on the ramp slab; C2 target occlusion; c1/c6 mover lanes crossing static lines)
- [x] sim/mjcf/render_training_complex.py -> docs/assets/training_complex/*.png (looked at all 4;
      fixed: unrailed 1.5 m drop on S2 landing north edge; ortho top-down overlay scale; closeup retargeted to switchback)
- [x] training/gndm_train/terrains/training_complex_terrains.py: imports + compiles in .venv_train (CPU), full generator compiles
      (fixed: BoxRandomGrid needs square patches -> 12x12 m)
- [x] SPEC.md incl. coordinator additions (slung-arm stability/ready terms, real-humanoid running shaping + citations)
- [x] run_paintball_sim: SCENE_FILES/scene_key/argparse "training-complex"; view_scene alias; justfile recipes; README section
- [x] robot smoke at all 14 spawns: all exit 0, no fall, qfrc/xfrc = 0 (smoke/summary.md)
- [x] handoff.md
- [x] Fix round 1 (reviewer): D4 corridor, door-sweep + edge-scan checks, rails, SPEC anti-hack brace rules, mover randomisation, terrain/SPEC realism -> all checks PASS, smoke_fix1 all exit 0
