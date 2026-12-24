# Test suite

Standard-library `unittest` tests that run in the `gndm-dev` container with `.venv_sim` (`pytest` is not installed
there on purpose). They load the compiled MuJoCo models, run the real CLI runners as subprocesses and check the
results against the physics, not against the runners' own reports.

## What is checked

- **No applied forces.** `qfrc_applied` and `xfrc_applied` stay at zero on every body and step of every rollout, the
  GR00T support band is off (`--no-band`), and no source file in `policies/` or `sim/` writes those fields.
- **Real contact.** Door pushes, crate pushes and the door kick are confirmed by `mj_contactForce` on the robot's hand
  and foot colliders.
- **Kick door latch.** Light contact (< 15 N) keeps it shut; a strike of 30 N or more opens it past 1 rad.
- **Course completion.** The combat obstacle course finishes with all 7 waypoints, no fall, both doors open and at
  least one hit.
- **Older workflows.** The flat and two-level arenas still load and step headlessly with the rifle and router.
- **Media.** The five README GIFs exist, animate, are not blank, and are embedded in `README.md`.
- **Untouched dependencies.** `thirdparty/GR00T-WholeBodyControl`, `thirdparty/unitree_ros` and `.venv_sim` are
  unmodified.

## Layout

| Tier | File | Scope |
|---|---|---|
| 1 | `tests/test_tier1_features.py` | Feature checks |
| 2 | `tests/test_tier2_boundaries.py` | Edge cases and thresholds |
| 3 | `tests/test_tier3_pairwise.py` | Cross-feature integration |
| 4 | `tests/test_tier4_scenarios.py` | End-to-end scenarios |

Other modules cover the weapons (`test_weapons.py`), the theater generator (`test_theater.py`) and other scenes.

## Running

```bash
# all tiers
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier all -v'

# one tier (1-4)
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python /workspace/tests/run_e2e.py --tier 4 -v'

# one module
docker exec gndm-dev bash -c 'LD_LIBRARY_PATH="" MUJOCO_GL=egl /workspace/thirdparty/GR00T-WholeBodyControl/.venv_sim/bin/python -m unittest tests.test_weapons -v'
```

Or `just test-e2e [tier]`.
