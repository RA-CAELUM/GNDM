# worker_m4 progress — F9 (process GIFs) + F10 (README)

- [x] Read ORIGINAL_REQUEST, PROJECT §5, TEST_INFRA, tests (f9/f10/p11/s05), M3 handoff
- [x] training/scripts/export_kick_progression_onnx.py — model_<iter>.pt -> ONNX (graph+metadata of shipped kick ONNX,
      tensors from checkpoint; normaliser eps 1e-2); verified bit-exact vs shipped policy.onnx for iter 2899
- [x] sim/runners/capture_gifs.py — course job (1 real run_course rollout -> 4 GIFs) + training_progression job
      (per-checkpoint subprocess rollouts, sequential); contact-force arrows + HUD from live MjData; keyframes; manifest
- [x] Camera iteration (fence occlusion on course cam -> elevated 3/4 view; hand cam moved to latch side + wide shot;
      kick cam from right side); contact-window 0.25x slow motion via delay line so contact frames are never skipped
- [x] Visual verification of keyframes (hand palm on pushplate, toe on kickplate, tracers/impacts, course stages,
      per-checkpoint progression)
- [x] README section "General Soldier Policy & Combat Obstacle Course" + Workspace Layout tree
- [x] justfile: export-kick-progression, capture-gifs, test-e2e
- [x] Full suite: 140 run, 140 OK
