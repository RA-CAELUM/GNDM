# Motion datasets (all git-ignored except READMEs, manifests and previews)

| Folder | What | Get it |
|---|---|---|
| `lafan1_g1/` | LAFAN1 retargeted to G1 (42 clips) | `just fetch-datasets` |
| `amass_g1/` | AMASS subset retargeted to G1, by category (~2000 clips) | `just fetch-datasets` |
| `mixamo/raw/` + `mixamo_g1/` | Mixamo tactical rifle animations (FBX) and their G1 retarget | your bucket: `scripts/artifacts_gcs.sh pull datasets`; rebuild: `just mixamo-build` |

All share one CSV layout (30 FPS, 36 columns: root xyz, root quat x y z w, 29 G1 joints) and load with
`gndm_train.mdp.amp_style.load_expert_pairs(clips, joints, dt, dataset_dir)`.
Licences: LAFAN1 and AMASS are non-commercial; Mixamo raw files must not be redistributed (see each README).
