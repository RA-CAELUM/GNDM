# AMASS (subset) retargeted to Unitree G1

Source: huggingface.co/datasets/ember-lab-berkeley/AMASS_Retargeted_for_G1 (retarget from
fleaven/Retargeted_AMASS_for_robotics), IsaacLab AMP npz at 30 FPS.

**Licence:** the retargeted data is CC BY 4.0; the underlying AMASS motion capture is for **non-commercial
research only** (amass.is.tue.mpg.de). Fine for this project; do not ship it in a commercial product.

Fetch / refresh (idempotent; skips finished clips): `just fetch-datasets`, or
`.venv_train/bin/python training/scripts/mocap/fetch_amass_g1.py [--cap walk=500 kick=0 ...]`.

Layout: `<category>/<AMASS subset>__<subject>__<clip>.csv` in the LAFAN1-G1 CSV layout (root xyz, root quat x y z w, 29 joints in
`gndm_train.mdp.amp_style.CSV_JOINTS` order) + `manifest.json` (frames, source file, upright fraction).

Categories are picked from AMASS file names, first match wins, spread across sub-datasets, capped:

| Category | Default cap | Use in GNDM |
|---|---|---|
| kick | 266 (all) | kick-skill prior / reference |
| fall_getup | 100 | get-up start poses and recovery motion |
| crouch | 174 (all) | crouch / kneel / crawl stances |
| strafe | 100 | COMBAT strafing |
| backward | 156 (all) | backing away (kick-door realign) |
| turn | 250 | turn in place |
| stairs | 199 (all) | S1-S3 flights |
| jump | 200 | hurdles / parkour |
| push | 150 | crate push (palms) |
| run | 300 | sprint / run |
| walk | 300 | walking |

Use in an AMP term: `params={"dataset_dir": "<repo>/datasets/amass_g1/walk", "clips": ("*.csv",)}`.
