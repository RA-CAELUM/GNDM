# LAFAN1 retargeted to Unitree G1 (29-DOF)

Source: https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset (g1/*.csv, downloaded 2026-12-17).
Retargeting by Unitree Robotics: BSD-3-Clause (LICENSE_retarget_BSD3).
Underlying motion capture: Ubisoft La Forge LAFAN1, CC BY-NC-ND 4.0 -> non-commercial use only.

Format: 30 FPS, one row per frame, 36 columns:
root xyz (3), root quat x y z w (4), then 29 joints in G1 order
(left leg 6, right leg 6, waist yaw/roll/pitch, left arm 7, right arm 7).
Kinematic retarget only (no dynamics / torque limits): used as a style prior (AMP), not for direct tracking.
