import json, sys, glob, os
tag = sys.argv[1]; seeds = sys.argv[2:]
ok = 0; n = 0; mf = 0; mp = 0
print("| seed | result | sim s | foot N | kick door rad | hand door rad | hits | hand-crate max N | max arm-object pen (cm) | max any robot-object pen (cm) | stage at end |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for s in seeds:
    f = f"/home/sgk/Projects/GNDM/.agents/teamwork/worker_m3/scratch/multi_{tag}_{s}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); n += 1
    good = d["completed"] and d["max_abs_qfrc_applied"] == 0 and d["max_abs_xfrc_applied"] == 0 and not d["fell"] and d["foot_door_max_force_n"] > 0 and d["hand_crate_max_force_n"] < 500 and d.get("max_arm_object_penetration_m", 1.0) <= 0.01 and len(set(d.get("target_hit_names") or [])) == 5
    ok += good
    mf = max(mf, d["hand_crate_max_force_n"]); mp = max(mp, d["max_robot_object_penetration_m"])
    st = d["general_soldier"].get("stage_log") or d["general_soldier"].get("stages") or []
    print(f"| {s} | {'PASS' if good else 'FAIL: ' + d['exit_reason']} | {d['duration_s']:.1f} | {d['foot_door_max_force_n']:.0f} | {d['foot_door_max_angle_rad']:.2f} | {d['hand_door_max_angle_rad']:.2f} | {d['targets_hit']}/{d['shots_fired']} | {d['hand_crate_max_force_n']:.0f} | {100*d.get('max_arm_object_penetration_m', float('nan')):.2f} | {100*d['max_robot_object_penetration_m']:.2f} | {st[-1]['name'] if st else '?'} |")
print(f"\nPASS {ok}/{n}  max hand-crate {mf:.0f} N  max pen {100*mp:.2f} cm")
