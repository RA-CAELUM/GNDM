"""Unit & integration tests for SensorLocalizer and the Dual-LLM Combined-Arms Wargame."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.sensors.localizer import OccupancyMap2D, SensorLocalizer, SensorPacket, _wrap_angle  # noqa: E402
from sim.wargame.engine import UnitKind, WargameConfig, WargameEngine  # noqa: E402
from sim.wargame.llm_commander import LLMCommander, build_sensor_sitrep  # noqa: E402


def _synthetic_room_map() -> OccupancyMap2D:
    """Asymmetric 16 m x 12 m room with an interior L-bunker for deterministic scan-match tests."""
    res = 0.10
    nx, ny = 160, 120
    occ = np.zeros((ny, nx), dtype=bool)
    occ[0, :] = True
    occ[-1, :] = True
    occ[:, 0] = True
    occ[:, -1] = True
    # Asymmetric L-wall inside
    occ[40:80, 95:98] = True
    occ[40:43, 60:98] = True
    return OccupancyMap2D(occ, (0.0, 0.0), res_m=res)


def _cast_2d_rays(occ_map: OccupancyMap2D, x: float, y: float, yaw: float, n_az: int = 48) -> tuple[np.ndarray, np.ndarray]:
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
    local_dirs = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=-1)
    ranges = np.full(n_az, -1.0, dtype=np.float64)
    for i in range(n_az):
        ang = yaw + az[i]
        dx, dy = math.cos(ang), math.sin(ang)
        for r in np.arange(0.3, 15.0, 0.05):
            wx, wy = x + r * dx, y + r * dy
            ix = int(math.floor((wx - occ_map.ox) * occ_map.inv_res))
            iy = int(math.floor((wy - occ_map.oy) * occ_map.inv_res))
            if ix < 0 or ix >= occ_map.nx or iy < 0 or iy >= occ_map.ny:
                break
            if occ_map.occ[iy, ix]:
                ranges[i] = r
                break
    return ranges, local_dirs


def test_localizer_cold_start_and_waist_fk():
    occ = _synthetic_room_map()
    loc = SensorLocalizer(occ, mount_offset_pelvis=(0.0, 0.0, 0.55), initial_pose=None, coarse_step_m=0.6, coarse_n_yaw=36)
    true_x, true_y, true_yaw = 4.2, 7.6, 0.65

    # Simulate side-aiming waist twist (+0.45 rad) while scanning
    waist_yaw = 0.45
    cw, sw = math.cos(waist_yaw), math.sin(waist_yaw)
    R_waist = np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
    ranges, local_dirs = _cast_2d_rays(occ, true_x, true_y, true_yaw + waist_yaw)

    for k in range(3):
        pkt = SensorPacket(
            t=0.1 * k,
            gyro_b=np.zeros(3),
            accel_b=np.array([0.0, 0.0, 9.81]),
            lfoot_b=np.array([0.0, 0.1, -0.74]),
            rfoot_b=np.array([0.0, -0.1, -0.74]),
            ranges=ranges,
            local_dirs=local_dirs,
            p_mount_in_pelvis=np.array([0.0, 0.0, 0.55]),
            R_mount_in_pelvis=R_waist,
        )
        est = loc.update(pkt)

    assert est.acquired, "Localizer failed cold-start global acquisition"
    pos_err = math.hypot(est.x - true_x, est.y - true_y)
    yaw_err_deg = abs(math.degrees(_wrap_angle(est.yaw - true_yaw)))
    assert pos_err < 0.20, f"Position error too high: {pos_err:.3f} m"
    assert yaw_err_deg < 3.0, f"Yaw error too high (waist FK compensation): {yaw_err_deg:.2f} deg"


def test_wargame_fog_of_war_and_dual_llm():
    cfg = WargameConfig(seed=1, infantry_per_side=16, mbt_per_side=2, drones_per_side=2, dt=0.25, max_steps=160)
    eng = WargameEngine(cfg)

    # At t=0 before any sensors have seen the enemy, COP contacts MUST be empty (strict fog-of-war)
    sitrep_b, groups_b = build_sensor_sitrep(eng, 0)
    sitrep_r, groups_r = build_sensor_sitrep(eng, 1)
    assert len(sitrep_b["sensor_cop_contacts"]) == 0, "Blue COP leaked undetected enemies at t=0"
    assert len(sitrep_r["sensor_cop_contacts"]) == 0, "Red COP leaked undetected enemies at t=0"
    assert len(groups_b) > 0 and len(groups_r) > 0

    blue = LLMCommander(0, provider="offline_aggressive", model="model-blue")
    red = LLMCommander(1, provider="offline_defensive", model="model-red")
    metrics = eng.run(blue, red, replan_every=20)
    assert metrics.steps == 160
    assert len(blue.history) == 8 and len(red.history) == 8
    assert blue.label != red.label


def test_no_cheat_forces_in_new_modules():
    for rel in (
        "sim/sensors/localizer.py",
        "sim/runners/eval_localization_course.py",
        "sim/wargame/engine.py",
        "sim/wargame/llm_commander.py",
        "sim/wargame/viewer.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "qfrc_applied[" not in txt and "qfrc_applied =" not in txt, f"Cheat write in {rel}"
        assert "xfrc_applied[" not in txt and "xfrc_applied =" not in txt, f"Cheat write in {rel}"


if __name__ == "__main__":
    test_localizer_cold_start_and_waist_fk()
    test_wargame_fog_of_war_and_dual_llm()
    test_no_cheat_forces_in_new_modules()
    print("ALL TESTS PASSED")
