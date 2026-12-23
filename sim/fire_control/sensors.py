"""Fire-control sensor access on the course model (PREPARATION: readers only, no estimation).

Every in-hand weapon carries, at its `fire_control_mount` (top rail; sim/runners/run_paintball_sim.py):

    fc_rangefinder_site / sensor `fc_laser_range`   laser rangefinder along the bore (-1 = no return)
    fc_gun_camera (12 deg) / fc_gun_camera_wide (45 deg)   bore-aligned gun cameras

The head RGB-D camera (target search / tracking in the planned design) is the robot's own head camera.
Noise / latency models belong here once the FCS exists (docs/FIRE_CONTROL.md, "Sensor models").
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from sim.fire_control.interfaces import MuzzleState, RangeMeasurement


class FireControlSensors:
    def __init__(self, m: mujoco.MjModel) -> None:
        self.m = m
        self.range_sensor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "fc_laser_range")
        self.range_adr = int(m.sensor_adr[self.range_sensor]) if self.range_sensor >= 0 else -1
        self.cam_narrow = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "fc_gun_camera")
        self.cam_wide = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "fc_gun_camera_wide")
        self.mount_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "fc_mount_site")
        self._renderer: mujoco.Renderer | None = None

    @property
    def available(self) -> bool:
        return self.range_adr >= 0 and self.cam_narrow >= 0

    def laser_range(self, d: mujoco.MjData) -> RangeMeasurement | None:
        if self.range_adr < 0:
            return None
        return RangeMeasurement(range_m=float(d.sensordata[self.range_adr]), source="laser", t=float(d.time))

    def mount_state(self, d: mujoco.MjData) -> MuzzleState | None:
        """Pose of the sensor mount (the gun camera / rangefinder origin)."""
        if self.mount_site < 0:
            return None
        R = d.site_xmat[self.mount_site].reshape(3, 3)
        return MuzzleState(tuple(d.site_xpos[self.mount_site]), tuple(R[:, 0]), tuple(R[:, 2]))

    def project_to_gun_camera(self, d: mujoco.MjData, p_w: np.ndarray, *, wide: bool = False,
                              width: int = 640, height: int = 480) -> tuple[float, float] | None:
        """Pixel offset (dx right, dy down) of a world point from the image centre (= bore point at the mount).
        Ground-truth projection: the label a learned / classical gun-camera detector would be trained against."""
        cid = self.cam_wide if wide else self.cam_narrow
        if cid < 0:
            return None
        pos = d.cam_xpos[cid]
        R = d.cam_xmat[cid].reshape(3, 3)          # columns: camera x (right), y (up), z (backwards)
        v = R.T @ (np.asarray(p_w) - pos)
        if v[2] >= -1e-6:                          # behind the camera
            return None
        f = 0.5 * height / math.tan(math.radians(float(self.m.cam_fovy[cid])) / 2.0)
        return float(f * v[0] / -v[2]), float(-f * v[1] / -v[2])

    def render_gun_camera(self, d: mujoco.MjData, *, wide: bool = False, width: int = 320, height: int = 240,
                          depth: bool = False) -> np.ndarray:
        """Offscreen RGB (or depth) frame from the gun camera (needs a GL context: MUJOCO_GL=egl headless)."""
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            self._renderer = mujoco.Renderer(self.m, height, width)
        r = self._renderer
        if depth:
            r.enable_depth_rendering()
        else:
            r.disable_depth_rendering()
        r.update_scene(d, camera="fc_gun_camera_wide" if wide else "fc_gun_camera")
        return r.render()
