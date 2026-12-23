"""Fire-control interfaces (PREPARATION ONLY: no fire-control algorithm is implemented here).

The route executive (policies/route_soldier.py) currently aims with its own loop: a feed-forward bearing from ground
truth target positions plus a slow integrator on the muzzle-frame error, and fires inside a fixed angular tolerance.
A fire-control system (FCS) will replace that loop through the `FireControl` protocol below, fed by sensors instead
of ground truth. Design and plan: docs/FIRE_CONTROL.md.

Data flow (one control tick, 50 Hz):

    sensors (sim/fire_control/sensors.py)  ->  FireControlInputs
    FireControl.update(inputs)             ->  FireControlOutput (aim command + fire permission)
    executive                              ->  router aim yaw / pitch, WeaponMechanism.pull_trigger()

Every type is a plain dataclass so engagements can be logged to JSONL and replayed offline
(sim/fire_control/recorder.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable

Vec3 = tuple[float, float, float]


@dataclass
class TargetTrack:
    """A target as the FCS believes it to be (from the head RGB-D camera / gun camera in the real system)."""

    track_id: str
    position_w: Vec3                 # estimated world position (m)
    velocity_w: Vec3 = (0.0, 0.0, 0.0)
    size_m: float = 0.30             # characteristic size (plate width)
    confidence: float = 1.0
    source: str = "truth"            # truth | head_rgbd | gun_camera | fused
    t_last_seen: float = 0.0


@dataclass
class RangeMeasurement:
    range_m: float                   # -1 = no return
    source: str = "laser"            # laser | triangulation | truth
    sigma_m: float = 0.0
    t: float = 0.0


@dataclass
class WeaponState:
    weapon_id: str
    mode: str                        # primary | alt
    projectile: str                  # bullet | pellets | rocket | grenade
    muzzle_velocity_mps: float
    spread_deg: float
    pellets: int
    blast_radius_m: float
    rounds_left: int
    capacity: int
    ready: bool                      # action cycled, not reloading, not empty
    reloading: bool


@dataclass
class MuzzleState:
    position_w: Vec3
    forward_w: Vec3                  # bore axis
    up_w: Vec3


@dataclass
class FireControlInputs:
    t: float
    muzzle: MuzzleState
    weapon: WeaponState
    tracks: list[TargetTrack]
    laser_range: RangeMeasurement | None = None
    gun_camera_offset_px: tuple[float, float] | None = None   # target centroid vs bore point in the gun camera image
    body_yaw_w: float = 0.0
    aim_yaw_cmd: float = 0.0         # current router aim command (rad, waist yaw)
    aim_pitch_cmd: float = 0.0       # (rad, + = barrel down)
    selected_track: str | None = None


@dataclass
class AimSolution:
    """Where the bore must point to hit the selected track."""

    yaw_w: float                     # desired bore azimuth (rad, world)
    pitch_w: float                   # desired bore elevation (rad, world, + = up)
    time_of_flight_s: float
    lead_m: Vec3 = (0.0, 0.0, 0.0)   # aim-point offset for target motion
    holdover_m: float = 0.0          # aim-point rise for projectile drop
    range_m: float = 0.0
    range_source: str = "truth"


@dataclass
class FireControlOutput:
    solution: AimSolution | None
    aim_yaw_cmd: float               # router command to apply this tick
    aim_pitch_cmd: float
    body_turn_cmd: float = 0.0       # normalised yaw-rate request for the legs
    fire: bool = False               # permission to pull the trigger this tick
    track_id: str | None = None
    reason: str = ""                 # why (not) firing: "on target", "settling", "blocked", "cycling", ...
    debug: dict = field(default_factory=dict)


@runtime_checkable
class FireControl(Protocol):
    """What the executive will call once an FCS exists. Not implemented yet."""

    def reset(self) -> None: ...

    def select_target(self, inputs: FireControlInputs) -> str | None: ...

    def update(self, inputs: FireControlInputs) -> FireControlOutput: ...


def to_dict(obj) -> dict:
    return asdict(obj)
