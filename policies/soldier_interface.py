"""Commander <-> soldier contract.

The soldier (COMBAT / GENERAL / KICK / GET-UP policies behind ``StairPolicyRouter``) is trained on one machine; the
commander / behaviour layer (squad tactics, target selection, route choice, a VLA later) is trained on another
against a *pinned* soldier stack (policies/registry.yaml). This module is the only surface between them:

* ``SoldierCommand``   what a commander may ask of one soldier each control tick (body-frame, normalised)
* ``SoldierState``     what a commander may observe about one soldier (no privileged sim state)
* ``SoldierInterface`` applies a command to a router and reads the state back

Bump ``INTERFACE_VERSION`` (major) when a field changes meaning or is removed, (minor) when one is added with a
backward-compatible default. Commander checkpoints record the version they were trained with.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

INTERFACE_VERSION = "1.0"


@dataclass(frozen=True)
class SoldierCommand:
    """One control tick of intent for one soldier. Normalised commands are scaled by the router's per-mode limits
    (COMBAT max_lin_vel_x / max_lin_vel_y / max_ang_vel_z; GENERAL general_cmd_limits)."""

    move_x: float = 0.0          # [-1, 1] forward / back
    move_y: float = 0.0          # [-1, 1] strafe left (+) / right (-)
    turn: float = 0.0            # [-1, 1] yaw rate, left (+)
    sprint: bool = False
    stance_height: float = 0.74  # [m] pelvis height target (crouch ~0.55, kneel ~0.45)
    aim_pitch: float = 0.0       # [rad] relative to the body (router clips to +-max_aim_pitch_rad)
    aim_yaw: float = 0.0         # [rad] relative to the body (router clips to +-max_aim_yaw_rad)
    lean: float = 0.0            # [-1, 1] peek left / right
    jump: bool = False           # rising edge triggers vault / jump
    fire: bool = False           # trigger pull this tick (COMBAT): applies recoil to the robot; the projectile
                                 # itself is spawned by the paintball / battle runtime that owns the weapon
    sling_rifle: bool | None = None  # True: GENERAL (rifle slung, 29-DOF), False: COMBAT, None: keep
    kick_target_w: tuple[float, float, float] | None = None  # world point -> KICK skill (GENERAL)
    push_crate_body: int | None = None   # MuJoCo body id -> learned palm push (if loaded); None: release

    def clipped(self) -> "SoldierCommand":
        c = lambda v: float(np.clip(v, -1.0, 1.0))  # noqa: E731
        return SoldierCommand(**{**asdict(self), "move_x": c(self.move_x), "move_y": c(self.move_y),
                                 "turn": c(self.turn), "lean": c(self.lean),
                                 "stance_height": float(np.clip(self.stance_height, 0.36, 0.78))})


@dataclass
class SoldierState:
    """Observable soldier state for a commander (proprioception + mode; world pose comes from the commander's own
    localisation / map, provided here from the sim for convenience)."""

    pos_w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    lin_vel_b: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw_rate: float = 0.0
    mode: str = "COMBAT"          # COMBAT | GENERAL | KICK | GETUP
    rifle_slung: bool = False
    fallen: bool = False
    stance_height: float = 0.74


class SoldierInterface:
    """Thin adapter: ``SoldierCommand`` -> ``StairPolicyRouter`` calls; router + MjData -> ``SoldierState``."""

    version = INTERFACE_VERSION

    def __init__(self, router, pelvis_body_id: int):
        self.router = router
        self.pelvis_id = int(pelvis_body_id)

    def apply(self, cmd: SoldierCommand, terrain_label: str = "FLAT") -> None:
        cmd = cmd.clipped()
        r = self.router
        if cmd.sling_rifle is not None and bool(cmd.sling_rifle) != bool(r.rifle_slung):
            r.set_rifle_slung(bool(cmd.sling_rifle))
        if cmd.kick_target_w is not None:
            r.set_kick_target(np.asarray(cmd.kick_target_w, dtype=np.float64))
        if hasattr(r, "set_palm_push_crate"):
            r.set_palm_push_crate(cmd.push_crate_body)
        r.update_perception(
            terrain_label, None,
            move_x=cmd.move_x, move_y=cmd.move_y, turn=cmd.turn, sprint=cmd.sprint,
            stance_height=cmd.stance_height, aim_pitch=cmd.aim_pitch, aim_yaw=cmd.aim_yaw,
            rifle_hold=True, lean=cmd.lean, jump=cmd.jump,
        )
        if cmd.fire and not r.rifle_slung and hasattr(r, "trigger_recoil_kick"):
            r.trigger_recoil_kick()

    def state(self, d) -> SoldierState:
        R = d.xmat[self.pelvis_id].reshape(3, 3)
        r = self.router
        mode = "GETUP" if getattr(r, "is_getup_mode", False) else (
            "KICK" if getattr(r, "is_kick_mode", False) else ("GENERAL" if r.rifle_slung else "COMBAT"))
        return SoldierState(
            pos_w=d.xpos[self.pelvis_id].copy(), yaw=math.atan2(float(R[1, 0]), float(R[0, 0])),
            lin_vel_b=R.T @ d.qvel[0:3], yaw_rate=float(d.qvel[5]), mode=mode, rifle_slung=bool(r.rifle_slung),
            fallen=bool(getattr(r, "is_getup_mode", False)),
            stance_height=float(getattr(r, "_stance_height_target", 0.74)),
        )
