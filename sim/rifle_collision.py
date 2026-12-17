"""M4A1 collision proxies shared by training (mjlab MjSpec) and deployment (composed arena XML).

The visual M4A1 is 11 convex meshes with collisions OFF: physically the rifle was only 1.5 kg of mass/inertia, so its
barrel passed through walls, door frames and rails. These five capsules (rifle frame: +x toward the muzzle, bore at
z ~ 0.09, measured from the mesh vertices) give it a collision shape:

    stock      x -0.22 .. -0.09
    receiver   x -0.09 ..  0.21   (upper receiver + optic)
    handguard  x  0.21 ..  0.36
    barrel     x  0.36 ..  0.50   (to the muzzle)
    magazine   down from x ~0.13 to z -0.05

The proxies collide with the WORLD only: contacts with every robot body are excluded pair-wise (the robot and the
world share collision bit 1, so bitmasks cannot separate them). They carry no mass (the rifle mass stays where it is
modelled today: the rifle body in deployment, mass DR in training).

Exactly one copy is active at a time: the in-hand rifle in COMBAT, the back-slung rifle in GENERAL. Deployment toggles
them with the sling state (`StairPolicyRouter._apply_rifle_sling_state`); training enables the copy its mode uses.
"""

from __future__ import annotations

from typing import Iterable

import mujoco

# (name, fromto in the rifle body frame, radius)
RIFLE_PROXIES: tuple[tuple[str, tuple[float, float, float, float, float, float], float], ...] = (
    ("stock", (-0.22, 0.0, 0.05, -0.09, 0.0, 0.07), 0.035),
    ("receiver", (-0.09, 0.0, 0.085, 0.21, 0.0, 0.09), 0.040),
    ("handguard", (0.21, 0.0, 0.10, 0.36, 0.0, 0.10), 0.030),
    ("barrel", (0.36, 0.0, 0.095, 0.50, 0.0, 0.095), 0.015),
    ("magazine", (0.11, 0.0, 0.03, 0.15, 0.0, -0.05), 0.025),
)

# Deployment mounts (parent body, pos, quat wxyz), measured from the composed arena model.
HAND_MOUNT = ("right_wrist_yaw_link", (0.142, 0.034, 0.004), (0.981627, 0.0, 0.190809, 0.0))
SLUNG_MOUNT = ("torso_link", (-0.118, -0.055, 0.245), (0.370810, 0.602080, 0.602080, -0.370810))

HAND_PREFIX = "rifle_col_"
SLUNG_PREFIX = "slung_rifle_col_"
HAND_PROXY_BODY = "rifle_col_hand"      # training-only proxy bodies (deployment reuses m4a1_rifle / m4a1_rifle_slung)
SLUNG_PROXY_BODY = "rifle_col_slung"


def proxy_geom_names(slung: bool) -> list[str]:
    pre = SLUNG_PREFIX if slung else HAND_PREFIX
    return [pre + n for n, _, _ in RIFLE_PROXIES]


def add_proxies_to_spec(spec: mujoco.MjSpec, *, hand_active: bool, slung_active: bool,
                        hand_body: str | None = None, slung_body: str | None = None) -> None:
    """Training: add proxy bodies (or reuse `hand_body` / `slung_body` if given) with capsule geoms + robot excludes."""
    robot_bodies = [b.name for b in spec.bodies if b.name and b.name != "world"]
    for slung, active, existing, (parent, pos, quat), body_name in (
        (False, hand_active, hand_body, HAND_MOUNT, HAND_PROXY_BODY),
        (True, slung_active, slung_body, SLUNG_MOUNT, SLUNG_PROXY_BODY),
    ):
        if existing is not None:
            body = spec.body(existing)
        else:
            body = spec.body(parent).add_body(name=body_name, pos=list(pos), quat=list(quat))
            body.mass = 1e-4
            body.inertia = [1e-7, 1e-7, 1e-7]
            body.explicitinertial = True
        for name, ft, r in RIFLE_PROXIES:
            g = body.add_geom(
                name=(SLUNG_PREFIX if slung else HAND_PREFIX) + name,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=list(ft),
                size=[r, 0.0, 0.0],
                density=0.0,
                rgba=[0.9, 0.2, 0.2, 0.0],
            )
            g.contype = 1 if active else 0
            g.conaffinity = 1 if active else 0
            g.group = 3
        for rb in robot_bodies:
            if rb != body.name:
                spec.add_exclude(bodyname1=body.name, bodyname2=rb)


def xml_proxy_geoms(slung: bool, active: bool) -> list[dict[str, str]]:
    """Deployment: attribute dicts for `<geom>` elements inside m4a1_rifle (slung=False) / m4a1_rifle_slung."""
    out = []
    for name, ft, r in RIFLE_PROXIES:
        out.append({
            "name": (SLUNG_PREFIX if slung else HAND_PREFIX) + name,
            "type": "capsule",
            "fromto": " ".join(f"{v:.4f}" for v in ft),
            "size": f"{r:.4f}",
            "mass": "0",
            "contype": "1" if active else "0",
            "conaffinity": "1" if active else "0",
            "group": "3",
            "rgba": "0.9 0.2 0.2 0",
        })
    return out


def set_active(model: mujoco.MjModel, geom_ids: Iterable[int], active: bool) -> None:
    for gid in geom_ids:
        model.geom_contype[gid] = 1 if active else 0
        model.geom_conaffinity[gid] = 1 if active else 0
