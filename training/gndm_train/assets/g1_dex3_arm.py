"""G1 upper body with the stock Dex3-1 right hand as a fixed-base manipulator (right arm 7 + hand 7 DOF).

Built at load time from the read-only Unitree MJCF (thirdparty/unitree_ros, never modified): actuators, keyframes,
sensors and the floating base are dropped; every joint except the right arm and right hand is deleted (those links
stay rigid in their zero pose, legs straight); only the right arm, hand and the table-facing torso keep collision.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

_REPO = Path(__file__).resolve().parents[3]
G1_DEX3_XML = _REPO / "thirdparty/unitree_ros/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml"

RIGHT_ARM_JOINTS = (
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
  "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
RIGHT_HAND_JOINTS = (
  "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
  "right_hand_middle_0_joint", "right_hand_middle_1_joint", "right_hand_index_0_joint", "right_hand_index_1_joint",
)
PELVIS_HEIGHT = 0.79
# grasp point between the fingertips, in the right_wrist_yaw_link frame (set from FK of a half-closed hand)
GRASP_SITE_POS = (0.12, 0.035, 0.0)  # palm side is +y


def _in_right_arm(body: mujoco.MjsBody) -> bool:
  b = body
  while b is not None and b.name != "world":
    if b.name == "right_shoulder_pitch_link":
      return True
    b = b.parent
  return False


def get_g1_dex3_arm_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(G1_DEX3_XML))
  for coll in (spec.actuators, spec.sensors, spec.keys, spec.excludes, spec.equalities):
    for el in list(coll):
      spec.delete(el)
  keep = set(RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS)
  for j in list(spec.joints):
    if j.name not in keep:
      spec.delete(j)
  pelvis = spec.body("pelvis")
  pelvis.pos = (0.0, 0.0, PELVIS_HEIGHT)
  per_body: dict[str, int] = {}
  for g in spec.geoms:
    body = g.parent
    if body is None or not _in_right_arm(body):
      g.contype = 0
      g.conaffinity = 0
    elif g.contype != 0 or g.conaffinity != 0:
      k = per_body.get(body.name, 0)
      per_body[body.name] = k + 1
      g.name = f"{body.name}_collision" if k == 0 else f"{body.name}_collision{k}"
  spec.body("right_wrist_yaw_link").add_site(name="grasp_site", pos=GRASP_SITE_POS, size=(0.01, 0.01, 0.01),
                                              rgba=(0.1, 0.9, 0.1, 0.6), group=3)
  return spec
