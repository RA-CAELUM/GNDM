"""G1 upper body with the 5-finger Inspire RH56DFQ right hand as a fixed-base manipulator.

Built at load time from the read-only Unitree URDF (thirdparty/unitree_ros/.../g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf).
The Inspire hand has 12 finger joints but only 6 motors (thumb yaw, thumb pitch, index, middle, ring, pinky); the
other 6 joints follow through linkages. MuJoCo's URDF importer ignores <mimic>, so the couplings are added here as
joint equality constraints with the URDF multipliers. Every joint except the right arm and right hand is deleted
(links stay rigid in their zero pose); only the right arm and hand keep collision.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

_REPO = Path(__file__).resolve().parents[3]
_G1_DIR = _REPO / "thirdparty/unitree_ros/robots/g1_description"
G1_INSPIRE_URDF = _G1_DIR / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"

RIGHT_ARM_JOINTS = (
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
  "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# the 6 motor-driven Inspire joints
INSPIRE_ACTUATED = (
  "R_thumb_proximal_yaw_joint", "R_thumb_proximal_pitch_joint", "R_index_proximal_joint", "R_middle_proximal_joint",
  "R_ring_proximal_joint", "R_pinky_proximal_joint",
)
# follower joint -> (driver joint, multiplier), from the URDF <mimic> tags
INSPIRE_COUPLINGS = {
  "R_thumb_intermediate_joint": ("R_thumb_proximal_pitch_joint", 1.6),
  "R_thumb_distal_joint": ("R_thumb_proximal_pitch_joint", 2.4),
  "R_index_intermediate_joint": ("R_index_proximal_joint", 1.0),
  "R_middle_intermediate_joint": ("R_middle_proximal_joint", 1.0),
  "R_ring_intermediate_joint": ("R_ring_proximal_joint", 1.0),
  "R_pinky_intermediate_joint": ("R_pinky_proximal_joint", 1.0),
}
FINGERTIP_BODIES = ("R_thumb_distal", "R_index_intermediate", "R_middle_intermediate", "R_ring_intermediate",
                    "R_pinky_intermediate")
PELVIS_HEIGHT = 0.79
GRASP_SITE_POS = (0.16, 0.04, 0.0)  # between the thumb tip and the index/middle pads (palm side is +y)


def _in_right_arm(body: mujoco.MjsBody) -> bool:
  b = body
  while b is not None and b.name != "world":
    if b.name == "right_shoulder_pitch_link":
      return True
    b = b.parent
  return False


def get_g1_inspire_arm_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(G1_INSPIRE_URDF))
  spec.meshdir = str(_G1_DIR)
  spec.compiler.fusestatic = False  # keep pelvis / hand-base bodies so the robot can be raised and sites attached
  for coll in (spec.actuators, spec.sensors, spec.keys, spec.excludes, spec.equalities):
    for el in list(coll):
      spec.delete(el)
  keep = set(RIGHT_ARM_JOINTS) | set(INSPIRE_ACTUATED) | set(INSPIRE_COUPLINGS)
  for j in list(spec.joints):
    if j.name not in keep:
      spec.delete(j)
  for top in [b for b in spec.worldbody.bodies]:
    p = list(top.pos)
    top.pos = (p[0], p[1], p[2] + PELVIS_HEIGHT)
  per_body: dict[str, int] = {}
  for g in spec.geoms:
    body = g.parent
    if body is None or not _in_right_arm(body):
      g.contype = 0
      g.conaffinity = 0
    else:
      k = per_body.get(body.name, 0)
      per_body[body.name] = k + 1
      g.name = f"{body.name}_collision" if k == 0 else f"{body.name}_collision{k}"
  for follower, (driver, mult) in INSPIRE_COUPLINGS.items():
    eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=follower, name2=driver)
    eq.data[0:5] = [0.0, mult, 0.0, 0.0, 0.0]
    eq.solref = (0.005, 1.0)
  spec.body("right_wrist_yaw_link").add_site(name="grasp_site", pos=GRASP_SITE_POS, size=(0.01, 0.01, 0.01),
                                              rgba=(0.1, 0.9, 0.1, 0.6), group=3)
  return spec
