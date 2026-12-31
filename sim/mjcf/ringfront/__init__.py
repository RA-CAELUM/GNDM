"""Load a Ringfront map with the repository's standard 29-DOF Unitree G1."""
from pathlib import Path

from .model import OUT


def load_with_g1(map_name):
    """Compile the stock actuated G1 at the origin on a Ringfront map (MuJoCo 4.1)."""
    import mujoco

    if map_name not in {p.stem for p in OUT.glob("*.xml")}:
        raise ValueError(f"Unknown Ringfront map {map_name!r}")
    repo = Path(__file__).resolve().parents[3]
    robot_file = repo / "thirdparty/unitree_ros/robots/g1_description/g1_29dof.xml"
    robot = mujoco.MjSpec.from_file(str(robot_file))
    arena = mujoco.MjSpec.from_file(str(OUT / f"{map_name}.xml"))

    robot.delete(robot.geom("floor"))
    for light in list(robot.lights):
        robot.delete(light)
    for texture in list(robot.textures):
        if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            robot.delete(texture)
    robot.visual = arena.visual
    robot.stat = arena.stat
    robot.attach(arena, prefix="map_", frame=robot.worldbody.add_frame())
    robot.geom("map_floor").name = "floor"
    return robot.compile()
