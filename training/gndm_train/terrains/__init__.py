"""Custom procedural terrains for GNDM paintball training (linear staircases & hurdle courses)."""

from .barrier_hurdles import BarrierHurdleTerrainCfg
from .hurdle_course import HurdleCourseTerrainCfg
from .linear_stairs import LinearStairsTerrainCfg
from .parkour_climb import ClimbBoxesTerrainCfg

__all__ = [
    "BarrierHurdleTerrainCfg",
    "ClimbBoxesTerrainCfg",
    "HurdleCourseTerrainCfg",
    "LinearStairsTerrainCfg",
]
