"""Large-scale combined-arms wargame harness (Humanoid Infantry + UMBT + ISR/Attack Drones).

Bridges GNDM's procedural theater generator (`sim/mjcf/generate_theater.py`),
combined-arms asset specs (`sim/mbt.py`, `sim/drones.py`, `sim/isr.py`), and
GPU/CPU vectorized tactical simulation for Blue vs Red engagements at platoon
to battalion scale (e.g., 128v128 G1 infantry, 8v8 UMBTs, 6v6 drones).
"""

from sim.wargame.engine import (
    ForceOrder,
    TeamDoctrine,
    UnitKind,
    WargameConfig,
    WargameEngine,
    WargameMetrics,
)

__all__ = [
    "ForceOrder",
    "TeamDoctrine",
    "UnitKind",
    "WargameConfig",
    "WargameEngine",
    "WargameMetrics",
]
