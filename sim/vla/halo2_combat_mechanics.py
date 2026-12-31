#!/usr/bin/env python3
"""Canonical Halo 2 Shields, Health, and Weapon Damage Mechanics for GNDM Campaign Eval.

Provides realistic Halo 2 Master Chief survivability & weapon ballistics for quantitative
whole-body control & cover-utilization evaluation (ZERO cheat forces on the G1+ robot!):
  - G1+ (Master Chief): 70.0 Mjolnir Shield (5.0 s recharge delay, 35.0/s recharge rate) + 45.0 Health
  - Authentic Halo 2 weapon damage table (plasma bonus vs. shields, kinetic bonus vs. unshielded health)
  - Enemy lore shields/health (Heretic Elite, Jackal, Hunter) + UNSC Friendly ROE tracking
"""

from __future__ import annotations

from dataclasses import dataclass

# Canonical Halo 2 weapon damage profiles:
#   dmg_body: base damage per hit
#   shield_mult: multiplier against energy shields (plasma excels vs. shields!)
#   health_mult: multiplier against unshielded flesh/armor (kinetic/headshot excels vs. health!)
#   headshot_mult: bonus when ray hits upper 22% of target hitbox while unshielded
#   proj_speed_mps: projectile speed (914 m/s hitscan-like kinetic vs. 20-35 m/s dodgeable Covenant plasma!)
#   bolt_rgba: visual plasma bolt color (None for kinetic raycast)
HALO2_WEAPONS: dict[str, dict] = {
    "magnum": {
        "dmg_body": 26.0, "shield_mult": 1.00, "health_mult": 1.15, "headshot_mult": 2.2,
        "proj_speed_mps": 914.0, "rof_hz": 3.5, "bolt_rgba": None,
    },
    "weaponshumanbattle_rifle": {
        "dmg_body": 18.0, "shield_mult": 0.95, "health_mult": 1.15, "headshot_mult": 2.0,
        "proj_speed_mps": 914.0, "rof_hz": 2.2, "bolt_rgba": None,
    },
    "weaponshumansmg": {
        "dmg_body": 5.5, "shield_mult": 0.90, "health_mult": 1.05, "headshot_mult": 1.3,
        "proj_speed_mps": 450.0, "rof_hz": 12.0, "bolt_rgba": None,
    },
    "weaponshumanshotgun": {
        "dmg_body": 95.0, "shield_mult": 1.00, "health_mult": 1.25, "headshot_mult": 1.2,
        "proj_speed_mps": 400.0, "rof_hz": 1.0, "bolt_rgba": None,
    },
    "weaponshumanassault_rifle": {
        "dmg_body": 7.5, "shield_mult": 0.92, "health_mult": 1.08, "headshot_mult": 1.3,
        "proj_speed_mps": 750.0, "rof_hz": 10.0, "bolt_rgba": None,
    },
    "weaponscovenantcarbine": {
        "dmg_body": 14.0, "shield_mult": 1.00, "health_mult": 1.15, "headshot_mult": 2.0,
        "proj_speed_mps": 38.0, "rof_hz": 2.5, "bolt_rgba": (0.20, 1.00, 0.32, 0.95),
    },
    "weaponscovenantplasma_rifle": {
        "dmg_body": 10.0, "shield_mult": 1.40, "health_mult": 0.85, "headshot_mult": 1.0,
        "proj_speed_mps": 24.0, "rof_hz": 6.0, "bolt_rgba": (0.18, 0.78, 1.00, 0.95),
    },
    "weaponscovenantplasma_pistol": {
        "dmg_body": 8.0, "shield_mult": 1.45, "health_mult": 0.80, "headshot_mult": 1.0,
        "proj_speed_mps": 22.0, "rof_hz": 3.0, "bolt_rgba": (0.22, 1.00, 0.45, 0.95),
    },
    "hunter_fuel_rod": {
        "dmg_body": 48.0, "shield_mult": 1.20, "health_mult": 1.25, "headshot_mult": 1.0,
        "proj_speed_mps": 18.0, "rof_hz": 0.45, "bolt_rgba": (0.35, 1.00, 0.12, 0.98),
    },
}

HALO2_UNIT_STATS: dict[str, dict] = {
    "master_chief_g1":      {"shield": 70.0, "health": 45.0, "delay_s": 5.0, "regen_per_s": 35.0},
    "heretic_elite_halo_2": {"shield": 70.0, "health": 45.0, "delay_s": 5.0, "regen_per_s": 28.0},
    "arbiter_halo_2":       {"shield": 70.0, "health": 45.0, "delay_s": 5.0, "regen_per_s": 35.0},
    "jackal_halo_2":        {"shield": 40.0, "health": 35.0, "delay_s": 5.5, "regen_per_s": 20.0},
    "grunt_halo_2":         {"shield":  0.0, "health": 25.0, "delay_s": 99.0, "regen_per_s": 0.0},
    "hunter_halo_2":        {"shield":  0.0, "health": 180.0, "delay_s": 99.0, "regen_per_s": 0.0},
    "halo_2_unsc_marine":   {"shield":  0.0, "health": 50.0, "delay_s": 99.0, "regen_per_s": 0.0},
    "halo_2_sgt_johnson":   {"shield":  0.0, "health": 75.0, "delay_s": 99.0, "regen_per_s": 0.0},
    "halo_2_odst":          {"shield":  0.0, "health": 65.0, "delay_s": 99.0, "regen_per_s": 0.0},
}


@dataclass
class Halo2Vitality:
    """Tracks Halo 2 regenerating Mjolnir/Sangheili shields + underlying health."""

    unit_type: str = "master_chief_g1"
    shield: float = 70.0
    max_shield: float = 70.0
    health: float = 45.0
    max_health: float = 45.0
    recharge_delay_s: float = 5.0
    recharge_rate: float = 35.0
    time_since_hit_s: float = 10.0
    hits_taken: int = 0
    shield_breaks: int = 0
    total_damage_taken: float = 0.0

    @classmethod
    def for_unit(cls, unit_type: str) -> "Halo2Vitality":
        st = HALO2_UNIT_STATS.get(unit_type, HALO2_UNIT_STATS["master_chief_g1"])
        return cls(
            unit_type=unit_type,
            shield=st["shield"],
            max_shield=st["shield"],
            health=st["health"],
            max_health=st["health"],
            recharge_delay_s=st["delay_s"],
            recharge_rate=st["regen_per_s"],
        )

    @property
    def alive(self) -> bool:
        return self.health > 0.0

    @property
    def shield_frac(self) -> float:
        return self.shield / max(self.max_shield, 1e-6) if self.max_shield > 0 else 0.0

    @property
    def health_frac(self) -> float:
        return self.health / max(self.max_health, 1e-6)

    def apply_hit(self, weapon_name: str, headshot: bool = False) -> float:
        """Apply canonical Halo 2 weapon hit; returns total damage dealt."""
        w = HALO2_WEAPONS.get(weapon_name, HALO2_WEAPONS["magnum"])
        self.time_since_hit_s = 0.0
        self.hits_taken += 1
        dmg_dealt = 0.0

        if self.shield > 0.0:
            s_dmg = w["dmg_body"] * w["shield_mult"]
            if s_dmg >= self.shield:
                overflow_frac = (s_dmg - self.shield) / max(s_dmg, 1e-6)
                dmg_dealt += self.shield
                self.shield = 0.0
                self.shield_breaks += 1
                h_dmg = w["dmg_body"] * w["health_mult"] * overflow_frac
                self.health = max(0.0, self.health - h_dmg)
                dmg_dealt += h_dmg
            else:
                self.shield -= s_dmg
                dmg_dealt += s_dmg
        else:
            mult = w["health_mult"] * (w["headshot_mult"] if headshot else 1.0)
            h_dmg = w["dmg_body"] * mult
            self.health = max(0.0, self.health - h_dmg)
            dmg_dealt += h_dmg

        self.total_damage_taken += dmg_dealt
        return dmg_dealt

    def step(self, dt: float) -> None:
        """Advance recharge timer; regenerates shields smoothly after 5.0 s without taking damage."""
        if not self.alive:
            return
        self.time_since_hit_s += dt
        if self.max_shield > 0.0 and self.shield < self.max_shield and self.time_since_hit_s >= self.recharge_delay_s:
            self.shield = min(self.max_shield, self.shield + self.recharge_rate * dt)
