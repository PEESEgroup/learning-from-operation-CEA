"""Energy economics and the profit objective.

Historical benchmark net value (Van Henten/Tap formulation):

    net_value = dry-mass crop value - heating cost - CO2 cost

The coefficients are historical Dutch-guilder benchmark values, not current
market prices. ``energy_cost`` is retained as a backwards-compatible name for
the combined monetary resource cost; it is not a physical energy quantity.
Tariffs, PV, and supplemental lighting are outside this three-actuator model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from common.params import EconomicParams


@dataclass(frozen=True)
class ResourceSchedule:
    """Deterministic, periodic resource prices and actuator availability.

    Profiles are sampled with zero-order hold.  A length-one profile is
    constant; longer profiles repeat after ``len(profile) * interval_seconds``.
    Price entries are non-negative multipliers of the benchmark coefficients.
    Availability entries are fractions of the physical CO2 actuator maximum.
    """

    interval_seconds: float = 3600.0
    co2_price_multipliers: tuple[float, ...] = (1.0,)
    heat_price_multipliers: tuple[float, ...] = (1.0,)
    co2_availability_multipliers: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        if not np.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("resource schedule interval_seconds must be positive")
        profiles = {
            "co2_price_multipliers": self.co2_price_multipliers,
            "heat_price_multipliers": self.heat_price_multipliers,
            "co2_availability_multipliers": self.co2_availability_multipliers,
        }
        lengths = set()
        for name, profile in profiles.items():
            values = tuple(float(value) for value in profile)
            if not values or not np.all(np.isfinite(values)):
                raise ValueError(f"resource schedule {name} must be finite and non-empty")
            if name == "co2_availability_multipliers":
                if any(value < 0.0 or value > 1.0 for value in values):
                    raise ValueError(
                        "CO2 availability multipliers must lie in [0, 1]"
                    )
            elif any(value < 0.0 for value in values):
                raise ValueError(f"resource schedule {name} must be non-negative")
            object.__setattr__(self, name, values)
            lengths.add(len(values))
        if len(lengths) != 1:
            raise ValueError("all resource schedule profiles must have equal length")

    @property
    def n_intervals(self) -> int:
        return len(self.co2_price_multipliers)

    @property
    def period_seconds(self) -> float:
        return self.n_intervals * self.interval_seconds

    def index_at(self, t_seconds: float) -> int:
        if not np.isfinite(t_seconds) or t_seconds < 0:
            raise ValueError("resource schedule time must be finite and non-negative")
        return int(np.floor(t_seconds / self.interval_seconds)) % self.n_intervals

    def at(self, t_seconds: float) -> dict[str, float]:
        index = self.index_at(t_seconds)
        return {
            "co2_price_multiplier": self.co2_price_multipliers[index],
            "heat_price_multiplier": self.heat_price_multipliers[index],
            "co2_availability_multiplier": self.co2_availability_multipliers[index],
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "interval_seconds": float(self.interval_seconds),
            "co2_price_multipliers": list(self.co2_price_multipliers),
            "heat_price_multipliers": list(self.heat_price_multipliers),
            "co2_availability_multipliers": list(
                self.co2_availability_multipliers
            ),
        }


class EnergyEconomics:
    def __init__(
        self,
        params: Optional[EconomicParams] = None,
        dt: float = 900.0,
        energy_scope=("grid_cost", "co2_cost", "crop_revenue"),
        resource_schedule: Optional[ResourceSchedule] = None,
    ):
        self.p = params or EconomicParams()
        self.dt = dt
        self.scope = set(energy_scope)
        self.resource_schedule = resource_schedule or ResourceSchedule()

    # ---- instantaneous energy cost of one control action ---------------- #
    def step_energy_cost(self, u: np.ndarray, t_seconds: float = 0.0) -> float:
        u_co2, _, u_heat = u
        schedule = self.resource_schedule.at(t_seconds)
        # Heating/grid energy and CO2 are separate commodities.
        heat_J = u_heat * self.dt
        heat_cost = (
            self.p.cost_heat
            * schedule["heat_price_multiplier"]
            * heat_J
            if "grid_cost" in self.scope
            else 0.0
        )
        co2_cost = 0.0
        if "co2_cost" in self.scope:
            co2_cost = (
                self.p.cost_co2
                * schedule["co2_price_multiplier"]
                * (u_co2 * self.dt * 1e-6)
            )
        return float(heat_cost + co2_cost)

    # ---- crop revenue from a biomass increment -------------------------- #
    def revenue(self, dW_kg: float) -> float:
        """Benchmark marginal crop value applied to modeled dry-mass gain."""
        if "crop_revenue" not in self.scope:
            return 0.0
        return float(self.p.price_per_kg * dW_kg)

    def terminal_revenue(self, W_kg: float) -> float:
        """Fixed plus marginal benchmark crop value at harvest dry mass."""
        if "crop_revenue" not in self.scope:
            return 0.0
        return float(self.p.price_fixed + self.p.price_per_kg * W_kg)
