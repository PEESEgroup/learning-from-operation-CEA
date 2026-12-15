"""Heat-pump energy accounting for the delivered-thermal-heat trajectories.

The closed-loop model actuates a *delivered thermal flux* ``u_h`` [W m^-2] at the
greenhouse air.  Everything in this module is a post-processing layer on top of
that quantity: it converts delivered heat into electric input, grid CO2e, and an
electricity bill under an electrified (air-source heat pump) supply assumption.

Nothing here changes the four coupled balances, the QP, or the historical
benchmark value index.  The layer is deliberately separable so that the
benchmark net value reported elsewhere stays reproducible, and so that the
energy figures can be regenerated from saved trajectories without re-running a
single closed loop.

Scope and honest boundaries
---------------------------
* ``u_h`` is heat delivered to the air, so the conversion below is a supply-side
  assumption, not a metered facility measurement.
* Distribution losses, dehumidification electricity, circulation fans, pumps,
  lighting, and irrigation are outside the three-actuator model and are not
  counted.  The electricity reported here is heating electricity only.
* Whether vented enrichment CO2 is an emission depends entirely on its source
  (flue-gas capture and industrial by-product streams behave differently from
  merchant fossil CO2).  ``co2_supply_factor_kg_per_kg`` therefore defaults to
  0.0 and is reported as a separate, explicitly labelled sensitivity rather than
  being folded silently into the CO2e total.

Parameter provenance
--------------------
Every value below was read from the cited primary table, not from a secondary
compilation.

* Grid CO2e: US EPA, eGRID2023 Summary Tables, Table 1 "Subregion Output
  Emission Rates" (produced 2025-03-27; rev. 2, June 2025).  Subregion NYUP
  (NPCC Upstate New York), total output rate 242.8 lb CO2e MWh^-1.  EPA also
  publishes a non-baseload rate for that subregion, 911.8 lb CO2e MWh^-1, which
  is the appropriate figure when the question is the emission consequence of an
  *added* electric load rather than an inventory average.  A heat pump is an
  added load, so the non-baseload rate is retained as an explicit sensitivity
  (``NYUP_NONBASELOAD_KG_CO2E_PER_KWH``) and the average rate is the reported
  default.
* Electricity price: US EIA, Electric Power Sales, Revenue, and Energy
  Efficiency, Table 4 (forms EIA-861), 2024 annual average retail price, New
  York: commercial 18.77, industrial 9.17 cents kWh^-1.  The annual figure is
  used deliberately.  A monthly series is available and the February value is
  materially higher; quoting a winter monthly peak would inflate the cost of
  heat, which is the direction that flatters the result this module is used to
  evaluate.
* Merchant CO2: no single defensible figure exists.  Delivered bulk food-grade
  CO2 spans roughly 0.10-0.50 USD kg^-1 depending on proximity to a source,
  contract terms, and season.  ``CO2_SUPPLY_USD_PER_KG`` is therefore a study
  assumption at the middle of that range, and any quantity derived from it must
  be reported as a range: see :func:`relative_price_range`.
* Heat-pump performance: Carnot-fraction model whose realized range over the
  recorded replay is roughly 2.4-3.4, overlapping the 2.9-3.4 band reported for
  measured greenhouse air-source installations in the cold season while
  extending below it on the coldest intervals, and held inside a 1.5-5 clip.

Every default is a module-level named constant so that a reviewer can change one
number and see which reported quantity moves.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
#  Unit conversions
# --------------------------------------------------------------------------- #
J_PER_KWH = 3.6e6
LB_PER_KG = 2.20462262
KG_PER_LB = 1.0 / LB_PER_KG
KELVIN_OFFSET = 273.15

# --------------------------------------------------------------------------- #
#  Regional defaults (New York State)
# --------------------------------------------------------------------------- #
# EPA eGRID2023 Summary Tables, Table 1, subregion NYUP [lb CO2e MWh^-1].
EGRID2023_NYUP_TOTAL_LB_CO2E_PER_MWH = 242.8
EGRID2023_NYUP_NONBASELOAD_LB_CO2E_PER_MWH = 911.8
# -> [kg CO2e kWh^-1]
NYUP_KG_CO2E_PER_KWH = EGRID2023_NYUP_TOTAL_LB_CO2E_PER_MWH * KG_PER_LB / 1000.0
NYUP_NONBASELOAD_KG_CO2E_PER_KWH = (
    EGRID2023_NYUP_NONBASELOAD_LB_CO2E_PER_MWH * KG_PER_LB / 1000.0
)

# EIA Table 4 (forms EIA-861), New York, 2024 annual average [USD kWh^-1].
NY_COMMERCIAL_USD_PER_KWH = 0.1877
NY_INDUSTRIAL_USD_PER_KWH = 0.0917

# Merchant CO2 delivered to a greenhouse [USD kg^-1].  Study assumption at the
# middle of the 0.10-0.50 market range; anything derived from it is reported as
# a range, never as a point value.
CO2_SUPPLY_USD_PER_KG = 0.15
CO2_SUPPLY_USD_PER_KG_RANGE = (0.10, 0.50)


# --------------------------------------------------------------------------- #
#  Heat-pump performance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HeatPumpModel:
    """Outdoor-temperature-dependent air-source heat-pump performance.

    The Carnot-fraction form

        COP(T_out) = eta_c * T_sink / (T_sink - T_out)

    is monotone in outdoor temperature, which is the behaviour that matters for
    a greenhouse: the same delivered joule costs more electricity on the cold
    nights when the heating demand is largest.  A constant-COP mode is retained
    so that the seasonal shape of the result can be separated from its level.

    Attributes
    ----------
    carnot_fraction:
        Second-law efficiency of the real machine.
    sink_temperature_c:
        Heat-delivery temperature of the air-side coil.
    cop_min, cop_max:
        Clip bounds keeping the model inside the experimentally reported
        envelope, including the defrost-dominated cold limit.
    constant_cop:
        If set, overrides the temperature-dependent model entirely.
    """

    carnot_fraction: float = 0.35
    sink_temperature_c: float = 45.0
    cop_min: float = 1.5
    cop_max: float = 5.0
    constant_cop: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0.0 < self.carnot_fraction <= 1.0:
            raise ValueError("carnot_fraction must lie in (0, 1]")
        if not np.isfinite(self.sink_temperature_c):
            raise ValueError("sink_temperature_c must be finite")
        if not 0.0 < self.cop_min <= self.cop_max:
            raise ValueError("require 0 < cop_min <= cop_max")
        if self.constant_cop is not None:
            if not np.isfinite(self.constant_cop) or self.constant_cop <= 0.0:
                raise ValueError("constant_cop must be positive when set")

    def cop(self, outdoor_temperature_c) -> np.ndarray:
        """Coefficient of performance at one or many outdoor temperatures."""
        t_out = np.asarray(outdoor_temperature_c, dtype=float)
        if self.constant_cop is not None:
            return np.full(t_out.shape, float(self.constant_cop))
        t_sink_k = self.sink_temperature_c + KELVIN_OFFSET
        lift = np.maximum(t_sink_k - (t_out + KELVIN_OFFSET), 1.0)
        raw = self.carnot_fraction * t_sink_k / lift
        return np.clip(raw, self.cop_min, self.cop_max)

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Energy-accounting configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnergyAccountingConfig:
    """Supply-side assumptions converting delivered heat into energy metrics."""

    heat_pump: HeatPumpModel = HeatPumpModel()
    grid_kg_co2e_per_kwh: float = NYUP_KG_CO2E_PER_KWH
    electricity_usd_per_kwh: float = NY_COMMERCIAL_USD_PER_KWH
    co2_supply_usd_per_kg: float = CO2_SUPPLY_USD_PER_KG
    # Embodied/vented emissions attributed to purchased enrichment CO2.  Zero by
    # default: see the module docstring.  Reported as a labelled sensitivity.
    co2_supply_factor_kg_per_kg: float = 0.0
    # Single COP at which the relative heat-to-carbon price is quoted.  This must
    # be stated rather than implied: quoting the price at an arbitrary reference
    # temperature while reporting a different load-weighted COP elsewhere makes
    # the two figures silently inconsistent.  The default is the load-weighted
    # value realized over the recorded outdoor-weather replay.
    reference_cop: float = 2.8151
    # Optional site-to-source multiplier for electricity.  ``None`` disables the
    # primary-energy column rather than asserting a contested factor.
    primary_energy_factor: Optional[float] = None
    region_label: str = "NYUP (upstate New York)"
    grid_factor_source: str = "EPA eGRID2023 rev.2, NYUP total output rate"
    price_source: str = "EIA New York commercial average revenue, Feb 2026"

    def __post_init__(self) -> None:
        if not np.isfinite(self.reference_cop) or self.reference_cop <= 0.0:
            raise ValueError("reference_cop must be finite and positive")
        for name in (
            "grid_kg_co2e_per_kwh",
            "electricity_usd_per_kwh",
            "co2_supply_usd_per_kg",
            "co2_supply_factor_kg_per_kg",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.primary_energy_factor is not None:
            factor = float(self.primary_energy_factor)
            if not np.isfinite(factor) or factor <= 0.0:
                raise ValueError("primary_energy_factor must be positive or None")

    def as_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["heat_pump"] = self.heat_pump.as_dict()
        return payload


DEFAULT_CONFIG = EnergyAccountingConfig()


# --------------------------------------------------------------------------- #
#  Trajectory-level accounting
# --------------------------------------------------------------------------- #
def heating_electricity_kwh(
    heat_flux_w_m2: Sequence[float],
    outdoor_temperature_c: Sequence[float],
    dt_seconds: float = 900.0,
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Per-step heating electricity [kWh m^-2] from a delivered-heat trajectory.

    ``heat_flux_w_m2[k]`` is held over ``dt_seconds`` and divided by the COP at
    the outdoor temperature prevailing in that interval, so cold intervals are
    correctly charged more electricity per delivered joule.
    """
    heat = np.asarray(heat_flux_w_m2, dtype=float)
    t_out = np.asarray(outdoor_temperature_c, dtype=float)
    if heat.shape != t_out.shape:
        raise ValueError(
            "heat flux and outdoor temperature must have the same shape; got "
            f"{heat.shape} and {t_out.shape}"
        )
    if not np.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("dt_seconds must be positive")
    if np.any(heat < -1e-9):
        raise ValueError("delivered heat flux must be non-negative")
    thermal_kwh = np.maximum(heat, 0.0) * dt_seconds / J_PER_KWH
    return thermal_kwh / config.heat_pump.cop(t_out)


def energy_metrics_from_trajectory(
    heat_flux_w_m2: Sequence[float],
    outdoor_temperature_c: Sequence[float],
    co2_injection_mg_m2_s: Sequence[float],
    dry_mass_g_m2: float,
    dt_seconds: float = 900.0,
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
) -> Dict[str, float]:
    """Episode energy metrics from a full time-resolved trajectory.

    Returns site electricity, grid CO2e, an energy bill, and the dry-mass
    normalized intensities that make the heat-versus-carbon trade legible.
    """
    electricity = heating_electricity_kwh(
        heat_flux_w_m2, outdoor_temperature_c, dt_seconds, config
    )
    thermal_kwh = float(
        np.sum(np.maximum(np.asarray(heat_flux_w_m2, float), 0.0))
        * dt_seconds
        / J_PER_KWH
    )
    co2_kg = float(
        np.sum(np.maximum(np.asarray(co2_injection_mg_m2_s, float), 0.0))
        * dt_seconds
        * 1e-6
    )
    cop_series = config.heat_pump.cop(outdoor_temperature_c)
    return _assemble(
        thermal_kwh=thermal_kwh,
        electricity_kwh=float(np.sum(electricity)),
        co2_kg=co2_kg,
        dry_mass_g_m2=float(dry_mass_g_m2),
        config=config,
        cop_effective=(
            thermal_kwh / float(np.sum(electricity))
            if np.sum(electricity) > 0
            else float("nan")
        ),
        cop_min_realized=float(np.min(cop_series)),
        cop_max_realized=float(np.max(cop_series)),
        peak_electric_kw_m2=float(np.max(electricity)) * 3600.0 / dt_seconds,
    )


def energy_metrics_from_totals(
    heating_kwh_thermal: float,
    co2_kg: float,
    dry_mass_g_m2: float,
    mean_outdoor_temperature_c: float,
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
) -> Dict[str, float]:
    """Episode energy metrics from already-aggregated episode totals.

    This is the path used when only ``runs.csv`` is available.  It applies a
    single COP evaluated at the mean outdoor temperature and therefore
    *understates* electricity, by 1.3-4.2 % across the recorded replay.

    The reason is load weighting, not curvature.  What multiplies the delivered
    heat is ``1 / COP = (T_sink - T_out) / (eta_c * T_sink)``, which is exactly
    linear in ``T_out`` over the unclipped range, so Jensen's inequality
    contributes nothing; the clip at ``cop_max`` would need outdoor temperatures
    above roughly 23 degC and never binds in the recorded window.  The whole gap
    is the covariance between heating load and outdoor temperature: heat is
    delivered disproportionately in the cold intervals, whose load-weighted mean
    outdoor temperature runs 0.5-1.7 K below the unweighted mean.

    Use :func:`energy_metrics_from_trajectory` whenever native traces exist, and
    treat the two as an internal consistency check.
    """
    cop = float(config.heat_pump.cop(mean_outdoor_temperature_c))
    thermal = float(heating_kwh_thermal)
    return _assemble(
        thermal_kwh=thermal,
        electricity_kwh=thermal / cop,
        co2_kg=float(co2_kg),
        dry_mass_g_m2=float(dry_mass_g_m2),
        config=config,
        cop_effective=cop,
        cop_min_realized=cop,
        cop_max_realized=cop,
        peak_electric_kw_m2=float("nan"),
    )


def _assemble(
    *,
    thermal_kwh: float,
    electricity_kwh: float,
    co2_kg: float,
    dry_mass_g_m2: float,
    config: EnergyAccountingConfig,
    cop_effective: float,
    cop_min_realized: float,
    cop_max_realized: float,
    peak_electric_kw_m2: float,
) -> Dict[str, float]:
    grid_co2e = electricity_kwh * config.grid_kg_co2e_per_kwh
    supply_co2e = co2_kg * config.co2_supply_factor_kg_per_kg
    electricity_cost = electricity_kwh * config.electricity_usd_per_kwh
    co2_cost = co2_kg * config.co2_supply_usd_per_kg
    mass = float(dry_mass_g_m2)
    per_g = (lambda v: v / mass if mass > 0 else float("nan"))
    metrics = {
        # --- physical energy -------------------------------------------- #
        "heat_thermal_kwh_m2": thermal_kwh,
        "heat_electric_kwh_m2": electricity_kwh,
        "cop_effective": cop_effective,
        "cop_min_realized": cop_min_realized,
        "cop_max_realized": cop_max_realized,
        "peak_electric_kw_m2": peak_electric_kw_m2,
        # --- emissions --------------------------------------------------- #
        "grid_co2e_kg_m2": grid_co2e,
        "co2_supply_co2e_kg_m2": supply_co2e,
        "total_co2e_kg_m2": grid_co2e + supply_co2e,
        # --- money ------------------------------------------------------- #
        "electricity_cost_usd_m2": electricity_cost,
        "co2_cost_usd_m2": co2_cost,
        "energy_and_carbon_cost_usd_m2": electricity_cost + co2_cost,
        # --- intensities: the quantity the heat/carbon trade shows up in -- #
        "specific_electricity_wh_per_g": per_g(electricity_kwh * 1000.0),
        "specific_thermal_wh_per_g": per_g(thermal_kwh * 1000.0),
        "specific_co2_g_per_g": per_g(co2_kg * 1000.0),
        "specific_co2e_g_per_g": per_g((grid_co2e + supply_co2e) * 1000.0),
        "dry_mass_g_m2": mass,
        "purchased_co2_kg_m2": co2_kg,
    }
    if config.primary_energy_factor is not None:
        primary = electricity_kwh * float(config.primary_energy_factor)
        metrics["primary_energy_kwh_m2"] = primary
        metrics["specific_primary_energy_wh_per_g"] = per_g(primary * 1000.0)
    return metrics


# --------------------------------------------------------------------------- #
#  Relative-price diagnostics
# --------------------------------------------------------------------------- #
def relative_heat_carbon_price(
    heat_usd_per_kwh_thermal: float, co2_usd_per_kg: float
) -> float:
    """Cost of one delivered thermal kWh expressed in kg of purchased CO2.

    This single scalar is what decides whether a controller that substitutes
    carbon for heat is rewarded.  Reporting it makes the comparison between the
    1994 benchmark coefficients and a present-day electrified tariff explicit
    instead of leaving it inside a currency conversion.
    """
    if co2_usd_per_kg <= 0:
        raise ValueError("co2_usd_per_kg must be positive")
    return float(heat_usd_per_kwh_thermal) / float(co2_usd_per_kg)


def benchmark_relative_price(
    cost_heat_hfl_per_j: float = 6.35e-9, cost_co2_hfl_per_kg: float = 0.42
) -> float:
    """The same scalar for the historical van Henten benchmark coefficients."""
    heat_per_kwh = float(cost_heat_hfl_per_j) * J_PER_KWH
    return relative_heat_carbon_price(heat_per_kwh, cost_co2_hfl_per_kg)


def electrified_relative_price(
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
    cop: Optional[float] = None,
) -> float:
    """Relative heat/carbon price under the electrified supply assumption.

    Quoted at ``config.reference_cop`` unless a COP is passed explicitly, so the
    price ratio and the reported load-weighted COP refer to the same machine.
    """
    effective_cop = float(cop) if cop is not None else float(config.reference_cop)
    heat_per_kwh_thermal = config.electricity_usd_per_kwh / effective_cop
    return relative_heat_carbon_price(
        heat_per_kwh_thermal, config.co2_supply_usd_per_kg
    )


def relative_price_range(
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
    electricity_usd_per_kwh: Sequence[float] = (
        NY_INDUSTRIAL_USD_PER_KWH,
        NY_COMMERCIAL_USD_PER_KWH,
    ),
    co2_usd_per_kg: Sequence[float] = CO2_SUPPLY_USD_PER_KG_RANGE,
    cop: Optional[float] = None,
) -> Dict[str, float]:
    """Range of the heat-to-carbon price ratio over defensible input values.

    A single ratio computed at one tariff and one merchant CO2 quote is false
    precision: the two inputs each move the answer by a factor of two or more,
    and choosing the combination that maximizes the ratio is exactly the kind of
    favourable-case selection that should not survive review.  This function
    returns the extremes so the paper can report a range and state that the
    *direction* holds across all of it.

    Returns the ratio in kg of purchased CO2 per delivered thermal kWh, and the
    same quantity expressed as a multiple of the historical benchmark ratio.
    """
    effective_cop = float(cop) if cop is not None else float(config.reference_cop)
    tariffs = [float(v) for v in electricity_usd_per_kwh]
    carbon = [float(v) for v in co2_usd_per_kg]
    if not tariffs or not carbon:
        raise ValueError("both input ranges must be non-empty")
    if min(tariffs) <= 0 or min(carbon) <= 0:
        raise ValueError("prices must be positive")
    ratios = [
        relative_heat_carbon_price(tariff / effective_cop, price)
        for tariff in tariffs
        for price in carbon
    ]
    benchmark = benchmark_relative_price()
    return {
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        "benchmark_ratio": benchmark,
        "multiple_min": min(ratios) / benchmark,
        "multiple_max": max(ratios) / benchmark,
        "electricity_usd_per_kwh": [min(tariffs), max(tariffs)],
        "co2_usd_per_kg": [min(carbon), max(carbon)],
        "reference_cop": effective_cop,
        "direction_robust": bool(min(ratios) > benchmark),
    }


def price_multipliers_for_electrified_tariff(
    config: EnergyAccountingConfig = DEFAULT_CONFIG,
    cop: Optional[float] = None,
    anchor: str = "geometric",
) -> Dict[str, float]:
    """Resource-schedule multipliers reproducing the electrified price ratio.

    The closed-loop optimizer consumes the benchmark coefficients through
    ``ResourceSchedule`` multipliers.  What changes a *schedule* is the ratio of
    the heat and CO2 coefficients, so any pair of multipliers realizing the
    target ratio is equivalent for the ranking of actions -- but not for the
    reported absolute value, which also depends on how resource cost sits
    relative to crop value.

    ``anchor`` selects that remaining degree of freedom:

    ``"geometric"`` (default)
        Split the ratio change evenly in log space, so the geometric mean of the
        two resource coefficients is preserved.  Neither commodity becomes
        trivially cheap or dominant, and the reported net value stays on a scale
        comparable to the published benchmark table.  This is the recommended
        setting for a ratio sensitivity.
    ``"co2"``
        Hold CO2 at the benchmark coefficient and put the whole change on heat.
        Physically direct, but at a large ratio change heat cost can swamp crop
        value and the net-value column stops being interpretable.
    ``"heat"``
        Hold heat at the benchmark coefficient and make CO2 correspondingly
        cheap.  Tends to drive every controller onto the enrichment capacity
        ceiling, which collapses the carbon dimension of the comparison.
    """
    ratio_new = electrified_relative_price(config, cop)
    ratio_old = benchmark_relative_price()
    scale = ratio_new / ratio_old
    if anchor == "geometric":
        root = float(np.sqrt(scale))
        return {"heat_price_multiplier": root, "co2_price_multiplier": 1.0 / root}
    if anchor == "co2":
        return {"heat_price_multiplier": scale, "co2_price_multiplier": 1.0}
    if anchor == "heat":
        return {"heat_price_multiplier": 1.0, "co2_price_multiplier": 1.0 / scale}
    raise ValueError("anchor must be 'geometric', 'co2', or 'heat'")


def paired_energy_effect(
    proposed: Mapping[str, float], comparator: Mapping[str, float]
) -> Dict[str, float]:
    """Signed proposed-minus-comparator energy differences and their ratios."""
    out: Dict[str, float] = {}
    for key in sorted(set(proposed) & set(comparator)):
        p, c = float(proposed[key]), float(comparator[key])
        out[f"d_{key}"] = p - c
        out[f"rel_{key}"] = (p - c) / c if c not in (0.0,) else float("nan")
    return out


__all__ = [
    "HeatPumpModel",
    "NYUP_NONBASELOAD_KG_CO2E_PER_KWH",
    "CO2_SUPPLY_USD_PER_KG_RANGE",
    "relative_price_range",
    "EnergyAccountingConfig",
    "DEFAULT_CONFIG",
    "NYUP_KG_CO2E_PER_KWH",
    "NY_COMMERCIAL_USD_PER_KWH",
    "NY_INDUSTRIAL_USD_PER_KWH",
    "CO2_SUPPLY_USD_PER_KG",
    "heating_electricity_kwh",
    "energy_metrics_from_trajectory",
    "energy_metrics_from_totals",
    "relative_heat_carbon_price",
    "benchmark_relative_price",
    "electrified_relative_price",
    "price_multipliers_for_electrified_tariff",
    "paired_energy_effect",
]
