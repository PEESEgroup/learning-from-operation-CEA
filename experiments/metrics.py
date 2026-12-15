"""Key performance indicators for a controlled greenhouse episode."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def episode_metrics(ys: np.ndarray, us: np.ndarray, infos: List) -> Dict[str, float]:
    n = len(infos)
    resource_cost = float(sum(i.energy_cost for i in infos))
    heating_kwh = float(sum(i.heating_kwh for i in infos))
    co2_kg = float(sum(i.co2_kg for i in infos))
    revenue = float(infos[-1].crop_value) if infos else 0.0
    incremental_revenue = float(sum(i.revenue for i in infos))
    viol_T = 100.0 * float(np.mean([i.viol_T > 1e-6 for i in infos]))
    viol_RH = 100.0 * float(np.mean([i.viol_RH > 1e-6 for i in infos]))
    viol_CO2 = 100.0 * float(np.mean([i.viol_CO2 > 1e-6 for i in infos]))
    yield_g = float(ys[-1, 0]) if len(ys) else 0.0
    fallback_rate = 100.0 * float(np.mean([i.fallback_used for i in infos])) if infos else 0.0
    solver_steps = [i for i in infos if i.solver_status != "not_applicable"]
    solver_nonoptimal = (
        100.0
        * float(
            np.mean(
                [i.solver_status not in {"optimal", "optimal_inaccurate"} for i in solver_steps]
            )
        )
        if solver_steps
        else 0.0
    )
    co2_budget_rolling_max = (
        max(i.co2_budget_rolling_kg_m2 for i in infos) if infos else 0.0
    )
    co2_budget_violation_max = (
        max(i.co2_budget_violation_kg_m2 for i in infos) if infos else 0.0
    )
    co2_availability_violation_rate = (
        100.0
        * float(
            np.mean([i.co2_availability_violation > 1e-12 for i in infos])
        )
        if infos
        else 0.0
    )
    co2_availability_violation_max = (
        max(i.co2_availability_violation for i in infos) if infos else 0.0
    )
    return {
        "steps": n,
        "profit": revenue - resource_cost,
        "revenue": revenue,
        "incremental_revenue": incremental_revenue,
        # Backwards-compatible key: this is a monetary heat + CO2 cost, not an
        # energy quantity. New analyses should use ``resource_cost`` and report
        # the physical heating/CO2 components alongside it.
        "energy": resource_cost,
        "resource_cost": resource_cost,
        "heating_kwh": heating_kwh,
        "co2_kg": co2_kg,
        "yield": yield_g,  # g m^-2 dry weight
        "viol_T": viol_T,  # % of steps violating temperature
        "viol_RH": viol_RH,
        "viol_CO2": viol_CO2,
        "fallback_rate": fallback_rate,
        "solver_nonoptimal": solver_nonoptimal,
        "co2_budget_rolling_max_kg_m2": co2_budget_rolling_max,
        "co2_budget_violation_max_kg_m2": co2_budget_violation_max,
        "co2_availability_violation_rate": co2_availability_violation_rate,
        "co2_availability_violation_max": co2_availability_violation_max,
        "mean_T": float(np.mean(ys[:, 2])) if len(ys) else np.nan,
        "mean_RH": float(np.mean(ys[:, 3])) if len(ys) else np.nan,
    }


def surrogate_error_by_progress(progress: np.ndarray, err: np.ndarray, nbins: int = 20):
    """Bin one-step surrogate errors by developmental progress."""
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.digitize(progress, bins) - 1
    centers, means = [], []
    for b in range(nbins):
        m = err[idx == b]
        if m.size:
            centers.append(0.5 * (bins[b] + bins[b + 1]))
            means.append(float(np.mean(m)))
    return np.array(centers), np.array(means)
