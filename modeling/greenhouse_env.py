"""Greenhouse simulation environment (the 'plant' the controller acts on).

Couples Van Henten dynamics, synthetic weather, a time-varying crop-coupling
task, benchmark economics, and comfort constraints behind a small reset/step API.

    env = GreenhouseEnv(cfg)
    obs = env.reset(regime=...)          # obs = measurable output y
    obs, reward, done, info = env.step(u)

`info` carries the true state, disturbances, physical resource use, benchmark
cost/value, and constraint violations for experiment logging.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np

from common.params import (
    VanHentenParams,
    EconomicParams,
    ClimateConstraints,
    ActuatorLimits,
)
from modeling.van_henten import VanHentenModel, saturation_vapour_conc
from modeling.weather import SyntheticWeather
from modeling.crop_evolution import BiologicalRegime
from modeling.energy import EnergyEconomics, ResourceSchedule
from modeling.actuator_gain import EffectiveActionModel


@dataclass
class EnvInfo:
    x: np.ndarray
    d: np.ndarray
    u_applied: np.ndarray
    energy_cost: float  # historical benchmark heat + CO2 cost [Hfl m^-2]
    heating_kwh: float
    co2_kg: float
    revenue: float  # signed incremental crop value
    crop_value: float  # terminal harvest value at this state
    viol_T: float
    viol_RH: float
    viol_CO2: float
    crop_mult: dict
    progress: float
    solver_status: str = "not_applicable"
    solver_name: str = ""
    solver_error: str = ""
    fallback_used: bool = False
    controller_backend: str = ""
    co2_price_multiplier: float = 1.0
    heat_price_multiplier: float = 1.0
    co2_availability_multiplier: float = 1.0
    co2_availability_violation: float = 0.0
    co2_budget_window_steps: int = 0
    co2_budget_rolling_kg_m2: float = 0.0
    co2_budget_violation_kg_m2: float = 0.0
    true_co2_actuator_gain: float = 1.0
    true_heat_actuator_gain: float = 1.0
    # Measured wall-clock cost of forming this decision, in seconds.  The
    # breakdown is reported only by the MPC controllers; rule-based
    # controllers leave the components at zero and record the total only.
    decide_seconds: float = 0.0
    context_seconds: float = 0.0
    rollout_jacobian_seconds: float = 0.0
    qp_seconds: float = 0.0


class GreenhouseEnv:
    def __init__(
        self,
        dt: float = 900.0,
        horizon_days: float = 35.0,
        season: str = "winter",
        seed: int = 0,
        params: Optional[VanHentenParams] = None,
        transpiration: str = "van_henten",
        econ: Optional[EconomicParams] = None,
        constraints: Optional[ClimateConstraints] = None,
        limits: Optional[ActuatorLimits] = None,
        biological_evolution: bool = True,
        weather=None,
        energy_scope=("grid_cost", "co2_cost", "crop_revenue"),
        resource_schedule: Optional[ResourceSchedule] = None,
        co2_budget_kg_m2: Optional[float] = None,
        co2_budget_window_seconds: float = 86400.0,
        actuator_gain=(1.0, 1.0, 1.0),
    ):
        self.dt = dt
        self.n_steps = int(horizon_days * 86400.0 / dt)
        self.model = EffectiveActionModel(
            VanHentenModel(params, transpiration=transpiration),
            actuator_gain=actuator_gain,
        )
        self.weather = weather or SyntheticWeather(dt=dt, seed=seed, season=season)
        self.resource_schedule = resource_schedule or ResourceSchedule()
        self.econ = EnergyEconomics(
            econ,
            dt=dt,
            energy_scope=energy_scope,
            resource_schedule=self.resource_schedule,
        )
        if co2_budget_kg_m2 is not None and (
            not np.isfinite(co2_budget_kg_m2) or co2_budget_kg_m2 < 0
        ):
            raise ValueError("co2_budget_kg_m2 must be null or non-negative")
        if (
            not np.isfinite(co2_budget_window_seconds)
            or co2_budget_window_seconds <= 0
        ):
            raise ValueError("co2_budget_window_seconds must be positive")
        window_steps = co2_budget_window_seconds / dt
        if not np.isclose(window_steps, round(window_steps), atol=1e-9, rtol=0.0):
            raise ValueError(
                "co2_budget_window_seconds must contain an integer number of steps"
            )
        self.co2_budget_kg_m2 = (
            None if co2_budget_kg_m2 is None else float(co2_budget_kg_m2)
        )
        self.co2_budget_window_seconds = float(co2_budget_window_seconds)
        self.co2_budget_window_steps = int(round(window_steps))
        self.cons = constraints or ClimateConstraints()
        self.limits = limits or ActuatorLimits()
        self.biological_evolution = biological_evolution
        self.regime: Optional[BiologicalRegime] = None
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(
        self,
        regime: Optional[BiologicalRegime] = None,
        x0: Optional[np.ndarray] = None,
        t0: float = 0.0,
    ):
        if t0 < 0:
            raise ValueError("environment reset t0 must be non-negative")
        self.k = 0
        self.weather_t0 = float(t0)
        self.t = float(t0)
        self.regime = regime or BiologicalRegime()
        self.u_prev = np.zeros(3, dtype=float)
        self.co2_mass_history: list[float] = []
        # initial state: seedling dry weight, indoor CO2/T/H near outdoor
        d0 = self.weather.at(self.weather_t0)
        self.x = (
            x0
            if x0 is not None
            else np.array([0.0027, d0[1], 15.0, 0.9 * saturation_vapour_conc(15.0, self.model.p)])
        )
        return self.model.output(self.x)

    # ------------------------------------------------------------------ #
    def _crop_mult(self):
        if not self.biological_evolution or self.regime is None:
            return None
        return self.regime.multipliers(self.t)

    def disturbance(self, k: Optional[int] = None) -> np.ndarray:
        if k is None:
            return self.weather.at(self.t)
        return self.weather.at(self.weather_t0 + k * self.dt)

    def co2_used_in_recent_steps(self, n_steps: int) -> float:
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
            raise ValueError("n_steps must be a non-negative integer")
        if n_steps == 0:
            return 0.0
        return float(sum(self.co2_mass_history[-n_steps:]))

    def co2_budget_remaining(self) -> float:
        if self.co2_budget_kg_m2 is None:
            return float("inf")
        return max(
            0.0,
            self.co2_budget_kg_m2
            - self.co2_used_in_recent_steps(self.co2_budget_window_steps - 1),
        )

    # ------------------------------------------------------------------ #
    def _violations(self, y: np.ndarray, radiation: float):
        _, co2_ppm, T, rh = y
        day = radiation >= self.cons.radiation_day_threshold
        T_min = self.cons.T_min_day if day else self.cons.T_min_night
        T_max = self.cons.T_max_day if day else self.cons.T_max_night
        viol_T = max(T_min - T, 0.0) + max(T - T_max, 0.0)
        viol_RH = max(rh - self.cons.RH_max, 0.0) + max(self.cons.RH_min - rh, 0.0)
        viol_CO2 = max(self.cons.CO2_min - co2_ppm, 0.0) + max(co2_ppm - self.cons.CO2_max, 0.0)
        return viol_T, viol_RH, viol_CO2

    def clip_action(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if u.shape != (3,) or not np.all(np.isfinite(u)):
            raise ValueError(f"action must be a finite shape-(3,) vector, got {u}")
        umin, umax = self.limits.as_array_min(), self.limits.as_array_max()
        clipped = np.clip(u, umin, umax)
        du = self.limits.du_max_frac * umax
        return np.clip(clipped, self.u_prev - du, self.u_prev + du)

    # ------------------------------------------------------------------ #
    def step(self, u: np.ndarray):
        u = self.clip_action(np.asarray(u, dtype=float))
        d = self.disturbance()
        crop_mult = self._crop_mult()
        schedule = self.resource_schedule.at(self.t)

        W_before = self.x[0]
        x_next = self.model.step(self.x, u, d, dt=self.dt, crop_mult=crop_mult)
        dW = x_next[0] - W_before

        y = self.model.output(x_next)
        energy_cost = self.econ.step_energy_cost(u, t_seconds=self.t)
        heating_kwh = float(u[2] * self.dt / 3.6e6)
        co2_kg = float(u[0] * self.dt * 1e-6)
        self.co2_mass_history.append(co2_kg)
        budget_used = self.co2_used_in_recent_steps(self.co2_budget_window_steps)
        budget_violation = (
            0.0
            if self.co2_budget_kg_m2 is None
            else max(budget_used - self.co2_budget_kg_m2, 0.0)
        )
        availability_cap = (
            self.limits.u_co2_max * schedule["co2_availability_multiplier"]
        )
        availability_violation = max(float(u[0]) - availability_cap, 0.0)
        revenue = self.econ.revenue(dW)
        crop_value = self.econ.terminal_revenue(x_next[0])
        viol_T, viol_RH, viol_CO2 = self._violations(y, d[0])

        # reward = profit - constraint penalty (soft)
        reward = revenue - energy_cost - 1e-3 * (viol_T + 0.1 * viol_RH + 0.001 * viol_CO2)

        self.x = x_next
        self.k += 1
        self.t += self.dt
        self.u_prev = u.copy()
        done = self.k >= self.n_steps
        progress = self.regime.progress(self.t) if self.regime is not None else 0.0
        info = EnvInfo(
            x_next.copy(),
            d.copy(),
            u.copy(),
            energy_cost,
            heating_kwh,
            co2_kg,
            revenue,
            crop_value,
            viol_T,
            viol_RH,
            viol_CO2,
            crop_mult or {},
            progress,
            co2_price_multiplier=schedule["co2_price_multiplier"],
            heat_price_multiplier=schedule["heat_price_multiplier"],
            co2_availability_multiplier=(
                schedule["co2_availability_multiplier"]
            ),
            co2_availability_violation=availability_violation,
            co2_budget_window_steps=self.co2_budget_window_steps,
            co2_budget_rolling_kg_m2=budget_used,
            co2_budget_violation_kg_m2=budget_violation,
            true_co2_actuator_gain=float(self.model.actuator_gain[0]),
            true_heat_actuator_gain=float(self.model.actuator_gain[2]),
        )
        return y, reward, done, info

    # ------------------------------------------------------------------ #
    def rollout(self, controller, verbose: bool = False):
        """Run a full episode with a controller exposing ``act(y, env)``."""
        ys, us, infos = [], [], []
        y = self.model.output(self.x)
        for _ in range(self.n_steps):
            decide_started = perf_counter()
            u = controller.act(y, self)
            decide_seconds = perf_counter() - decide_started
            y, r, done, info = self.step(u)
            info.decide_seconds = float(decide_seconds)
            info.context_seconds = float(getattr(controller, "last_context_seconds", 0.0))
            info.rollout_jacobian_seconds = float(
                getattr(controller, "last_rollout_jacobian_seconds", 0.0)
            )
            info.qp_seconds = float(getattr(controller, "last_qp_seconds", 0.0))
            info.solver_status = str(getattr(controller, "last_solver_status", "not_applicable"))
            info.solver_name = str(getattr(controller, "last_solver_name", ""))
            info.solver_error = str(getattr(controller, "last_error", ""))
            info.fallback_used = bool(getattr(controller, "last_fallback_used", False))
            info.controller_backend = str(
                getattr(controller, "backend_metadata", {}).get(
                    "backend", type(controller).__name__
                )
            )
            ys.append(y)
            us.append(info.u_applied.copy())
            infos.append(info)
            if done:
                break
        return np.array(ys), np.array(us), infos
