import numpy as np
import pytest

from algorithm.forecasting import PersistenceForecaster
from algorithm.in_context_mpc import (
    InContextMPC,
    ResourceConstraintInfeasible,
    ppm_to_kg,
)
from common.config import load_config, validate_config
from modeling.energy import EnergyEconomics, ResourceSchedule
from modeling.greenhouse_env import GreenhouseEnv


class IdentityLinearizer:
    def predict(self, x, u, d):
        del u, d
        return np.asarray(x, dtype=float)

    def linearize(self, x, u, d):
        del x, u, d
        return np.eye(4), np.zeros((4, 3)), np.zeros((4, 4)), np.zeros(4)


def _valid_state():
    return np.array([0.05, ppm_to_kg(800.0, 18.0), 18.0, 0.009])


def _day_forecast(horizon):
    return np.tile(np.array([100.0, 7.4e-4, 18.0, 0.006]), (horizon, 1))


def _budgeted_pair(*, horizon=4, budget=5.4e-4, schedule=None):
    schedule = schedule or ResourceSchedule()
    window_seconds = horizon * 900.0
    env = GreenhouseEnv(
        horizon_days=0.1,
        resource_schedule=schedule,
        co2_budget_kg_m2=budget,
        co2_budget_window_seconds=window_seconds,
    )
    mpc = InContextMPC(
        IdentityLinearizer(),
        PersistenceForecaster(),
        horizon=horizon,
        resource_schedule=schedule,
        co2_budget_kg_m2=budget,
        co2_budget_window_seconds=window_seconds,
        energy_scope=("crop_revenue",),
        r_effort=0.0,
    )
    return env, mpc


def test_resource_schedule_drives_the_same_environment_cost_accounting():
    schedule = ResourceSchedule(
        interval_seconds=900.0,
        co2_price_multipliers=(0.5, 2.0),
        heat_price_multipliers=(2.0, 0.5),
        co2_availability_multipliers=(1.0, 0.25),
    )
    action = np.array([1.0, 0.0, 100.0])
    economics = EnergyEconomics(resource_schedule=schedule)

    first = economics.step_energy_cost(action, t_seconds=0.0)
    second = economics.step_energy_cost(action, t_seconds=900.0)

    expected_first = (
        economics.p.cost_co2 * 0.5 * 900.0e-6
        + economics.p.cost_heat * 2.0 * 100.0 * 900.0
    )
    expected_second = (
        economics.p.cost_co2 * 2.0 * 900.0e-6
        + economics.p.cost_heat * 0.5 * 100.0 * 900.0
    )
    assert first == pytest.approx(expected_first)
    assert second == pytest.approx(expected_second)
    assert schedule.at(900.0)["co2_availability_multiplier"] == 0.25


def test_config_requires_horizon_to_cover_budget_and_schedule_windows():
    cfg = load_config("configs/det_mpc.yaml")
    cfg.controller.co2_budget_kg_m2 = 0.01
    cfg.controller.co2_budget_window_hours = 12.0
    cfg.controller.horizon = 47
    with pytest.raises(ValueError, match="cover the complete CO2 budget window"):
        validate_config(cfg)

    cfg.controller.horizon = 48
    validate_config(cfg)
    cfg.controller.co2_price_multipliers = [1.0] * 49
    cfg.controller.heat_price_multipliers = [1.0] * 49
    cfg.controller.co2_availability_multipliers = [1.0] * 49
    cfg.controller.resource_schedule_interval_hours = 0.25
    with pytest.raises(ValueError, match="resource schedule period"):
        validate_config(cfg)


def test_rate_forced_mass_is_rejected_before_gurobi():
    env, mpc = _budgeted_pair(budget=2.0e-4)
    env.u_prev = np.array([0.5, 0.0, 0.0])
    mpc._u_prev = env.u_prev.copy()
    x0 = _valid_state()

    contract = mpc._resource_plan_contract(_day_forecast(mpc.H), env)

    assert not contract["feasible"]
    assert "rate-forced minimum" in contract["reason"]
    with pytest.raises(ResourceConstraintInfeasible, match="rate-forced minimum"):
        mpc._solve_qp(
            x0,
            np.eye(4),
            np.zeros((4, 3)),
            np.zeros((4, 4)),
            np.zeros(4),
            _day_forecast(mpc.H),
            env,
        )
    assert mpc.last_solver_status == "resource_infeasible"
    assert mpc.last_fallback_used is False
    with pytest.raises(ResourceConstraintInfeasible):
        mpc.act(env.model.output(env.x), env)
    assert mpc.last_fallback_used is False


def test_unreachable_hard_availability_window_is_explicitly_infeasible():
    schedule = ResourceSchedule(
        interval_seconds=900.0,
        co2_price_multipliers=(1.0, 1.0, 1.0, 1.0),
        heat_price_multipliers=(1.0, 1.0, 1.0, 1.0),
        co2_availability_multipliers=(1.0, 0.0, 0.0, 0.0),
    )
    env, mpc = _budgeted_pair(budget=1.0, schedule=schedule)
    env.u_prev = np.array([0.5, 0.0, 0.0])
    mpc._u_prev = env.u_prev.copy()

    contract = mpc._resource_plan_contract(_day_forecast(mpc.H), env)

    assert not contract["feasible"]
    assert contract["infeasible_step"] == 1
    assert "availability/night cap" in contract["reason"]


def test_short_budget_horizon_rejects_unreachable_terminal_safe_set():
    env, mpc = _budgeted_pair(horizon=1, budget=1.0)
    env.u_prev = np.array([0.5, 0.0, 0.0])
    mpc._u_prev = env.u_prev.copy()

    contract = mpc._resource_plan_contract(_day_forecast(1), env)

    assert not contract["feasible"]
    assert contract["infeasible_step"] == 0
    assert "ramp-safe set" in contract["reason"]


def test_native_qp_budget_binds_and_terminal_action_is_ramp_safe():
    pytest.importorskip("gurobipy")
    budget = 5.4e-4
    env, mpc = _budgeted_pair(budget=budget)
    x0 = _valid_state()
    A = np.eye(4)
    B = np.zeros((4, 3))
    B[0, 0] = 1e-3

    first = mpc._solve_qp(
        x0,
        A,
        B,
        np.zeros((4, 4)),
        np.zeros(4),
        _day_forecast(mpc.H),
        env,
    )

    planned_mass = float(np.sum(mpc._qp_candidate_actions[:, 0]) * 900.0e-6)
    nominal_cap = mpc.co2_budget_nominal_cap_kg_m2
    du_co2 = mpc.limits.du_max_frac * mpc.limits.u_co2_max
    assert first is not None
    assert mpc.last_solver_status == "optimal"
    assert planned_mass <= nominal_cap + 1e-10
    assert planned_mass == pytest.approx(nominal_cap, abs=5e-10)
    assert mpc._qp_candidate_actions[-1, 0] <= du_co2 + 1e-9


def test_scaled_budget_row_releases_only_numerical_ramp_guard():
    pytest.importorskip("gurobipy")
    budget = 5.4e-4
    env, mpc = _budgeted_pair(budget=budget)
    env.u_prev = np.array([0.36, 0.0, 0.0])
    mpc._u_prev = env.u_prev.copy()

    mass_scale = mpc.dt * 1e-6
    forced_first_mass = (env.u_prev[0] - 0.1 * mpc.limits.u_co2_max) * mass_scale
    # Emulate a preceding solution landing half a row tolerance above the
    # nominal internal cap.  Ramp-down can use the numerical margin while the
    # unchanged declared budget remains strictly protected.
    env.co2_mass_history = [
        mpc.co2_budget_nominal_cap_kg_m2 - forced_first_mass + 0.5e-10,
        0.0,
        0.0,
    ]

    contract = mpc._resource_plan_contract(_day_forecast(mpc.H), env)

    assert contract["feasible"]
    assert contract["co2_budget_kg_m2"] == budget
    assert contract["co2_constraint_kg_to_g_scale"] == 1e3
    assert (
        contract["rolling_windows"][0]["constraint_budget_kg_m2"]
        > mpc.co2_budget_nominal_cap_kg_m2
    )
    assert (
        contract["rolling_windows"][0]["constraint_budget_kg_m2"]
        < mpc.co2_budget_hard_cap_kg_m2
    )

    x0 = _valid_state()
    B = np.zeros((4, 3))
    B[0, 0] = 1e-3
    first = mpc._solve_qp(
        x0,
        np.eye(4),
        B,
        np.zeros((4, 4)),
        np.zeros(4),
        _day_forecast(mpc.H),
        env,
    )
    assert first is not None
    assert mpc.last_solver_status == "optimal"
    assert mpc.solver_events[-1]["co2_constraint_kg_to_g_scale"] == 1e3
    assert mpc.solver_events[-1]["max_constraint_violation"] <= 1e-7

    _, _, _, info = env.step(first)
    assert info.co2_budget_rolling_kg_m2 < budget
    assert info.co2_budget_violation_kg_m2 == 0.0


def test_environment_reports_rolling_budget_without_enforcing_by_clipping():
    budget = 4.0e-4
    env = GreenhouseEnv(
        horizon_days=0.1,
        co2_budget_kg_m2=budget,
        co2_budget_window_seconds=3600.0,
    )
    infos = []
    for _ in range(4):
        _, _, _, info = env.step(np.array([1.2, 0.0, 0.0]))
        infos.append(info)

    assert infos[-1].co2_budget_window_steps == 4
    assert infos[-1].co2_budget_rolling_kg_m2 > budget
    assert infos[-1].co2_budget_violation_kg_m2 > 0.0
    assert infos[-1].u_applied[0] > 0.0
