import numpy as np
import pytest
from modeling import GreenhouseEnv, RegimeBank
from algorithm.linearizer import AnalyticLinearizer
from algorithm.forecasting import PersistenceForecaster, PerfectForecaster


def test_analytic_linearizer_shapes():
    lin = AnalyticLinearizer()
    x = np.array([0.05, 1.0e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])
    A, B, E, c = lin.linearize(x, u, d)
    assert (
        A.shape == (4, 4)
        and B.shape == (4, 3)
        and E.shape == (4, 4)
        and c.shape == (4,)
    )


def test_mpc_runs_if_gurobi():
    pytest.importorskip("gurobipy")
    from algorithm.in_context_mpc import InContextMPC

    env = GreenhouseEnv(horizon_days=1, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    mpc = InContextMPC(AnalyticLinearizer(), PersistenceForecaster(), horizon=6)
    ys, us, infos = env.rollout(mpc)
    assert us.shape[1] == 3
    assert np.all(us >= -1e-6)  # non-negative actuator use
    assert {info.solver_name for info in infos} == {"GUROBI_DIRECT"}
    assert all(
        info.solver_status != "user_limit" or info.fallback_used for info in infos
    )


def test_perfect_forecaster_uses_env_weather():
    env = GreenhouseEnv(horizon_days=1, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    fc = PerfectForecaster(noise_std=0.0)
    hist = np.tile(env.disturbance(), (64, 1))
    d = fc.forecast(hist, horizon=6, env=env)
    assert d.shape == (6, 4)
    # perfect preview matches the cached realized weather at those times
    assert np.allclose(d[0], env.weather.at(env.t))


def test_mpc_with_perfect_preview_runs():
    pytest.importorskip("gurobipy")
    from algorithm.in_context_mpc import InContextMPC

    env = GreenhouseEnv(horizon_days=1, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    mpc = InContextMPC(AnalyticLinearizer(), PerfectForecaster(), horizon=6)
    ys, us, infos = env.rollout(mpc)
    assert us.shape[1] == 3
    assert {info.solver_name for info in infos} == {"GUROBI_DIRECT"}
    assert all(
        info.solver_status != "user_limit" or info.fallback_used for info in infos
    )
