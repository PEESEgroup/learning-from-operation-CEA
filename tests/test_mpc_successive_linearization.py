from types import MethodType

import numpy as np
import pytest

from algorithm.forecasting import PersistenceForecaster
from algorithm.in_context_mpc import InContextMPC, ppm_to_kg
from modeling import GreenhouseEnv, RegimeBank


class TrackingNonlinearLinearizer:
    """Small physical-state surrogate whose Jacobian changes with biomass."""

    def __init__(self):
        self.calls = []

    def predict(self, x, u, d):
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        d = np.asarray(d, dtype=float)
        next_state = np.empty(4, dtype=float)
        next_state[0] = x[0] + 0.05 * x[0] ** 2 + 1e-5 * u[2] + 1e-4
        next_state[1] = 0.98 * x[1] + 1e-6 * u[0] + 0.02 * d[1]
        next_state[2] = 0.99 * x[2] + 1e-3 * (u[2] - u[1]) + 0.01 * d[2]
        next_state[3] = 0.99 * x[3] + 0.01 * d[3]
        return next_state

    def linearize(self, x, u, d):
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        d = np.asarray(d, dtype=float)
        self.calls.append((x.copy(), u.copy(), d.copy()))
        A = np.diag([1.0 + 0.1 * x[0], 0.98, 0.99, 0.99])
        B = np.zeros((4, 3), dtype=float)
        B[0, 2] = 1e-5
        B[1, 0] = 1e-6
        B[2, 1] = -1e-3
        B[2, 2] = 1e-3
        E = np.zeros((4, 4), dtype=float)
        E[1, 1] = 0.02
        E[2, 2] = 0.01
        E[3, 3] = 0.01
        y0 = self.predict(x, u, d)
        c = y0 - A @ x - B @ u - E @ d
        return A, B, E, c


class StageTrackingLinearizer(TrackingNonlinearLinearizer):
    def __init__(self):
        super().__init__()
        self.progress = None
        self.progress_calls = []
        self.context_progress = []

    def set_progress(self, progress):
        self.progress = float(progress)
        self.progress_calls.append(self.progress)

    def update_context(self, x, u, d, x_next):
        del x, u, d, x_next
        self.context_progress.append(self.progress)


def _controller(linearizer=None, horizon=3, **kwargs):
    return InContextMPC(
        linearizer or TrackingNonlinearLinearizer(),
        PersistenceForecaster(),
        horizon=horizon,
        energy_scope=(),
        **kwargs,
    )


def _valid_state():
    return np.array([0.05, ppm_to_kg(800.0, 18.0), 18.0, 0.009])


def _night_forecast(horizon):
    return np.tile(np.array([0.0, 7.4e-4, 10.0, 0.006]), (horizon, 1))


def test_linearization_configuration_is_explicit():
    assert _controller(linearization_mode="frozen").linearization_iterations == 1
    with pytest.raises(ValueError, match="linearization_mode"):
        _controller(linearization_mode="typo")
    with pytest.raises(ValueError, match="positive integer"):
        _controller(linearization_iterations=0)
    with pytest.raises(ValueError, match="must be 1"):
        _controller(linearization_mode="frozen", linearization_iterations=2)


def test_previous_plan_is_shifted_and_rate_feasible():
    mpc = _controller(horizon=3)
    mpc._u_prev = np.array([0.2, 1.0, 10.0])
    mpc._action_plan = np.array(
        [
            [0.25, 1.2, 15.0],
            [0.30, 1.3, 20.0],
            [0.35, 1.4, 25.0],
        ]
    )

    shifted = mpc._shifted_action_plan()

    assert np.allclose(
        shifted,
        np.array(
            [
                [0.30, 1.3, 20.0],
                [0.35, 1.4, 25.0],
                [0.35, 1.4, 25.0],
            ]
        ),
    )
    previous = np.vstack([mpc._u_prev, shifted[:-1]])
    du = mpc.limits.du_max_frac * mpc.limits.as_array_max()
    assert np.all(np.abs(shifted - previous) <= du + 1e-12)


def test_trajectory_mode_linearizes_at_every_predicted_point():
    linearizer = TrackingNonlinearLinearizer()
    mpc = _controller(linearizer=linearizer, horizon=3)
    x0 = _valid_state()
    actions = np.array(
        [[0.1, 0.2, 5.0], [0.2, 0.3, 10.0], [0.3, 0.4, 15.0]]
    )
    disturbances = _night_forecast(3)

    states = mpc._nominal_rollout(x0, actions, disturbances)
    A, B, E, c = mpc._trajectory_linearization(
        states, actions, disturbances
    )

    assert A.shape == (3, 4, 4)
    assert B.shape == (3, 4, 3)
    assert E.shape == (3, 4, 4)
    assert c.shape == (3, 4)
    assert len(linearizer.calls) == 3
    assert np.allclose(
        np.stack([call[0] for call in linearizer.calls]), states[:-1]
    )
    assert np.allclose(
        np.stack([call[1] for call in linearizer.calls]), actions
    )
    assert len(np.unique(A[:, 0, 0])) == 3


def test_stage_specific_A_propagates_robust_error():
    uncertainty = np.array([1.0, 2.0, 3.0, 4.0])
    mpc = _controller(
        horizon=2,
        robust_state_uncertainty=uncertainty,
    )
    A = np.stack([2.0 * np.eye(4), 3.0 * np.eye(4)])

    errors = mpc._robust_error_trajectory(A)

    assert np.allclose(errors[0], uncertainty)
    assert np.allclose(errors[1], 4.0 * uncertainty)


def test_frozen_mode_keeps_single_current_point_linearization():
    env = GreenhouseEnv(horizon_days=0.02, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    linearizer = TrackingNonlinearLinearizer()
    mpc = _controller(
        linearizer=linearizer,
        horizon=3,
        linearization_mode="frozen",
    )
    mpc._solve_qp = lambda *args, **kwargs: np.zeros(3)

    action = mpc.act(env.model.output(env.x), env)

    assert len(linearizer.calls) == 1
    x_call, u_call, d_call = linearizer.calls[0]
    assert np.allclose(x_call, env.x)
    assert np.allclose(u_call, env.u_prev)
    assert np.allclose(d_call, env.disturbance())
    assert np.allclose(action, 0.0)
    assert mpc.last_linearization_mode == "frozen"
    assert mpc.last_linearization_iterations == 1
    assert not mpc.last_fallback_used


def test_context_residual_uses_previous_stage_then_planning_uses_current_stage():
    env = GreenhouseEnv(horizon_days=0.03, seed=0)
    regime = RegimeBank(seed=0).get("eval", 0)
    env.reset(regime=regime)
    linearizer = StageTrackingLinearizer()
    mpc = _controller(
        linearizer=linearizer,
        horizon=1,
        linearization_mode="frozen",
    )
    mpc._solve_qp = lambda *args, **kwargs: np.zeros(3)

    first = mpc.act(env.model.output(env.x), env)
    env.step(first)
    mpc.act(env.model.output(env.x), env)

    previous_progress = regime.progress(env.t - env.dt)
    current_progress = regime.progress(env.t)
    assert linearizer.context_progress == [pytest.approx(previous_progress)]
    assert linearizer.progress_calls[-2:] == [
        pytest.approx(previous_progress),
        pytest.approx(current_progress),
    ]
    assert mpc.last_nominal_prior_progress == pytest.approx(current_progress)


def test_act_records_two_relinearization_iterations_and_plan():
    env = GreenhouseEnv(horizon_days=0.02, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    linearizer = TrackingNonlinearLinearizer()
    mpc = _controller(
        linearizer=linearizer,
        horizon=3,
        linearization_mode="trajectory",
        linearization_iterations=2,
    )
    qp_calls = []

    def fake_solve(self, x0, A, B, E, c, d_fore, solve_env):
        del x0, B, E, c, d_fore, solve_env
        qp_calls.append(np.asarray(A).copy())
        increment = np.array([0.01, 0.01, 0.01])
        plan = self._project_action_plan(self._qp_warm_start_actions + increment)
        self._qp_candidate_actions = plan
        self._qp_candidate_states = self._qp_warm_start_states.copy()
        self.last_solver_name = "test_double"
        self.last_solver_status = "optimal"
        return plan[0].copy()

    mpc._solve_qp = MethodType(fake_solve, mpc)
    action = mpc.act(env.model.output(env.x), env)

    assert len(qp_calls) == 2
    assert len(linearizer.calls) == 2 * mpc.H
    assert mpc.last_linearization_mode == "trajectory"
    assert mpc.last_linearization_iterations == 2
    assert mpc.last_plan_actions.shape == (mpc.H, 3)
    assert mpc.last_plan_states.shape == (mpc.H + 1, 4)
    assert np.allclose(action, mpc.last_plan_actions[0])
    assert not mpc.last_fallback_used


def test_qp_accepts_stage_specific_dynamics():
    pytest.importorskip("gurobipy")
    env = GreenhouseEnv(horizon_days=0.02, seed=0)
    mpc = _controller(horizon=2)
    x0 = _valid_state()
    A = np.stack([np.eye(4), np.eye(4)])
    A[1, 0, 0] = 2.0
    B = np.zeros((2, 4, 3))
    E = np.zeros((2, 4, 4))
    c = np.zeros((2, 4))
    c[0, 0] = 0.001
    c[1, 0] = 0.002

    first = mpc._solve_qp(x0, A, B, E, c, _night_forecast(2), env)

    assert first is not None
    assert mpc.last_solver_status == "optimal"
    assert mpc._qp_candidate_states[1, 0] == pytest.approx(0.051)
    assert mpc._qp_candidate_states[2, 0] == pytest.approx(0.104)


def test_night_co2_constraint_respects_reachable_rate_limit():
    pytest.importorskip("gurobipy")
    env = GreenhouseEnv(horizon_days=0.02, seed=0)
    mpc = _controller(
        horizon=1,
        linearization_mode="frozen",
        linearization_iterations=1,
    )
    mpc._u_prev = np.array([0.6, 0.0, 0.0])
    x0 = _valid_state()
    A = np.eye(4)
    B = np.zeros((4, 3))
    E = np.zeros((4, 4))
    c = np.zeros(4)

    first = mpc._solve_qp(x0, A, B, E, c, _night_forecast(1), env)

    du_co2 = mpc.limits.du_max_frac * mpc.limits.u_co2_max
    reachable = mpc._u_prev[0] - du_co2
    assert first is not None
    assert mpc.last_solver_status == "optimal"
    assert first[0] == pytest.approx(reachable, abs=1e-8)
