"""In-context Model Predictive Control for the greenhouse.

    1. a weather preview supplies the disturbance trajectory over the horizon
       (non-learned by default; see algorithm/forecasting.py);
    2. a surrogate dynamics model -- the in-context transformer, which adapts a
       local transition relation from recent completed transitions -- is
       linearised along a shifted
       warm-start trajectory (or, for the legacy mode, only at the current
       operating point);
    3. a receding-horizon QP over the actuators maximises profit subject to the
       crop-comfort envelope; the first action is applied.

Method background & provenance: docs/algorithm_mapping.md.

The surrogate is pluggable (``ICLSurrogate`` for the learned local transition
adapter, ``AnalyticLinearizer`` as a nominal equation-based reference), so the
optimiser can be validated before the transformer is trained.
"""

from __future__ import annotations

from time import perf_counter
from typing import Optional

import numpy as np

from common.params import (
    EconomicParams,
    ClimateConstraints,
    ActuatorLimits,
    VanHentenParams,
)
from modeling.van_henten import saturation_vapour_conc
from modeling.energy import ResourceSchedule

_R_GAS, _M_CO2, _P_ATM = 8.314, 0.04401, 101325.0

# Write rolling CO2 rows in g/m2, not kg/m2.  This keeps their coefficients
# near one while making a 1e-7 row tolerance only 1e-10 kg/m2.  Target ten
# such tolerances below the declared budget and keep two as a hard guard; the
# intervening numerical margin is released only when ramp-down forces it.
# The environment still checks the unchanged declared experimental budget.
_GUROBI_FEASIBILITY_TOL = 1e-7
_CO2_CONSTRAINT_KG_TO_G = 1e3
_CO2_ROW_TOL_KG_M2 = (
    _GUROBI_FEASIBILITY_TOL / _CO2_CONSTRAINT_KG_TO_G
)
_CO2_BUDGET_NOMINAL_RESERVE_KG_M2 = 10.0 * _CO2_ROW_TOL_KG_M2
_CO2_BUDGET_HARD_GUARD_KG_M2 = 2.0 * _CO2_ROW_TOL_KG_M2


class ResourceConstraintInfeasible(RuntimeError):
    """Raised before optimization when hard resource/rate limits conflict."""


def ppm_to_kg(ppm, T):
    return ppm * _M_CO2 * _P_ATM / (_R_GAS * (T + 273.15) * 1e6)


class InContextMPC:
    def __init__(
        self,
        linearizer,
        forecaster,
        horizon: int = 15,
        dt: float = 900.0,
        econ: Optional[EconomicParams] = None,
        cons: Optional[ClimateConstraints] = None,
        limits: Optional[ActuatorLimits] = None,
        r_effort: float = 0.0,
        slack_penalty: float = 1e3,
        vhp: Optional[VanHentenParams] = None,
        energy_scope=("grid_cost", "co2_cost", "crop_revenue"),
        sync_crop_mult: bool = False,
        robust_state_uncertainty=None,
        linearization_mode: str = "trajectory",
        linearization_iterations: Optional[int] = None,
        linearization_tolerance: float = 1e-3,
        resource_schedule: Optional[ResourceSchedule] = None,
        co2_budget_kg_m2: Optional[float] = None,
        co2_budget_window_seconds: float = 86400.0,
        terminal_biomass_value_multiplier: float = 1.0,
    ):
        self.lin = linearizer
        self.forecaster = forecaster
        self.H = horizon
        self.dt = dt
        self.econ = econ or EconomicParams()
        self.cons = cons or ClimateConstraints()
        self.limits = limits or ActuatorLimits()
        # Absolute-action regularisation changes the marginal CO2 and heat
        # prices implied by the economic objective.  Rate constraints already
        # regularise actuator moves, so the legacy knob is accepted only at
        # zero to make old call sites fail loudly instead of silently changing
        # the resource economics.
        if (
            isinstance(r_effort, (bool, np.bool_))
            or not np.isfinite(r_effort)
            or float(r_effort) != 0.0
        ):
            raise ValueError(
                "r_effort is disabled and must be 0; actuator use is priced "
                "only by the explicit economic terms"
            )
        self.slack_penalty = slack_penalty
        self.vhp = vhp or VanHentenParams()
        self.energy_scope = set(energy_scope)
        self.sync_crop_mult = sync_crop_mult
        if linearization_mode not in {"frozen", "trajectory"}:
            raise ValueError(
                "linearization_mode must be either 'frozen' or 'trajectory'"
            )
        if linearization_iterations is None:
            linearization_iterations = 1 if linearization_mode == "frozen" else 2
        if int(linearization_iterations) != linearization_iterations or (
            linearization_iterations < 1
        ):
            raise ValueError("linearization_iterations must be a positive integer")
        if linearization_mode == "frozen" and linearization_iterations != 1:
            raise ValueError(
                "linearization_iterations must be 1 when linearization_mode='frozen'"
            )
        if linearization_tolerance < 0:
            raise ValueError("linearization_tolerance must be non-negative")
        self.linearization_mode = linearization_mode
        self.linearization_iterations = int(linearization_iterations)
        self.linearization_tolerance = float(linearization_tolerance)
        self.resource_schedule = resource_schedule or ResourceSchedule()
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
        if (
            not np.isfinite(terminal_biomass_value_multiplier)
            or terminal_biomass_value_multiplier <= 0
        ):
            raise ValueError("terminal_biomass_value_multiplier must be positive")
        self.co2_budget_kg_m2 = (
            None if co2_budget_kg_m2 is None else float(co2_budget_kg_m2)
        )
        self.co2_budget_nominal_cap_kg_m2 = (
            None
            if self.co2_budget_kg_m2 is None
            else max(
                0.0,
                self.co2_budget_kg_m2
                - _CO2_BUDGET_NOMINAL_RESERVE_KG_M2,
            )
        )
        self.co2_budget_hard_cap_kg_m2 = (
            None
            if self.co2_budget_kg_m2 is None
            else max(
                0.0,
                self.co2_budget_kg_m2 - _CO2_BUDGET_HARD_GUARD_KG_M2,
            )
        )
        self.co2_budget_window_seconds = float(co2_budget_window_seconds)
        self.terminal_biomass_value_multiplier = float(
            terminal_biomass_value_multiplier
        )
        self.robust_state_uncertainty = np.asarray(
            (
                np.zeros(4)
                if robust_state_uncertainty is None
                else robust_state_uncertainty
            ),
            dtype=float,
        )
        if self.robust_state_uncertainty.shape != (4,) or np.any(
            self.robust_state_uncertainty < 0
        ):
            raise ValueError(
                "robust_state_uncertainty must be a non-negative shape-(4,) vector"
            )
        self._u_prev = np.zeros(3)
        self._action_plan = None
        self._qp_warm_start_actions = None
        self._qp_warm_start_states = None
        self._qp_candidate_actions = None
        self._qp_candidate_states = None
        self._active_linearization_iteration = 0
        self._prev_state_dist = None  # previous (x,d); action comes from env
        self._dhist = []  # disturbance history for the forecaster
        self.last_solver_status = "not_run"
        self.last_solver_name = ""
        self.last_fallback_used = False
        self.last_error = ""
        self.last_linearization_mode = self.linearization_mode
        self.last_linearization_iterations = 0
        self.last_linearization_converged = False
        self.last_plan_change = float("nan")
        self.last_plan_actions = None
        self.last_plan_states = None
        self.last_resource_feasibility = None
        self.solver_events = []
        # An experiment may prescribe one shared state-error box per decision.
        self.prescribed_state_errors = None
        # Wall-clock decomposition of one decision, in seconds.  Measurement
        # only: no branch reads these back, so timing cannot change a plan.
        self.last_context_seconds = 0.0
        self.last_rollout_jacobian_seconds = 0.0
        self.last_qp_seconds = 0.0

    # ------------------------------------------------------------------ #
    def _validate_nominal_state(self, state, label: str) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        if state.shape != (4,) or not np.all(np.isfinite(state)):
            raise ValueError(f"linearizer returned an invalid {label}")
        if (
            np.any(state[[0, 1, 3]] < 0)
            or state[2] < -20.0
            or state[2] > 60.0
        ):
            raise ValueError(f"{label} is physically implausible: {state}")
        return state

    def _validate_linearization(self, A, B, E, c, label: str = ""):
        expected_shapes = ((4, 4), (4, 3), (4, 4), (4,))
        values = tuple(np.asarray(value, dtype=float) for value in (A, B, E, c))
        for name, value, shape in zip(("A", "B", "E", "c"), values, expected_shapes):
            if value.shape != shape:
                suffix = f" at {label}" if label else ""
                raise ValueError(
                    f"linearizer {name} shape {value.shape} != {shape}{suffix}"
                )
            if not np.all(np.isfinite(value)):
                suffix = f" at {label}" if label else ""
                raise ValueError(f"linearizer {name} contains non-finite values{suffix}")
        return values

    def _project_action_plan(self, actions) -> np.ndarray:
        actions = np.asarray(actions, dtype=float).copy()
        if actions.shape != (self.H, 3):
            raise ValueError(
                f"action warm start has shape {actions.shape}; expected {(self.H, 3)}"
            )
        umax = self.limits.as_array_max()
        umin = self.limits.as_array_min()
        du = self.limits.du_max_frac * umax
        previous = self._u_prev.copy()
        for k in range(self.H):
            actions[k] = np.clip(actions[k], umin, umax)
            actions[k] = np.clip(actions[k], previous - du, previous + du)
            previous = actions[k]
        return actions

    def _shifted_action_plan(self) -> np.ndarray:
        if self._action_plan is None or np.shape(self._action_plan) != (self.H, 3):
            shifted = np.tile(self._u_prev, (self.H, 1))
        else:
            shifted = np.vstack([self._action_plan[1:], self._action_plan[-1:]])
        return self._project_action_plan(shifted)

    def _nominal_rollout(self, x0, actions, d_fore) -> np.ndarray:
        actions = np.asarray(actions, dtype=float)
        d_fore = np.asarray(d_fore, dtype=float)
        states = np.empty((self.H + 1, 4), dtype=float)
        states[0] = np.asarray(x0, dtype=float)
        set_step = getattr(self.lin, "set_horizon_step", None)
        for k in range(self.H):
            if set_step is not None:
                set_step(k)
            states[k + 1] = self._validate_nominal_state(
                self.lin.predict(states[k], actions[k], d_fore[k]),
                f"nominal prediction at horizon step {k}",
            )
        return states

    def _trajectory_linearization(self, states, actions, d_fore):
        states = np.asarray(states, dtype=float)
        actions = np.asarray(actions, dtype=float)
        d_fore = np.asarray(d_fore, dtype=float)
        if states.shape != (self.H + 1, 4):
            raise ValueError(
                f"nominal state trajectory has shape {states.shape}; "
                f"expected {(self.H + 1, 4)}"
            )

        if hasattr(self.lin, "linearize_batch"):
            raw = self.lin.linearize_batch(states[:-1], actions, d_fore)
            if not isinstance(raw, (tuple, list)) or len(raw) != 4:
                raise ValueError("linearize_batch must return (A, B, E, c)")
            expected = ((self.H, 4, 4), (self.H, 4, 3), (self.H, 4, 4), (self.H, 4))
            values = tuple(np.asarray(value, dtype=float) for value in raw)
            for name, value, shape in zip(("A", "B", "E", "c"), values, expected):
                if value.shape != shape or not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"linearize_batch returned invalid {name}: "
                        f"shape={value.shape}, expected={shape}"
                    )
            return values

        A_seq, B_seq, E_seq, c_seq = [], [], [], []
        set_step = getattr(self.lin, "set_horizon_step", None)
        for k in range(self.H):
            if set_step is not None:
                set_step(k)
            A, B, E, c = self._validate_linearization(
                *self.lin.linearize(states[k], actions[k], d_fore[k]),
                label=f"horizon step {k}",
            )
            A_seq.append(A)
            B_seq.append(B)
            E_seq.append(E)
            c_seq.append(c)
        return tuple(map(np.stack, (A_seq, B_seq, E_seq, c_seq)))

    def _dynamics_sequences(self, A, B, E, c):
        expected = ((4, 4), (4, 3), (4, 4), (4,))
        sequence_expected = tuple((self.H, *shape) for shape in expected)
        output = []
        for name, value, single_shape, sequence_shape in zip(
            ("A", "B", "E", "c"),
            (A, B, E, c),
            expected,
            sequence_expected,
        ):
            value = np.asarray(value, dtype=float)
            if value.shape == single_shape:
                value = np.repeat(value[None, ...], self.H, axis=0)
            if value.shape != sequence_shape or not np.all(np.isfinite(value)):
                raise ValueError(
                    f"QP {name} has shape {value.shape}; expected "
                    f"{single_shape} or {sequence_shape} with finite values"
                )
            output.append(value)
        return tuple(output)

    def _robust_error_trajectory(self, A_seq) -> np.ndarray:
        A_seq = np.asarray(A_seq, dtype=float)
        if A_seq.shape != (self.H, 4, 4) or not np.all(np.isfinite(A_seq)):
            raise ValueError(
                f"A sequence has shape {A_seq.shape}; expected {(self.H, 4, 4)}"
            )
        errors = np.empty((self.H, 4), dtype=float)
        error = np.zeros(4, dtype=float)
        for k in range(self.H):
            error = np.abs(A_seq[k]) @ error + self.robust_state_uncertainty
            if not np.all(np.isfinite(error)):
                raise ValueError(
                    f"robust state-error propagation became non-finite at step {k}"
                )
            errors[k] = error
        return errors

    def _resource_plan_contract(self, d_fore, env) -> dict[str, object]:
        """Return exact CO2 reachability and rolling-window budget feasibility.

        The interval recursion accounts for the measured previous action, the
        physical rate limit, daylight-only enrichment, and the predeclared
        availability schedule.  The lower envelope gives the least CO2 mass
        that any feasible plan can use, so it is a valid pre-solve budget test.
        """

        d_fore = np.asarray(d_fore, dtype=float)
        if d_fore.shape != (self.H, 4) or not np.all(np.isfinite(d_fore)):
            raise ValueError(
                f"resource feasibility requires disturbance shape {(self.H, 4)}"
            )
        schedule_in_env = getattr(env, "resource_schedule", None)
        if schedule_in_env is not None and schedule_in_env != self.resource_schedule:
            raise ValueError("controller and environment resource schedules differ")
        env_budget = getattr(env, "co2_budget_kg_m2", self.co2_budget_kg_m2)
        if env_budget != self.co2_budget_kg_m2:
            raise ValueError("controller and environment CO2 budgets differ")
        env_window = getattr(
            env, "co2_budget_window_seconds", self.co2_budget_window_seconds
        )
        if not np.isclose(env_window, self.co2_budget_window_seconds):
            raise ValueError("controller and environment CO2 budget windows differ")

        umax = self.limits.as_array_max()
        umin = self.limits.as_array_min()
        du_co2 = float(self.limits.du_max_frac * umax[0])
        lower = np.empty(self.H, dtype=float)
        upper = np.empty(self.H, dtype=float)
        caps = np.empty(self.H, dtype=float)
        price_co2 = np.empty(self.H, dtype=float)
        price_heat = np.empty(self.H, dtype=float)
        previous_lower = float(self._u_prev[0])
        previous_upper = float(self._u_prev[0])
        infeasible_reason = ""
        infeasible_step = None

        for k in range(self.H):
            when = float(env.t) + k * self.dt
            profile = self.resource_schedule.at(when)
            availability_cap = float(
                umax[0] * profile["co2_availability_multiplier"]
            )
            if d_fore[k, 0] < self.cons.radiation_day_threshold:
                night_cap = max(
                    float(umin[0]),
                    float(self._u_prev[0]) - float((k + 1) * du_co2),
                )
                availability_cap = min(availability_cap, night_cap)
            caps[k] = availability_cap
            price_co2[k] = profile["co2_price_multiplier"]
            price_heat[k] = profile["heat_price_multiplier"]
            lower[k] = max(float(umin[0]), previous_lower - du_co2)
            upper[k] = min(availability_cap, previous_upper + du_co2)
            if lower[k] > upper[k] + 1e-12 and not infeasible_reason:
                infeasible_step = k
                infeasible_reason = (
                    "CO2 availability/night cap is unreachable under the actuator "
                    f"rate limit at horizon step {k}"
                )
            previous_lower = lower[k]
            previous_upper = max(lower[k], upper[k])

        if (
            self.co2_budget_kg_m2 is not None
            and lower[-1] > du_co2 + 1e-12
            and not infeasible_reason
        ):
            infeasible_step = self.H - 1
            infeasible_reason = (
                "terminal CO2 action cannot reach the one-step ramp-safe set "
                "within the configured horizon"
            )

        rolling_windows = []
        mass_scale = self.dt * 1e-6
        window_steps = int(round(self.co2_budget_window_seconds / self.dt))
        usage_getter = getattr(env, "co2_used_in_recent_steps", None)
        for k in range(self.H):
            planned_start = max(0, k - window_steps + 1)
            past_count = max(window_steps - 1 - k, 0)
            past_mass = (
                0.0
                if usage_getter is None
                else float(usage_getter(past_count))
            )
            planned_min = float(np.sum(lower[planned_start : k + 1]) * mass_scale)
            planned_max = float(np.sum(upper[planned_start : k + 1]) * mass_scale)
            remaining = (
                float("inf")
                if self.co2_budget_kg_m2 is None
                else self.co2_budget_kg_m2 - past_mass
            )
            required_budget = past_mass + planned_min
            constraint_budget = (
                None
                if self.co2_budget_nominal_cap_kg_m2 is None
                else max(self.co2_budget_nominal_cap_kg_m2, required_budget)
            )
            rolling_feasible = (
                constraint_budget is None
                or constraint_budget <= self.co2_budget_hard_cap_kg_m2
            )
            if not rolling_feasible and not infeasible_reason:
                infeasible_reason = (
                    f"CO2 rolling window ending at horizon step {k} has remaining mass "
                    f"{remaining:.9g} kg/m2 below the rate-forced minimum "
                    f"{planned_min:.9g} kg/m2"
                )
            rolling_windows.append(
                {
                    "horizon_step": k,
                    "planned_start": planned_start,
                    "past_steps": past_count,
                    "past_kg_m2": past_mass,
                    "planned_min_kg_m2": planned_min,
                    "planned_max_kg_m2": planned_max,
                    "remaining_kg_m2": remaining,
                    "constraint_budget_kg_m2": constraint_budget,
                    "feasible": bool(rolling_feasible),
                }
            )

        return {
            "feasible": not infeasible_reason,
            "reason": infeasible_reason,
            "infeasible_step": infeasible_step,
            "co2_lower": lower,
            "co2_upper": upper,
            "co2_caps": caps,
            "co2_price_multipliers": price_co2,
            "heat_price_multipliers": price_heat,
            "co2_budget_kg_m2": self.co2_budget_kg_m2,
            "co2_budget_nominal_cap_kg_m2": self.co2_budget_nominal_cap_kg_m2,
            "co2_budget_hard_cap_kg_m2": self.co2_budget_hard_cap_kg_m2,
            "co2_constraint_kg_to_g_scale": _CO2_CONSTRAINT_KG_TO_G,
            "window_steps": window_steps,
            "rolling_windows": rolling_windows,
        }

    # ------------------------------------------------------------------ #
    def _forecast(self, env) -> np.ndarray:
        d_now = env.disturbance()
        self._dhist.append(d_now)
        win = getattr(self.forecaster, "window", 64)
        if len(self._dhist) < 2:
            hist = np.tile(d_now, (win, 1))
        else:
            hist = np.array(self._dhist[-win:])
            if len(hist) < win:
                hist = np.concatenate([np.tile(hist[0], (win - len(hist), 1)), hist])
        try:
            forecast = self.forecaster.forecast(hist, self.H, env=env)
        except TypeError:
            forecast = self.forecaster.forecast(hist, self.H)
        forecast = np.asarray(forecast, dtype=float)
        if forecast.shape != (self.H, 4):
            raise ValueError(
                f"forecaster returned shape {forecast.shape}; expected {(self.H, 4)}"
            )
        if not np.all(np.isfinite(forecast)):
            raise ValueError("forecaster returned non-finite values")
        if np.any(forecast[:, (0, 1, 3)] < 0):
            raise ValueError("forecaster returned negative radiation/concentration")
        # The current disturbance is measured, not forecast. Never replace it
        # with climatology or a learned estimate.
        forecast[0] = d_now
        return forecast

    # ------------------------------------------------------------------ #
    def act(self, y, env) -> np.ndarray:
        x = env.x.copy()
        d_now = env.disturbance()
        self._u_prev = env.u_prev.copy()
        self.last_solver_status = "not_run"
        self.last_solver_name = ""
        self.last_fallback_used = False
        self.last_error = ""
        self.last_linearization_mode = self.linearization_mode
        self.last_linearization_iterations = 0
        self.last_linearization_converged = False
        self.last_plan_change = float("nan")
        self.last_plan_actions = None
        self.last_plan_states = None
        self.last_resource_feasibility = None
        self.last_context_seconds = 0.0
        self.last_rollout_jacobian_seconds = 0.0
        self.last_qp_seconds = 0.0
        if hasattr(self.lin, "context_encode_seconds"):
            self.lin.context_encode_seconds = 0.0
        _context_started = perf_counter()

        # Online in-context adaptation: feed the *realised* previous transition
        # (x_{t-1}, u_{t-1}, d_{t-1}) -> x_t into the surrogate's context buffer.
        # This lets the ICL surrogate adapt its local transition prediction
        # without re-training.  Context does not identify the physical cause
        # of the residual (duck-typed so the analytic linearizer, which has no
        # buffer, is skipped and no torch import is triggered).
        stage_setter = getattr(self.lin, "set_progress", None)
        if hasattr(self.lin, "update_context") and self._prev_state_dist is not None:
            xp, dp = self._prev_state_dist
            if stage_setter is not None:
                # The completed transition began one sampling interval ago.
                # Decode its residual against that previous latent-zero mean,
                # not against the current stage that will be used for planning.
                previous_time = max(float(env.t) - float(env.dt), 0.0)
                previous_progress = env.regime.progress(previous_time)
                stage_setter(previous_progress)
            self.lin.update_context(xp, env.u_prev, dp, x)
        if stage_setter is not None:
            # Sample-hold this current stage throughout the complete MPC
            # prediction/linearisation call.  This keeps nominal trajectories
            # and their Jacobians on exactly the same deterministic prior.
            current_progress = env.regime.progress(float(env.t))
            stage_setter(current_progress)
            self.last_nominal_prior_progress = float(current_progress)
        self.last_context_seconds = perf_counter() - _context_started

        try:
            d_fore = self._forecast(env)
            if hasattr(self.lin, "set_crop_mult"):
                crop_mult = env._crop_mult() if self.sync_crop_mult else None
                self.lin.set_crop_mult(crop_mult)

            action_reference = self._shifted_action_plan()
            best_u = None
            best_actions = None
            best_states = None

            if self.linearization_mode == "frozen":
                _linearization_started = perf_counter()
                self._validate_nominal_state(
                    self.lin.predict(x, self._u_prev, d_fore[0]),
                    "nominal prediction",
                )
                A, B, E, c = self._validate_linearization(
                    *self.lin.linearize(x, self._u_prev, d_fore[0])
                )
                self.last_rollout_jacobian_seconds += (
                    perf_counter() - _linearization_started
                )
                self._qp_warm_start_actions = action_reference
                self._qp_warm_start_states = None
                self._active_linearization_iteration = 1
                candidate = self._solve_qp(x, A, B, E, c, d_fore, env)
                self.last_linearization_iterations = 1
                if candidate is not None:
                    best_u = candidate
                    best_actions = self._qp_candidate_actions
                    best_states = self._qp_candidate_states
            else:
                for iteration in range(self.linearization_iterations):
                    self._active_linearization_iteration = iteration + 1
                    self.last_linearization_iterations = iteration + 1
                    try:
                        _linearization_started = perf_counter()
                        nominal_states = self._nominal_rollout(
                            x, action_reference, d_fore
                        )
                        A, B, E, c = self._trajectory_linearization(
                            nominal_states, action_reference, d_fore
                        )
                        self.last_rollout_jacobian_seconds += (
                            perf_counter() - _linearization_started
                        )
                        self._qp_warm_start_actions = action_reference
                        self._qp_warm_start_states = nominal_states
                        candidate = self._solve_qp(x, A, B, E, c, d_fore, env)
                    except ResourceConstraintInfeasible:
                        raise
                    except Exception as exc:
                        if best_u is None:
                            raise
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        break
                    if candidate is None:
                        break

                    best_u = candidate
                    best_actions = self._qp_candidate_actions
                    best_states = self._qp_candidate_states
                    if best_actions is None:
                        # A test double or custom solver can still provide a
                        # valid first action without exposing its full plan.
                        break

                    scale = np.maximum(self.limits.as_array_max(), 1e-12)
                    plan_change = float(
                        np.max(np.abs((best_actions - action_reference) / scale))
                    )
                    self.last_plan_change = plan_change
                    action_reference = self._project_action_plan(best_actions)
                    if plan_change <= self.linearization_tolerance:
                        self.last_linearization_converged = True
                        break

            u = best_u
            if u is not None and best_actions is not None:
                self._action_plan = np.asarray(best_actions, dtype=float).copy()
                self.last_plan_actions = self._action_plan.copy()
                if best_states is not None:
                    self.last_plan_states = np.asarray(best_states, dtype=float).copy()
        except ResourceConstraintInfeasible:
            raise
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_solver_status = f"error:{type(exc).__name__}"
            u = None
        # The transformer encodes the frozen context lazily, inside the first
        # rollout of the decision.  Move that cost out of the rollout bucket so
        # the three reported components separate context encoding, rollout and
        # Jacobian evaluation, and QP solution.
        encode_seconds = float(getattr(self.lin, "context_encode_seconds", 0.0))
        if encode_seconds > 0.0:
            self.last_context_seconds += encode_seconds
            self.last_rollout_jacobian_seconds = max(
                self.last_rollout_jacobian_seconds - encode_seconds, 0.0
            )
        if u is None:
            self.last_fallback_used = True
            self._action_plan = None
            u = self._heuristic(y, env)
        self._u_prev = u
        self._prev_state_dist = (x.copy(), d_now.copy())
        return u

    # ------------------------------------------------------------------ #
    def _solve_qp(self, x0, A, B, E, c, d_fore, env):
        _qp_started = perf_counter()
        try:
            return self._solve_qp_timed(x0, A, B, E, c, d_fore, env)
        finally:
            self.last_qp_seconds += perf_counter() - _qp_started

    def _solve_qp_timed(self, x0, A, B, E, c, d_fore, env):
        self._qp_candidate_actions = None
        self._qp_candidate_states = None
        A_seq, B_seq, E_seq, c_seq = self._dynamics_sequences(A, B, E, c)
        if self.prescribed_state_errors is None:
            state_error_seq = self._robust_error_trajectory(A_seq)
        else:
            state_error_seq = np.asarray(self.prescribed_state_errors(env.k), dtype=float)
            if (state_error_seq.shape != (self.H, 4)
                    or not np.isfinite(state_error_seq).all() or np.any(state_error_seq < 0)):
                raise ValueError("invalid prescribed state-error schedule")
        resource = self._resource_plan_contract(d_fore, env)
        self.last_resource_feasibility = resource
        if not resource["feasible"]:
            self.last_solver_name = "GUROBI_DIRECT"
            self.last_solver_status = "resource_infeasible"
            self.last_error = str(resource["reason"])
            self.solver_events.append(
                {
                    "solver": "GUROBI_DIRECT",
                    "status": "resource_infeasible",
                    "error": self.last_error,
                    "resource_windows": resource["rolling_windows"],
                }
            )
            raise ResourceConstraintInfeasible(self.last_error)
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except Exception as exc:
            self.last_solver_name = "GUROBI_DIRECT"
            self.last_solver_status = "gurobipy_unavailable"
            self.solver_events.append(
                {
                    "solver": "GUROBI_DIRECT",
                    "status": "gurobipy_unavailable",
                    "error": str(exc),
                }
            )
            return None

        H, dt = self.H, self.dt
        umax = self.limits.as_array_max()
        umin = self.limits.as_array_min()
        du = self.limits.du_max_frac * umax

        status_names = {
            GRB.OPTIMAL: "optimal",
            GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "inf_or_unbd",
            GRB.UNBOUNDED: "unbounded",
            GRB.CUTOFF: "cutoff",
            GRB.ITERATION_LIMIT: "iteration_limit",
            GRB.NODE_LIMIT: "node_limit",
            GRB.TIME_LIMIT: "time_limit",
            GRB.SOLUTION_LIMIT: "solution_limit",
            GRB.INTERRUPTED: "interrupted",
            GRB.NUMERIC: "numeric",
            GRB.SUBOPTIMAL: "suboptimal",
            GRB.INPROGRESS: "in_progress",
            GRB.USER_OBJ_LIMIT: "user_obj_limit",
            GRB.WORK_LIMIT: "work_limit",
            GRB.MEM_LIMIT: "mem_limit",
        }

        try:
            model = gp.Model("in_context_mpc_qp")
            model.Params.OutputFlag = 0
            # Formal paper benchmarks run independent seed-regime partitions
            # in parallel.  One solver thread per QP avoids nested
            # oversubscription and makes the partition runtime reproducible.
            model.Params.Threads = 1
            if self.co2_budget_kg_m2 is not None:
                model.Params.FeasibilityTol = _GUROBI_FEASIBILITY_TOL

            X = {}
            for k in range(H + 1):
                for i in range(4):
                    lb = 0.0 if i in (0, 1, 3) else -GRB.INFINITY
                    X[k, i] = model.addVar(lb=lb, name=f"X[{k},{i}]")

            U = {}
            for k in range(H):
                for j in range(3):
                    U[k, j] = model.addVar(
                        lb=float(umin[j]), ub=float(umax[j]), name=f"U[{k},{j}]"
                    )

            S = {}
            for k in range(H):
                for j in range(3):
                    S[k, j] = model.addVar(lb=0.0, name=f"S[{k},{j}]")

            for i in range(4):
                model.addConstr(X[0, i] == float(x0[i]), name=f"x0[{i}]")

            warm_actions = np.asarray(self._qp_warm_start_actions, dtype=float)
            if warm_actions.shape == (H, 3):
                for k in range(H):
                    for j in range(3):
                        U[k, j].Start = float(warm_actions[k, j])
            warm_states = np.asarray(self._qp_warm_start_states, dtype=float)
            if warm_states.shape == (H + 1, 4):
                for k in range(H + 1):
                    for i in range(4):
                        X[k, i].Start = float(warm_states[k, i])

            co2_caps = np.asarray(resource["co2_caps"], dtype=float)
            co2_price_multipliers = np.asarray(
                resource["co2_price_multipliers"], dtype=float
            )
            heat_price_multipliers = np.asarray(
                resource["heat_price_multipliers"], dtype=float
            )
            for k in range(H):
                model.addConstr(
                    U[k, 0] <= float(co2_caps[k]),
                    name=f"co2_schedule_cap[{k}]",
                )
            if self.co2_budget_kg_m2 is not None:
                for window in resource["rolling_windows"]:
                    end = int(window["horizon_step"])
                    start = int(window["planned_start"])
                    planned = gp.quicksum(
                        float(dt * 1e-3) * U[k, 0]
                        for k in range(start, end + 1)
                    )
                    model.addConstr(
                        float(
                            window["past_kg_m2"] * _CO2_CONSTRAINT_KG_TO_G
                        )
                        + planned
                        <= float(
                            window["constraint_budget_kg_m2"]
                            * _CO2_CONSTRAINT_KG_TO_G
                        ),
                        name=f"co2_budget_rolling[{end}]",
                    )
                model.addConstr(
                    U[H - 1, 0] <= float(du[0]),
                    name="co2_terminal_ramp_safe",
                )

            profit = gp.LinExpr(0.0)
            slack_quad = gp.QuadExpr()
            slack_scales = np.array([1.0, 5.0, 100.0])

            for k in range(H):
                A_k, B_k, E_k, c_k = (
                    A_seq[k],
                    B_seq[k],
                    E_seq[k],
                    c_seq[k],
                )
                state_error = state_error_seq[k]

                for i in range(4):
                    dyn = gp.LinExpr(float(c_k[i] + np.dot(E_k[i], d_fore[k])))
                    for j in range(4):
                        dyn += float(A_k[i, j]) * X[k, j]
                    for j in range(3):
                        dyn += float(B_k[i, j]) * U[k, j]
                    model.addConstr(X[k + 1, i] == dyn, name=f"dyn[{k},{i}]")

                # The nominal state must remain physically non-negative under
                # every additive disturbance in the propagated uncertainty box.
                for i in (0, 1, 3):
                    model.addConstr(
                        X[k + 1, i] >= float(state_error[i]),
                        name=f"robust_nonneg[{k},{i}]",
                    )

                for j in range(3):
                    if k == 0:
                        delta = U[k, j] - float(self._u_prev[j])
                    else:
                        delta = U[k, j] - U[k - 1, j]
                    model.addConstr(delta <= float(du[j]), name=f"du_pos[{k},{j}]")
                    model.addConstr(delta >= -float(du[j]), name=f"du_neg[{k},{j}]")

                I_k = d_fore[k, 0]
                day = I_k >= self.cons.radiation_day_threshold

                T_min = self.cons.T_min_day if day else self.cons.T_min_night
                T_max = self.cons.T_max_day if day else self.cons.T_max_night
                T_ref = 0.5 * (T_min + T_max)
                eps_T = 1e-2
                h0 = saturation_vapour_conc(T_ref, self.vhp)
                dh_dT = (
                    saturation_vapour_conc(T_ref + eps_T, self.vhp)
                    - saturation_vapour_conc(T_ref - eps_T, self.vhp)
                ) / (2 * eps_T)
                h_sat_aff = h0 + dh_dT * (X[k + 1, 2] - T_ref)
                h_slack = (h0 / 100.0) * S[k, 1]

                c0 = ppm_to_kg(self.cons.CO2_max, T_ref)
                dc_dT = (
                    ppm_to_kg(self.cons.CO2_max, T_ref + eps_T)
                    - ppm_to_kg(self.cons.CO2_max, T_ref - eps_T)
                ) / (2 * eps_T)
                c_max_aff = c0 + dc_dT * (X[k + 1, 2] - T_ref)
                c_min0 = ppm_to_kg(self.cons.CO2_min, T_ref)
                dc_min_dT = (
                    ppm_to_kg(self.cons.CO2_min, T_ref + eps_T)
                    - ppm_to_kg(self.cons.CO2_min, T_ref - eps_T)
                ) / (2 * eps_T)
                c_min_aff = c_min0 + dc_min_dT * (X[k + 1, 2] - T_ref)
                c_slack = ppm_to_kg(1.0, T_ref) * S[k, 2]
                T_margin = state_error[2]
                h_lower_margin = (
                    state_error[3] + (self.cons.RH_min / 100.0) * abs(dh_dT) * T_margin
                )
                h_upper_margin = (
                    state_error[3] + (self.cons.RH_max / 100.0) * abs(dh_dT) * T_margin
                )
                c_lower_margin = state_error[1] + abs(dc_min_dT) * T_margin
                c_upper_margin = state_error[1] + abs(dc_dT) * T_margin

                model.addConstr(
                    X[k + 1, 2] >= float(T_min + T_margin) - S[k, 0],
                    name=f"T_min[{k}]",
                )
                model.addConstr(
                    X[k + 1, 2] <= float(T_max - T_margin) + S[k, 0],
                    name=f"T_max[{k}]",
                )
                model.addConstr(
                    X[k + 1, 3]
                    >= (self.cons.RH_min / 100.0) * h_sat_aff
                    + float(h_lower_margin)
                    - h_slack,
                    name=f"RH_min[{k}]",
                )
                model.addConstr(
                    X[k + 1, 3]
                    <= (self.cons.RH_max / 100.0) * h_sat_aff
                    - float(h_upper_margin)
                    + h_slack,
                    name=f"RH_max[{k}]",
                )
                model.addConstr(
                    X[k + 1, 1] >= c_min_aff + float(c_lower_margin) - c_slack,
                    name=f"CO2_min[{k}]",
                )
                model.addConstr(
                    X[k + 1, 1] <= c_max_aff - float(c_upper_margin) + c_slack,
                    name=f"CO2_max[{k}]",
                )

                if "grid_cost" in self.energy_scope:
                    profit -= (
                        float(
                            self.econ.cost_heat
                            * heat_price_multipliers[k]
                            * dt
                        )
                        * U[k, 2]
                    )
                if "co2_cost" in self.energy_scope:
                    profit -= (
                        float(
                            self.econ.cost_co2
                            * co2_price_multipliers[k]
                            * dt
                            * 1e-6
                        )
                        * U[k, 0]
                    )

                for j in range(3):
                    slack_quad += (
                        (1.0 / float(slack_scales[j] ** 2)) * S[k, j] * S[k, j]
                    )

            if "crop_revenue" in self.energy_scope:
                # The former stepwise biomass-increment sum telescoped to this
                # exact terminal term.  Keeping it explicit prevents accidental
                # double counting when the planning horizon is lengthened.
                profit += float(
                    self.terminal_biomass_value_multiplier
                    * self.econ.price_per_kg
                ) * (X[H, 0] - X[0, 0])

            model.setObjective(
                profit - self.slack_penalty * slack_quad,
                GRB.MAXIMIZE,
            )
            model.optimize()
        except Exception as exc:
            self.last_solver_name = "GUROBI_DIRECT"
            self.last_solver_status = "exception"
            self.solver_events.append(
                {"solver": "GUROBI_DIRECT", "status": "exception", "error": str(exc)}
            )
            return None

        status = status_names.get(model.Status, f"status_{model.Status}")
        violation = float("nan")
        try:
            violation = float(model.getAttr(GRB.Attr.ConstrVio))
        except Exception:
            pass
        event = {
            "solver": "GUROBI_DIRECT",
            "status": status,
            "max_constraint_violation": violation,
            "linearization_mode": self.linearization_mode,
            "linearization_iteration": self._active_linearization_iteration,
            "co2_budget_active": self.co2_budget_kg_m2 is not None,
            "co2_budget_kg_m2": self.co2_budget_kg_m2,
            "co2_budget_nominal_cap_kg_m2": self.co2_budget_nominal_cap_kg_m2,
            "co2_budget_hard_cap_kg_m2": self.co2_budget_hard_cap_kg_m2,
            "co2_constraint_kg_to_g_scale": _CO2_CONSTRAINT_KG_TO_G,
            "gurobi_feasibility_tolerance": float(model.Params.FeasibilityTol),
            "resource_windows": resource["rolling_windows"],
        }
        if model.SolCount:
            event["objective_value"] = float(model.ObjVal)
        self.solver_events.append(event)
        self.last_solver_name = "GUROBI_DIRECT"
        self.last_solver_status = status

        if model.Status != GRB.OPTIMAL or not model.SolCount:
            return None

        action_plan = np.array(
            [[U[k, j].X for j in range(3)] for k in range(H)], dtype=float
        )
        state_plan = np.array(
            [[X[k, i].X for i in range(4)] for k in range(H + 1)], dtype=float
        )
        if not np.all(np.isfinite(action_plan)) or not np.all(np.isfinite(state_plan)):
            self.last_solver_status = "nonfinite_solution"
            return None

        first = action_plan[0].copy()
        if not np.all(np.isfinite(first)):
            self.last_solver_status = "nonfinite_solution"
            return None
        first = np.clip(first, umin, umax)
        first = np.clip(first, self._u_prev - du, self._u_prev + du)
        action_plan[0] = first
        self._qp_candidate_actions = action_plan
        self._qp_candidate_states = state_plan
        return first

    # ------------------------------------------------------------------ #
    def _heuristic(self, y, env):
        """Thermostat-style safe fallback used only if the QP fails."""
        _, co2, T, rh = y
        radiation = env.disturbance()[0]
        day = radiation >= self.cons.radiation_day_threshold
        T_min = self.cons.T_min_day if day else self.cons.T_min_night
        T_max = self.cons.T_max_day if day else self.cons.T_max_night
        u_heat = self.limits.u_heat_max if T < T_min else 0.0
        u_vent = self.limits.u_vent_max if (rh > self.cons.RH_max or T > T_max) else 0.5
        u_co2 = self.limits.u_co2_max if (day and co2 < self.cons.CO2_max) else 0.0
        target = np.array([u_co2, u_vent, u_heat])
        umax = self.limits.as_array_max()
        du = self.limits.du_max_frac * umax
        schedule = self.resource_schedule.at(float(env.t))
        co2_cap = float(
            umax[0] * schedule["co2_availability_multiplier"]
        )
        if not day:
            co2_cap = min(co2_cap, max(0.0, float(env.u_prev[0] - du[0])))
        if self.co2_budget_kg_m2 is not None:
            window_steps = int(round(self.co2_budget_window_seconds / self.dt))
            used = float(
                getattr(env, "co2_used_in_recent_steps")(window_steps - 1)
            )
            remaining_rate = max(
                0.0,
                (self.co2_budget_kg_m2 - used) / (self.dt * 1e-6),
            )
            co2_cap = min(co2_cap, remaining_rate)
        target[0] = min(target[0], co2_cap)
        clipped = np.clip(np.clip(target, 0.0, umax), env.u_prev - du, env.u_prev + du)
        # If a hard resource cap is unreachable because the previous actuator
        # position cannot ramp down fast enough, choose the physical minimum;
        # the resource-infeasible status remains visible and gates the run.
        clipped[0] = max(0.0, float(clipped[0]))
        return clipped
