"""Contract tests for the traditional two-position (on/off) controller."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from algorithm.baselines import (
    OnOffController,
    OnOffTuning,
    _Relay,
    _validate_on_off_tuning,
    on_off_tuning_is_feasible,
)
from common.config import (
    ON_OFF_TUNING_FIELDS,
    ExperimentConfig,
    on_off_tuning_from_config,
    validate_config,
)
from common.params import ActuatorLimits, ClimateConstraints


class _FakeEnv:
    """Minimal environment stub exposing only the disturbance the relay reads."""

    def __init__(self, radiation: float):
        self._radiation = radiation

    def disturbance(self):
        return np.array([self._radiation, 7.0e-4, 5.0, 5.0e-3])


def _controller(tuning: OnOffTuning | None = None) -> OnOffController:
    return OnOffController(ClimateConstraints(), ActuatorLimits(), tuning or OnOffTuning())


# --------------------------------------------------------------------------- #
#  Relay element
# --------------------------------------------------------------------------- #
def test_relay_latches_between_the_switch_points():
    relay = _Relay(min_dwell_steps=1)
    assert relay.update(10.0, 12.0, 14.0) is True  # below on-threshold
    assert relay.update(13.0, 12.0, 14.0) is True  # inside the band: latched on
    assert relay.update(15.0, 12.0, 14.0) is False  # above off-threshold
    assert relay.update(13.0, 12.0, 14.0) is False  # inside the band: latched off


def test_relay_holds_a_state_for_exactly_the_minimum_dwell():
    relay = _Relay(min_dwell_steps=3)
    assert relay.update(10.0, 12.0, 14.0) is True
    # Demand flips immediately, but the relay must hold for three steps.
    assert relay.update(20.0, 12.0, 14.0) is True
    assert relay.update(20.0, 12.0, 14.0) is True
    assert relay.update(20.0, 12.0, 14.0) is False
    assert relay.switches == 2


def test_relay_rejects_inverted_thresholds_and_bad_dwell():
    with pytest.raises(ValueError):
        _Relay(min_dwell_steps=0)
    with pytest.raises(TypeError):
        _Relay(min_dwell_steps=True)
    relay = _Relay()
    with pytest.raises(ValueError):
        relay.update(1.0, 14.0, 12.0)
    with pytest.raises(ValueError):
        relay.update(float("nan"), 12.0, 14.0)


# --------------------------------------------------------------------------- #
#  Commanded actions
# --------------------------------------------------------------------------- #
def test_commands_are_binary_at_the_actuator_limits():
    limits = ActuatorLimits()
    controller = _controller()
    for measurement, radiation in (
        ((0.05, 500.0, 12.0, 60.0), 300.0),
        ((0.05, 500.0, 25.0, 60.0), 300.0),
        ((0.05, 500.0, 12.0, 95.0), 300.0),
        ((0.05, 400.0, 8.0, 60.0), 0.0),
    ):
        u = controller.act(np.array(measurement), _FakeEnv(radiation))
        assert u[0] in (0.0, limits.u_co2_max)
        assert u[1] in (0.0, limits.u_vent_max)
        assert u[2] in (0.0, limits.u_heat_max)


def test_cold_day_heats_and_enriches_without_ventilating():
    u = _controller().act(np.array([0.05, 500.0, 12.0, 60.0]), _FakeEnv(300.0))
    assert u[2] == ActuatorLimits().u_heat_max
    assert u[1] == 0.0
    assert u[0] == ActuatorLimits().u_co2_max


def test_hot_day_ventilates_and_the_interlock_stops_enrichment():
    u = _controller().act(np.array([0.05, 500.0, 25.0, 60.0]), _FakeEnv(300.0))
    assert u[1] == ActuatorLimits().u_vent_max
    assert u[2] == 0.0
    assert u[0] == 0.0


def test_interlock_can_be_disabled():
    tuning = OnOffTuning(co2_inhibit_when_venting=False)
    u = _controller(tuning).act(np.array([0.05, 500.0, 25.0, 60.0]), _FakeEnv(300.0))
    assert u[1] == ActuatorLimits().u_vent_max
    assert u[0] == ActuatorLimits().u_co2_max


def test_dehumidification_may_run_together_with_heating():
    """Holding temperature while venting moisture out is standard practice."""
    u = _controller().act(np.array([0.05, 500.0, 12.0, 95.0]), _FakeEnv(300.0))
    assert u[1] == ActuatorLimits().u_vent_max
    assert u[2] == ActuatorLimits().u_heat_max


def test_enrichment_never_runs_at_night():
    u = _controller().act(np.array([0.05, 400.0, 8.0, 60.0]), _FakeEnv(0.0))
    assert u[0] == 0.0


def test_minimum_ventilation_is_the_idle_level_not_a_relay_state():
    tuning = OnOffTuning(vent_min_frac=0.04)
    u = _controller(tuning).act(np.array([0.05, 500.0, 12.0, 60.0]), _FakeEnv(300.0))
    assert u[1] == pytest.approx(0.04 * ActuatorLimits().u_vent_max)


def test_night_band_lowers_the_temperature_switch_points():
    controller = _controller()
    day = controller.setpoints(day=True)
    night = controller.setpoints(day=False)
    cons = ClimateConstraints()
    offset = cons.T_min_day - cons.T_min_night
    assert day["heat_on_below"] - night["heat_on_below"] == pytest.approx(offset)
    assert day["vent_on_above"] - night["vent_on_above"] == pytest.approx(
        cons.T_max_day - cons.T_max_night
    )


# --------------------------------------------------------------------------- #
#  Well-posedness of a commissioning
# --------------------------------------------------------------------------- #
def test_a_tuning_without_a_dead_zone_is_rejected():
    cons = ClimateConstraints()
    crowded = OnOffTuning(
        heat_setpoint_margin_c=2.0, vent_setpoint_margin_c=2.0, deadband_t_c=2.0
    )
    assert not on_off_tuning_is_feasible(crowded, cons)
    with pytest.raises(ValueError, match="dead zone"):
        OnOffController(cons, ActuatorLimits(), crowded)


def test_the_dead_zone_rule_is_checked_in_both_climate_bands():
    """A tuning feasible by day must not slip through on a narrower night band."""
    cons = ClimateConstraints(T_min_night=10.0, T_max_night=11.5)
    tuning = OnOffTuning(
        heat_setpoint_margin_c=0.5, vent_setpoint_margin_c=0.5, deadband_t_c=1.0
    )
    assert on_off_tuning_is_feasible(tuning, ClimateConstraints())
    with pytest.raises(ValueError, match="night"):
        _validate_on_off_tuning(tuning, cons)


@pytest.mark.parametrize(
    "field, value",
    [
        ("heat_setpoint_margin_c", -0.1),
        ("deadband_t_c", float("nan")),
        ("vent_min_frac", 1.5),
        ("min_dwell_steps", 0),
        ("co2_inhibit_when_venting", "yes"),
    ],
)
def test_malformed_tuning_fields_are_rejected(field, value):
    tuning = OnOffTuning(**{field: value})
    with pytest.raises((TypeError, ValueError)):
        _validate_on_off_tuning(tuning, ClimateConstraints())


# --------------------------------------------------------------------------- #
#  Configuration surface
# --------------------------------------------------------------------------- #
def test_config_round_trips_onto_the_tuning_dataclass():
    cfg = ExperimentConfig()
    cfg.controller.kind = "on_off"
    cfg.controller.on_off_deadband_t_c = 1.5
    cfg.controller.on_off_vent_min_frac = 0.02
    cfg.controller.on_off_min_dwell_steps = 4
    cfg.controller.on_off_co2_inhibit_when_venting = False
    validate_config(cfg)
    tuning = on_off_tuning_from_config(cfg.controller)
    assert tuning.deadband_t_c == 1.5
    assert tuning.vent_min_frac == 0.02
    assert tuning.min_dwell_steps == 4
    assert tuning.co2_inhibit_when_venting is False
    assert set(ON_OFF_TUNING_FIELDS) == set(tuning.as_dict())


def test_config_validation_rejects_an_infeasible_active_relay():
    cfg = ExperimentConfig()
    cfg.controller.kind = "on_off"
    cfg.controller.on_off_heat_setpoint_margin_c = 2.0
    cfg.controller.on_off_vent_setpoint_margin_c = 2.0
    cfg.controller.on_off_deadband_t_c = 2.0
    with pytest.raises(ValueError, match="dead zone"):
        validate_config(cfg)


def test_inactive_relay_settings_are_still_checked_for_well_formedness():
    cfg = ExperimentConfig()
    cfg.controller.kind = "thermostat"
    cfg.controller.on_off_vent_min_frac = -1.0
    with pytest.raises(ValueError, match="on_off_\\* settings are malformed"):
        validate_config(cfg)


def test_default_relay_settings_do_not_disturb_existing_controllers():
    """Adding the relay fields must not change any other controller's contract."""
    cfg = ExperimentConfig()
    for kind in ("thermostat", "pid", "det_mpc"):
        candidate = copy.deepcopy(cfg)
        candidate.controller.kind = kind
        if kind == "det_mpc":
            candidate.controller.forecaster = "persistence"
        validate_config(candidate)
    tuning = on_off_tuning_from_config(ExperimentConfig().controller)
    assert tuning == OnOffTuning()


# --------------------------------------------------------------------------- #
#  Closed loop
# --------------------------------------------------------------------------- #
def test_closed_loop_episode_reports_relay_switch_counts():
    from modeling import GreenhouseEnv

    env = GreenhouseEnv(dt=900.0, horizon_days=1.0, season="winter", seed=7)
    controller = OnOffController(env.cons, env.limits, OnOffTuning())
    ys, us, infos = env.rollout(controller)
    assert len(ys) == len(us) == len(infos) == env.n_steps
    counts = controller.relay_switch_counts
    assert set(counts) == {"heat", "vent_thermal", "vent_humidity", "co2"}
    assert all(isinstance(value, int) and value >= 0 for value in counts.values())
    # The plant-side rate limit is shared with every other controller, so the
    # delivered ventilation may sit strictly between the two relay states even
    # though the command never does.
    assert np.all(us >= 0.0)
    assert np.all(us <= env.limits.as_array_max() + 1e-12)


def test_longer_dwell_reduces_commanded_switching():
    from modeling import GreenhouseEnv

    counts = {}
    for dwell in (1, 8):
        env = GreenhouseEnv(dt=900.0, horizon_days=3.0, season="winter", seed=11)
        controller = OnOffController(
            env.cons, env.limits, OnOffTuning(min_dwell_steps=dwell)
        )
        env.rollout(controller)
        counts[dwell] = sum(controller.relay_switch_counts.values())
    assert counts[8] < counts[1]
