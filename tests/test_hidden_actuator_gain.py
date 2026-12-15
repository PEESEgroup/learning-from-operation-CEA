from __future__ import annotations

import numpy as np
import pytest

from common.config import ExperimentConfig, validate_config
from experiments.runner import build_controller
from modeling.actuator_gain import EffectiveActionModel
from modeling.greenhouse_env import GreenhouseEnv
from modeling.van_henten import VanHentenModel


def test_unity_effective_action_model_preserves_the_base_transition_exactly() -> None:
    x = np.array([0.08, 1.2e-3, 18.0, 0.010], dtype=float)
    u = np.array([0.8, 2.5, 80.0], dtype=float)
    d = np.array([350.0, 7.4e-4, 8.0, 0.006], dtype=float)
    base = VanHentenModel()
    wrapped = EffectiveActionModel(base)

    assert np.array_equal(wrapped.effective_action(u), u)
    assert np.array_equal(
        wrapped.step(x, u, d, dt=900.0),
        base.step(x, u, d, dt=900.0),
    )


def test_environment_scales_only_true_response_not_command_accounting() -> None:
    true_gain = np.array([0.7, 1.0, 0.8])
    env = GreenhouseEnv(
        horizon_days=0.02,
        seed=0,
        biological_evolution=False,
        actuator_gain=true_gain,
    )
    command = np.array([1.2, 0.0, 150.0])
    x_before = env.x.copy()
    d = env.disturbance().copy()

    _, _, _, info = env.step(command)

    max_first_step = env.limits.du_max_frac * env.limits.as_array_max()
    expected_command = np.minimum(command, max_first_step)
    expected_effective_action = true_gain * expected_command
    expected_state = VanHentenModel().step(
        x_before,
        expected_effective_action,
        d,
        dt=env.dt,
        crop_mult=None,
    )

    assert np.allclose(info.u_applied, expected_command)
    assert np.allclose(info.x, expected_state, rtol=0.0, atol=0.0)
    assert np.allclose(env.u_prev, expected_command)
    assert np.isclose(info.co2_kg, expected_command[0] * env.dt * 1e-6)
    assert np.isclose(info.heating_kwh, expected_command[2] * env.dt / 3.6e6)
    assert np.isclose(env.co2_mass_history[-1], info.co2_kg)
    assert info.true_co2_actuator_gain == pytest.approx(0.7)
    assert info.true_heat_actuator_gain == pytest.approx(0.8)


def _mpc_config(kind: str) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.controller.kind = kind
    cfg.controller.forecaster = "persistence"
    cfg.controller.horizon = 2
    cfg.controller.robust_tightening = kind == "robust_mpc"
    cfg.model.true_co2_actuator_gain = 0.72
    cfg.model.true_heat_actuator_gain = 1.24
    cfg.model.nominal_co2_actuator_gain = 1.0
    cfg.model.nominal_heat_actuator_gain = 1.0
    return cfg


def test_oracle_gets_true_gain_while_robust_gets_nominal_mean_only() -> None:
    true_gain = np.array([0.72, 1.0, 1.24])
    env = GreenhouseEnv(horizon_days=0.02, actuator_gain=true_gain)

    robust = build_controller(_mpc_config("robust_mpc"), env)
    oracle = build_controller(_mpc_config("oracle_mpc"), env)

    assert np.array_equal(robust.lin.model.actuator_gain, np.ones(3))
    assert np.array_equal(oracle.lin.model.actuator_gain, true_gain)
    assert robust.backend_metadata["controller_gain_information_access"] == (
        "nominal_mean_only"
    )
    assert robust.backend_metadata["controller_assumed_actuator_gain"] == [
        1.0,
        1.0,
        1.0,
    ]
    assert oracle.backend_metadata["controller_gain_information_access"] == (
        "privileged_true_episode_gain"
    )
    assert oracle.backend_metadata["controller_assumed_actuator_gain"] == (
        true_gain.tolist()
    )
    assert "true_actuator_gain" not in robust.backend_metadata


@pytest.mark.parametrize(
    "field",
    [
        "true_co2_actuator_gain",
        "true_heat_actuator_gain",
        "nominal_co2_actuator_gain",
        "nominal_heat_actuator_gain",
    ],
)
@pytest.mark.parametrize("invalid", [0.0, -0.1, float("nan"), True])
def test_actuator_gain_config_requires_positive_finite_numbers(
    field: str, invalid
) -> None:
    cfg = ExperimentConfig()
    setattr(cfg.model, field, invalid)

    with pytest.raises(ValueError, match=field):
        validate_config(cfg)
