import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from algorithm.data_generation import sample_task
from algorithm.forecasting import PerfectForecaster
from algorithm.in_context_mpc import InContextMPC
from algorithm.linearizer import AnalyticLinearizer
from common.config import load_config, validate_config
from common.params import (
    ActuatorLimits,
    ClimateConstraints,
    EconomicParams,
    VanHentenParams,
)
from experiments.metrics import episode_metrics
from experiments.registry import experiment_id, paths
from experiments import registry as registry
from experiments.runner import (
    _append_biological_calibration_mismatches,
    _nominal_prior_for_config,
    build_controller,
)
from modeling import GreenhouseEnv, RegimeBank
from modeling.crop_evolution import BiologicalRegime
from modeling.biological_calibration import CalibratedBiologicalPrior
from modeling.energy import EnergyEconomics
from modeling.van_henten import VanHentenModel, saturation_vapour_conc
from modeling.weather import SyntheticWeather


def test_physical_rh_does_not_include_transpiration_calibration():
    model = VanHentenModel()
    temperature = 5.1
    physical_sat = saturation_vapour_conc(temperature, model.p)
    calibrated_sat = saturation_vapour_conc(
        temperature, model.p, calibrated_for_transpiration=True
    )
    assert np.isclose(calibrated_sat, model.p.c_v0 * physical_sat)
    output = model.output(np.array([0.1, 8e-4, temperature, 0.771 * physical_sat]))
    assert np.isclose(output[3], 77.1)


def test_training_task_is_chronological():
    rng = np.random.default_rng(4)
    weather = SyntheticWeather(seed=4)
    xi, eta, progress = sample_task(
        BiologicalRegime(), 12, 900.0, rng, weather, return_progress=True
    )
    assert np.allclose(xi[1:, :4], eta[:-1])
    assert np.all(np.diff(progress) > 0)


def test_transformer_supports_true_zero_context():
    torch = pytest.importorskip("torch")
    from algorithm.incontext_transformer import ICTConfig, InContextTransformer

    model = InContextTransformer(
        ICTConfig(dim_x=11, dim_y=4, d_model=16, n_layers=1, n_heads=1, max_pairs=4)
    )
    yq, ctx = model(torch.empty(2, 0, 11), torch.empty(2, 0, 4), torch.randn(2, 11))
    assert yq.shape == (2, 4)
    assert ctx.shape == (2, 0, 4)


def test_lstm_forecaster_checkpoint_round_trip(tmp_path):
    pytest.importorskip("torch")
    from algorithm.lstm_forecaster import train_lstm_forecaster, load_lstm_forecaster

    t = np.arange(48, dtype=float)
    values = np.column_stack(
        [
            np.maximum(np.sin(t / 5), 0),
            7e-4 + 1e-6 * t,
            10 + np.sin(t / 8),
            0.006 + 1e-5 * t,
        ]
    )
    path = tmp_path / "weather.pt"
    train_lstm_forecaster(
        values,
        dt=900,
        window=4,
        hidden=4,
        layers=1,
        epochs=1,
        batch_size=8,
        out=path,
        device="cpu",
        data_metadata={"weather_source": "synthetic"},
    )
    model, metadata = load_lstm_forecaster(path)
    forecast = model.forecast(values[-4:], 3)
    assert forecast.shape == (3, 4)
    assert np.allclose(forecast[0], values[-1])
    assert metadata["dt_seconds"] == 900


def test_analytic_baseline_does_not_receive_hidden_biology():
    env = GreenhouseEnv(horizon_days=0.01, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("eval", 0))
    lin = AnalyticLinearizer(model=env.model)
    mpc = InContextMPC(lin, PerfectForecaster(), horizon=1, sync_crop_mult=False)
    mpc._solve_qp = lambda *args, **kwargs: np.zeros(3)
    mpc.act(env.model.output(env.x), env)
    assert lin.crop_mult is None

    oracle = InContextMPC(lin, PerfectForecaster(), horizon=1, sync_crop_mult=True)
    oracle._solve_qp = lambda *args, **kwargs: np.zeros(3)
    oracle.act(env.model.output(env.x), env)
    assert lin.crop_mult == env._crop_mult()


def test_controller_uses_the_environment_contract_objects():
    params = VanHentenParams(c_v0=0.81)
    economics = EconomicParams(cost_heat=9e-9)
    constraints = ClimateConstraints(RH_max=82.0)
    limits = ActuatorLimits(u_heat_max=123.0)
    env = GreenhouseEnv(
        horizon_days=0.01,
        params=params,
        econ=economics,
        constraints=constraints,
        limits=limits,
    )
    cfg = load_config("configs/det_mpc.yaml")
    controller = build_controller(cfg, env)
    assert controller.vhp is env.model.p
    assert controller.econ is env.econ.p
    assert controller.cons is env.cons
    assert controller.limits is env.limits


def test_missing_icl_checkpoint_fails_fast(tmp_path):
    cfg = load_config("configs/experiment_default.yaml")
    cfg.controller.surrogate_checkpoint = str(tmp_path / "missing.pt")
    env = GreenhouseEnv(horizon_days=0.01)
    with pytest.raises(FileNotFoundError, match="requires a trained surrogate"):
        build_controller(cfg, env)


def test_checkpoint_training_contract_is_validated(tmp_path):
    pytest.importorskip("torch")
    from algorithm.train_icl import train

    train(
        steps=0,
        n_ctx=2,
        batch=1,
        d_model=8,
        n_layers=1,
        n_heads=1,
        d_ff=16,
        n_tasks=1,
        n_pairs=4,
        dt=900.0,
        target_representation="physics_residual_v1",
        training_policies=("exploration",),
        training_policy_weights=(1.0,),
        training_weather_seeds=(100,),
        rollout_steps=1,
        rollout_loss_weight=0.0,
        action_sensitivity_loss_weight=0.0,
        action_probe_fraction=0.25,
        validation_fraction=0.5,
        early_stopping_patience=1,
        validation_batches=1,
        mpc_data_horizon=1,
        out=tmp_path,
        device="cpu",
    )
    cfg = load_config("configs/experiment_default.yaml")
    cfg.model.biological_calibration_path = ""
    cfg.controller.surrogate_checkpoint = str(tmp_path / "icl_surrogate.pt")
    cfg.controller.n_context = 2
    cfg.transformer.d_model = 8
    cfg.transformer.n_layers = 1
    cfg.transformer.n_heads = 1
    cfg.transformer.d_ff = 16
    cfg.transformer.max_context_pairs = 2
    cfg.transformer.n_train_regimes = 1
    cfg.transformer.n_pairs_per_task = 4
    cfg.transformer.train_steps = 0
    cfg.transformer.training_policies = ["exploration"]
    cfg.transformer.training_policy_weights = [1.0]
    cfg.transformer.training_weather_seeds = [100]
    cfg.transformer.training_seeds = [0]
    cfg.transformer.rollout_steps = 1
    cfg.transformer.rollout_loss_weight = 0.0
    cfg.transformer.action_sensitivity_loss_weight = 0.0
    cfg.transformer.action_probe_fraction = 0.25
    cfg.transformer.validation_fraction = 0.5
    cfg.transformer.patience = 1
    env = GreenhouseEnv(horizon_days=0.01)
    controller = build_controller(cfg, env)
    assert controller.backend_metadata["backend"] == "learned_icl"
    assert controller.backend_metadata["context_component_mode"] == "full"

    cfg.model.dt_seconds = 1800
    with pytest.raises(ValueError, match="dt_seconds"):
        build_controller(cfg, env)


def test_unfinished_or_unknown_config_never_falls_through():
    cfg = load_config("configs/det_mpc.yaml")
    cfg.controller.forecaster = "typo"
    with pytest.raises(ValueError, match="forecaster"):
        validate_config(cfg)
    cfg.controller.forecaster = None
    with pytest.raises(ValueError, match="explicit"):
        validate_config(cfg)
    cfg.controller.forecaster = "persistence"
    cfg.controller.forecast_noise_std = 0.1
    with pytest.raises(ValueError, match="only implemented"):
        validate_config(cfg)
    cfg.controller.forecast_noise_std = 0.0
    cfg.model.data_root = "/unused"
    with pytest.raises(ValueError, match="only valid"):
        validate_config(cfg)
    cfg.model.data_root = ""
    cfg.model.biological_calibration_path = ""
    cfg.controller.kind = "robust_mpc"
    cfg.controller.robust_tightening = True
    env = GreenhouseEnv(horizon_days=0.01)
    controller = build_controller(cfg, env)
    assert controller.backend_metadata["backend"] == "analytic_robust"
    assert np.any(controller.robust_state_uncertainty > 0)


def test_absolute_action_effort_is_disabled_in_economic_mpc():
    cfg = load_config("configs/experiment_default.yaml")
    assert cfg.controller.r_effort == 0.0

    for invalid in (1e-3, -1e-3, float("nan"), True):
        cfg.controller.r_effort = invalid
        with pytest.raises(ValueError, match="r_effort is disabled and must be 0"):
            validate_config(cfg)

    with pytest.raises(ValueError, match="r_effort is disabled and must be 0"):
        InContextMPC(
            AnalyticLinearizer(),
            PerfectForecaster(),
            r_effort=1e-3,
        )


def test_all_checked_in_configs_preserve_explicit_economic_resource_prices():
    for path in sorted(Path("configs").glob("*.yaml")):
        assert load_config(path).controller.r_effort == 0.0, path


def test_no_evolution_ablation_is_not_the_context_ablation():
    default = load_config("configs/experiment_default.yaml").to_dict()
    ablation = load_config("configs/ablation_no_evolution.yaml").to_dict()
    assert default["model"]["biological_evolution"] is True
    assert ablation["model"]["biological_evolution"] is False
    assert ablation["controller"]["n_context"] == default["controller"]["n_context"]


def test_no_context_ablation_only_changes_context_and_tag():
    default = load_config("configs/experiment_default.yaml").to_dict()
    ablation = load_config("configs/ablation_no_context.yaml").to_dict()
    default["controller"]["n_context"] = 0
    default["run"]["tag"] = ablation["run"]["tag"]
    assert ablation == default


def test_method_ablation_configs_change_only_the_declared_factor():
    default = load_config("configs/experiment_default.yaml").to_dict()

    for name, mode in (
        ("ablation_context_offset_only.yaml", "offset_only"),
        ("ablation_context_jacobian_only.yaml", "jacobian_only"),
    ):
        ablation = load_config(f"configs/{name}").to_dict()
        expected = copy.deepcopy(default)
        expected["controller"]["context_component_mode"] = mode
        expected["run"]["tag"] = ablation["run"]["tag"]
        assert ablation == expected

    frozen = load_config("configs/ablation_frozen_linearization.yaml").to_dict()
    expected = copy.deepcopy(default)
    expected["controller"]["linearization_mode"] = "frozen"
    expected["controller"]["linearization_iterations"] = 1
    expected["run"]["tag"] = frozen["run"]["tag"]
    assert frozen == expected

    no_robust = load_config("configs/ablation_no_robust_tightening.yaml").to_dict()
    expected = copy.deepcopy(default)
    expected["controller"]["robust_tightening"] = False
    expected["run"]["tag"] = no_robust["run"]["tag"]
    assert no_robust == expected

    one_step = load_config("configs/ablation_one_step_training.yaml").to_dict()
    expected = copy.deepcopy(default)
    expected["controller"]["surrogate_checkpoint"] = one_step["controller"][
        "surrogate_checkpoint"
    ]
    expected["transformer"]["rollout_steps"] = 1
    expected["transformer"]["rollout_loss_weight"] = 0.0
    expected["run"]["tag"] = one_step["run"]["tag"]
    assert one_step == expected


def test_method_and_analytic_robust_mpc_use_the_same_safety_margin():
    method = load_config("configs/experiment_default.yaml")
    robust = load_config("configs/robust_mpc.yaml")
    nominal = load_config("configs/det_mpc.yaml")
    assert method.controller.robust_tightening is True
    assert robust.controller.robust_tightening is True
    assert nominal.controller.robust_tightening is False
    assert method.controller.robust_state_uncertainty == robust.controller.robust_state_uncertainty
    for field in (
        "horizon",
        "forecaster",
        "forecast_noise_std",
        "linearization_mode",
        "linearization_iterations",
        "objective",
        "energy_scope",
        "r_effort",
        "slack_penalty",
    ):
        assert getattr(method.controller, field) == getattr(robust.controller, field)


def test_method_ablations_and_white_box_mpcs_share_calibrated_mean_nominal(tmp_path):
    keys = ("photo", "lai", "resp", "yield", "transpiration")
    covariance = 0.01 * np.eye(5)
    covariance[3, :] = 0.0
    covariance[:, 3] = 0.0
    prior = CalibratedBiologicalPrior(
        knots=np.array([0.0, 1.0]),
        mean_log_multipliers={
            key: (np.zeros(2) if key == "yield" else np.log([1.1, 1.2]))
            for key in keys
        },
        latent_covariance=covariance,
        cycle_days=35.0,
        source_fingerprints={},
        identifiability={key: {} for key in keys},
        fit_metrics={},
        calibration_fingerprint="ignored-when-serialized",
        metadata={},
    )
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(prior.to_dict()), encoding="utf-8")

    names = (
        "experiment_default.yaml",
        "ablation_no_context.yaml",
        "det_mpc.yaml",
        "robust_mpc.yaml",
    )
    contracts = []
    configs = []
    for name in names:
        cfg = load_config(f"configs/{name}")
        cfg.model.biological_calibration_path = str(calibration_path)
        configs.append(cfg)
        contracts.append(_nominal_prior_for_config(cfg).contract)
    assert all(contract == contracts[0] for contract in contracts[1:])
    assert contracts[0]["crop_curve"] == "calibrated_mean_latent_zero"
    assert contracts[0]["progress_policy"] == (
        "current_progress_sample_hold_over_prediction_horizon_v1"
    )
    for cfg in configs[2:]:
        controller = build_controller(cfg, GreenhouseEnv(horizon_days=0.01))
        assert controller.backend_metadata["nominal_model_basis"] == (
            "calibrated_mean_nominal"
        )
        assert controller.backend_metadata["nominal_prior_contract"] == contracts[0]


def test_checkpoint_calibration_identity_survives_repository_move(tmp_path):
    calibration_path = tmp_path / "moved" / "calibration.json"
    calibration_path.parent.mkdir()
    calibration_path.write_bytes(b'{"calibration": "locked"}')
    digest = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    train_meta = {
        "biological_calibration_path": "C:/old/repository/calibration.json",
        "biological_calibration_sha256": digest,
    }

    mismatches = []
    _append_biological_calibration_mismatches(
        mismatches,
        train_meta,
        calibration_path,
    )
    assert mismatches == []

    calibration_path.write_bytes(b'{"calibration": "changed"}')
    _append_biological_calibration_mismatches(
        mismatches,
        train_meta,
        calibration_path,
    )
    assert any("biological_calibration_sha256" in item for item in mismatches)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("controller", "surrogate_mode", "typo", "surrogate_mode"),
        ("controller", "context_component_mode", "typo", "context_component_mode"),
        ("controller", "linearization_mode", "typo", "linearization_mode"),
        ("controller", "linearization_iterations", 0, "linearization_iterations"),
        ("transformer", "training_policy_weights", [1.0], "policy_weights"),
        ("transformer", "training_weather_seeds", [0], "must not overlap"),
        ("transformer", "rollout_steps", 1000, "rollout_steps"),
        ("transformer", "action_probe_fraction", 1.1, "action_probe_fraction"),
        ("transformer", "target_representation", "state_delta_v1", "inconsistent"),
        ("transformer", "validation_fraction", 1.0, "validation_fraction"),
        ("model", "biological_calibration_path", 123, "calibration_path"),
    ],
)
def test_new_method_configuration_rejects_invalid_values(section, field, value, message):
    cfg = load_config("configs/experiment_default.yaml")
    setattr(getattr(cfg, section), field, value)
    with pytest.raises((TypeError, ValueError), match=message):
        validate_config(cfg)


def test_online_ridge_config_is_a_matched_physics_residual_mpc():
    cfg = load_config("configs/online_ridge_mpc.yaml")
    validate_config(cfg)
    assert cfg.controller.kind == "online_ridge_mpc"
    assert cfg.controller.n_context == 128
    assert cfg.controller.robust_tightening is True
    assert cfg.controller.surrogate_mode == "physics_residual"
    assert cfg.transformer.target_representation == "physics_residual_v1"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("online_ridge_checkpoint", "", "online_ridge_checkpoint"),
        ("robust_tightening", False, "robust_tightening"),
        ("n_context", 0, "positive context"),
        ("surrogate_mode", "learned_delta", "physics_residual"),
    ],
)
def test_online_ridge_config_rejects_unmatched_contract(field, value, message):
    cfg = load_config("configs/online_ridge_mpc.yaml")
    setattr(cfg.controller, field, value)
    with pytest.raises(ValueError, match=message):
        validate_config(cfg)


def test_biological_regime_changes_temperature_and_humidity_response():
    model = VanHentenModel()
    sampled = RegimeBank(seed=0).get("eval", 0)
    assert sampled.theta_bio.shape == (5,)
    assert {"transpiration"} <= set(sampled.multipliers(18 * 86400.0))
    x = np.array([0.08, 8e-4, 20.0, 0.008])
    u = np.array([0.4, 1.0, 30.0])
    d = np.array([300.0, 7e-4, 10.0, 0.006])
    # only the transpiration multiplier (th[4]) differs -> it must move BOTH the
    # humidity response (vapour flux) and the temperature response (latent heat).
    low = BiologicalRegime(theta_bio=np.array([0.0, 0.0, 0.0, 0.0, -3.0]))
    high = BiologicalRegime(theta_bio=np.array([0.0, 0.0, 0.0, 0.0, 3.0]))
    t_mid_cycle = 18 * 86400.0
    low_dx = model.derivatives(x, u, d, crop_mult=low.multipliers(t_mid_cycle))
    high_dx = model.derivatives(x, u, d, crop_mult=high.multipliers(t_mid_cycle))
    assert not np.isclose(low_dx[2], high_dx[2])
    assert not np.isclose(low_dx[3], high_dx[3])


def test_stanghellini_is_coupled_into_humidity_transition():
    x = np.array([0.05, 8e-4, 20.0, 0.008])
    u = np.array([0.2, 1.0, 20.0])
    d = np.array([300.0, 7e-4, 10.0, 0.006])
    base = VanHentenModel(transpiration="van_henten").derivatives(x, u, d)
    richer = VanHentenModel(transpiration="stanghellini").derivatives(x, u, d)
    assert np.all(np.isfinite(richer))
    assert not np.isclose(base[3], richer[3])


def test_unknown_top_level_config_section_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("controllers: {kind: pid}\n")
    with pytest.raises(ValueError, match="top-level"):
        load_config(path)


def test_regime_and_backend_change_experiment_identity(tmp_path):
    cfg0 = load_config("configs/det_mpc.yaml")
    cfg0.run.out_dir = str(tmp_path)
    cfg1 = copy.deepcopy(cfg0)
    cfg1.run.regime_idx = 1
    assert experiment_id(cfg0, {"backend": "analytic_nominal"}) != experiment_id(
        cfg1, {"backend": "analytic_nominal"}
    )
    assert experiment_id(cfg0, {"backend": "analytic_nominal"}) != experiment_id(
        cfg0, {"backend": "analytic_oracle"}
    )
    assert paths(cfg0, {"backend": "analytic_nominal"})["results"].parent == tmp_path


def test_rerun_replaces_generated_metrics_block(tmp_path, monkeypatch):
    cfg = load_config("configs/det_mpc.yaml")
    cfg.run.out_dir = str(tmp_path / "results")
    monkeypatch.setattr(registry, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(registry, "FIGURES", tmp_path / "figures")
    metadata = {"backend": "analytic_nominal"}
    record_paths = registry.open_record(cfg, metadata)
    registry.write_metrics(cfg, {"profit": 1.0}, metadata)
    registry.write_metrics(cfg, {"profit": 2.0}, metadata)
    text = (record_paths["record"] / "record.md").read_text()
    assert text.count("<!-- metrics:start -->") == 1
    assert "| profit | 2 |" in text


def test_environment_applies_global_rate_limit_and_terminal_value():
    env = GreenhouseEnv(horizon_days=0.01, seed=0)
    _, _, _, info = env.step(np.array([1.2, 7.5, 150.0]))
    allowed = env.limits.du_max_frac * env.limits.as_array_max()
    assert np.all(info.u_applied <= allowed + 1e-12)
    ys = np.array([env.model.output(info.x)])
    metrics = episode_metrics(ys, np.array([info.u_applied]), [info])
    assert np.isclose(metrics["revenue"], info.crop_value)
    assert np.isclose(metrics["profit"], info.crop_value - info.energy_cost)
    assert np.isclose(metrics["resource_cost"], info.energy_cost)
    assert np.isclose(metrics["heating_kwh"], info.heating_kwh)
    assert np.isclose(metrics["co2_kg"], info.co2_kg)
    assert np.isclose(
        info.heating_kwh,
        info.u_applied[2] * env.dt / 3.6e6,
    )
    assert np.isclose(
        info.co2_kg,
        info.u_applied[0] * env.dt * 1e-6,
    )


def test_energy_scope_keeps_grid_and_co2_costs_separate():
    action = np.array([1.0, 0.0, 100.0])
    grid_only = EnergyEconomics(energy_scope=("grid_cost",))
    co2_only = EnergyEconomics(energy_scope=("co2_cost",))
    assert np.isclose(
        grid_only.step_energy_cost(action),
        grid_only.p.cost_heat * action[2] * grid_only.dt,
    )
    assert np.isclose(
        co2_only.step_energy_cost(action),
        co2_only.p.cost_co2 * action[0] * co2_only.dt * 1e-6,
    )


def test_current_measured_disturbance_is_first_forecast():
    env = GreenhouseEnv(horizon_days=0.01, seed=3)
    mpc = InContextMPC(AnalyticLinearizer(), PerfectForecaster(), horizon=3)
    forecast = mpc._forecast(env)
    assert np.allclose(forecast[0], env.disturbance())
