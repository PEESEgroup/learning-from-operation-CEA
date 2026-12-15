import hashlib
import json
import shutil

import numpy as np
import pytest
import torch

from algorithm.data_generation import TrainingDataset, make_training_dataset, sample_policy_task
from algorithm.icl_surrogate import ICLSurrogate, StageAwareNominalLinearizer
from algorithm.incontext_transformer import ICTConfig, InContextTransformer
from algorithm.linearizer import AnalyticLinearizer
from algorithm.train_icl import (
    _loss_components,
    _read_dataset_cache,
    _recursive_rollout_predictions,
    _sequence_batch,
    _torch_van_henten_step,
    _write_dataset_cache,
    verify_and_finalize_training_manifest,
)
from modeling.crop_evolution import BiologicalRegime
from modeling.biological_calibration import CalibratedBiologicalPrior
from modeling.koidra_nominal import KoidraPositiveClimateNominal
from modeling.van_henten import VanHentenModel
from modeling.weather import SyntheticWeather


def _tiny_transformer(max_pairs=3):
    return InContextTransformer(
        ICTConfig(
            dim_x=11,
            dim_y=4,
            d_model=8,
            n_layers=1,
            n_heads=1,
            d_ff=16,
            max_pairs=max_pairs,
        )
    )


def _tiny_koidra_transformer(max_pairs=3):
    return InContextTransformer(
        ICTConfig(
            dim_x=10,
            dim_y=3,
            d_model=8,
            n_layers=1,
            n_heads=1,
            d_ff=16,
            max_pairs=max_pairs,
        )
    )


def test_zero_residual_network_reduces_exactly_to_nominal_physics():
    model = _tiny_transformer(max_pairs=2)
    for parameter in model.parameters():
        parameter.data.zero_()
    base = AnalyticLinearizer(VanHentenModel(), dt=900.0)
    surrogate = ICLSurrogate(
        model,
        n_context=2,
        target_representation="physics_residual_v1",
        base_linearizer=base,
    )
    weather = SyntheticWeather(dt=900.0, seed=4)
    x = np.array([0.02, 8.0e-4, 21.0, 0.012])
    u = np.array([2.0e-6, 0.002, 40.0])
    d = weather.at(9 * 3600.0)

    np.testing.assert_allclose(surrogate.predict(x, u, d), base.predict(x, u, d))
    true_next = base.predict(x, u, d) + np.array([1e-5, -2e-6, 0.03, 3e-6])
    surrogate.update_context(x, u, d, true_next)
    np.testing.assert_allclose(
        np.asarray(surrogate.buf_eta[-1]), true_next - base.predict(x, u, d)
    )

    hybrid = surrogate.linearize(x, u, d)
    nominal = base.linearize(x, u, d)
    for got, expected in zip(hybrid, nominal):
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)


def test_policy_aware_dataset_records_policy_weather_and_action_probes():
    regimes = [
        BiologicalRegime(theta_bio=np.full(5, offset), cycle_days=0.04)
        for offset in (-0.4, -0.1, 0.2, 0.5)
    ]
    dataset = make_training_dataset(
        regimes,
        n_pairs=3,
        dt=900.0,
        seed=7,
        policies=("exploration", "thermostat"),
        policy_weights=(0.5, 0.5),
        weather_seeds=(101, 102),
        mpc_horizon=2,
    )

    assert dataset.Xi.shape == (4, 3, 11)
    assert dataset.Eta.shape == (4, 3, 4)
    assert dataset.probe_xi_plus.shape == (4, 3, 3, 11)
    assert dataset.probe_base_diff.shape == (4, 3, 3, 4)
    assert dataset.metadata["policy_task_counts"] == {
        "exploration": 2,
        "thermostat": 2,
    }
    assert dataset.metadata["weather_seeds"] == [101, 102]
    assert np.all(np.diff(dataset.progress, axis=1) >= 0)
    assert np.all(np.isfinite(dataset.Eta - dataset.base_eta))


def test_calibrated_nominal_uses_mean_curve_while_truth_uses_latent_draw():
    keys = ("photo", "lai", "resp", "yield", "transpiration")
    prior = CalibratedBiologicalPrior(
        knots=np.array([0.0, 1.0]),
        mean_log_multipliers={
            key: np.log(np.array([1.2 + 0.1 * index, 1.4 + 0.1 * index]))
            for index, key in enumerate(keys)
        },
        latent_covariance=0.04 * np.eye(5),
        cycle_days=1.0,
        source_fingerprints={},
        identifiability={},
        fit_metrics={},
        calibration_fingerprint="unit-test-prior",
        metadata={},
    )
    regime = BiologicalRegime(
        theta_bio=np.ones(5), cycle_days=1.0, calibration=prior
    )
    task = sample_policy_task(
        regime,
        n_pairs=2,
        dt=900.0,
        rng=np.random.default_rng(5),
        weather_seed=6,
        policy_name="exploration",
        mpc_horizon=1,
    )
    expected = prior.multipliers(float(task["progress"][0]), latent=None)
    np.testing.assert_allclose(
        task["base_crop_mult"][0], [expected[key] for key in keys]
    )
    assert task["metadata"]["nominal_prior_contract"]["crop_curve"] == (
        "calibrated_mean_latent_zero"
    )
    assert not np.allclose(task["eta"], task["base_eta"])

    nominal = StageAwareNominalLinearizer(
        VanHentenModel(), dt=900.0, calibration=prior, progress=task["progress"][0]
    )
    np.testing.assert_allclose(
        list(nominal.crop_mult.values()), list(expected.values())
    )


def test_multistep_and_action_losses_are_finite_and_differentiable():
    rng = np.random.default_rng(12)
    n_tasks, n_pairs = 2, 6
    xi = rng.normal(size=(n_tasks, n_pairs, 11))
    xi[:, :, :4] = np.array([0.05, 8e-4, 21.0, 0.012])
    eta = xi[:, :, :4] + rng.normal(scale=[1e-4, 1e-5, 0.05, 1e-5], size=(2, 6, 4))
    base_eta = xi[:, :, :4].copy()
    eye = np.broadcast_to(np.eye(4), (n_tasks, n_pairs, 4, 4)).copy()
    probes = np.repeat(xi[:, :, None, :], 3, axis=2)
    dataset = TrainingDataset(
        Xi=xi,
        Eta=eta,
        base_eta=base_eta,
        base_A=eye,
        base_crop_mult=np.ones((n_tasks, n_pairs, 5)),
        probe_xi_plus=probes + 0.01,
        probe_xi_minus=probes - 0.01,
        probe_target_diff=rng.normal(scale=1e-4, size=(2, 6, 3, 4)),
        probe_base_diff=rng.normal(scale=1e-5, size=(2, 6, 3, 4)),
        progress=np.linspace(0, 1, n_pairs)[None].repeat(n_tasks, axis=0),
        metadata={},
    )
    targets = eta - base_eta
    x_center = xi.reshape(-1, 11).mean(0)
    x_scale = np.maximum(xi.reshape(-1, 11).std(0), 1e-3)
    y_center = targets.reshape(-1, 4).mean(0)
    y_scale = np.maximum(targets.reshape(-1, 4).std(0), 1e-6)
    item = _sequence_batch(
        dataset,
        targets,
        x_center,
        x_scale,
        y_center,
        y_scale,
        n_ctx=2,
        rollout_steps=3,
        batch=2,
        rng=rng,
        device="cpu",
    )
    model = _tiny_transformer(max_pairs=2)
    losses = _loss_components(
        model,
        item,
        x_center=x_center,
        x_scale=x_scale,
        y_center=y_center,
        y_scale=y_scale,
        state_scale=np.array([1e-3, 1e-4, 0.1, 1e-4]),
        target_representation="physics_residual_v1",
        rollout_loss_weight=1.0,
        action_sensitivity_loss_weight=0.1,
    )
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    assert any(
        parameter.grad is not None and torch.all(torch.isfinite(parameter.grad))
        for parameter in model.parameters()
    )


def test_recursive_nominal_rollout_never_uses_future_logged_states():
    rng = np.random.default_rng(91)
    n_tasks, n_pairs = 1, 5
    xi = np.zeros((n_tasks, n_pairs, 11), dtype=float)
    xi[:, :, :4] = np.array([0.03, 8e-4, 20.0, 0.011])
    xi[:, :, 4:7] = np.array([0.2, 1.0, 20.0])
    xi[:, :, 7:] = np.array([100.0, 7e-4, 12.0, 0.006])
    eta = xi[:, :, :4] + np.array([1e-4, 0.0, 0.01, 0.0])
    probes = np.repeat(xi[:, :, None, :], 3, axis=2)
    dataset = TrainingDataset(
        Xi=xi,
        Eta=eta,
        base_eta=eta.copy(),
        base_A=np.broadcast_to(np.eye(4), (n_tasks, n_pairs, 4, 4)).copy(),
        base_crop_mult=np.ones((n_tasks, n_pairs, 5)),
        probe_xi_plus=probes.copy(),
        probe_xi_minus=probes.copy(),
        probe_target_diff=np.zeros((n_tasks, n_pairs, 3, 4)),
        probe_base_diff=np.zeros((n_tasks, n_pairs, 3, 4)),
        progress=np.linspace(0.0, 0.1, n_pairs)[None],
        metadata={},
    )
    targets = eta - dataset.base_eta
    x_center = np.zeros(11)
    x_scale = np.ones(11)
    y_center = np.zeros(4)
    y_scale = np.ones(4)
    item = _sequence_batch(
        dataset,
        targets,
        x_center,
        x_scale,
        y_center,
        y_scale,
        n_ctx=0,
        rollout_steps=4,
        batch=1,
        rng=rng,
        device="cpu",
    )
    model = _tiny_transformer(max_pairs=1)
    for parameter in model.parameters():
        parameter.data.zero_()
    before = _recursive_rollout_predictions(
        model,
        item,
        x_center=x_center,
        x_scale=x_scale,
        y_center=y_center,
        y_scale=y_scale,
        target_representation="physics_residual_v1",
        dt=900.0,
        nominal_transpiration="van_henten",
    )
    # This tensor is deliberately retained only as a diagnostic.  Changing all
    # future truth states after the origin cannot alter the prediction path.
    perturbed = {key: value.clone() for key, value in item.items()}
    perturbed["future_x"][:, 1:] += torch.tensor([0.5, 0.01, 10.0, 0.02])
    after = _recursive_rollout_predictions(
        model,
        perturbed,
        x_center=x_center,
        x_scale=x_scale,
        y_center=y_center,
        y_scale=y_scale,
        target_representation="physics_residual_v1",
        dt=900.0,
        nominal_transpiration="van_henten",
    )
    torch.testing.assert_close(before, after)


def test_koidra_recursive_residual_rollout_uses_predicted_state_and_logged_inputs_only():
    teams = ("DigitalCucumbers", "Koala", "MondayLettuce", "VeggieMight")
    nominal = KoidraPositiveClimateNominal(
        intercepts=np.zeros(3),
        coefficients=(
            np.array([0.1, 0.0, 1e-5, 0.0]),
            np.array([0.1, 0.0, 1e-3, 1e-2, 0.0]),
            np.array([0.1, 0.0, 0.0, 1e-5]),
        ),
        feature_scales=(np.ones(4), np.ones(5), np.ones(4)),
        fit_teams=teams,
        n_transitions_by_team={team: 10 for team in teams},
        data_sha256="unit-test-train-only",
    )
    n_pairs = 4
    xi = np.zeros((1, n_pairs, 10), dtype=float)
    xi[:, :, :3] = np.array([8e-4, 20.0, 0.01])
    xi[:, :, 3:6] = np.array([0.2, 1.0, 20.0])
    xi[:, :, 6:] = np.array([100.0, 7e-4, 12.0, 0.006])
    eta = nominal.predict_from_regressor(xi.reshape(-1, 10)).reshape(1, n_pairs, 3)
    probes = np.repeat(xi[:, :, None, :], 3, axis=2)
    dataset = TrainingDataset(
        Xi=xi,
        Eta=eta,
        base_eta=eta.copy(),
        base_A=np.broadcast_to(np.eye(3), (1, n_pairs, 3, 3)).copy(),
        base_crop_mult=np.ones((1, n_pairs, 5)),
        probe_xi_plus=probes.copy(),
        probe_xi_minus=probes.copy(),
        probe_target_diff=np.zeros((1, n_pairs, 3, 3)),
        probe_base_diff=np.zeros((1, n_pairs, 3, 3)),
        progress=np.linspace(0.0, 1.0, n_pairs)[None],
        metadata={},
    )
    item = _sequence_batch(
        dataset,
        eta - dataset.base_eta,
        np.zeros(10),
        np.ones(10),
        np.zeros(3),
        np.ones(3),
        n_ctx=0,
        rollout_steps=4,
        batch=1,
        rng=np.random.default_rng(3),
        device="cpu",
    )
    model = _tiny_koidra_transformer(max_pairs=1)
    for parameter in model.parameters():
        parameter.data.zero_()
    kwargs = {
        "x_center": np.zeros(10),
        "x_scale": np.ones(10),
        "y_center": np.zeros(3),
        "y_scale": np.ones(3),
        "target_representation": "physics_residual_v1",
        "dt": 900.0,
        "nominal_transpiration": "not_applicable",
        "koidra_nominal": nominal.to_torch(),
    }
    reference = _recursive_rollout_predictions(model, item, **kwargs)

    future_state_changed = {key: value.clone() for key, value in item.items()}
    future_state_changed["future_x"] += torch.tensor([1e-3, 8.0, 0.02])
    torch.testing.assert_close(
        reference,
        _recursive_rollout_predictions(model, future_state_changed, **kwargs),
    )

    inputs_changed = {key: value.clone() for key, value in item.items()}
    inputs_changed["future_u"][:, :, 2] += 10.0
    inputs_changed["future_d"][:, :, 0] += 50.0
    changed = _recursive_rollout_predictions(model, inputs_changed, **kwargs)
    assert not torch.allclose(reference, changed)


def test_differentiable_nominal_step_matches_numpy_rk4():
    model = VanHentenModel()
    linearizer = AnalyticLinearizer(model, dt=900.0)
    x = np.array([[0.03, 8e-4, 20.0, 0.011]])
    u = np.array([[0.2, 1.0, 20.0]])
    d = np.array([[100.0, 7e-4, 12.0, 0.006]])
    crop = np.array([[1.4, 0.8, 1.1, 1.0, 1.2]])
    linearizer.set_crop_mult(
        dict(zip(("photo", "lai", "resp", "yield", "transpiration"), crop[0]))
    )
    expected = linearizer.predict(x[0], u[0], d[0])
    got = _torch_van_henten_step(
        torch.tensor(x, dtype=torch.float64),
        torch.tensor(u, dtype=torch.float64),
        torch.tensor(d, dtype=torch.float64),
        torch.tensor(crop, dtype=torch.float64),
        dt=900.0,
        transpiration="van_henten",
    )
    np.testing.assert_allclose(got.detach().numpy()[0], expected, rtol=1e-11, atol=1e-12)


def test_policy_dataset_cache_is_exact_and_contract_checked(tmp_path):
    regimes = [BiologicalRegime(theta_bio=np.zeros(5), cycle_days=0.03)]
    dataset = make_training_dataset(
        regimes,
        n_pairs=2,
        dt=900.0,
        seed=3,
        policies=("exploration",),
        policy_weights=(1.0,),
        weather_seeds=(100,),
        mpc_horizon=1,
    )
    path = tmp_path / "dataset.npz"
    contract = {"schema": "test", "seed": 3}
    _write_dataset_cache(path, dataset, dataset, contract)
    restored, validation = _read_dataset_cache(path, contract)
    for name in (
        "Xi",
        "Eta",
        "base_eta",
        "base_crop_mult",
        "probe_target_diff",
        "probe_base_diff",
    ):
        np.testing.assert_array_equal(getattr(restored, name), getattr(dataset, name))
        np.testing.assert_array_equal(getattr(validation, name), getattr(dataset, name))
    assert restored.metadata == dataset.metadata

    with np.testing.assert_raises_regex(ValueError, "contract differs"):
        _read_dataset_cache(path, {"schema": "different"})


def _write_completed_seed_checkpoint(root, seed, validation_loss):
    checkpoint = root / f"seed_{seed}" / "icl_surrogate.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(
        {
            "training_metadata": {
                "seed": seed,
                "best_step": 17 + seed,
                "best_validation_loss": validation_loss,
            }
        },
        checkpoint,
    )
    return checkpoint


def test_posthoc_manifest_finalizer_verifies_selection_and_adds_hashes(tmp_path):
    checkpoints = {
        0: _write_completed_seed_checkpoint(tmp_path, 0, 2.0),
        1: _write_completed_seed_checkpoint(tmp_path, 1, 1.0),
    }
    primary = tmp_path / "icl_surrogate.pt"
    shutil.copy2(checkpoints[1], primary)
    manifest_path = tmp_path / "training_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "selection_metric": "validation_total_loss",
                "selected_seed": 1,
                "selected_checkpoint": str(checkpoints[1]),
                "primary_checkpoint": str(primary),
                "runs": [
                    {
                        "seed": seed,
                        "checkpoint": str(checkpoint),
                        "best_step": 17 + seed,
                        "best_validation_loss": 2.0 - seed,
                    }
                    for seed, checkpoint in checkpoints.items()
                ],
            }
        ),
        encoding="utf-8",
    )
    checkpoint_hashes_before = {
        seed: hashlib.sha256(path.read_bytes()).hexdigest()
        for seed, path in checkpoints.items()
    }

    preview = verify_and_finalize_training_manifest(tmp_path, write=False)
    assert json.loads(manifest_path.read_text(encoding="utf-8")).get(
        "schema_version"
    ) is None
    assert preview["selected_seed"] == 1
    assert preview["selection_verified"] is True

    finalized = verify_and_finalize_training_manifest(tmp_path)
    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert finalized == persisted
    assert persisted["schema_version"] == 2
    assert persisted["primary_checkpoint_sha256"] == persisted[
        "selected_checkpoint_sha256"
    ]
    assert all("checkpoint_sha256" in item for item in persisted["runs"])
    assert persisted["manifest_finalizer_checkpoint_mutation_performed"] is False
    assert checkpoint_hashes_before == {
        seed: hashlib.sha256(path.read_bytes()).hexdigest()
        for seed, path in checkpoints.items()
    }


def test_posthoc_manifest_finalizer_rejects_wrong_primary(tmp_path):
    checkpoint = _write_completed_seed_checkpoint(tmp_path, 0, 1.0)
    primary = tmp_path / "icl_surrogate.pt"
    primary.write_bytes(b"not-the-selected-checkpoint")
    (tmp_path / "training_manifest.json").write_text(
        json.dumps(
            {
                "selection_metric": "validation_total_loss",
                "selected_seed": 0,
                "selected_checkpoint": str(checkpoint),
                "primary_checkpoint": str(primary),
                "runs": [
                    {
                        "seed": 0,
                        "checkpoint": str(checkpoint),
                        "best_step": 17,
                        "best_validation_loss": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="primary checkpoint bytes"):
        verify_and_finalize_training_manifest(tmp_path)
