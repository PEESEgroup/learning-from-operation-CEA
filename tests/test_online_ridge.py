"""Direct contract tests for the causal online-ridge residual baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from algorithm.online_ridge import (
    ACTION_SENSITIVITY_LOSS_WEIGHT,
    ONLINE_RIDGE_FEATURE_SCHEMA,
    ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL,
    ONLINE_RIDGE_SCHEMA,
    ONLINE_RIDGE_SELECTION_PROTOCOL,
    OnlineRidgeCheckpoint,
    OnlineRidgeResidualLinearizer,
    load_online_ridge_checkpoint,
    sha256_file,
)
from scripts.fit_online_ridge_baseline import (
    causal_one_step_rmse,
    fit_online_ridge_checkpoint,
    select_validation_lambda,
)


def _metadata() -> dict:
    return {
        "schema": ONLINE_RIDGE_SCHEMA,
        "feature_schema": ONLINE_RIDGE_FEATURE_SCHEMA,
        "lambda_selection_protocol": ONLINE_RIDGE_SELECTION_PROTOCOL,
        "offline_fit_protocol": ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL,
        "action_sensitivity_loss_weight": ACTION_SENSITIVITY_LOSS_WEIGHT,
        "calibration_fingerprint": "test-calibration",
        "probe_supervision": {
            "source": "policy_cache_counterfactual_action_probes",
            "target": "(probe_target_diff-probe_base_diff)/y_scale",
            "intercept_difference": 0.0,
            "difference_row_scale": np.sqrt(ACTION_SENSITIVITY_LOSS_WEIGHT),
            "weight_interpretation": (
                "per_probe_equation_loss_weight_from_selected_transformer; "
                "not_adjusted_for_random_training_batch_exposure"
            ),
            "train_transition_equations": 1,
            "train_probe_difference_equations": 1,
            "validation_transition_equations": 1,
            "validation_probe_difference_equations": 1,
        },
        "sources": {
            name: {"path": name, "sha256": "0" * 64}
            for name in (
                "dataset_cache",
                "calibration",
                "transformer_checkpoint",
                "training_manifest",
            )
        },
    }


def _checkpoint(
    *,
    state_dim: int,
    action_dim: int,
    disturbance_dim: int,
    theta0: np.ndarray | None = None,
    x_center: np.ndarray | None = None,
    x_scale: np.ndarray | None = None,
    y_center: np.ndarray | None = None,
    y_scale: np.ndarray | None = None,
    ridge: float = 0.5,
    window_size: int = 2,
) -> OnlineRidgeCheckpoint:
    input_dim = state_dim + action_dim + disturbance_dim
    return OnlineRidgeCheckpoint(
        theta0=(
            np.zeros((input_dim + 1, state_dim))
            if theta0 is None
            else np.asarray(theta0, dtype=float)
        ),
        x_center=(np.zeros(input_dim) if x_center is None else x_center),
        x_scale=(np.ones(input_dim) if x_scale is None else x_scale),
        y_center=(np.zeros(state_dim) if y_center is None else y_center),
        y_scale=(np.ones(state_dim) if y_scale is None else y_scale),
        selected_lambda=ridge,
        window_size=window_size,
        state_dim=state_dim,
        action_dim=action_dim,
        disturbance_dim=disturbance_dim,
        metadata=_metadata(),
    )


class _ZeroBase:
    def __init__(self, state_dim: int, action_dim: int, disturbance_dim: int) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.disturbance_dim = disturbance_dim
        self.predict_calls = 0

    def predict(self, x, u, d):
        self.predict_calls += 1
        return np.zeros(self.state_dim)

    def linearize(self, x, u, d):
        return (
            np.zeros((self.state_dim, self.state_dim)),
            np.zeros((self.state_dim, self.action_dim)),
            np.zeros((self.state_dim, self.disturbance_dim)),
            np.zeros(self.state_dim),
        )


class _NonlinearBase:
    def predict(self, x, u, d):
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        d = np.asarray(d, dtype=float)
        return np.array(
            [
                x[0] + 0.2 * x[1] ** 2 + 0.3 * u[0] + 0.1 * d[0],
                x[1] + 0.1 * x[0] - 0.2 * u[0] + 0.05 * d[0] ** 2,
            ]
        )

    def linearize(self, x, u, d):
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        d = np.asarray(d, dtype=float)
        A = np.array([[1.0, 0.4 * x[1]], [0.1, 1.0]])
        B = np.array([[0.3], [-0.2]])
        E = np.array([[0.1], [0.1 * d[0]]])
        c = self.predict(x, u, d) - A @ x - B @ u - E @ d
        return A, B, E, c


def test_zero_context_keeps_exact_global_prior_without_assimilation() -> None:
    theta0 = np.arange(10, dtype=float).reshape(5, 2) / 10.0
    checkpoint = _checkpoint(
        state_dim=2,
        action_dim=1,
        disturbance_dim=1,
        theta0=theta0,
        window_size=3,
    )
    base = _ZeroBase(2, 1, 1)
    model = OnlineRidgeResidualLinearizer(base, checkpoint, n_context=0)

    model.update_context(
        np.array([1.0, 2.0]),
        np.array([3.0]),
        np.array([4.0]),
        np.array([99.0, -99.0]),
    )

    np.testing.assert_array_equal(model.theta, theta0)
    assert model.context_size == 0
    assert base.predict_calls == 0


def test_online_update_uses_only_most_recent_completed_transitions() -> None:
    checkpoint = _checkpoint(
        state_dim=1,
        action_dim=1,
        disturbance_dim=1,
        ridge=2.0,
        window_size=2,
    )
    model = OnlineRidgeResidualLinearizer(_ZeroBase(1, 1, 1), checkpoint)
    samples = (
        (np.array([1.0]), np.array([0.0]), np.array([0.0]), np.array([1.0])),
        (np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([2.0])),
        (np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([3.0])),
    )
    for sample in samples:
        model.update_context(*sample)

    retained_features = np.stack([model.feature(*sample[:3]) for sample in samples[-2:]])
    retained_targets = np.stack([sample[3] for sample in samples[-2:]])
    expected = np.linalg.solve(
        retained_features.T @ retained_features
        + checkpoint.selected_lambda * np.eye(retained_features.shape[1]),
        retained_features.T @ retained_targets
        + checkpoint.selected_lambda * checkpoint.theta0,
    )
    np.testing.assert_allclose(model.theta, expected, rtol=0.0, atol=1e-14)
    assert model.context_size == 2


def test_validation_error_is_causal_and_lambda_uses_validation_only() -> None:
    features = np.ones((1, 2, 1))
    targets = np.full((1, 2, 1), 10.0)
    theta0 = np.zeros((1, 1))

    score = causal_one_step_rmse(
        features,
        targets,
        theta0=theta0,
        ridge=1.0,
        window_size=1,
    )
    # t=0 predicts 0, then learns theta=5; t=1 therefore predicts 5.
    assert score == pytest.approx(np.sqrt((10.0**2 + 5.0**2) / 2.0))

    selected, records = select_validation_lambda(
        features,
        targets,
        theta0=theta0,
        candidates=(100.0, 1.0),
        window_size=1,
    )
    assert selected == 1.0
    assert {record["lambda"] for record in records} == {1.0, 100.0}


def _finite_difference(model, x, u, d, group: str, epsilon: float = 1e-6):
    values = {"x": x.copy(), "u": u.copy(), "d": d.copy()}
    columns = []
    for index in range(len(values[group])):
        plus = {key: value.copy() for key, value in values.items()}
        minus = {key: value.copy() for key, value in values.items()}
        plus[group][index] += epsilon
        minus[group][index] -= epsilon
        columns.append(
            (model.predict(plus["x"], plus["u"], plus["d"])
            - model.predict(minus["x"], minus["u"], minus["d"]))
            / (2.0 * epsilon)
        )
    return np.column_stack(columns)


def test_single_and_batch_jacobians_are_analytic_and_exact() -> None:
    theta0 = np.array(
        [
            [0.2, -0.1],
            [0.3, 0.1],
            [-0.2, 0.4],
            [0.5, -0.3],
            [0.1, 0.2],
        ]
    )
    checkpoint = _checkpoint(
        state_dim=2,
        action_dim=1,
        disturbance_dim=1,
        theta0=theta0,
        x_center=np.array([1.0, -2.0, 0.5, 3.0]),
        x_scale=np.array([2.0, 4.0, 0.5, 5.0]),
        y_center=np.array([0.2, -0.4]),
        y_scale=np.array([3.0, 0.25]),
    )
    model = OnlineRidgeResidualLinearizer(_NonlinearBase(), checkpoint, n_context=0)
    x = np.array([0.8, -0.7])
    u = np.array([0.4])
    d = np.array([-0.2])

    A, B, E, c = model.linearize(x, u, d)
    np.testing.assert_allclose(A, _finite_difference(model, x, u, d, "x"), atol=2e-9)
    np.testing.assert_allclose(B, _finite_difference(model, x, u, d, "u"), atol=2e-9)
    np.testing.assert_allclose(E, _finite_difference(model, x, u, d, "d"), atol=2e-9)
    np.testing.assert_allclose(A @ x + B @ u + E @ d + c, model.predict(x, u, d))

    xs = np.stack([x, x + np.array([0.1, 0.2]), x - np.array([0.2, 0.1])])
    us = np.stack([u, u + 0.1, u - 0.2])
    ds = np.stack([d, d + 0.3, d - 0.1])
    batch = model.linearize_batch(xs, us, ds)
    for index, values in enumerate(zip(*batch)):
        expected = model.linearize(xs[index], us[index], ds[index])
        for actual_value, expected_value in zip(values, expected):
            np.testing.assert_allclose(actual_value, expected_value)


def _write_bound_sources(
    root: Path,
    *,
    include_probes: bool = True,
) -> dict[str, Path | np.ndarray]:
    rng = np.random.default_rng(402)
    fingerprint = "calibration-fingerprint-for-test"
    calibration_path = root / "calibration.json"
    calibration_path.write_text(
        json.dumps({"calibration_fingerprint": fingerprint}),
        encoding="utf-8",
    )
    calibration_sha = sha256_file(calibration_path)

    train_xi = rng.normal(size=(2, 10, 11))
    validation_xi = rng.normal(size=(2, 10, 11))
    coefficient = rng.normal(scale=0.2, size=(12, 4))
    probe_coefficient = coefficient.copy()
    probe_coefficient[5:8] += np.array([[1.0], [-0.7], [0.5]])

    def arrays(xi):
        base = rng.normal(scale=0.1, size=(*xi.shape[:2], 4))
        raw_feature = np.concatenate([np.ones((*xi.shape[:2], 1)), xi], axis=-1)
        residual = raw_feature @ coefficient + rng.normal(
            scale=0.01,
            size=(*xi.shape[:2], 4),
        )
        return base + residual, base

    train_eta, train_base = arrays(train_xi)
    validation_eta, validation_base = arrays(validation_xi)

    def probe_arrays(xi):
        plus = np.repeat(xi[:, :, None, :], 3, axis=2)
        minus = plus.copy()
        for action_index in range(3):
            plus[:, :, action_index, 4 + action_index] += 0.2
            minus[:, :, action_index, 4 + action_index] -= 0.2
        base_diff = rng.normal(scale=0.01, size=(*xi.shape[:2], 3, 4))
        feature_diff = np.concatenate(
            [np.zeros((*xi.shape[:2], 3, 1)), plus - minus],
            axis=-1,
        )
        target_diff = base_diff + feature_diff @ probe_coefficient
        return plus, minus, target_diff, base_diff

    train_probes = probe_arrays(train_xi)
    validation_probes = probe_arrays(validation_xi)
    nominal_contract = {
        "schema": "stage_aware_nominal_prior_v2",
        "calibration_fingerprint": fingerprint,
    }
    contract = {
        "schema": "policy_training_dataset_v2_stage_mean",
        "n_tasks": 2,
        "n_validation_tasks": 2,
        "n_pairs": 10,
        "dt_seconds": 900.0,
        "data_generation_seed": 17,
        "regime_seed": 29,
        "training_policies": ["exploration", "thermostat"],
        "training_policy_weights": [0.6, 0.4],
        "training_weather_seeds": [100, 101],
        "validation_weather_seeds": [10_100, 10_101],
        "transpiration": "van_henten",
        "action_dither_std_frac": 0.03,
        "action_probe_delta_frac": 0.05,
        "biological_calibration_sha256": calibration_sha,
        "biological_calibration_schema": "lettuce_biological_calibration_v2",
        "biological_active_regime_directions": ["photo", "lai"],
        "biological_latent_dimension": 2,
        "biological_latent_covariance_rank": 2,
        "nominal_prior_contract": nominal_contract,
    }
    cache_path = root / "cache.npz"
    cache_payload = {
        "contract_json": np.asarray(json.dumps(contract)),
        "train_Xi": train_xi,
        "train_Eta": train_eta,
        "train_base_eta": train_base,
        "validation_Xi": validation_xi,
        "validation_Eta": validation_eta,
        "validation_base_eta": validation_base,
    }
    if include_probes:
        for split, values in (
            ("train", train_probes),
            ("validation", validation_probes),
        ):
            for name, value in zip(
                (
                    "probe_xi_plus",
                    "probe_xi_minus",
                    "probe_target_diff",
                    "probe_base_diff",
                ),
                values,
            ):
                cache_payload[f"{split}_{name}"] = value
    np.savez_compressed(cache_path, **cache_payload)
    cache_sha = sha256_file(cache_path)

    flat_x = train_xi.reshape(-1, train_xi.shape[-1])
    flat_y = (train_eta - train_base).reshape(-1, train_eta.shape[-1])
    x_center = flat_x.mean(axis=0)
    x_scale = np.maximum(flat_x.std(axis=0), 1e-6)
    y_center = flat_y.mean(axis=0)
    y_scale = np.maximum(flat_y.std(axis=0), 1e-6)
    transformer_path = root / "selected_transformer.pt"
    torch.save(
        {
            "x_center": x_center,
            "x_scale": x_scale,
            "y_center": y_center,
            "y_scale": y_scale,
            "training_metadata": {
                "data_source": "synthetic_van_henten",
                "normalization": "center_std_v1",
                "target_representation": "physics_residual_v1",
                "surrogate_mode": "physics_residual",
                "context_protocol": "chronological_variable_0_to_n",
                "dt_seconds": contract["dt_seconds"],
                "n_tasks": contract["n_tasks"],
                "n_validation_tasks": contract["n_validation_tasks"],
                "n_pairs": contract["n_pairs"],
                "data_generation_seed": contract["data_generation_seed"],
                "regime_seed": contract["regime_seed"],
                "training_policies": contract["training_policies"],
                "training_policy_weights": contract["training_policy_weights"],
                "training_weather_seeds": contract["training_weather_seeds"],
                "validation_weather_seeds": contract["validation_weather_seeds"],
                "transpiration": contract["transpiration"],
                "action_dither_std_frac": contract["action_dither_std_frac"],
                "action_probe_delta_frac": contract["action_probe_delta_frac"],
                "action_sensitivity_loss_weight": ACTION_SENSITIVITY_LOSS_WEIGHT,
                "dataset_cache_sha256": cache_sha,
                "biological_calibration_sha256": calibration_sha,
                "biological_calibration_fingerprint": fingerprint,
                "biological_calibration_schema": contract[
                    "biological_calibration_schema"
                ],
                "biological_active_regime_directions": contract[
                    "biological_active_regime_directions"
                ],
                "biological_latent_dimension": contract[
                    "biological_latent_dimension"
                ],
                "biological_latent_covariance_rank": contract[
                    "biological_latent_covariance_rank"
                ],
                "nominal_prior_contract": nominal_contract,
                "seed": 2,
            },
        },
        transformer_path,
    )
    transformer_sha = sha256_file(transformer_path)
    manifest_path = root / "training_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "checkpoint_hash_algorithm": "sha256",
                "selection_verified": True,
                "selection_verification": (
                    "minimum_validation_total_loss_and_primary_byte_identity"
                ),
                "manifest_finalizer_checkpoint_mutation_performed": False,
                "selected_seed": 2,
                "selected_checkpoint_sha256": transformer_sha,
                "primary_checkpoint_sha256": transformer_sha,
            }
        ),
        encoding="utf-8",
    )
    return {
        "dataset_cache": cache_path,
        "calibration": calibration_path,
        "transformer_checkpoint": transformer_path,
        "training_manifest": manifest_path,
        "train_xi": train_xi,
        "train_eta": train_eta,
        "train_base": train_base,
        "train_probe_xi_plus": train_probes[0],
        "train_probe_xi_minus": train_probes[1],
        "train_probe_target_diff": train_probes[2],
        "train_probe_base_diff": train_probes[3],
        "x_center": x_center,
        "x_scale": x_scale,
        "y_center": y_center,
        "y_scale": y_scale,
    }


def test_fit_uses_all_training_transitions_and_strictly_binds_sources(tmp_path) -> None:
    sources = _write_bound_sources(tmp_path)
    output = tmp_path / "online_ridge.npz"
    checkpoint = fit_online_ridge_checkpoint(
        dataset_cache_path=sources["dataset_cache"],
        calibration_path=sources["calibration"],
        transformer_checkpoint_path=sources["transformer_checkpoint"],
        training_manifest_path=sources["training_manifest"],
        output_path=output,
        lambda_candidates=(0.1, 1.0),
        window_size=3,
    )

    train_xi = sources["train_xi"]
    normalized_x = (train_xi - sources["x_center"]) / sources["x_scale"]
    features = np.concatenate(
        [np.ones((*normalized_x.shape[:2], 1)), normalized_x],
        axis=-1,
    ).reshape(-1, 12)
    normalized_y = (
        sources["train_eta"] - sources["train_base"] - sources["y_center"]
    ) / sources["y_scale"]
    transition_only_theta0 = np.linalg.lstsq(
        features,
        normalized_y.reshape(-1, 4),
        rcond=None,
    )[0]
    probe_plus = sources["train_probe_xi_plus"]
    probe_minus = sources["train_probe_xi_minus"]
    probe_feature_diff = (probe_plus - probe_minus) / sources["x_scale"]
    probe_feature_diff = np.concatenate(
        [np.zeros((*probe_feature_diff.shape[:-1], 1)), probe_feature_diff],
        axis=-1,
    ).reshape(-1, 12)
    probe_target = (
        sources["train_probe_target_diff"] - sources["train_probe_base_diff"]
    ) / sources["y_scale"]
    row_scale = np.sqrt(ACTION_SENSITIVITY_LOSS_WEIGHT)
    expected_theta0 = np.linalg.lstsq(
        np.concatenate([features, row_scale * probe_feature_diff]),
        np.concatenate(
            [normalized_y.reshape(-1, 4), row_scale * probe_target.reshape(-1, 4)]
        ),
        rcond=None,
    )[0]
    np.testing.assert_allclose(checkpoint.theta0, expected_theta0, rtol=0.0, atol=1e-12)
    assert not np.allclose(checkpoint.theta0, transition_only_theta0)
    assert checkpoint.metadata["theta0_fit"]["n_transitions"] == 20
    assert checkpoint.metadata["theta0_fit"]["n_probe_difference_equations"] == 60
    assert checkpoint.metadata["theta0_fit"][
        "theta_change_from_transition_only_frobenius"
    ] > 0.0
    assert checkpoint.metadata["offline_fit_protocol"] == ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL
    assert checkpoint.metadata["action_sensitivity_loss_weight"] == 0.1
    assert checkpoint.metadata["lambda_uses_probe_targets"] is False
    assert checkpoint.metadata["online_probe_access"] is False
    assert checkpoint.metadata["probe_supervision"] == {
        "source": "policy_cache_counterfactual_action_probes",
        "target": "(probe_target_diff-probe_base_diff)/y_scale",
        "intercept_difference": 0.0,
        "difference_row_scale": pytest.approx(np.sqrt(0.1)),
        "weight_interpretation": (
            "per_probe_equation_loss_weight_from_selected_transformer; "
            "not_adjusted_for_random_training_batch_exposure"
        ),
        "train_transition_equations": 20,
        "train_probe_difference_equations": 60,
        "validation_transition_equations": 20,
        "validation_probe_difference_equations": 60,
    }
    assert checkpoint.metadata["validation_tasks"] == 2
    assert set(checkpoint.metadata["sources"]) == {
        "dataset_cache",
        "calibration",
        "transformer_checkpoint",
        "training_manifest",
    }
    loaded = load_online_ridge_checkpoint(output)
    np.testing.assert_array_equal(loaded.x_center, sources["x_center"])

    calibration_path = sources["calibration"]
    calibration_path.write_text(
        calibration_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="calibration.*SHA-256 mismatch"):
        load_online_ridge_checkpoint(output)


def test_fit_fails_fast_when_policy_cache_lacks_probe_arrays(tmp_path) -> None:
    sources = _write_bound_sources(tmp_path, include_probes=False)
    with pytest.raises(ValueError, match="policy cache is missing arrays.*probe"):
        fit_online_ridge_checkpoint(
            dataset_cache_path=sources["dataset_cache"],
            calibration_path=sources["calibration"],
            transformer_checkpoint_path=sources["transformer_checkpoint"],
            training_manifest_path=sources["training_manifest"],
            output_path=tmp_path / "should_not_exist.npz",
            lambda_candidates=(0.1,),
            window_size=3,
        )


def test_fit_rejects_unfinalized_manifest_and_cache_training_mismatch(tmp_path) -> None:
    unfinalized = tmp_path / "unfinalized"
    unfinalized.mkdir()
    sources = _write_bound_sources(unfinalized)
    manifest_path = sources["training_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not finalized and immutable"):
        fit_online_ridge_checkpoint(
            dataset_cache_path=sources["dataset_cache"],
            calibration_path=sources["calibration"],
            transformer_checkpoint_path=sources["transformer_checkpoint"],
            training_manifest_path=manifest_path,
            output_path=unfinalized / "ridge.npz",
            lambda_candidates=(0.1,),
            window_size=3,
        )


def test_fit_rejects_nominal_contract_mismatch_and_wrong_probe_weight(tmp_path) -> None:
    for case in ("nominal_contract", "probe_weight"):
        root = tmp_path / case
        root.mkdir()
        sources = _write_bound_sources(root)
        transformer_path = sources["transformer_checkpoint"]
        transformer = torch.load(transformer_path, map_location="cpu", weights_only=False)
        if case == "nominal_contract":
            transformer["training_metadata"]["nominal_prior_contract"] = {
                "schema": "wrong"
            }
            expected = "data-generation contract differs"
        else:
            transformer["training_metadata"]["action_sensitivity_loss_weight"] = 0.05
            expected = "action_sensitivity_loss_weight must be 0.1"
        torch.save(transformer, transformer_path)
        transformer_sha = sha256_file(transformer_path)
        manifest_path = sources["training_manifest"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["selected_checkpoint_sha256"] = transformer_sha
        manifest["primary_checkpoint_sha256"] = transformer_sha
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match=expected):
            fit_online_ridge_checkpoint(
                dataset_cache_path=sources["dataset_cache"],
                calibration_path=sources["calibration"],
                transformer_checkpoint_path=transformer_path,
                training_manifest_path=manifest_path,
                output_path=root / "ridge.npz",
                lambda_candidates=(0.1,),
                window_size=3,
            )


def test_fit_rejects_cache_array_dimensions_that_disagree_with_contract(tmp_path) -> None:
    sources = _write_bound_sources(tmp_path)
    cache_path = sources["dataset_cache"]
    with np.load(cache_path, allow_pickle=False) as archive:
        payload = {name: np.asarray(archive[name]) for name in archive.files}
    contract = json.loads(str(payload["contract_json"].item()))
    contract["n_tasks"] = 3
    payload["contract_json"] = np.asarray(json.dumps(contract))
    np.savez_compressed(cache_path, **payload)
    with pytest.raises(ValueError, match="array dimensions differ from contract"):
        fit_online_ridge_checkpoint(
            dataset_cache_path=cache_path,
            calibration_path=sources["calibration"],
            transformer_checkpoint_path=sources["transformer_checkpoint"],
            training_manifest_path=sources["training_manifest"],
            output_path=tmp_path / "ridge.npz",
            lambda_candidates=(0.1,),
            window_size=3,
        )



def test_fit_rejects_cache_training_field_mismatch(tmp_path) -> None:
    mismatched = tmp_path / "mismatched"
    mismatched.mkdir()
    sources = _write_bound_sources(mismatched)
    transformer_path = sources["transformer_checkpoint"]
    transformer = torch.load(transformer_path, map_location="cpu", weights_only=False)
    transformer["training_metadata"]["dt_seconds"] = 600.0
    torch.save(transformer, transformer_path)
    transformer_sha = sha256_file(transformer_path)
    manifest_path = sources["training_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selected_checkpoint_sha256"] = transformer_sha
    manifest["primary_checkpoint_sha256"] = transformer_sha
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="data-generation contract differs"):
        fit_online_ridge_checkpoint(
            dataset_cache_path=sources["dataset_cache"],
            calibration_path=sources["calibration"],
            transformer_checkpoint_path=transformer_path,
            training_manifest_path=manifest_path,
            output_path=mismatched / "ridge.npz",
            lambda_candidates=(0.1,),
            window_size=3,
        )
