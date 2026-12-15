"""Fit the matched online-ridge residual checkpoint from the v4 policy cache.

``theta0`` uses every synthetic training transition and every counterfactual
action-difference probe from the same policy cache used by the transformer.
The sole deployment hyperparameter, the ridge strength towards ``theta0``, is
selected only on the ordinary synthetic validation transitions by causal
one-step prediction: each transition is predicted before that transition is
appended to the recent window.  Validation probes never enter lambda selection,
and deployment never receives probe or future-response supervision.

The resulting NPZ is byte-bound to the policy cache, biological calibration,
selected transformer checkpoint, and multiseed training manifest.  The default
loader rechecks all four identities before the model can be used.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as ``scripts.fit_online_ridge_baseline``
    from scripts import _bootstrap  # noqa: F401

import numpy as np
import torch

from algorithm.online_ridge import (
    ACTION_SENSITIVITY_LOSS_WEIGHT,
    ONLINE_RIDGE_FEATURE_SCHEMA,
    ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL,
    ONLINE_RIDGE_SCHEMA,
    ONLINE_RIDGE_SELECTION_PROTOCOL,
    OnlineRidgeCheckpoint,
    load_probe_matched_policy_cache,
    load_online_ridge_checkpoint,
    save_online_ridge_checkpoint,
    sha256_file,
    validate_finalized_training_manifest,
    validate_transformer_cache_contract,
)


DEFAULT_LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def _absolute(path: str | Path, root: Path) -> Path:
    path = Path(path).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _lambda_list(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("lambdas must be comma-separated numbers") from exc
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("lambdas must be a non-empty unique list")
    if any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise argparse.ArgumentTypeError("every lambda must be finite and positive")
    return values


def _load_policy_cache(path: Path) -> dict:
    return load_probe_matched_policy_cache(path)


def _feature_matrix(xi: np.ndarray, x_center: np.ndarray, x_scale: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    normalized = (xi - x_center) / x_scale
    return np.concatenate([np.ones((*normalized.shape[:-1], 1)), normalized], axis=-1)


def _normalized_residual(
    eta: np.ndarray,
    base_eta: np.ndarray,
    y_center: np.ndarray,
    y_scale: np.ndarray,
) -> np.ndarray:
    return (np.asarray(eta) - np.asarray(base_eta) - y_center) / y_scale


def fit_global_theta0(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    probe_features_plus: np.ndarray,
    probe_features_minus: np.ndarray,
    probe_targets: np.ndarray,
    action_sensitivity_loss_weight: float,
) -> tuple[np.ndarray, dict]:
    """Fit ``theta0`` to ordinary transitions plus weighted probe differences."""

    transition_design = np.asarray(features, dtype=float).reshape(
        -1, features.shape[-1]
    )
    transition_response = np.asarray(targets, dtype=float).reshape(
        -1, targets.shape[-1]
    )
    probe_plus = np.asarray(probe_features_plus, dtype=float)
    probe_minus = np.asarray(probe_features_minus, dtype=float)
    probe_response = np.asarray(probe_targets, dtype=float).reshape(
        -1, probe_targets.shape[-1]
    )
    if probe_plus.shape != probe_minus.shape:
        raise ValueError("theta0 probe plus/minus feature arrays must align")
    probe_design = (probe_plus - probe_minus).reshape(-1, probe_plus.shape[-1])
    if (
        len(transition_design) != len(transition_response)
        or len(transition_design) == 0
        or len(probe_design) != len(probe_response)
        or len(probe_design) == 0
        or transition_design.shape[1] != probe_design.shape[1]
        or transition_response.shape[1] != probe_response.shape[1]
    ):
        raise ValueError("theta0 fitting requires aligned non-empty transition and probe rows")
    weight = float(action_sensitivity_loss_weight)
    if not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("action-sensitivity loss weight must be finite and positive")
    row_scale = float(np.sqrt(weight))
    design = np.concatenate([transition_design, row_scale * probe_design], axis=0)
    response = np.concatenate(
        [transition_response, row_scale * probe_response],
        axis=0,
    )
    theta0, _, rank, singular_values = np.linalg.lstsq(design, response, rcond=None)
    if rank != design.shape[1]:
        raise ValueError(
            "combined transition/probe training design is rank deficient: "
            f"rank={rank}, columns={design.shape[1]}"
        )
    if not np.all(np.isfinite(theta0)):
        raise ValueError("theta0 fit produced non-finite coefficients")
    condition = float(singular_values[0] / singular_values[-1])
    transition_error = transition_design @ theta0 - transition_response
    probe_error = probe_design @ theta0 - probe_response
    weighted_error = design @ theta0 - response
    transition_only_theta, _, transition_rank, _ = np.linalg.lstsq(
        transition_design,
        transition_response,
        rcond=None,
    )
    return theta0, {
        "n_transitions": int(len(transition_design)),
        "n_transition_equations": int(len(transition_design)),
        "n_probe_difference_equations": int(len(probe_design)),
        "n_transition_scalar_equations": int(transition_error.size),
        "n_probe_difference_scalar_equations": int(probe_error.size),
        "feature_rank": int(rank),
        "transition_only_feature_rank": int(transition_rank),
        "feature_condition_number": condition,
        "ordinary_transition_normalized_rmse": float(
            np.sqrt(np.mean(transition_error**2))
        ),
        "probe_difference_normalized_rmse": float(np.sqrt(np.mean(probe_error**2))),
        "weighted_joint_normalized_rmse": float(
            np.sqrt(np.mean(weighted_error**2))
        ),
        "theta_change_from_transition_only_frobenius": float(
            np.linalg.norm(theta0 - transition_only_theta)
        ),
        "action_sensitivity_loss_weight": weight,
        "probe_difference_row_scale": row_scale,
        "probe_intercept_difference": 0.0,
        "fit": "weighted_ols_transitions_plus_counterfactual_action_differences",
    }


def solve_recent_ridge(
    features: Iterable[np.ndarray],
    targets: Iterable[np.ndarray],
    *,
    theta0: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Solve the recent-window ridge update around ``theta0``."""

    feature_list = list(features)
    target_list = list(targets)
    if not feature_list:
        return np.asarray(theta0, dtype=float).copy()
    design = np.stack(feature_list)
    response = np.stack(target_list)
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    rhs = design.T @ response + ridge * theta0
    theta = np.linalg.solve(gram, rhs)
    if not np.all(np.isfinite(theta)):
        raise ValueError("causal validation ridge update became non-finite")
    return theta


def causal_one_step_rmse(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    theta0: np.ndarray,
    ridge: float,
    window_size: int,
) -> float:
    """Evaluate validation transitions before assimilating each current target."""

    if features.ndim != 3 or targets.ndim != 3 or features.shape[:2] != targets.shape[:2]:
        raise ValueError("causal validation expects aligned task-by-time arrays")
    squared_error = 0.0
    n_values = 0
    for task_features, task_targets in zip(features, targets):
        recent_features: deque[np.ndarray] = deque(maxlen=window_size)
        recent_targets: deque[np.ndarray] = deque(maxlen=window_size)
        theta = np.asarray(theta0, dtype=float).copy()
        for feature, target in zip(task_features, task_targets):
            # Causal order is deliberate: predict before the current response is appended.
            error = feature @ theta - target
            squared_error += float(error @ error)
            n_values += int(error.size)
            recent_features.append(feature)
            recent_targets.append(target)
            theta = solve_recent_ridge(
                recent_features,
                recent_targets,
                theta0=theta0,
                ridge=ridge,
            )
    if n_values == 0:
        raise ValueError("causal validation contains no target values")
    return float(np.sqrt(squared_error / n_values))


def select_validation_lambda(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    theta0: np.ndarray,
    candidates: Iterable[float],
    window_size: int,
) -> tuple[float, list[dict]]:
    """Select the ridge strength solely by causal synthetic-validation error."""

    values = tuple(float(value) for value in candidates)
    if not values or len(values) != len(set(values)):
        raise ValueError("lambda candidates must be non-empty and unique")
    if any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("lambda candidates must be finite and positive")
    records = [
        {
            "lambda": value,
            "causal_one_step_normalized_rmse": causal_one_step_rmse(
                features,
                targets,
                theta0=theta0,
                ridge=value,
                window_size=window_size,
            ),
        }
        for value in values
    ]
    selected = min(
        records,
        key=lambda item: (item["causal_one_step_normalized_rmse"], item["lambda"]),
    )["lambda"]
    return float(selected), records


def _validate_bound_inputs(
    *,
    cache_path: Path,
    calibration_path: Path,
    transformer_checkpoint_path: Path,
    training_manifest_path: Path,
    cache_contract: dict,
) -> tuple[dict, dict, dict[str, str]]:
    hashes = {
        "dataset_cache": sha256_file(cache_path),
        "calibration": sha256_file(calibration_path),
        "transformer_checkpoint": sha256_file(transformer_checkpoint_path),
        "training_manifest": sha256_file(training_manifest_path),
    }
    manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    validate_finalized_training_manifest(
        manifest,
        transformer_sha256=hashes["transformer_checkpoint"],
    )
    payload = torch.load(
        transformer_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    training = payload.get("training_metadata")
    if not isinstance(training, dict):
        raise ValueError("selected transformer checkpoint lacks training_metadata")
    contract = {
        "data_source": "synthetic_van_henten",
        "normalization": "center_std_v1",
        "target_representation": "physics_residual_v1",
        "surrogate_mode": "physics_residual",
        "context_protocol": "chronological_variable_0_to_n",
    }
    for key, expected in contract.items():
        if training.get(key) != expected:
            raise ValueError(
                f"selected transformer {key}={training.get(key)!r}; expected {expected!r}"
            )
    try:
        action_weight = float(training.get("action_sensitivity_loss_weight"))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "selected transformer lacks a valid action_sensitivity_loss_weight"
        ) from exc
    if action_weight != ACTION_SENSITIVITY_LOSS_WEIGHT:
        raise ValueError(
            "selected transformer action_sensitivity_loss_weight must be "
            f"{ACTION_SENSITIVITY_LOSS_WEIGHT}, got {action_weight}"
        )
    validate_transformer_cache_contract(training, cache_contract)
    if training.get("dataset_cache_sha256") != hashes["dataset_cache"]:
        raise ValueError("selected transformer checkpoint is bound to a different policy cache")
    if training.get("biological_calibration_sha256") != hashes["calibration"]:
        raise ValueError("selected transformer checkpoint is bound to a different calibration")
    if int(training.get("seed", -1)) != int(manifest.get("selected_seed", -2)):
        raise ValueError("selected transformer seed differs from the training manifest")

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    calibration_fingerprint = calibration.get("calibration_fingerprint")
    if calibration_fingerprint != training.get("biological_calibration_fingerprint"):
        raise ValueError("calibration fingerprint differs from transformer training metadata")
    return payload, manifest, hashes


def fit_online_ridge_checkpoint(
    *,
    dataset_cache_path: str | Path,
    calibration_path: str | Path,
    transformer_checkpoint_path: str | Path,
    training_manifest_path: str | Path,
    output_path: str | Path,
    lambda_candidates: Iterable[float] = DEFAULT_LAMBDAS,
    window_size: int = 128,
) -> OnlineRidgeCheckpoint:
    """Fit, serialize, reload, and fully verify the online-ridge checkpoint."""

    paths = {
        "dataset_cache": Path(dataset_cache_path).expanduser().resolve(),
        "calibration": Path(calibration_path).expanduser().resolve(),
        "transformer_checkpoint": Path(transformer_checkpoint_path).expanduser().resolve(),
        "training_manifest": Path(training_manifest_path).expanduser().resolve(),
    }
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"required {key} source is missing: {path}")
    if isinstance(window_size, bool) or int(window_size) <= 0:
        raise ValueError("window_size must be a positive integer")
    window_size = int(window_size)

    cache = _load_policy_cache(paths["dataset_cache"])
    payload, manifest, hashes = _validate_bound_inputs(
        cache_path=paths["dataset_cache"],
        calibration_path=paths["calibration"],
        transformer_checkpoint_path=paths["transformer_checkpoint"],
        training_manifest_path=paths["training_manifest"],
        cache_contract=cache["contract"],
    )
    training = payload["training_metadata"]
    cache_contract = cache["contract"]
    if cache_contract.get("biological_calibration_sha256") != hashes["calibration"]:
        raise ValueError("policy cache contract is bound to a different calibration")
    nominal_contract = cache_contract.get("nominal_prior_contract") or {}
    calibration_fingerprint = training["biological_calibration_fingerprint"]
    if nominal_contract.get("calibration_fingerprint") != calibration_fingerprint:
        raise ValueError("policy cache nominal prior differs from transformer calibration")

    x_center = np.asarray(payload["x_center"], dtype=float)
    x_scale = np.asarray(payload["x_scale"], dtype=float)
    y_center = np.asarray(payload["y_center"], dtype=float)
    y_scale = np.asarray(payload["y_scale"], dtype=float)
    train_targets_physical = cache["train_eta"] - cache["train_base_eta"]
    recomputed = (
        cache["train_xi"].reshape(-1, cache["train_xi"].shape[-1]).mean(axis=0),
        np.maximum(
            cache["train_xi"].reshape(-1, cache["train_xi"].shape[-1]).std(axis=0),
            1e-6,
        ),
        train_targets_physical.reshape(-1, train_targets_physical.shape[-1]).mean(axis=0),
        np.maximum(
            train_targets_physical.reshape(-1, train_targets_physical.shape[-1]).std(axis=0),
            1e-6,
        ),
    )
    for name, checkpoint_value, cache_value in zip(
        ("x_center", "x_scale", "y_center", "y_scale"),
        (x_center, x_scale, y_center, y_scale),
        recomputed,
    ):
        if not np.allclose(checkpoint_value, cache_value, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"selected transformer {name} differs from v4 policy-cache normalization"
            )

    state_dim = int(cache["train_eta"].shape[-1])
    action_dim = 3
    disturbance_dim = int(cache["train_xi"].shape[-1] - state_dim - action_dim)
    if (state_dim, action_dim, disturbance_dim) != (4, 3, 4):
        raise ValueError(
            "online ridge greenhouse contract requires state/action/disturbance dimensions "
            f"(4, 3, 4), got {(state_dim, action_dim, disturbance_dim)}"
        )
    train_features = _feature_matrix(cache["train_xi"], x_center, x_scale)
    train_targets = _normalized_residual(
        cache["train_eta"], cache["train_base_eta"], y_center, y_scale
    )
    train_probe_features_plus = _feature_matrix(
        cache["train_probe_xi_plus"], x_center, x_scale
    )
    train_probe_features_minus = _feature_matrix(
        cache["train_probe_xi_minus"], x_center, x_scale
    )
    train_probe_targets = (
        cache["train_probe_target_diff"] - cache["train_probe_base_diff"]
    ) / y_scale
    action_weight = float(training["action_sensitivity_loss_weight"])
    theta0, theta0_fit = fit_global_theta0(
        train_features,
        train_targets,
        probe_features_plus=train_probe_features_plus,
        probe_features_minus=train_probe_features_minus,
        probe_targets=train_probe_targets,
        action_sensitivity_loss_weight=action_weight,
    )

    validation_features = _feature_matrix(cache["validation_xi"], x_center, x_scale)
    validation_targets = _normalized_residual(
        cache["validation_eta"],
        cache["validation_base_eta"],
        y_center,
        y_scale,
    )
    selected_lambda, validation_records = select_validation_lambda(
        validation_features,
        validation_targets,
        theta0=theta0,
        candidates=lambda_candidates,
        window_size=window_size,
    )
    metadata = {
        "schema": ONLINE_RIDGE_SCHEMA,
        "feature_schema": ONLINE_RIDGE_FEATURE_SCHEMA,
        "lambda_selection_protocol": ONLINE_RIDGE_SELECTION_PROTOCOL,
        "offline_fit_protocol": ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL,
        "action_sensitivity_loss_weight": action_weight,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_policy": "most_recent_completed_transitions_only",
        "zero_context_policy": "theta0_exact",
        "online_probe_access": False,
        "lambda_uses_probe_targets": False,
        "probe_supervision": {
            "source": "policy_cache_counterfactual_action_probes",
            "target": "(probe_target_diff-probe_base_diff)/y_scale",
            "intercept_difference": 0.0,
            "difference_row_scale": float(np.sqrt(action_weight)),
            "weight_interpretation": (
                "per_probe_equation_loss_weight_from_selected_transformer; "
                "not_adjusted_for_random_training_batch_exposure"
            ),
            "train_transition_equations": cache["probe_summary"]["train"][
                "transitions"
            ],
            "train_probe_difference_equations": cache["probe_summary"]["train"][
                "probe_equations"
            ],
            "validation_transition_equations": cache["probe_summary"]["validation"][
                "transitions"
            ],
            "validation_probe_difference_equations": cache["probe_summary"][
                "validation"
            ]["probe_equations"],
        },
        "theta0_fit": theta0_fit,
        "lambda_candidates": validation_records,
        "selected_lambda": selected_lambda,
        "validation_tasks": int(validation_features.shape[0]),
        "validation_transitions": int(np.prod(validation_features.shape[:2])),
        "validation_target_scaling": "selected_transformer_training_residual_center_std",
        "lambda_selection_inputs": "validation_completed_transitions_only_preupdate",
        "calibration_fingerprint": calibration_fingerprint,
        "selected_transformer_seed": int(manifest["selected_seed"]),
        "cache_contract": cache_contract,
        "sources": {
            key: {"path": str(paths[key]), "sha256": hashes[key]}
            for key in (
                "dataset_cache",
                "calibration",
                "transformer_checkpoint",
                "training_manifest",
            )
        },
    }
    checkpoint = OnlineRidgeCheckpoint(
        theta0=theta0,
        x_center=x_center,
        x_scale=x_scale,
        y_center=y_center,
        y_scale=y_scale,
        selected_lambda=selected_lambda,
        window_size=window_size,
        state_dim=state_dim,
        action_dim=action_dim,
        disturbance_dim=disturbance_dim,
        metadata=metadata,
    )
    output_path = Path(output_path).expanduser().resolve()
    save_online_ridge_checkpoint(checkpoint, output_path)
    # Reload through the public, strict path so the fitting command cannot report
    # success for an artifact that a runner would later reject.
    return load_online_ridge_checkpoint(output_path, verify_sources=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-cache",
        default="results/icl_hybrid_v4/policy_training_dataset_v2_stage_mean.npz",
    )
    parser.add_argument(
        "--calibration",
        default="results/calibration/lettuce_biology_v3/calibration.json",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        default="results/icl_hybrid_v4/icl_surrogate.pt",
    )
    parser.add_argument(
        "--training-manifest",
        default="results/icl_hybrid_v4/training_manifest.json",
    )
    parser.add_argument(
        "--out",
        default="results/online_ridge_v1/online_ridge_residual.npz",
    )
    parser.add_argument("--lambdas", type=_lambda_list, default=DEFAULT_LAMBDAS)
    parser.add_argument("--window-size", type=int, default=128)
    args = parser.parse_args()
    checkpoint = fit_online_ridge_checkpoint(
        dataset_cache_path=_absolute(args.dataset_cache, root),
        calibration_path=_absolute(args.calibration, root),
        transformer_checkpoint_path=_absolute(args.transformer_checkpoint, root),
        training_manifest_path=_absolute(args.training_manifest, root),
        output_path=_absolute(args.out, root),
        lambda_candidates=args.lambdas,
        window_size=args.window_size,
    )
    print(
        json.dumps(
            {
                "saved": str(_absolute(args.out, root)),
                "selected_lambda": checkpoint.selected_lambda,
                "window_size": checkpoint.window_size,
                "theta0_training_transitions": checkpoint.metadata["theta0_fit"][
                    "n_transitions"
                ],
                "theta0_probe_difference_equations": checkpoint.metadata["theta0_fit"][
                    "n_probe_difference_equations"
                ],
                "action_sensitivity_loss_weight": checkpoint.metadata[
                    "action_sensitivity_loss_weight"
                ],
                "sources": checkpoint.metadata["sources"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
