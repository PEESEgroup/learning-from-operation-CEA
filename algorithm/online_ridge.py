"""Causal sliding-window ridge residual model for the greenhouse MPC.

The model is deliberately small and auditable.  A global affine residual prior
``theta0`` is fitted offline from the same cached trajectories *and the same
counterfactual action probes* used to train the transformer.  Deployment then
refits that affine residual to only the most recent *completed* transitions,
with a ridge penalty towards ``theta0``.  The probes are offline supervision
only; no counterfactual or future response is available to the online update.
No parameter covariance is exposed as a control-constraint margin: callers
keep the same independently declared MPC margin used by the ICL controller.

The public runner-facing API is::

    checkpoint = load_online_ridge_checkpoint("online_ridge_checkpoint.npz")
    linearizer = OnlineRidgeResidualLinearizer(
        stage_aware_nominal,
        checkpoint,
        n_context=128,
    )

``OnlineRidgeResidualLinearizer`` implements the same ``predict``, ``linearize``,
``linearize_batch``, ``set_progress``, and ``update_context`` interface as the
ICL surrogate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np


ONLINE_RIDGE_SCHEMA = "online_ridge_physics_residual_probe_matched_v2"
ONLINE_RIDGE_FEATURE_SCHEMA = (
    "intercept_plus_center_std_xi_with_counterfactual_action_differences_v2"
)
ONLINE_RIDGE_SELECTION_PROTOCOL = (
    "probe_matched_theta0_then_synthetic_validation_causal_one_step_preupdate_v2"
)
ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL = (
    "training_transitions_plus_counterfactual_action_difference_probes_v1"
)
ACTION_SENSITIVITY_LOSS_WEIGHT = 0.1
POLICY_CACHE_SCHEMA = "policy_training_dataset_v2_stage_mean"
REQUIRED_SOURCE_KEYS = (
    "dataset_cache",
    "calibration",
    "transformer_checkpoint",
    "training_manifest",
)

_CACHE_ARRAY_NAMES = {
    "contract": "contract_json",
    "train_xi": "train_Xi",
    "train_eta": "train_Eta",
    "train_base_eta": "train_base_eta",
    "train_probe_xi_plus": "train_probe_xi_plus",
    "train_probe_xi_minus": "train_probe_xi_minus",
    "train_probe_target_diff": "train_probe_target_diff",
    "train_probe_base_diff": "train_probe_base_diff",
    "validation_xi": "validation_Xi",
    "validation_eta": "validation_Eta",
    "validation_base_eta": "validation_base_eta",
    "validation_probe_xi_plus": "validation_probe_xi_plus",
    "validation_probe_xi_minus": "validation_probe_xi_minus",
    "validation_probe_target_diff": "validation_probe_target_diff",
    "validation_probe_base_diff": "validation_probe_base_diff",
}

_CACHE_TRAINING_CONTRACT_FIELDS = (
    "n_tasks",
    "n_validation_tasks",
    "n_pairs",
    "dt_seconds",
    "data_generation_seed",
    "regime_seed",
    "training_policies",
    "training_policy_weights",
    "training_weather_seeds",
    "validation_weather_seeds",
    "transpiration",
    "action_dither_std_frac",
    "action_probe_delta_frac",
    "biological_calibration_sha256",
    "biological_calibration_schema",
    "biological_active_regime_directions",
    "biological_latent_dimension",
    "biological_latent_covariance_rank",
    "nominal_prior_contract",
)


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for ``path``."""

    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probe_split_summary(payload: Mapping[str, Any], split: str) -> dict[str, int]:
    """Validate one policy-cache split, including counterfactual probe geometry."""

    xi = np.asarray(payload[f"{split}_xi"], dtype=float)
    eta = np.asarray(payload[f"{split}_eta"], dtype=float)
    base = np.asarray(payload[f"{split}_base_eta"], dtype=float)
    plus = np.asarray(payload[f"{split}_probe_xi_plus"], dtype=float)
    minus = np.asarray(payload[f"{split}_probe_xi_minus"], dtype=float)
    target_diff = np.asarray(payload[f"{split}_probe_target_diff"], dtype=float)
    base_diff = np.asarray(payload[f"{split}_probe_base_diff"], dtype=float)
    arrays = (xi, eta, base, plus, minus, target_diff, base_diff)
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ValueError(f"policy cache {split} arrays contain non-finite values")
    if xi.ndim != 3 or eta.ndim != 3 or eta.shape != base.shape:
        raise ValueError(f"policy cache {split} transition arrays have incompatible shapes")
    if not xi.size or not eta.size or xi.shape[:2] != eta.shape[:2]:
        raise ValueError(f"policy cache {split} transitions are empty or misaligned")
    if plus.ndim != 4 or plus.shape != minus.shape:
        raise ValueError(f"policy cache {split} probe regressors have incompatible shapes")
    if target_diff.ndim != 4 or target_diff.shape != base_diff.shape:
        raise ValueError(f"policy cache {split} probe targets have incompatible shapes")
    if plus.shape[:2] != xi.shape[:2] or plus.shape[-1] != xi.shape[-1]:
        raise ValueError(f"policy cache {split} probe regressors do not align with Xi")
    if target_diff.shape[:3] != plus.shape[:3] or target_diff.shape[-1] != eta.shape[-1]:
        raise ValueError(f"policy cache {split} probe targets do not align with probes")

    state_dim = int(eta.shape[-1])
    action_dim = int(plus.shape[2])
    input_dim = int(xi.shape[-1])
    disturbance_dim = input_dim - state_dim - action_dim
    if min(state_dim, action_dim, disturbance_dim) <= 0:
        raise ValueError(f"policy cache {split} probe dimensions are invalid")
    action_start = state_dim
    action_end = action_start + action_dim
    tolerance = 1e-12
    for action_index in range(action_dim):
        feature_index = action_start + action_index
        unchanged = np.ones(input_dim, dtype=bool)
        unchanged[feature_index] = False
        if not np.allclose(
            plus[:, :, action_index, unchanged],
            xi[:, :, unchanged],
            rtol=0.0,
            atol=tolerance,
        ) or not np.allclose(
            minus[:, :, action_index, unchanged],
            xi[:, :, unchanged],
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(
                f"policy cache {split} probe {action_index} changes non-probed features"
            )
        plus_action = plus[:, :, action_index, feature_index]
        minus_action = minus[:, :, action_index, feature_index]
        logged_action = xi[:, :, feature_index]
        if np.any(plus_action - minus_action <= tolerance):
            raise ValueError(f"policy cache {split} probe action differences must be positive")
        if np.any(plus_action + tolerance < logged_action) or np.any(
            minus_action - tolerance > logged_action
        ):
            raise ValueError(
                f"policy cache {split} logged action is outside its probe interval"
            )
    return {
        "tasks": int(xi.shape[0]),
        "transitions": int(np.prod(xi.shape[:2])),
        "probe_equations": int(np.prod(plus.shape[:3])),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "disturbance_dim": disturbance_dim,
        "action_start": action_start,
        "action_end": action_end,
    }


def load_probe_matched_policy_cache(path: str | Path) -> dict[str, Any]:
    """Load and strictly validate both transition and probe arrays from a cache."""

    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as archive:
        missing = set(_CACHE_ARRAY_NAMES.values()) - set(archive.files)
        if missing:
            raise ValueError(f"policy cache is missing arrays: {sorted(missing)}")
        payload: dict[str, Any] = {}
        for internal, stored in _CACHE_ARRAY_NAMES.items():
            if internal == "contract":
                try:
                    payload[internal] = json.loads(str(archive[stored].item()))
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError("policy cache contract_json is invalid") from exc
            else:
                payload[internal] = np.asarray(archive[stored], dtype=float)
    contract = payload["contract"]
    if not isinstance(contract, dict) or contract.get("schema") != POLICY_CACHE_SCHEMA:
        raise ValueError(f"policy cache schema must be {POLICY_CACHE_SCHEMA!r}")
    summaries = {
        split: _probe_split_summary(payload, split)
        for split in ("train", "validation")
    }
    comparable = ("state_dim", "action_dim", "disturbance_dim")
    if any(summaries["train"][key] != summaries["validation"][key] for key in comparable):
        raise ValueError("policy cache train/validation probe dimensions differ")
    for key in ("n_tasks", "n_validation_tasks", "n_pairs"):
        value = contract.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"policy cache contract {key} must be a positive integer")
    expected_shapes = {
        "train": (contract["n_tasks"], contract["n_pairs"]),
        "validation": (contract["n_validation_tasks"], contract["n_pairs"]),
    }
    for split, (tasks, pairs) in expected_shapes.items():
        summary = summaries[split]
        if summary["tasks"] != tasks or summary["transitions"] != tasks * pairs:
            raise ValueError(
                f"policy cache {split} array dimensions differ from contract: "
                f"expected_tasks={tasks}, expected_pairs={pairs}, actual={summary}"
            )
    payload["probe_summary"] = summaries
    return payload


def validate_finalized_training_manifest(
    manifest: Mapping[str, Any], *, transformer_sha256: str
) -> None:
    """Require the immutable, finalized multiseed-selection manifest contract."""

    expected = {
        "schema_version": 2,
        "checkpoint_hash_algorithm": "sha256",
        "selection_verified": True,
        "selection_verification": (
            "minimum_validation_total_loss_and_primary_byte_identity"
        ),
        "manifest_finalizer_checkpoint_mutation_performed": False,
        "selected_checkpoint_sha256": transformer_sha256,
        "primary_checkpoint_sha256": transformer_sha256,
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"training manifest is not finalized and immutable: {mismatches}")


def validate_transformer_cache_contract(
    training: Mapping[str, Any], cache_contract: Mapping[str, Any]
) -> None:
    """Require all shared data-generation fields to agree exactly."""

    missing_cache = [key for key in _CACHE_TRAINING_CONTRACT_FIELDS if key not in cache_contract]
    missing_training = [key for key in _CACHE_TRAINING_CONTRACT_FIELDS if key not in training]
    if missing_cache or missing_training:
        raise ValueError(
            "cache/transformer data-generation contract is incomplete: "
            f"cache_missing={missing_cache}, training_missing={missing_training}"
        )
    mismatches = {
        key: {"cache": cache_contract[key], "transformer": training[key]}
        for key in _CACHE_TRAINING_CONTRACT_FIELDS
        if cache_contract[key] != training[key]
    }
    if mismatches:
        raise ValueError(f"cache/transformer data-generation contract differs: {mismatches}")


def _readonly_vector(value, *, name: str, length: int, positive: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=float).copy()
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite shape-{(length,)} vector")
    if positive and np.any(array <= 0.0):
        raise ValueError(f"{name} must be strictly positive")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class OnlineRidgeCheckpoint:
    """Validated parameters and provenance for the online ridge residual."""

    theta0: np.ndarray
    x_center: np.ndarray
    x_scale: np.ndarray
    y_center: np.ndarray
    y_scale: np.ndarray
    selected_lambda: float
    window_size: int
    state_dim: int
    action_dim: int
    disturbance_dim: int
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        dimensions = (self.state_dim, self.action_dim, self.disturbance_dim)
        if any(isinstance(value, bool) or int(value) <= 0 for value in dimensions):
            raise ValueError("state/action/disturbance dimensions must be positive integers")
        state_dim, action_dim, disturbance_dim = map(int, dimensions)
        input_dim = state_dim + action_dim + disturbance_dim
        theta = np.asarray(self.theta0, dtype=float).copy()
        if theta.shape != (input_dim + 1, state_dim) or not np.all(np.isfinite(theta)):
            raise ValueError(
                "theta0 must be finite with shape "
                f"{(input_dim + 1, state_dim)}, got {theta.shape}"
            )
        theta.setflags(write=False)
        selected_lambda = float(self.selected_lambda)
        if not np.isfinite(selected_lambda) or selected_lambda <= 0.0:
            raise ValueError("selected_lambda must be finite and strictly positive")
        if isinstance(self.window_size, bool) or int(self.window_size) <= 0:
            raise ValueError("window_size must be a positive integer")
        metadata = dict(self.metadata)
        if metadata.get("schema") != ONLINE_RIDGE_SCHEMA:
            raise ValueError(
                f"online ridge metadata schema must be {ONLINE_RIDGE_SCHEMA!r}"
            )
        if metadata.get("feature_schema") != ONLINE_RIDGE_FEATURE_SCHEMA:
            raise ValueError(
                "online ridge feature schema is missing or incompatible: "
                f"{metadata.get('feature_schema')!r}"
            )
        if metadata.get("lambda_selection_protocol") != ONLINE_RIDGE_SELECTION_PROTOCOL:
            raise ValueError("online ridge lambda was not selected by the causal protocol")
        if metadata.get("offline_fit_protocol") != ONLINE_RIDGE_OFFLINE_FIT_PROTOCOL:
            raise ValueError("online ridge theta0 was not fitted with matched action probes")
        weight = metadata.get("action_sensitivity_loss_weight")
        try:
            weight_value = float(weight)
        except (TypeError, ValueError):
            weight_value = float("nan")
        if isinstance(weight, bool) or not np.isfinite(weight_value) or (
            weight_value != ACTION_SENSITIVITY_LOSS_WEIGHT
        ):
            raise ValueError(
                "online ridge action-sensitivity weight must match the selected "
                f"transformer ({ACTION_SENSITIVITY_LOSS_WEIGHT})"
            )
        probe_supervision = metadata.get("probe_supervision")
        required_probe_metadata = {
            "source": "policy_cache_counterfactual_action_probes",
            "target": "(probe_target_diff-probe_base_diff)/y_scale",
            "intercept_difference": 0.0,
            "difference_row_scale": float(np.sqrt(ACTION_SENSITIVITY_LOSS_WEIGHT)),
            "weight_interpretation": (
                "per_probe_equation_loss_weight_from_selected_transformer; "
                "not_adjusted_for_random_training_batch_exposure"
            ),
        }
        if not isinstance(probe_supervision, dict) or any(
            probe_supervision.get(key) != value
            for key, value in required_probe_metadata.items()
        ):
            raise ValueError("online ridge probe-supervision metadata is incomplete")
        for field in (
            "train_transition_equations",
            "train_probe_difference_equations",
            "validation_transition_equations",
            "validation_probe_difference_equations",
        ):
            value = probe_supervision.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"online ridge probe-supervision {field} must be positive")
        sources = metadata.get("sources")
        if not isinstance(sources, dict) or set(sources) != set(REQUIRED_SOURCE_KEYS):
            raise ValueError(
                "online ridge metadata must bind exactly these sources: "
                f"{REQUIRED_SOURCE_KEYS}"
            )
        for key in REQUIRED_SOURCE_KEYS:
            entry = sources[key]
            if (
                not isinstance(entry, dict)
                or not entry.get("path")
                or not isinstance(entry.get("sha256"), str)
                or len(entry["sha256"]) != 64
            ):
                raise ValueError(f"online ridge source binding {key!r} is incomplete")

        object.__setattr__(self, "state_dim", state_dim)
        object.__setattr__(self, "action_dim", action_dim)
        object.__setattr__(self, "disturbance_dim", disturbance_dim)
        object.__setattr__(self, "theta0", theta)
        object.__setattr__(
            self,
            "x_center",
            _readonly_vector(self.x_center, name="x_center", length=input_dim),
        )
        object.__setattr__(
            self,
            "x_scale",
            _readonly_vector(
                self.x_scale,
                name="x_scale",
                length=input_dim,
                positive=True,
            ),
        )
        object.__setattr__(
            self,
            "y_center",
            _readonly_vector(self.y_center, name="y_center", length=state_dim),
        )
        object.__setattr__(
            self,
            "y_scale",
            _readonly_vector(
                self.y_scale,
                name="y_scale",
                length=state_dim,
                positive=True,
            ),
        )
        object.__setattr__(self, "selected_lambda", selected_lambda)
        object.__setattr__(self, "window_size", int(self.window_size))
        object.__setattr__(self, "metadata", metadata)

    @property
    def input_dim(self) -> int:
        return self.state_dim + self.action_dim + self.disturbance_dim


def save_online_ridge_checkpoint(
    checkpoint: OnlineRidgeCheckpoint,
    path: str | Path,
) -> Path:
    """Atomically serialize an online-ridge checkpoint as a compressed NPZ."""

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(
        temporary,
        theta0=checkpoint.theta0,
        x_center=checkpoint.x_center,
        x_scale=checkpoint.x_scale,
        y_center=checkpoint.y_center,
        y_scale=checkpoint.y_scale,
        selected_lambda=np.asarray(checkpoint.selected_lambda),
        window_size=np.asarray(checkpoint.window_size),
        state_dim=np.asarray(checkpoint.state_dim),
        action_dim=np.asarray(checkpoint.action_dim),
        disturbance_dim=np.asarray(checkpoint.disturbance_dim),
        metadata_json=np.asarray(json.dumps(checkpoint.metadata, sort_keys=True)),
    )
    temporary.replace(path)
    return path


def _source_path(
    checkpoint_path: Path,
    entry: Mapping[str, Any],
    override: Optional[str | Path],
) -> Path:
    raw = Path(override).expanduser() if override is not None else Path(entry["path"]).expanduser()
    if not raw.is_absolute():
        raw = checkpoint_path.parent / raw
    return raw.resolve()


def verify_online_ridge_sources(
    checkpoint: OnlineRidgeCheckpoint,
    *,
    checkpoint_path: str | Path,
    dataset_cache_path: Optional[str | Path] = None,
    calibration_path: Optional[str | Path] = None,
    transformer_checkpoint_path: Optional[str | Path] = None,
    training_manifest_path: Optional[str | Path] = None,
) -> dict[str, Path]:
    """Fail fast unless all four bound source artifacts still match byte-for-byte."""

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    overrides = {
        "dataset_cache": dataset_cache_path,
        "calibration": calibration_path,
        "transformer_checkpoint": transformer_checkpoint_path,
        "training_manifest": training_manifest_path,
    }
    resolved: dict[str, Path] = {}
    sources = checkpoint.metadata["sources"]
    for key in REQUIRED_SOURCE_KEYS:
        source = _source_path(checkpoint_path, sources[key], overrides[key])
        if not source.is_file():
            raise FileNotFoundError(f"online ridge bound source {key!r} is missing: {source}")
        actual = sha256_file(source)
        expected = sources[key]["sha256"]
        if actual != expected:
            raise ValueError(
                f"online ridge bound source {key!r} SHA-256 mismatch: "
                f"expected={expected}, actual={actual}"
            )
        resolved[key] = source

    manifest = json.loads(resolved["training_manifest"].read_text(encoding="utf-8"))
    transformer_sha = sources["transformer_checkpoint"]["sha256"]
    validate_finalized_training_manifest(
        manifest,
        transformer_sha256=transformer_sha,
    )

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - project dependency, defensive message
        raise RuntimeError("verifying the transformer checkpoint requires torch") from exc
    payload = torch.load(
        resolved["transformer_checkpoint"],
        map_location="cpu",
        weights_only=False,
    )
    training = payload.get("training_metadata")
    if not isinstance(training, dict):
        raise ValueError("bound transformer checkpoint lacks training_metadata")
    required_contract = {
        "data_source": "synthetic_van_henten",
        "normalization": "center_std_v1",
        "target_representation": "physics_residual_v1",
        "surrogate_mode": "physics_residual",
        "context_protocol": "chronological_variable_0_to_n",
    }
    mismatches = {
        key: {"expected": expected, "actual": training.get(key)}
        for key, expected in required_contract.items()
        if training.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"bound transformer training contract is incompatible: {mismatches}")
    weight = training.get("action_sensitivity_loss_weight")
    try:
        weight_value = float(weight)
    except (TypeError, ValueError):
        weight_value = float("nan")
    if isinstance(weight, bool) or not np.isfinite(weight_value) or (
        weight_value != ACTION_SENSITIVITY_LOSS_WEIGHT
    ):
        raise ValueError(
            "bound transformer action_sensitivity_loss_weight must be "
            f"{ACTION_SENSITIVITY_LOSS_WEIGHT}"
        )
    if training.get("dataset_cache_sha256") != sources["dataset_cache"]["sha256"]:
        raise ValueError("transformer checkpoint is not bound to the online-ridge dataset cache")
    if training.get("biological_calibration_sha256") != sources["calibration"]["sha256"]:
        raise ValueError("transformer checkpoint is not bound to the online-ridge calibration")
    if int(training.get("seed", -1)) != int(manifest.get("selected_seed", -2)):
        raise ValueError("transformer checkpoint seed differs from the selected manifest seed")
    cache = load_probe_matched_policy_cache(resolved["dataset_cache"])
    validate_transformer_cache_contract(training, cache["contract"])
    summaries = cache["probe_summary"]
    probe_metadata = checkpoint.metadata["probe_supervision"]
    expected_probe_counts = {
        "train_transition_equations": summaries["train"]["transitions"],
        "train_probe_difference_equations": summaries["train"]["probe_equations"],
        "validation_transition_equations": summaries["validation"]["transitions"],
        "validation_probe_difference_equations": summaries["validation"][
            "probe_equations"
        ],
    }
    count_mismatches = {
        key: {"expected": value, "actual": probe_metadata.get(key)}
        for key, value in expected_probe_counts.items()
        if probe_metadata.get(key) != value
    }
    if count_mismatches:
        raise ValueError(
            f"online ridge probe-equation metadata differs from cache: {count_mismatches}"
        )
    for field in ("x_center", "x_scale", "y_center", "y_scale"):
        if field not in payload or not np.array_equal(
            np.asarray(payload[field]), np.asarray(getattr(checkpoint, field))
        ):
            raise ValueError(f"online ridge {field} differs from the bound transformer checkpoint")

    fingerprint = training.get("biological_calibration_fingerprint")
    recorded_fingerprint = checkpoint.metadata.get("calibration_fingerprint")
    if fingerprint != recorded_fingerprint:
        raise ValueError("online ridge calibration fingerprint differs from transformer training")
    return resolved


def load_online_ridge_checkpoint(
    path: str | Path,
    *,
    verify_sources: bool = True,
    dataset_cache_path: Optional[str | Path] = None,
    calibration_path: Optional[str | Path] = None,
    transformer_checkpoint_path: Optional[str | Path] = None,
    training_manifest_path: Optional[str | Path] = None,
) -> OnlineRidgeCheckpoint:
    """Load a checkpoint and, by default, verify every provenance dependency."""

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "theta0",
            "x_center",
            "x_scale",
            "y_center",
            "y_scale",
            "selected_lambda",
            "window_size",
            "state_dim",
            "action_dim",
            "disturbance_dim",
            "metadata_json",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"online ridge checkpoint is missing arrays: {sorted(missing)}")
        checkpoint = OnlineRidgeCheckpoint(
            theta0=np.asarray(archive["theta0"]),
            x_center=np.asarray(archive["x_center"]),
            x_scale=np.asarray(archive["x_scale"]),
            y_center=np.asarray(archive["y_center"]),
            y_scale=np.asarray(archive["y_scale"]),
            selected_lambda=float(archive["selected_lambda"].item()),
            window_size=int(archive["window_size"].item()),
            state_dim=int(archive["state_dim"].item()),
            action_dim=int(archive["action_dim"].item()),
            disturbance_dim=int(archive["disturbance_dim"].item()),
            metadata=json.loads(str(archive["metadata_json"].item())),
        )
    if verify_sources:
        verify_online_ridge_sources(
            checkpoint,
            checkpoint_path=path,
            dataset_cache_path=dataset_cache_path,
            calibration_path=calibration_path,
            transformer_checkpoint_path=transformer_checkpoint_path,
            training_manifest_path=training_manifest_path,
        )
    return checkpoint


class OnlineRidgeResidualLinearizer:
    """Nominal physics plus a causal, recent-window affine residual model."""

    def __init__(
        self,
        base_linearizer,
        checkpoint: OnlineRidgeCheckpoint,
        *,
        n_context: Optional[int] = None,
    ) -> None:
        self.base_linearizer = base_linearizer
        self.checkpoint = checkpoint
        self.state_dim = checkpoint.state_dim
        self.action_dim = checkpoint.action_dim
        self.disturbance_dim = checkpoint.disturbance_dim
        requested = checkpoint.window_size if n_context is None else int(n_context)
        if requested not in {0, checkpoint.window_size}:
            raise ValueError(
                "online ridge n_context must be zero or the validation-selected "
                f"window size {checkpoint.window_size}, got {requested}"
            )
        self.n_context = requested
        self._features: deque[np.ndarray] = deque(maxlen=requested)
        self._targets: deque[np.ndarray] = deque(maxlen=requested)
        self._theta = checkpoint.theta0.copy()

    @property
    def theta(self) -> np.ndarray:
        return self._theta.copy()

    @property
    def context_size(self) -> int:
        return len(self._features)

    def set_progress(self, progress: float) -> None:
        setter = getattr(self.base_linearizer, "set_progress", None)
        if setter is not None:
            setter(progress)

    def clear_context(self) -> None:
        self._features.clear()
        self._targets.clear()
        self._theta = self.checkpoint.theta0.copy()

    def regressor(self, x, u, d) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        u = np.asarray(u, dtype=float)
        d = np.asarray(d, dtype=float)
        expected = (
            (self.state_dim,),
            (self.action_dim,),
            (self.disturbance_dim,),
        )
        if (x.shape, u.shape, d.shape) != expected:
            raise ValueError(
                f"x/u/d shapes must be {expected}, got {(x.shape, u.shape, d.shape)}"
            )
        values = np.concatenate([x, u, d])
        if not np.all(np.isfinite(values)):
            raise ValueError("online ridge regressor contains non-finite values")
        return values

    def feature(self, x, u, d) -> np.ndarray:
        normalized = (self.regressor(x, u, d) - self.checkpoint.x_center) / (
            self.checkpoint.x_scale
        )
        return np.concatenate([[1.0], normalized])

    def _normalized_target(self, x, u, d, x_next) -> np.ndarray:
        x_next = np.asarray(x_next, dtype=float)
        if x_next.shape != (self.state_dim,) or not np.all(np.isfinite(x_next)):
            raise ValueError(
                f"x_next must be a finite shape-{(self.state_dim,)} vector"
            )
        nominal = np.asarray(self.base_linearizer.predict(x, u, d), dtype=float)
        if nominal.shape != (self.state_dim,) or not np.all(np.isfinite(nominal)):
            raise ValueError("online ridge base linearizer returned an invalid prediction")
        residual = x_next - nominal
        return (residual - self.checkpoint.y_center) / self.checkpoint.y_scale

    def update_context(self, x, u, d, x_next) -> None:
        """Assimilate one completed transition, then refit the recent window."""

        if self.n_context == 0:
            return
        feature = self.feature(x, u, d)
        target = self._normalized_target(x, u, d, x_next)
        self._features.append(feature)
        self._targets.append(target)
        self._refit()

    def _refit(self) -> None:
        if not self._features:
            self._theta = self.checkpoint.theta0.copy()
            return
        features = np.stack(self._features)
        targets = np.stack(self._targets)
        ridge = self.checkpoint.selected_lambda
        gram = features.T @ features + ridge * np.eye(features.shape[1])
        rhs = features.T @ targets + ridge * self.checkpoint.theta0
        try:
            theta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError as exc:  # positive ridge should make this exceptional
            raise RuntimeError("online ridge normal equations are singular") from exc
        if not np.all(np.isfinite(theta)):
            raise RuntimeError("online ridge update produced non-finite coefficients")
        self._theta = theta

    def _physical_residual(self, x, u, d) -> np.ndarray:
        normalized = self.feature(x, u, d) @ self._theta
        return self.checkpoint.y_center + self.checkpoint.y_scale * normalized

    def predict(self, x, u, d) -> np.ndarray:
        nominal = np.asarray(self.base_linearizer.predict(x, u, d), dtype=float)
        prediction = nominal + self._physical_residual(x, u, d)
        if prediction.shape != (self.state_dim,) or not np.all(np.isfinite(prediction)):
            raise ValueError("online ridge produced an invalid transition prediction")
        return prediction

    def _residual_jacobian(self) -> np.ndarray:
        slopes = self._theta[1:].T
        return (self.checkpoint.y_scale[:, None] * slopes) / (
            self.checkpoint.x_scale[None, :]
        )

    def linearize(self, x, u, d):
        """Return the exact affine-residual Jacobian plus the nominal Jacobian."""

        base_values = self.base_linearizer.linearize(x, u, d)
        if not isinstance(base_values, (tuple, list)) or len(base_values) != 4:
            raise ValueError("base linearizer must return (A, B, E, c)")
        A0, B0, E0, _ = (np.asarray(value, dtype=float) for value in base_values)
        expected = (
            (self.state_dim, self.state_dim),
            (self.state_dim, self.action_dim),
            (self.state_dim, self.disturbance_dim),
        )
        if (A0.shape, B0.shape, E0.shape) != expected:
            raise ValueError("base linearizer Jacobian shapes do not match online ridge")
        residual_jacobian = self._residual_jacobian()
        a_end = self.state_dim
        b_end = a_end + self.action_dim
        A = A0 + residual_jacobian[:, :a_end]
        B = B0 + residual_jacobian[:, a_end:b_end]
        E = E0 + residual_jacobian[:, b_end:]
        x_array = np.asarray(x, dtype=float)
        u_array = np.asarray(u, dtype=float)
        d_array = np.asarray(d, dtype=float)
        y0 = self.predict(x_array, u_array, d_array)
        c = y0 - (A @ x_array + B @ u_array + E @ d_array)
        values = (A, B, E, c)
        if not all(np.all(np.isfinite(value)) for value in values):
            raise ValueError("online ridge linearization contains non-finite values")
        return values

    def linearize_batch(self, xs, us, ds):
        """Analytically linearize a batch under one frozen online parameter set."""

        xs = np.asarray(xs, dtype=float)
        us = np.asarray(us, dtype=float)
        ds = np.asarray(ds, dtype=float)
        if xs.ndim != 2 or xs.shape[1] != self.state_dim:
            raise ValueError(f"xs must have shape (N, {self.state_dim})")
        if us.shape != (len(xs), self.action_dim):
            raise ValueError(f"us must have shape (N, {self.action_dim})")
        if ds.shape != (len(xs), self.disturbance_dim):
            raise ValueError(f"ds must have shape (N, {self.disturbance_dim})")
        values = [self.linearize(x, u, d) for x, u, d in zip(xs, us, ds)]
        if not values:
            return (
                np.empty((0, self.state_dim, self.state_dim)),
                np.empty((0, self.state_dim, self.action_dim)),
                np.empty((0, self.state_dim, self.disturbance_dim)),
                np.empty((0, self.state_dim)),
            )
        return tuple(np.stack(items) for items in zip(*values))
