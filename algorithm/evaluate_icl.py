"""Held-out biological-regime evaluation for the ICL surrogate.

The evaluator reports three different questions separately:

* observed-context one-step prediction;
* genuinely recursive, logged-action open-loop rollouts; and
* counterfactual action-response error where a synthetic simulator supplies
  paired finite-difference targets.

Synthetic evaluation regimes are parameter draws from a generator.  They are
not measured cultivars and are deliberately not described as such here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from algorithm.data_generation import (
    KOIDRA_SPLIT_PROTOCOL,
    make_koidra_dataset,
    sample_policy_task,
)
from algorithm.icl_surrogate import ICLSurrogate, StageAwareNominalLinearizer
from algorithm.train_icl import load_surrogate
from common.params import ActuatorLimits
from experiments.metrics import surrogate_error_by_progress
from modeling.crop_evolution import BiologicalRegime, RegimeBank
from modeling.biological_calibration import CalibratedBiologicalPrior
from modeling.koidra_lettuce import KoidraLettuceDataset
from modeling.koidra_lettuce import (
    KOIDRA_INPUT_CHANNELS,
    KOIDRA_MEASUREMENT_PROTOCOL,
    KOIDRA_PROGRESS_ROLE,
    KOIDRA_STATE_CHANNELS,
)
from modeling.koidra_nominal import KoidraPositiveClimateNominal
from modeling.van_henten import VanHentenModel


DEFAULT_ROLLOUT_HORIZONS = (1, 4, 8, 15)
KOIDRA_TRAIN_TEAMS = (
    "DigitalCucumbers",
    "Koala",
    "MondayLettuce",
    "VeggieMight",
)
KOIDRA_VALIDATION_TEAM = "CVA"
KOIDRA_EVALUATION_TEAM = "Reference"
KOIDRA_ROLLOUT_CONTRACT = (
    "recursive_koidra_positive_nominal_from_previous_prediction_v1"
)


def _state_error_scale(checkpoint: str | Path, y_scale: np.ndarray) -> tuple[np.ndarray, str]:
    """Return a physical state-error scale, retaining legacy compatibility."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    candidate = payload.get("state_scale")
    source = "checkpoint_state_scale"
    if candidate is None:
        # Older delta checkpoints did not store a state scale.  Falling back to
        # their target scale preserves the numerical meaning of old reports.
        candidate = y_scale
        source = "legacy_target_scale_fallback"
    scale = np.asarray(candidate, dtype=float)
    expected_shape = np.asarray(y_scale).shape
    if scale.shape != expected_shape or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError(
            "checkpoint state_scale must match the positive finite response channels: "
            f"expected={expected_shape}, got={scale.shape}"
        )
    return scale, source


def _resolve_calibration_path(checkpoint: str | Path, raw_path) -> Path | None:
    if not raw_path:
        return None
    raw = Path(raw_path).expanduser()
    if raw.is_absolute() or raw.is_file():
        return raw
    checkpoint = Path(checkpoint).resolve()
    repository_root = Path(__file__).resolve().parents[1]
    candidates = (checkpoint.parent / raw, repository_root / raw)
    return next((candidate for candidate in candidates if candidate.is_file()), raw)


def _make_surrogate(
    model,
    *,
    n_context: int,
    x_center,
    x_scale,
    y_center,
    y_scale,
    target_representation: str,
    base_linearizer,
) -> ICLSurrogate:
    if base_linearizer is not None and hasattr(base_linearizer, "clone"):
        base_linearizer = base_linearizer.clone()
    return ICLSurrogate(
        model,
        n_context=n_context,
        x_center=x_center,
        x_scale=x_scale,
        y_center=y_center,
        y_scale=y_scale,
        target_representation=target_representation,
        base_linearizer=base_linearizer,
    )


def _seed_observed_context(surrogate: ICLSurrogate, task: dict, origin: int) -> None:
    """Load only observations available strictly before a forecast origin."""
    xi = task["xi"]
    eta = task["eta"]
    start = max(0, origin - surrogate.n_context)
    for index in range(start, origin):
        row = xi[index]
        if hasattr(surrogate, "set_progress"):
            surrogate.set_progress(float(task["progress"][index]))
        state_end = surrogate.state_dim
        action_end = state_end + surrogate.action_dim
        surrogate.update_context(
            row[:state_end], row[state_end:action_end], row[action_end:], eta[index]
        )
    if origin < len(xi) and hasattr(surrogate, "set_progress"):
        surrogate.set_progress(float(task["progress"][origin]))


def _summarize_residuals(residuals: list[np.ndarray], primary_channels: np.ndarray) -> dict:
    values = np.asarray(residuals, dtype=float)
    return {
        "n_rollouts": int(len(values)),
        "rmse": float(np.sqrt(np.mean(values[:, primary_channels] ** 2))),
        "channel_rmse": np.sqrt(np.mean(values**2, axis=0)).tolist(),
    }


def _one_step_predictor_summary(
    residuals: list[np.ndarray] | np.ndarray,
    primary_channels: np.ndarray,
) -> dict:
    summary = _summarize_residuals(residuals, primary_channels)
    summary["n_predictions"] = summary.pop("n_rollouts")
    return summary


def _free_rollout_metrics(
    tasks: list[dict],
    *,
    horizons: Iterable[int],
    primary_channels: np.ndarray,
    state_scale: np.ndarray,
    surrogate_kwargs: dict,
    positive_nominal: KoidraPositiveClimateNominal | None = None,
) -> dict:
    """Evaluate recursive predictions without assimilating future targets.

    Logged controls and disturbances are replayed, but every predicted state is
    fed into the next step.  The observed context is frozen at the forecast
    origin, matching one MPC planning call rather than leaking future labels.
    """
    horizons = tuple(sorted({int(value) for value in horizons}))
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("rollout_horizons must contain positive integers")
    maximum = max(horizons)
    state_dim = int(surrogate_kwargs["model"].cfg.dim_y)
    action_end = state_dim + 3
    predictor_names = ["persistence"]
    if positive_nominal is not None:
        predictor_names.append("positive_nominal")
    predictor_names.extend(("zero_context_residual", "adaptive_residual"))
    errors = {
        name: {value: [] for value in horizons} for name in predictor_names
    }

    # Non-overlapping origins keep this diagnostic affordable and avoid reusing
    # transitions within one horizon.  They remain descriptive windows from a
    # single serial trajectory, not statistically independent replicates.
    for task in tasks:
        xi = task["xi"]
        eta = task["eta"]
        for origin in range(0, len(xi), maximum):
            adaptive = _make_surrogate(**surrogate_kwargs)
            no_context_kwargs = dict(surrogate_kwargs)
            no_context_kwargs["n_context"] = 0
            no_context = _make_surrogate(**no_context_kwargs)
            _seed_observed_context(adaptive, task, origin)
            if hasattr(no_context, "set_progress"):
                no_context.set_progress(float(task["progress"][origin]))
            initial_state = xi[origin, :state_dim].copy()
            predicted = {
                "persistence": initial_state.copy(),
                "zero_context_residual": initial_state.copy(),
                "adaptive_residual": initial_state.copy(),
            }
            if positive_nominal is not None:
                predicted["positive_nominal"] = initial_state.copy()
            for offset in range(maximum):
                index = origin + offset
                if index >= len(xi):
                    break
                # Only the action/weather tail of a future logged row is used.
                # Its measured-state prefix is deliberately ignored after the
                # forecast origin, so all four predictors are true free runs.
                u, d = xi[index, state_dim:action_end], xi[index, action_end:]
                predicted["adaptive_residual"] = adaptive.predict(
                    predicted["adaptive_residual"], u, d
                )
                predicted["zero_context_residual"] = no_context.predict(
                    predicted["zero_context_residual"], u, d
                )
                if positive_nominal is not None:
                    predicted["positive_nominal"] = positive_nominal.predict(
                        predicted["positive_nominal"], u, d
                    )
                horizon = offset + 1
                if horizon in horizons:
                    for name in predictor_names:
                        errors[name][horizon].append(
                            (predicted[name] - eta[index]) / state_scale
                        )

    by_horizon = {}
    for horizon in horizons:
        if not errors["adaptive_residual"][horizon]:
            continue
        summaries = {
            name: _summarize_residuals(errors[name][horizon], primary_channels)
            for name in predictor_names
        }
        adaptive = summaries["adaptive_residual"]
        static = summaries["zero_context_residual"]
        entry = {
            "n_rollouts": adaptive["n_rollouts"],
            "predictors": summaries,
            # Stable aliases retained for the synthetic reports and existing
            # figure scripts.
            "rmse_icl": adaptive["rmse"],
            "rmse_no_context": static["rmse"],
            "channel_rmse_icl": adaptive["channel_rmse"],
            "channel_rmse_no_context": static["channel_rmse"],
            "rmse_persistence": summaries["persistence"]["rmse"],
            "channel_rmse_persistence": summaries["persistence"]["channel_rmse"],
        }
        if "positive_nominal" in summaries:
            entry.update(
                {
                    "rmse_positive_nominal": summaries["positive_nominal"]["rmse"],
                    "channel_rmse_positive_nominal": summaries[
                        "positive_nominal"
                    ]["channel_rmse"],
                }
            )
        by_horizon[str(horizon)] = entry
    return {
        "definition": "recursive_state_prediction_with_logged_actions_and_disturbances",
        "future_target_assimilation": False,
        "future_measured_state_used": False,
        "context_policy": "observed_history_before_origin_then_frozen",
        "origin_stride_steps": maximum,
        "predictor_order": predictor_names,
        "by_horizon": by_horizon,
    }


def _action_response_summary(
    adaptive_errors: list[np.ndarray],
    static_errors: list[np.ndarray],
    action_indices: list[int],
    probe_fraction: float,
) -> dict:
    adaptive = np.asarray(adaptive_errors, dtype=float)
    static = np.asarray(static_errors, dtype=float)
    indices = np.asarray(action_indices, dtype=int)
    by_action = {}
    for index, name in enumerate(("co2", "ventilation", "heating")):
        mask = indices == index
        by_action[name] = {
            "n_probes": int(np.sum(mask)),
            "nrmse_icl": float(np.sqrt(np.mean(adaptive[mask] ** 2))),
            "nrmse_no_context": float(np.sqrt(np.mean(static[mask] ** 2))),
        }
    return {
        "available": True,
        "definition": "normalized_error_in_paired_finite_difference_state_response",
        "probe_delta_fraction_of_action_range": probe_fraction,
        "n_probes": int(len(adaptive)),
        "nrmse_icl": float(np.sqrt(np.mean(adaptive**2))),
        "nrmse_no_context": float(np.sqrt(np.mean(static**2))),
        "channel_nrmse_icl": np.sqrt(np.mean(adaptive**2, axis=0)).tolist(),
        "channel_nrmse_no_context": np.sqrt(np.mean(static**2, axis=0)).tolist(),
        "by_action": by_action,
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    n_regimes: int = 20,
    n_steps: int = 256,
    n_context: int = 128,
    dt: float = 900.0,
    seed: int = 101,
    regime_seed: int = 0,
    nbins: int = 20,
    data_root=None,
    koidra_eval_team: str | None = None,
    koidra_validation_team: str | None = None,
    synthetic_theta_scale: float = 1.0,
    synthetic_theta_shift: float = 0.0,
    rollout_horizons: Iterable[int] = DEFAULT_ROLLOUT_HORIZONS,
    action_probe_fraction: float = 0.02,
    evaluation_policies: Iterable[str] | None = None,
    evaluation_weather_seeds: Iterable[int] | None = None,
    biological_calibration_path: str | Path | None = None,
):
    """Compare observed-context and zero-context errors on unseen regimes."""
    if (
        n_regimes <= 0
        or n_steps <= 0
        or n_context < 0
        or dt <= 0
        or nbins <= 0
        or synthetic_theta_scale <= 0
        or not np.isfinite(action_probe_fraction)
        or action_probe_fraction < 0
    ):
        raise ValueError(
            "evaluation counts/dt/scales must be positive, action probe fraction "
            "non-negative, and n_context non-negative"
        )
    checkpoint = Path(checkpoint).expanduser().resolve()
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    # The model, normalization, and complete training contract are loaded and
    # validated before the Koidra Reference trajectory is opened below.
    model, x_center, x_scale, y_center, y_scale, metadata = load_surrogate(checkpoint)
    source = metadata.get("data_source", "synthetic_van_henten")
    if source == "synthetic_van_henten" and action_probe_fraction <= 0:
        raise ValueError("synthetic action_probe_fraction must be positive")
    if source == "koidra_transitions_v1":
        raise ValueError(
            "legacy Koidra checkpoint used an interpolated four-state biomass contract; "
            "retrain with the climate-only measured protocol"
        )
    trained_dt = metadata.get("dt_seconds")
    if trained_dt is None or float(trained_dt) != float(dt):
        raise ValueError(f"checkpoint dt={trained_dt} is incompatible with evaluation dt={dt}")
    if n_context > model.cfg.max_pairs:
        raise ValueError(
            f"n_context={n_context} exceeds checkpoint max_pairs={model.cfg.max_pairs}"
        )
    target_representation = metadata.get("target_representation")
    if target_representation not in {
        "next_state_v0",
        "state_delta_v1",
        "physics_residual_v1",
    }:
        raise ValueError(f"unsupported checkpoint target representation: {target_representation!r}")
    if source == "koidra_climate_transitions_v2":
        expected_measurement = {
            "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
            "input_dimension": len(KOIDRA_INPUT_CHANNELS),
            "target_dimension": len(KOIDRA_STATE_CHANNELS),
            "task_progress_role": KOIDRA_PROGRESS_ROLE,
            "biomass_interpolated": False,
            "biomass_used_in_input": False,
            "biomass_used_in_target": False,
            "transpiration_role": "not_in_climate_transition_tensor",
        }
        mismatches = {
            key: (metadata.get(key), expected)
            for key, expected in expected_measurement.items()
            if metadata.get(key) != expected
        }
        if model.cfg.dim_x != 10 or model.cfg.dim_y != 3:
            mismatches["model_dimensions"] = (
                (model.cfg.dim_x, model.cfg.dim_y),
                (10, 3),
            )
        if target_representation != "physics_residual_v1":
            mismatches["target_representation"] = (
                target_representation,
                "physics_residual_v1",
            )
        if metadata.get("action_sensitivity_loss_weight") != 0:
            mismatches["action_sensitivity_loss_weight"] = (
                metadata.get("action_sensitivity_loss_weight"),
                0,
            )
        if metadata.get("action_probe_fraction") != 0:
            mismatches["action_probe_fraction"] = (
                metadata.get("action_probe_fraction"),
                0,
            )
        if mismatches:
            raise ValueError(
                "Koidra checkpoint violates the climate-only measurement contract: "
                f"{mismatches}"
            )

    state_scale, state_scale_source = _state_error_scale(checkpoint, y_scale)
    transpiration = metadata.get("transpiration", "van_henten")
    base_linearizer = None
    if target_representation == "physics_residual_v1":
        if source == "koidra_climate_transitions_v2":
            nominal_contract = metadata.get("nominal_prior_contract")
            if not isinstance(nominal_contract, dict):
                raise ValueError(
                    "Koidra checkpoint is missing its serialized positive nominal contract"
                )
            base_linearizer = KoidraPositiveClimateNominal.from_dict(
                nominal_contract
            )
            if base_linearizer.contract != nominal_contract:
                raise ValueError(
                    "Koidra nominal-prior contract is not a canonical reconstruction"
                )
        else:
            calibration_path = _resolve_calibration_path(
                checkpoint, biological_calibration_path or metadata.get("biological_calibration_path")
            )
            calibration = (
                CalibratedBiologicalPrior.load(calibration_path)
                if calibration_path is not None
                else None
            )
            base_linearizer = StageAwareNominalLinearizer(
                model=VanHentenModel(transpiration=transpiration),
                dt=dt,
                calibration=calibration,
            )
        expected_contract = base_linearizer.contract
        if metadata.get("nominal_prior_contract") != expected_contract:
            raise ValueError(
                "checkpoint nominal-prior contract is incompatible with evaluation: "
                f"checkpoint={metadata.get('nominal_prior_contract')!r}, "
                f"evaluation={expected_contract!r}"
            )
        expected_rollout_contract = (
            KOIDRA_ROLLOUT_CONTRACT
            if source == "koidra_climate_transitions_v2"
            else "recursive_nonlinear_nominal_from_previous_prediction_v2"
        )
        if (
            metadata.get("rollout_transition_contract")
            != expected_rollout_contract
            or metadata.get("rollout_future_state_assimilation") is not False
        ):
            raise ValueError("checkpoint does not declare a leak-free recursive rollout contract")
        if source == "koidra_climate_transitions_v2" and (
            metadata.get("rollout_steps") != 15
            or not isinstance(metadata.get("rollout_loss_weight"), (int, float))
            or isinstance(metadata.get("rollout_loss_weight"), bool)
            or not np.isfinite(metadata.get("rollout_loss_weight"))
            or metadata.get("rollout_loss_weight") <= 0
        ):
            raise ValueError(
                "Koidra checkpoint must declare a positive-loss 15-step recursive rollout"
            )
    surrogate_kwargs = {
        "model": model,
        "x_center": x_center,
        "x_scale": x_scale,
        "y_center": y_center,
        "y_scale": y_scale,
        "target_representation": target_representation,
        "base_linearizer": base_linearizer,
        "n_context": n_context,
    }

    rng = np.random.default_rng(seed)
    tasks: list[dict] = []
    if source == "synthetic_van_henten":
        calibration_path = _resolve_calibration_path(
            checkpoint, biological_calibration_path or metadata.get("biological_calibration_path")
        )
        n_training_regimes = int(metadata.get("n_tasks", 100))
        n_validation_regimes = int(metadata.get("n_validation_tasks", 0))
        if n_training_regimes <= 0 or n_validation_regimes < 0:
            raise ValueError("checkpoint contains invalid train/validation regime counts")
        # RegimeBank draws are sequential.  Validation used the draws directly
        # after the training pool, so reserve both pools before taking test
        # draws; otherwise the first test tasks silently repeat validation.
        bank = RegimeBank(
            n_train=n_training_regimes + n_validation_regimes,
            n_eval=n_regimes,
            seed=regime_seed,
            calibration_path=calibration_path,
        )
        if evaluation_policies is None:
            evaluation_policies = metadata.get("training_policies") or (
                metadata.get("training_dataset", {}).get("policy_names")
            ) or ("exploration", "thermostat", "det_mpc", "robust_mpc")
        evaluation_policies = tuple(evaluation_policies)
        if not evaluation_policies:
            raise ValueError("evaluation_policies must not be empty")
        if evaluation_weather_seeds is None:
            evaluation_weather_seeds = tuple(
                20_000 + int(seed) + index for index in range(n_regimes)
            )
        evaluation_weather_seeds = tuple(int(value) for value in evaluation_weather_seeds)
        if not evaluation_weather_seeds:
            raise ValueError("evaluation_weather_seeds must not be empty")
        prior_weather = set(metadata.get("training_weather_seeds", ())) | set(
            metadata.get("validation_weather_seeds", ())
        )
        overlap = prior_weather & set(evaluation_weather_seeds)
        if overlap:
            raise ValueError(
                "evaluation weather seeds overlap training/validation seeds: "
                f"{sorted(overlap)}"
            )
        regime_rng = np.random.default_rng(regime_seed + 10_000)
        for index in range(n_regimes):
            if synthetic_theta_scale == 1.0 and synthetic_theta_shift == 0.0:
                regime = bank.get("eval", index)
            else:
                regime = BiologicalRegime(
                    theta_bio=synthetic_theta_shift
                    + synthetic_theta_scale * regime_rng.normal(size=bank.dim),
                    cycle_days=(bank.calibration.cycle_days if bank.calibration else 35.0),
                    calibration=bank.calibration,
                )
            policy = evaluation_policies[index % len(evaluation_policies)]
            weather_seed = evaluation_weather_seeds[
                index % len(evaluation_weather_seeds)
            ]
            sampled = sample_policy_task(
                regime,
                n_steps,
                dt,
                rng,
                weather_seed=weather_seed,
                policy_name=policy,
                transpiration=transpiration,
                mpc_horizon=min(8, max(1, n_steps)),
                action_probe_delta_frac=action_probe_fraction,
            )
            tasks.append(
                {
                    "xi": sampled["xi"],
                    "eta": sampled["eta"],
                    "progress": sampled["progress"],
                    "regime": regime,
                }
            )
        evaluation_identity = {
            "data_source": source,
            "eval_team": None,
            "synthetic_theta_scale": synthetic_theta_scale,
            "synthetic_theta_shift": synthetic_theta_shift,
            "distribution": (
                "iid_held_out"
                if synthetic_theta_scale == 1.0 and synthetic_theta_shift == 0.0
                else "shifted_or_broadened"
            ),
            "evaluation_unit": "synthetic_parameter_draw",
            "reserved_training_regimes": n_training_regimes,
            "reserved_validation_regimes": n_validation_regimes,
            "evaluation_policies": list(evaluation_policies),
            "evaluation_weather_seeds": list(evaluation_weather_seeds),
            "stage_consistent_initialization": "thermostat_warmup_from_seedling_v1",
            "biological_calibration_path": str(calibration_path) if calibration_path else None,
            "biological_calibration_fingerprint": (
                bank.calibration.calibration_fingerprint if bank.calibration else None
            ),
        }
    elif source == "koidra_climate_transitions_v2":
        protocol = metadata.get("koidra_split_protocol") or metadata.get(
            "split_protocol"
        )
        if protocol != KOIDRA_SPLIT_PROTOCOL:
            raise ValueError(
                "legacy Koidra checkpoint lacks an independent train/validation/test "
                f"team split ({KOIDRA_SPLIT_PROTOCOL}); archived metrics may be read, "
                "but this evaluator will not silently reuse the test team for model selection"
            )
        trained_eval_team = metadata.get("eval_team")
        trained_validation_team = metadata.get("validation_team")
        if not trained_eval_team or not trained_validation_team:
            raise ValueError("Koidra checkpoint is missing validation/evaluation team metadata")
        if (
            trained_eval_team != KOIDRA_EVALUATION_TEAM
            or trained_validation_team != KOIDRA_VALIDATION_TEAM
        ):
            raise ValueError(
                "Koidra locked evaluation requires CVA validation and Reference "
                "evaluation teams"
            )
        if koidra_eval_team is not None and koidra_eval_team != trained_eval_team:
            raise ValueError(
                "requested Koidra eval team differs from the checkpoint test holdout: "
                f"requested={koidra_eval_team!r}, checkpoint={trained_eval_team!r}"
            )
        if (
            koidra_validation_team is not None
            and koidra_validation_team != trained_validation_team
        ):
            raise ValueError(
                "requested Koidra validation team differs from the checkpoint: "
                f"requested={koidra_validation_team!r}, "
                f"checkpoint={trained_validation_team!r}"
            )
        eval_team = trained_eval_team
        validation_team = trained_validation_team
        train_team_sequence = tuple(metadata.get("teams", ()))
        train_teams = set(train_team_sequence)
        validation_metadata = metadata.get("validation_dataset") or {}
        validation_teams = set(validation_metadata.get("teams", ()))
        if (
            len(train_team_sequence) != len(KOIDRA_TRAIN_TEAMS)
            or train_teams != set(KOIDRA_TRAIN_TEAMS)
            or eval_team in train_teams
            or eval_team in validation_teams
            or validation_team in train_teams
            or validation_teams != {validation_team}
        ):
            raise ValueError(
                "Koidra checkpoint team metadata violates the disjoint "
                "train/validation/test protocol"
            )
        if (
            metadata.get("split_role") != "train"
            or validation_metadata.get("split_role") != "validation"
            or validation_metadata.get("split_protocol") != protocol
        ):
            raise ValueError(
                "Koidra checkpoint split-role metadata is incomplete or inconsistent"
            )
        validation_measurement_mismatches = {
            key: (validation_metadata.get(key), expected)
            for key, expected in expected_measurement.items()
            if validation_metadata.get(key) != expected
        }
        if validation_measurement_mismatches:
            raise ValueError(
                "Koidra validation metadata violates the climate-only measurement "
                f"contract: {validation_measurement_mismatches}"
            )
        if not isinstance(base_linearizer, KoidraPositiveClimateNominal):
            raise ValueError("Koidra evaluation requires the positive climate nominal")
        if (
            set(base_linearizer.fit_teams) != train_teams
            or len(base_linearizer.fit_teams) != len(KOIDRA_TRAIN_TEAMS)
            or {validation_team, eval_team} & set(base_linearizer.fit_teams)
        ):
            raise ValueError(
                "Koidra nominal fit teams do not match the four training teams or "
                "include a validation/evaluation holdout"
            )
        if base_linearizer.data_sha256 != metadata.get("data_sha256"):
            raise ValueError(
                "Koidra nominal data fingerprint differs from the checkpoint training data"
            )
        if float(base_linearizer.dt_seconds) != float(dt):
            raise ValueError("Koidra nominal dt differs from the checkpoint/evaluation dt")
        root = data_root or metadata.get("data_root")
        dataset = KoidraLettuceDataset(root=root, dt=dt)
        current_train_sha = dataset.transition_fingerprint(tuple(sorted(train_teams)))
        current_validation_sha = dataset.transition_fingerprint(
            tuple(sorted(validation_teams))
        )
        if metadata.get("data_sha256") != current_train_sha:
            raise ValueError(
                "Koidra training data fingerprint differs from the checkpoint"
            )
        if validation_metadata.get("data_sha256") != current_validation_sha:
            raise ValueError(
                "Koidra validation data fingerprint differs from the checkpoint"
            )
        if base_linearizer.data_sha256 != current_train_sha:
            raise ValueError(
                "Koidra positive nominal was not fitted to the current four-team "
                "training data"
            )
        # Reference transitions are loaded only here: all weights,
        # normalization, team roles, nominal coefficients, and train/CVA file
        # fingerprints have already been frozen and checked.
        Xi, Eta, task_metadata = make_koidra_dataset(
            root=root,
            split="eval",
            n_tasks=n_regimes,
            n_pairs=n_steps,
            dt=dt,
            seed=seed,
            eval_team=eval_team,
            validation_team=validation_team,
        )
        for xi, eta, progress in zip(Xi, Eta, task_metadata["task_progress"]):
            tasks.append({"xi": xi, "eta": eta, "progress": progress, "regime": None})
        eval_data_sha256 = dataset.transition_fingerprint((eval_team,))
        if task_metadata.get("data_sha256") != eval_data_sha256:
            raise ValueError("Koidra evaluation data fingerprint changed while loading")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_sha256:
            raise RuntimeError("checkpoint changed after the Reference data were loaded")
        evaluation_identity = {
            "data_source": source,
            "evaluation_seed": int(seed),
            "n_regimes": int(n_regimes),
            "n_steps": int(n_steps),
            "task_starts": [int(value) for value in task_metadata["task_starts"]],
            "eval_team": eval_team,
            "validation_team": validation_team,
            "training_teams": sorted(train_teams),
            "split_protocol": protocol,
            "team_sets_disjoint": True,
            "data_root": task_metadata["data_root"],
            "evaluation_unit": "non_overlapping_windows_from_one_team",
            "window_stride": task_metadata["window_stride"],
            "windows_overlap": task_metadata["windows_overlap"],
            "checkpoint_sha256": checkpoint_sha256,
            "split_data_sha256": {
                "train": current_train_sha,
                "validation_cva": current_validation_sha,
                "test_reference": eval_data_sha256,
            },
            "eval_data_sha256": eval_data_sha256,
            "checkpoint_frozen_before_eval_data_load": True,
            "test_interpretation": (
                "locked_reference_re_evaluation_not_pristine_confirmation"
            ),
            "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
            "input_channels": list(KOIDRA_INPUT_CHANNELS),
            "target_channels": list(KOIDRA_STATE_CHANNELS),
            "task_progress_role": KOIDRA_PROGRESS_ROLE,
            "biomass_role": "sparse_destructive_stage_audit_metadata_only",
            "biomass_interpolated": False,
            "biomass_used_in_input": False,
            "biomass_used_in_target": False,
            "transpiration_role": "not_in_climate_transition_tensor",
        }
    else:
        raise ValueError(f"unsupported checkpoint data_source: {source!r}")

    # Every Koidra response channel is a measured/resampled climate channel;
    # sparse destructive biomass never appears in the tensors or metric.
    primary_channels = np.arange(model.cfg.dim_y)
    positive_nominal = (
        base_linearizer
        if source == "koidra_climate_transitions_v2"
        and isinstance(base_linearizer, KoidraPositiveClimateNominal)
        else None
    )
    progress_all, err_icl_all, err_static_all, err_persistence_all = [], [], [], []
    err_positive_nominal_all = []
    residual_icl_all, residual_static_all, residual_persistence_all = [], [], []
    residual_positive_nominal_all = []
    action_icl, action_static, action_indices = [], [], []
    action_limits = ActuatorLimits().as_array_max()
    truth_model = VanHentenModel(transpiration=transpiration) if source == "synthetic_van_henten" else None
    probe_stride = max(1, n_steps // 16)

    for task in tasks:
        adaptive = _make_surrogate(**surrogate_kwargs)
        no_context_kwargs = dict(surrogate_kwargs)
        no_context_kwargs["n_context"] = 0
        no_context = _make_surrogate(**no_context_kwargs)
        for row_index, (row, target, stage) in enumerate(
            zip(task["xi"], task["eta"], task["progress"])
        ):
            state_dim = model.cfg.dim_y
            action_end = state_dim + 3
            x, u, d = row[:state_dim], row[state_dim:action_end], row[action_end:]
            if target_representation == "physics_residual_v1":
                adaptive.set_progress(float(stage))
                no_context.set_progress(float(stage))
            pred_adaptive = adaptive.predict(x, u, d)
            pred_static = no_context.predict(x, u, d)
            pred_positive_nominal = (
                positive_nominal.predict(x, u, d)
                if positive_nominal is not None
                else None
            )
            residual_adaptive = (pred_adaptive - target) / state_scale
            residual_static = (pred_static - target) / state_scale
            # A state-copy forecast is a deliberately simple measured-data
            # baseline.  It uses no future information and is especially
            # important for slowly varying 15-min greenhouse climate records,
            # where a learned model can look useful relative to an ablation yet
            # still fail to beat persistence.
            residual_persistence = (x - target) / state_scale
            residual_icl_all.append(residual_adaptive)
            residual_static_all.append(residual_static)
            residual_persistence_all.append(residual_persistence)
            if pred_positive_nominal is not None:
                residual_positive_nominal = (
                    pred_positive_nominal - target
                ) / state_scale
                residual_positive_nominal_all.append(residual_positive_nominal)
                err_positive_nominal_all.append(
                    float(
                        np.sqrt(
                            np.mean(
                                residual_positive_nominal[primary_channels] ** 2
                            )
                        )
                    )
                )
            err_icl_all.append(
                float(np.sqrt(np.mean(residual_adaptive[primary_channels] ** 2)))
            )
            err_static_all.append(
                float(np.sqrt(np.mean(residual_static[primary_channels] ** 2)))
            )
            err_persistence_all.append(
                float(np.sqrt(np.mean(residual_persistence[primary_channels] ** 2)))
            )
            progress_all.append(float(stage))

            if truth_model is not None and row_index % probe_stride == 0:
                regime = task["regime"]
                crop_mult = regime.multipliers(float(stage) * regime.cycle_days * 86400.0)
                for action_index, action_range in enumerate(action_limits):
                    delta = action_probe_fraction * action_range
                    u_plus, u_minus = u.copy(), u.copy()
                    u_plus[action_index] = min(action_range, u[action_index] + delta)
                    u_minus[action_index] = max(0.0, u[action_index] - delta)
                    if u_plus[action_index] == u_minus[action_index]:
                        continue
                    true_difference = truth_model.step(
                        x, u_plus, d, dt=dt, crop_mult=crop_mult
                    ) - truth_model.step(x, u_minus, d, dt=dt, crop_mult=crop_mult)
                    adaptive_difference = adaptive.predict(x, u_plus, d) - adaptive.predict(
                        x, u_minus, d
                    )
                    static_difference = no_context.predict(x, u_plus, d) - no_context.predict(
                        x, u_minus, d
                    )
                    action_icl.append((adaptive_difference - true_difference) / state_scale)
                    action_static.append((static_difference - true_difference) / state_scale)
                    action_indices.append(action_index)
            adaptive.update_context(x, u, d, target)

    progress_arr = np.asarray(progress_all)
    err_icl = np.asarray(err_icl_all)
    err_static = np.asarray(err_static_all)
    err_persistence = np.asarray(err_persistence_all)
    err_positive_nominal = np.asarray(err_positive_nominal_all)
    residual_icl = np.asarray(residual_icl_all)
    residual_static = np.asarray(residual_static_all)
    residual_persistence = np.asarray(residual_persistence_all)
    residual_positive_nominal = np.asarray(residual_positive_nominal_all)
    centers, mean_icl = surrogate_error_by_progress(progress_arr, err_icl, nbins=nbins)
    centers_static, mean_static = surrogate_error_by_progress(progress_arr, err_static, nbins=nbins)
    if not np.array_equal(centers, centers_static):
        raise RuntimeError("ICL and no-context bin centers diverged")
    centers_persistence, mean_persistence = surrogate_error_by_progress(
        progress_arr, err_persistence, nbins=nbins
    )
    if not np.array_equal(centers, centers_persistence):
        raise RuntimeError("ICL and persistence bin centers diverged")
    mean_positive_nominal = np.asarray([], dtype=float)
    if positive_nominal is not None:
        centers_nominal, mean_positive_nominal = surrogate_error_by_progress(
            progress_arr, err_positive_nominal, nbins=nbins
        )
        if not np.array_equal(centers, centers_nominal):
            raise RuntimeError("ICL and positive-nominal bin centers diverged")

    available_horizons = tuple(
        value for value in rollout_horizons if int(value) <= n_steps
    )
    free_rollout = _free_rollout_metrics(
        tasks,
        horizons=available_horizons,
        primary_channels=primary_channels,
        state_scale=state_scale,
        surrogate_kwargs=surrogate_kwargs,
        positive_nominal=positive_nominal,
    )
    if source == "synthetic_van_henten":
        action_response = _action_response_summary(
            action_icl, action_static, action_indices, action_probe_fraction
        )
    else:
        action_response = {
            "available": False,
            "status": "unavailable_from_observational_logs",
            "reason": (
                "The Koidra records contain logged actuator proxies but no paired "
                "counterfactual outcomes, so action-response accuracy is not identifiable."
            ),
        }

    one_step_predictors = {
        "persistence": {
            "definition": "copy_current_measured_state_to_next_step",
            **_one_step_predictor_summary(
                residual_persistence, primary_channels
            ),
        },
        "zero_context_residual": {
            "definition": "positive_nominal_plus_zero_context_transformer_residual"
            if positive_nominal is not None
            else "zero_context_surrogate",
            **_one_step_predictor_summary(residual_static, primary_channels),
        },
        "adaptive_residual": {
            "definition": "positive_nominal_plus_observed_context_transformer_residual"
            if positive_nominal is not None
            else "observed_context_surrogate",
            **_one_step_predictor_summary(residual_icl, primary_channels),
        },
    }
    if positive_nominal is not None:
        one_step_predictors = {
            "persistence": one_step_predictors["persistence"],
            "positive_nominal": {
                "definition": "sign_constrained_three_state_climate_nominal",
                **_one_step_predictor_summary(
                    residual_positive_nominal, primary_channels
                ),
            },
            "zero_context_residual": one_step_predictors[
                "zero_context_residual"
            ],
            "adaptive_residual": one_step_predictors["adaptive_residual"],
        }
    one_step = {
        "definition": "one_step_prediction_from_current_measured_state_and_logged_inputs",
        "future_target_assimilation": False,
        "future_measured_state_used": False,
        "predictor_order": list(one_step_predictors),
        "predictors": one_step_predictors,
    }

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_sha256:
        raise RuntimeError("checkpoint changed during evaluation")

    return {
        "progress": progress_arr,
        "err_icl": err_icl,
        "err_no_context": err_static,
        "err_persistence": err_persistence,
        "err_positive_nominal": err_positive_nominal,
        "bin_centers": centers,
        "mean_icl": mean_icl,
        "mean_no_context": mean_static,
        "mean_persistence": mean_persistence,
        "mean_positive_nominal": mean_positive_nominal,
        "rmse_icl": float(np.sqrt(np.mean(err_icl**2))),
        "rmse_no_context": float(np.sqrt(np.mean(err_static**2))),
        "primary_metric": (
            "normalized_rmse_measured_climate_C_T_H"
            if source == "koidra_climate_transitions_v2"
            else "normalized_rmse_all_states_W_C_T_H"
        ),
        "error_normalization": {
            "source": state_scale_source,
            "state_scale": state_scale.tolist(),
        },
        "channel_rmse_icl": np.sqrt(np.mean(residual_icl**2, axis=0)).tolist(),
        "channel_rmse_no_context": np.sqrt(np.mean(residual_static**2, axis=0)).tolist(),
        "response_channels": (
            list(KOIDRA_STATE_CHANNELS)
            if source == "koidra_climate_transitions_v2"
            else ["W", "C", "T", "H"]
        ),
        "rmse_all_states_icl": float(np.sqrt(np.mean(residual_icl**2))),
        "rmse_all_states_no_context": float(np.sqrt(np.mean(residual_static**2))),
        "persistence": {
            "definition": "copy_current_measured_state_to_next_step",
            "future_target_assimilation": False,
            "rmse_all_states": float(np.sqrt(np.mean(residual_persistence**2))),
            "channel_rmse": np.sqrt(np.mean(residual_persistence**2, axis=0)).tolist(),
        },
        "positive_nominal": (
            {
                "available": True,
                **one_step_predictors["positive_nominal"],
            }
            if positive_nominal is not None
            else {"available": False, "reason": "not_a_Koidra_climate_checkpoint"}
        ),
        "one_step": one_step,
        "free_rollout": free_rollout,
        "action_response": action_response,
        "checkpoint_metadata": metadata,
        "checkpoint_sha256": checkpoint_sha256,
        "evaluation_identity": evaluation_identity,
    }
