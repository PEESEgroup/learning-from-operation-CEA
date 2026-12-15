"""Experiment runner: config -> env + controller -> rollout -> metrics + figures.

Builds the controller named in the config (in_context_mpc / online_ridge_mpc /
det_mpc / pid / thermostat), runs one lettuce cycle on the greenhouse env, logs KPIs and figures
to the record, and returns (ys, us, infos, metrics).  This is the single entry
point an agent calls to produce a result.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import platform
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from common.config import ExperimentConfig, validate_config
from common.params import EconomicParams
from modeling import GreenhouseEnv, RegimeBank
from modeling.energy import ResourceSchedule
from experiments import metrics as M
from experiments import registry as R


def _source_tree_fingerprint(root: Path) -> str:
    """Hash source/config/document files, including relevant untracked files."""
    raw = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    )
    allowed_suffixes = {".py", ".yaml", ".yml", ".toml", ".md", ".bib", ".txt"}
    digest = hashlib.sha256()
    for item in sorted(path for path in raw.split(b"\0") if path):
        relative = Path(item.decode())
        if (
            relative.parts[:2] == ("experiments", "records")
            and relative.name != "README.md"
        ):
            continue
        if relative.suffix not in allowed_suffixes:
            continue
        path = root / relative
        if not path.is_file():
            continue
        digest.update(str(relative).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_weather(cfg: ExperimentConfig):
    source = getattr(cfg.model, "weather_source", "synthetic")
    if source in ("", "synthetic", None):
        return None
    if source in ("koidra_lettuce_2022_1", "koidra", "koidra_lettuce"):
        from modeling.koidra_lettuce import KoidraLettuceWeather

        root = getattr(cfg.model, "data_root", "") or None
        return KoidraLettuceWeather(root=root, dt=cfg.model.dt_seconds)
    raise ValueError(f"unknown model.weather_source: {source}")


def build_resource_schedule(cfg: ExperimentConfig) -> ResourceSchedule:
    return ResourceSchedule(
        interval_seconds=(
            cfg.controller.resource_schedule_interval_hours * 3600.0
        ),
        co2_price_multipliers=tuple(cfg.controller.co2_price_multipliers),
        heat_price_multipliers=tuple(cfg.controller.heat_price_multipliers),
        co2_availability_multipliers=tuple(
            cfg.controller.co2_availability_multipliers
        ),
    )


def _true_actuator_gain(cfg: ExperimentConfig) -> np.ndarray:
    """Episode gain used only by the simulated plant and privileged oracle."""

    return np.array(
        [
            cfg.model.true_co2_actuator_gain,
            1.0,
            cfg.model.true_heat_actuator_gain,
        ],
        dtype=float,
    )


def _nominal_actuator_gain(cfg: ExperimentConfig) -> np.ndarray:
    """Mean gain assumption available to every non-oracle controller."""

    return np.array(
        [
            cfg.model.nominal_co2_actuator_gain,
            1.0,
            cfg.model.nominal_heat_actuator_gain,
        ],
        dtype=float,
    )


def _resolved_optional_path(value) -> Optional[str]:
    """Return a stable absolute path for optional checkpoint data contracts."""
    if value in (None, ""):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = R.ROOT / path
    return str(path.resolve())


def _biological_calibration_artifact(value) -> tuple[Optional[str], Optional[str]]:
    """Resolve and fingerprint the real-data-informed biological prior."""
    resolved = _resolved_optional_path(value)
    if resolved is None:
        return None, None
    path = Path(resolved)
    if not path.is_file():
        raise FileNotFoundError(
            f"model.biological_calibration_path does not exist: {path}"
        )
    return resolved, hashlib.sha256(path.read_bytes()).hexdigest()


def _biological_calibration_metadata(value) -> dict[str, Any]:
    """Describe the calibration without conflating release and schema versions.

    The current artifact directory is named ``lettuce_biology_v3``, while the
    validated JSON contract is ``lettuce_biological_calibration_v2``.  Keep the
    prior label version-free and expose the schema and active directions as
    separate machine-readable fields.
    """
    resolved, sha256 = _biological_calibration_artifact(value)
    if resolved is None:
        return {
            "biological_calibration_path": None,
            "biological_calibration_sha256": None,
            "biological_calibration_schema": None,
            "biological_active_regime_directions": [],
            "biological_effective_latent_dimension": None,
            "biological_regime_prior": "unfitted_synthetic_generator",
        }

    from modeling.biological_calibration import CalibratedBiologicalPrior

    prior = CalibratedBiologicalPrior.load(resolved)
    return {
        "biological_calibration_path": resolved,
        "biological_calibration_sha256": sha256,
        "biological_calibration_schema": prior.schema_version,
        "biological_active_regime_directions": list(
            prior.active_regime_directions
        ),
        "biological_effective_latent_dimension": prior.latent_dim,
        "biological_regime_prior": "calibrated_simulation_prior",
    }


def _true_plant_params(cfg: ExperimentConfig):
    """Return the plant's coefficients, perturbed away from the published ones.

    The controller's nominal model is always built from the published values, so
    any factor other than one here is a structural mismatch the offline task
    family never contained: the crop-response regimes vary carbon gain and
    canopy area, never the ventilation, envelope, or latent-transfer structure.
    Returns None when nothing is perturbed, so the default path is untouched.
    """

    from common.params import VanHentenParams

    factors = {
        "c_vent_q": float(cfg.model.true_vent_heat_gain),
        "c_trans_q": float(cfg.model.true_envelope_heat_gain),
        "c_trans_mass": float(cfg.model.true_transpiration_gain),
        "c_leak": float(cfg.model.true_leak_gain),
    }
    if all(value == 1.0 for value in factors.values()):
        return None
    published = VanHentenParams()
    return replace(
        published,
        **{
            name: getattr(published, name) * factor
            for name, factor in factors.items()
        },
    )


def _nominal_prior_for_config(cfg: ExperimentConfig, *, progress: float = 0.0):
    """Build the deterministic latent-zero prior required by residual checkpoints."""

    from algorithm.icl_surrogate import StageAwareNominalLinearizer
    from modeling.actuator_gain import EffectiveActionModel
    from modeling.biological_calibration import CalibratedBiologicalPrior
    from modeling.van_henten import VanHentenModel

    resolved = _resolved_optional_path(cfg.model.biological_calibration_path)
    calibration = CalibratedBiologicalPrior.load(resolved) if resolved else None
    return StageAwareNominalLinearizer(
        EffectiveActionModel(
            VanHentenModel(transpiration=cfg.model.transpiration),
            _nominal_actuator_gain(cfg),
        ),
        dt=cfg.model.dt_seconds,
        calibration=calibration,
        progress=progress,
    )


def _contract_equal(got, wanted) -> bool:
    """Compare checkpoint contract values without rejecting harmless float types."""
    if isinstance(wanted, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(wanted):
            return False
        return all(
            _contract_equal(item_got, item_wanted)
            for item_got, item_wanted in zip(got, wanted)
        )
    if isinstance(wanted, float):
        try:
            return bool(np.isclose(float(got), wanted, rtol=0.0, atol=1e-12))
        except (TypeError, ValueError):
            return False
    return got == wanted


def _append_contract_mismatch(mismatches, name: str, got, wanted) -> None:
    if not _contract_equal(got, wanted):
        mismatches.append(f"{name}: checkpoint={got!r}, config={wanted!r}")


def _append_biological_calibration_mismatches(
    mismatches,
    train_meta: dict,
    configured_value,
) -> None:
    """Match a calibration by content so moving a checkout is harmless."""
    trained_path = _resolved_optional_path(
        train_meta.get("biological_calibration_path")
    )
    configured_path, configured_sha = _biological_calibration_artifact(
        configured_value
    )
    trained_sha = train_meta.get("biological_calibration_sha256")
    if trained_sha is not None:
        _append_contract_mismatch(
            mismatches,
            "biological_calibration_sha256",
            trained_sha,
            configured_sha,
        )
    elif trained_path != configured_path:
        # Legacy checkpoints without a content digest retain the old strict
        # path check; accepting a relocated file is safe only when identity can
        # be established from its recorded SHA-256.
        mismatches.append(
            "biological_calibration_path: "
            f"checkpoint={trained_path!r}, config={configured_path!r}"
        )


def build_controller(cfg: ExperimentConfig, env: GreenhouseEnv):
    validate_config(cfg)
    kind = cfg.controller.kind
    # Controllers must optimize against the exact constraints, actuator limits,
    # economics, and physical parameters used by the plant environment.
    cons, limits = env.cons, env.limits
    if kind in ("pid",):
        from algorithm.baselines import PIDController

        controller = PIDController(cons, limits)
        controller.backend_metadata = {"backend": "pid"}
        return controller
    if kind in ("thermostat",):
        from algorithm.baselines import ThermostatController

        controller = ThermostatController(cons, limits)
        controller.backend_metadata = {"backend": "thermostat"}
        return controller
    if kind in ("on_off",):
        from algorithm.baselines import OnOffController
        from common.config import on_off_tuning_from_config

        tuning = on_off_tuning_from_config(cfg.controller)
        controller = OnOffController(cons, limits, tuning)
        controller.backend_metadata = {
            "backend": "on_off_relay",
            "on_off_tuning": tuning.as_dict(),
            "on_off_day_setpoints": controller.setpoints(day=True),
            "on_off_night_setpoints": controller.setpoints(day=False),
            "on_off_command_alphabet": (
                "binary per actuator; the shared plant-side actuator rate limit "
                "then ramps every commanded step change"
            ),
        }
        return controller

    # MPC family needs a weather preview + a linearizer.
    # Default preview is NON-learned (persistence / external forecast); the LSTM
    # is optional. In-context learning is reserved for the crop biology.
    from algorithm.in_context_mpc import InContextMPC

    fk = cfg.controller.forecaster
    forecast_metadata = {"forecaster": fk}
    if fk == "perfect":
        from algorithm.forecasting import PerfectForecaster

        forecaster = PerfectForecaster(
            window=cfg.controller.forecast_window,
            noise_std=getattr(cfg.controller, "forecast_noise_std", 0.0),
            seed=cfg.run.seed,
        )
    elif fk == "lstm":
        from algorithm.lstm_forecaster import load_lstm_forecaster

        forecast_path = Path(cfg.controller.forecaster_checkpoint).expanduser()
        if not forecast_path.is_absolute():
            forecast_path = R.ROOT / forecast_path
        if not forecast_path.is_file():
            raise FileNotFoundError(
                "forecaster='lstm' requires a trained checkpoint; missing: "
                f"{forecast_path}. Run scripts/train_weather_forecaster.py first."
            )
        forecaster, forecast_train_meta = load_lstm_forecaster(forecast_path)
        forecast_mismatches = []
        for name, expected in (
            ("window", cfg.controller.forecast_window),
            ("hidden", cfg.controller.lstm_hidden),
            ("layers", cfg.controller.lstm_layers),
        ):
            if getattr(forecaster, name) != expected:
                forecast_mismatches.append(
                    f"{name}: checkpoint={getattr(forecaster, name)}, config={expected}"
                )
        if float(forecast_train_meta.get("dt_seconds", -1)) != float(
            cfg.model.dt_seconds
        ):
            forecast_mismatches.append(
                "dt_seconds: "
                f"checkpoint={forecast_train_meta.get('dt_seconds')}, "
                f"config={cfg.model.dt_seconds}"
            )
        if forecast_train_meta.get("weather_source") != cfg.model.weather_source:
            forecast_mismatches.append(
                "weather_source: "
                f"checkpoint={forecast_train_meta.get('weather_source')!r}, "
                f"config={cfg.model.weather_source!r}"
            )
        data_root = getattr(env.weather, "root", None)
        data_file = Path(data_root) / "weather.csv" if data_root else None
        if data_file and data_file.is_file():
            current_sha = hashlib.sha256(data_file.read_bytes()).hexdigest()
            if forecast_train_meta.get("data_sha256") != current_sha:
                forecast_mismatches.append(
                    "weather data SHA-256 differs from the LSTM checkpoint"
                )
        if forecast_mismatches:
            raise ValueError(
                "incompatible LSTM checkpoint: " + "; ".join(forecast_mismatches)
            )
        forecast_metadata.update(
            {
                "forecaster_checkpoint": str(forecast_path.resolve()),
                "forecaster_checkpoint_sha256": hashlib.sha256(
                    forecast_path.read_bytes()
                ).hexdigest(),
                "forecaster_training": forecast_train_meta,
            }
        )
    elif fk == "persistence":
        from algorithm.forecasting import PersistenceForecaster

        forecaster = PersistenceForecaster(window=cfg.controller.forecast_window)
    else:  # validate_config normally catches this first
        raise ValueError(f"unknown controller.forecaster: {fk}")

    if kind == "in_context_mpc":
        surrogate_path = Path(cfg.controller.surrogate_checkpoint).expanduser()
        if not surrogate_path.is_absolute():
            surrogate_path = R.ROOT / surrogate_path
        if not surrogate_path.is_file():
            raise FileNotFoundError(
                "in_context_mpc requires a trained surrogate; missing checkpoint: "
                f"{surrogate_path}. Run scripts/train_surrogate.py first."
            )
        from algorithm.train_icl import load_surrogate
        from algorithm.icl_surrogate import ICLSurrogate

        model, x_center, x_scale, y_center, y_scale, train_meta = load_surrogate(
            surrogate_path
        )
        expected = cfg.transformer
        mismatches = []
        _append_contract_mismatch(
            mismatches, "architecture", getattr(model, "architecture", "transformer"),
            getattr(expected, "architecture", "transformer"),
        )
        for name, wanted in (
            ("d_model", expected.d_model),
            ("n_layers", expected.n_layers),
            ("n_heads", expected.n_heads),
            ("d_ff", expected.d_ff),
            ("dropout", expected.dropout),
            ("max_pairs", expected.max_context_pairs),
        ):
            got = getattr(model.cfg, name)
            if got != wanted:
                mismatches.append(f"{name}: checkpoint={got}, config={wanted}")
        trained_dt = train_meta.get("dt_seconds")
        if trained_dt is None or float(trained_dt) != float(cfg.model.dt_seconds):
            mismatches.append(
                f"dt_seconds: checkpoint={trained_dt}, config={cfg.model.dt_seconds}"
            )
        protocol = train_meta.get("context_protocol")
        if protocol != "chronological_variable_0_to_n":
            mismatches.append(f"context_protocol: checkpoint={protocol!r}")
        if train_meta.get("normalization") != "center_std_v1":
            mismatches.append(
                f"normalization: checkpoint={train_meta.get('normalization')!r}"
            )
        _append_contract_mismatch(
            mismatches,
            "target_representation",
            train_meta.get("target_representation"),
            cfg.transformer.target_representation,
        )
        _append_contract_mismatch(
            mismatches,
            "surrogate_mode",
            train_meta.get("surrogate_mode"),
            cfg.controller.surrogate_mode,
        )
        expected_source = (
            "synthetic_van_henten"
            if cfg.transformer.data_source == "synthetic"
            else "koidra_climate_transitions_v2"
        )
        trained_source = train_meta.get("data_source")
        if trained_source != expected_source:
            mismatches.append(
                f"data_source: checkpoint={trained_source!r}, config={expected_source!r}"
            )
        if cfg.transformer.data_source == "synthetic":
            trained_regime_seed = train_meta.get("regime_seed")
            if trained_regime_seed != cfg.model.regime_seed:
                mismatches.append(
                    f"regime_seed: checkpoint={trained_regime_seed}, config={cfg.model.regime_seed}"
                )
            if train_meta.get("transpiration") != cfg.model.transpiration:
                mismatches.append(
                    "transpiration: "
                    f"checkpoint={train_meta.get('transpiration')!r}, "
                    f"config={cfg.model.transpiration!r}"
                )
        else:
            from algorithm.data_generation import KOIDRA_SPLIT_PROTOCOL
            from modeling.koidra_lettuce import (
                KOIDRA_INPUT_CHANNELS,
                KOIDRA_MEASUREMENT_PROTOCOL,
                KOIDRA_PROGRESS_ROLE,
                KOIDRA_STATE_CHANNELS,
            )

            for name, wanted in (
                ("measurement_protocol", KOIDRA_MEASUREMENT_PROTOCOL),
                ("input_dimension", len(KOIDRA_INPUT_CHANNELS)),
                ("target_dimension", len(KOIDRA_STATE_CHANNELS)),
                ("task_progress_role", KOIDRA_PROGRESS_ROLE),
                ("biomass_interpolated", False),
                ("biomass_used_in_input", False),
                ("biomass_used_in_target", False),
                ("transpiration_role", "not_in_climate_transition_tensor"),
            ):
                _append_contract_mismatch(
                    mismatches, name, train_meta.get(name), wanted
                )
            if (model.cfg.dim_x, model.cfg.dim_y) != (10, 3):
                mismatches.append(
                    "Koidra checkpoint dimensions: "
                    f"checkpoint={(model.cfg.dim_x, model.cfg.dim_y)}, required={(10, 3)}"
                )

            if train_meta.get("eval_team") != cfg.transformer.koidra_eval_team:
                mismatches.append(
                    "koidra_eval_team: "
                    f"checkpoint={train_meta.get('eval_team')!r}, "
                    f"config={cfg.transformer.koidra_eval_team!r}"
                )
            if (
                train_meta.get("validation_team")
                != cfg.transformer.koidra_validation_team
            ):
                mismatches.append(
                    "koidra_validation_team: "
                    f"checkpoint={train_meta.get('validation_team')!r}, "
                    f"config={cfg.transformer.koidra_validation_team!r}"
                )
            if train_meta.get("koidra_split_protocol") != KOIDRA_SPLIT_PROTOCOL:
                mismatches.append(
                    "koidra_split_protocol: "
                    f"checkpoint={train_meta.get('koidra_split_protocol')!r}, "
                    f"required={KOIDRA_SPLIT_PROTOCOL!r}"
                )
            try:
                from modeling.koidra_lettuce import KoidraLettuceDataset

                dataset = KoidraLettuceDataset(root=cfg.model.data_root or None)
                train_teams = set(train_meta.get("teams", ()))
                validation_metadata = train_meta.get("validation_dataset") or {}
                validation_teams = set(validation_metadata.get("teams", ()))
                eval_team = cfg.transformer.koidra_eval_team
                validation_team = cfg.transformer.koidra_validation_team
                if (
                    eval_team in train_teams
                    or eval_team in validation_teams
                    or validation_team in train_teams
                    or validation_teams != {validation_team}
                ):
                    mismatches.append(
                        "Koidra checkpoint team sets are not disjoint across "
                        "train/validation/test"
                    )
                current_sha = dataset.transition_fingerprint(
                    tuple(sorted(train_teams))
                )
                if train_meta.get("data_sha256") != current_sha:
                    mismatches.append(
                        "Koidra transition data SHA-256 differs from the checkpoint"
                    )
                validation_sha = dataset.transition_fingerprint(
                    tuple(sorted(validation_teams))
                )
                if validation_metadata.get("data_sha256") != validation_sha:
                    mismatches.append(
                        "Koidra validation data SHA-256 differs from the checkpoint"
                    )
            except (FileNotFoundError, ValueError) as exc:
                mismatches.append(f"Koidra transition data unavailable: {exc}")
        if train_meta.get("n_tasks") != cfg.transformer.n_train_regimes:
            mismatches.append(
                "n_train_regimes: "
                f"checkpoint={train_meta.get('n_tasks')}, "
                f"config={cfg.transformer.n_train_regimes}"
            )
        expected_validation_regimes = max(
            1,
            int(
                np.ceil(
                    cfg.transformer.n_train_regimes
                    * cfg.transformer.validation_fraction
                )
            ),
        )
        if train_meta.get("n_validation_tasks") != expected_validation_regimes:
            mismatches.append(
                "n_validation_regimes: "
                f"checkpoint={train_meta.get('n_validation_tasks')}, "
                f"config={expected_validation_regimes}"
            )
        if train_meta.get("n_pairs") != cfg.transformer.n_pairs_per_task:
            mismatches.append(
                "n_pairs_per_task: "
                f"checkpoint={train_meta.get('n_pairs')}, "
                f"config={cfg.transformer.n_pairs_per_task}"
            )
        if train_meta.get("train_steps") != cfg.transformer.train_steps:
            mismatches.append(
                "train_steps: "
                f"checkpoint={train_meta.get('train_steps')}, "
                f"config={cfg.transformer.train_steps}"
            )
        for name, wanted in (
            ("learning_rate", cfg.transformer.lr),
            ("rollout_steps", cfg.transformer.rollout_steps),
            ("rollout_loss_weight", cfg.transformer.rollout_loss_weight),
            (
                "action_sensitivity_loss_weight",
                cfg.transformer.action_sensitivity_loss_weight,
            ),
            ("action_probe_fraction", cfg.transformer.action_probe_fraction),
            ("action_probe_delta_frac", cfg.transformer.action_probe_delta_frac),
            ("validation_fraction", cfg.transformer.validation_fraction),
            ("early_stopping_patience", cfg.transformer.patience),
            ("training_weather_seeds", cfg.transformer.training_weather_seeds),
        ):
            _append_contract_mismatch(
                mismatches, name, train_meta.get(name), wanted
            )
        training_seed = train_meta.get("seed")
        if training_seed not in cfg.transformer.training_seeds:
            mismatches.append(
                "seed: "
                f"checkpoint={training_seed!r}, "
                f"config allowed={cfg.transformer.training_seeds!r}"
            )
        if cfg.transformer.data_source == "synthetic":
            training_dataset = train_meta.get("training_dataset") or {}
            _append_contract_mismatch(
                mismatches,
                "training_policies",
                training_dataset.get("policy_names"),
                cfg.transformer.training_policies,
            )
            _append_contract_mismatch(
                mismatches,
                "training_policy_weights",
                training_dataset.get("policy_weights"),
                cfg.transformer.training_policy_weights,
            )
            _append_biological_calibration_mismatches(
                mismatches,
                train_meta,
                cfg.model.biological_calibration_path,
            )
            if cfg.transformer.target_representation == "physics_residual_v1":
                expected_nominal_contract = _nominal_prior_for_config(cfg).contract
                _append_contract_mismatch(
                    mismatches,
                    "nominal_prior_contract",
                    train_meta.get("nominal_prior_contract"),
                    expected_nominal_contract,
                )
                _append_contract_mismatch(
                    mismatches,
                    "rollout_transition_contract",
                    train_meta.get("rollout_transition_contract"),
                    "recursive_nonlinear_nominal_from_previous_prediction_v2",
                )
                _append_contract_mismatch(
                    mismatches,
                    "rollout_future_state_assimilation",
                    train_meta.get("rollout_future_state_assimilation"),
                    False,
                )
        if cfg.controller.n_context > model.cfg.max_pairs:
            mismatches.append(
                f"n_context={cfg.controller.n_context} exceeds checkpoint max_pairs={model.cfg.max_pairs}"
            )
        if mismatches:
            raise ValueError("incompatible ICL checkpoint: " + "; ".join(mismatches))
        if cfg.transformer.data_source == "koidra":
            raise ValueError(
                "the Koidra checkpoint predicts measured climate [C,T,H] only and is "
                "evaluation-only; it cannot drive the four-state [W,C,T,H] MPC. "
                "Use scripts/evaluate_surrogate.py for this protocol."
            )
        base_linearizer = None
        if cfg.transformer.target_representation == "physics_residual_v1":
            base_linearizer = _nominal_prior_for_config(
                cfg,
                progress=env.regime.progress(env.t),
            )
        lin = ICLSurrogate(
            model,
            n_context=cfg.controller.n_context,
            x_center=x_center,
            x_scale=x_scale,
            y_center=y_center,
            y_scale=y_scale,
            target_representation=cfg.transformer.target_representation,
            base_linearizer=base_linearizer,
            context_component_mode=cfg.controller.context_component_mode,
        )
        checkpoint_sha = hashlib.sha256(surrogate_path.read_bytes()).hexdigest()
        backend_metadata = {
            "backend": "learned_icl",
            "checkpoint": str(surrogate_path.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_training": train_meta,
            "context_component_mode": cfg.controller.context_component_mode,
            "nominal_prior_contract": (
                base_linearizer.contract if base_linearizer is not None else None
            ),
        }
        sync_crop_mult = False
    elif kind == "online_ridge_mpc":
        from algorithm.online_ridge import (
            OnlineRidgeResidualLinearizer,
            load_online_ridge_checkpoint,
        )

        ridge_path = Path(cfg.controller.online_ridge_checkpoint).expanduser()
        if not ridge_path.is_absolute():
            ridge_path = R.ROOT / ridge_path
        surrogate_path = Path(cfg.controller.surrogate_checkpoint).expanduser()
        if not surrogate_path.is_absolute():
            surrogate_path = R.ROOT / surrogate_path
        calibration_path, calibration_sha = _biological_calibration_artifact(
            cfg.model.biological_calibration_path
        )
        checkpoint = load_online_ridge_checkpoint(
            ridge_path,
            dataset_cache_path=(
                surrogate_path.parent
                / "policy_training_dataset_v2_stage_mean.npz"
            ),
            calibration_path=calibration_path,
            transformer_checkpoint_path=surrogate_path,
            training_manifest_path=surrogate_path.parent / "training_manifest.json",
        )
        base_linearizer = _nominal_prior_for_config(
            cfg,
            progress=env.regime.progress(env.t),
        )
        cache_contract = checkpoint.metadata.get("cache_contract")
        if not isinstance(cache_contract, dict):
            raise ValueError("online ridge checkpoint lacks its policy-cache contract")
        expected_validation_tasks = max(
            1,
            int(
                np.ceil(
                    cfg.transformer.n_train_regimes
                    * cfg.transformer.validation_fraction
                )
            ),
        )
        expected_cache_contract = {
            "schema": "policy_training_dataset_v2_stage_mean",
            "n_tasks": cfg.transformer.n_train_regimes,
            "n_validation_tasks": expected_validation_tasks,
            "n_pairs": cfg.transformer.n_pairs_per_task,
            "dt_seconds": float(cfg.model.dt_seconds),
            "data_generation_seed": 0,
            "regime_seed": cfg.model.regime_seed,
            "training_policies": list(cfg.transformer.training_policies),
            "training_policy_weights": list(
                cfg.transformer.training_policy_weights
            ),
            "training_weather_seeds": list(
                cfg.transformer.training_weather_seeds
            ),
            "validation_weather_seeds": [
                int(seed) + 10_000
                for seed in cfg.transformer.training_weather_seeds
            ],
            "transpiration": cfg.model.transpiration,
            "mpc_data_horizon": cfg.controller.horizon,
            "action_dither_std_frac": 0.02,
            "action_probe_delta_frac": cfg.transformer.action_probe_delta_frac,
            "biological_calibration_sha256": calibration_sha,
            "nominal_prior_contract": base_linearizer.contract,
        }
        ridge_contract_mismatches = []
        for field, expected_value in expected_cache_contract.items():
            _append_contract_mismatch(
                ridge_contract_mismatches,
                f"policy_cache.{field}",
                cache_contract.get(field),
                expected_value,
            )
        if ridge_contract_mismatches:
            raise ValueError(
                "incompatible online ridge checkpoint: "
                + "; ".join(ridge_contract_mismatches)
            )
        artifact_fingerprint = checkpoint.metadata.get("calibration_fingerprint")
        nominal_fingerprint = base_linearizer.contract.get(
            "calibration_fingerprint"
        )
        if artifact_fingerprint != nominal_fingerprint:
            raise ValueError(
                "online ridge artifact and configured nominal prior use different "
                "calibration fingerprints"
            )
        lin = OnlineRidgeResidualLinearizer(
            base_linearizer,
            checkpoint,
            n_context=cfg.controller.n_context,
        )
        checkpoint_sha = hashlib.sha256(ridge_path.read_bytes()).hexdigest()
        backend_metadata = {
            "backend": "online_ridge_residual",
            "checkpoint": str(ridge_path.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_training": dict(checkpoint.metadata),
            "online_ridge_selected_lambda": checkpoint.selected_lambda,
            "online_ridge_window_size": checkpoint.window_size,
            "online_ridge_prior": "offline_train_cache_theta0",
            "online_ridge_update": "causal_completed_transition_sliding_ridge",
            "nominal_prior_contract": base_linearizer.contract,
            "nominal_model_basis": "calibrated_mean_nominal",
        }
        sync_crop_mult = False
    elif kind in ("det_mpc", "oracle_mpc", "robust_mpc"):
        from algorithm.linearizer import AnalyticLinearizer

        sync_crop_mult = kind == "oracle_mpc"
        if sync_crop_mult:
            lin = AnalyticLinearizer(model=env.model, dt=cfg.model.dt_seconds)
            backend = "analytic_oracle"
        else:
            lin = _nominal_prior_for_config(
                cfg,
                progress=env.regime.progress(env.t),
            )
            backend = (
                "analytic_robust"
                if kind == "robust_mpc"
                else "analytic_nominal"
            )
        backend_metadata = {
            "backend": backend,
            "nominal_prior_contract": (
                None if sync_crop_mult else lin.contract
            ),
            "nominal_model_basis": (
                "true_latent_oracle" if sync_crop_mult else "calibrated_mean_nominal"
            ),
        }
    else:
        raise ValueError(f"unknown controller kind: {kind}")

    controller = InContextMPC(
        lin,
        forecaster,
        horizon=cfg.controller.horizon,
        dt=cfg.model.dt_seconds,
        econ=env.econ.p,
        cons=cons,
        limits=limits,
        vhp=env.model.p,
        r_effort=cfg.controller.r_effort,
        slack_penalty=cfg.controller.slack_penalty,
        energy_scope=cfg.controller.energy_scope,
        sync_crop_mult=sync_crop_mult,
        robust_state_uncertainty=(
            cfg.controller.robust_state_uncertainty
            if cfg.controller.robust_tightening
            else np.zeros(4)
        ),
        linearization_mode=cfg.controller.linearization_mode,
        linearization_iterations=cfg.controller.linearization_iterations,
        resource_schedule=env.resource_schedule,
        co2_budget_kg_m2=cfg.controller.co2_budget_kg_m2,
        co2_budget_window_seconds=(
            cfg.controller.co2_budget_window_hours * 3600.0
        ),
        terminal_biomass_value_multiplier=(
            cfg.controller.terminal_biomass_value_multiplier
        ),
    )
    backend_metadata.update(forecast_metadata)
    backend_metadata.update(
        {
            "surrogate_mode": (
                cfg.controller.surrogate_mode
                if kind in {"in_context_mpc", "online_ridge_mpc"}
                else "analytic"
            ),
            "target_representation": (
                cfg.transformer.target_representation
                if kind in {"in_context_mpc", "online_ridge_mpc"}
                else "analytic_transition"
            ),
            "linearization_mode": cfg.controller.linearization_mode,
            "linearization_iterations": cfg.controller.linearization_iterations,
            "robust_tightening": cfg.controller.robust_tightening,
            "robust_state_uncertainty": (
                list(cfg.controller.robust_state_uncertainty)
                if cfg.controller.robust_tightening
                else [0.0, 0.0, 0.0, 0.0]
            ),
            "resource_schedule": env.resource_schedule.as_dict(),
            "co2_budget_kg_m2": cfg.controller.co2_budget_kg_m2,
            "co2_budget_window_hours": (
                cfg.controller.co2_budget_window_hours
            ),
            "terminal_biomass_value_multiplier": (
                cfg.controller.terminal_biomass_value_multiplier
            ),
            "controller_assumed_actuator_gain": (
                np.asarray(env.model.actuator_gain, dtype=float).tolist()
                if kind == "oracle_mpc"
                else _nominal_actuator_gain(cfg).tolist()
            ),
            "controller_gain_information_access": (
                "privileged_true_episode_gain"
                if kind == "oracle_mpc"
                else "nominal_mean_only"
            ),
        }
    )
    controller.backend_metadata = backend_metadata
    return controller


def run(
    cfg: ExperimentConfig,
    regime_split: Optional[str] = None,
    regime_idx: Optional[int] = None,
    make_figures: bool = True,
):
    cfg = copy.deepcopy(cfg)
    if regime_split is not None:
        cfg.run.regime_split = regime_split
    if regime_idx is not None:
        cfg.run.regime_idx = regime_idx
    validate_config(cfg)
    if (
        cfg.controller.kind == "in_context_mpc"
        and cfg.transformer.data_source == "koidra"
    ):
        # Fail before weather construction or dataset access.  Reference is a
        # prediction-only test holdout and must never be opened by the
        # four-state closed-loop runner.
        raise ValueError(
            "the Koidra climate checkpoint is evaluation-only and cannot drive "
            "the four-state [W,C,T,H] closed-loop MPC; use "
            "scripts/evaluate_surrogate.py"
        )
    biological_calibration_metadata = _biological_calibration_metadata(
        cfg.model.biological_calibration_path
    )
    calibration_path = biological_calibration_metadata[
        "biological_calibration_path"
    ]
    weather = build_weather(cfg)
    initial_state = None
    weather_t0 = 0.0
    measured_transition = None
    if weather is not None and hasattr(weather, "duration_seconds"):
        preview_tail = (
            (cfg.controller.horizon - 1) * cfg.model.dt_seconds
            if cfg.controller.forecaster == "perfect"
            else 0.0
        )
        required = weather_t0 + cfg.run.horizon_days * 86400.0 + preview_tail
        if required > weather.duration_seconds:
            raise ValueError(
                f"weather coverage is {weather.duration_days:.2f} days but this run plus "
                f"preview requires {required / 86400.0:.2f} days"
            )
    economic_params = EconomicParams()
    resource_schedule = build_resource_schedule(cfg)
    env = GreenhouseEnv(
        dt=cfg.model.dt_seconds,
        horizon_days=cfg.run.horizon_days,
        season=cfg.model.season,
        seed=cfg.run.seed,
        biological_evolution=cfg.model.biological_evolution,
        transpiration=cfg.model.transpiration,
        weather=weather,
        econ=economic_params,
        energy_scope=tuple(cfg.controller.energy_scope),
        resource_schedule=resource_schedule,
        co2_budget_kg_m2=cfg.controller.co2_budget_kg_m2,
        co2_budget_window_seconds=(
            cfg.controller.co2_budget_window_hours * 3600.0
        ),
        actuator_gain=_true_actuator_gain(cfg),
        params=_true_plant_params(cfg),
    )
    # The trainer reserves the first n_train_regimes draws for fitting and the
    # next ceil(validation_fraction * n_train_regimes) for model selection.
    # Closed-loop evaluation starts only after both pools.
    n_validation_regimes = max(
        1,
        int(np.ceil(cfg.transformer.n_train_regimes * cfg.transformer.validation_fraction)),
    )
    bank = RegimeBank(
        n_train=cfg.transformer.n_train_regimes + n_validation_regimes,
        seed=cfg.model.regime_seed,
        calibration_path=calibration_path,
    )
    env.reset(
        regime=bank.get(cfg.run.regime_split, cfg.run.regime_idx),
        x0=initial_state,
        t0=weather_t0,
    )

    controller = build_controller(cfg, env)
    controller.backend_metadata.update(biological_calibration_metadata)
    ys, us, infos = env.rollout(controller)
    met = M.episode_metrics(ys, us, infos)

    metadata = dict(getattr(controller, "backend_metadata", {}))
    if hasattr(controller, "relay_switch_counts"):
        # Commanded relay transitions; a short-cycling audit for on/off control.
        metadata["on_off_relay_switch_counts"] = controller.relay_switch_counts
    metadata.update(
        {
            "regime_split": cfg.run.regime_split,
            "regime_idx": cfg.run.regime_idx,
            "reserved_training_regimes": cfg.transformer.n_train_regimes,
            "reserved_validation_regimes": n_validation_regimes,
            "weather_source": cfg.model.weather_source,
            "season": cfg.model.season,
            "resolved_data_root": str(getattr(weather, "root", "")),
            "weather_t0_seconds": weather_t0,
            "measured_transition_initialization": measured_transition is not None,
            # This audit-only provenance is added after the rollout; it is never
            # passed into the controller during action selection.
            "true_actuator_gain": _true_actuator_gain(cfg).tolist(),
            "controller_nominal_actuator_gain": (
                _nominal_actuator_gain(cfg).tolist()
            ),
        }
    )
    data_root = getattr(weather, "root", None)
    data_file = Path(data_root) / "weather.csv" if data_root else None
    if data_file and data_file.is_file():
        metadata["data_sha256"] = hashlib.sha256(data_file.read_bytes()).hexdigest()
    metadata["python_version"] = platform.python_version()
    metadata["software_versions"] = {}
    for package in ("numpy", "torch", "gurobipy", "scipy"):
        try:
            metadata["software_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metadata["software_versions"][package] = "not-installed"
    try:
        metadata["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=R.ROOT, text=True
        ).strip()
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=R.ROOT, text=True
        )
        metadata["git_dirty"] = bool(git_status.strip())
        metadata["source_tree_sha256"] = _source_tree_fingerprint(R.ROOT)
    except (OSError, subprocess.SubprocessError):
        metadata["git_commit"] = "unknown"
        metadata["git_dirty"] = None
        metadata["source_tree_sha256"] = "unknown"

    p = R.open_record(cfg, metadata)
    R.write_metrics(cfg, met, metadata)
    np.savez(
        p["results"] / "trajectory.npz",
        ys=ys,
        us=us,
        disturbances=np.array([i.d for i in infos]),
        energy=np.array([i.energy_cost for i in infos]),
        incremental_revenue=np.array([i.revenue for i in infos]),
        crop_value=np.array([i.crop_value for i in infos]),
        violations=np.array([[i.viol_T, i.viol_RH, i.viol_CO2] for i in infos]),
        progress=np.array([i.progress for i in infos]),
        crop_multipliers=np.array(
            [
                [
                    i.crop_mult.get(name, np.nan)
                    for name in (
                        "photo",
                        "lai",
                        "resp",
                        "yield",
                        "transpiration",
                    )
                ]
                for i in infos
            ]
        ),
        solver_status=np.array([i.solver_status for i in infos], dtype=str),
        solver_name=np.array([i.solver_name for i in infos], dtype=str),
        solver_error=np.array([i.solver_error for i in infos], dtype=str),
        controller_backend=np.array([i.controller_backend for i in infos], dtype=str),
        fallback=np.array([i.fallback_used for i in infos], dtype=bool),
        decide_seconds=np.array([i.decide_seconds for i in infos], dtype=float),
        context_seconds=np.array([i.context_seconds for i in infos], dtype=float),
        rollout_jacobian_seconds=np.array(
            [i.rollout_jacobian_seconds for i in infos], dtype=float
        ),
        qp_seconds=np.array([i.qp_seconds for i in infos], dtype=float),
        co2_price_multiplier=np.array(
            [i.co2_price_multiplier for i in infos], dtype=float
        ),
        heat_price_multiplier=np.array(
            [i.heat_price_multiplier for i in infos], dtype=float
        ),
        co2_availability_multiplier=np.array(
            [i.co2_availability_multiplier for i in infos], dtype=float
        ),
        co2_availability_violation=np.array(
            [i.co2_availability_violation for i in infos], dtype=float
        ),
        co2_budget_rolling_kg_m2=np.array(
            [i.co2_budget_rolling_kg_m2 for i in infos], dtype=float
        ),
        co2_budget_violation_kg_m2=np.array(
            [i.co2_budget_violation_kg_m2 for i in infos], dtype=float
        ),
        true_co2_actuator_gain=np.array(
            [i.true_co2_actuator_gain for i in infos], dtype=float
        ),
        true_heat_actuator_gain=np.array(
            [i.true_heat_actuator_gain for i in infos], dtype=float
        ),
    )

    if make_figures:
        from plotting import (
            PALETTE,
            plot_climate_trajectory,
            plot_growth,
            plot_control_actions,
        )

        t_days = (np.arange(len(ys)) + 1) * cfg.model.dt_seconds / 86400.0
        color = PALETTE.get(cfg.controller.kind, PALETTE["reference"])
        plot_climate_trajectory(
            t_days,
            ys,
            cons=env.cons,
            path=p["figures"] / "climate.png",
            title=f"Indoor climate under {metadata.get('backend', cfg.controller.kind)}",
            color=color,
        )
        plot_growth(t_days, ys[:, 0], path=p["figures"] / "growth.png")
        plot_control_actions(
            t_days,
            us,
            path=p["figures"] / "control.png",
            title=f"Control actions: {metadata.get('backend', cfg.controller.kind)}",
            color=color,
        )

    return ys, us, infos, met


if __name__ == "__main__":
    import argparse
    from common.config import load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/experiment_default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    _, _, _, met = run(cfg)
    print(
        "metrics:",
        {k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()},
    )
