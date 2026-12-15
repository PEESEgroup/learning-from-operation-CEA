"""Lightweight YAML-backed experiment configuration.

A single ``ExperimentConfig`` bundles the model, controller, and run settings so
an experiment is fully described (and hashable) by one file in ``configs/``.
This is what makes the repo *agent-friendly*: an agent edits a YAML and re-runs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class ModelConfig:
    kind: str = "van_henten"  # which plant model
    dt_seconds: int = 900  # 15 min sampling
    transpiration: str = "van_henten"  # van_henten | stanghellini
    biological_evolution: bool = True  # enable growth/cultivar regime drift
    regime_seed: int = 0
    # weather_source: synthetic | koidra_lettuce_2022_1
    weather_source: str = "synthetic"
    # Synthetic climatology used for closed-loop evaluation.  Real-data
    # providers ignore this label because their timestamps define the season.
    season: str = "winter"  # winter | spring | summer | autumn
    # Optional path to the Koidra lettuce dataset root. If blank, the loader uses
    # CEA_KOIDRA_LETTUCE_ROOT or auto-discovers the local parent CEA data folder.
    data_root: str = ""
    # Optional fitted biological-parameter artifact. An empty path means that the
    # synthetic RegimeBank prior is used and must be described as such.
    biological_calibration_path: str = ""
    # Episode-constant true actuator effectiveness.  These hidden plant gains
    # change delivered CO2/heating response, while commands, costs, and budgets
    # remain in the original actuator units.  Non-oracle controllers retain the
    # configured mean-gain nominal model; the oracle alone receives the true
    # plant wrapper.  Stage-2B uses unit nominal means.
    true_co2_actuator_gain: float = 1.0
    true_heat_actuator_gain: float = 1.0
    nominal_co2_actuator_gain: float = 1.0
    nominal_heat_actuator_gain: float = 1.0
    # Structural mismatch outside the offline task family.  These scale plant
    # coefficients only; the controller's nominal model keeps the published
    # values, so the residual model meets a structure it was never trained on.
    true_vent_heat_gain: float = 1.0  # scales c_vent_q, ventilation heat removal
    true_envelope_heat_gain: float = 1.0  # scales c_trans_q, envelope heat loss
    true_transpiration_gain: float = 1.0  # scales c_trans_mass, latent load
    true_leak_gain: float = 1.0  # scales c_leak, infiltration exchange


@dataclass
class ControllerConfig:
    kind: str = (
        # learned / nominal / oracle / robust MPC, PID, thermostat, on/off relay
        "in_context_mpc"
    )
    horizon: int = 15  # MPC prediction horizon (steps)
    n_context: int = 128  # ICL in-context example count (N_y)
    # Which part of the local affine model receives the causal context:
    # full | offset_only | jacobian_only.  The two partial modes are named
    # mechanism ablations; production/default behavior remains ``full``.
    context_component_mode: str = "full"
    # weather preview: persistence | perfect | lstm.  MPC-family configs must
    # declare this explicitly so controller comparisons cannot silently mix
    # forecast assumptions.  PID/thermostat do not use a weather preview.
    forecaster: str | None = None
    forecast_noise_std: float = 0.0  # NWP-error emulation for the 'perfect' preview
    forecast_window: int = 64  # look-back window (also LSTM T_x if used)
    forecaster_checkpoint: str = "results/lstm/weather_forecaster.pt"
    lstm_hidden: int = 64
    lstm_layers: int = 2
    objective: str = "profit"  # only implemented objective; others fail fast
    energy_scope: list = field(
        default_factory=lambda: ["grid_cost", "co2_cost", "crop_revenue"]
    )
    surrogate_checkpoint: str = "results/icl/icl_surrogate.pt"
    # Classical matched online-adaptation comparator.  The checkpoint stores
    # the train-only linear residual prior, validation-selected ridge strength,
    # normalization, and immutable hashes of its source artifacts.
    online_ridge_checkpoint: str = "results/online_ridge/online_ridge_residual.npz"
    # The legacy model learns the complete state increment; the proposed hybrid
    # model adds a learned residual to the analytic greenhouse transition.
    surrogate_mode: str = "learned_delta"  # learned_delta | physics_residual
    # Re-linearise along the predicted trajectory by default. ``frozen`` is kept
    # only as a named ablation and uses exactly one linearisation pass.
    linearization_mode: str = "trajectory"  # frozen | trajectory
    linearization_iterations: int = 2
    # Legacy compatibility field. Absolute-action penalties distort the
    # marginal resource prices in the economic objective, so this must remain
    # exactly zero. Actuator motion is bounded by the 10% rate constraints.
    r_effort: float = 0.0
    slack_penalty: float = 1e3
    # Optional decision-headroom contract.  The rolling-window CO2 budget is
    # enforced inside every MPC QP using the environment's realised usage
    # ledger; it is never implemented by clipping the selected action.
    co2_budget_kg_m2: float | None = None
    co2_budget_window_hours: float = 24.0
    # A rolling window longer than the prediction horizon is well defined: the
    # QP charges realised past usage through the environment's usage ledger and
    # constrains only the horizon remainder, so the rolling sum is respected
    # myopically rather than optimized over the whole window.  The default guard
    # still rejects that configuration, because every published experiment runs
    # without a budget and a silent horizon/window mismatch would be a bug.  Set
    # this flag to opt into a budget window longer than the horizon explicitly.
    allow_budget_window_over_horizon: bool = False
    resource_schedule_interval_hours: float = 1.0
    co2_price_multipliers: list = field(default_factory=lambda: [1.0])
    heat_price_multipliers: list = field(default_factory=lambda: [1.0])
    co2_availability_multipliers: list = field(default_factory=lambda: [1.0])
    # The existing telescoping crop-revenue term is represented explicitly as
    # a terminal biomass increment.  One preserves the historical objective.
    terminal_biomass_value_multiplier: float = 1.0
    # Per-step additive uncertainty in state units [kg/m2, kg/m3, degC, kg/m3].
    # Applied to any MPC controller only when robust_tightening is explicitly on.
    robust_tightening: bool = False
    robust_state_uncertainty: list = field(
        default_factory=lambda: [1e-5, 2e-5, 0.15, 1.5e-4]
    )
    # ------------------------------------------------------------------ #
    # Commissioning settings of the traditional two-position (on/off) relay
    # controller (``kind: on_off``).  These mirror algorithm.baselines.OnOffTuning
    # one-for-one and are ignored by every other controller kind.  Setpoints are
    # margins *inside* the study climate envelope so one tuning is meaningful
    # under both the day and the night band.
    # ------------------------------------------------------------------ #
    on_off_heat_setpoint_margin_c: float = 0.75  # [degC] above the band floor
    on_off_vent_setpoint_margin_c: float = 0.75  # [degC] below the band ceiling
    on_off_deadband_t_c: float = 1.0  # [degC] temperature relay hysteresis
    on_off_rh_setpoint_margin_pct: float = 5.0  # [%] below RH_max
    on_off_deadband_rh_pct: float = 4.0  # [%] humidity relay hysteresis
    on_off_co2_setpoint_margin_ppm: float = 100.0  # [ppm] below CO2_max
    on_off_deadband_co2_ppm: float = 100.0  # [ppm] CO2 relay hysteresis
    on_off_vent_min_frac: float = 0.0  # [-] continuous minimum ventilation
    on_off_min_dwell_steps: int = 1  # [steps] minimum ON/OFF dwell per relay
    on_off_co2_inhibit_when_venting: bool = True  # classical vent interlock


@dataclass
class TransformerConfig:
    d_model: int = 128  # embedding dim (edge-friendly default; paper used 512)
    n_layers: int = 6  # decoder blocks (paper used 12)
    n_heads: int = 4  # attention heads (paper used 8)
    d_ff: int = 512
    dropout: float = 0.0
    max_context_pairs: int = 128  # N_y
    lr: float = 1e-4
    train_steps: int = 1500
    n_train_regimes: int = 100
    n_pairs_per_task: int = 200
    data_source: str = "synthetic"  # synthetic | koidra
    koidra_eval_team: str = "Reference"
    koidra_validation_team: str = "CVA"
    # Closed-loop policy mixture used to cover the deployment state/action
    # distribution. Weather and optimiser training seeds are separate from the
    # evaluation seed in RunConfig to prevent silent reuse.
    training_policies: list = field(default_factory=lambda: ["exploration"])
    training_policy_weights: list = field(default_factory=lambda: [1.0])
    training_weather_seeds: list = field(default_factory=lambda: [100])
    training_seeds: list = field(default_factory=lambda: [0])
    # Prediction/control-aligned training objective.
    rollout_steps: int = 1
    rollout_loss_weight: float = 0.0
    action_sensitivity_loss_weight: float = 0.0
    action_probe_fraction: float = 0.0
    action_probe_delta_frac: float = 0.02
    target_representation: str = "state_delta_v1"
    validation_fraction: float = 0.1
    patience: int = 200
    architecture: str = "transformer"


@dataclass
class RunConfig:
    seed: int = 0
    horizon_days: int = 35  # one lettuce cycle
    out_dir: str = "results"
    tag: str = "default"
    regime_split: str = "eval"
    regime_idx: int = 0


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:10]


def _from_dict(d: Dict[str, Any]) -> ExperimentConfig:
    allowed = {"model", "controller", "transformer", "run"}
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown top-level config sections: {sorted(unknown)}")

    def section(name, cls):
        value = d.get(name) or {}
        if not isinstance(value, dict):
            raise TypeError(f"config section {name!r} must be a mapping")
        valid_fields = {item.name for item in fields(cls)}
        unknown_fields = set(value) - valid_fields
        if unknown_fields:
            raise ValueError(f"unknown {name} config fields: {sorted(unknown_fields)}")
        return cls(**value)

    return ExperimentConfig(
        model=section("model", ModelConfig),
        controller=section("controller", ControllerConfig),
        transformer=section("transformer", TransformerConfig),
        run=section("run", RunConfig),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r") as f:
        d = yaml.safe_load(f) or {}
    cfg = _from_dict(d)
    validate_config(cfg)
    return cfg


def validate_config(cfg: ExperimentConfig) -> None:
    """Reject unsupported or internally inconsistent experiment settings.

    Configuration is an experimental contract: a misspelled or unfinished option
    must never silently select a different algorithm.
    """
    if cfg.model.kind != "van_henten":
        raise ValueError(f"unsupported model.kind: {cfg.model.kind!r}")
    if cfg.model.transpiration not in {"van_henten", "stanghellini"}:
        raise ValueError(
            f"unsupported model.transpiration: {cfg.model.transpiration!r}"
        )
    if cfg.model.dt_seconds <= 0:
        raise ValueError("model.dt_seconds must be positive")
    supported_weather = {
        "synthetic",
        "koidra_lettuce_2022_1",
        "koidra",
        "koidra_lettuce",
    }
    if cfg.model.weather_source not in supported_weather:
        raise ValueError(
            f"unsupported model.weather_source: {cfg.model.weather_source!r}"
        )
    supported_seasons = {"winter", "spring", "summer", "autumn"}
    if cfg.model.season not in supported_seasons:
        raise ValueError(
            f"unsupported model.season: {cfg.model.season!r}; expected one of "
            f"{sorted(supported_seasons)}"
        )
    if cfg.model.weather_source == "synthetic" and cfg.model.data_root:
        raise ValueError("model.data_root is only valid for a real-data weather_source")
    if not isinstance(cfg.model.biological_calibration_path, str):
        raise TypeError("model.biological_calibration_path must be a string path")
    for name, gain in (
        ("true_co2_actuator_gain", cfg.model.true_co2_actuator_gain),
        ("true_heat_actuator_gain", cfg.model.true_heat_actuator_gain),
        ("nominal_co2_actuator_gain", cfg.model.nominal_co2_actuator_gain),
        ("nominal_heat_actuator_gain", cfg.model.nominal_heat_actuator_gain),
        ("true_vent_heat_gain", cfg.model.true_vent_heat_gain),
        ("true_envelope_heat_gain", cfg.model.true_envelope_heat_gain),
        ("true_transpiration_gain", cfg.model.true_transpiration_gain),
        ("true_leak_gain", cfg.model.true_leak_gain),
    ):
        if (
            isinstance(gain, bool)
            or not isinstance(gain, (int, float))
            or not math.isfinite(gain)
            or gain <= 0
        ):
            raise ValueError(f"model.{name} must be a positive finite number")

    controller_kinds = {
        "in_context_mpc",
        "online_ridge_mpc",
        "det_mpc",
        "oracle_mpc",
        "robust_mpc",
        "pid",
        "thermostat",
        "on_off",
    }
    if cfg.controller.kind not in controller_kinds:
        raise ValueError(f"unsupported controller.kind: {cfg.controller.kind!r}")
    if (
        cfg.controller.kind == "in_context_mpc"
        and not cfg.controller.surrogate_checkpoint
    ):
        raise ValueError("in_context_mpc requires controller.surrogate_checkpoint")
    if (
        cfg.controller.kind == "online_ridge_mpc"
        and not cfg.controller.online_ridge_checkpoint
    ):
        raise ValueError(
            "online_ridge_mpc requires controller.online_ridge_checkpoint"
        )
    if (
        cfg.controller.kind == "online_ridge_mpc"
        and not cfg.controller.surrogate_checkpoint
    ):
        raise ValueError(
            "online_ridge_mpc requires the validation-selected "
            "controller.surrogate_checkpoint used to bind its training data"
        )
    if cfg.controller.objective != "profit":
        raise NotImplementedError(
            f"controller.objective={cfg.controller.objective!r} is not implemented"
        )
    forecast_controllers = {
        "in_context_mpc",
        "online_ridge_mpc",
        "det_mpc",
        "oracle_mpc",
        "robust_mpc",
    }
    if cfg.controller.kind in forecast_controllers and not cfg.controller.forecaster:
        raise ValueError(
            "MPC-family controllers require an explicit controller.forecaster "
            "('perfect', 'persistence', or 'lstm')"
        )
    if cfg.controller.forecaster and cfg.controller.forecaster not in {
        "persistence",
        "perfect",
        "lstm",
    }:
        raise ValueError(
            f"unsupported controller.forecaster: {cfg.controller.forecaster!r}"
        )
    if cfg.controller.forecast_noise_std < 0:
        raise ValueError("controller.forecast_noise_std must be non-negative")
    if cfg.controller.forecast_noise_std and cfg.controller.forecaster != "perfect":
        raise ValueError(
            "controller.forecast_noise_std is only implemented for forecaster='perfect'"
        )
    if cfg.controller.horizon <= 0 or cfg.controller.n_context < 0:
        raise ValueError(
            "controller horizon must be positive and n_context non-negative"
        )
    context_component_modes = {"full", "offset_only", "jacobian_only"}
    if (
        not isinstance(cfg.controller.context_component_mode, str)
        or cfg.controller.context_component_mode not in context_component_modes
    ):
        raise ValueError(
            "unsupported controller.context_component_mode: "
            f"{cfg.controller.context_component_mode!r}; expected one of "
            f"{sorted(context_component_modes)}"
        )
    if (
        cfg.controller.kind != "in_context_mpc"
        and cfg.controller.context_component_mode != "full"
    ):
        raise ValueError(
            "controller.context_component_mode ablations are only valid for "
            "controller.kind='in_context_mpc'"
        )
    if cfg.controller.forecast_window <= 0:
        raise ValueError("controller.forecast_window must be positive")
    if cfg.controller.forecaster == "lstm" and not cfg.controller.forecaster_checkpoint:
        raise ValueError("forecaster='lstm' requires controller.forecaster_checkpoint")
    if cfg.controller.lstm_hidden <= 0 or cfg.controller.lstm_layers <= 0:
        raise ValueError("controller LSTM hidden size/layers must be positive")
    r_effort = cfg.controller.r_effort
    if (
        isinstance(r_effort, bool)
        or not isinstance(r_effort, (int, float))
        or not math.isfinite(r_effort)
        or r_effort != 0.0
    ):
        raise ValueError(
            "controller.r_effort is disabled and must be 0 so absolute-action "
            "regularization cannot alter the economic resource prices"
        )
    slack_penalty = cfg.controller.slack_penalty
    if (
        isinstance(slack_penalty, bool)
        or not isinstance(slack_penalty, (int, float))
        or not math.isfinite(slack_penalty)
        or slack_penalty < 0
    ):
        raise ValueError("controller.slack_penalty must be finite and non-negative")
    budget = cfg.controller.co2_budget_kg_m2
    if budget is not None and (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget < 0
    ):
        raise ValueError("controller.co2_budget_kg_m2 must be null or non-negative")
    window_hours = cfg.controller.co2_budget_window_hours
    if (
        isinstance(window_hours, bool)
        or not isinstance(window_hours, (int, float))
        or not math.isfinite(window_hours)
        or window_hours <= 0
    ):
        raise ValueError("controller.co2_budget_window_hours must be positive")
    interval_hours = cfg.controller.resource_schedule_interval_hours
    if (
        isinstance(interval_hours, bool)
        or not isinstance(interval_hours, (int, float))
        or not math.isfinite(interval_hours)
        or interval_hours <= 0
    ):
        raise ValueError(
            "controller.resource_schedule_interval_hours must be positive"
        )
    schedule_profiles = {
        "co2_price_multipliers": cfg.controller.co2_price_multipliers,
        "heat_price_multipliers": cfg.controller.heat_price_multipliers,
        "co2_availability_multipliers": (
            cfg.controller.co2_availability_multipliers
        ),
    }
    schedule_lengths = set()
    for name, profile in schedule_profiles.items():
        if not isinstance(profile, (list, tuple)) or not profile:
            raise ValueError(f"controller.{name} must be a non-empty list")
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in profile
        ):
            raise ValueError(f"controller.{name} must contain finite numbers")
        if name == "co2_availability_multipliers":
            if any(value < 0 or value > 1 for value in profile):
                raise ValueError(
                    "controller.co2_availability_multipliers must lie in [0, 1]"
                )
        elif any(value < 0 for value in profile):
            raise ValueError(f"controller.{name} must be non-negative")
        schedule_lengths.add(len(profile))
    if len(schedule_lengths) != 1:
        raise ValueError("controller resource schedule profiles must have equal length")
    schedule_intervals = next(iter(schedule_lengths))
    schedule_period_seconds = schedule_intervals * interval_hours * 3600.0
    horizon_seconds = cfg.controller.horizon * cfg.model.dt_seconds
    nonconstant_schedule = schedule_intervals > 1
    if nonconstant_schedule and horizon_seconds + 1e-9 < schedule_period_seconds:
        raise ValueError(
            "controller horizon must cover the complete resource schedule period"
        )
    budget_window_seconds = window_hours * 3600.0
    if (
        budget is not None
        and horizon_seconds + 1e-9 < budget_window_seconds
        and not cfg.controller.allow_budget_window_over_horizon
    ):
        raise ValueError(
            "controller horizon must cover the complete CO2 budget window; set "
            "controller.allow_budget_window_over_horizon to opt into a rolling "
            "window enforced myopically against the realised usage ledger"
        )
    if cfg.controller.allow_budget_window_over_horizon and budget is None:
        raise ValueError(
            "controller.allow_budget_window_over_horizon requires an active "
            "controller.co2_budget_kg_m2"
        )
    if budget is not None and cfg.controller.kind not in forecast_controllers:
        raise ValueError("CO2 budgets are implemented only for MPC-family controllers")
    if (
        any(value != 1.0 for value in cfg.controller.co2_availability_multipliers)
        and cfg.controller.kind not in forecast_controllers
    ):
        raise ValueError(
            "CO2 availability schedules are implemented only for MPC-family controllers"
        )
    for label, seconds in (
        ("resource schedule interval", interval_hours * 3600.0),
        ("CO2 budget window", budget_window_seconds),
    ):
        steps = seconds / cfg.model.dt_seconds
        if not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{label} must contain an integer number of model steps")
    terminal_multiplier = cfg.controller.terminal_biomass_value_multiplier
    if (
        isinstance(terminal_multiplier, bool)
        or not isinstance(terminal_multiplier, (int, float))
        or not math.isfinite(terminal_multiplier)
        or terminal_multiplier <= 0
    ):
        raise ValueError(
            "controller.terminal_biomass_value_multiplier must be positive"
        )
    if cfg.controller.surrogate_mode not in {"learned_delta", "physics_residual"}:
        raise ValueError(
            f"unsupported controller.surrogate_mode: {cfg.controller.surrogate_mode!r}"
        )
    if cfg.controller.linearization_mode not in {"frozen", "trajectory"}:
        raise ValueError(
            "unsupported controller.linearization_mode: "
            f"{cfg.controller.linearization_mode!r}"
        )
    if (
        isinstance(cfg.controller.linearization_iterations, bool)
        or not isinstance(cfg.controller.linearization_iterations, int)
        or cfg.controller.linearization_iterations <= 0
    ):
        raise ValueError("controller.linearization_iterations must be a positive integer")
    if (
        cfg.controller.linearization_mode == "frozen"
        and cfg.controller.linearization_iterations != 1
    ):
        raise ValueError(
            "controller.linearization_mode='frozen' requires "
            "linearization_iterations=1"
        )
    if not isinstance(cfg.controller.robust_tightening, bool):
        raise TypeError("controller.robust_tightening must be boolean")
    robust_uncertainty = cfg.controller.robust_state_uncertainty
    if (
        not isinstance(robust_uncertainty, (list, tuple))
        or len(robust_uncertainty) != 4
        or not all(
            isinstance(value, (int, float)) and value >= 0
            for value in robust_uncertainty
        )
    ):
        raise ValueError(
            "controller.robust_state_uncertainty must contain four non-negative values"
        )
    if cfg.controller.robust_tightening and not any(robust_uncertainty):
        raise ValueError(
            "controller.robust_tightening requires a non-zero uncertainty vector"
        )
    if cfg.controller.kind == "robust_mpc" and not cfg.controller.robust_tightening:
        raise ValueError("controller.kind='robust_mpc' requires robust_tightening=true")
    # The on/off commissioning settings are always checked for well-formedness so
    # a typo cannot silently install a different relay; the dead-zone feasibility
    # check needs the climate envelope and therefore runs only when it is active.
    _validate_on_off_controller_config(cfg)
    if (
        cfg.controller.kind == "online_ridge_mpc"
        and not cfg.controller.robust_tightening
    ):
        raise ValueError(
            "controller.kind='online_ridge_mpc' requires robust_tightening=true "
            "for the matched adaptive-MPC comparison"
        )
    if cfg.controller.kind == "online_ridge_mpc" and cfg.controller.n_context <= 0:
        raise ValueError("online_ridge_mpc requires a positive context window")
    if cfg.controller.n_context > cfg.transformer.max_context_pairs:
        raise ValueError(
            "controller.n_context exceeds transformer.max_context_pairs: "
            f"{cfg.controller.n_context} > {cfg.transformer.max_context_pairs}"
        )
    if not isinstance(cfg.controller.energy_scope, (list, tuple)) or not all(
        isinstance(item, str) for item in cfg.controller.energy_scope
    ):
        raise TypeError("controller.energy_scope must be a list of strings")
    scopes = set(cfg.controller.energy_scope)
    supported_scopes = {"grid_cost", "co2_cost", "crop_revenue"}
    unknown_scopes = scopes - supported_scopes
    if unknown_scopes:
        raise NotImplementedError(
            f"unsupported controller.energy_scope entries: {sorted(unknown_scopes)}"
        )

    if (
        min(
            cfg.transformer.d_model,
            cfg.transformer.n_layers,
            cfg.transformer.n_heads,
            cfg.transformer.d_ff,
        )
        <= 0
    ):
        raise ValueError("transformer dimensions/layers/heads must be positive")
    if cfg.transformer.d_model % cfg.transformer.n_heads != 0:
        raise ValueError("transformer.d_model must be divisible by transformer.n_heads")
    if cfg.transformer.max_context_pairs < 0:
        raise ValueError("transformer.max_context_pairs must be non-negative")
    if cfg.transformer.lr <= 0 or cfg.transformer.train_steps < 0:
        raise ValueError("transformer.lr must be positive and train_steps non-negative")
    if cfg.transformer.n_train_regimes <= 0:
        raise ValueError("transformer.n_train_regimes must be positive")
    if cfg.transformer.n_pairs_per_task <= cfg.controller.n_context:
        raise ValueError(
            "transformer.n_pairs_per_task must exceed controller.n_context"
        )
    if cfg.transformer.data_source not in {"synthetic", "koidra"}:
        raise ValueError(
            f"unsupported transformer.data_source: {cfg.transformer.data_source!r}"
        )
    if not cfg.transformer.koidra_eval_team:
        raise ValueError("transformer.koidra_eval_team must be non-empty")
    if not cfg.transformer.koidra_validation_team:
        raise ValueError("transformer.koidra_validation_team must be non-empty")
    if (
        cfg.transformer.data_source == "koidra"
        and cfg.transformer.koidra_validation_team
        == cfg.transformer.koidra_eval_team
    ):
        raise ValueError(
            "Koidra validation and evaluation teams must be different"
        )
    if not 0.0 <= cfg.transformer.dropout < 1.0:
        raise ValueError("transformer.dropout must be in [0, 1)")
    policies = cfg.transformer.training_policies
    if not isinstance(policies, (list, tuple)) or not policies or not all(
        isinstance(policy, str) for policy in policies
    ):
        raise TypeError("transformer.training_policies must be a non-empty list of strings")
    supported_policies = {"exploration", "thermostat", "pid", "det_mpc", "robust_mpc"}
    unknown_policies = set(policies) - supported_policies
    if unknown_policies:
        raise ValueError(
            f"unsupported transformer.training_policies: {sorted(unknown_policies)}"
        )
    if len(set(policies)) != len(policies):
        raise ValueError("transformer.training_policies must not contain duplicates")
    policy_weights = cfg.transformer.training_policy_weights
    if (
        not isinstance(policy_weights, (list, tuple))
        or len(policy_weights) != len(policies)
        or not all(
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight > 0
            for weight in policy_weights
        )
    ):
        raise ValueError(
            "transformer.training_policy_weights must contain one positive finite "
            "weight per training policy"
        )
    if not math.isclose(sum(policy_weights), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("transformer.training_policy_weights must sum to one")

    def validate_seed_list(name: str, values) -> None:
        if (
            not isinstance(values, (list, tuple))
            or not values
            or not all(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for value in values
            )
        ):
            raise ValueError(f"transformer.{name} must be a non-empty list of non-negative integers")
        if len(set(values)) != len(values):
            raise ValueError(f"transformer.{name} must not contain duplicates")

    validate_seed_list("training_weather_seeds", cfg.transformer.training_weather_seeds)
    validate_seed_list("training_seeds", cfg.transformer.training_seeds)
    if cfg.run.seed in cfg.transformer.training_weather_seeds:
        raise ValueError(
            "run.seed must not overlap transformer.training_weather_seeds"
        )
    if (
        isinstance(cfg.transformer.rollout_steps, bool)
        or not isinstance(cfg.transformer.rollout_steps, int)
        or cfg.transformer.rollout_steps <= 0
    ):
        raise ValueError("transformer.rollout_steps must be a positive integer")
    available_rollout = cfg.transformer.n_pairs_per_task - cfg.controller.n_context
    if cfg.transformer.rollout_steps > available_rollout:
        raise ValueError(
            "transformer.rollout_steps exceeds the pairs remaining after context: "
            f"{cfg.transformer.rollout_steps} > {available_rollout}"
        )
    for name in ("rollout_loss_weight", "action_sensitivity_loss_weight"):
        value = getattr(cfg.transformer, name)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"transformer.{name} must be finite and non-negative")
    if not (
        isinstance(cfg.transformer.action_probe_fraction, (int, float))
        and not isinstance(cfg.transformer.action_probe_fraction, bool)
        and 0.0 <= cfg.transformer.action_probe_fraction <= 1.0
    ):
        raise ValueError("transformer.action_probe_fraction must be in [0, 1]")
    if (
        cfg.transformer.action_sensitivity_loss_weight > 0
        and cfg.transformer.action_probe_fraction <= 0
    ):
        raise ValueError(
            "positive action_sensitivity_loss_weight requires action_probe_fraction > 0"
        )
    if not (
        isinstance(cfg.transformer.action_probe_delta_frac, (int, float))
        and not isinstance(cfg.transformer.action_probe_delta_frac, bool)
        and 0.0 < cfg.transformer.action_probe_delta_frac <= 1.0
    ):
        raise ValueError("transformer.action_probe_delta_frac must be in (0, 1]")
    supported_targets = {"state_delta_v1", "physics_residual_v1"}
    if cfg.transformer.target_representation not in supported_targets:
        raise ValueError(
            "unsupported transformer.target_representation: "
            f"{cfg.transformer.target_representation!r}"
        )
    if cfg.controller.kind == "in_context_mpc":
        expected_target = (
            "physics_residual_v1"
            if cfg.controller.surrogate_mode == "physics_residual"
            else "state_delta_v1"
        )
        if cfg.transformer.target_representation != expected_target:
            raise ValueError(
                "controller.surrogate_mode and transformer.target_representation "
                f"are inconsistent: expected {expected_target!r}"
            )
    if cfg.controller.kind == "online_ridge_mpc":
        if cfg.controller.surrogate_mode != "physics_residual":
            raise ValueError(
                "online_ridge_mpc requires controller.surrogate_mode="
                "'physics_residual'"
            )
        if cfg.transformer.target_representation != "physics_residual_v1":
            raise ValueError(
                "online_ridge_mpc requires transformer.target_representation="
                "'physics_residual_v1'"
            )
        if cfg.transformer.data_source != "synthetic":
            raise ValueError(
                "online_ridge_mpc is defined only for the controlled synthetic "
                "four-state comparison"
            )
    if cfg.transformer.data_source == "koidra":
        if cfg.transformer.action_sensitivity_loss_weight != 0:
            raise ValueError(
                "measured Koidra logs have no counterfactual action targets; "
                "transformer.action_sensitivity_loss_weight must be zero"
            )
        if cfg.transformer.action_probe_fraction != 0:
            raise ValueError(
                "measured Koidra logs cannot identify action probes; "
                "transformer.action_probe_fraction must be zero"
            )
    if not (
        isinstance(cfg.transformer.validation_fraction, (int, float))
        and not isinstance(cfg.transformer.validation_fraction, bool)
        and 0.0 < cfg.transformer.validation_fraction < 1.0
    ):
        raise ValueError("transformer.validation_fraction must be in (0, 1)")
    if (
        isinstance(cfg.transformer.patience, bool)
        or not isinstance(cfg.transformer.patience, int)
        or cfg.transformer.patience < 0
    ):
        raise ValueError("transformer.patience must be a non-negative integer")
    if cfg.run.horizon_days <= 0:
        raise ValueError("run.horizon_days must be positive")
    if cfg.run.horizon_days * 86400.0 < cfg.model.dt_seconds:
        raise ValueError("run.horizon_days must contain at least one model step")
    if not cfg.run.out_dir or not cfg.run.tag:
        raise ValueError("run.out_dir and run.tag must be non-empty")
    if cfg.run.regime_split not in {"train", "eval"}:
        raise ValueError("run.regime_split must be 'train' or 'eval'")
    if cfg.run.regime_idx < 0:
        raise ValueError("run.regime_idx must be non-negative")


ON_OFF_TUNING_FIELDS = (
    "heat_setpoint_margin_c",
    "vent_setpoint_margin_c",
    "deadband_t_c",
    "rh_setpoint_margin_pct",
    "deadband_rh_pct",
    "co2_setpoint_margin_ppm",
    "deadband_co2_ppm",
    "vent_min_frac",
    "min_dwell_steps",
    "co2_inhibit_when_venting",
)


def on_off_tuning_from_config(controller: ControllerConfig):
    """Map the ``on_off_*`` config fields onto an ``OnOffTuning``.

    The import is local so the lowest configuration layer keeps no import-time
    dependency on ``algorithm``; ``algorithm.baselines`` itself is numpy-only.
    """
    from algorithm.baselines import OnOffTuning

    return OnOffTuning(
        **{
            name: getattr(controller, f"on_off_{name}")
            for name in ON_OFF_TUNING_FIELDS
        }
    )


def _validate_on_off_controller_config(cfg: ExperimentConfig) -> None:
    """Validate the two-position relay commissioning settings.

    ``algorithm.baselines`` owns the single definition of a well-posed tuning, so
    the check is delegated rather than restated here.  The dead-zone feasibility
    rule depends on the climate envelope and is therefore only enforced when the
    relay is the active controller; the numeric field checks always run.
    """
    from algorithm.baselines import _validate_on_off_tuning
    from common.params import ClimateConstraints

    tuning = on_off_tuning_from_config(cfg.controller)
    if cfg.controller.kind == "on_off":
        _validate_on_off_tuning(tuning, ClimateConstraints())
        return
    # Inactive settings are still checked field-by-field against a permissive
    # envelope so a malformed value is reported where it was written.
    permissive = ClimateConstraints(
        T_min_day=-1e3, T_max_day=1e3, T_min_night=-1e3, T_max_night=1e3
    )
    try:
        _validate_on_off_tuning(tuning, permissive)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"controller.on_off_* settings are malformed: {exc}") from exc


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
