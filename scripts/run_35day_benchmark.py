"""Run full-cycle controller benchmarks with crossed-design sensitivity ranges.

Default workload:
  35 days x seeds 0..2 x thermostat/PID/deterministic MPC/
  constraint-tightened analytic MPC/ICL/no-context ablation/online ridge MPC.

Each individual rollout is still recorded by experiments.runner.  This script
adds a benchmark-level summary under results/benchmarks/<run_id>/:
  - runs.csv: one row per controller/weather-seed/regime cell
  - summary.csv/json: descriptive cell spread and crossed-design ranges
  - paired_effects.json: paired effects with a two-axis bootstrap over weather
     seeds and evaluation regimes (no cell-wise t-test pseudo-replication)
  - comparison.png: mean plus descriptive crossed ranges for headline metrics
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as ``scripts.run_35day_benchmark`` in tests
    from scripts import _bootstrap  # noqa: F401

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from common.config import load_config
from common.params import ActuatorLimits, ClimateConstraints, EconomicParams
from experiments.runner import run

DEFAULT_CONFIGS = [
    "configs/baseline_thermostat.yaml",
    "configs/baseline_pid.yaml",
    "configs/det_mpc.yaml",
    "configs/robust_mpc.yaml",
    "configs/experiment_default.yaml",
    # correct "value of in-context adaptation" ablation (same evolving plant,
    # zero context); ablation_no_evolution.yaml is confounded (changes the plant).
    "configs/ablation_no_context.yaml",
    "configs/online_ridge_mpc.yaml",
]
PRIMARY_PROTOCOL = "primary"
MECHANISM_PROTOCOL = "mechanism"
MECHANISM_CONFIGS = [
    "configs/experiment_default.yaml",
    "configs/ablation_no_context.yaml",
    "configs/ablation_context_offset_only.yaml",
    "configs/ablation_context_jacobian_only.yaml",
]
MECHANISM_LABELS = [
    "icmpc_default",
    "icmpc_no_context",
    "icmpc_offset_only",
    "icmpc_jacobian_only",
]

METRICS = [
    "profit",
    "resource_cost",
    "heating_kwh",
    "co2_kg",
    "yield",
    "viol_T",
    "viol_RH",
    "viol_CO2",
    "fallback_rate",
    "solver_nonoptimal",
    "mean_T",
    "mean_RH",
]
LEGACY_ROW_METRICS = ["energy"]

FORMAL_CONTROLLER_DESCRIPTIONS = {
    "thermostat": "rule_based_thermostat",
    "pid": "rule_based_pid",
    "det_mpc": "deterministic_analytic_mpc",
    "robust_mpc": (
        "constraint_tightened_analytic_mpc_under_bounded_additive_state_uncertainty"
    ),
    "in_context_mpc": "physics_residual_in_context_mpc",
    "online_ridge_mpc": "physics_residual_online_ridge_mpc",
}
METRIC_CONTRACT = {
    "implementation": "experiments.metrics.episode_metrics",
    "reported_metrics": METRICS,
    "profit_definition": "terminal_crop_value_minus_heat_and_co2_resource_cost",
    "yield_definition": "terminal_dry_mass_g_m2",
    "violations_definition": "percent_of_time_steps_outside_common_climate_bounds",
}
DESCRIPTIVE_CROSSED_RANGE_METHOD = (
    "crossed percentile resampling of fixed weather-seed and fixed "
    "simulation-regime levels"
)
DESCRIPTIVE_RANGE_INTERPRETATION = (
    "finite-design sensitivity only; not a population confidence interval"
)


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo, hi = item.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(item))
    if not seeds:
        raise ValueError("at least one seed is required")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"seed/regime axis contains duplicates: {seeds}")
    return seeds


def _canonical_sha256(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _path_key(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _runtime_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for package in ("numpy", "torch", "gurobipy", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _hash_paths(root: Path, paths: list[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"benchmark input artifact is missing: {resolved}")
        hashes[_path_key(root, resolved)] = _sha256(resolved)
    return dict(sorted(hashes.items()))


def _calibration_paths(root: Path, configs: list[tuple[Path, object]]) -> list[Path]:
    paths: dict[str, Path] = {}
    for _, cfg in configs:
        raw = getattr(cfg.model, "biological_calibration_path", "")
        if not raw:
            continue
        path = Path(raw).expanduser()
        resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
        paths[_path_key(root, resolved)] = resolved
    return [paths[key] for key in sorted(paths)]


def _resolved_contract_path(root: Path, value: str) -> str | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (root / path).resolve())


def _formal_shared_contract(root: Path, cfg) -> dict:
    """Fields that must be identical for every controller in the comparison."""

    return {
        "model": {
            "kind": cfg.model.kind,
            "dt_seconds": cfg.model.dt_seconds,
            "transpiration": cfg.model.transpiration,
            "biological_evolution": cfg.model.biological_evolution,
            "regime_seed": cfg.model.regime_seed,
            "weather_source": cfg.model.weather_source,
            "season": cfg.model.season,
            "data_root": _resolved_contract_path(root, cfg.model.data_root),
            "biological_calibration_path": _resolved_contract_path(
                root, cfg.model.biological_calibration_path
            ),
        },
        "evaluation_regime": {
            "regime_split": cfg.run.regime_split,
            "reserved_training_regimes": cfg.transformer.n_train_regimes,
            "validation_fraction": cfg.transformer.validation_fraction,
        },
        "economic_objective": {
            "objective": cfg.controller.objective,
            "energy_scope": list(cfg.controller.energy_scope),
        },
    }


def _validate_formal_comparison_contract(
    configs: list[tuple[Path, object]], *, reference: str, root: Path
) -> dict:
    """Fail before any rollout if the seven-controller comparison is confounded."""

    if len(configs) != 7:
        raise ValueError(
            "formal benchmark requires exactly seven configs: thermostat, PID, "
            "deterministic MPC, constraint-tightened analytic MPC, ICL, and the "
            "zero-context ICL ablation, and online ridge MPC"
        )
    by_kind: dict[str, list] = {}
    for _, cfg in configs:
        by_kind.setdefault(cfg.controller.kind, []).append(cfg)
    expected_counts = {
        "thermostat": 1,
        "pid": 1,
        "det_mpc": 1,
        "robust_mpc": 1,
        "in_context_mpc": 2,
        "online_ridge_mpc": 1,
    }
    observed_counts = {kind: len(items) for kind, items in by_kind.items()}
    if observed_counts != expected_counts:
        raise ValueError(
            "formal benchmark controller roles are incomplete or duplicated: "
            f"expected={expected_counts}, observed={observed_counts}"
        )

    labels = [cfg.run.tag for _, cfg in configs]
    baseline_contract = _formal_shared_contract(root, configs[0][1])
    shared_mismatches = {
        cfg.run.tag: _formal_shared_contract(root, cfg)
        for _, cfg in configs[1:]
        if _formal_shared_contract(root, cfg) != baseline_contract
    }
    if shared_mismatches:
        raise ValueError(
            "formal benchmark shared model/weather/calibration/economic contract "
            f"differs across configs: baseline={baseline_contract}, "
            f"mismatches={shared_mismatches}"
        )
    if baseline_contract["model"]["kind"] != "van_henten":
        raise ValueError("formal benchmark requires the common Van Henten model")
    if baseline_contract["evaluation_regime"]["regime_split"] != "eval":
        raise ValueError("formal benchmark requires the held-out eval regime split")

    reference_cfg = next(cfg for _, cfg in configs if cfg.run.tag == reference)
    if (
        reference_cfg.controller.kind != "in_context_mpc"
        or reference_cfg.controller.n_context <= 0
    ):
        raise ValueError(
            "formal benchmark reference must be the positive-context in-context MPC"
        )
    icl_configs = by_kind["in_context_mpc"]
    no_context = [cfg for cfg in icl_configs if cfg.controller.n_context == 0]
    adaptive = [cfg for cfg in icl_configs if cfg.controller.n_context > 0]
    if len(no_context) != 1 or len(adaptive) != 1:
        raise ValueError(
            "the two ICL configs must contain one positive-context method and one "
            "zero-context ablation"
        )
    adaptive_contract = adaptive[0].to_dict()
    no_context_contract = no_context[0].to_dict()
    for payload in (adaptive_contract, no_context_contract):
        payload["controller"].pop("n_context")
        payload["run"].pop("tag")
    if adaptive_contract != no_context_contract:
        raise ValueError(
            "zero-context config changes fields other than controller.n_context and run.tag"
        )

    mpc_configs = [
        cfg
        for _, cfg in configs
        if cfg.controller.kind
        in {"det_mpc", "robust_mpc", "in_context_mpc", "online_ridge_mpc"}
    ]
    mpc_fields = (
        "horizon",
        "forecaster",
        "forecast_noise_std",
        "forecast_window",
        "objective",
        "energy_scope",
        "linearization_mode",
        "linearization_iterations",
        "r_effort",
        "slack_penalty",
        "robust_state_uncertainty",
    )

    def mpc_contract(cfg):
        return {
            field: (
                list(getattr(cfg.controller, field))
                if isinstance(getattr(cfg.controller, field), (list, tuple))
                else getattr(cfg.controller, field)
            )
            for field in mpc_fields
        }

    shared_mpc = mpc_contract(mpc_configs[0])
    mismatched_mpc = {
        cfg.run.tag: mpc_contract(cfg)
        for cfg in mpc_configs[1:]
        if mpc_contract(cfg) != shared_mpc
    }
    if mismatched_mpc:
        raise ValueError(
            "MPC-family forecast/horizon/objective/linearization contracts differ: "
            f"baseline={shared_mpc}, mismatches={mismatched_mpc}"
        )
    deterministic = by_kind["det_mpc"][0]
    tightened = by_kind["robust_mpc"][0]
    online_ridge = by_kind["online_ridge_mpc"][0]
    if deterministic.controller.robust_tightening:
        raise ValueError("deterministic analytic MPC must not use robust tightening")
    if not tightened.controller.robust_tightening:
        raise ValueError(
            "robust_mpc is specifically the constraint-tightened analytic comparator"
        )
    if any(not cfg.controller.robust_tightening for cfg in icl_configs):
        raise ValueError(
            "ICL and its zero-context ablation must share the comparator safety margin"
        )
    if not online_ridge.controller.robust_tightening:
        raise ValueError(
            "online ridge MPC must share the ICL constraint-tightening margin"
        )
    if adaptive[0].controller.n_context != 128:
        raise ValueError("formal ICL reference must use exactly 128 context pairs")
    if online_ridge.controller.n_context != adaptive[0].controller.n_context:
        raise ValueError(
            "online ridge MPC must use the same 128-pair context window as ICL"
        )

    def resolved_artifact(value: str) -> Path:
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    adaptive_transformer = resolved_artifact(
        adaptive[0].controller.surrogate_checkpoint
    )
    online_transformer = resolved_artifact(
        online_ridge.controller.surrogate_checkpoint
    )
    if online_transformer != adaptive_transformer:
        raise ValueError(
            "online ridge MPC must be bound to the same validation-selected "
            "transformer checkpoint as ICL"
        )
    shared_dataset_cache = (
        adaptive_transformer.parent
        / "policy_training_dataset_v2_stage_mean.npz"
    )
    shared_training_manifest = adaptive_transformer.parent / "training_manifest.json"

    def checkpoint_contract(cfg) -> tuple[str | None, str | None]:
        if cfg.controller.kind == "in_context_mpc":
            field = "controller.surrogate_checkpoint"
            raw = cfg.controller.surrogate_checkpoint
        elif cfg.controller.kind == "online_ridge_mpc":
            field = "controller.online_ridge_checkpoint"
            raw = cfg.controller.online_ridge_checkpoint
        else:
            return None, None
        path = Path(raw).expanduser()
        resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
        return field, _path_key(root, resolved)

    controller_roles = {
        cfg.run.tag: {
            "kind": cfg.controller.kind,
            "description": (
                "zero_context_physics_residual_in_context_mpc_ablation"
                if cfg.controller.kind == "in_context_mpc"
                and cfg.controller.n_context == 0
                else FORMAL_CONTROLLER_DESCRIPTIONS[cfg.controller.kind]
            ),
            "uses_weather_preview": cfg.controller.kind
            in {"det_mpc", "robust_mpc", "in_context_mpc", "online_ridge_mpc"},
            "n_context": (
                cfg.controller.n_context
                if cfg.controller.kind in {"in_context_mpc", "online_ridge_mpc"}
                else 0
            ),
            "checkpoint_field": checkpoint_contract(cfg)[0],
            "checkpoint_path": checkpoint_contract(cfg)[1],
        }
        for _, cfg in configs
    }
    contract = {
        "schema_version": 2,
        "labels": labels,
        "reference": reference,
        "shared_config": baseline_contract,
        "mpc_family_shared_config": shared_mpc,
        "controller_roles": controller_roles,
        "common_physical_envelope": {
            "actuator_limits": asdict(ActuatorLimits()),
            "climate_constraints": asdict(ClimateConstraints()),
            "economics": asdict(EconomicParams()),
        },
        "metric_contract": METRIC_CONTRACT,
        "robust_comparator_limit": (
            "constraint_tightening_under_declared_additive_state_uncertainty; "
            "not min-max or stochastic robust MPC"
        ),
        "online_ridge_match": {
            "reference": adaptive[0].run.tag,
            "candidate": online_ridge.run.tag,
            "n_context": 128,
            "shared_transformer_checkpoint": _path_key(
                root, adaptive_transformer
            ),
            "shared_dataset_cache": _path_key(root, shared_dataset_cache),
            "shared_training_manifest": _path_key(
                root, shared_training_manifest
            ),
            "shared_horizon_forecast_objective_linearization_margin": shared_mpc,
            "robust_tightening": True,
        },
    }
    contract["contract_sha256"] = _canonical_sha256(contract)
    return contract


def _validate_mechanism_comparison_contract(
    configs: list[tuple[Path, object]], *, reference: str, root: Path
) -> dict:
    """Validate the four-way context value/Jacobian mechanism experiment."""

    if len(configs) != 4:
        raise ValueError("mechanism benchmark requires exactly four ICL configs")
    labels = [cfg.run.tag for _, cfg in configs]
    if labels != MECHANISM_LABELS:
        raise ValueError(
            "mechanism benchmark requires these labels in exact order: "
            f"{MECHANISM_LABELS}; received {labels}"
        )
    if reference != "icmpc_default":
        raise ValueError("mechanism benchmark requires reference='icmpc_default'")

    expected_components = {
        "icmpc_default": (128, "full"),
        "icmpc_no_context": (0, "full"),
        "icmpc_offset_only": (128, "offset_only"),
        "icmpc_jacobian_only": (128, "jacobian_only"),
    }
    for _, cfg in configs:
        expected_n_context, expected_mode = expected_components[cfg.run.tag]
        if cfg.controller.kind != "in_context_mpc":
            raise ValueError(
                f"mechanism config {cfg.run.tag!r} must use in_context_mpc"
            )
        if (
            cfg.controller.n_context != expected_n_context
            or cfg.controller.context_component_mode != expected_mode
        ):
            raise ValueError(
                f"mechanism config {cfg.run.tag!r} requires n_context="
                f"{expected_n_context} and context_component_mode={expected_mode!r}"
            )

    resolved_checkpoints = []
    for _, cfg in configs:
        path = Path(cfg.controller.surrogate_checkpoint).expanduser()
        resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
        resolved_checkpoints.append(resolved)
    if len(set(resolved_checkpoints)) != 1:
        raise ValueError("mechanism configs must share the same surrogate checkpoint")
    checkpoint_path = _path_key(root, resolved_checkpoints[0])

    def without_declared_factor(cfg) -> dict:
        payload = copy.deepcopy(cfg.to_dict())
        payload["controller"].pop("n_context")
        payload["controller"].pop("context_component_mode")
        payload["run"].pop("tag")
        return payload

    shared_config = without_declared_factor(configs[0][1])
    mismatches = {
        cfg.run.tag: without_declared_factor(cfg)
        for _, cfg in configs[1:]
        if without_declared_factor(cfg) != shared_config
    }
    if mismatches:
        raise ValueError(
            "mechanism configs may differ only in controller.n_context, "
            "controller.context_component_mode, and run.tag"
        )

    controller_roles = {
        cfg.run.tag: {
            "kind": "in_context_mpc",
            "description": {
                "full": "adaptive_context_value_and_jacobian",
                "offset_only": "adaptive_context_value_empty_context_jacobian",
                "jacobian_only": "empty_context_value_adaptive_context_jacobian",
            }[cfg.controller.context_component_mode],
            "uses_weather_preview": True,
            "n_context": cfg.controller.n_context,
            "context_component_mode": cfg.controller.context_component_mode,
            "checkpoint_field": "controller.surrogate_checkpoint",
            "checkpoint_path": checkpoint_path,
        }
        for _, cfg in configs
    }
    contract = {
        "schema_version": 2,
        "protocol": MECHANISM_PROTOCOL,
        "labels": labels,
        "reference": reference,
        "shared_config_except_declared_context_factor": shared_config,
        "controller_roles": controller_roles,
        "common_physical_envelope": {
            "actuator_limits": asdict(ActuatorLimits()),
            "climate_constraints": asdict(ClimateConstraints()),
            "economics": asdict(EconomicParams()),
        },
        "metric_contract": METRIC_CONTRACT,
        "mechanism_question": (
            "does causal context improve the affine operating-point value, "
            "the query Jacobian, or both"
        ),
    }
    contract["contract_sha256"] = _canonical_sha256(contract)
    return contract


def _crossed_matrix(rows: list[dict], metric: str) -> tuple[list[int], list[int], np.ndarray] | None:
    """Return a complete weather-seed x regime matrix, or ``None``.

    The two axes are crossed design factors.  Individual cells must not be
    treated as independent replicates in a one-sample t-test because regimes
    repeat across weather seeds and weather realizations repeat across regimes.
    """
    seeds = sorted({int(row["seed"]) for row in rows})
    regimes = sorted({int(row.get("regime_idx", 0) or 0) for row in rows})
    if len(seeds) < 2 or len(regimes) < 2:
        return None
    lookup = {
        (int(row["seed"]), int(row.get("regime_idx", 0) or 0)): float(row[metric])
        for row in rows
        if row.get(metric) is not None
    }
    if len(lookup) != len(seeds) * len(regimes):
        return None
    matrix = np.array([[lookup[(seed, regime)] for regime in regimes] for seed in seeds])
    return seeds, regimes, matrix


def descriptive_crossed_range(
    matrix: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20260712,
) -> tuple[float, float]:
    """Descriptive percentile range from resampling both fixed design axes.

    The returned range summarizes sensitivity within the finite crossed design;
    it is not a population confidence interval.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.all(np.isfinite(matrix)):
        raise ValueError(
            "crossed descriptive resampling requires a finite matrix with both axes >= 2"
        )
    rng = np.random.default_rng(seed)
    weather_idx = rng.integers(
        0, matrix.shape[0], size=(n_boot, matrix.shape[0])
    )
    regime_idx = rng.integers(
        0, matrix.shape[1], size=(n_boot, matrix.shape[1])
    )
    draws = matrix[weather_idx[:, :, None], regime_idx[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def summarize(rows: list[dict]) -> dict:
    labels = sorted({row["label"] for row in rows})
    summary: dict[str, dict] = {}
    for label in labels:
        group = [row for row in rows if row["label"] == label and row["status"] == "ok"]
        summary[label] = {"n": len(group), "metrics": {}}
        for metric in METRICS:
            vals = [float(row[metric]) for row in group if row.get(metric) is not None]
            if not vals:
                continue
            item = {
                "mean": float(np.mean(vals)),
                "cell_std_descriptive": (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                ),
                "descriptive_crossed_range_low": float(np.min(vals)),
                "descriptive_crossed_range_high": float(np.max(vals)),
                "descriptive_range_method": (
                    "observed finite-cell min-max; crossed resampling unavailable"
                ),
                "descriptive_range_interpretation": (
                    DESCRIPTIVE_RANGE_INTERPRETATION
                ),
                "crossed_design_available": False,
            }
            crossed = _crossed_matrix(group, metric)
            if crossed is not None:
                seeds, regimes, matrix = crossed
                low, high = descriptive_crossed_range(matrix)
                item.update(
                    {
                        "n_weather_seeds": len(seeds),
                        "n_regimes": len(regimes),
                        "n_cells": int(matrix.size),
                        "descriptive_crossed_range_low": low,
                        "descriptive_crossed_range_high": high,
                        "descriptive_range_method": DESCRIPTIVE_CROSSED_RANGE_METHOD,
                        "descriptive_range_interpretation": (
                            DESCRIPTIVE_RANGE_INTERPRETATION
                        ),
                        "crossed_design_available": True,
                        "resampling_draws": 10000,
                        "resampling_seed": 20260712,
                    }
                )
            summary[label]["metrics"][metric] = item
    return summary


def paired_tests(rows: list[dict], reference: str) -> dict:
    tests: dict[str, dict] = {}
    ok = [row for row in rows if row["status"] == "ok"]
    labels = sorted({row["label"] for row in ok if row["label"] != reference})

    # Pair runs by the (seed, regime_idx) cell so paired effects span BOTH fixed
    # weather-seed and fixed simulation-regime levels, not seeds alone.
    def cell(row):
        return (int(row["seed"]), int(row.get("regime_idx", 0) or 0))

    by_label_cell = {(row["label"], cell(row)): row for row in ok}
    for label in labels:
        tests[label] = {}
        common_cells = sorted(
            c
            for c in {cell(row) for row in ok if row["label"] == label}
            if (reference, c) in by_label_cell
        )
        if len(common_cells) < 2:
            continue
        for metric in METRICS:
            ref = np.array(
                [float(by_label_cell[(reference, c)][metric]) for c in common_cells]
            )
            other = np.array(
                [float(by_label_cell[(label, c)][metric]) for c in common_cells]
            )
            diff = other - ref
            diff_rows = [
                {
                    "seed": c[0],
                    "regime_idx": c[1],
                    metric: value,
                }
                for c, value in zip(common_cells, diff)
            ]
            crossed = _crossed_matrix(diff_rows, metric)
            if crossed is None:
                low = float(np.min(diff))
                high = float(np.max(diff))
                n_weather = len({c[0] for c in common_cells})
                n_regimes = len({c[1] for c in common_cells})
                method = "observed finite-cell min-max; crossed resampling unavailable"
                crossed_available = False
            else:
                seeds, regimes, matrix = crossed
                low, high = descriptive_crossed_range(matrix)
                n_weather = len(seeds)
                n_regimes = len(regimes)
                method = DESCRIPTIVE_CROSSED_RANGE_METHOD
                crossed_available = True
            tests[label][metric] = {
                "n_cells": len(common_cells),
                "n_weather_seeds": n_weather,
                "n_regimes": n_regimes,
                "mean_difference_vs_reference": float(np.mean(diff)),
                "descriptive_crossed_range_low": low,
                "descriptive_crossed_range_high": high,
                "descriptive_range_method": method,
                "descriptive_range_interpretation": (
                    DESCRIPTIVE_RANGE_INTERPRETATION
                ),
                "crossed_design_available": crossed_available,
                "resampling_draws": 10000 if crossed_available else 0,
                "resampling_seed": 20260712 if crossed_available else None,
                "weather_seed_mean_differences": {
                    str(seed): float(np.mean([value for c, value in zip(common_cells, diff) if c[0] == seed]))
                    for seed in sorted({c[0] for c in common_cells})
                },
                "regime_mean_differences": {
                    str(regime): float(np.mean([value for c, value in zip(common_cells, diff) if c[1] == regime]))
                    for regime in sorted({c[1] for c in common_cells})
                },
            }
    return tests


def write_rows_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "label",
        "config",
        "seed",
        "regime_idx",
        "horizon_days",
        "status",
        "error",
        *LEGACY_ROW_METRICS,
        *METRICS,
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(summary: dict, path: Path) -> None:
    fields = [
        "label",
        "metric",
        "n",
        "n_weather_seeds",
        "n_regimes",
        "n_cells",
        "mean",
        "cell_std_descriptive",
        "descriptive_crossed_range_low",
        "descriptive_crossed_range_high",
        "descriptive_range_method",
        "descriptive_range_interpretation",
        "crossed_design_available",
        "resampling_draws",
        "resampling_seed",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, item in summary.items():
            for metric, stats in item["metrics"].items():
                writer.writerow(
                    {"label": label, "metric": metric, "n": item["n"], **stats}
                )


def _write_native_trace(
    path: Path,
    *,
    ys: np.ndarray,
    us: np.ndarray,
    infos: list,
    dt_seconds: float,
) -> dict:
    """Retain every native controller step inside the benchmark bundle."""

    path.parent.mkdir(parents=True, exist_ok=True)
    n_steps = len(infos)
    if len(ys) != n_steps or len(us) != n_steps:
        raise ValueError(
            "native trajectory arrays and info records must have equal lengths"
        )
    np.savez_compressed(
        path,
        step_index=np.arange(n_steps, dtype=int),
        time_seconds=(np.arange(n_steps, dtype=float) + 1.0) * dt_seconds,
        ys=np.asarray(ys),
        us=np.asarray(us),
        disturbances=np.array([item.d for item in infos]),
        energy=np.array([item.energy_cost for item in infos]),
        incremental_revenue=np.array([item.revenue for item in infos]),
        crop_value=np.array([item.crop_value for item in infos]),
        violations=np.array(
            [[item.viol_T, item.viol_RH, item.viol_CO2] for item in infos]
        ),
        progress=np.array([item.progress for item in infos]),
        crop_multipliers=np.array(
            [
                [
                    item.crop_mult.get(name, np.nan)
                    for name in (
                        "photo",
                        "lai",
                        "resp",
                        "yield",
                        "transpiration",
                    )
                ]
                for item in infos
            ]
        ),
        solver_status=np.array([item.solver_status for item in infos], dtype=str),
        solver_name=np.array([item.solver_name for item in infos], dtype=str),
        solver_error=np.array([item.solver_error for item in infos], dtype=str),
        controller_backend=np.array(
            [item.controller_backend for item in infos], dtype=str
        ),
        fallback=np.array([item.fallback_used for item in infos], dtype=bool),
        co2_price_multiplier=np.array(
            [item.co2_price_multiplier for item in infos], dtype=float
        ),
        heat_price_multiplier=np.array(
            [item.heat_price_multiplier for item in infos], dtype=float
        ),
        co2_availability_multiplier=np.array(
            [item.co2_availability_multiplier for item in infos], dtype=float
        ),
        co2_availability_violation=np.array(
            [item.co2_availability_violation for item in infos], dtype=float
        ),
        co2_budget_rolling_kg_m2=np.array(
            [item.co2_budget_rolling_kg_m2 for item in infos], dtype=float
        ),
        co2_budget_violation_kg_m2=np.array(
            [item.co2_budget_violation_kg_m2 for item in infos], dtype=float
        ),
        true_co2_actuator_gain=np.array(
            [item.true_co2_actuator_gain for item in infos], dtype=float
        ),
        true_heat_actuator_gain=np.array(
            [item.true_heat_actuator_gain for item in infos], dtype=float
        ),
        output_channels=np.array(
            ["dry_biomass", "indoor_co2", "air_temperature", "relative_humidity"]
        ),
        action_channels=np.array(["co2_supply", "ventilation", "heating"]),
        disturbance_channels=np.array(
            [
                "outdoor_radiation",
                "outdoor_co2_concentration",
                "outdoor_air_temperature",
                "outdoor_vapour_concentration",
            ]
        ),
    )
    return {"n_steps": n_steps, "sha256": _sha256(path)}


def _write_native_trace_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label",
        "config",
        "seed",
        "regime_idx",
        "horizon_days",
        "n_steps",
        "trajectory_path",
        "trajectory_sha256",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from plotting.style import PALETTE, set_style

    set_style()
    headline = ["profit", "resource_cost", "yield", "viol_T"]
    titles = [
        "Benchmark net value [Hfl m$^{-2}$]",
        "Heating + CO$_2$ cost [Hfl m$^{-2}$]",
        "Dry biomass [g m$^{-2}$]",
        "T viol. [%]",
    ]
    labels = [label for label, item in summary.items() if item["n"] > 0]
    fig, axes = plt.subplots(1, len(headline), figsize=(13, 3.4))
    for ax, metric, title in zip(axes, headline, titles):
        means = [
            summary[label]["metrics"].get(metric, {}).get("mean", np.nan)
            for label in labels
        ]
        lows = np.array(
            [
                summary[label]["metrics"]
                .get(metric, {})
                .get("descriptive_crossed_range_low", mean)
                for label, mean in zip(labels, means)
            ],
            dtype=float,
        )
        highs = np.array(
            [
                summary[label]["metrics"]
                .get(metric, {})
                .get("descriptive_crossed_range_high", mean)
                for label, mean in zip(labels, means)
            ],
            dtype=float,
        )
        yerr = np.vstack([np.asarray(means) - lows, highs - np.asarray(means)])
        colors = [
            PALETTE.get(label.replace("_baseline", ""), "#777777") for label in labels
        ]
        ax.bar(range(len(labels)), means, yerr=yerr, color=colors, capsize=3)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _experiment_fingerprint(
    root: Path,
    config_paths: list[Path],
    checkpoint_paths: list[Path],
) -> tuple[str, dict[str, str], dict[str, str]]:
    """Hash executable sources, selected configs, and model checkpoints."""
    source_dirs = [
        "algorithm",
        "common",
        "controller",
        "experiments",
        "modeling",
        "plotting",
        "scripts",
    ]
    source_paths = sorted(
        path
        for directory in source_dirs
        for path in (root / directory).rglob("*.py")
        if path.is_file()
    )
    source_digest = hashlib.sha256()
    for path in source_paths:
        relative = path.relative_to(root).as_posix()
        source_digest.update(relative.encode())
        source_digest.update(bytes.fromhex(_sha256(path)))
    config_hashes = {
        path.relative_to(root).as_posix(): _sha256(path) for path in config_paths
    }
    checkpoint_hashes = _hash_paths(root, checkpoint_paths)
    return source_digest.hexdigest(), config_hashes, checkpoint_hashes


def _controller_checkpoint_paths(
    root: Path, configs: list[tuple[Path, object]]
) -> list[Path]:
    """Resolve every learned artifact read or verified by formal controllers."""

    paths: dict[str, Path] = {}
    for _, cfg in configs:
        if cfg.controller.kind == "in_context_mpc":
            raw_values = [cfg.controller.surrogate_checkpoint]
        elif cfg.controller.kind == "online_ridge_mpc":
            surrogate = Path(cfg.controller.surrogate_checkpoint).expanduser()
            surrogate = (
                surrogate.resolve()
                if surrogate.is_absolute()
                else (root / surrogate).resolve()
            )
            raw_values = [
                cfg.controller.online_ridge_checkpoint,
                str(surrogate),
                str(
                    surrogate.parent
                    / "policy_training_dataset_v2_stage_mean.npz"
                ),
                str(surrogate.parent / "training_manifest.json"),
            ]
        else:
            continue
        for raw in raw_values:
            path = Path(raw).expanduser()
            resolved = (
                path.resolve() if path.is_absolute() else (root / path).resolve()
            )
            paths[_path_key(root, resolved)] = resolved
    return [paths[key] for key in sorted(paths)]


def _fingerprint_snapshot(
    root: Path,
    config_paths: list[Path],
    checkpoint_paths: list[Path],
    calibration_paths: list[Path],
    external_input_paths: list[Path] | None = None,
) -> dict:
    source_hash, config_hashes, checkpoint_hashes = _experiment_fingerprint(
        root, config_paths, checkpoint_paths
    )
    calibration_hashes = _hash_paths(root, calibration_paths)
    artifact_hashes = dict(sorted({**checkpoint_hashes, **calibration_hashes}.items()))
    snapshot = {
        "source_fingerprint_sha256": source_hash,
        "config_sha256": config_hashes,
        "checkpoint_sha256": checkpoint_hashes,
        "calibration_sha256": calibration_hashes,
        "artifact_sha256": artifact_hashes,
        "runtime_versions": _runtime_versions(),
    }
    if external_input_paths:
        snapshot["external_input_sha256"] = _hash_paths(
            root, external_input_paths
        )
    return snapshot


def _identity_drift(initial: dict, final: dict) -> dict:
    return {
        key: {"initial": initial.get(key), "final": final.get(key)}
        for key in sorted(set(initial) | set(final))
        if initial.get(key) != final.get(key)
    }


def main(
    argv: list[str] | None = None,
    *,
    run_id_prefix: str = "35day",
    manifest_metadata: dict | None = None,
    external_input_paths: list[Path] | None = None,
    design: str = "fully crossed weather-seed x fixed simulation regime",
    descriptive_axes: list[str] | None = None,
) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument(
        "--protocol",
        choices=(PRIMARY_PROTOCOL, MECHANISM_PROTOCOL),
        default=PRIMARY_PROTOCOL,
        help="seven-controller primary benchmark or four-way context mechanism test",
    )
    parser.add_argument("--seeds", default="0-2")
    parser.add_argument(
        "--regime-idxs",
        default="0",
        help="within-generator synthetic regimes to sweep, e.g. '0-5'",
    )
    parser.add_argument("--horizon-days", type=float, default=35.0)
    parser.add_argument("--summary-dir", default="results/benchmarks")
    parser.add_argument("--reference", default="icmpc_default")
    parser.add_argument(
        "--batch-id",
        default="",
        help="shared identity for every partition in one formal benchmark batch",
    )
    parser.add_argument(
        "--full-seeds",
        default="",
        help="complete weather-seed axis for the batch; defaults to --seeds",
    )
    parser.add_argument(
        "--full-regime-idxs",
        default="",
        help="complete regime axis for the batch; defaults to --regime-idxs",
    )
    parser.add_argument("--per-run-figures", action="store_true")
    parser.add_argument(
        "--retain-native-traces",
        action="store_true",
        help="copy every native control-step trajectory into the benchmark bundle",
    )
    parser.add_argument("--fail-on-missing-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    if not run_id_prefix or any(
        not (char.isalnum() or char in {"-", "_"}) for char in run_id_prefix
    ):
        raise ValueError(
            "run_id_prefix must contain only letters, numbers, '-' and '_'"
        )
    if not math.isfinite(args.horizon_days) or args.horizon_days <= 0:
        raise ValueError("horizon-days must be finite and positive")
    seeds = parse_seeds(args.seeds)
    regime_idxs = parse_seeds(args.regime_idxs)
    full_seeds = sorted(parse_seeds(args.full_seeds or args.seeds))
    full_regime_idxs = sorted(
        parse_seeds(args.full_regime_idxs or args.regime_idxs)
    )
    if not set(seeds).issubset(full_seeds):
        raise ValueError("partition weather seeds must be a subset of --full-seeds")
    if not set(regime_idxs).issubset(full_regime_idxs):
        raise ValueError("partition regimes must be a subset of --full-regime-idxs")
    run_id = f"{run_id_prefix}_{time.strftime('%Y%m%d-%H%M%S')}"
    summary_root = Path(args.summary_dir).expanduser()
    if not summary_root.is_absolute():
        summary_root = root / summary_root
    out_dir = summary_root / run_id

    selected_config_paths = args.configs or (
        DEFAULT_CONFIGS if args.protocol == PRIMARY_PROTOCOL else MECHANISM_CONFIGS
    )
    configs = []
    for config_path in selected_config_paths:
        cfg_path = Path(config_path)
        if not cfg_path.is_absolute():
            cfg_path = root / cfg_path
        base_cfg = load_config(cfg_path)
        configs.append((cfg_path.resolve(), base_cfg))
    labels = [cfg.run.tag for _, cfg in configs]
    if len(labels) != len(set(labels)):
        raise ValueError(f"controller labels must be unique: {labels}")
    if args.reference not in labels:
        raise ValueError(f"reference {args.reference!r} is absent from labels {labels}")
    if args.protocol == PRIMARY_PROTOCOL:
        comparison_contract = _validate_formal_comparison_contract(
            configs, reference=args.reference, root=root
        )
    else:
        comparison_contract = _validate_mechanism_comparison_contract(
            configs, reference=args.reference, root=root
        )
    # Fingerprint every learned artifact read or verified by formal controllers.
    # The online-ridge NPZ, shared transformer, policy cache, and finalized
    # selection manifest are mandatory inputs, so no dependency can disappear
    # silently from checkpoint_sha256/artifact_sha256 closure.
    checkpoint_paths = _controller_checkpoint_paths(root, configs)
    config_paths = [path for path, _ in configs]
    calibration_paths = _calibration_paths(root, configs)
    initial_fingerprint = _fingerprint_snapshot(
        root,
        config_paths,
        checkpoint_paths,
        calibration_paths,
        external_input_paths,
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    label_to_config = {
        cfg.run.tag: _path_key(root, path) for path, cfg in configs
    }
    batch_id = args.batch_id.strip() or run_id
    full_design = {
        "batch_id": batch_id,
        "horizon_days": args.horizon_days,
        "labels": labels,
        "reference": args.reference,
        "weather_seeds": full_seeds,
        "regime_idxs": full_regime_idxs,
    }
    full_design_sha256 = _canonical_sha256(full_design)
    batch_identity = {
        "protocol": args.protocol,
        "batch_id": batch_id,
        "full_design_sha256": full_design_sha256,
        **initial_fingerprint,
    }
    resolved_descriptive_axes = descriptive_axes or [
        "weather_seed",
        "fixed_simulation_regime",
    ]
    manifest = {
        "schema_version": 2,
        "protocol": args.protocol,
        "status": "running",
        "integrity_status": "pending",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "horizon_days": args.horizon_days,
        "labels": labels,
        "label_to_config": label_to_config,
        "weather_seeds": seeds,
        "regime_idxs": regime_idxs,
        "batch_id": batch_id,
        "full_design": full_design,
        "full_design_sha256": full_design_sha256,
        "batch_identity_sha256": _canonical_sha256(batch_identity),
        "partition_identity_sha256": _canonical_sha256(
            {
                "batch_identity_sha256": _canonical_sha256(batch_identity),
                "weather_seeds": seeds,
                "regime_idxs": regime_idxs,
            }
        ),
        "expected_rows": len(labels) * len(seeds) * len(regime_idxs),
        "observed_rows": 0,
        "design": design,
        "descriptive_axes": list(resolved_descriptive_axes),
        "descriptive_range_interpretation": DESCRIPTIVE_RANGE_INTERPRETATION,
        "formal_comparison_contract": comparison_contract,
        "native_trace_retention": {
            "enabled": bool(args.retain_native_traces),
            "directory": "native_traces" if args.retain_native_traces else None,
            "manifest": (
                "native_trace_manifest.csv" if args.retain_native_traces else None
            ),
            "format": "compressed NumPy NPZ at the native controller time step",
        },
        **initial_fingerprint,
    }
    if manifest_metadata:
        collisions = sorted(set(manifest).intersection(manifest_metadata))
        if collisions:
            raise ValueError(
                "manifest_metadata cannot replace benchmark identity fields: "
                + ", ".join(collisions)
            )
        manifest.update(copy.deepcopy(manifest_metadata))
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    rows: list[dict] = []
    native_trace_rows: list[dict] = []
    native_trace_manifest_path = out_dir / "native_trace_manifest.csv"
    try:
        for cfg_path, base_cfg in configs:
            label = base_cfg.run.tag
            for seed in seeds:
                for regime_idx in regime_idxs:
                    cfg = copy.deepcopy(base_cfg)
                    cfg.run.seed = seed
                    cfg.run.regime_idx = regime_idx
                    cfg.run.horizon_days = args.horizon_days
                    row = {
                        "label": label,
                        "config": _path_key(root, cfg_path),
                        "seed": seed,
                        "regime_idx": regime_idx,
                        "horizon_days": args.horizon_days,
                        "status": "ok",
                        "error": "",
                    }
                    print(
                        f"[benchmark] {label} seed={seed} regime={regime_idx} "
                        f"horizon_days={args.horizon_days}"
                    )
                    try:
                        ys, us, infos, metrics = run(
                            cfg, make_figures=args.per_run_figures
                        )
                        row.update(metrics)
                        if args.retain_native_traces:
                            relative_trace = Path("native_traces") / (
                                f"{label}__seed_{seed}__regime_{regime_idx}.npz"
                            )
                            trace_info = _write_native_trace(
                                out_dir / relative_trace,
                                ys=ys,
                                us=us,
                                infos=infos,
                                dt_seconds=cfg.model.dt_seconds,
                            )
                            native_trace_rows.append(
                                {
                                    "label": label,
                                    "config": _path_key(root, cfg_path),
                                    "seed": seed,
                                    "regime_idx": regime_idx,
                                    "horizon_days": args.horizon_days,
                                    "n_steps": trace_info["n_steps"],
                                    "trajectory_path": relative_trace.as_posix(),
                                    "trajectory_sha256": trace_info["sha256"],
                                }
                            )
                            _write_native_trace_manifest(
                                native_trace_rows, native_trace_manifest_path
                            )
                    except FileNotFoundError as exc:
                        if args.fail_on_missing_checkpoint:
                            raise
                        row["status"] = "skipped"
                        row["error"] = str(exc)
                        print(
                            f"[benchmark] skipped {label} seed={seed} "
                            f"regime={regime_idx}: {exc}"
                        )
                    rows.append(row)
                    write_rows_csv(rows, out_dir / "runs.csv")

        summary = summarize(rows)
        effects = paired_tests(rows, args.reference)
        write_rows_csv(rows, out_dir / "runs.csv")
        write_summary_csv(summary, out_dir / "summary.csv")
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        (out_dir / "paired_effects.json").write_text(
            json.dumps(effects, indent=2, sort_keys=True), encoding="utf-8"
        )
        plot_summary(summary, out_dir / "comparison.png")
        final_fingerprint = _fingerprint_snapshot(
            root,
            config_paths,
            checkpoint_paths,
            calibration_paths,
            external_input_paths,
        )
        drift = _identity_drift(initial_fingerprint, final_fingerprint)
        manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest["observed_rows"] = len(rows)
        manifest["final_identity_sha256"] = _canonical_sha256(final_fingerprint)
        if args.retain_native_traces:
            manifest["native_trace_count"] = len(native_trace_rows)
            manifest["native_trace_steps"] = sum(
                int(item["n_steps"]) for item in native_trace_rows
            )
            manifest["native_trace_manifest_sha256"] = (
                _sha256(native_trace_manifest_path)
                if native_trace_manifest_path.is_file()
                else None
            )
        if drift:
            manifest["status"] = "failed_integrity"
            manifest["integrity_status"] = "failed"
            manifest["integrity_drift"] = drift
            manifest["final_fingerprint"] = final_fingerprint
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            raise RuntimeError(
                "benchmark inputs changed while the partition was running: "
                + ", ".join(drift)
            )

        manifest["integrity_status"] = "verified"
        manifest["status"] = (
            "completed"
            if all(row["status"] == "ok" for row in rows)
            else "completed_with_skips"
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"[benchmark] wrote summary to {out_dir}")
    except Exception as exc:
        manifest["observed_rows"] = len(rows)
        manifest.setdefault("completed_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        manifest["failure_error"] = f"{type(exc).__name__}: {exc}"
        if manifest["status"] != "failed_integrity":
            try:
                final_fingerprint = _fingerprint_snapshot(
                    root,
                    config_paths,
                    checkpoint_paths,
                    calibration_paths,
                    external_input_paths,
                )
                drift = _identity_drift(initial_fingerprint, final_fingerprint)
                manifest["final_identity_sha256"] = _canonical_sha256(
                    final_fingerprint
                )
            except Exception as integrity_exc:
                drift = {"integrity_check": str(integrity_exc)}
            if drift:
                manifest["status"] = "failed_integrity"
                manifest["integrity_status"] = "failed"
                manifest["integrity_drift"] = drift
            else:
                manifest["status"] = "failed"
        if rows:
            write_rows_csv(rows, out_dir / "runs.csv")
        if args.retain_native_traces and native_trace_rows:
            manifest["native_trace_count"] = len(native_trace_rows)
            manifest["native_trace_steps"] = sum(
                int(item["n_steps"]) for item in native_trace_rows
            )
            manifest["native_trace_manifest_sha256"] = _sha256(
                native_trace_manifest_path
            )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        raise
    return out_dir


if __name__ == "__main__":
    main()
