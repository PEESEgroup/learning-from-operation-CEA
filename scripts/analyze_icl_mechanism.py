"""Close the traceability gap for the post-hoc ICL mechanism diagnosis.

The accepted benchmark stores controller-level results and partition hashes,
while individual trajectories live in ``results/<experiment-id>/trajectory.npz``.
This script links the two without rerunning a controller.  It strictly matches
the final adaptive, zero-context, and online-ridge rows to experiment records,
hashes every source, verifies trajectory-to-metric identities, and reports the
observed action/value decomposition.

This is a post-hoc diagnostic.  It can show what happened in the accepted
finite design and attach the frozen offset/Jacobian component benchmark with
``--component-runs``.  The component comparison remains same-generator and
non-additive, so it does not establish external control value.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as a module in tests
    from scripts import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


SCHEMA_VERSION = "icl_mechanism_diagnosis_v2"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "results" / "benchmarks" / "35day_hybrid_v4_final"
DEFAULT_COMPONENT_RUNS = REPO_ROOT / "results" / "benchmarks" / "35day_mechanism_v1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "diagnostics" / "icl_mechanism_diagnosis_2026-07-13"
PRIMARY_LABELS = ("icmpc_default", "icmpc_no_context", "online_ridge_mpc")
COMPARATORS = ("icmpc_no_context", "online_ridge_mpc")
COMPONENT_LABELS = (
    "icmpc_default",
    "icmpc_no_context",
    "icmpc_offset_only",
    "icmpc_jacobian_only",
)
COMPONENT_METRICS = (
    "profit",
    "yield",
    "co2_kg",
    "resource_cost",
    "heating_kwh",
    "viol_T",
    "viol_RH",
    "viol_CO2",
    "mean_T",
    "mean_RH",
)
FROZEN_COMPONENT_RUNS_SHA256 = (
    "0a8259850ac38c592fefd01e3b92a4a783e9772377920a7a1cf910f923a7100f"
)
FROZEN_COMPONENT_PROVENANCE_SHA256 = (
    "2734d2e8c1d0a6b2178d6527a3a328a0b30575f78151a9f64ebfc6d6cd37dfaa"
)
ACTION_RESPONSE_PATH = (
    REPO_ROOT / "results" / "icl_hybrid_v4" / "evaluation_locked_v1" / "metrics.json"
)
EXPECTED_SEEDS = (0, 1, 2)
EXPECTED_REGIMES = (0, 1, 2, 3, 4)
EXPECTED_STEPS = 35 * 24 * 4
ACTION_NAMES = ("co2", "ventilation", "heating")
ACTION_UNITS = ("mg m-2 s-1", "mm s-1", "W m-2")
MILESTONE_DAYS = (1, 7, 14, 35)
OUTPUT_NAMES = (
    "primary_trace_manifest.csv",
    "value_decomposition.csv",
    "trajectory_mechanism.csv",
    "trajectory_mechanism.json",
    "component_mechanism.csv",
    "component_mechanism.json",
    "README.md",
)
STRICT_MATCH_FIELDS = (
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
)


@dataclass(frozen=True)
class TraceCandidate:
    """One experiment record with its trajectory artifact."""

    experiment_id: str
    label: str
    seed: int
    regime_idx: int
    config_path: Path
    metrics_path: Path
    trajectory_path: Path
    config: Mapping[str, Any]
    metrics: Mapping[str, Any]
    config_sha256: str
    metrics_sha256: str
    trajectory_sha256: str
    metrics_mtime_ns: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_path(raw: str | os.PathLike[str], *, base: Path = REPO_ROOT) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in fieldnames})
    _atomic_write_text(path, buffer.getvalue())


def _cell_key(row: Mapping[str, Any]) -> tuple[int, int, str]:
    return int(row["seed"]), int(row.get("regime_idx", 0) or 0), str(row["label"])


def _numeric_equal(left: Any, right: Any) -> bool:
    """Require the exact finite binary float represented by the saved text."""

    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and math.isfinite(b) and a == b


def _metrics_match(row: Mapping[str, Any], metrics: Mapping[str, Any]) -> bool:
    return all(
        field in row and field in metrics and _numeric_equal(row[field], metrics[field])
        for field in STRICT_MATCH_FIELDS
    )


def _row_match(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return _cell_key(left) == _cell_key(right) and all(
        field in left and field in right and _numeric_equal(left[field], right[field])
        for field in STRICT_MATCH_FIELDS
    )


def _assert_close(
    name: str,
    observed: float,
    expected: float,
    *,
    rel_tol: float = 1e-11,
    abs_tol: float = 1e-10,
) -> float:
    error = float(observed - expected)
    if not math.isclose(observed, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(
            f"{name} mismatch: observed={observed:.17g}, expected={expected:.17g}, "
            f"error={error:.3e}"
        )
    return abs(error)


def _validate_primary_rows(
    rows: Sequence[Mapping[str, Any]], provenance: Mapping[str, Any]
) -> dict[tuple[int, int, str], Mapping[str, Any]]:
    if len(rows) != 105:
        raise ValueError(f"expected 105 final benchmark rows, found {len(rows)}")
    if provenance.get("status") != "completed" or int(provenance.get("n_rows", -1)) != 105:
        raise ValueError("final provenance is not a completed 105-row benchmark")
    if tuple(provenance.get("expected_weather_seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("unexpected weather-seed design in provenance")
    if tuple(provenance.get("expected_regime_idxs", ())) != EXPECTED_REGIMES:
        raise ValueError("unexpected simulation-regime design in provenance")

    bad = [
        row
        for row in rows
        if row.get("status") != "ok"
        or str(row.get("error", "")).strip()
        or float(row.get("fallback_rate", "nan")) != 0.0
        or float(row.get("solver_nonoptimal", "nan")) != 0.0
    ]
    if bad:
        raise ValueError(f"accepted benchmark contains failed/non-optimal rows: {bad[:3]}")

    selected = [row for row in rows if row["label"] in PRIMARY_LABELS]
    expected_cells = {
        (seed, regime, label)
        for label in PRIMARY_LABELS
        for seed in EXPECTED_SEEDS
        for regime in EXPECTED_REGIMES
    }
    index = {_cell_key(row): row for row in selected}
    if len(selected) != 45 or len(index) != 45 or set(index) != expected_cells:
        raise ValueError("primary adaptive/zero/ridge subset is not the complete 45-cell design")
    return index


def _partition_sources(
    provenance: Mapping[str, Any],
    primary_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> dict[tuple[int, int, str], dict[str, Any]]:
    sources: dict[tuple[int, int, str], list[dict[str, Any]]] = {
        key: [] for key in primary_rows
    }
    input_files = provenance.get("input_files")
    if not isinstance(input_files, list) or len(input_files) != 15:
        raise ValueError("final provenance must name exactly 15 partition inputs")

    for item in input_files:
        if not isinstance(item, dict):
            raise TypeError("provenance input_files entries must be objects")
        runs_path = _resolve_path(item["runs_path"])
        manifest_path = _resolve_path(item["manifest_path"])
        if _sha256(runs_path) != item["runs_sha256"]:
            raise ValueError(f"partition runs hash mismatch: {runs_path}")
        if _sha256(manifest_path) != item["manifest_sha256"]:
            raise ValueError(f"partition manifest hash mismatch: {manifest_path}")
        partition_manifest = _read_json(manifest_path)
        if partition_manifest.get("status") != "completed":
            raise ValueError(f"partition manifest is not completed: {manifest_path}")
        for part_row in _read_csv(runs_path):
            key = _cell_key(part_row)
            if key in primary_rows and _row_match(primary_rows[key], part_row):
                sources[key].append(
                    {
                        "partition_runs_path": runs_path,
                        "partition_runs_sha256": item["runs_sha256"],
                        "partition_manifest_path": manifest_path,
                        "partition_manifest_sha256": item["manifest_sha256"],
                        "partition_batch_id": partition_manifest.get("batch_id"),
                        "partition_started_at": partition_manifest.get("started_at"),
                        "partition_completed_at": partition_manifest.get("completed_at"),
                    }
                )

    ambiguous = {key: value for key, value in sources.items() if len(value) != 1}
    if ambiguous:
        raise ValueError(f"final rows do not map one-to-one to partition sources: {ambiguous}")
    return {key: value[0] for key, value in sources.items()}


def _record_candidates() -> list[TraceCandidate]:
    candidates: list[TraceCandidate] = []
    record_root = REPO_ROOT / "experiments" / "records"
    result_root = REPO_ROOT / "results"
    prefixes = tuple(f"{label}-" for label in PRIMARY_LABELS)
    for record_dir in sorted(record_root.iterdir()):
        if not record_dir.is_dir() or not record_dir.name.startswith(prefixes):
            continue
        config_path = record_dir / "config.yaml"
        metrics_path = record_dir / "metrics.json"
        trajectory_path = result_root / record_dir.name / "trajectory.npz"
        if not (config_path.is_file() and metrics_path.is_file() and trajectory_path.is_file()):
            continue
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            metrics = _read_json(metrics_path)
        except (TypeError, UnicodeDecodeError, yaml.YAMLError, json.JSONDecodeError):
            # Historical records can predate the current serialisation contract.
            # They are not candidates unless their config and metrics parse cleanly.
            continue
        if not isinstance(config, dict) or not isinstance(config.get("run"), dict):
            continue
        run = config["run"]
        label = str(run.get("tag", ""))
        if label not in PRIMARY_LABELS:
            continue
        candidates.append(
            TraceCandidate(
                experiment_id=record_dir.name,
                label=label,
                seed=int(run["seed"]),
                regime_idx=int(run.get("regime_idx", 0)),
                config_path=config_path,
                metrics_path=metrics_path,
                trajectory_path=trajectory_path,
                config=config,
                metrics=metrics,
                config_sha256=_sha256(config_path),
                metrics_sha256=_sha256(metrics_path),
                trajectory_sha256=_sha256(trajectory_path),
                metrics_mtime_ns=metrics_path.stat().st_mtime_ns,
            )
        )
    return candidates


def _match_records(
    primary_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
    partition_sources: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> tuple[dict[tuple[int, int, str], TraceCandidate], list[dict[str, Any]]]:
    candidates = _record_candidates()
    matched: dict[tuple[int, int, str], TraceCandidate] = {}
    manifest_rows: list[dict[str, Any]] = []

    for key in sorted(primary_rows, key=lambda value: (PRIMARY_LABELS.index(value[2]), *value[:2])):
        row = primary_rows[key]
        exact = [
            candidate
            for candidate in candidates
            if (candidate.seed, candidate.regime_idx, candidate.label) == key
            and _metrics_match(row, candidate.metrics)
        ]
        if not exact:
            raise ValueError(f"no exact experiment-record match for final row {key}")
        resolution = "unique_exact_metric_match"
        if len(exact) > 1:
            payloads = {
                (candidate.metrics_sha256, candidate.trajectory_sha256) for candidate in exact
            }
            if len(payloads) != 1:
                raise ValueError(
                    f"ambiguous non-identical experiment records for final row {key}: "
                    f"{[candidate.experiment_id for candidate in exact]}"
                )
            resolution = "identical_payload_duplicate_latest_mtime_selected"
        selected = max(exact, key=lambda item: (item.metrics_mtime_ns, item.experiment_id))
        matched[key] = selected
        source = partition_sources[key]
        manifest_rows.append(
            {
                "label": selected.label,
                "seed": selected.seed,
                "regime_idx": selected.regime_idx,
                "experiment_id": selected.experiment_id,
                "match_candidate_count": len(exact),
                "duplicate_resolution": resolution,
                "duplicate_candidate_experiment_ids": ";".join(
                    sorted(candidate.experiment_id for candidate in exact)
                ),
                "trajectory_path": _repo_path(selected.trajectory_path),
                "trajectory_sha256": selected.trajectory_sha256,
                "metrics_path": _repo_path(selected.metrics_path),
                "metrics_sha256": selected.metrics_sha256,
                "config_path": _repo_path(selected.config_path),
                "config_sha256": selected.config_sha256,
                "partition_runs_path": _repo_path(source["partition_runs_path"]),
                "partition_runs_sha256": source["partition_runs_sha256"],
                "partition_manifest_path": _repo_path(source["partition_manifest_path"]),
                "partition_manifest_sha256": source["partition_manifest_sha256"],
                "partition_batch_id": source["partition_batch_id"],
                "partition_started_at": source["partition_started_at"],
                "partition_completed_at": source["partition_completed_at"],
            }
        )

    if len(matched) != 45 or len({item.experiment_id for item in matched.values()}) != 45:
        raise ValueError("record matching did not produce 45 unique selected experiment IDs")
    return matched, manifest_rows


def _load_trajectory(candidate: TraceCandidate) -> dict[str, np.ndarray]:
    with np.load(candidate.trajectory_path, allow_pickle=False) as archive:
        required = {
            "ys",
            "us",
            "disturbances",
            "energy",
            "crop_value",
            "violations",
            "progress",
            "crop_multipliers",
            "solver_status",
            "fallback",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"trajectory {candidate.experiment_id} lacks arrays: {sorted(missing)}")
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    n_steps = len(arrays["us"])
    if n_steps != EXPECTED_STEPS:
        raise ValueError(f"{candidate.experiment_id} has {n_steps} steps, expected {EXPECTED_STEPS}")
    if arrays["ys"].shape != (n_steps, 4):
        raise ValueError(f"invalid state shape in {candidate.experiment_id}: {arrays['ys'].shape}")
    if arrays["us"].shape != (n_steps, 3):
        raise ValueError(f"invalid action shape in {candidate.experiment_id}: {arrays['us'].shape}")
    if arrays["disturbances"].shape[0] != n_steps or arrays["violations"].shape != (
        n_steps,
        3,
    ):
        raise ValueError(f"invalid disturbance/violation shape in {candidate.experiment_id}")
    return arrays


def _validate_trajectory_metrics(
    candidate: TraceCandidate,
    arrays: Mapping[str, np.ndarray],
    row: Mapping[str, Any],
    *,
    dt_seconds: float,
) -> dict[str, float]:
    ys = np.asarray(arrays["ys"], dtype=float)
    us = np.asarray(arrays["us"], dtype=float)
    violations = np.asarray(arrays["violations"], dtype=float)
    energy = np.asarray(arrays["energy"], dtype=float)
    crop_value = np.asarray(arrays["crop_value"], dtype=float)
    fallback = np.asarray(arrays["fallback"], dtype=bool)
    solver_status = np.asarray(arrays["solver_status"], dtype=str)
    if not all(np.all(np.isfinite(value)) for value in (ys, us, violations, energy, crop_value)):
        raise ValueError(f"non-finite trajectory data in {candidate.experiment_id}")

    recalculated = {
        "yield": float(ys[-1, 0]),
        "heating_kwh": float(np.sum(us[:, 2]) * dt_seconds / 3.6e6),
        "co2_kg": float(np.sum(us[:, 0]) * dt_seconds * 1e-6),
        "resource_cost": float(np.sum(energy)),
        "profit": float(crop_value[-1] - np.sum(energy)),
        "viol_T": 100.0 * float(np.mean(violations[:, 0] > 1e-6)),
        "viol_RH": 100.0 * float(np.mean(violations[:, 1] > 1e-6)),
        "viol_CO2": 100.0 * float(np.mean(violations[:, 2] > 1e-6)),
        "fallback_rate": 100.0 * float(np.mean(fallback)),
        "solver_nonoptimal": 100.0 * float(np.mean(solver_status != "optimal")),
        "mean_T": float(np.mean(ys[:, 2])),
        "mean_RH": float(np.mean(ys[:, 3])),
    }
    errors = {
        metric: _assert_close(
            f"{candidate.experiment_id}:{metric}", value, float(row[metric])
        )
        for metric, value in recalculated.items()
    }
    return errors


def _value_decomposition(
    primary_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
    economics: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    price_per_kg = float(economics["price_per_kg"])
    cost_heat = float(economics["cost_heat"])
    cost_co2 = float(economics["cost_co2"])
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    for comparator in COMPARATORS:
        cell_rows: list[dict[str, Any]] = []
        relative_profit: list[float] = []
        relative_yield: list[float] = []
        for seed in EXPECTED_SEEDS:
            for regime in EXPECTED_REGIMES:
                adaptive = primary_rows[(seed, regime, "icmpc_default")]
                baseline = primary_rows[(seed, regime, comparator)]
                delta_yield = float(adaptive["yield"]) - float(baseline["yield"])
                delta_heating = float(adaptive["heating_kwh"]) - float(
                    baseline["heating_kwh"]
                )
                delta_co2 = float(adaptive["co2_kg"]) - float(baseline["co2_kg"])
                delta_resource = float(adaptive["resource_cost"]) - float(
                    baseline["resource_cost"]
                )
                delta_profit = float(adaptive["profit"]) - float(baseline["profit"])
                delta_crop_value = price_per_kg * delta_yield / 1000.0
                delta_heat_cost = cost_heat * 3.6e6 * delta_heating
                delta_co2_cost = cost_co2 * delta_co2
                resource_error = delta_resource - (delta_heat_cost + delta_co2_cost)
                profit_error = delta_profit - (delta_crop_value - delta_resource)
                _assert_close(
                    f"resource identity seed={seed} regime={regime} vs {comparator}",
                    delta_resource,
                    delta_heat_cost + delta_co2_cost,
                )
                _assert_close(
                    f"profit identity seed={seed} regime={regime} vs {comparator}",
                    delta_profit,
                    delta_crop_value - delta_resource,
                )
                row = {
                    "comparison": f"icmpc_default_minus_{comparator}",
                    "scope": "cell",
                    "seed": seed,
                    "regime_idx": regime,
                    "n_cells": 1,
                    "delta_yield_g_m2": delta_yield,
                    "delta_crop_value_hfl_m2": delta_crop_value,
                    "delta_heating_kwh_m2": delta_heating,
                    "delta_heat_cost_hfl_m2": delta_heat_cost,
                    "delta_co2_kg_m2": delta_co2,
                    "delta_co2_cost_hfl_m2": delta_co2_cost,
                    "delta_resource_cost_hfl_m2": delta_resource,
                    "delta_profit_hfl_m2": delta_profit,
                    "resource_identity_error_hfl_m2": resource_error,
                    "profit_identity_error_hfl_m2": profit_error,
                    "cellwise_profit_effect_percent": 100.0
                    * delta_profit
                    / abs(float(baseline["profit"])),
                    "cellwise_yield_effect_percent": 100.0
                    * delta_yield
                    / abs(float(baseline["yield"])),
                }
                cell_rows.append(row)
                relative_profit.append(row["cellwise_profit_effect_percent"])
                relative_yield.append(row["cellwise_yield_effect_percent"])
        fields_to_average = [
            name
            for name in cell_rows[0]
            if name.startswith("delta_") or name.endswith("_error_hfl_m2")
        ]
        mean_row = {
            "comparison": f"icmpc_default_minus_{comparator}",
            "scope": "mean_of_15_cells",
            "seed": "",
            "regime_idx": "",
            "n_cells": 15,
            **{
                name: float(np.mean([float(row[name]) for row in cell_rows]))
                for name in fields_to_average
            },
            "cellwise_profit_effect_percent": float(np.mean(relative_profit)),
            "cellwise_yield_effect_percent": float(np.mean(relative_yield)),
        }
        rows.extend(cell_rows)
        rows.append(mean_row)
        profit_deltas = np.asarray([row["delta_profit_hfl_m2"] for row in cell_rows])
        summary[comparator] = {
            "mean": mean_row,
            "profit_delta_descriptive": {
                "mean_hfl_m2": float(profit_deltas.mean()),
                "sample_std_hfl_m2": float(profit_deltas.std(ddof=1)),
                "median_hfl_m2": float(np.median(profit_deltas)),
                "min_hfl_m2": float(profit_deltas.min()),
                "max_hfl_m2": float(profit_deltas.max()),
                "positive_cells": int(np.count_nonzero(profit_deltas > 0)),
                "cellwise_relative_mean_percent": float(np.mean(relative_profit)),
                "cellwise_relative_sample_std_percent": float(np.std(relative_profit, ddof=1)),
                "cellwise_relative_min_percent": float(np.min(relative_profit)),
                "cellwise_relative_max_percent": float(np.max(relative_profit)),
            },
        }
    return rows, summary


def _append_tidy(
    rows: list[dict[str, Any]],
    *,
    comparison: str,
    scope: str,
    analysis: str,
    period: str,
    variable: str,
    statistic: str,
    value: float,
    unit: str,
    n_cells: int,
    n_observations: int,
    seed: int | str = "",
    regime_idx: int | str = "",
) -> None:
    rows.append(
        {
            "comparison": comparison,
            "scope": scope,
            "seed": seed,
            "regime_idx": regime_idx,
            "analysis": analysis,
            "period": period,
            "variable": variable,
            "statistic": statistic,
            "value": float(value),
            "unit": unit,
            "n_cells": n_cells,
            "n_observations": n_observations,
        }
    )


def _trajectory_mechanism(
    trajectories: Mapping[tuple[int, int, str], Mapping[str, np.ndarray]],
    *,
    dt_seconds: float,
    action_limits: np.ndarray,
    radiation_day_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tidy: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    steps_per_day = int(round(86400.0 / dt_seconds))
    if steps_per_day * 35 != EXPECTED_STEPS:
        raise ValueError("trajectory length is inconsistent with a 35-day dt grid")

    for comparator in COMPARATORS:
        comparison = f"icmpc_default_minus_{comparator}"
        signed_actions: list[np.ndarray] = []
        abs_actions: list[np.ndarray] = []
        radiations: list[np.ndarray] = []
        first_action_differences: list[np.ndarray] = []
        disturbance_maxima: list[float] = []
        progress_maxima: list[float] = []
        crop_multiplier_maxima: list[float] = []
        weekly_cells: list[list[dict[str, float]]] = []
        milestone_cells: list[dict[int, float]] = []

        for seed in EXPECTED_SEEDS:
            for regime in EXPECTED_REGIMES:
                adaptive = trajectories[(seed, regime, "icmpc_default")]
                baseline = trajectories[(seed, regime, comparator)]
                disturbances_a = np.asarray(adaptive["disturbances"], dtype=float)
                disturbances_b = np.asarray(baseline["disturbances"], dtype=float)
                disturbance_max = float(np.max(np.abs(disturbances_a - disturbances_b)))
                progress_max = float(
                    np.max(
                        np.abs(
                            np.asarray(adaptive["progress"], dtype=float)
                            - np.asarray(baseline["progress"], dtype=float)
                        )
                    )
                )
                crop_multiplier_max = float(
                    np.max(
                        np.abs(
                            np.asarray(adaptive["crop_multipliers"], dtype=float)
                            - np.asarray(baseline["crop_multipliers"], dtype=float)
                        )
                    )
                )
                delta_u = np.asarray(adaptive["us"], dtype=float) - np.asarray(
                    baseline["us"], dtype=float
                )
                signed_actions.append(delta_u)
                abs_actions.append(np.abs(delta_u))
                radiations.append(disturbances_a[:, 0])
                first_action_differences.append(delta_u[0])
                disturbance_maxima.append(disturbance_max)
                progress_maxima.append(progress_max)
                crop_multiplier_maxima.append(crop_multiplier_max)
                for variable, value, unit in (
                    ("disturbances", disturbance_max, "physical units by channel"),
                    ("first_action", float(np.max(np.abs(delta_u[0]))), "physical actuator units"),
                    ("progress", progress_max, "fraction"),
                    ("crop_multipliers", crop_multiplier_max, "multiplier"),
                ):
                    _append_tidy(
                        tidy,
                        comparison=comparison,
                        scope="cell",
                        seed=seed,
                        regime_idx=regime,
                        analysis="paired_invariant",
                        period="full_cycle",
                        variable=variable,
                        statistic="max_absolute_difference",
                        value=value,
                        unit=unit,
                        n_cells=1,
                        n_observations=EXPECTED_STEPS,
                    )

                weeks: list[dict[str, float]] = []
                for week in range(5):
                    start, end = week * 7 * steps_per_day, (week + 1) * 7 * steps_per_day
                    delta_week = delta_u[start:end]
                    values = {
                        "co2_kg_m2": float(np.sum(delta_week[:, 0]) * dt_seconds * 1e-6),
                        "heating_kwh_m2": float(
                            np.sum(delta_week[:, 2]) * dt_seconds / 3.6e6
                        ),
                        "mean_ventilation_mm_s": float(np.mean(delta_week[:, 1])),
                        "endpoint_biomass_g_m2": float(
                            adaptive["ys"][end - 1, 0] - baseline["ys"][end - 1, 0]
                        ),
                        "resource_cost_hfl_m2": float(
                            np.sum(adaptive["energy"][start:end] - baseline["energy"][start:end])
                        ),
                    }
                    weeks.append(values)
                    for variable, value, unit, statistic in (
                        (
                            "co2",
                            values["co2_kg_m2"],
                            "kg m-2",
                            "integrated_signed_difference",
                        ),
                        (
                            "heating",
                            values["heating_kwh_m2"],
                            "kWh m-2",
                            "integrated_signed_difference",
                        ),
                        (
                            "ventilation",
                            values["mean_ventilation_mm_s"],
                            "mm s-1",
                            "mean_signed_difference",
                        ),
                        (
                            "biomass",
                            values["endpoint_biomass_g_m2"],
                            "g m-2",
                            "endpoint_signed_difference",
                        ),
                        (
                            "resource_cost",
                            values["resource_cost_hfl_m2"],
                            "Hfl m-2",
                            "integrated_signed_difference",
                        ),
                    ):
                        _append_tidy(
                            tidy,
                            comparison=comparison,
                            scope="cell",
                            seed=seed,
                            regime_idx=regime,
                            analysis="weekly_trajectory",
                            period=f"week_{week + 1}",
                            variable=variable,
                            statistic=statistic,
                            value=value,
                            unit=unit,
                            n_cells=1,
                            n_observations=end - start,
                        )
                weekly_cells.append(weeks)

                milestones: dict[int, float] = {}
                for day in MILESTONE_DAYS:
                    index = day * steps_per_day - 1
                    delta_biomass = float(
                        adaptive["ys"][index, 0] - baseline["ys"][index, 0]
                    )
                    milestones[day] = delta_biomass
                    _append_tidy(
                        tidy,
                        comparison=comparison,
                        scope="cell",
                        seed=seed,
                        regime_idx=regime,
                        analysis="biomass_milestone",
                        period=f"day_{day}",
                        variable="biomass",
                        statistic="signed_difference",
                        value=delta_biomass,
                        unit="g m-2",
                        n_cells=1,
                        n_observations=1,
                    )
                milestone_cells.append(milestones)

        signed = np.concatenate(signed_actions, axis=0)
        absolute = np.concatenate(abs_actions, axis=0)
        normalized_absolute = absolute / action_limits
        radiation = np.concatenate(radiations)
        first_action = np.asarray(first_action_differences)

        if max(disturbance_maxima) != 0.0:
            raise ValueError(f"paired disturbances differ for {comparison}")
        if max(progress_maxima) != 0.0 or max(crop_multiplier_maxima) != 0.0:
            raise ValueError(f"paired biological task coordinates differ for {comparison}")
        if float(np.max(np.abs(first_action))) > 1e-10:
            raise ValueError(f"paired first actions unexpectedly differ for {comparison}")

        action_summary: dict[str, Any] = {}
        for index, (name, unit) in enumerate(zip(ACTION_NAMES, ACTION_UNITS)):
            values = {
                "mean_signed_difference": float(np.mean(signed[:, index])),
                "mean_absolute_difference": float(np.mean(absolute[:, index])),
                "median_absolute_difference": float(np.median(absolute[:, index])),
                "p95_absolute_difference": float(np.quantile(absolute[:, index], 0.95)),
                "mean_absolute_fraction_of_range": float(
                    np.mean(normalized_absolute[:, index])
                ),
                "fraction_above_1pct_of_range": float(
                    np.mean(normalized_absolute[:, index] > 0.01)
                ),
            }
            action_summary[name] = values
            for statistic, value in values.items():
                output_unit = "fraction" if "fraction" in statistic else unit
                _append_tidy(
                    tidy,
                    comparison=comparison,
                    scope="aggregate",
                    analysis="action_difference",
                    period="full_cycle",
                    variable=name,
                    statistic=statistic,
                    value=value,
                    unit=output_unit,
                    n_cells=15,
                    n_observations=len(signed),
                )

        day_night: dict[str, Any] = {}
        for period, mask in (
            ("day", radiation >= radiation_day_threshold),
            ("night", radiation < radiation_day_threshold),
        ):
            day_night[period] = {}
            for index, (name, unit) in enumerate(zip(ACTION_NAMES, ACTION_UNITS)):
                values = {
                    "mean_signed_difference": float(np.mean(signed[mask, index])),
                    "mean_absolute_fraction_of_range": float(
                        np.mean(normalized_absolute[mask, index])
                    ),
                }
                day_night[period][name] = values
                for statistic, value in values.items():
                    _append_tidy(
                        tidy,
                        comparison=comparison,
                        scope="aggregate",
                        analysis="day_night_action_difference",
                        period=period,
                        variable=name,
                        statistic=statistic,
                        value=value,
                        unit="fraction" if "fraction" in statistic else unit,
                        n_cells=15,
                        n_observations=int(np.count_nonzero(mask)),
                    )

        weekly_summary: list[dict[str, Any]] = []
        for week in range(5):
            values = {
                name: np.asarray([cell[week][name] for cell in weekly_cells], dtype=float)
                for name in weekly_cells[0][week]
            }
            row = {
                name: {
                    "mean": float(data.mean()),
                    "sample_std": float(data.std(ddof=1)),
                    "min": float(data.min()),
                    "max": float(data.max()),
                }
                for name, data in values.items()
            }
            weekly_summary.append(row)
            for variable, key, unit, statistic in (
                ("co2", "co2_kg_m2", "kg m-2", "mean_integrated_signed_difference"),
                (
                    "heating",
                    "heating_kwh_m2",
                    "kWh m-2",
                    "mean_integrated_signed_difference",
                ),
                (
                    "ventilation",
                    "mean_ventilation_mm_s",
                    "mm s-1",
                    "mean_signed_difference",
                ),
                (
                    "biomass",
                    "endpoint_biomass_g_m2",
                    "g m-2",
                    "mean_endpoint_signed_difference",
                ),
                (
                    "resource_cost",
                    "resource_cost_hfl_m2",
                    "Hfl m-2",
                    "mean_integrated_signed_difference",
                ),
            ):
                _append_tidy(
                    tidy,
                    comparison=comparison,
                    scope="aggregate",
                    analysis="weekly_trajectory",
                    period=f"week_{week + 1}",
                    variable=variable,
                    statistic=statistic,
                    value=row[key]["mean"],
                    unit=unit,
                    n_cells=15,
                    n_observations=15,
                )

        milestone_summary: dict[str, Any] = {}
        for day in MILESTONE_DAYS:
            values = np.asarray([cell[day] for cell in milestone_cells], dtype=float)
            milestone_summary[str(day)] = {
                "mean_g_m2": float(values.mean()),
                "sample_std_g_m2": float(values.std(ddof=1)),
                "min_g_m2": float(values.min()),
                "max_g_m2": float(values.max()),
                "positive_cells": int(np.count_nonzero(values > 0)),
            }
            _append_tidy(
                tidy,
                comparison=comparison,
                scope="aggregate",
                analysis="biomass_milestone",
                period=f"day_{day}",
                variable="biomass",
                statistic="mean_signed_difference",
                value=float(values.mean()),
                unit="g m-2",
                n_cells=15,
                n_observations=15,
            )

        total_co2 = sum(week["co2_kg_m2"]["mean"] for week in weekly_summary)
        week1_share = (
            weekly_summary[0]["co2_kg_m2"]["mean"] / total_co2
            if total_co2 != 0
            else float("nan")
        )
        result[comparison] = {
            "paired_invariants": {
                "max_disturbance_absolute_difference": max(disturbance_maxima),
                "max_progress_absolute_difference": max(progress_maxima),
                "max_crop_multiplier_absolute_difference": max(crop_multiplier_maxima),
                "max_first_action_absolute_difference_by_actuator": np.max(
                    np.abs(first_action), axis=0
                ).tolist(),
            },
            "action_summary": action_summary,
            "day_night_action_summary": day_night,
            "weekly_summary": weekly_summary,
            "milestone_biomass_summary": milestone_summary,
            "week1_share_of_net_co2_difference": float(week1_share),
        }
    return tidy, result


def _validate_component_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, int, str], Mapping[str, Any]]:
    """Require the complete, successful four-controller mechanism design."""

    if len(rows) != 60:
        raise ValueError(f"component benchmark must contain 60 rows, found {len(rows)}")
    expected = {
        (seed, regime, label)
        for label in COMPONENT_LABELS
        for seed in EXPECTED_SEEDS
        for regime in EXPECTED_REGIMES
    }
    index: dict[tuple[int, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = _cell_key(row)
        if key in index:
            raise ValueError(f"duplicate component cell: {key}")
        index[key] = row
        if row.get("status") != "ok" or str(row.get("error", "")).strip():
            raise ValueError(f"component row is not successful: {key}")
        if float(row.get("fallback_rate", "nan")) != 0.0:
            raise ValueError(f"component row used fallback control: {key}")
        if float(row.get("solver_nonoptimal", "nan")) != 0.0:
            raise ValueError(f"component row has non-optimal solves: {key}")
        if float(row.get("horizon_days", "nan")) != 35.0:
            raise ValueError(f"component row is not a 35-day run: {key}")
        for metric in COMPONENT_METRICS:
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"component row lacks numeric {metric}: {key}") from exc
            if not math.isfinite(value):
                raise ValueError(f"component row has non-finite {metric}: {key}")
    if set(index) != expected:
        missing = sorted(expected - set(index))
        unexpected = sorted(set(index) - expected)
        raise ValueError(
            "component benchmark is not four labels x 15 cells: "
            f"missing={missing[:4]}, unexpected={unexpected[:4]}"
        )
    return index


def _validate_component_provenance(
    runs_path: Path, *, runs_sha256: str
) -> dict[str, Any]:
    """Validate the adjacent merged provenance and every named partition hash."""

    provenance_path = runs_path.parent / "provenance.json"
    if not provenance_path.is_file():
        return {
            "status": "adjacent_provenance_absent",
            "runs_path": _repo_path(runs_path),
            "runs_sha256": runs_sha256,
        }
    provenance_sha256 = _sha256(provenance_path)
    provenance = _read_json(provenance_path)
    if provenance.get("status") != "completed":
        raise ValueError("component provenance is not completed")
    if provenance.get("protocol") != "mechanism":
        raise ValueError("component provenance protocol must be 'mechanism'")
    if int(provenance.get("n_rows", -1)) != 60:
        raise ValueError("component provenance must declare 60 rows")
    if int(provenance.get("n_cells_per_controller", -1)) != 15:
        raise ValueError("component provenance must declare 15 cells per controller")
    if tuple(provenance.get("expected_labels", ())) != COMPONENT_LABELS:
        raise ValueError("component provenance labels do not match the frozen protocol")
    if tuple(provenance.get("expected_weather_seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("component provenance weather seeds do not match")
    if tuple(provenance.get("expected_regime_idxs", ())) != EXPECTED_REGIMES:
        raise ValueError("component provenance regimes do not match")
    contract = provenance.get("formal_comparison_contract")
    if not isinstance(contract, dict) or contract.get("protocol") != "mechanism":
        raise ValueError("component comparison contract is not the mechanism protocol")
    if tuple(contract.get("labels", ())) != COMPONENT_LABELS:
        raise ValueError("component comparison contract labels do not match")

    input_files = provenance.get("input_files")
    if not isinstance(input_files, list) or len(input_files) != 15:
        raise ValueError("component provenance must name exactly 15 partition inputs")
    partition_batch_ids: set[str] = set()
    for item in input_files:
        if not isinstance(item, dict):
            raise TypeError("component provenance input_files entries must be objects")
        partition_runs = _resolve_path(item["runs_path"])
        partition_manifest = _resolve_path(item["manifest_path"])
        if _sha256(partition_runs) != item["runs_sha256"]:
            raise ValueError(f"component partition runs hash mismatch: {partition_runs}")
        if _sha256(partition_manifest) != item["manifest_sha256"]:
            raise ValueError(f"component partition manifest hash mismatch: {partition_manifest}")
        manifest = _read_json(partition_manifest)
        if manifest.get("status") != "completed" or manifest.get("protocol") != "mechanism":
            raise ValueError(f"invalid component partition manifest: {partition_manifest}")
        if int(manifest.get("observed_rows", -1)) != 4:
            raise ValueError(f"component partition does not contain four rows: {partition_runs}")
        partition_batch_ids.add(str(manifest.get("batch_id", "")))
    if len(partition_batch_ids) != 1 or "" in partition_batch_ids:
        raise ValueError("component partitions do not share one non-empty batch ID")

    frozen_path = (DEFAULT_COMPONENT_RUNS / "runs.csv").resolve()
    frozen_snapshot = runs_path == frozen_path
    if frozen_snapshot and runs_sha256 != FROZEN_COMPONENT_RUNS_SHA256:
        raise ValueError("frozen component runs.csv SHA-256 mismatch")
    if frozen_snapshot and provenance_sha256 != FROZEN_COMPONENT_PROVENANCE_SHA256:
        raise ValueError("frozen component provenance SHA-256 mismatch")
    checkpoint_hashes = provenance.get("checkpoint_sha256")
    if not isinstance(checkpoint_hashes, dict) or len(checkpoint_hashes) != 1:
        raise ValueError("component provenance must identify exactly one ICL checkpoint")
    return {
        "status": "verified",
        "runs_path": _repo_path(runs_path),
        "runs_sha256": runs_sha256,
        "provenance_path": _repo_path(provenance_path),
        "provenance_sha256": provenance_sha256,
        "protocol": provenance["protocol"],
        "n_partitions": len(input_files),
        "partition_hashes": "verified",
        "batch_id": next(iter(partition_batch_ids)),
        "checkpoint_sha256": next(iter(checkpoint_hashes.values())),
        "frozen_snapshot": frozen_snapshot,
        "frozen_hashes_verified": frozen_snapshot,
    }


def _relative_percent_summary(
    values: np.ndarray, reference: np.ndarray
) -> dict[str, float | int | None]:
    mask = np.abs(reference) > 1e-12
    if not np.any(mask):
        return {
            "valid_cells": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
        }
    percentages = 100.0 * (values[mask] - reference[mask]) / np.abs(reference[mask])
    return {
        "valid_cells": int(np.count_nonzero(mask)),
        "mean": float(np.mean(percentages)),
        "median": float(np.median(percentages)),
        "min": float(np.min(percentages)),
        "max": float(np.max(percentages)),
    }


def _paired_difference_summary(values: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    differences = values - reference
    relative = _relative_percent_summary(values, reference)
    return {
        "mean_signed_difference": float(np.mean(differences)),
        "mean_absolute_difference": float(np.mean(np.abs(differences))),
        "max_absolute_difference": float(np.max(np.abs(differences))),
        "positive_cells": int(np.count_nonzero(differences > 0.0)),
        "negative_cells": int(np.count_nonzero(differences < 0.0)),
        "equal_cells": int(np.count_nonzero(differences == 0.0)),
        "cellwise_percent_change": relative,
    }


def _primary_replay_comparison(
    component_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
    primary_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify that the rerun full/zero paths reproduce the accepted primary rows."""

    details: dict[str, Any] = {}
    maximum = {
        "absolute_difference": -1.0,
        "label": "",
        "metric": "",
        "seed": -1,
        "regime_idx": -1,
        "component_value": float("nan"),
        "primary_value": float("nan"),
    }
    for label in ("icmpc_default", "icmpc_no_context"):
        details[label] = {}
        for metric in STRICT_MATCH_FIELDS:
            metric_max = -1.0
            metric_cell: dict[str, Any] = {}
            for seed in EXPECTED_SEEDS:
                for regime in EXPECTED_REGIMES:
                    component_value = float(component_rows[(seed, regime, label)][metric])
                    primary_value = float(primary_rows[(seed, regime, label)][metric])
                    difference = abs(component_value - primary_value)
                    if difference > metric_max:
                        metric_max = difference
                        metric_cell = {
                            "seed": seed,
                            "regime_idx": regime,
                            "component_value": component_value,
                            "primary_value": primary_value,
                        }
                    if difference > maximum["absolute_difference"]:
                        maximum = {
                            "absolute_difference": difference,
                            "label": label,
                            "metric": metric,
                            "seed": seed,
                            "regime_idx": regime,
                            "component_value": component_value,
                            "primary_value": primary_value,
                        }
            details[label][metric] = {
                "max_absolute_difference": metric_max,
                **metric_cell,
            }
    tolerance = 1e-5
    if maximum["absolute_difference"] > tolerance:
        raise ValueError(
            "component full/zero replay differs from primary benchmark by more than "
            f"{tolerance:g}: {maximum}"
        )
    return {
        "status": "verified_numerically_equivalent",
        "absolute_tolerance": tolerance,
        "overall_maximum": maximum,
        "by_label_and_metric": details,
    }


def _component_summary(
    component_runs: Path | None,
    primary_rows: Mapping[tuple[int, int, str], Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if component_runs is None:
        return [], {
            "status": "not_requested",
            "interpretation": "offset/Jacobian component attribution remains unresolved",
        }
    path = component_runs.expanduser()
    if path.is_dir():
        path = path / "runs.csv"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"component runs.csv does not exist: {path}")

    runs_sha256 = _sha256(path)
    rows = _read_csv(path)
    index = _validate_component_rows(rows)
    source_integrity = _validate_component_provenance(path, runs_sha256=runs_sha256)
    primary_replay = _primary_replay_comparison(index, primary_rows)
    cells = [(seed, regime) for seed in EXPECTED_SEEDS for regime in EXPECTED_REGIMES]
    summaries: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for metric in COMPONENT_METRICS:
        arrays = {
            label: np.asarray(
                [float(index[(seed, regime, label)][metric]) for seed, regime in cells],
                dtype=float,
            )
            for label in COMPONENT_LABELS
        }
        zero = arrays["icmpc_no_context"]
        full = arrays["icmpc_default"]
        full_minus_zero = float(np.mean(full - zero))
        summaries[metric] = {}
        for label in COMPONENT_LABELS:
            values = arrays[label]
            versus_zero = _paired_difference_summary(values, zero)
            versus_full = _paired_difference_summary(values, full)
            recovery = (
                100.0 * float(np.mean(values - zero)) / full_minus_zero
                if abs(full_minus_zero) > 1e-12
                else None
            )
            item = {
                "mean": float(np.mean(values)),
                "sample_std": float(np.std(values, ddof=1)),
                "versus_zero": versus_zero,
                "versus_full": versus_full,
                "recovery_ratio_pct": recovery,
            }
            summaries[metric][label] = item
            zero_pct = versus_zero["cellwise_percent_change"]
            full_pct = versus_full["cellwise_percent_change"]
            csv_rows.append(
                {
                    "metric": metric,
                    "label": label,
                    "n_cells": 15,
                    "mean": item["mean"],
                    "sample_std": item["sample_std"],
                    "mean_signed_difference_vs_zero": versus_zero[
                        "mean_signed_difference"
                    ],
                    "mean_absolute_difference_vs_zero": versus_zero[
                        "mean_absolute_difference"
                    ],
                    "max_absolute_difference_vs_zero": versus_zero[
                        "max_absolute_difference"
                    ],
                    "mean_cellwise_pct_vs_zero": zero_pct["mean"],
                    "median_cellwise_pct_vs_zero": zero_pct["median"],
                    "cellwise_pct_vs_zero_valid_cells": zero_pct["valid_cells"],
                    "positive_cells_vs_zero": versus_zero["positive_cells"],
                    "negative_cells_vs_zero": versus_zero["negative_cells"],
                    "equal_cells_vs_zero": versus_zero["equal_cells"],
                    "mean_signed_difference_vs_full": versus_full[
                        "mean_signed_difference"
                    ],
                    "mean_absolute_difference_vs_full": versus_full[
                        "mean_absolute_difference"
                    ],
                    "max_absolute_difference_vs_full": versus_full[
                        "max_absolute_difference"
                    ],
                    "mean_cellwise_pct_vs_full": full_pct["mean"],
                    "median_cellwise_pct_vs_full": full_pct["median"],
                    "cellwise_pct_vs_full_valid_cells": full_pct["valid_cells"],
                    "positive_cells_vs_full": versus_full["positive_cells"],
                    "negative_cells_vs_full": versus_full["negative_cells"],
                    "equal_cells_vs_full": versus_full["equal_cells"],
                    "recovery_ratio_pct": recovery,
                }
            )
    return csv_rows, {
        "status": "verified_frozen_component_benchmark",
        "post_hoc": True,
        "same_generator": True,
        "non_additive_factorization": True,
        "source_integrity": source_integrity,
        "design_integrity": {
            "rows": len(rows),
            "labels": list(COMPONENT_LABELS),
            "cells_per_label": 15,
            "status_error_fallback_nonoptimal": "all_ok_blank_error_zero_zero",
        },
        "primary_full_zero_replay": primary_replay,
        "recovery_definition": (
            "100 * mean(component - zero_context) / "
            "mean(full_context - zero_context)"
        ),
        "metrics": summaries,
        "interpretation": (
            "post-hoc same-generator component comparison; the economic effect is carried "
            "mainly by the context-dependent Jacobian path, without proving that the "
            "aggregate learned action-response derivative is more accurate"
        ),
    }


def _action_response_summary() -> dict[str, Any]:
    metrics = _read_json(ACTION_RESPONSE_PATH)
    action = metrics.get("action_response")
    if not isinstance(action, dict) or action.get("available") is not True:
        raise ValueError("locked action-response audit is unavailable")
    adaptive = float(action["nrmse_icl"])
    zero = float(action["nrmse_no_context"])
    if not (math.isfinite(adaptive) and math.isfinite(zero) and zero > 0.0):
        raise ValueError("locked action-response audit contains invalid aggregate errors")
    return {
        "status": "verified_locked_evaluation",
        "path": _repo_path(ACTION_RESPONSE_PATH),
        "sha256": _sha256(ACTION_RESPONSE_PATH),
        "definition": action["definition"],
        "n_probes": int(action["n_probes"]),
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "adaptive_nrmse": adaptive,
        "zero_context_nrmse": zero,
        "adaptive_minus_zero_pct": 100.0 * (adaptive - zero) / zero,
        "interpretation": (
            "aggregate action-response error is slightly higher with context; the component "
            "ablation identifies a decision path, not globally more accurate sensitivity"
        ),
    }


def _readme_text(diagnosis: Mapping[str, Any]) -> str:
    value = diagnosis["value_decomposition"]["icmpc_no_context"]["mean"]
    trajectory = diagnosis["trajectory_mechanism"][
        "icmpc_default_minus_icmpc_no_context"
    ]
    milestones = trajectory["milestone_biomass_summary"]
    weekly = trajectory["weekly_summary"]
    trace = diagnosis["trace_integrity"]
    component = diagnosis["component_analysis"]
    action_response = diagnosis["action_response_audit"]
    if component.get("status") == "not_requested":
        return f"""# Post-hoc ICL temporal diagnosis

**Status:** post-hoc descriptive diagnosis of the accepted 105-run benchmark. It
was not pre-registered, uses the same simulator family as training, and is not
independent confirmation.

- The adaptive, zero-context, and online-ridge rows map to
  **{trace['selected_traces']}** unique experiment IDs and trajectories.
- All trajectory-to-summary identities pass. Paired disturbances, progress
  coordinates, crop multipliers, and first actions agree before context can act.
- Relative to zero context, mean terminal dry biomass changes by
  **{value['delta_yield_g_m2']:.6f} g m-2** and net value by
  **{value['delta_profit_hfl_m2']:.8f} Hfl m-2**.
- Mean extra CO2 in week 1 is **{weekly[0]['co2_kg_m2']['mean']:.8f} kg m-2**.
  Mean biomass differences on days 1, 7, 14, and 35 are
  **{milestones['1']['mean_g_m2']:.4f}**, **{milestones['7']['mean_g_m2']:.4f}**,
  **{milestones['14']['mean_g_m2']:.4f}**, and
  **{milestones['35']['mean_g_m2']:.4f} g m-2**, respectively.

The superseded component experiment was not requested and no component artifact
is part of this diagnosis. The saved trajectories support descriptive temporal
comparisons only; they do not establish causal context-channel attribution,
resource-matched advantage, new-generator robustness, or real-greenhouse value.
"""
    metrics = component["metrics"]
    offset = "icmpc_offset_only"
    jacobian = "icmpc_jacobian_only"
    replay = component["primary_full_zero_replay"]["overall_maximum"]
    source = component["source_integrity"]
    return f"""# Post-hoc ICL mechanism diagnosis

**Status:** post-hoc descriptive diagnosis of the accepted 105-run primary benchmark and the
frozen 60-run component benchmark. It was not pre-registered, uses the same simulator family as
training, and is not independent confirmation.

## Verified from the accepted artifacts

- The final adaptive, zero-context, and online-ridge rows map to **{trace['selected_traces']}**
  unique experiment IDs and trajectories. Every trajectory and record is SHA-256 hashed in
  `primary_trace_manifest.csv` and linked back to one hashed partition from final provenance.
- All trajectory-to-summary identities pass. Paired disturbances, progress coordinates, crop
  multipliers, and first actions agree before context can act.
- Relative to zero context, mean terminal dry biomass changes by
  **{value['delta_yield_g_m2']:.6f} g m-2** and crop value by
  **{value['delta_crop_value_hfl_m2']:.8f} Hfl m-2**. Heat cost changes by
  **{value['delta_heat_cost_hfl_m2']:.8f} Hfl m-2**, CO2 cost by
  **{value['delta_co2_cost_hfl_m2']:.8f} Hfl m-2**, and net value by
  **{value['delta_profit_hfl_m2']:.8f} Hfl m-2**. The two monetary identities close to
  numerical precision in `value_decomposition.csv`.
- Mean extra CO2 in week 1 is **{weekly[0]['co2_kg_m2']['mean']:.8f} kg m-2**.
  Mean biomass differences are **{milestones['1']['mean_g_m2']:.4f}**,
  **{milestones['7']['mean_g_m2']:.4f}**, **{milestones['14']['mean_g_m2']:.4f}**, and
  **{milestones['35']['mean_g_m2']:.4f} g m-2** on days 1, 7, 14, and 35, respectively.

One final ridge cell had two exact record matches. Their metrics and trajectory SHA-256 hashes
were identical; the later record was selected and both IDs are retained in the trace manifest.
Any non-identical duplicate would make the script fail.

## Frozen component result

The component input has exactly four controllers x 15 paired cells, all with `status=ok`, blank
errors, zero fallback, and zero non-optimal solves. The adjacent provenance declares
`protocol=mechanism`; its 15 partition hashes pass. Frozen SHA-256 values are:

- `runs.csv`: `{source['runs_sha256']}`
- `provenance.json`: `{source['provenance_sha256']}`

Recovery is defined as `100 * mean(component - zero) / mean(full - zero)`. Thus it is a ratio of
paired mean effects, not an independent accuracy score.

- Offset-only recovers **{metrics['profit'][offset]['recovery_ratio_pct']:.3f}%** of the full
  profit effect, **{metrics['yield'][offset]['recovery_ratio_pct']:.3f}%** of the full yield
  effect, and **{metrics['co2_kg'][offset]['recovery_ratio_pct']:.3f}%** of the full CO2-use
  effect.
- Jacobian-only recovers **{metrics['profit'][jacobian]['recovery_ratio_pct']:.3f}%** of the full
  profit effect, **{metrics['yield'][jacobian]['recovery_ratio_pct']:.3f}%** of the full yield
  effect, and **{metrics['co2_kg'][jacobian]['recovery_ratio_pct']:.3f}%** of the full CO2-use
  effect. Its profit and yield are above zero context in
  **{metrics['profit'][jacobian]['versus_zero']['positive_cells']}/15** and
  **{metrics['yield'][jacobian]['versus_zero']['positive_cells']}/15** cells, respectively.
- Mean CO2 violation is **{metrics['viol_CO2'][jacobian]['mean']:.4f}%** for Jacobian-only,
  **{metrics['viol_CO2']['icmpc_default']['mean']:.4f}%** for full context,
  **{metrics['viol_CO2'][offset]['mean']:.4f}%** for offset-only, and
  **{metrics['viol_CO2']['icmpc_no_context']['mean']:.4f}%** for zero context.

These results place the simulated economic effect mainly on the **context-dependent Jacobian
path**. The value/path channel recovers little profit or yield by itself but is consistent with
constraint calibration: offset-only has zero mean CO2 violation, whereas zero context does not.
The two channels are not additive; Jacobian-only slightly exceeds the full profit/yield effect and
also has more CO2 violation, so subtracting one controller from another is not a causal allocation.

This result does **not** show that context learns a globally more accurate action sensitivity. In
the locked 960-probe prediction audit, aggregate action-response NRMSE changes from
`{action_response['zero_context_nrmse']:.10f}` without context to
`{action_response['adaptive_nrmse']:.10f}` with context, i.e.
**{action_response['adaptive_minus_zero_pct']:.3f}% higher error**. The closed-loop result may
therefore reflect a decision-relevant local Jacobian change near the MPC trajectory, or a favorable
same-generator bias. The current evidence cannot distinguish those explanations.

The mechanism rerun also verifies code-path continuity: full and zero context reproduce their
accepted primary rows within an absolute tolerance of
`{component['primary_full_zero_replay']['absolute_tolerance']:.0e}`. The largest difference is
`{replay['absolute_difference']:.10g}` in `{replay['metric']}` for `{replay['label']}` at weather
seed {replay['seed']}, regime {replay['regime_idx']}.

Detailed four-way means, paired signed/absolute differences to zero and full, cell-wise percentage
changes, positive/negative counts, and recovery ratios are in `component_mechanism.csv` and the
`component_analysis` block of `trajectory_mechanism.json`.

## Interpretation boundary

The accepted trajectories show front-loaded daytime CO2 and an early biomass lead. The formal
component result changes the earlier interpretation: the economic effect is mainly associated with
the context-dependent Jacobian path, while the value/path channel is more consistent with
constraint calibration. This is a post-hoc, same-generator mechanism finding, not evidence that
the controller is generally superior or that its learned derivatives are globally more accurate.

## Unresolved

- CO2-budget-matched and price-sensitivity experiments are required to separate scheduling value
  from simply spending more CO2.
- New weather seeds, continuous latent draws, and multiple selected checkpoint seeds are required
  before treating the approximately one-percent effect as more than a finite-generator result.
- Internal QP slack trajectories were not saved, so slack-penalty contributions cannot be
  reconstructed from these artifacts.

## Reproduce the current diagnosis

```powershell
.\\.venv\\Scripts\\python.exe scripts\\analyze_icl_mechanism.py `
  --component-runs results\\benchmarks\\35day_mechanism_v1
```

Generated files:

- `primary_trace_manifest.csv`: selected experiment IDs, artifact hashes, and partition sources.
- `value_decomposition.csv`: cell-level and 15-cell mean economic identities.
- `trajectory_mechanism.csv`: tidy cell-level and aggregate action/weekly/milestone diagnostics.
- `component_mechanism.csv`: four-way component means and paired effect/recovery diagnostics.
- `component_mechanism.json`: component integrity, replay check, and nested metric summaries.
- `trajectory_mechanism.json`: integrity, action-response, trajectory, and component summaries.
"""


def analyze(
    *,
    benchmark_dir: Path,
    output_dir: Path,
    component_runs: Path | None = None,
) -> dict[str, Any]:
    benchmark_dir = benchmark_dir.resolve()
    output_dir = output_dir.resolve()
    final_runs_path = benchmark_dir / "runs.csv"
    provenance_path = benchmark_dir / "provenance.json"
    if not final_runs_path.is_file() or not provenance_path.is_file():
        raise FileNotFoundError("benchmark directory must contain runs.csv and provenance.json")

    final_rows = _read_csv(final_runs_path)
    provenance = _read_json(provenance_path)
    primary_rows = _validate_primary_rows(final_rows, provenance)
    partitions = _partition_sources(provenance, primary_rows)
    matched, trace_rows = _match_records(primary_rows, partitions)

    contract = provenance["formal_comparison_contract"]
    envelope = contract["common_physical_envelope"]
    economics = envelope["economics"]
    action_limits = np.asarray(
        [
            envelope["actuator_limits"]["u_co2_max"],
            envelope["actuator_limits"]["u_vent_max"],
            envelope["actuator_limits"]["u_heat_max"],
        ],
        dtype=float,
    )
    dt_seconds = float(contract["shared_config"]["model"]["dt_seconds"])
    radiation_day_threshold = float(
        envelope["climate_constraints"]["radiation_day_threshold"]
    )

    trajectories: dict[tuple[int, int, str], Mapping[str, np.ndarray]] = {}
    metric_errors: dict[str, dict[str, float]] = {}
    for key, candidate in matched.items():
        arrays = _load_trajectory(candidate)
        trajectories[key] = arrays
        metric_errors[candidate.experiment_id] = _validate_trajectory_metrics(
            candidate,
            arrays,
            primary_rows[key],
            dt_seconds=dt_seconds,
        )

    value_rows, value_summary = _value_decomposition(primary_rows, economics)
    mechanism_rows, mechanism_summary = _trajectory_mechanism(
        trajectories,
        dt_seconds=dt_seconds,
        action_limits=action_limits,
        radiation_day_threshold=radiation_day_threshold,
    )
    component_rows, component_summary = _component_summary(component_runs, primary_rows)
    action_response_summary = _action_response_summary()
    component_source = component_summary.get("source_integrity", {})
    if (
        component_source.get("checkpoint_sha256")
        and component_source["checkpoint_sha256"]
        != action_response_summary["checkpoint_sha256"]
    ):
        raise ValueError("component benchmark and action-response audit use different checkpoints")

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "primary_trace_manifest.csv"
    value_path = output_dir / "value_decomposition.csv"
    mechanism_csv_path = output_dir / "trajectory_mechanism.csv"
    mechanism_json_path = output_dir / "trajectory_mechanism.json"
    component_csv_path = output_dir / "component_mechanism.csv"
    component_json_path = output_dir / "component_mechanism.json"
    readme_path = output_dir / "README.md"
    _write_csv(trace_path, trace_rows, tuple(trace_rows[0]))
    _write_csv(value_path, value_rows, tuple(value_rows[0]))
    _write_csv(mechanism_csv_path, mechanism_rows, tuple(mechanism_rows[0]))
    if component_rows:
        _write_csv(component_csv_path, component_rows, tuple(component_rows[0]))
    elif component_csv_path.exists():
        raise ValueError(
            "refusing to leave a stale component_mechanism.csv when no component was analyzed"
        )

    generated_at_utc = datetime.now(timezone.utc).isoformat()
    component_artifact = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc,
        "status": component_summary["status"],
        "post_hoc": True,
        "same_generator": True,
        "component_analysis": component_summary,
        "action_response_audit": action_response_summary,
        "output": {
            "component_mechanism_csv": _repo_path(component_csv_path),
            "component_mechanism_csv_sha256": (
                _sha256(component_csv_path) if component_rows else None
            ),
        },
        "claim_boundary": (
            "The economic effect is associated mainly with the context-dependent Jacobian "
            "path in this post-hoc same-generator design. Aggregate action-response accuracy "
            "did not improve, the two component paths are non-additive, and external control "
            "value is not established."
        ),
    }
    if component_rows:
        _atomic_write_text(
            component_json_path,
            json.dumps(component_artifact, indent=2) + "\n",
        )
    else:
        component_json_path.unlink(missing_ok=True)

    diagnosis: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc,
        "status": "completed_post_hoc_diagnosis",
        "post_hoc": True,
        "confirmatory_status": "not_preregistered_not_independent_confirmation",
        "inputs": {
            "final_runs_path": _repo_path(final_runs_path),
            "final_runs_sha256": _sha256(final_runs_path),
            "provenance_path": _repo_path(provenance_path),
            "provenance_sha256": _sha256(provenance_path),
            "analysis_script": _repo_path(Path(__file__)),
            "analysis_script_sha256": _sha256(Path(__file__)),
        },
        "constants": {
            "dt_seconds": dt_seconds,
            "action_limits": dict(zip(ACTION_NAMES, action_limits.tolist())),
            "radiation_day_threshold_w_m2": radiation_day_threshold,
            "economics": economics,
        },
        "trace_integrity": {
            "expected_traces": 45,
            "selected_traces": len(matched),
            "unique_experiment_ids": len({item.experiment_id for item in matched.values()}),
            "partition_sources": len({str(source["partition_runs_path"]) for source in partitions.values()}),
            "duplicate_match_cells": [
                {
                    "label": row["label"],
                    "seed": row["seed"],
                    "regime_idx": row["regime_idx"],
                    "candidate_ids": row["duplicate_candidate_experiment_ids"].split(";"),
                    "resolution": row["duplicate_resolution"],
                }
                for row in trace_rows
                if int(row["match_candidate_count"]) > 1
            ],
            "max_trajectory_metric_absolute_error": float(
                max(error for errors in metric_errors.values() for error in errors.values())
            ),
            "metric_identity_status": "verified",
            "trace_manifest_path": _repo_path(trace_path),
            "trace_manifest_sha256": _sha256(trace_path),
        },
        "value_decomposition": value_summary,
        "trajectory_mechanism": mechanism_summary,
        "action_response_audit": action_response_summary,
        "component_analysis": component_summary,
        "claim_boundaries": {
            "verified": (
                "artifact linkage, metric identities, paired disturbances/initial action, "
                "observed weekly actions, biomass milestones, economic arithmetic, and the "
                "complete frozen four-way component comparison"
            ),
            "consistent_with": (
                "the simulated economic effect being carried mainly by a decision-relevant "
                "context-dependent local Jacobian path, with the value path contributing to "
                "constraint calibration"
            ),
            "unresolved": (
                "whether the Jacobian path is locally accurate or favorably biased, "
                "resource-matched advantage, new-generator robustness, and real-greenhouse control"
            ),
        },
        "outputs": {
            "value_decomposition_csv": _repo_path(value_path),
            "value_decomposition_sha256": _sha256(value_path),
            "trajectory_mechanism_csv": _repo_path(mechanism_csv_path),
            "trajectory_mechanism_csv_sha256": _sha256(mechanism_csv_path),
            "component_mechanism_csv": _repo_path(component_csv_path),
            "component_mechanism_csv_sha256": (
                _sha256(component_csv_path) if component_rows else None
            ),
            "component_mechanism_json": (
                _repo_path(component_json_path) if component_rows else None
            ),
            "component_mechanism_json_sha256": (
                _sha256(component_json_path) if component_rows else None
            ),
        },
    }
    _atomic_write_text(mechanism_json_path, json.dumps(diagnosis, indent=2) + "\n")
    _atomic_write_text(readme_path, _readme_text(diagnosis))
    return diagnosis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="accepted primary benchmark directory containing runs.csv and provenance.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="diagnostic output directory",
    )
    parser.add_argument(
        "--component-runs",
        type=Path,
        default=DEFAULT_COMPONENT_RUNS,
        help=(
            "complete four-controller mechanism runs.csv (or its directory); defaults to "
            "the frozen 35day_mechanism_v1 benchmark"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diagnosis = analyze(
        benchmark_dir=args.benchmark_dir,
        output_dir=args.output_dir,
        component_runs=args.component_runs,
    )
    trace = diagnosis["trace_integrity"]
    print(
        "mechanism diagnosis completed: "
        f"{trace['selected_traces']} traces, "
        f"max metric error={trace['max_trajectory_metric_absolute_error']:.3e}, "
        f"output={args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
