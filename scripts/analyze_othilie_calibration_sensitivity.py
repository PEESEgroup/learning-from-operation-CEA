"""Describe how Othilie individual-plant sampling affects calibrated mean curves.

This is a sensitivity analysis around the fixed calibration-v3 artifact.  It
resamples the four destructively measured plants independently within every
retained treatment-by-harvest cell, rebuilds the cell means, and refits the
existing effective-canopy-area and effective-carbon-gain curves.  It never
writes the calibration artifact and never turns bootstrap variation into a
regime covariance.

The percentile envelopes are conditional, descriptive calibration
sensitivity.  They are not confidence intervals, cultivar variation, or a
plant-population distribution because treatments and four sequential source
experiments remain fixed and every plant is observed only once.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as a module in tests
    from scripts import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy

from modeling.biological_calibration import CalibratedBiologicalPrior
from modeling.lettuce_response import LettuceResponseDataset, LettuceTreatment
from scripts import calibrate_biological_prior as calibration


SENSITIVITY_SCHEMA = "othilie_calibration_sensitivity_v1"
DEFAULT_DRAWS = 200
DEFAULT_SEED = 20260713
QUANTILE_LEVELS = (0.025, 0.5, 0.975)
QUANTILE_LABELS = ("q025", "q500", "q975")
OUTPUT_COLUMNS = ("FW_Shoot", "DW_Total", "Leaf area")
CELL_COLUMNS = (
    "Experiment",
    "T_air",
    "T_root",
    "PPFD",
    "Days after Transplanting",
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_PATH = (
    REPO_ROOT / "results" / "calibration" / "lettuce_biology_v3" / "calibration.json"
)
DEFAULT_OUTPUT_PATH = DEFAULT_CALIBRATION_PATH.parent / "sensitivity_v1"
CODE_DEPENDENCIES = (
    Path(__file__).resolve(),
    REPO_ROOT / "scripts" / "calibrate_biological_prior.py",
    REPO_ROOT / "modeling" / "biological_calibration.py",
    REPO_ROOT / "modeling" / "lettuce_response.py",
    REPO_ROOT / "modeling" / "van_henten.py",
    REPO_ROOT / "modeling" / "weather.py",
    REPO_ROOT / "common" / "params.py",
)
RESULT_FILE_NAMES = (
    "summary.json",
    "bootstrap_draws.csv",
    "curve_knot_envelopes.csv",
    "metric_envelopes.csv",
    "loeo_reference.csv",
    "failures.csv",
    "README.md",
    "manifest.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_sha256(paths: Iterable[Path]) -> str:
    """Hash relevant source files with stable repository-relative labels."""

    digest = hashlib.sha256()
    for path in sorted((Path(item).resolve() for item in paths), key=lambda item: str(item)):
        try:
            label = path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            label = path.name
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_provenance() -> dict[str, object]:
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "repository_head_sha": head.stdout.strip() if head.returncode == 0 else None,
        "repository_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def inspect_output_directory(output_dir: Path, *, allow_overwrite: bool) -> dict[str, object]:
    """Refuse accidental result mixing and describe any explicit replacement."""

    output_dir = Path(output_dir).expanduser().resolve()
    if not output_dir.exists():
        return {
            "allow_overwrite": allow_overwrite,
            "replaced_existing_output": False,
            "replaced_file_names": [],
        }
    if not output_dir.is_dir():
        raise NotADirectoryError(output_dir)
    entries = sorted(item.name for item in output_dir.iterdir())
    if not entries:
        return {
            "allow_overwrite": allow_overwrite,
            "replaced_existing_output": False,
            "replaced_file_names": [],
        }
    if not allow_overwrite:
        raise FileExistsError(
            f"sensitivity output directory is non-empty: {output_dir}; "
            "pass --allow-overwrite only after archiving or verifying the existing run"
        )
    unexpected = sorted(set(entries) - set(RESULT_FILE_NAMES))
    if unexpected:
        raise ValueError(
            "refusing to mix sensitivity outputs with unexpected existing files: "
            f"{unexpected}"
        )

    replaced_summary = output_dir / "summary.json"
    replaced_run = None
    replaced_summary_sha256 = None
    if replaced_summary.is_file():
        replaced_summary_sha256 = _sha256(replaced_summary)
        try:
            replaced_run = json.loads(replaced_summary.read_text(encoding="utf-8")).get("run")
        except (json.JSONDecodeError, UnicodeDecodeError):
            replaced_run = {"status": "existing summary could not be parsed"}
    return {
        "allow_overwrite": True,
        "replaced_existing_output": True,
        "replaced_file_names": entries,
        "replaced_summary_sha256": replaced_summary_sha256,
        "replaced_run": replaced_run,
        "replacement_limit": (
            "only the known sensitivity-v1 result file set may be overwritten; "
            "unexpected files cause failure"
        ),
    }


def _cell_key(values: Sequence[object]) -> tuple[str, float, float, float, float]:
    if len(values) != 5:
        raise ValueError("an Othilie cell key must contain five values")
    return (
        str(values[0]),
        float(values[1]),
        float(values[2]),
        float(values[3]),
        float(values[4]),
    )


def _record_cell_key(record: LettuceTreatment, harvest_index: int) -> tuple[str, ...]:
    inputs = record.inputs[harvest_index]
    return _cell_key(
        (
            record.experiment,
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[0],
        )
    )


def build_retained_cell_outputs(
    raw_frame: pd.DataFrame,
    records: Sequence[LettuceTreatment],
) -> dict[tuple[str, float, float, float, float], np.ndarray]:
    """Return four individual output rows for every retained calibration cell."""

    missing = sorted(set(CELL_COLUMNS + OUTPUT_COLUMNS) - set(raw_frame.columns))
    if missing:
        raise ValueError(f"Othilie raw frame is missing sensitivity columns: {missing}")

    expected_keys = {
        _record_cell_key(record, index)
        for record in records
        for index in range(len(record.inputs))
    }
    cells: dict[tuple[str, float, float, float, float], np.ndarray] = {}
    for raw_key, group in raw_frame.groupby(list(CELL_COLUMNS), observed=True, sort=True):
        key = _cell_key(raw_key)
        if key not in expected_keys:
            continue
        outputs = group[list(OUTPUT_COLUMNS)].to_numpy(dtype=float)
        if outputs.shape != (4, len(OUTPUT_COLUMNS)):
            raise ValueError(f"expected four individual plants in retained Othilie cell {key}")
        if not np.all(np.isfinite(outputs)):
            raise ValueError(f"non-finite individual outputs in retained Othilie cell {key}")
        if np.any(outputs[:, 1:] <= 0.0):
            raise ValueError(f"non-positive dry mass or leaf area in retained Othilie cell {key}")
        cells[key] = outputs

    missing_keys = sorted(expected_keys - set(cells))
    extra_keys = sorted(set(cells) - expected_keys)
    if missing_keys or extra_keys:
        raise ValueError(
            "retained individual-cell coverage does not match calibration records: "
            f"missing={missing_keys[:3]}, extra={extra_keys[:3]}"
        )

    for record in records:
        reconstructed = np.vstack(
            [cells[_record_cell_key(record, index)].mean(axis=0) for index in range(len(record.inputs))]
        )
        if not np.allclose(reconstructed, record.outputs, rtol=1e-12, atol=1e-12):
            raise ValueError(
                f"individual rows do not reconstruct retained treatment means: {record.treatment_id}"
            )
    return cells


def bootstrap_records(
    records: Sequence[LettuceTreatment],
    cells: Mapping[tuple[str, float, float, float, float], np.ndarray],
    rng: np.random.Generator,
) -> tuple[LettuceTreatment, ...]:
    """Resample four plants with replacement within each fixed calibration cell."""

    sampled_records = []
    for record in records:
        outputs = np.empty_like(record.outputs, dtype=float)
        for index in range(len(record.inputs)):
            values = np.asarray(cells[_record_cell_key(record, index)], dtype=float)
            sample_indices = rng.integers(0, values.shape[0], size=values.shape[0])
            outputs[index] = values[sample_indices].mean(axis=0)
        sampled_records.append(
            LettuceTreatment(
                experiment=record.experiment,
                treatment_id=record.treatment_id,
                inputs=record.inputs.copy(),
                outputs=outputs,
                replicate_counts=record.replicate_counts.copy(),
            )
        )
    return tuple(sampled_records)


def _rmse(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array**2)))


def fit_one_draw(
    sampled_records: Sequence[LettuceTreatment],
    original_records: Sequence[LettuceTreatment],
    knots: np.ndarray,
    baseline_lai_log: np.ndarray,
    baseline_photo_log: np.ndarray,
    baseline_resp_log: float,
) -> dict[str, object]:
    """Refit current calibration functions and evaluate on fixed original means."""

    lai_log, _, lai_fit, _ = calibration._fit_lai(sampled_records, knots)
    photo_log, resp_log, _, growth_fit = calibration._fit_photo_and_resp(
        sampled_records,
        knots,
        lai_log,
        initial_log_parameters=np.concatenate(
            [np.asarray(baseline_photo_log, dtype=float), [float(baseline_resp_log)]]
        ),
    )
    if not growth_fit["optimizer_success"]:
        raise RuntimeError(f"growth optimizer failed: {growth_fit['optimizer_message']}")

    original_lai_residual = calibration._evaluate_lai_log_residuals(
        original_records,
        knots,
        lai_log,
    )
    _, original_growth_log_residual, original_growth_g_residual = (
        calibration._evaluate_growth_residuals(
            original_records,
            knots,
            lai_log,
            photo_log,
            resp_log,
        )
    )
    return {
        "lai_log_knots": np.asarray(lai_log, dtype=float),
        "photo_log_knots": np.asarray(photo_log, dtype=float),
        "resp_log_multiplier": float(resp_log),
        "resp_multiplier": float(np.exp(resp_log)),
        "bootstrap_fit_lai_rmse_log": float(lai_fit["rmse_log"]),
        "bootstrap_fit_growth_rmse_log_dry_mass": float(growth_fit["rmse_log_dry_mass"]),
        "bootstrap_fit_growth_rmse_total_dry_mass_g_plant": float(
            growth_fit["rmse_total_dry_mass_g_plant"]
        ),
        "original_means_lai_rmse_log": _rmse(original_lai_residual),
        "original_means_growth_rmse_log_dry_mass": _rmse(original_growth_log_residual),
        "original_means_growth_rmse_total_dry_mass_g_plant": _rmse(
            original_growth_g_residual
        ),
        "max_abs_lai_log_knot_delta": float(
            np.max(np.abs(np.asarray(lai_log) - baseline_lai_log))
        ),
        "max_abs_photo_log_knot_delta": float(
            np.max(np.abs(np.asarray(photo_log) - baseline_photo_log))
        ),
    }


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("percentile summary requires a non-empty finite vector")
    quantiles = np.quantile(array, QUANTILE_LEVELS, method="linear")
    return {label: float(value) for label, value in zip(QUANTILE_LABELS, quantiles)}


def make_draw_table(draw_results: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    rows = []
    for result in draw_results:
        row = {
            key: value
            for key, value in result.items()
            if key not in {"lai_log_knots", "photo_log_knots"}
        }
        for quantity in ("lai", "photo"):
            for index, value in enumerate(result[f"{quantity}_log_knots"]):
                row[f"{quantity}_log_knot_{index}"] = float(value)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("draw").reset_index(drop=True)


def make_curve_envelopes(
    draw_results: Sequence[Mapping[str, object]],
    knots: np.ndarray,
    baseline: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for quantity in ("lai", "photo"):
        matrix = np.vstack([result[f"{quantity}_log_knots"] for result in draw_results])
        for index, progress in enumerate(knots):
            log_summary = _quantiles(matrix[:, index])
            row = {
                "quantity": quantity,
                "knot_index": index,
                "relative_stage": float(progress),
                "baseline_log_multiplier": float(baseline[quantity][index]),
                "baseline_multiplier": float(np.exp(baseline[quantity][index])),
                "n_successful_draws": int(matrix.shape[0]),
                "interpretation": "descriptive within-cell resampling sensitivity, not a CI",
            }
            for label, value in log_summary.items():
                row[f"{label}_log_multiplier"] = value
                row[f"{label}_multiplier"] = float(np.exp(value))
            rows.append(row)
    return pd.DataFrame(rows)


METRIC_METADATA = {
    "bootstrap_fit_lai_rmse_log": ("log multiplier", "resampled cell means"),
    "bootstrap_fit_growth_rmse_log_dry_mass": ("log dry mass", "resampled cell means"),
    "bootstrap_fit_growth_rmse_total_dry_mass_g_plant": (
        "g plant-1",
        "resampled cell means",
    ),
    "original_means_lai_rmse_log": ("log multiplier", "fixed original cell means"),
    "original_means_growth_rmse_log_dry_mass": (
        "log dry mass",
        "fixed original cell means",
    ),
    "original_means_growth_rmse_total_dry_mass_g_plant": (
        "g plant-1",
        "fixed original cell means",
    ),
    "resp_multiplier": ("multiplier", "prior-dominated nuisance fit"),
    "max_abs_lai_log_knot_delta": ("log multiplier", "relative to calibration-v3"),
    "max_abs_photo_log_knot_delta": ("log multiplier", "relative to calibration-v3"),
}


def make_metric_envelopes(
    draw_results: Sequence[Mapping[str, object]],
    baseline_values: Mapping[str, float],
) -> pd.DataFrame:
    rows = []
    for metric, (unit, evaluation_data) in METRIC_METADATA.items():
        summary = _quantiles([float(result[metric]) for result in draw_results])
        rows.append(
            {
                "metric": metric,
                "unit": unit,
                "evaluation_data": evaluation_data,
                "baseline_value": float(baseline_values[metric]),
                **summary,
                "n_successful_draws": len(draw_results),
                "interpretation": "descriptive within-cell resampling sensitivity, not a CI",
            }
        )
    return pd.DataFrame(rows)


def make_loeo_table(loeo: Mapping[str, object]) -> pd.DataFrame:
    rows = []
    for scope, values in [("pooled", loeo["pooled"]), *loeo["folds"].items()]:
        rows.append(
            {
                "scope": scope,
                **values,
                "source": "fixed calibration-v3 grouped LOEO; not rerun within bootstrap draws",
                "interpretation": "sequential batch sensitivity, not independent population validation",
            }
        )
    return pd.DataFrame(rows)


def _baseline_values(
    prior: CalibratedBiologicalPrior,
    original_records: Sequence[LettuceTreatment],
    knots: np.ndarray,
) -> tuple[dict[str, float], dict[str, object]]:
    """Refit once and require exact agreement with the pinned calibration centres."""

    lai_log, _, lai_fit, _ = calibration._fit_lai(original_records, knots)
    photo_log, resp_log, _, growth_fit = calibration._fit_photo_and_resp(
        original_records,
        knots,
        lai_log,
    )
    expected_lai = np.asarray(prior.mean_log_multipliers["lai"], dtype=float)
    expected_photo = np.asarray(prior.mean_log_multipliers["photo"], dtype=float)
    expected_resp = float(np.asarray(prior.mean_log_multipliers["resp"])[0])
    if not np.allclose(lai_log, expected_lai, rtol=0.0, atol=1e-12):
        raise ValueError("current code/source no longer reproduces calibration-v3 LAI centre")
    if not np.allclose(photo_log, expected_photo, rtol=0.0, atol=1e-12):
        raise ValueError("current code/source no longer reproduces calibration-v3 photo centre")
    if not np.isclose(resp_log, expected_resp, rtol=0.0, atol=1e-12):
        raise ValueError("current code/source no longer reproduces calibration-v3 respiration centre")

    baseline = {
        "bootstrap_fit_lai_rmse_log": float(lai_fit["rmse_log"]),
        "bootstrap_fit_growth_rmse_log_dry_mass": float(growth_fit["rmse_log_dry_mass"]),
        "bootstrap_fit_growth_rmse_total_dry_mass_g_plant": float(
            growth_fit["rmse_total_dry_mass_g_plant"]
        ),
        "original_means_lai_rmse_log": float(lai_fit["rmse_log"]),
        "original_means_growth_rmse_log_dry_mass": float(growth_fit["rmse_log_dry_mass"]),
        "original_means_growth_rmse_total_dry_mass_g_plant": float(
            growth_fit["rmse_total_dry_mass_g_plant"]
        ),
        "resp_multiplier": float(np.exp(resp_log)),
        "max_abs_lai_log_knot_delta": 0.0,
        "max_abs_photo_log_knot_delta": 0.0,
    }
    detail = {
        "lai_log_knots": np.asarray(lai_log, dtype=float),
        "photo_log_knots": np.asarray(photo_log, dtype=float),
        "resp_log_multiplier": float(resp_log),
        "resp_multiplier": float(np.exp(resp_log)),
        "fit_metrics": {
            "lai": dict(lai_fit),
            "growth": dict(growth_fit),
        },
    }
    return baseline, detail


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _output_readme(summary: Mapping[str, object]) -> str:
    run = summary["run"]
    return f"""# Othilie calibration sensitivity v1

This directory is a read-only sensitivity analysis around the pinned
`lettuce_biology_v3/calibration.json` artifact. It does not replace or modify
that artifact and is not consumed by surrogate training or regime generation.

Protocol: independently resample four individual plants with replacement inside
each of the 356 retained treatment-by-harvest cells, then refit the existing LAI
and effective-carbon-gain mean curves. This run requested {run['draws_requested']}
draws and completed {run['draws_successful']} successfully with seed
{run['seed']}.

Interpretation: the CSV percentile envelopes are descriptive calibration
sensitivity conditional on the fixed treatments and four sequential source
experiments. They are not population confidence intervals, cultivar variance,
or a new regime covariance. `loeo_reference.csv` reproduces the already pinned
grouped leave-one-experiment-out result; LOEO was not repeated in every draw.

Files:

- `summary.json`: protocol, provenance hashes, limitations, and compact results.
- `bootstrap_draws.csv`: one row per successful resampling draw.
- `curve_knot_envelopes.csv`: descriptive percentile envelopes at six stage knots.
- `metric_envelopes.csv`: descriptive ranges for fit and fixed-original-mean errors.
- `loeo_reference.csv`: existing calibration-v3 grouped batch check.
- `failures.csv`: failed draws, if any.
- `manifest.json`: SHA-256 hashes for the result files.
"""


def run_analysis(
    *,
    lettuce_path: Path | None,
    calibration_path: Path,
    output_dir: Path,
    draws: int,
    seed: int,
    run_note: str,
    allow_overwrite: bool = False,
) -> dict[str, object]:
    if draws <= 0:
        raise ValueError("draws must be positive")
    calibration_path = calibration_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_handling = inspect_output_directory(
        output_dir,
        allow_overwrite=allow_overwrite,
    )
    if not calibration_path.is_file():
        raise FileNotFoundError(calibration_path)
    calibration_hash_before = _sha256(calibration_path)

    prior = CalibratedBiologicalPrior.load(calibration_path)
    lettuce = LettuceResponseDataset(lettuce_path)
    source_hash_before = lettuce.fingerprint()
    expected_source_hash = prior.source_fingerprints.get("othilie_workbook_sha256")
    if expected_source_hash != source_hash_before:
        raise ValueError(
            "Othilie workbook SHA-256 does not match the pinned calibration-v3 source"
        )

    all_records = lettuce.treatments()
    original_records, excluded = calibration._partition_othilie_prior_records(all_records)
    raw_frame = lettuce._frame()
    cells = build_retained_cell_outputs(raw_frame, original_records)
    knots = np.asarray(prior.knots, dtype=float)
    baseline_values, baseline_detail = _baseline_values(prior, original_records, knots)

    start = time.perf_counter()
    draw_results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    seed_sequence = np.random.SeedSequence(seed)
    child_sequences = seed_sequence.spawn(draws)
    progress_every = max(draws // 20, 1)
    for draw, child in enumerate(child_sequences):
        draw_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        try:
            sampled_records = bootstrap_records(
                original_records,
                cells,
                np.random.default_rng(child),
            )
            result = fit_one_draw(
                sampled_records,
                original_records,
                knots,
                baseline_detail["lai_log_knots"],
                baseline_detail["photo_log_knots"],
                baseline_detail["resp_log_multiplier"],
            )
            result["draw"] = draw
            result["draw_seed_uint64"] = str(draw_seed)
            draw_results.append(result)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            failures.append(
                {
                    "draw": draw,
                    "draw_seed_uint64": str(draw_seed),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )
        if (draw + 1) % progress_every == 0 or draw + 1 == draws:
            print(
                f"completed {draw + 1}/{draws} draws "
                f"({len(draw_results)} successful, {len(failures)} failed)",
                flush=True,
            )
    runtime_s = float(time.perf_counter() - start)
    if not draw_results:
        raise RuntimeError("all sensitivity draws failed")

    draw_table = make_draw_table(draw_results)
    curve_table = make_curve_envelopes(
        draw_results,
        knots,
        {
            "lai": baseline_detail["lai_log_knots"],
            "photo": baseline_detail["photo_log_knots"],
        },
    )
    metric_table = make_metric_envelopes(draw_results, baseline_values)
    loeo = prior.fit_metrics["othilie_leave_one_experiment_out"]
    loeo_table = make_loeo_table(loeo)

    output_dir.mkdir(parents=True, exist_ok=True)
    draw_table.to_csv(output_dir / "bootstrap_draws.csv", index=False)
    curve_table.to_csv(output_dir / "curve_knot_envelopes.csv", index=False)
    metric_table.to_csv(output_dir / "metric_envelopes.csv", index=False)
    loeo_table.to_csv(output_dir / "loeo_reference.csv", index=False)
    pd.DataFrame(
        failures,
        columns=("draw", "draw_seed_uint64", "error_type", "error_message"),
    ).to_csv(output_dir / "failures.csv", index=False)

    source_hash_after = lettuce.fingerprint()
    calibration_hash_after = _sha256(calibration_path)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Othilie source changed during sensitivity analysis")
    if calibration_hash_after != calibration_hash_before:
        raise RuntimeError("calibration-v3 artifact changed during sensitivity analysis")

    code_hash = _bundle_sha256(CODE_DEPENDENCIES)
    git = _git_provenance()
    metric_summary = {
        row["metric"]: {
            "baseline_value": float(row["baseline_value"]),
            **{label: float(row[label]) for label in QUANTILE_LABELS},
            "unit": row["unit"],
            "evaluation_data": row["evaluation_data"],
        }
        for row in metric_table.to_dict(orient="records")
    }
    curve_summary: dict[str, list[dict[str, float]]] = {}
    for quantity in ("lai", "photo"):
        rows = curve_table[curve_table["quantity"] == quantity]
        curve_summary[quantity] = [
            {
                "relative_stage": float(row["relative_stage"]),
                "baseline_log_multiplier": float(row["baseline_log_multiplier"]),
                **{
                    f"{label}_log_multiplier": float(row[f"{label}_log_multiplier"])
                    for label in QUANTILE_LABELS
                },
            }
            for row in rows.to_dict(orient="records")
        ]

    summary: dict[str, object] = {
        "schema_version": SENSITIVITY_SCHEMA,
        "analysis_name": "Othilie within-cell individual-plant resampling sensitivity",
        "analysis_status": "descriptive_calibration_sensitivity",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "claim_limit": (
            "conditional sensitivity of fitted mean curves to four-plant endpoint sampling; "
            "not a confidence interval, posterior, cultivar variance, persistent plant-level "
            "coefficient distribution, or regime covariance"
        ),
        "output_handling": output_handling,
        "sampling_protocol": {
            "sampling_unit": "individual plant within retained treatment-by-harvest cell",
            "resampling_method": "nonparametric sampling with replacement",
            "plants_drawn_per_cell": 4,
            "cells_resampled_independently": True,
            "treatments_resampled": False,
            "experiments_resampled": False,
            "n_source_experiments": len({record.experiment for record in original_records}),
            "n_retained_treatments": len(original_records),
            "n_retained_cells": len(cells),
            "n_excluded_treatments": len(excluded),
            "fit_functions": [
                "scripts.calibrate_biological_prior._fit_lai",
                "scripts.calibrate_biological_prior._fit_photo_and_resp",
            ],
            "quantile_levels": list(QUANTILE_LEVELS),
            "quantile_method": "numpy linear",
            "loeo_role": (
                "existing calibration-v3 grouped LOEO is copied as a complementary fixed-batch "
                "check; it is not rerun within individual-plant bootstrap draws"
            ),
        },
        "provenance": {
            "othilie_workbook_path": str(lettuce.path.resolve()),
            "othilie_workbook_sha256": source_hash_before,
            "othilie_source_unchanged": source_hash_after == source_hash_before,
            "calibration_path": str(calibration_path),
            "calibration_json_sha256": calibration_hash_before,
            "calibration_fingerprint": prior.calibration_fingerprint,
            "calibration_artifact_unchanged": calibration_hash_after == calibration_hash_before,
            "analysis_code_bundle_files": [
                str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
                for path in CODE_DEPENDENCIES
            ],
            "analysis_code_bundle_sha256": code_hash,
            **git,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "run": {
            "draws_requested": draws,
            "draws_successful": len(draw_results),
            "draws_failed": len(failures),
            "seed": seed,
            "seed_scheme": "numpy.SeedSequence.spawn with one child sequence per draw",
            "runtime_seconds": runtime_s,
            "seconds_per_requested_draw": runtime_s / draws,
            "run_note": run_note,
        },
        "baseline_refit": {
            "reproduces_calibration_v3_centres_at_atol": 1e-12,
            "lai_log_knots": baseline_detail["lai_log_knots"].tolist(),
            "photo_log_knots": baseline_detail["photo_log_knots"].tolist(),
            "resp_log_multiplier": baseline_detail["resp_log_multiplier"],
            "resp_multiplier": baseline_detail["resp_multiplier"],
            "fit_metrics": baseline_detail["fit_metrics"],
        },
        "descriptive_metric_envelopes": metric_summary,
        "descriptive_curve_knot_envelopes": curve_summary,
        "existing_grouped_loeo": loeo,
        "limitations": [
            "four plants are resampled only within fixed treatment-by-harvest cells",
            "each source plant is destructively observed once, so persistent plant coefficients are not identified",
            "the four experiments are sequential batches with factor ranges partly confounded with experiment",
            "bootstrap draws do not identify respiration, conversion yield, transpiration, or cross-process covariance",
            "percentile envelopes quantify finite-sample endpoint sensitivity only and must not drive regime covariance",
        ],
        "output_files": list(RESULT_FILE_NAMES),
    }
    _write_json(output_dir / "summary.json", summary)
    (output_dir / "README.md").write_text(_output_readme(summary), encoding="utf-8")

    manifest_files = [
        "summary.json",
        "bootstrap_draws.csv",
        "curve_knot_envelopes.csv",
        "metric_envelopes.csv",
        "loeo_reference.csv",
        "failures.csv",
        "README.md",
    ]
    manifest = {
        "schema_version": SENSITIVITY_SCHEMA,
        "files": {name: _sha256(output_dir / name) for name in manifest_files},
    }
    _write_json(output_dir / "manifest.json", manifest)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lettuce-path",
        type=Path,
        default=None,
        help="optional Othilie workbook path; otherwise use the repository resolver",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="fixed calibration-v3 JSON to verify and read, never modify",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="versioned sensitivity output directory",
    )
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--run-note",
        default="default 200-draw descriptive sensitivity protocol",
        help="stored rationale when a timed run uses a non-default draw count",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help=(
            "replace only a complete known sensitivity-v1 file set; by default any "
            "non-empty output directory is rejected"
        ),
    )
    args = parser.parse_args()
    summary = run_analysis(
        lettuce_path=args.lettuce_path,
        calibration_path=args.calibration,
        output_dir=args.output,
        draws=args.draws,
        seed=args.seed,
        run_note=args.run_note,
        allow_overwrite=args.allow_overwrite,
    )
    print(
        json.dumps(
            {
                "schema_version": summary["schema_version"],
                "output": str(args.output.resolve()),
                "run": summary["run"],
                "calibration_artifact_unchanged": summary["provenance"][
                    "calibration_artifact_unchanged"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
