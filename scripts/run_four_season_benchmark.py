"""Run trace-complete 35-day controller comparisons in four synthetic seasons.

The repository does not contain four measured weather seasons suitable for the
four-state closed-loop simulator.  This protocol therefore uses the named
``SyntheticWeather`` climatologies and records those assumptions in the output
manifest.  Every 15-minute operation is retained, and a one-hour aggregation is
written for manuscript plotting without replacing the stepwise source trace.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - package-style import in tests
    from scripts import _bootstrap  # noqa: F401

import argparse
import copy
import csv
import gzip
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from common.config import load_config
from experiments.runner import run
from modeling.weather import SyntheticWeather
from scripts.run_35day_benchmark import (
    DEFAULT_CONFIGS,
    _calibration_paths,
    _controller_checkpoint_paths,
    _fingerprint_snapshot,
    _identity_drift,
    parse_seeds,
)


SEASONS = ("spring", "summer", "autumn", "winter")
TRACE_COLUMNS = (
    "season",
    "label",
    "seed",
    "regime_idx",
    "step",
    "time_days",
    "hour_index",
    "W_g_m2",
    "CO2_ppm",
    "T_C",
    "RH_pct",
    "u_co2_mg_m2_s",
    "u_vent_mm_s",
    "u_heat_W_m2",
    "solar_W_m2",
    "C_out_kg_m3",
    "T_out_C",
    "H_out_kg_m3",
    "step_resource_cost",
    "incremental_revenue",
    "crop_value",
    "viol_T_magnitude_C",
    "viol_RH_magnitude_pct",
    "viol_CO2_magnitude_ppm",
    "solver_status",
    "solver_name",
    "fallback",
)
HOURLY_COLUMNS = (
    "season",
    "label",
    "seed",
    "regime_idx",
    "hour_index",
    "time_days",
    "W_g_m2_last",
    "CO2_ppm_mean",
    "T_C_mean",
    "RH_pct_mean",
    "u_co2_mg_m2_s_mean",
    "u_vent_mm_s_mean",
    "u_heat_W_m2_mean",
    "solar_W_m2_mean",
    "T_out_C_mean",
    "H_out_kg_m3_mean",
    "resource_cost_sum",
    "incremental_revenue_sum",
    "crop_value_last",
    "viol_T_rate_fraction",
    "viol_RH_rate_fraction",
    "viol_CO2_rate_fraction",
    "viol_T_magnitude_mean_C",
    "viol_RH_magnitude_mean_pct",
    "viol_CO2_magnitude_mean_ppm",
    "fallback_fraction",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _parse_seasons(text: str) -> list[str]:
    seasons = [item.strip().lower() for item in text.split(",") if item.strip()]
    unknown = sorted(set(seasons) - set(SEASONS))
    if unknown:
        raise ValueError(f"unknown seasons {unknown}; expected values from {SEASONS}")
    if len(seasons) != len(set(seasons)):
        raise ValueError(f"season list contains duplicates: {seasons}")
    if not seasons:
        raise ValueError("at least one season is required")
    return seasons


def _weather_assumptions(dt_seconds: int) -> dict[str, dict[str, float | str]]:
    assumptions: dict[str, dict[str, float | str]] = {}
    for season in SEASONS:
        weather = SyntheticWeather(dt=dt_seconds, seed=0, season=season)
        assumptions[season] = {
            "source": "synthetic_assumption_not_measured_weather",
            "mean_outdoor_temperature_C": weather._T_mean,
            "peak_shortwave_radiation_W_m2": weather._I_peak,
            "outdoor_relative_humidity_fraction": weather._rh_out,
            "nominal_daylight_window": "06:00-18:00 local synthetic time",
            "temperature_diurnal_amplitude_C": 6.0,
            "temperature_noise_sd_C": 0.8,
            "daylight_radiation_noise_sd_fraction_of_peak": 0.05,
            "humidity_noise_sd_fraction": 0.03,
            "outdoor_co2_mean_ppm": 420.0,
            "outdoor_co2_noise_sd_ppm": 5.0,
        }
    return assumptions


def _runtime_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "torch", "gurobipy", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _git_snapshot(root: Path) -> dict[str, str | bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        )
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": True}


def _trace_arrays(ys, us, infos) -> dict[str, np.ndarray]:
    return {
        "ys": np.asarray(ys, dtype=float),
        "us": np.asarray(us, dtype=float),
        "disturbances": np.asarray([item.d for item in infos], dtype=float),
        "step_resource_cost": np.asarray(
            [item.energy_cost for item in infos], dtype=float
        ),
        "incremental_revenue": np.asarray(
            [item.revenue for item in infos], dtype=float
        ),
        "crop_value": np.asarray([item.crop_value for item in infos], dtype=float),
        "violations": np.asarray(
            [[item.viol_T, item.viol_RH, item.viol_CO2] for item in infos],
            dtype=float,
        ),
        "solver_status": np.asarray(
            [item.solver_status for item in infos], dtype=str
        ),
        "solver_name": np.asarray([item.solver_name for item in infos], dtype=str),
        "fallback": np.asarray([item.fallback_used for item in infos], dtype=bool),
    }


def _write_step_trace(
    path: Path,
    arrays: dict[str, np.ndarray],
    *,
    season: str,
    label: str,
    seed: int,
    regime_idx: int,
    dt_seconds: int,
) -> None:
    ys = arrays["ys"]
    us = arrays["us"]
    disturbances = arrays["disturbances"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_COLUMNS)
        writer.writeheader()
        for step in range(len(ys)):
            writer.writerow(
                {
                    "season": season,
                    "label": label,
                    "seed": seed,
                    "regime_idx": regime_idx,
                    "step": step,
                    "time_days": (step + 1) * dt_seconds / 86400.0,
                    "hour_index": step * dt_seconds // 3600,
                    "W_g_m2": ys[step, 0],
                    "CO2_ppm": ys[step, 1],
                    "T_C": ys[step, 2],
                    "RH_pct": ys[step, 3],
                    "u_co2_mg_m2_s": us[step, 0],
                    "u_vent_mm_s": us[step, 1],
                    "u_heat_W_m2": us[step, 2],
                    "solar_W_m2": disturbances[step, 0],
                    "C_out_kg_m3": disturbances[step, 1],
                    "T_out_C": disturbances[step, 2],
                    "H_out_kg_m3": disturbances[step, 3],
                    "step_resource_cost": arrays["step_resource_cost"][step],
                    "incremental_revenue": arrays["incremental_revenue"][step],
                    "crop_value": arrays["crop_value"][step],
                    "viol_T_magnitude_C": arrays["violations"][step, 0],
                    "viol_RH_magnitude_pct": arrays["violations"][step, 1],
                    "viol_CO2_magnitude_ppm": arrays["violations"][step, 2],
                    "solver_status": arrays["solver_status"][step],
                    "solver_name": arrays["solver_name"][step],
                    "fallback": int(arrays["fallback"][step]),
                }
            )


def _hourly_rows(
    arrays: dict[str, np.ndarray],
    *,
    season: str,
    label: str,
    seed: int,
    regime_idx: int,
    dt_seconds: int,
) -> list[dict]:
    steps_per_hour = 3600 / dt_seconds
    if not float(steps_per_hour).is_integer():
        raise ValueError("model.dt_seconds must divide one hour for hourly output")
    steps_per_hour = int(steps_per_hour)
    n_steps = len(arrays["ys"])
    if n_steps % steps_per_hour:
        raise ValueError("rollout length must contain complete hourly blocks")
    rows = []
    for hour_index, start in enumerate(range(0, n_steps, steps_per_hour)):
        stop = start + steps_per_hour
        state = arrays["ys"][start:stop]
        actions = arrays["us"][start:stop]
        weather = arrays["disturbances"][start:stop]
        rows.append(
            {
                "season": season,
                "label": label,
                "seed": seed,
                "regime_idx": regime_idx,
                "hour_index": hour_index,
                "time_days": stop * dt_seconds / 86400.0,
                "W_g_m2_last": state[-1, 0],
                "CO2_ppm_mean": state[:, 1].mean(),
                "T_C_mean": state[:, 2].mean(),
                "RH_pct_mean": state[:, 3].mean(),
                "u_co2_mg_m2_s_mean": actions[:, 0].mean(),
                "u_vent_mm_s_mean": actions[:, 1].mean(),
                "u_heat_W_m2_mean": actions[:, 2].mean(),
                "solar_W_m2_mean": weather[:, 0].mean(),
                "T_out_C_mean": weather[:, 2].mean(),
                "H_out_kg_m3_mean": weather[:, 3].mean(),
                "resource_cost_sum": arrays["step_resource_cost"][start:stop].sum(),
                "incremental_revenue_sum": arrays["incremental_revenue"][
                    start:stop
                ].sum(),
                "crop_value_last": arrays["crop_value"][stop - 1],
                "viol_T_rate_fraction": (
                    arrays["violations"][start:stop, 0] > 1e-6
                ).mean(),
                "viol_RH_rate_fraction": (
                    arrays["violations"][start:stop, 1] > 1e-6
                ).mean(),
                "viol_CO2_rate_fraction": (
                    arrays["violations"][start:stop, 2] > 1e-6
                ).mean(),
                "viol_T_magnitude_mean_C": arrays["violations"][
                    start:stop, 0
                ].mean(),
                "viol_RH_magnitude_mean_pct": arrays["violations"][
                    start:stop, 1
                ].mean(),
                "viol_CO2_magnitude_mean_ppm": arrays["violations"][
                    start:stop, 2
                ].mean(),
                "fallback_fraction": arrays["fallback"][start:stop].mean(),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | tuple[str, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summaries(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault((row["season"], row["label"]), []).append(row)
    output = []
    metric_names = (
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
    )
    for (season, label), group in sorted(groups.items()):
        item = {"season": season, "label": label, "n_cells": len(group)}
        for metric in metric_names:
            values = np.asarray([float(row[metric]) for row in group], dtype=float)
            item[f"{metric}_mean"] = float(values.mean())
            item[f"{metric}_min"] = float(values.min())
            item[f"{metric}_max"] = float(values.max())
        output.append(item)
    return output


def _select_operation_groups(
    rows: list[dict], proposed: str, comparator: str, n_groups: int
) -> dict:
    by_key = {
        (row["season"], int(row["seed"]), int(row["regime_idx"]), row["label"]): row
        for row in rows
        if row["status"] == "ok"
    }
    effects = []
    for season in SEASONS:
        paired = []
        cells = sorted(
            {
                (seed, regime)
                for (item_season, seed, regime, label) in by_key
                if item_season == season and label == proposed
            }
        )
        for seed, regime in cells:
            ours = by_key.get((season, seed, regime, proposed))
            base = by_key.get((season, seed, regime, comparator))
            if ours is not None and base is not None:
                paired.append(float(ours["profit"]) - float(base["profit"]))
        if paired:
            effects.append(
                {
                    "season": season,
                    "paired_cells": len(paired),
                    "mean_profit_difference": float(np.mean(paired)),
                }
            )
    ranked = sorted(effects, key=lambda item: item["mean_profit_difference"], reverse=True)
    return {
        "selection_rule": (
            f"post_hoc_top_{n_groups}_seasons_by_mean_paired_profit_difference_"
            f"{proposed}_minus_{comparator}; all four seasons remain in runs.csv and summary.csv"
        ),
        "proposed": proposed,
        "comparator": comparator,
        "ranked_seasons": ranked,
        "selected_seasons": [item["season"] for item in ranked[:n_groups]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--seasons", default=",".join(SEASONS))
    parser.add_argument(
        "--full-seasons",
        default="",
        help="complete season axis for a partitioned batch; defaults to --seasons",
    )
    parser.add_argument("--seeds", default="0")
    parser.add_argument(
        "--full-seeds",
        default="",
        help="complete weather-seed axis for a partitioned batch; defaults to --seeds",
    )
    parser.add_argument("--regime-idxs", default="0")
    parser.add_argument(
        "--full-regime-idxs",
        default="",
        help="complete regime axis for a partitioned batch; defaults to --regime-idxs",
    )
    parser.add_argument("--horizon-days", type=float, default=35.0)
    parser.add_argument("--summary-dir", default="results/four_season")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--batch-id", default="")
    parser.add_argument("--proposed", default="icmpc_default")
    parser.add_argument("--operation-comparator", default="robust_mpc")
    parser.add_argument("--operation-groups", type=int, default=2)
    args = parser.parse_args()

    if not np.isfinite(args.horizon_days) or args.horizon_days <= 0:
        raise ValueError("horizon-days must be finite and positive")
    if args.operation_groups < 1:
        raise ValueError("operation-groups must be positive")
    seasons = _parse_seasons(args.seasons)
    full_seasons = _parse_seasons(args.full_seasons or args.seasons)
    seeds = parse_seeds(args.seeds)
    full_seeds = sorted(parse_seeds(args.full_seeds or args.seeds))
    regimes = parse_seeds(args.regime_idxs)
    full_regimes = sorted(
        parse_seeds(args.full_regime_idxs or args.regime_idxs)
    )
    if not set(seasons).issubset(full_seasons):
        raise ValueError("partition seasons must be a subset of --full-seasons")
    if not set(seeds).issubset(full_seeds):
        raise ValueError("partition weather seeds must be a subset of --full-seeds")
    if not set(regimes).issubset(full_regimes):
        raise ValueError("partition regimes must be a subset of --full-regime-idxs")
    root = Path(__file__).resolve().parents[1]
    config_paths = [
        (Path(item) if Path(item).is_absolute() else root / item).resolve()
        for item in args.configs
    ]
    configs = [(path, load_config(path)) for path in config_paths]
    labels = [cfg.run.tag for _, cfg in configs]
    if len(labels) != len(set(labels)):
        raise ValueError(f"controller labels must be unique: {labels}")
    for needed in (args.proposed, args.operation_comparator):
        if needed not in labels:
            raise ValueError(f"required label {needed!r} is absent from {labels}")
    dt_values = {cfg.model.dt_seconds for _, cfg in configs}
    if len(dt_values) != 1:
        raise ValueError(f"all configs must share model.dt_seconds: {dt_values}")
    dt_seconds = next(iter(dt_values))

    run_id = args.run_id or f"four_season_{time.strftime('%Y%m%d-%H%M%S')}"
    batch_id = args.batch_id or run_id
    summary_root = Path(args.summary_dir).expanduser()
    if not summary_root.is_absolute():
        summary_root = root / summary_root
    out_dir = summary_root / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config_hashes = {
        path.relative_to(root).as_posix(): _sha256(path) for path, _ in configs
    }
    checkpoint_paths = _controller_checkpoint_paths(root, configs)
    calibration_paths = _calibration_paths(root, configs)
    initial_fingerprint = _fingerprint_snapshot(
        root,
        config_paths,
        checkpoint_paths,
        calibration_paths,
    )
    full_design = {
        "batch_id": batch_id,
        "seasons": full_seasons,
        "weather_seeds": full_seeds,
        "regime_idxs": full_regimes,
        "labels": labels,
        "horizon_days": args.horizon_days,
        "dt_seconds": dt_seconds,
        "config_sha256": config_hashes,
        "proposed": args.proposed,
        "operation_comparator": args.operation_comparator,
    }
    manifest = {
        "schema_version": 1,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": "four_named_synthetic_seasons_trace_complete",
        "evidence_scope": (
            "controlled simulation sensitivity across assumed seasonal climatologies; "
            "not measured four-season greenhouse validation"
        ),
        "seasons": seasons,
        "weather_seeds": seeds,
        "regime_idxs": regimes,
        "batch_id": batch_id,
        "full_design": full_design,
        "full_design_sha256": _canonical_sha256(full_design),
        "partition_identity_sha256": _canonical_sha256(
            {
                "full_design_sha256": _canonical_sha256(full_design),
                "seasons": seasons,
                "weather_seeds": seeds,
                "regime_idxs": regimes,
            }
        ),
        "horizon_days": args.horizon_days,
        "dt_seconds": dt_seconds,
        "expected_rows": len(seasons) * len(configs) * len(seeds) * len(regimes),
        "labels": labels,
        "config_sha256": config_hashes,
        "weather_assumptions": _weather_assumptions(dt_seconds),
        "runtime_versions": _runtime_versions(),
        "git": _git_snapshot(root),
        **initial_fingerprint,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rows: list[dict] = []
    hourly: list[dict] = []
    trajectory_index: list[dict] = []
    try:
        for season in seasons:
            for config_path, base_cfg in configs:
                for seed in seeds:
                    for regime_idx in regimes:
                        cfg = copy.deepcopy(base_cfg)
                        cfg.model.season = season
                        cfg.run.seed = seed
                        cfg.run.regime_idx = regime_idx
                        cfg.run.horizon_days = args.horizon_days
                        label = cfg.run.tag
                        print(
                            f"[four-season] {season} {label} seed={seed} "
                            f"regime={regime_idx} days={args.horizon_days}",
                            flush=True,
                        )
                        ys, us, infos, metrics = run(cfg, make_figures=False)
                        stem = _slug(
                            f"{season}__{label}__seed{seed}__regime{regime_idx}"
                        )
                        arrays = _trace_arrays(ys, us, infos)
                        npz_path = out_dir / "trajectories" / f"{stem}.npz"
                        npz_path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(npz_path, **arrays)
                        step_path = out_dir / "step_traces" / f"{stem}.csv.gz"
                        _write_step_trace(
                            step_path,
                            arrays,
                            season=season,
                            label=label,
                            seed=seed,
                            regime_idx=regime_idx,
                            dt_seconds=dt_seconds,
                        )
                        hourly.extend(
                            _hourly_rows(
                                arrays,
                                season=season,
                                label=label,
                                seed=seed,
                                regime_idx=regime_idx,
                                dt_seconds=dt_seconds,
                            )
                        )
                        row = {
                            "season": season,
                            "label": label,
                            "config": config_path.relative_to(root).as_posix(),
                            "seed": seed,
                            "regime_idx": regime_idx,
                            "horizon_days": args.horizon_days,
                            "status": "ok",
                            **metrics,
                        }
                        rows.append(row)
                        trajectory_index.append(
                            {
                                "season": season,
                                "label": label,
                                "seed": seed,
                                "regime_idx": regime_idx,
                                "npz": npz_path.relative_to(out_dir).as_posix(),
                                "npz_sha256": _sha256(npz_path),
                                "step_trace": step_path.relative_to(out_dir).as_posix(),
                                "step_trace_sha256": _sha256(step_path),
                                "n_steps": len(ys),
                            }
                        )
                        _write_csv(out_dir / "runs.csv", rows, list(rows[0]))
                        _write_csv(
                            out_dir / "trajectory_index.csv",
                            trajectory_index,
                            list(trajectory_index[0]),
                        )
                        _write_csv(out_dir / "hourly_operations.csv", hourly, HOURLY_COLUMNS)

        summaries = _summaries(rows)
        selection = _select_operation_groups(
            rows,
            proposed=args.proposed,
            comparator=args.operation_comparator,
            n_groups=args.operation_groups,
        )
        _write_csv(out_dir / "summary.csv", summaries, list(summaries[0]))
        (out_dir / "summary.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )
        (out_dir / "selected_operation_groups.json").write_text(
            json.dumps(selection, indent=2), encoding="utf-8"
        )
        final_fingerprint = _fingerprint_snapshot(
            root,
            config_paths,
            checkpoint_paths,
            calibration_paths,
        )
        drift = _identity_drift(initial_fingerprint, final_fingerprint)
        if drift:
            manifest["integrity_drift"] = drift
            raise RuntimeError("source or learned-artifact identity changed during run")
        manifest.update(
            {
                "status": "complete",
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "observed_rows": len(rows),
                "selected_operation_groups": selection,
            }
        )
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "observed_rows": len(rows),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote four-season benchmark to {out_dir}")


if __name__ == "__main__":
    main()
