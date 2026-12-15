"""Aggregate GreenLight seeds with hierarchical moving-block bootstrap."""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from algorithm.validation_statistics import sample_task_blocks
from validate_koidra_within_season import CHANNELS, physical_outputs


MODELS = (
    "persistence",
    "raw_ridge",
    "positive_greybox",
    "hybrid_zero_context",
    "hybrid_adaptive_icl",
)
SCOPES = (
    ("one_step", "one_step", "pooled"),
    ("24h_all_steps", "open_loop_24h", "all_steps"),
    ("24h_endpoint", "open_loop_24h", "exact_24h_endpoints"),
)


def _hierarchical_bootstrap(arrays, *, repetitions, block_length, seed):
    rng = np.random.default_rng(seed)
    offsets = arrays[0]["task_offsets"]
    zero = np.stack([item["normalized_error__hybrid_zero_context"] for item in arrays])
    adaptive = np.stack(
        [item["normalized_error__hybrid_adaptive_icl"] for item in arrays]
    )
    zero_physical = np.stack(
        [item["physical_error__hybrid_zero_context"] for item in arrays]
    )
    adaptive_physical = np.stack(
        [item["physical_error__hybrid_adaptive_icl"] for item in arrays]
    )
    gains = []
    channel_differences = []
    for _ in range(repetitions):
        seed_indices = rng.integers(0, len(arrays), size=len(arrays))
        time_indices = sample_task_blocks(offsets, block_length, rng)
        z = zero[seed_indices][:, time_indices]
        a = adaptive[seed_indices][:, time_indices]
        z_rmse = np.sqrt(np.mean(z**2))
        a_rmse = np.sqrt(np.mean(a**2))
        gains.append(100.0 * (z_rmse - a_rmse) / z_rmse)
        zp = zero_physical[seed_indices][:, time_indices]
        ap = adaptive_physical[seed_indices][:, time_indices]
        channel_differences.append(
            np.sqrt(np.mean(ap**2, axis=(0, 1)))
            - np.sqrt(np.mean(zp**2, axis=(0, 1)))
        )
    gains = np.asarray(gains)
    channel_differences = np.asarray(channel_differences)
    return {
        "adaptive_gain_percent": {
            "mean": float(gains.mean()),
            "ci95": [float(value) for value in np.quantile(gains, [0.025, 0.975])],
            "probability_gain_positive": float(np.mean(gains > 0.0)),
        },
        "adaptive_minus_zero_physical_rmse": {
            channel: {
                "mean": float(channel_differences[:, index].mean()),
                "ci95": [
                    float(value)
                    for value in np.quantile(channel_differences[:, index], [0.025, 0.975])
                ],
                "probability_improves": float(
                    np.mean(channel_differences[:, index] < 0.0)
                ),
            }
            for index, channel in enumerate(CHANNELS)
        },
        "method": {
            "seed_resampling": "seeds sampled with replacement",
            "time_resampling": "moving blocks sampled independently within each test task",
            "block_length_transitions": block_length,
            "repetitions": repetitions,
        },
    }


def _segment_masks(signals):
    radiation = signals[:, 0]
    par = signals[:, 5]
    return {
        "all": np.ones(len(signals), dtype=bool),
        "daylight": radiation > 20.0,
        "night_lamp": (radiation <= 20.0) & (par > 50.0),
        "night_dark": (radiation <= 20.0) & (par <= 50.0),
        "vent_open": signals[:, 4] > 0.05,
        "pipe_heat": signals[:, 8] > 1.0,
        "co2_dosing": signals[:, 9] > 1e-6,
    }


def _diagnostics(protocol, arrays):
    signals = arrays[0]["signals"]
    rows = []
    for segment, mask in _segment_masks(signals).items():
        if not mask.any():
            continue
        for model in MODELS:
            values = []
            for item in arrays:
                errors = item[f"physical_error__{model}"][mask]
                values.append(np.sqrt(np.mean(errors**2, axis=0)))
            values = np.asarray(values)
            for index, channel in enumerate(CHANNELS):
                rows.append(
                    {
                        "protocol": protocol,
                        "segment": segment,
                        "n_transitions": int(mask.sum()),
                        "model": model,
                        "channel": channel,
                        "rmse_mean_across_seeds": float(values[:, index].mean()),
                        "rmse_std_across_seeds": float(values[:, index].std(ddof=1)),
                    }
                )
    state = arrays[0]["states"]
    target = arrays[0]["target"]
    physical_delta = physical_outputs(target) - physical_outputs(state)
    hardness = {
        channel: {
            "transition_rmse": float(np.sqrt(np.mean(physical_delta[:, index] ** 2))),
            "transition_std": float(physical_delta[:, index].std()),
            "transition_abs_p95": float(np.quantile(np.abs(physical_delta[:, index]), 0.95)),
        }
        for index, channel in enumerate(CHANNELS)
    }
    return rows, hardness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="results/physical_validation/greenlight_multiseed"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--block-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()
    root = Path(args.root)
    seed_dirs = sorted(path for path in root.glob("seed_*"))
    if len(seed_dirs) < 2:
        raise ValueError(f"need at least two seed directories under {root}")
    seed_results = [json.loads((path / "metrics.json").read_text()) for path in seed_dirs]
    protocols = tuple(seed_results[0])
    summary_rows = []
    bootstrap = {}
    diagnostic_rows = []
    hardness = {}
    for protocol in protocols:
        for scope, first, second in SCOPES:
            for model in MODELS:
                values = np.asarray(
                    [result[protocol][first][second][model]["normalized_rmse"] for result in seed_results]
                )
                summary_rows.append(
                    {
                        "protocol": protocol,
                        "scope": scope,
                        "model": model,
                        "n_seeds": len(values),
                        "normalized_rmse_mean": float(values.mean()),
                        "normalized_rmse_std": float(values.std(ddof=1)),
                    }
                )
        arrays = [
            np.load(path / f"paired_errors_{protocol}.npz", allow_pickle=False)
            for path in seed_dirs
        ]
        reference = arrays[0]
        for item in arrays[1:]:
            for key in ("states", "signals", "target", "task_offsets", "task_names"):
                if not np.array_equal(item[key], reference[key]):
                    raise ValueError(f"seed test arrays differ for {protocol}/{key}")
        bootstrap[protocol] = _hierarchical_bootstrap(
            arrays,
            repetitions=args.bootstrap,
            block_length=args.block_length,
            seed=args.seed,
        )
        rows, hardness[protocol] = _diagnostics(protocol, arrays)
        diagnostic_rows.extend(rows)
        for item in arrays:
            item.close()
    with (root / "multiseed_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (root / "channel_segment_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)
    report = {
        "seed_directories": [str(path) for path in seed_dirs],
        "bootstrap": bootstrap,
        "target_transition_hardness": hardness,
    }
    (root / "bootstrap_and_hardness.json").write_text(json.dumps(report, indent=2))
    for protocol, values in bootstrap.items():
        gain = values["adaptive_gain_percent"]
        print(
            f"{protocol}: adaptive gain={gain['mean']:.2f}% "
            f"95% CI [{gain['ci95'][0]:.2f}, {gain['ci95'][1]:.2f}], "
            f"P(gain>0)={gain['probability_gain_positive']:.3f}"
        )


if __name__ == "__main__":
    main()
