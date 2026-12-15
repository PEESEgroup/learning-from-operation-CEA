"""Aggregate stage-associated Koidra results with moving-block bootstrap."""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from algorithm.validation_statistics import sample_task_blocks
from aggregate_greenlight_multiseed import (
    MODELS,
    _hierarchical_bootstrap,
)


SCOPES = {
    "early_mid_holdout": "paired_errors_early_mid.npz",
    "late_stage_ood": "paired_errors_late.npz",
}


def _gain(errors_zero, errors_adaptive):
    zero = np.sqrt(np.mean(errors_zero**2))
    adaptive = np.sqrt(np.mean(errors_adaptive**2))
    return 100.0 * (zero - adaptive) / zero


def _specificity_bootstrap(arrays_by_scope, *, repetitions, block_length, seed):
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        seed_indices = rng.integers(
            0, len(arrays_by_scope["late_stage_ood"]), size=len(arrays_by_scope["late_stage_ood"])
        )
        gains = {}
        for scope, arrays in arrays_by_scope.items():
            offsets = arrays[0]["task_offsets"]
            indices = sample_task_blocks(offsets, block_length, rng)
            zero = np.stack(
                [item["normalized_error__hybrid_zero_context"] for item in arrays]
            )[seed_indices][:, indices]
            adaptive = np.stack(
                [item["normalized_error__hybrid_adaptive_icl"] for item in arrays]
            )[seed_indices][:, indices]
            gains[scope] = _gain(zero, adaptive)
        differences.append(gains["late_stage_ood"] - gains["early_mid_holdout"])
    differences = np.asarray(differences)
    return {
        "late_minus_early_mid_gain_percentage_points": {
            "mean": float(differences.mean()),
            "ci95": [float(value) for value in np.quantile(differences, [0.025, 0.975])],
            "probability_late_gain_is_larger": float(np.mean(differences > 0.0)),
        },
        "interpretation": "A positive value would support stage-specific adaptation beyond ordinary temporal adaptation.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="results/biological_validation/koidra_stage_transition"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--block-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20260711)
    args = parser.parse_args()
    root = Path(args.root)
    seed_dirs = sorted(root.glob("seed_*"))
    if len(seed_dirs) < 2:
        raise ValueError("need at least two seed directories")
    results = [json.loads((path / "metrics.json").read_text()) for path in seed_dirs]
    rows = []
    arrays_by_scope = {}
    bootstrap = {}
    for scope, filename in SCOPES.items():
        for model in MODELS:
            values = np.asarray(
                [result[scope]["pooled"][model]["normalized_rmse"] for result in results]
            )
            rows.append(
                {
                    "scope": scope,
                    "model": model,
                    "n_seeds": len(values),
                    "normalized_rmse_mean": float(values.mean()),
                    "normalized_rmse_std": float(values.std(ddof=1)),
                }
            )
        arrays = [np.load(path / filename, allow_pickle=False) for path in seed_dirs]
        arrays_by_scope[scope] = arrays
        bootstrap[scope] = _hierarchical_bootstrap(
            arrays,
            repetitions=args.bootstrap,
            block_length=args.block_length,
            seed=args.seed,
        )
    specificity = _specificity_bootstrap(
        arrays_by_scope,
        repetitions=args.bootstrap,
        block_length=args.block_length,
        seed=args.seed,
    )
    with (root / "multiseed_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "seed_directories": [str(path) for path in seed_dirs],
        "bootstrap": bootstrap,
        "stage_specificity": specificity,
        "caveat": "stage is associated with calendar time, weather, and operations; this design does not causally isolate biomass effects",
    }
    (root / "bootstrap_summary.json").write_text(json.dumps(report, indent=2))
    for arrays in arrays_by_scope.values():
        for item in arrays:
            item.close()
    for scope, values in bootstrap.items():
        gain = values["adaptive_gain_percent"]
        print(
            f"{scope}: gain={gain['mean']:.2f}% "
            f"95% CI [{gain['ci95'][0]:.2f}, {gain['ci95'][1]:.2f}]"
        )
    value = specificity["late_minus_early_mid_gain_percentage_points"]
    print(
        f"late-minus-early gain={value['mean']:.2f} pp "
        f"95% CI [{value['ci95'][0]:.2f}, {value['ci95'][1]:.2f}]"
    )


if __name__ == "__main__":
    main()
