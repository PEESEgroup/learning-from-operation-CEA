"""Leave-one-experiment-out ICL validation on lettuce growth responses.

Each treatment/DAP target is the mean of four destructively sampled plants.
Context therefore means earlier cohort means under the same treatment, not a
longitudinal measurement of the same plant.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.seeding import seed_everything
from modeling.lettuce_response import INPUT_NAMES, OUTPUT_NAMES, LettuceResponseDataset
from validate_koidra_within_season import predict_residual_icl, train_residual_icl


MODELS = ("ridge_group_cv", "icl_zero_context", "icl_adaptive_context")


def _seven_points(record):
    indices = np.linspace(0, len(record.inputs) - 1, 7).round().astype(int)
    if len(np.unique(indices)) != 7:
        raise ValueError(f"could not select seven unique harvest dates: {record.treatment_id}")
    return record.inputs[indices], np.log1p(record.outputs[indices])


def _metrics(target, prediction, train_scale):
    target = np.asarray(target, dtype=float)
    prediction = np.maximum(np.asarray(prediction, dtype=float), 0.0)
    result = {
        "n": int(len(target)),
        "normalized_rmse": float(np.sqrt(np.mean(((prediction - target) / train_scale) ** 2))),
    }
    for index, name in enumerate(OUTPUT_NAMES):
        residual = prediction[:, index] - target[:, index]
        denominator = np.sum((target[:, index] - target[:, index].mean()) ** 2)
        result[name] = {
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
            "r2": float(1.0 - np.sum(residual**2) / denominator),
        }
    return result


def run_fold(test_experiment, records, *, args, device):
    train = [record for record in records if record.experiment != test_experiment]
    test = [record for record in records if record.experiment == test_experiment]
    Xi, Y = zip(*[_seven_points(record) for record in train])
    Xi, Y = np.stack(Xi), np.stack(Y)
    model, normalization, history = train_residual_icl(
        Xi,
        Y,
        steps=args.steps,
        n_context=args.n_context,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    ridge_x = np.concatenate([record.inputs for record in train])
    ridge_y = np.log1p(np.concatenate([record.outputs for record in train]))
    groups = np.concatenate(
        [np.full(len(record.inputs), record.experiment) for record in train]
    )
    ridge_search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [1e-4, 1e-2, 1.0, 100.0, 1e4]},
        cv=GroupKFold(n_splits=3),
        scoring="neg_root_mean_squared_error",
    ).fit(ridge_x, ridge_y, groups=groups)
    train_scale = np.maximum(np.concatenate([record.outputs for record in train]).std(0), 1e-9)

    targets = []
    predictions = {name: [] for name in MODELS}
    by_treatment = {}
    for record in test:
        log_target = np.log1p(record.outputs)
        zero_log = predict_residual_icl(
            model,
            record.inputs,
            log_target,
            normalization,
            n_context=0,
            device=device,
        )
        adaptive_log = predict_residual_icl(
            model,
            record.inputs,
            log_target,
            normalization,
            n_context=args.n_context,
            device=device,
        )
        predicted = {
            "ridge_group_cv": np.expm1(ridge_search.predict(record.inputs)),
            "icl_zero_context": np.expm1(zero_log),
            "icl_adaptive_context": np.expm1(adaptive_log),
        }
        by_treatment[record.treatment_id] = {
            name: _metrics(record.outputs, values, train_scale)
            for name, values in predicted.items()
        }
        targets.append(record.outputs)
        for name, values in predicted.items():
            predictions[name].append(values)
    target = np.concatenate(targets)
    predictions = {name: np.concatenate(values) for name, values in predictions.items()}
    return {
        "metadata": {
            "test_experiment": test_experiment,
            "train_experiments": sorted({record.experiment for record in train}),
            "train_treatments": [record.treatment_id for record in train],
            "test_treatments": [record.treatment_id for record in test],
            "split": "leave one complete experiment out",
            "context_policy": "up to four earlier destructive-cohort means from the same held-out treatment",
            "input_names": list(INPUT_NAMES),
            "output_names": list(OUTPUT_NAMES),
            "ridge_alpha_group_cv": float(ridge_search.best_params_["ridge__alpha"]),
            "n_context": args.n_context,
            "train_steps": args.steps,
            "seed": args.seed,
            "device": device,
        },
        "training_history": history,
        "pooled": {name: _metrics(target, values, train_scale) for name, values in predictions.items()},
        "by_treatment": by_treatment,
        "checkpoint": {
            "state_dict": model.state_dict(),
            "cfg": model.cfg.__dict__,
            "normalization": normalization,
        },
    }


def flatten(results):
    rows = []
    for experiment, result in results.items():
        for model, values in result["pooled"].items():
            row = {
                "held_out_experiment": experiment,
                "model": model,
                "n": values["n"],
                "normalized_rmse": values["normalized_rmse"],
            }
            for output in OUTPUT_NAMES:
                for metric, value in values[output].items():
                    row[f"{output}_{metric}"] = value
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--n-context", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default=None)
    parser.add_argument(
        "--out", default="results/biological_validation/lettuce_response_icl_pilot"
    )
    args = parser.parse_args()
    if not 0 <= args.n_context < 7:
        raise ValueError("n-context must be between zero and six")
    seed_everything(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = LettuceResponseDataset(args.data)
    records = dataset.treatments()
    print(f"device={device}, treatments={len(records)}, sha256={dataset.fingerprint()}")
    results = {}
    checkpoints = {}
    for experiment in dataset.experiments():
        print(f"\n=== held out {experiment} ===")
        result = run_fold(experiment, records, args=args, device=device)
        checkpoints[experiment] = result.pop("checkpoint")
        results[experiment] = result
        zero = result["pooled"]["icl_zero_context"]["normalized_rmse"]
        adaptive = result["pooled"]["icl_adaptive_context"]["normalized_rmse"]
        print(f"{experiment}: zero={zero:.4f}, adaptive={adaptive:.4f}")
    metadata = {
        "dataset_path": str(dataset.path),
        "dataset_sha256": dataset.fingerprint(),
        "crop": "Batavia lettuce cultivar Othilie",
        "evidence_class": "real_destructive_growth_response_auxiliary",
        "warning": "treatments are confounded with experiment; rows are destructive cohorts, not repeated plants",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"metadata": metadata, "folds": results}, indent=2))
    rows = flatten(results)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for experiment, checkpoint in checkpoints.items():
        torch.save(checkpoint, out / f"icl_{experiment}.pt")


if __name__ == "__main__":
    main()
