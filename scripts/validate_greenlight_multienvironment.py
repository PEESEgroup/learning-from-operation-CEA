"""Pilot multi-environment validation on real GreenLight and simulated shifts.

Protocols
---------
1. HPS -> LED and LED -> HPS: model weights see only the source real
   compartment's first 60%; the target is evaluated on its last 20%.
2. cLeakage OOD: model weights see only middle simulated leakage settings;
   low/high boundary settings are held out as test tasks.

Adaptive ICL context is strictly causal within each test task and never causes
weight updates.  Synthetic results are labelled stress tests, not real-world
evidence.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.seeding import seed_everything
from modeling.greenlight_data import ExoPromptSyntheticDataset, GreenLightMeasuredDataset
from modeling.koidra_greybox import SIGNAL_NAMES
from validate_koidra_within_season import (
    CHANNELS,
    ONE_STEP_MODELS,
    PositiveGreybox,
    TunedRawRidge,
    _collect,
    _guard_state,
    make_residual_tasks,
    metrics,
    physical_outputs,
    predict_residual_icl,
    split_bounds,
    train_residual_icl,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _macro_average(per_task: dict) -> dict:
    output = {"n": int(sum(item["n"] for item in per_task.values()))}
    output["normalized_rmse"] = float(
        np.mean([item["normalized_rmse"] for item in per_task.values()])
    )
    for channel in CHANNELS:
        output[channel] = {
            name: float(np.mean([item[channel][name] for item in per_task.values()]))
            for name in ("rmse", "mae", "bias")
        }
    return output


def _predict_fixed_context(
    model,
    query_xi,
    context_xi,
    context_residual,
    normalization,
    *,
    device,
):
    """Predict one residual using only labels observed before forecast origin."""

    x_center, x_scale, y_center, y_scale = normalization
    query = (np.asarray(query_xi, dtype=float) - x_center) / x_scale
    xs = (np.asarray(context_xi, dtype=float) - x_center) / x_scale
    ys = (np.asarray(context_residual, dtype=float) - y_center) / y_scale
    with torch.no_grad():
        output, _ = model(
            torch.tensor(xs[None], dtype=torch.float32, device=device),
            torch.tensor(ys[None], dtype=torch.float32, device=device),
            torch.tensor(query[None], dtype=torch.float32, device=device),
        )
    return output.cpu().numpy()[0] * y_scale + y_center


def hybrid_open_loop_24h(
    records,
    ridge,
    greybox,
    model,
    normalization,
    *,
    n_context,
    delta_scale,
    device,
    horizon=96,
):
    """Honest 24 h rollout with context frozen at each forecast origin.

    Future true residuals are never appended to context.  The first test window
    has zero target-domain context; subsequent non-overlapping windows may use
    only transitions observed before their own forecast origin.
    """

    model_names = (
        "persistence",
        "raw_ridge",
        "positive_greybox",
        "hybrid_zero_context",
        "hybrid_adaptive_icl",
    )
    target_all = []
    predictions_all = {name: [] for name in model_names}
    endpoint_target = []
    endpoint_predictions = {name: [] for name in model_names}
    windows = []
    by_task = {}
    for record in records:
        n = len(record.delta)
        _, test_start = split_bounds(n)
        observed_nominal = greybox.predict_delta(
            record.states[test_start:n], record.signals[test_start:n]
        )
        observed_residual = record.delta[test_start:n] - observed_nominal
        task_target = []
        task_predictions = {name: [] for name in model_names}
        for start in range(test_start, n - horizon + 1, horizon):
            target = record.states[start + 1 : start + horizon + 1]
            initial = record.states[start].copy()
            history_end = start - test_start
            history_start = max(0, history_end - n_context)
            context_xi = record.xi[
                test_start + history_start : test_start + history_end
            ]
            context_residual = observed_residual[history_start:history_end]
            predicted = {
                "persistence": np.tile(initial, (horizon, 1)),
                "raw_ridge": [],
                "positive_greybox": [],
                "hybrid_zero_context": [],
                "hybrid_adaptive_icl": [],
            }
            rolling = {name: initial.copy() for name in model_names if name != "persistence"}
            for offset in range(horizon):
                signal = record.signals[start + offset]
                rolling["raw_ridge"] = _guard_state(
                    rolling["raw_ridge"]
                    + ridge.predict_delta(rolling["raw_ridge"], signal)[0]
                )
                rolling["positive_greybox"] = _guard_state(
                    rolling["positive_greybox"]
                    + greybox.predict_delta(rolling["positive_greybox"], signal)[0]
                )
                for variant, use_context in (
                    ("hybrid_zero_context", False),
                    ("hybrid_adaptive_icl", True),
                ):
                    state = rolling[variant]
                    nominal = greybox.predict_delta(state, signal)[0]
                    query_xi = np.concatenate([state, signal])
                    residual = _predict_fixed_context(
                        model,
                        query_xi,
                        context_xi if use_context else np.empty((0, len(query_xi))),
                        context_residual if use_context else np.empty((0, 3)),
                        normalization,
                        device=device,
                    )
                    rolling[variant] = _guard_state(state + nominal + residual)
                for name in rolling:
                    predicted[name].append(rolling[name].copy())
            for name in rolling:
                predicted[name] = np.asarray(predicted[name])
            target_all.append(target)
            endpoint_target.append(target[-1])
            task_target.append(target)
            for name in model_names:
                predictions_all[name].append(predicted[name])
                endpoint_predictions[name].append(predicted[name][-1])
                task_predictions[name].append(predicted[name])
            windows.append(
                {
                    "task": record.team,
                    "start": int(start),
                    "horizon": horizon,
                    "observed_context_pairs": int(len(context_xi)),
                }
            )
        if task_target:
            target_values = np.concatenate(task_target)
            by_task[record.team] = {
                name: metrics(target_values, np.concatenate(values), delta_scale)
                for name, values in task_predictions.items()
            }
    if not target_all:
        raise ValueError("no complete 24-hour test windows")
    return {
        "target": np.concatenate(target_all),
        "predictions": {
            name: np.concatenate(values) for name, values in predictions_all.items()
        },
        "endpoint_target": np.stack(endpoint_target),
        "endpoint_predictions": {
            name: np.stack(values) for name, values in endpoint_predictions.items()
        },
        "windows": windows,
        "by_task_physical_metrics": by_task,
    }


def run_protocol(
    name,
    train_records,
    validation_records,
    test_records,
    *,
    args,
    device,
    evidence,
    source_files,
):
    train_states, train_signals, train_delta, train_xi = _collect(train_records, 0.0, 0.6)
    val_states, val_signals, val_delta, val_xi = _collect(validation_records, 0.6, 0.8)
    del val_states, val_signals
    delta_scale = np.maximum(train_delta.std(axis=0), 1e-9)
    greybox = PositiveGreybox().fit(train_states, train_signals, train_delta)
    ridge = TunedRawRidge().fit(train_xi, train_delta, val_xi, val_delta, delta_scale)
    Xi, residual_tasks, task_identities = make_residual_tasks(
        train_records, greybox, args.n_pairs, args.stride
    )
    model, normalization, history = train_residual_icl(
        Xi,
        residual_tasks,
        steps=args.steps,
        n_context=args.n_context,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    per_task = {}
    pooled_target = []
    pooled_predictions = {model_name: [] for model_name in ONE_STEP_MODELS}
    paired_task_names = []
    paired_task_offsets = [0]
    paired_states = []
    paired_signals = []
    paired_target = []
    paired_predictions = {model_name: [] for model_name in ONE_STEP_MODELS}
    for record in test_records:
        n = len(record.delta)
        _, test_start = split_bounds(n)
        states = record.states[test_start:n]
        signals = record.signals[test_start:n]
        target = record.eta[test_start:n]
        xi = record.xi[test_start:n]
        true_delta = record.delta[test_start:n]
        nominal_delta = greybox.predict_delta(states, signals)
        residual = true_delta - nominal_delta
        zero_residual = predict_residual_icl(
            model, xi, residual, normalization, n_context=0, device=device
        )
        adaptive_residual = predict_residual_icl(
            model,
            xi,
            residual,
            normalization,
            n_context=args.n_context,
            device=device,
        )
        predictions = {
            "persistence": states,
            "raw_ridge": states + ridge.predict_delta(states, signals),
            "positive_greybox": states + nominal_delta,
            "hybrid_zero_context": states + nominal_delta + zero_residual,
            "hybrid_adaptive_icl": states + nominal_delta + adaptive_residual,
        }
        per_task[record.team] = {
            model_name: metrics(target, prediction, delta_scale)
            for model_name, prediction in predictions.items()
        }
        pooled_target.append(target)
        paired_task_names.append(record.team)
        paired_task_offsets.append(paired_task_offsets[-1] + len(target))
        paired_states.append(states)
        paired_signals.append(signals)
        paired_target.append(target)
        for model_name, prediction in predictions.items():
            pooled_predictions[model_name].append(prediction)
            paired_predictions[model_name].append(prediction)

    pooled_target = np.concatenate(pooled_target)
    pooled_predictions = {
        model_name: np.concatenate(predictions)
        for model_name, predictions in pooled_predictions.items()
    }
    pooled = {
        model_name: metrics(pooled_target, prediction, delta_scale)
        for model_name, prediction in pooled_predictions.items()
    }
    macro = {
        model_name: _macro_average(
            {task: values[model_name] for task, values in per_task.items()}
        )
        for model_name in ONE_STEP_MODELS
    }
    rollout = hybrid_open_loop_24h(
        test_records,
        ridge,
        greybox,
        model,
        normalization,
        n_context=args.n_context,
        delta_scale=delta_scale,
        device=device,
    )
    rollout_metrics = {
        "all_steps": {
            model_name: metrics(
                rollout["target"], prediction, delta_scale
            )
            for model_name, prediction in rollout["predictions"].items()
        },
        "exact_24h_endpoints": {
            model_name: metrics(
                rollout["endpoint_target"], prediction, delta_scale
            )
            for model_name, prediction in rollout["endpoint_predictions"].items()
        },
        "by_task_physical_metrics": rollout["by_task_physical_metrics"],
    }
    target_array = np.concatenate(paired_target)
    prediction_arrays = {
        model_name: np.concatenate(values)
        for model_name, values in paired_predictions.items()
    }
    paired_arrays = {
        "states": np.concatenate(paired_states),
        "signals": np.concatenate(paired_signals),
        "target": target_array,
        "task_offsets": np.asarray(paired_task_offsets, dtype=int),
        "task_names": np.asarray(paired_task_names),
        "delta_scale": delta_scale,
    }
    for model_name, prediction in prediction_arrays.items():
        paired_arrays[f"normalized_error__{model_name}"] = (
            prediction - target_array
        ) / delta_scale
        paired_arrays[f"physical_error__{model_name}"] = (
            physical_outputs(prediction) - physical_outputs(target_array)
        )
    return {
        "metadata": {
            "protocol": name,
            "evidence_class": evidence,
            "split": "weights: train tasks first 60%; ridge alpha: validation tasks middle 20%; evaluation: held-out task(s) last 20%",
            "context_policy": "causal previous labelled transitions from the same held-out task; no weight updates",
            "dt_seconds": 900,
            "signal_names": list(SIGNAL_NAMES),
            "train_tasks": [record.team for record in train_records],
            "validation_tasks": [record.team for record in validation_records],
            "test_tasks": [record.team for record in test_records],
            "source_files": [
                {"path": str(path), "sha256": _file_sha256(path)} for path in source_files
            ],
            "ridge_alpha_selected_on_validation": float(ridge.alpha),
            "n_residual_training_tasks": int(len(Xi)),
            "training_window_identities": task_identities,
            "n_context": args.n_context,
            "n_pairs": args.n_pairs,
            "stride": args.stride,
            "train_steps": args.steps,
            "seed": args.seed,
            "device": device,
        },
        "greybox_coefficients": greybox.coefficients(),
        "training_history": history,
        "one_step": {"pooled": pooled, "macro_by_task": macro, "by_task": per_task},
        "open_loop_24h": {
            **rollout_metrics,
            "windows": rollout["windows"],
            "context_rule": "fixed context observed strictly before each forecast origin; no future labels or predicted labels appended",
        },
        "paired_arrays": paired_arrays,
        "checkpoint": {
            "state_dict": model.state_dict(),
            "cfg": model.cfg.__dict__,
            "normalization": normalization,
        },
    }


def _leakage_index(record) -> int:
    return int(record.scenario.rsplit("_", 1)[1])


def flatten(results):
    rows = []
    for protocol, result in results.items():
        for aggregation in ("pooled", "macro_by_task"):
            for model_name, values in result["one_step"][aggregation].items():
                row = {
                    "protocol": protocol,
                    "evidence_class": result["metadata"]["evidence_class"],
                    "aggregation": aggregation,
                    "model": model_name,
                    "n": values["n"],
                    "normalized_rmse": values["normalized_rmse"],
                }
                for channel in CHANNELS:
                    for metric_name, value in values[channel].items():
                        row[f"{channel}_{metric_name}"] = value
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--n-context", type=int, default=64)
    parser.add_argument("--n-pairs", type=int, default=128)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--out", default="results/physical_validation/greenlight_multienvironment_pilot"
    )
    args = parser.parse_args()
    if args.n_pairs <= args.n_context:
        raise ValueError("n-pairs must exceed n-context")
    seed_everything(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}, torch={torch.__version__}")

    measured = GreenLightMeasuredDataset(root=args.root)
    real = {domain: measured.transitions(domain) for domain in measured.domains()}
    real_paths = {domain: measured._path(domain) for domain in measured.domains()}
    results = {}
    for source, target in (("hps", "led"), ("led", "hps")):
        name = f"real_{source}_to_{target}"
        print(f"\n=== {name} ===")
        results[name] = run_protocol(
            name,
            [real[source]],
            [real[source]],
            [real[target]],
            args=args,
            device=device,
            evidence="real_adjacent_compartment_hardware_transfer",
            source_files=[real_paths[source], real_paths[target]],
        )
        torch.cuda.empty_cache() if device.startswith("cuda") else None

    synthetic = ExoPromptSyntheticDataset(root=args.root)
    leakage_items = sorted(
        (item for item in synthetic.inventory() if item.collection == "c_leakage"),
        key=_leakage_index,
    )
    train_indices = {2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19}
    validation_indices = {5, 9, 13, 17}
    test_indices = {0, 1, 20, 21}
    selected = [
        item
        for item in leakage_items
        if _leakage_index(item) in train_indices | validation_indices | test_indices
    ]
    print("\nLoading 22 controlled cLeakage trajectories...")
    records = {item.scenario: synthetic.transitions(item) for item in selected}
    by_index = {_leakage_index(item): records[item.scenario] for item in selected}
    print("\n=== synthetic_cleakage_boundary_ood ===")
    results["synthetic_cleakage_boundary_ood"] = run_protocol(
        "synthetic_cleakage_boundary_ood",
        [by_index[index] for index in sorted(train_indices)],
        [by_index[index] for index in sorted(validation_indices)],
        [by_index[index] for index in sorted(test_indices)],
        args=args,
        device=device,
        evidence="synthetic_controlled_mechanism_stress_test",
        source_files=[item.path for item in selected],
    )
    leakage_values = {
        item.scenario: json.loads(item.path.with_suffix(".json").read_text())["cLeakage"]
        for item in selected
    }
    results["synthetic_cleakage_boundary_ood"]["metadata"]["c_leakage_values"] = leakage_values

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    serializable = {
        name: {
            key: value
            for key, value in result.items()
            if key not in {"checkpoint", "paired_arrays"}
        }
        for name, result in results.items()
    }
    (out / "metrics.json").write_text(json.dumps(serializable, indent=2))
    rows = flatten(serializable)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, result in results.items():
        torch.save(result["checkpoint"], out / f"residual_icl_{name}.pt")
        np.savez_compressed(out / f"paired_errors_{name}.npz", **result["paired_arrays"])
    for name, result in serializable.items():
        pooled = result["one_step"]["pooled"]
        zero = pooled["hybrid_zero_context"]["normalized_rmse"]
        adaptive = pooled["hybrid_adaptive_icl"]["normalized_rmse"]
        gain = 100.0 * (zero - adaptive) / zero
        rollout_zero = result["open_loop_24h"]["all_steps"]["hybrid_zero_context"][
            "normalized_rmse"
        ]
        rollout_adaptive = result["open_loop_24h"]["all_steps"][
            "hybrid_adaptive_icl"
        ]["normalized_rmse"]
        print(
            f"{name}: one-step zero={zero:.4f}, adaptive={adaptive:.4f}, "
            f"gain={gain:.2f}%; 24h-all zero={rollout_zero:.4f}, "
            f"adaptive={rollout_adaptive:.4f}"
        )


if __name__ == "__main__":
    main()
