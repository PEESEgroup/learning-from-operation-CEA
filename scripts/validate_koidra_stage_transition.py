"""Stage-associated lettuce climate-transition validation on real Koidra data.

Crop dry weight is used only to anchor an observed late-stage boundary.  It is
never interpolated into a 15-minute prediction target.  The evaluated targets
remain measured C/T/H transitions.  Because crop stage, calendar time, weather,
and operations co-evolve, this protocol is stage-associated evidence rather
than a causal isolation of biology.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from common.seeding import seed_everything
from modeling.koidra_greybox import GreyboxTransitions, KoidraGreyboxDataset, SIGNAL_NAMES
from modeling.koidra_lettuce import KoidraLettuceDataset
from validate_koidra_within_season import (
    CHANNELS,
    ONE_STEP_MODELS,
    PositiveGreybox,
    TunedRawRidge,
    _collect,
    make_residual_tasks,
    metrics,
    physical_outputs,
    predict_residual_icl,
    split_bounds,
    train_residual_icl,
)


def _slice_record(record, first_s, last_s, label):
    first = int(np.searchsorted(record.timestamps, first_s, side="left"))
    last = int(np.searchsorted(record.timestamps, last_s, side="right"))
    if last - first < 200:
        raise ValueError(f"stage slice too short for {record.team}/{label}")
    return GreyboxTransitions(
        f"2022.1_{label}",
        record.team,
        record.timestamps[first:last],
        record.states[first:last],
        record.signals[first:last],
    )


def _stage_records(root=None, late_dry_weight_threshold=5.0):
    greybox_data = KoidraGreyboxDataset("2022.1", root=root)
    biomass_data = KoidraLettuceDataset(root=greybox_data.root)
    prelate = []
    late = []
    metadata = {}
    for team in greybox_data.teams():
        record = greybox_data.transitions(team)
        climate = biomass_data.climate(team)
        weather = biomass_data.weather()
        origin = min(climate.start, weather.start)
        dates, dry_weight = biomass_data.plant_weight(team)
        order = np.argsort(dates)
        dates = [dates[index] for index in order]
        dry_weight = dry_weight[order]
        if len(dates) < 5:
            raise ValueError(f"fewer than five valid biomass dates for {team}")
        candidates = np.flatnonzero(dry_weight >= late_dry_weight_threshold)
        if not len(candidates):
            raise ValueError(
                f"{team} never reaches late dry-weight threshold "
                f"{late_dry_weight_threshold:g} g/head"
            )
        late_index = int(candidates[0])
        if late_index == 0 or late_index == len(dates) - 1:
            raise ValueError(
                f"{team} lacks measured pre/late coverage around threshold "
                f"{late_dry_weight_threshold:g} g/head"
            )
        boundaries = np.asarray(
            [(stamp - origin).total_seconds() for stamp in dates], dtype=float
        )
        prelate.append(
            _slice_record(record, boundaries[0], boundaries[late_index], "prelate")
        )
        late.append(
            _slice_record(record, boundaries[late_index], boundaries[-1], "late")
        )
        metadata[team] = {
            "measurement_dates": [stamp.isoformat() for stamp in dates],
            "dry_weight_g_per_head": [float(value) for value in dry_weight],
            "late_start_date": dates[late_index].isoformat(),
            "late_start_dry_weight_g_per_head": float(dry_weight[late_index]),
            "late_dry_weight_threshold_g_per_head": float(
                late_dry_weight_threshold
            ),
            "final_date": dates[-1].isoformat(),
            "final_dry_weight_g_per_head": float(dry_weight[-1]),
        }
    return greybox_data, prelate, late, metadata


def _evaluate_scope(records, greybox, ridge, model, normalization, delta_scale, args, device):
    pooled_target = []
    pooled_predictions = {name: [] for name in ONE_STEP_MODELS}
    by_team = {}
    offsets = [0]
    team_names = []
    states_all = []
    signals_all = []
    for record in records:
        states = record.states[:-1]
        signals = record.signals[:-1]
        target = record.eta
        true_delta = record.delta
        nominal = greybox.predict_delta(states, signals)
        residual = true_delta - nominal
        zero = predict_residual_icl(
            model,
            record.xi,
            residual,
            normalization,
            n_context=0,
            device=device,
        )
        adaptive = predict_residual_icl(
            model,
            record.xi,
            residual,
            normalization,
            n_context=args.n_context,
            device=device,
        )
        predictions = {
            "persistence": states,
            "raw_ridge": states + ridge.predict_delta(states, signals),
            "positive_greybox": states + nominal,
            "hybrid_zero_context": states + nominal + zero,
            "hybrid_adaptive_icl": states + nominal + adaptive,
        }
        by_team[record.team] = {
            name: metrics(target, prediction, delta_scale)
            for name, prediction in predictions.items()
        }
        pooled_target.append(target)
        states_all.append(states)
        signals_all.append(signals)
        team_names.append(record.team)
        offsets.append(offsets[-1] + len(target))
        for name, prediction in predictions.items():
            pooled_predictions[name].append(prediction)
    target = np.concatenate(pooled_target)
    predictions = {name: np.concatenate(values) for name, values in pooled_predictions.items()}
    paired = {
        "target": target,
        "states": np.concatenate(states_all),
        "signals": np.concatenate(signals_all),
        "task_offsets": np.asarray(offsets, dtype=int),
        "task_names": np.asarray(team_names),
        "delta_scale": delta_scale,
    }
    for name, prediction in predictions.items():
        paired[f"normalized_error__{name}"] = (prediction - target) / delta_scale
        paired[f"physical_error__{name}"] = physical_outputs(prediction) - physical_outputs(target)
    return {
        "pooled": {
            name: metrics(target, prediction, delta_scale)
            for name, prediction in predictions.items()
        },
        "by_team": by_team,
    }, paired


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
    parser.add_argument("--late-dry-weight-threshold", type=float, default=5.0)
    parser.add_argument(
        "--out", default="results/biological_validation/koidra_stage_transition"
    )
    args = parser.parse_args()
    seed_everything(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.late_dry_weight_threshold <= 0:
        raise ValueError("late-dry-weight-threshold must be positive")
    dataset, prelate, late, stage_metadata = _stage_records(
        args.root, args.late_dry_weight_threshold
    )
    train_states, train_signals, train_delta, train_xi = _collect(prelate, 0.0, 0.6)
    _, _, val_delta, val_xi = _collect(prelate, 0.6, 0.8)
    delta_scale = np.maximum(train_delta.std(axis=0), 1e-9)
    greybox = PositiveGreybox().fit(train_states, train_signals, train_delta)
    ridge = TunedRawRidge().fit(train_xi, train_delta, val_xi, val_delta, delta_scale)
    Xi, Y, identities = make_residual_tasks(prelate, greybox, args.n_pairs, args.stride)
    model, normalization, history = train_residual_icl(
        Xi,
        Y,
        steps=args.steps,
        n_context=args.n_context,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    early_mid_test = []
    for record in prelate:
        _, start = split_bounds(len(record.delta))
        early_mid_test.append(
            GreyboxTransitions(
                "2022.1_prelate_holdout",
                record.team,
                record.timestamps[start:],
                record.states[start:],
                record.signals[start:],
            )
        )
    early_result, early_paired = _evaluate_scope(
        early_mid_test, greybox, ridge, model, normalization, delta_scale, args, device
    )
    late_result, late_paired = _evaluate_scope(
        late, greybox, ridge, model, normalization, delta_scale, args, device
    )
    output = {
        "metadata": {
            "dataset": "Koidra.AGC2022.1 real Lugano lettuce",
            "data_sha256": dataset.fingerprint(),
            "stage_definition": "late starts at the first destructive dry-weight measurement meeting a fixed g/head threshold",
            "late_dry_weight_threshold_g_per_head": args.late_dry_weight_threshold,
            "biomass_use": "stage boundary and metadata only; never interpolated or scored as a 15-minute target",
            "causal_limit": "stage, calendar time, weather, and operations co-evolve; evidence is stage-associated, not biology-isolated",
            "split": "model weights use first 60% of pre-late records; ridge alpha uses next 20%; early/mid comparison uses final 20%; late stage is fully held out from weights",
            "context_policy": "causal previous transitions within each evaluation slice; context resets at late-stage boundary",
            "signal_names": list(SIGNAL_NAMES),
            "n_context": args.n_context,
            "train_steps": args.steps,
            "seed": args.seed,
            "device": device,
            "ridge_alpha": float(ridge.alpha),
            "n_training_tasks": int(len(Xi)),
            "training_window_identities": identities,
            "stage_measurements": stage_metadata,
        },
        "training_history": history,
        "early_mid_holdout": early_result,
        "late_stage_ood": late_result,
        "greybox_coefficients": greybox.coefficients(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(output, indent=2))
    rows = []
    for scope in ("early_mid_holdout", "late_stage_ood"):
        for name, values in output[scope]["pooled"].items():
            row = {
                "scope": scope,
                "model": name,
                "n": values["n"],
                "normalized_rmse": values["normalized_rmse"],
            }
            for channel in CHANNELS:
                for metric_name, value in values[channel].items():
                    row[f"{channel}_{metric_name}"] = value
            rows.append(row)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "paired_errors_early_mid.npz", **early_paired)
    np.savez_compressed(out / "paired_errors_late.npz", **late_paired)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": model.cfg.__dict__,
            "normalization": normalization,
        },
        out / "residual_icl.pt",
    )
    for scope in ("early_mid_holdout", "late_stage_ood"):
        values = output[scope]["pooled"]
        zero = values["hybrid_zero_context"]["normalized_rmse"]
        adaptive = values["hybrid_adaptive_icl"]["normalized_rmse"]
        print(
            f"{scope}: zero={zero:.4f}, adaptive={adaptive:.4f}, "
            f"gain={100.0 * (zero - adaptive) / zero:.2f}%"
        )


if __name__ == "__main__":
    main()
