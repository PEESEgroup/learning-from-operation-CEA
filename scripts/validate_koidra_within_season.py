"""Within-season validation of a Koidra-aligned grey-box + residual ICL model.

For each Koidra lettuce season, every compartment is split chronologically:
60% train, 20% validation, 20% test.  No transition crosses a split boundary.
The nominal model uses interpretable heat/mass-transfer features and positive
coefficients.  A compact transformer learns only its remaining state increment
residual and adapts from measured test-period context without weight updates.

Reported tests:
* one-step teacher-forced C/T/H prediction for all baselines and ICL variants;
* 24-hour open-loop prediction for persistence, raw ridge, and the grey-box.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from algorithm.data_generation import compute_normalization
from algorithm.incontext_transformer import ICTConfig, InContextTransformer
from algorithm.train_icl import _batch
from common.params import VanHentenParams
from common.seeding import seed_everything
from modeling.koidra_greybox import KoidraGreyboxDataset, SIGNAL_NAMES
from modeling.van_henten import saturation_vapour_conc


CHANNELS = ("CO2_ppm", "T_C", "RH_pct")
ONE_STEP_MODELS = (
    "persistence",
    "raw_ridge",
    "positive_greybox",
    "hybrid_zero_context",
    "hybrid_adaptive_icl",
)
ROLLOUT_MODELS = ("persistence", "raw_ridge", "positive_greybox")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_bounds(n: int) -> tuple[int, int]:
    if n < 20:
        raise ValueError("Koidra trajectory is too short for a 60/20/20 split")
    return int(0.6 * n), int(0.8 * n)


def physical_outputs(states: np.ndarray) -> np.ndarray:
    carbon, temperature, humidity = np.asarray(states, dtype=float).T
    ppm = carbon * 8.314 * (temperature + 273.15) / (0.04401 * 101325.0) * 1e6
    rh = 100.0 * humidity / saturation_vapour_conc(temperature, VanHentenParams())
    return np.column_stack([ppm, temperature, rh])


def metrics(target_state, prediction_state, delta_scale) -> dict:
    target_state = np.asarray(target_state, dtype=float)
    prediction_state = np.asarray(prediction_state, dtype=float)
    normalized = (prediction_state - target_state) / delta_scale
    residual = physical_outputs(prediction_state) - physical_outputs(target_state)
    result = {
        "n": int(len(target_state)),
        "normalized_rmse": float(np.sqrt(np.mean(normalized**2))),
    }
    for index, channel in enumerate(CHANNELS):
        values = residual[:, index]
        result[channel] = {
            "rmse": float(np.sqrt(np.mean(values**2))),
            "mae": float(np.mean(np.abs(values))),
            "bias": float(np.mean(values)),
        }
    return result


def _physical_features(states: np.ndarray, signals: np.ndarray):
    """Return positive-oriented, channel-specific grey-box regressors."""

    states = np.atleast_2d(np.asarray(states, dtype=float))
    signals = np.atleast_2d(np.asarray(signals, dtype=float))
    carbon, temperature, humidity = states.T
    radiation, carbon_out, temperature_out, humidity_out = signals[:, :4].T
    vent, par, thermal, blackout, pipe_delta, co2_dose = signals[:, 4:].T

    saturation = saturation_vapour_conc(temperature, VanHentenParams())
    vpd_mass = np.maximum(saturation - humidity, 0.0)
    temp_factor = np.maximum(-5.11e-6 * temperature**2 + 2.3e-4 * temperature - 6.29e-4, 0.0)
    photo_proxy = par * temp_factor * np.maximum(carbon - 5.2e-5, 0.0)

    carbon_features = np.column_stack(
        [
            carbon_out - carbon,
            vent * (carbon_out - carbon),
            co2_dose,
            -photo_proxy,
        ]
    )
    temperature_features = np.column_stack(
        [
            temperature_out - temperature,
            vent * (temperature_out - temperature),
            radiation,
            par,
            pipe_delta,
            thermal * (temperature_out - temperature),
            blackout * radiation,
            -vpd_mass,
        ]
    )
    humidity_features = np.column_stack(
        [
            humidity_out - humidity,
            vent * (humidity_out - humidity),
            vpd_mass,
            vpd_mass * par,
        ]
    )
    names = (
        ("C_exchange", "vent_C_exchange", "CO2_dose", "negative_photosynthesis"),
        (
            "T_exchange",
            "vent_T_exchange",
            "outdoor_radiation",
            "indoor_PAR",
            "pipe_air_delta",
            "screen_T_exchange",
            "blackout_radiation",
            "negative_evaporation",
        ),
        ("H_exchange", "vent_H_exchange", "transpiration_VPD", "PAR_VPD"),
    )
    return (carbon_features, temperature_features, humidity_features), names


class PositiveGreybox:
    def __init__(self):
        self.models = []
        self.scales = []
        self.feature_names = None

    def fit(self, states, signals, delta):
        features, self.feature_names = _physical_features(states, signals)
        self.models = []
        self.scales = []
        for channel, matrix in enumerate(features):
            scale = np.maximum(np.sqrt(np.mean(matrix**2, axis=0)), 1e-12)
            model = LinearRegression(positive=True).fit(matrix / scale, delta[:, channel])
            self.models.append(model)
            self.scales.append(scale)
        return self

    def predict_delta(self, states, signals):
        features, _ = _physical_features(states, signals)
        columns = [
            model.predict(matrix / scale)
            for model, matrix, scale in zip(self.models, features, self.scales)
        ]
        return np.column_stack(columns)

    def coefficients(self):
        output = {}
        for channel, model, scale, names in zip(
            CHANNELS, self.models, self.scales, self.feature_names
        ):
            output[channel] = {
                "intercept": float(model.intercept_),
                "coefficients": {
                    name: float(value)
                    for name, value in zip(names, model.coef_ / scale)
                },
            }
        return output


class TunedRawRidge:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.alpha = None

    def fit(self, train_x, train_y, val_x, val_y, delta_scale):
        x_train = self.scaler.fit_transform(train_x)
        x_val = self.scaler.transform(val_x)
        best = None
        for alpha in (1e-4, 1e-2, 1.0, 100.0, 1e4):
            model = Ridge(alpha=alpha).fit(x_train, train_y)
            score = float(np.sqrt(np.mean(((model.predict(x_val) - val_y) / delta_scale) ** 2)))
            if best is None or score < best[0]:
                best = (score, alpha, model)
        _, self.alpha, self.model = best
        return self

    def predict_delta(self, states, signals):
        x = np.concatenate([np.atleast_2d(states), np.atleast_2d(signals)], axis=1)
        return self.model.predict(self.scaler.transform(x))


def _collect(records, first_fraction: float, last_fraction: float):
    states, signals, delta, xi = [], [], [], []
    for record in records:
        n = len(record.delta)
        first = int(first_fraction * n)
        last = int(last_fraction * n)
        states.append(record.states[first:last])
        signals.append(record.signals[first:last])
        delta.append(record.delta[first:last])
        xi.append(record.xi[first:last])
    return tuple(np.concatenate(values) for values in (states, signals, delta, xi))


def make_residual_tasks(records, greybox, n_pairs: int, stride: int):
    xs, ys, identities = [], [], []
    for record in records:
        train_end, _ = split_bounds(len(record.delta))
        xi = record.xi[:train_end]
        residual = record.delta[:train_end] - greybox.predict_delta(
            record.states[:train_end], record.signals[:train_end]
        )
        for start in range(0, train_end - n_pairs + 1, stride):
            xs.append(xi[start : start + n_pairs])
            ys.append(residual[start : start + n_pairs])
            identities.append({"team": record.team, "start": start})
    if not xs:
        raise ValueError("no within-season residual ICL training tasks")
    return np.stack(xs), np.stack(ys), identities


def train_residual_icl(
    Xi,
    Y,
    *,
    steps: int,
    n_context: int,
    batch_size: int,
    device: str,
    seed: int,
):
    x_center, x_scale, y_center, y_scale = compute_normalization(Xi, Y)
    cfg = ICTConfig(
        dim_x=Xi.shape[-1],
        dim_y=Y.shape[-1],
        d_model=128,
        n_layers=6,
        n_heads=4,
        d_ff=512,
        dropout=0.0,
        max_pairs=n_context,
    )
    model = InContextTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_function = nn.MSELoss()
    rng = np.random.default_rng(seed)
    history = []
    model.train()
    for step in range(steps):
        xs, ys, xq, yq = _batch(
            Xi,
            Y,
            x_center,
            x_scale,
            y_center,
            y_scale,
            n_context,
            batch_size,
            rng,
            device,
        )
        prediction, prefix_prediction = model(xs, ys, xq)
        query_loss = loss_function(prediction, yq)
        prefix_loss = (
            loss_function(prefix_prediction, ys) if xs.shape[1] else query_loss.new_zeros(())
        )
        loss = query_loss + prefix_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % max(1, steps // 20) == 0:
            value = float(loss.detach())
            history.append([step, value])
            print(f"seed={seed} step={step:5d} residual-ICL MSE={value:.5f}")
    model.eval()
    return model, (x_center, x_scale, y_center, y_scale), history


def predict_residual_icl(model, xi, residual, normalization, *, n_context, device, batch_size=128):
    x_center, x_scale, y_center, y_scale = normalization
    nx = (xi - x_center) / x_scale
    ny = (residual - y_center) / y_scale
    predictions = []
    with torch.no_grad():
        start = 0
        while start < len(xi):
            used = min(n_context, start)
            end = start + 1 if used < n_context else min(start + batch_size, len(xi))
            queries = np.arange(start, end)
            if used:
                xs = np.stack([nx[q - used : q] for q in queries])
                ys = np.stack([ny[q - used : q] for q in queries])
            else:
                xs = np.empty((len(queries), 0, xi.shape[1]))
                ys = np.empty((len(queries), 0, residual.shape[1]))
            output, _ = model(
                torch.tensor(xs, dtype=torch.float32, device=device),
                torch.tensor(ys, dtype=torch.float32, device=device),
                torch.tensor(nx[queries], dtype=torch.float32, device=device),
            )
            predictions.append(output.cpu().numpy() * y_scale + y_center)
            start = end
    return np.concatenate(predictions)


def _guard_state(state):
    state = np.asarray(state, dtype=float).copy()
    state[0] = max(state[0], 0.0)
    state[1] = np.clip(state[1], -20.0, 60.0)
    state[2] = np.clip(
        state[2],
        0.0,
        1.5 * saturation_vapour_conc(state[1], VanHentenParams()),
    )
    return state


def open_loop_24h(records, ridge, greybox, test_fraction=0.8, horizon=96):
    targets_all = []
    predictions_all = {name: [] for name in ROLLOUT_MODELS}
    endpoint_targets = []
    endpoint_predictions = {name: [] for name in ROLLOUT_MODELS}
    windows = []
    for record in records:
        n = len(record.delta)
        start_test = int(test_fraction * n)
        for start in range(start_test, n - horizon + 1, horizon):
            target = record.states[start + 1 : start + horizon + 1]
            initial = record.states[start].copy()
            predicted = {
                "persistence": np.tile(initial, (horizon, 1)),
                "raw_ridge": [],
                "positive_greybox": [],
            }
            ridge_state = initial.copy()
            greybox_state = initial.copy()
            for offset in range(horizon):
                signal = record.signals[start + offset]
                ridge_state = _guard_state(
                    ridge_state + ridge.predict_delta(ridge_state, signal)[0]
                )
                greybox_state = _guard_state(
                    greybox_state + greybox.predict_delta(greybox_state, signal)[0]
                )
                predicted["raw_ridge"].append(ridge_state.copy())
                predicted["positive_greybox"].append(greybox_state.copy())
            predicted["raw_ridge"] = np.asarray(predicted["raw_ridge"])
            predicted["positive_greybox"] = np.asarray(predicted["positive_greybox"])
            targets_all.append(target)
            endpoint_targets.append(target[-1])
            for name in ROLLOUT_MODELS:
                predictions_all[name].append(predicted[name])
                endpoint_predictions[name].append(predicted[name][-1])
            windows.append({"team": record.team, "start": int(start), "horizon": horizon})
    return (
        np.concatenate(targets_all),
        {name: np.concatenate(values) for name, values in predictions_all.items()},
        np.stack(endpoint_targets),
        {name: np.stack(values) for name, values in endpoint_predictions.items()},
        windows,
    )


def run_season(args, season: str, root, device: str):
    dataset = KoidraGreyboxDataset(season, root=root)
    records = [dataset.transitions(team) for team in dataset.teams()]
    train_states, train_signals, train_delta, train_xi = _collect(records, 0.0, 0.6)
    val_states, val_signals, val_delta, val_xi = _collect(records, 0.6, 0.8)
    delta_scale = np.maximum(train_delta.std(axis=0), 1e-9)

    greybox = PositiveGreybox().fit(train_states, train_signals, train_delta)
    ridge = TunedRawRidge().fit(train_xi, train_delta, val_xi, val_delta, delta_scale)
    Xi, residual_tasks, task_identities = make_residual_tasks(
        records, greybox, args.n_pairs, args.stride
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

    pooled_target = []
    pooled_predictions = {name: [] for name in ONE_STEP_MODELS}
    per_team = {}
    for record in records:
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
            model,
            xi,
            residual,
            normalization,
            n_context=0,
            device=device,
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
        per_team[record.team] = {
            name: metrics(target, prediction, delta_scale)
            for name, prediction in predictions.items()
        }
        pooled_target.append(target)
        for name, prediction in predictions.items():
            pooled_predictions[name].append(prediction)

    pooled_target = np.concatenate(pooled_target)
    pooled_predictions = {
        name: np.concatenate(values) for name, values in pooled_predictions.items()
    }
    one_step = {
        "pooled": {
            name: metrics(pooled_target, prediction, delta_scale)
            for name, prediction in pooled_predictions.items()
        },
        "by_team": per_team,
    }

    rollout_target, rollout_predictions, endpoint_target, endpoint_predictions, windows = (
        open_loop_24h(records, ridge, greybox)
    )
    open_loop = {
        "all_intermediate_steps": {
            name: metrics(rollout_target, prediction, delta_scale)
            for name, prediction in rollout_predictions.items()
        },
        "exact_24h_endpoints": {
            name: metrics(endpoint_target, prediction, delta_scale)
            for name, prediction in endpoint_predictions.items()
        },
    }
    return {
        "metadata": {
            "season": season,
            "crop": "Lugano lettuce",
            "split": "per-team chronological 60/20/20",
            "dt_seconds": 900,
            "signal_names": list(SIGNAL_NAMES),
            "teams": list(dataset.teams()),
            "data_sha256": dataset.fingerprint(),
            "ridge_alpha_selected_on_validation": float(ridge.alpha),
            "n_residual_tasks": int(len(Xi)),
            "task_identities": task_identities,
            "n_context": args.n_context,
            "train_steps": args.steps,
            "seed": args.seed,
            "device": device,
            "rollout_windows": windows,
        },
        "greybox_coefficients": greybox.coefficients(),
        "training_history": history,
        "one_step": one_step,
        "open_loop_24h": open_loop,
        "checkpoint": {
            "state_dict": model.state_dict(),
            "cfg": model.cfg.__dict__,
            "normalization": normalization,
        },
    }


def flatten(results):
    rows = []
    for season, result in results.items():
        scopes = {
            "one_step": result["one_step"]["pooled"],
            "open_loop_24h_all": result["open_loop_24h"]["all_intermediate_steps"],
            "open_loop_24h_endpoint": result["open_loop_24h"]["exact_24h_endpoints"],
        }
        for scope, models in scopes.items():
            for model, item in models.items():
                row = {
                    "season": season,
                    "scope": scope,
                    "model": model,
                    "n": item["n"],
                    "normalized_rmse": item["normalized_rmse"],
                }
                for channel in CHANNELS:
                    for metric_name, value in item[channel].items():
                        row[f"{channel}_{metric_name}"] = value
                rows.append(row)
    return rows


def plot_results(results, path: Path):
    import matplotlib.pyplot as plt

    from plotting.style import set_style

    set_style()
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for row, (season, result) in enumerate(results.items()):
        pooled = result["one_step"]["pooled"]
        for column, metric_name in enumerate(("normalized_rmse", *CHANNELS)):
            values = [
                pooled[name][metric_name]
                if metric_name == "normalized_rmse"
                else pooled[name][metric_name]["rmse"]
                for name in ONE_STEP_MODELS
            ]
            axes[row, column].bar(range(len(values)), values)
            axes[row, column].set_title(f"{season} {metric_name}")
            axes[row, column].set_xticks(range(len(values)))
            axes[row, column].set_xticklabels(ONE_STEP_MODELS, rotation=30, ha="right", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--n-context", type=int, default=128)
    parser.add_argument("--n-pairs", type=int, default=200)
    parser.add_argument("--stride", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--v1-root", default=None)
    parser.add_argument("--v2-root", default=None)
    parser.add_argument("--out", default="results/physical_validation/koidra_within_season_hybrid")
    args = parser.parse_args()
    if args.n_pairs <= args.n_context:
        raise ValueError("n-pairs must exceed n-context")
    if min(args.steps, args.n_context, args.stride, args.batch_size) <= 0:
        raise ValueError("training arguments must be positive")

    seed_everything(args.seed)
    device = choose_device(args.device)
    print(f"device={device}")
    results = {
        "2022.1": run_season(args, "2022.1", args.v1_root, device),
        "2022.2": run_season(args, "2022.2", args.v2_root, device),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    serializable = {
        season: {key: value for key, value in result.items() if key != "checkpoint"}
        for season, result in results.items()
    }
    (out / "metrics.json").write_text(json.dumps(serializable, indent=2))
    rows = flatten(serializable)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for season, result in results.items():
        torch.save(result["checkpoint"], out / f"residual_icl_{season.replace('.', '_')}.pt")
    plot_results(serializable, out / "comparison.png")
    for season in serializable:
        print(f"\n{season} one-step pooled")
        print(json.dumps(serializable[season]["one_step"]["pooled"], indent=2))
        print(f"{season} exact 24h endpoints")
        print(json.dumps(serializable[season]["open_loop_24h"]["exact_24h_endpoints"], indent=2))


if __name__ == "__main__":
    main()
