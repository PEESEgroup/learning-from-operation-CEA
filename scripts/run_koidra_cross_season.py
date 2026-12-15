"""Train on Koidra 2022.1 climate and test the complete 2022.2 season.

The releases have no common complete action/biomass schema, so this experiment
uses only the reliable shared transition:

    [C, T, H, I, C_out, T_out, H_out]_t -> [C, T, H]_(t+1)

It evaluates whether in-context conditioning transfers across seasons, not
whether the resulting model is action-conditioned enough for MPC.
"""

import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from algorithm.data_generation import compute_normalization
from algorithm.incontext_transformer import ICTConfig, InContextTransformer
from algorithm.train_icl import _batch
from common.params import VanHentenParams
from common.seeding import seed_everything
from modeling.koidra_climate import KoidraClimateDataset
from modeling.van_henten import saturation_vapour_conc


MODELS = ("persistence", "ridge", "zero_context", "adaptive_icl")
CHANNELS = ("CO2_ppm", "T_C", "RH_pct")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_tasks(dataset, n_pairs: int, stride: int):
    tasks = []
    identities = []
    for team in dataset.teams():
        transition = dataset.transitions(team)
        for start in range(0, len(transition.xi) - n_pairs + 1, stride):
            tasks.append((transition.xi[start : start + n_pairs], transition.eta[start : start + n_pairs]))
            identities.append({"team": team, "start": start})
    return (
        np.stack([item[0] for item in tasks]),
        np.stack([item[1] for item in tasks]),
        identities,
    )


def train_model(
    Xi,
    Eta,
    *,
    steps: int,
    n_context: int,
    batch_size: int,
    device: str,
    seed: int,
):
    targets = Eta - Xi[:, :, :3]
    x_center, x_scale, y_center, y_scale = compute_normalization(Xi, targets)
    config = ICTConfig(
        dim_x=7,
        dim_y=3,
        d_model=128,
        n_layers=6,
        n_heads=4,
        d_ff=512,
        dropout=0.0,
        max_pairs=n_context,
    )
    model = InContextTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_function = nn.MSELoss()
    rng = np.random.default_rng(seed)
    history = []
    model.train()
    for step in range(steps):
        xs, ys, xq, yq = _batch(
            Xi,
            targets,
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
        prefix_loss = loss_function(prefix_prediction, ys) if xs.shape[1] else query_loss.new_zeros(())
        loss = query_loss + prefix_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % max(1, steps // 20) == 0:
            value = float(loss.detach())
            history.append([step, value])
            print(f"step {step:5d} train-MSE {value:.4f}")

    normalized_x = (Xi.reshape(-1, 7) - x_center) / x_scale
    normalized_y = (targets.reshape(-1, 3) - y_center) / y_scale
    ridge = Ridge(alpha=1.0).fit(normalized_x, normalized_y)
    model.eval()
    return model, ridge, (x_center, x_scale, y_center, y_scale), history


def predict_transformer(
    model,
    xi,
    targets,
    normalization,
    *,
    n_context: int,
    device: str,
    batch_size: int = 128,
):
    x_center, x_scale, y_center, y_scale = normalization
    normalized_x = (xi - x_center) / x_scale
    normalized_y = (targets - y_center) / y_scale
    predictions = []
    with torch.no_grad():
        start = 0
        while start < len(xi):
            context_length = min(n_context, start)
            if context_length < n_context:
                end = start + 1
            else:
                end = min(start + batch_size, len(xi))
            queries = np.arange(start, end)
            if context_length:
                xs = np.stack([normalized_x[q - context_length : q] for q in queries])
                ys = np.stack([normalized_y[q - context_length : q] for q in queries])
            else:
                xs = np.empty((len(queries), 0, xi.shape[1]))
                ys = np.empty((len(queries), 0, targets.shape[1]))
            xq = normalized_x[queries]
            output, _ = model(
                torch.tensor(xs, dtype=torch.float32, device=device),
                torch.tensor(ys, dtype=torch.float32, device=device),
                torch.tensor(xq, dtype=torch.float32, device=device),
            )
            delta = output.cpu().numpy() * y_scale + y_center
            predictions.append(xi[queries, :3] + delta)
            start = end
    return np.concatenate(predictions)


def physical_outputs(states: np.ndarray) -> np.ndarray:
    carbon, temperature, humidity = states.T
    ppm = carbon * 8.314 * (temperature + 273.15) / (0.04401 * 101325.0) * 1e6
    rh = 100.0 * humidity / saturation_vapour_conc(temperature, VanHentenParams())
    return np.column_stack([ppm, temperature, rh])


def metrics(target_state, prediction_state, y_scale, start: int = 0) -> dict:
    target_state = target_state[start:]
    prediction_state = prediction_state[start:]
    normalized = (prediction_state - target_state) / y_scale
    target = physical_outputs(target_state)
    prediction = physical_outputs(prediction_state)
    residual = prediction - target
    output = {
        "n": int(len(target)),
        "normalized_rmse": float(np.sqrt(np.mean(normalized**2))),
    }
    for index, channel in enumerate(CHANNELS):
        values = residual[:, index]
        output[channel] = {
            "rmse": float(np.sqrt(np.mean(values**2))),
            "mae": float(np.mean(np.abs(values))),
            "bias": float(np.mean(values)),
        }
    return output


def flatten(summary: dict) -> list[dict]:
    rows = []
    for scope, teams in summary.items():
        for team, models in teams.items():
            for model_name, item in models.items():
                row = {
                    "scope": scope,
                    "team": team,
                    "model": model_name,
                    "n": item["n"],
                    "normalized_rmse": item["normalized_rmse"],
                }
                for channel in CHANNELS:
                    for metric_name, value in item[channel].items():
                        row[f"{channel}_{metric_name}"] = value
                rows.append(row)
    return rows


def plot_summary(summary: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from plotting.style import set_style

    set_style()
    pooled = summary["all_steps"]["pooled"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    values = [pooled[name]["normalized_rmse"] for name in MODELS]
    axes[0].bar(range(4), values, color=["#888888", "#A5A5A5", "#70AD47", "#4472C4"])
    axes[0].set_title("Normalized C/T/H RMSE")
    for axis, channel in zip(axes[1:], CHANNELS):
        values = [pooled[name][channel]["rmse"] for name in MODELS]
        axis.bar(range(4), values, color=["#888888", "#A5A5A5", "#70AD47", "#4472C4"])
        axis.set_title(f"{channel} RMSE")
    for axis in axes:
        axis.set_xticks(range(4))
        axis.set_xticklabels(MODELS, rotation=28, ha="right", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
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
    parser.add_argument("--out", default="results/icl/koidra_cross_season")
    args = parser.parse_args()
    if min(args.steps, args.n_context, args.n_pairs, args.stride, args.batch_size) <= 0:
        raise ValueError("training counts, context, pairs, stride, and batch must be positive")

    seed_everything(args.seed)
    device = choose_device(args.device)
    train_dataset = KoidraClimateDataset("2022.1", root=args.v1_root)
    test_dataset = KoidraClimateDataset("2022.2", root=args.v2_root)
    Xi, Eta, task_identities = make_tasks(train_dataset, args.n_pairs, args.stride)
    model, ridge, normalization, history = train_model(
        Xi,
        Eta,
        steps=args.steps,
        n_context=args.n_context,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    x_center, x_scale, y_center, y_scale = normalization

    predictions_by_team = {}
    for team in test_dataset.teams():
        transition = test_dataset.transitions(team)
        xi, target = transition.xi, transition.eta
        delta = target - xi[:, :3]
        normalized_x = (xi - x_center) / x_scale
        ridge_delta = ridge.predict(normalized_x) * y_scale + y_center
        predictions_by_team[team] = {
            "target": target,
            "persistence": xi[:, :3],
            "ridge": xi[:, :3] + ridge_delta,
            "zero_context": predict_transformer(
                model,
                xi,
                delta,
                normalization,
                n_context=0,
                device=device,
            ),
            "adaptive_icl": predict_transformer(
                model,
                xi,
                delta,
                normalization,
                n_context=args.n_context,
                device=device,
            ),
        }

    summary = {}
    for scope, start in (("all_steps", 0), ("post_context_warmup", args.n_context)):
        summary[scope] = {}
        for team, values in predictions_by_team.items():
            summary[scope][team] = {
                model_name: metrics(values["target"], values[model_name], y_scale, start)
                for model_name in MODELS
            }
        summary[scope]["pooled"] = {}
        for model_name in MODELS:
            targets = np.concatenate(
                [values["target"][start:] for values in predictions_by_team.values()]
            )
            predictions = np.concatenate(
                [values[model_name][start:] for values in predictions_by_team.values()]
            )
            summary[scope]["pooled"][model_name] = metrics(targets, predictions, y_scale)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "train_season": "2022.1",
        "test_season": "2022.2",
        "state": ["C_kg_m3", "T_C", "H_kg_m3"],
        "regressor": ["C", "T", "H", "I", "C_out", "T_out", "H_out"],
        "actions_included": False,
        "dt_seconds": 900,
        "train_teams": list(train_dataset.teams()),
        "test_teams": list(test_dataset.teams()),
        "n_train_tasks": len(Xi),
        "n_pairs": args.n_pairs,
        "stride": args.stride,
        "n_context": args.n_context,
        "train_steps": args.steps,
        "device": device,
        "train_data_sha256": train_dataset.fingerprint(),
        "test_data_sha256": test_dataset.fingerprint(),
        "task_identities": task_identities,
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": model.cfg.__dict__,
            "x_center": x_center,
            "x_scale": x_scale,
            "y_center": y_center,
            "y_scale": y_scale,
            "ridge_coef": ridge.coef_,
            "ridge_intercept": ridge.intercept_,
            "history": history,
            "metadata": metadata,
        },
        out / "climate_surrogate.pt",
    )
    checkpoint_sha = hashlib.sha256((out / "climate_surrogate.pt").read_bytes()).hexdigest()
    result = {"metadata": metadata, "checkpoint_sha256": checkpoint_sha, "metrics": summary}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    rows = flatten(summary)
    with (out / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_summary(summary, out / "comparison.png")
    print(json.dumps(summary["all_steps"]["pooled"], indent=2))


if __name__ == "__main__":
    main()
