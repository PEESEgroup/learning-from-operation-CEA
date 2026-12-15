"""Validate analytic Van Henten dynamics against Koidra AGC2022.1 telemetry.

The experiment is deliberately diagnostic rather than calibrated:

* one-step teacher forcing tests the local transition equation;
* 24-hour open loop tests accumulated model drift;
* persistence is the minimum useful baseline;
* fixed/evolving crop multipliers and both transpiration formulations are tested.

Only climate outputs CO2 [ppm], temperature [degC], and RH [%] are scored.
Koidra biomass is used as a model input but not as a target because it is
interpolated between weekly destructive measurements.  Recorded controls are
the documented ``koidra_proxy_v1`` mappings, not metered actuator flows.
"""

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from modeling.crop_evolution import BiologicalRegime
from modeling.koidra_lettuce import KoidraLettuceDataset
from modeling.van_henten import VanHentenModel


CHANNELS = ("CO2_ppm", "T_C", "RH_pct")
VARIANTS = {
    "van_henten_fixed": ("van_henten", False),
    "van_henten_evolving": ("van_henten", True),
    "stanghellini_fixed": ("stanghellini", False),
    "stanghellini_evolving": ("stanghellini", True),
}


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    error = prediction - target
    output = {"n": int(len(target))}
    for index, channel in enumerate(CHANNELS):
        residual = error[:, index]
        truth = target[:, index]
        sse = float(np.sum(residual**2))
        sst = float(np.sum((truth - np.mean(truth)) ** 2))
        output[channel] = {
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
            "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
        }
    return output


def crop_multiplier(regime: BiologicalRegime, progress: float, evolving: bool):
    if not evolving:
        return None
    return regime.multipliers(float(progress) * regime.cycle_days * 86400.0)


def score_team(transitions, variant: str, horizon: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    transpiration, evolving = VARIANTS[variant]
    model = VanHentenModel(transpiration=transpiration)
    regime = BiologicalRegime()

    target_one, prediction_one, persistence_one = [], [], []
    for index in range(len(transitions.xi)):
        prediction = model.step(
            transitions.states[index],
            transitions.actions[index],
            transitions.disturbances[index],
            dt=900.0,
            crop_mult=crop_multiplier(regime, transitions.progress[index], evolving),
        )
        target_one.append(model.output(transitions.states[index + 1])[1:])
        prediction_one.append(model.output(prediction)[1:])
        persistence_one.append(model.output(transitions.states[index])[1:])

    target_open, prediction_open, persistence_open = [], [], []
    target_endpoint, prediction_endpoint, persistence_endpoint = [], [], []
    for start in range(0, len(transitions.xi) - horizon + 1, horizon):
        state = transitions.states[start].copy()
        initial_output = model.output(state)[1:]
        for offset in range(horizon):
            index = start + offset
            state = model.step(
                state,
                transitions.actions[index],
                transitions.disturbances[index],
                dt=900.0,
                crop_mult=crop_multiplier(
                    regime, transitions.progress[index], evolving
                ),
            )
            target = model.output(transitions.states[index + 1])[1:]
            predicted = model.output(state)[1:]
            target_open.append(target)
            prediction_open.append(predicted)
            persistence_open.append(initial_output)
            if offset == horizon - 1:
                target_endpoint.append(target)
                prediction_endpoint.append(predicted)
                persistence_endpoint.append(initial_output)

    target_one = np.asarray(target_one)
    prediction_one = np.asarray(prediction_one)
    persistence_one = np.asarray(persistence_one)
    actions = transitions.actions[: len(transitions.xi)]
    low_actuation = (
        (actions[:, 0] <= 0.01)
        & (actions[:, 1] <= 1.5)
        & (actions[:, 2] <= 10.0)
    )
    return {
        "one_step": (target_one, prediction_one),
        "one_step_persistence": (
            target_one,
            persistence_one,
        ),
        "one_step_low_actuation": (
            target_one[low_actuation],
            prediction_one[low_actuation],
        ),
        "one_step_low_actuation_persistence": (
            target_one[low_actuation],
            persistence_one[low_actuation],
        ),
        "open_loop_24h": (np.asarray(target_open), np.asarray(prediction_open)),
        "open_loop_24h_persistence": (
            np.asarray(target_open),
            np.asarray(persistence_open),
        ),
        "open_loop_24h_endpoint": (
            np.asarray(target_endpoint),
            np.asarray(prediction_endpoint),
        ),
        "open_loop_24h_endpoint_persistence": (
            np.asarray(target_endpoint),
            np.asarray(persistence_endpoint),
        ),
    }


def flatten_rows(summary: dict) -> list[dict]:
    rows = []
    for scope, teams in summary.items():
        for team, variants in teams.items():
            for variant, item in variants.items():
                row = {"scope": scope, "team": team, "variant": variant, "n": item["n"]}
                for channel in CHANNELS:
                    for metric_name, value in item[channel].items():
                        row[f"{channel}_{metric_name}"] = value
                rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_pooled(summary: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from plotting.style import set_style

    set_style()
    scopes = ("one_step", "open_loop_24h")
    variants = ("persistence", *VARIANTS)
    fig, axes = plt.subplots(len(scopes), len(CHANNELS), figsize=(13, 6.4))
    for row, scope in enumerate(scopes):
        for column, channel in enumerate(CHANNELS):
            ax = axes[row, column]
            values = [summary[scope]["pooled"][variant][channel]["rmse"] for variant in variants]
            ax.bar(range(len(variants)), values, color=["#888888", "#4472C4", "#5B9BD5", "#70AD47", "#A5A5A5"])
            ax.set_title(f"{scope}: {channel}")
            ax.set_xticks(range(len(variants)))
            ax.set_xticklabels(variants, rotation=28, ha="right", fontsize=8)
            ax.set_ylabel("RMSE")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out", default="results/physical_validation/koidra_2022_1")
    parser.add_argument("--horizon-steps", type=int, default=96)
    args = parser.parse_args()
    if args.horizon_steps <= 0:
        raise ValueError("horizon-steps must be positive")

    dataset = KoidraLettuceDataset(root=args.data_root, dt=900.0)
    raw: dict[str, dict[str, dict[str, list[np.ndarray]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for team in dataset.teams():
        transitions = dataset.transitions(team, dt=900.0)
        for variant in VARIANTS:
            scored = score_team(transitions, variant, args.horizon_steps)
            for raw_scope, (target, prediction) in scored.items():
                is_persistence = raw_scope.endswith("_persistence")
                scope = raw_scope.removesuffix("_persistence")
                label = "persistence" if is_persistence else variant
                # Persistence is identical across physical variants; retain one.
                if is_persistence and raw[scope][team][label]:
                    continue
                raw[scope][team][label] = [target, prediction]

    summary: dict = defaultdict(dict)
    for scope, teams in raw.items():
        summary[scope] = {}
        for team, variants in teams.items():
            summary[scope][team] = {
                variant: metrics(values[0], values[1])
                for variant, values in variants.items()
            }
        summary[scope]["pooled"] = {}
        for variant in ("persistence", *VARIANTS):
            targets = [teams[team][variant][0] for team in dataset.teams()]
            predictions = [teams[team][variant][1] for team in dataset.teams()]
            summary[scope]["pooled"][variant] = metrics(
                np.concatenate(targets), np.concatenate(predictions)
            )

    result = {
        "protocol": {
            "dataset": "Koidra.AGC2022.1",
            "teams": list(dataset.teams()),
            "dt_seconds": 900,
            "open_loop_horizon_steps": args.horizon_steps,
            "open_loop_horizon_hours": args.horizon_steps * 900 / 3600,
            "action_mapping": "koidra_proxy_v1",
            "biomass_target_scored": False,
            "data_sha256": dataset.transition_fingerprint(),
        },
        "metrics": summary,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    write_csv(flatten_rows(summary), out / "metrics.csv")
    plot_pooled(summary, out / "comparison.png")
    print(json.dumps(result["metrics"]["one_step"]["pooled"], indent=2))
    print(json.dumps(result["metrics"]["open_loop_24h"]["pooled"], indent=2))


if __name__ == "__main__":
    main()
