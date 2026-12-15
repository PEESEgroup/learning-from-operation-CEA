"""Aggregate repeated within-season Koidra hybrid-validation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = (
    "persistence",
    "raw_ridge",
    "positive_greybox",
    "hybrid_zero_context",
    "hybrid_adaptive_icl",
)
CHANNELS = ("CO2_ppm", "T_C", "RH_pct")


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "values": values.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pattern",
        default="results/physical_validation/koidra_within_season_hybrid_seed{seed}/metrics.json",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument(
        "--out",
        default="results/physical_validation/koidra_within_season_hybrid_multiseed.json",
    )
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",")]
    runs = {
        seed: json.loads(Path(args.pattern.format(seed=seed)).read_text()) for seed in seeds
    }
    output = {"seeds": seeds, "seasons": {}}
    for season in ("2022.1", "2022.2"):
        season_result = {"one_step": {}, "paired_adaptive_gain_percent": {}}
        for model in MODELS:
            entries = [runs[seed][season]["one_step"]["pooled"][model] for seed in seeds]
            season_result["one_step"][model] = {
                "normalized_rmse": summarize([entry["normalized_rmse"] for entry in entries]),
                **{
                    channel: summarize([entry[channel]["rmse"] for entry in entries])
                    for channel in CHANNELS
                },
            }
        zero = [
            runs[seed][season]["one_step"]["pooled"]["hybrid_zero_context"]
            for seed in seeds
        ]
        adaptive = [
            runs[seed][season]["one_step"]["pooled"]["hybrid_adaptive_icl"]
            for seed in seeds
        ]
        for metric in ("normalized_rmse", *CHANNELS):
            z = np.array(
                [entry[metric] if metric == "normalized_rmse" else entry[metric]["rmse"] for entry in zero]
            )
            a = np.array(
                [
                    entry[metric] if metric == "normalized_rmse" else entry[metric]["rmse"]
                    for entry in adaptive
                ]
            )
            season_result["paired_adaptive_gain_percent"][metric] = summarize(100.0 * (z - a) / z)
        team_wins = []
        for seed in seeds:
            teams = runs[seed][season]["one_step"]["by_team"]
            team_wins.append(
                {
                    team: bool(
                        item["hybrid_adaptive_icl"]["normalized_rmse"]
                        < item["hybrid_zero_context"]["normalized_rmse"]
                    )
                    for team, item in teams.items()
                }
            )
        season_result["adaptive_beats_zero_by_team"] = team_wins
        deterministic = runs[seeds[0]][season]["open_loop_24h"]
        season_result["open_loop_24h"] = deterministic
        output["seasons"][season] = season_result
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2))
    print(path)


if __name__ == "__main__":
    main()
