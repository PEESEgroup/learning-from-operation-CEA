"""Heat-pump energy accounting for a saved Proposed / zero-context bundle.

This analysis reads a completed closed-loop bundle, keeps only the two matched
controllers that differ solely in whether completed transitions are supplied,
and converts their saved delivered-heat trajectories into electrified-supply
energy metrics with :mod:`modeling.energy_accounting`.  The closed-loop bundle
may be a newly executed revision arm or an earlier accepted benchmark; this
script neither changes nor infers its run status.

Three products are written:

1. ``energy_cells.csv``     -- per-regime absolute energy metrics per controller.
2. ``energy_paired.csv``    -- paired Proposed-minus-zero-context effects.
3. ``energy_summary.json``  -- design means, assumptions, and the relative
   heat/carbon price diagnostic, with every input hash recorded.

The relative-price diagnostic is the reason this script exists.  The historical
benchmark charges one delivered thermal kWh at roughly 0.054 kg of purchased
CO2; an electrified New York supply charges more, by a factor between about 1.2
and 12 depending on the tariff class and the merchant CO2 quote.  The direction
is robust across that whole range; the magnitude is not, so the summary reports
the range and treats the point estimate as one value inside it.  A single number
here would be false precision, and picking the combination that maximises it
would be favourable-case selection.

Usage
-----
    python scripts/analyze_energy_efficiency.py
    python scripts/analyze_energy_efficiency.py --cop-constant 3.0
    python scripts/analyze_energy_efficiency.py --electricity-usd-per-kwh 0.0917
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.energy_accounting import (
    CO2_SUPPLY_USD_PER_KG_RANGE,
    DEFAULT_CONFIG,
    NYUP_NONBASELOAD_KG_CO2E_PER_KWH,
    EnergyAccountingConfig,
    HeatPumpModel,
    NY_COMMERCIAL_USD_PER_KWH,
    benchmark_relative_price,
    electrified_relative_price,
    energy_metrics_from_trajectory,
    relative_price_range,
)

ROOT = Path(__file__).resolve().parents[1]

# The two matched controllers.  Everything else in the seven-controller
# benchmark is deliberately excluded: this is the context-on/off contrast only.
PROPOSED_LABEL = "icmpc_koidra_weather"
ZERO_CONTEXT_LABEL = "icmpc_no_context_koidra_weather"
PAIR_LABELS = (PROPOSED_LABEL, ZERO_CONTEXT_LABEL)
DISPLAY = {PROPOSED_LABEL: "Proposed", ZERO_CONTEXT_LABEL: "Zero context"}

DT_SECONDS = 900.0
HEAT_CHANNEL = "heating"
CO2_CHANNEL = "co2_supply"
OUTDOOR_T_CHANNEL = "outdoor_air_temperature"
DRY_MASS_CHANNEL = "dry_biomass"

# Metrics carried into the paper table, in reporting order.
REPORTED = (
    "heat_thermal_kwh_m2",
    "heat_electric_kwh_m2",
    "cop_effective",
    "peak_electric_kw_m2",
    "purchased_co2_kg_m2",
    "grid_co2e_kg_m2",
    "dry_mass_g_m2",
    "specific_electricity_wh_per_g",
    "specific_thermal_wh_per_g",
    "specific_co2_g_per_g",
    "specific_co2e_g_per_g",
    "electricity_cost_usd_m2",
    "co2_cost_usd_m2",
    "energy_and_carbon_cost_usd_m2",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _channel_index(trace: np.lib.npyio.NpzFile, key: str, name: str) -> int:
    names = [str(value) for value in trace[key]]
    if name not in names:
        raise KeyError(f"channel {name!r} missing from {key}; found {names}")
    return names.index(name)


def _load_pair_traces(
    primary_dir: Path, pair_labels: tuple[str, str] = PAIR_LABELS
) -> pd.DataFrame:
    manifest_path = primary_dir / "native_trace_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found; run the recorded-weather benchmark with "
            "--retain-native-traces before this analysis"
        )
    manifest = pd.read_csv(manifest_path)
    kept = manifest[manifest.label.isin(pair_labels)].copy()
    if kept.empty:
        raise ValueError(
            "the manifest contains neither matched controller; expected labels "
            f"{pair_labels}"
        )
    return kept


def _verify_and_read(row: pd.Series) -> dict:
    path = (ROOT / str(row.trajectory_path)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"trajectory missing: {path}")
    digest = _sha256(path)
    expected = str(row.trajectory_sha256)
    if digest != expected:
        raise ValueError(
            f"trajectory hash mismatch for {path.name}: expected {expected}, "
            f"got {digest}"
        )
    with np.load(path, allow_pickle=True) as trace:
        heat_idx = _channel_index(trace, "action_channels", HEAT_CHANNEL)
        co2_idx = _channel_index(trace, "action_channels", CO2_CHANNEL)
        t_idx = _channel_index(trace, "disturbance_channels", OUTDOOR_T_CHANNEL)
        mass_idx = _channel_index(trace, "output_channels", DRY_MASS_CHANNEL)
        heat_price = np.asarray(trace["heat_price_multiplier"], dtype=float)
        co2_price = np.asarray(trace["co2_price_multiplier"], dtype=float)
        if heat_price.size == 0 or co2_price.size == 0:
            raise ValueError(f"empty resource-price multiplier in {path.name}")
        if not np.allclose(heat_price, heat_price.flat[0], rtol=0.0, atol=1e-12):
            raise ValueError(
                f"heat price multiplier varies within {path.name}; this "
                "analysis expects one pre-registered price design per bundle"
            )
        if not np.allclose(co2_price, co2_price.flat[0], rtol=0.0, atol=1e-12):
            raise ValueError(
                f"CO2 price multiplier varies within {path.name}; this "
                "analysis expects one pre-registered price design per bundle"
            )
        return {
            "heat_flux_w_m2": np.asarray(trace["us"])[:, heat_idx].copy(),
            "co2_mg_m2_s": np.asarray(trace["us"])[:, co2_idx].copy(),
            "outdoor_t_c": np.asarray(trace["disturbances"])[:, t_idx].copy(),
            "dry_mass_g_m2": float(np.asarray(trace["ys"])[-1, mass_idx]),
            "n_steps": int(np.asarray(trace["step_index"]).size),
            "trajectory_sha256": digest,
            "closed_loop_heat_price_multiplier": float(heat_price.flat[0]),
            "closed_loop_co2_price_multiplier": float(co2_price.flat[0]),
        }


def build_config(args: argparse.Namespace) -> EnergyAccountingConfig:
    heat_pump = HeatPumpModel(
        carnot_fraction=args.carnot_fraction,
        sink_temperature_c=args.sink_temperature_c,
        constant_cop=args.cop_constant,
    )
    return replace(
        DEFAULT_CONFIG,
        heat_pump=heat_pump,
        electricity_usd_per_kwh=args.electricity_usd_per_kwh,
        co2_supply_usd_per_kg=args.co2_supply_usd_per_kg,
        co2_supply_factor_kg_per_kg=args.co2_supply_factor,
        primary_energy_factor=args.primary_energy_factor,
    )


def compute_cells(
    manifest: pd.DataFrame,
    config: EnergyAccountingConfig,
    display: dict[str, str] = DISPLAY,
) -> pd.DataFrame:
    rows = []
    for _, row in manifest.iterrows():
        trace = _verify_and_read(row)
        metrics = energy_metrics_from_trajectory(
            trace["heat_flux_w_m2"],
            trace["outdoor_t_c"],
            trace["co2_mg_m2_s"],
            trace["dry_mass_g_m2"],
            dt_seconds=DT_SECONDS,
            config=config,
        )
        rows.append(
            {
                "controller": display[str(row.label)],
                "label": str(row.label),
                "regime_idx": int(row.regime_idx),
                "n_steps": trace["n_steps"],
                "trajectory_sha256": trace["trajectory_sha256"],
                "closed_loop_heat_price_multiplier": trace[
                    "closed_loop_heat_price_multiplier"
                ],
                "closed_loop_co2_price_multiplier": trace[
                    "closed_loop_co2_price_multiplier"
                ],
                **metrics,
            }
        )
    frame = pd.DataFrame(rows).sort_values(["controller", "regime_idx"])
    return frame.reset_index(drop=True)


def pair_cells(
    cells: pd.DataFrame,
    proposed_label: str = PROPOSED_LABEL,
    zero_label: str = ZERO_CONTEXT_LABEL,
) -> pd.DataFrame:
    proposed = cells[cells.label == proposed_label].set_index("regime_idx")
    zero = cells[cells.label == zero_label].set_index("regime_idx")
    shared = sorted(set(proposed.index) & set(zero.index))
    if not shared:
        raise ValueError("no regime is present for both controllers")
    rows = []
    for regime in shared:
        row = {"regime_idx": regime}
        for metric in REPORTED:
            p = float(proposed.loc[regime, metric])
            z = float(zero.loc[regime, metric])
            row[f"proposed_{metric}"] = p
            row[f"zero_{metric}"] = z
            row[f"delta_{metric}"] = p - z
            row[f"relative_{metric}_pct"] = (
                100.0 * (p - z) / z if z != 0.0 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(
    cells: pd.DataFrame,
    paired: pd.DataFrame,
    config: EnergyAccountingConfig,
    pair_labels: tuple[str, str] = PAIR_LABELS,
    display: dict[str, str] = DISPLAY,
) -> dict:
    # Two conventions exist and they differ by about 1 %.  Report both under
    # explicit names rather than letting a table mix them: ``design means`` are
    # the mean of each per-regime value, whereas the ``ratio of means`` divides
    # the mean absolute quantity by the mean dry mass, which is the only
    # convention under which an absolute column and an intensity column in the
    # same table divide consistently.
    means = (
        cells.groupby("controller")[list(REPORTED)]
        .mean()
        .round(6)
        .to_dict(orient="index")
    )
    ratio_of_means: dict[str, dict[str, float]] = {}
    for controller, part in cells.groupby("controller"):
        mass = float(part["dry_mass_g_m2"].mean())
        ratio_of_means[controller] = {
            "specific_electricity_wh_per_g": round(
                1000.0 * float(part["heat_electric_kwh_m2"].mean()) / mass, 6
            ),
            "specific_thermal_wh_per_g": round(
                1000.0 * float(part["heat_thermal_kwh_m2"].mean()) / mass, 6
            ),
            "specific_co2e_g_per_g": round(
                1000.0 * float(part["grid_co2e_kg_m2"].mean()) / mass, 6
            ),
            "specific_co2_g_per_g": round(
                1000.0 * float(part["purchased_co2_kg_m2"].mean()) / mass, 6
            ),
        }
    delta_cols = [f"delta_{m}" for m in REPORTED]
    rel_cols = [f"relative_{m}_pct" for m in REPORTED]
    ratio_benchmark = benchmark_relative_price()
    ratio_electrified = electrified_relative_price(config)
    price_columns = [
        "closed_loop_heat_price_multiplier",
        "closed_loop_co2_price_multiplier",
    ]
    if any(column not in cells for column in price_columns):
        raise ValueError(
            "cells are missing closed-loop resource-price multipliers; "
            "recompute them from the native traces"
        )
    price_pairs = cells[price_columns].drop_duplicates().reset_index(drop=True)
    if len(price_pairs) != 1:
        raise ValueError(
            "selected trajectories do not share one closed-loop resource-price "
            f"design: {price_pairs.to_dict(orient='records')}"
        )
    heat_price_multiplier = float(
        price_pairs.loc[0, "closed_loop_heat_price_multiplier"]
    )
    co2_price_multiplier = float(
        price_pairs.loc[0, "closed_loop_co2_price_multiplier"]
    )
    # Lower is better for every resource and emission metric; count the cells in
    # which Proposed is favourable so that intensity and absolute claims cannot
    # be conflated.  They differ here, and that difference is a finding.
    lower_is_better = (
        "heat_thermal_kwh_m2",
        "heat_electric_kwh_m2",
        "purchased_co2_kg_m2",
        "grid_co2e_kg_m2",
        "specific_electricity_wh_per_g",
        "specific_thermal_wh_per_g",
        "specific_co2_g_per_g",
        "specific_co2e_g_per_g",
        "electricity_cost_usd_m2",
        "energy_and_carbon_cost_usd_m2",
    )
    n_cells = int(len(paired))
    favourable = {
        metric: f"{int(np.sum(paired[f'delta_{metric}'] < 0))}/{n_cells}"
        for metric in lower_is_better
    }

    # An intensity gain bought with additional purchased carbon survives only
    # while that carbon carries little embodied CO2e.  Report the breakeven
    # factor at which the grid-side emission advantage is exactly cancelled,
    # instead of leaving the default of zero unexamined.
    d_grid = float(paired["delta_grid_co2e_kg_m2"].mean())
    d_co2 = float(paired["delta_purchased_co2_kg_m2"].mean())
    if d_co2 > 0 and d_grid < 0:
        breakeven = {
            "value": round(-d_grid / d_co2, 6),
            "interpretation": (
                "grid-side CO2e advantage of Proposed is exactly cancelled "
                "when purchased enrichment CO2 carries this much embodied CO2e "
                "per kilogram; above it, the absolute emission advantage reverses"
            ),
        }
    elif d_co2 > 0:
        breakeven = {
            "value": None,
            "interpretation": (
                "not applicable: Proposed increases both purchased enrichment "
                "CO2 and grid-side CO2e in this arm"
            ),
        }
    else:
        breakeven = {
            "value": None,
            "interpretation": (
                "not applicable: Proposed does not increase purchased "
                "enrichment CO2 in this arm"
            ),
        }
    return {
        "design": {
            "controllers": [display[label] for label in pair_labels],
            "controller_labels": list(pair_labels),
            "contrast": "completed-transition context on versus off; all other "
            "settings, weather, and initial states matched",
            "n_regimes": int(paired.regime_idx.nunique()),
            "n_weather_replays": 1,
            "dt_seconds": DT_SECONDS,
            "note": "time-resolved supply-side conversion of the closed-loop "
            "trajectories named by inputs.primary_dir; run status and "
            "acceptance remain properties of that input bundle",
        },
        "assumptions": config.as_dict(),
        "absolute_design_means": means,
        "intensity_ratio_of_means": ratio_of_means,
        "convention_note": (
            "absolute_design_means averages each per-regime value; "
            "intensity_ratio_of_means divides the mean absolute quantity by the "
            "mean dry mass. The two differ by about 1 percent. Any table that "
            "prints an absolute and an intensity column side by side must use "
            "intensity_ratio_of_means so the columns divide; paired percentage "
            "effects are cellwise and use neither."
        ),
        "paired_mean_effects": paired[delta_cols].mean().round(6).to_dict(),
        "paired_mean_relative_pct": paired[rel_cols].mean().round(4).to_dict(),
        "paired_cellwise_range": {
            col: [
                float(paired[col].min()),
                float(paired[col].max()),
            ]
            for col in delta_cols
        },
        "favourable_cells_lower_is_better": favourable,
        "co2e_breakeven_embodied_factor_kg_per_kg": breakeven,
        "relative_heat_carbon_price_kg_co2_per_kwh_thermal": {
            "historical_benchmark": round(ratio_benchmark, 6),
            "electrified_point_estimate": round(ratio_electrified, 6),
            "point_multiple": round(ratio_electrified / ratio_benchmark, 4),
            "range": {
                key: (round(value, 4) if isinstance(value, float) else value)
                for key, value in relative_price_range(config).items()
            },
            "interpretation": "a delivered thermal kWh costs this many kg of "
            "purchased CO2; a larger value rewards substituting carbon for heat. "
            "Report the range, not the point estimate: the electricity tariff and "
            "the merchant CO2 quote each move it by a factor of two or more, so a "
            "single value is false precision. The direction is robust across the "
            "whole range, the magnitude is not.",
        },
        "nonbaseload_emission_sensitivity": {
            "nonbaseload_kg_co2e_per_kwh": round(
                NYUP_NONBASELOAD_KG_CO2E_PER_KWH, 6
            ),
            "multiple_of_average_rate": round(
                NYUP_NONBASELOAD_KG_CO2E_PER_KWH / config.grid_kg_co2e_per_kwh, 4
            ),
            "note": "EPA publishes a non-baseload rate for evaluating an added "
            "electric load, which a heat pump is. Every grid CO2e quantity "
            "reported here scales linearly by this multiple under that "
            "convention; the paired signs and the dry-mass-normalized effect are "
            "unchanged because the factor is common to both controllers.",
            "co2e_breakeven_under_nonbaseload_kg_per_kg": (
                None
                if breakeven["value"] is None
                else round(
                    float(breakeven["value"])
                    * NYUP_NONBASELOAD_KG_CO2E_PER_KWH
                    / config.grid_kg_co2e_per_kwh,
                    6,
                )
            ),
        },
        "merchant_co2_price_range_usd_per_kg": list(CO2_SUPPLY_USD_PER_KG_RANGE),
        "closed_loop_optimization_resource_multipliers": {
            "heat_price_multiplier": heat_price_multiplier,
            "co2_price_multiplier": co2_price_multiplier,
            "heat_to_co2_ratio_multiple": round(
                heat_price_multiplier / co2_price_multiplier, 6
            ),
            "source": "constant arrays stored in every selected native trace",
            "note": (
                "these are the multipliers actually used during closed-loop "
                "optimization; they are distinct from the post-hoc annual-"
                "average supply point and uncertainty range reported under "
                "relative_heat_carbon_price_kg_co2_per_kwh_thermal"
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary-dir",
        type=Path,
        default=Path("results/benchmarks/koidra_weather_no_effort_v1"),
        help="merged recorded-outdoor-weather benchmark directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/energy_accounting/koidra_weather_pair"),
    )
    parser.add_argument(
        "--proposed-label",
        default=PROPOSED_LABEL,
        help="manifest label for the completed-transition controller",
    )
    parser.add_argument(
        "--zero-label",
        default=ZERO_CONTEXT_LABEL,
        help="manifest label for the matched zero-context controller",
    )
    parser.add_argument("--carnot-fraction", type=float, default=0.35)
    parser.add_argument("--sink-temperature-c", type=float, default=45.0)
    parser.add_argument(
        "--cop-constant",
        type=float,
        default=None,
        help="override the temperature-dependent COP with a constant value",
    )
    parser.add_argument(
        "--electricity-usd-per-kwh", type=float, default=NY_COMMERCIAL_USD_PER_KWH
    )
    parser.add_argument("--co2-supply-usd-per-kg", type=float, default=0.15)
    parser.add_argument(
        "--co2-supply-factor",
        type=float,
        default=0.0,
        help="kg CO2e attributed per kg purchased enrichment CO2",
    )
    parser.add_argument(
        "--primary-energy-factor",
        type=float,
        default=None,
        help="optional site-to-source electricity multiplier",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    primary_dir = (ROOT / args.primary_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args)
    if args.proposed_label == args.zero_label:
        raise ValueError("--proposed-label and --zero-label must differ")
    pair_labels = (args.proposed_label, args.zero_label)
    display = {
        args.proposed_label: "Proposed",
        args.zero_label: "Zero context",
    }
    manifest = _load_pair_traces(primary_dir, pair_labels)
    cells = compute_cells(manifest, config, display)
    paired = pair_cells(cells, *pair_labels)
    summary = summarize(cells, paired, config, pair_labels, display)
    summary["inputs"] = {
        "primary_dir": str(primary_dir.relative_to(ROOT)),
        "native_trace_manifest_sha256": _sha256(
            primary_dir / "native_trace_manifest.csv"
        ),
        "runs_csv_sha256": _sha256(primary_dir / "runs.csv"),
        "n_trajectories": int(len(cells)),
    }

    cells.to_csv(out_dir / "energy_cells.csv", index=False)
    paired.to_csv(out_dir / "energy_paired.csv", index=False)
    (out_dir / "energy_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )

    means = summary["absolute_design_means"]
    print(f"wrote {out_dir}")
    print(
        "\nDesign means over "
        f"{summary['design']['n_regimes']} matched regimes "
        f"(COP {'constant ' + str(args.cop_constant) if args.cop_constant else 'temperature-dependent'}):"
    )
    header = f"{'metric':38s} {'Proposed':>12s} {'Zero context':>13s} {'delta':>11s}"
    print(header)
    print("-" * len(header))
    for metric in REPORTED:
        p = means["Proposed"][metric]
        z = means["Zero context"][metric]
        print(f"{metric:38s} {p:12.4f} {z:13.4f} {p - z:+11.4f}")
    ratio = summary["relative_heat_carbon_price_kg_co2_per_kwh_thermal"]
    print(
        f"\nrelative heat/carbon price: benchmark "
        f"{ratio['historical_benchmark']:.4f} kg CO2 per thermal kWh"
        f"\n  electrified range {ratio['range']['ratio_min']:.4f}"
        f"-{ratio['range']['ratio_max']:.4f}"
        f"  ({ratio['range']['multiple_min']:.1f}x-"
        f"{ratio['range']['multiple_max']:.1f}x benchmark;"
        f" direction robust={ratio['range']['direction_robust']})"
        f"\n  point estimate {ratio['electrified_point_estimate']:.4f}"
        f"  ({ratio['point_multiple']:.1f}x) -- one value inside the range,"
        f" not the range's summary"
    )
    return out_dir


if __name__ == "__main__":
    main()
