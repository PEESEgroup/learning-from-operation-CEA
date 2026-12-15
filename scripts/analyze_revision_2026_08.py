"""Derive the review-response numbers for the 2026-08 revision.

Everything here is post-processing of already accepted records; nothing is
re-simulated.  Four questions are answered:

  resources      Mean purchased CO2 and delivered heat per controller for the
                 recorded-weather table, with the per-regime spread that the
                 table itself cannot show.
  headroom       Fraction of control intervals in which each actuator sits at
                 its bound in each generated season, which is the direct
                 measurement behind the equipment-limit reading.
  co2_band       Why CO2-band compliance stays tight even though long-horizon
                 CO2 prediction is weaker than persistence.
  timing         Per-decision wall-clock cost, once the revision sweep has
                 written its records.

Outputs land in results/benchmarks/revision_2026_08/analysis/ as CSV plus a
JSON summary, and the same numbers are printed for inspection.

Usage:
    python scripts/analyze_revision_2026_08.py
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np

from common.params import ActuatorLimits, ClimateConstraints

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmarks" / "revision_2026_08" / "analysis"

MAIN_RUNS = ROOT / "results/benchmarks/koidra_weather_no_effort_v1/runs.csv"
MAIN_TRACE_MANIFEST = (
    ROOT / "results/benchmarks/koidra_weather_no_effort_v1/native_trace_manifest.csv"
)
TWO_POSITION_CELLS = ROOT / "paper/source_data/two_position_main_cells.csv"
SEASON_INDEX = ROOT / "results/four_season/four_season_no_effort_v1/trajectory_index.csv"

# Display order and names follow the recorded-weather table in the manuscript.
DISPLAY = (
    ("icmpc_koidra_weather", "Proposed ICL-MPC"),
    ("two_position_control", "Two-position control"),
    ("online_ridge_mpc_koidra_weather", "Online ridge MPC"),
    ("icmpc_no_context_koidra_weather", "Zero context"),
    ("robust_mpc_koidra_weather", "Constraint-tightened MPC"),
    ("det_mpc_koidra_weather", "Deterministic MPC"),
    ("pid_koidra_weather", "PI-like baseline"),
)
SEASONS = ("winter", "spring", "summer", "autumn")
# An actuator counts as saturated when it is within this fraction of its upper
# bound; the complementary headroom test asks for at least 5% of range free.
SATURATION_TOLERANCE = 0.01
HEADROOM_TOLERANCE = 0.05


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)]


def _ok_rows(path: Path) -> list[dict]:
    return [row for row in _read_csv(path) if row.get("status") == "ok"]


# --------------------------------------------------------------------------- #
def resources() -> dict:
    """Mean and per-regime spread of every recorded-weather outcome column."""

    rows = _ok_rows(MAIN_RUNS)
    rows += [
        row
        for row in _ok_rows(TWO_POSITION_CELLS)
        if row.get("label") == "two_position_control"
    ]
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    table = []
    for label, name in DISPLAY:
        cells = sorted(by_label.get(label, []), key=lambda r: int(r["regime_idx"]))
        if len(cells) != 5:
            raise SystemExit(f"{label}: expected 5 regimes, found {len(cells)}")
        entry = {"label": label, "controller": name, "n_regimes": len(cells)}
        for key, column in (
            ("net_value_hfl_m2", "profit"),
            ("dry_matter_g_m2", "yield"),
            ("resource_cost_hfl_m2", "resource_cost"),
            ("purchased_co2_kg_m2", "co2_kg"),
            ("delivered_heat_kwh_m2", "heating_kwh"),
        ):
            values = [float(cell[column]) for cell in cells]
            entry[f"{key}_mean"] = statistics.mean(values)
            entry[f"{key}_sd"] = statistics.stdev(values)
            entry[f"{key}_min"] = min(values)
            entry[f"{key}_max"] = max(values)
        table.append(entry)

    lookup = {entry["label"]: entry for entry in table}

    def relative(target: str, reference: str, key: str) -> float:
        a = lookup[target][f"{key}_mean"]
        b = lookup[reference][f"{key}_mean"]
        return 100.0 * (a - b) / b

    contrasts = {
        pair_name: {
            key: relative(target, reference, key)
            for key in (
                "resource_cost_hfl_m2",
                "purchased_co2_kg_m2",
                "delivered_heat_kwh_m2",
                "dry_matter_g_m2",
                "net_value_hfl_m2",
            )
        }
        for pair_name, target, reference in (
            (
                "proposed_vs_two_position",
                "icmpc_koidra_weather",
                "two_position_control",
            ),
            (
                "proposed_vs_zero_context",
                "icmpc_koidra_weather",
                "icmpc_no_context_koidra_weather",
            ),
        )
    }
    return {"table": table, "percent_contrasts": contrasts}


# --------------------------------------------------------------------------- #
def headroom() -> dict:
    """Fraction of intervals with each actuator at its bound, by season."""

    limits = ActuatorLimits()
    u_max = limits.as_array_max()
    index = _read_csv(SEASON_INDEX)
    channels = ("co2", "ventilation", "heating")

    table = []
    for season in SEASONS:
        for label in ("icmpc_default", "icmpc_no_context"):
            entries = [
                row
                for row in index
                if row["season"] == season and row["label"] == label
            ]
            if not entries:
                continue
            at_bound = {name: [] for name in channels}
            any_free = []
            for entry in entries:
                path = ROOT / entry["npz"]
                if not path.is_file():
                    raise SystemExit(f"missing trajectory: {path}")
                with np.load(path, allow_pickle=True) as data:
                    us = np.asarray(data["us"], dtype=float)
                saturated = us >= (1.0 - SATURATION_TOLERANCE) * u_max
                free = us <= (1.0 - HEADROOM_TOLERANCE) * u_max
                for position, name in enumerate(channels):
                    at_bound[name].append(100.0 * saturated[:, position].mean())
                any_free.append(100.0 * free.all(axis=1).mean())
            row = {
                "season": season,
                "label": label,
                "n_seeds": len(entries),
                "all_channels_have_headroom_pct": statistics.mean(any_free),
            }
            for name in channels:
                row[f"{name}_at_bound_pct"] = statistics.mean(at_bound[name])
            table.append(row)
    return {
        "saturation_tolerance_fraction_of_range": SATURATION_TOLERANCE,
        "headroom_tolerance_fraction_of_range": HEADROOM_TOLERANCE,
        "table": table,
    }


# --------------------------------------------------------------------------- #
def co2_band() -> dict:
    """How close the CO2 state runs to its band under recorded weather.

    A weak long-horizon forecast is compatible with tight compliance when the
    controller rarely operates near the ceiling in the first place, and when
    the move that matters is the first one, re-decided every interval.
    """

    constraints = ClimateConstraints()
    ceiling_ppm = float(constraints.CO2_max)
    # Bind to the accepted benchmark's own trace manifest.  Globbing the results
    # tree by tag also matches superseded records with other config hashes, which
    # would silently mix runs that never entered the reported table.
    traces: dict[str, list[Path]] = {}
    for row in _read_csv(MAIN_TRACE_MANIFEST):
        traces.setdefault(row["label"], []).append(ROOT / row["trajectory_path"])

    summary = {}
    for tag, name in (
        ("icmpc_koidra_weather", "Proposed ICL-MPC"),
        ("icmpc_no_context_koidra_weather", "Zero context"),
    ):
        occupancy, exceedance, headroom_ppm = [], [], []
        for path in sorted(traces.get(tag, [])):
            if not path.is_file():
                raise SystemExit(f"accepted trace missing: {path}")
            with np.load(path, allow_pickle=True) as data:
                ys = np.asarray(data["ys"], dtype=float)
                violations = np.asarray(data["violations"], dtype=float)
            co2_ppm = ys[:, 1]
            occupancy.append(100.0 * float((co2_ppm > 0.9 * ceiling_ppm).mean()))
            exceedance.append(100.0 * float((violations[:, 2] > 0).mean()))
            headroom_ppm.append(float(np.median(ceiling_ppm - co2_ppm)))
        if not occupancy:
            continue
        summary[name] = {
            "n_records": len(occupancy),
            "ceiling_ppm": ceiling_ppm,
            "time_above_90pct_of_ceiling_pct": statistics.mean(occupancy),
            "time_outside_band_pct": statistics.mean(exceedance),
            "median_headroom_ppm": statistics.mean(headroom_ppm),
        }
    return summary


# --------------------------------------------------------------------------- #
def _metrics_by_regime(tag_glob: str) -> dict[int, dict]:
    """Collect metrics.json for every record matching a tag pattern."""

    found: dict[int, dict] = {}
    for record in sorted((ROOT / "experiments" / "records").glob(tag_glob)):
        metrics_path = record / "metrics.json"
        config_path = record / "config.yaml"
        if not metrics_path.is_file() or not config_path.is_file():
            continue
        text = config_path.read_text(encoding="utf-8")
        match = re.search(r"^\s*regime_idx:\s*(\d+)\s*$", text, re.M)
        if not match:
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("steps") != 3360:
            continue
        found[int(match.group(1))] = metrics
    return found


def _baseline_by_regime(label: str) -> dict[int, dict]:
    rows = {}
    for row in _ok_rows(MAIN_RUNS):
        if row["label"] == label:
            rows[int(row["regime_idx"])] = row
    return rows


def training_seeds() -> dict:
    """Closed-loop outcome of the proposed controller across training seeds."""

    arms = {
        "seed 0": _metrics_by_regime("icmpc_koidra_weather_trainseed0-*"),
        "seed 1": _metrics_by_regime("icmpc_koidra_weather_trainseed1-*"),
    }
    baseline = _baseline_by_regime("icmpc_koidra_weather")
    zero = _baseline_by_regime("icmpc_no_context_koidra_weather")
    ridge = _baseline_by_regime("online_ridge_mpc_koidra_weather")
    if not baseline:
        return {}
    arms["seed 2 (reported)"] = {
        regime: {"profit": float(row["profit"]), "yield": float(row["yield"])}
        for regime, row in baseline.items()
    }

    table, per_seed_means = [], {}
    for name, arm in arms.items():
        if len(arm) != 5:
            continue
        net = [arm[r]["profit"] for r in sorted(arm)]
        dry = [arm[r]["yield"] for r in sorted(arm)]
        beats_zero = sum(
            arm[r]["profit"] > float(zero[r]["profit"]) for r in sorted(arm)
        )
        beats_ridge = sum(
            arm[r]["profit"] > float(ridge[r]["profit"]) for r in sorted(arm)
        )
        per_seed_means[name] = statistics.mean(net)
        table.append(
            {
                "arm": name,
                "net_value_mean": statistics.mean(net),
                "net_value_sd": statistics.stdev(net),
                "dry_matter_mean": statistics.mean(dry),
                "regimes_beating_zero_context": beats_zero,
                "regimes_beating_online_ridge": beats_ridge,
            }
        )
    if len(per_seed_means) < 2:
        return {"table": table, "complete": False}
    values = list(per_seed_means.values())
    return {
        "table": table,
        "complete": len(per_seed_means) == 3,
        "across_seed_mean": statistics.mean(values),
        "across_seed_sd": statistics.stdev(values),
        "across_seed_min": min(values),
        "across_seed_max": max(values),
        "zero_context_mean": statistics.mean(
            float(r["profit"]) for r in zero.values()
        ),
        "online_ridge_mean": statistics.mean(
            float(r["profit"]) for r in ridge.values()
        ),
    }


def forecast_noise() -> dict:
    """Outcome of the proposed and zero-context controllers under a degraded preview."""

    levels = {
        "0.00": (
            _baseline_by_regime("icmpc_koidra_weather"),
            _baseline_by_regime("icmpc_no_context_koidra_weather"),
        ),
        "0.10": (
            _metrics_by_regime("icmpc_koidra_weather_fcnoise0p10-*"),
            _metrics_by_regime("icmpc_no_context_koidra_weather_fcnoise0p10-*"),
        ),
        "0.20": (
            _metrics_by_regime("icmpc_koidra_weather_fcnoise0p20-*"),
            _metrics_by_regime("icmpc_no_context_koidra_weather_fcnoise0p20-*"),
        ),
    }
    table = []
    for level, (proposed, zero) in levels.items():
        if len(proposed) != 5 or len(zero) != 5:
            continue
        regimes = sorted(proposed)
        paired = [
            float(proposed[r]["profit"]) - float(zero[r]["profit"]) for r in regimes
        ]
        table.append(
            {
                "forecast_noise_std": level,
                "proposed_net_value_mean": statistics.mean(
                    float(proposed[r]["profit"]) for r in regimes
                ),
                "zero_context_net_value_mean": statistics.mean(
                    float(zero[r]["profit"]) for r in regimes
                ),
                "proposed_dry_matter_mean": statistics.mean(
                    float(proposed[r]["yield"]) for r in regimes
                ),
                "paired_net_value_difference_mean": statistics.mean(paired),
                "regimes_favouring_proposed": sum(d > 0 for d in paired),
                "proposed_viol_T": statistics.mean(
                    float(proposed[r]["viol_T"]) for r in regimes
                ),
            }
        )
    return {"table": table, "complete": len(table) == 3}


# --------------------------------------------------------------------------- #
def timing() -> dict:
    """Per-decision wall-clock cost, from whichever records carry timings."""

    groups = {
        "Proposed ICL-MPC": "icmpc_koidra_weather_trainseed*",
        "Deterministic MPC": "det_mpc_koidra_weather_timing-*",
        "Online ridge MPC": "online_ridge_mpc_koidra_weather_timing-*",
    }
    summary = {}
    for name, pattern in groups.items():
        decide, context, jacobian, qp = [], [], [], []
        for path in sorted((ROOT / "results").glob(f"{pattern}/trajectory.npz")):
            with np.load(path, allow_pickle=True) as data:
                if "decide_seconds" not in data:
                    continue
                decide.append(np.asarray(data["decide_seconds"], dtype=float))
                context.append(np.asarray(data["context_seconds"], dtype=float))
                jacobian.append(
                    np.asarray(data["rollout_jacobian_seconds"], dtype=float)
                )
                qp.append(np.asarray(data["qp_seconds"], dtype=float))
        if not decide:
            continue
        alld = np.concatenate(decide)
        summary[name] = {
            "n_records": len(decide),
            "n_decisions": int(alld.size),
            "median_s": float(np.median(alld)),
            "p95_s": float(np.percentile(alld, 95)),
            "max_s": float(alld.max()),
            "mean_context_s": float(np.concatenate(context).mean()),
            "mean_rollout_jacobian_s": float(np.concatenate(jacobian).mean()),
            "mean_qp_s": float(np.concatenate(qp).mean()),
            "control_interval_s": 900.0,
        }
        summary[name]["max_fraction_of_interval_pct"] = (
            100.0 * summary[name]["max_s"] / 900.0
        )
    return summary


# --------------------------------------------------------------------------- #
def write_per_regime_table(destinations: list[Path]) -> None:
    """Emit the per-regime supplementary table the review asked for."""

    rows = _ok_rows(MAIN_RUNS)
    rows += [
        row
        for row in _ok_rows(TWO_POSITION_CELLS)
        if row.get("label") == "two_position_control"
    ]
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    body = []
    for label, name in DISPLAY:
        cells = sorted(by_label[label], key=lambda r: int(r["regime_idx"]))
        columns = (
            ("profit", "{:.3f}"),
            ("yield", "{:.2f}"),
            ("resource_cost", "{:.3f}"),
            ("co2_kg", "{:.4f}"),
            ("heating_kwh", "{:.2f}"),
        )
        latex_name = name.replace("ICL-MPC", "ICL--MPC")
        body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\itshape {latex_name}}} \\\\")
        for cell in cells:
            values = " & ".join(
                fmt.format(float(cell[column])) for column, fmt in columns
            )
            body.append(f"\\quad Regime {cell['regime_idx']} & {values} \\\\")
        stats = []
        for column, fmt in columns:
            series = [float(c[column]) for c in cells]
            stats.append(
                f"{fmt.format(statistics.mean(series))} "
                f"({fmt.format(statistics.stdev(series))})"
            )
        body.append("\\quad Mean (SD) & " + " & ".join(stats) + " \\\\")
        body.append("\\addlinespace")

    latex = "\n".join(
        [
            "% Generated by scripts/analyze_revision_2026_08.py -- do not edit by hand.",
            "\\begin{table}[H]",
            "\\centering",
            "\\caption{Recorded-weather outcomes for every controller in each of the "
            "five fixed crop-response regimes. Means in the main-article table conceal "
            "this spread, which is reported here so the stability of the ordering can "
            "be judged directly. The spread describes a fixed five-regime design and is "
            "not a population interval.}",
            "\\label{tab:s-per-regime-outcomes}",
            "\\small",
            "\\begin{tabular}{@{}lrrrrr@{}}",
            "\\toprule",
            "Controller and regime & Net value & Dry mass & Resource cost & "
            "Purchased CO$_2$ & Delivered heat \\\\",
            " & (Hfl\\,m$^{-2}$) & (g\\,m$^{-2}$) & (Hfl\\,m$^{-2}$) & "
            "(kg\\,m$^{-2}$) & (kWh\\,m$^{-2}$) \\\\",
            "\\midrule",
            *body[:-1],
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(latex, encoding="utf-8")
        print(f"wrote {destination}")


TEX_DESTINATIONS = (
    ROOT / "paper/journal_versions/computers_and_electronics_in_agriculture/tables",
    Path(
        r"C:\cea-icl-mpc\CEA-paper"
        r"\journal_versions\computers_and_electronics_in_agriculture\tables"
    ),
)


def _emit_tex(name: str, lines: list[str]) -> None:
    body = "\n".join(
        ["% Generated by scripts/analyze_revision_2026_08.py -- do not edit by hand."]
        + lines
        + [""]
    )
    for directory in TEX_DESTINATIONS:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(body, encoding="utf-8")
    print(f"wrote {name} to {len(TEX_DESTINATIONS)} table directories")


def write_revision_tables(seeds: dict, noise: dict, times: dict) -> None:
    """Emit the three S10 tables, or a stated placeholder if an arm is incomplete."""

    if seeds.get("table") and seeds.get("complete"):
        rows = [
            f"{r['arm']} & {r['net_value_mean']:.4f} & {r['net_value_sd']:.4f} & "
            f"{r['dry_matter_mean']:.2f} & {r['regimes_beating_zero_context']}/5 & "
            f"{r['regimes_beating_online_ridge']}/5 \\\\"
            for r in seeds["table"]
        ]
        spread = (
            f"Across the three seeds the design-mean net value spans "
            f"{seeds['across_seed_min']:.4f}--{seeds['across_seed_max']:.4f}\\,"
            f"Hfl\\,m$^{{-2}}$ (standard deviation "
            f"{seeds['across_seed_sd']:.4f}), against "
            f"{seeds['zero_context_mean']:.4f} for zero context and "
            f"{seeds['online_ridge_mean']:.4f} for online ridge MPC."
        )
        _emit_tex(
            "revision_training_seeds.tex",
            [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Closed-loop outcome of the proposed controller under three "
                "independent transformer training seeds, each replayed through all five "
                "recorded-weather crop-response regimes. " + spread + "}",
                "\\label{tab:s-training-seeds}",
                "\\small",
                "\\begin{tabular}{@{}lrrrcc@{}}",
                "\\toprule",
                "Training seed & Net value & SD across & Dry mass & Regimes above & "
                "Regimes above \\\\",
                " & (Hfl\\,m$^{-2}$) & regimes & (g\\,m$^{-2}$) & zero context & "
                "online ridge \\\\",
                "\\midrule",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ],
        )

    if noise.get("table") and noise.get("complete"):
        rows = [
            f"{r['forecast_noise_std']} & {r['proposed_net_value_mean']:.4f} & "
            f"{r['zero_context_net_value_mean']:.4f} & "
            f"{r['paired_net_value_difference_mean']:+.4f} & "
            f"{r['regimes_favouring_proposed']}/5 & "
            f"{r['proposed_dry_matter_mean']:.2f} \\\\"
            for r in noise["table"]
        ]
        _emit_tex(
            "revision_forecast_noise.tex",
            [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Effect of a degraded weather preview. Both controllers "
                "receive the same corrupted preview in each arm; the paired difference "
                "is the proposed controller minus its zero-context ablation, taken "
                "within each of the five crop-response regimes and then averaged.}",
                "\\label{tab:s-forecast-noise}",
                "\\small",
                "\\begin{tabular}{@{}lrrrcr@{}}",
                "\\toprule",
                "Preview error & Proposed & Zero context & Paired & Regimes favouring "
                "& Dry mass \\\\",
                "(SD, fraction) & (Hfl\\,m$^{-2}$) & (Hfl\\,m$^{-2}$) & difference & "
                "proposed & (g\\,m$^{-2}$) \\\\",
                "\\midrule",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ],
        )

    if times:
        rows = []
        for name, entry in times.items():
            rows.append(
                f"{name} & {1000 * entry['median_s']:.1f} & "
                f"{1000 * entry['p95_s']:.1f} & {1000 * entry['max_s']:.1f} & "
                f"{entry['max_fraction_of_interval_pct']:.3f} & "
                f"{1000 * entry['mean_context_s']:.1f} & "
                f"{1000 * entry['mean_rollout_jacobian_s']:.1f} & "
                f"{1000 * entry['mean_qp_s']:.1f} \\\\"
            )
        _emit_tex(
            "revision_timing.tex",
            [
                "\\begin{table}[H]",
                "\\centering",
                "\\caption{Measured wall-clock cost of forming one control decision, "
                "over every 15\\,min decision of the recorded-weather runs. The final "
                "three columns decompose the mean decision into context encoding, "
                "rollout and Jacobian evaluation, and quadratic-program solution. "
                "Hardware: Intel64 Family 6 Model 183, 32 logical cores, Windows 11, "
                "Python 3.11.7, Gurobi 13.0.2 restricted to a single thread, one BLAS "
                "thread per run, with several runs executing concurrently.}",
                "\\label{tab:s-timing}",
                "\\small",
                "\\begin{tabular}{@{}lrrrrrrr@{}}",
                "\\toprule",
                "Controller & Median & 95th & Maximum & Maximum & Context & "
                "Rollout and & QP \\\\",
                " & (ms) & pct.\\ (ms) & (ms) & (\\% of step) & (ms) & Jacobian (ms) & "
                "(ms) \\\\",
                "\\midrule",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\end{table}",
            ],
        )


def _write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    path = OUT / name
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="skip the timing section while the revision sweep is still running",
    )
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}

    res = resources()
    summary["resources"] = res
    _write_csv("recorded_weather_resources.csv", res["table"])
    write_per_regime_table(
        [
            ROOT / "paper/journal_versions/computers_and_electronics_in_agriculture"
            / "tables" / "recorded_weather_per_regime.tex",
            Path(
                r"C:\cea-icl-mpc\CEA-paper"
                r"\journal_versions\computers_and_electronics_in_agriculture"
                r"\tables\recorded_weather_per_regime.tex"
            ),
        ]
    )
    print("\n-- recorded-weather resources (means over 5 crop-response regimes) --")
    for entry in res["table"]:
        print(
            f"{entry['controller']:26s} "
            f"CO2 {entry['purchased_co2_kg_m2_mean']:.4f} "
            f"[{entry['purchased_co2_kg_m2_min']:.4f},{entry['purchased_co2_kg_m2_max']:.4f}]  "
            f"heat {entry['delivered_heat_kwh_m2_mean']:6.2f} "
            f"[{entry['delivered_heat_kwh_m2_min']:.2f},{entry['delivered_heat_kwh_m2_max']:.2f}]"
        )

    head = headroom()
    summary["headroom"] = head
    _write_csv("seasonal_actuator_headroom.csv", head["table"])
    print("\n-- seasonal actuator saturation (% of 15 min intervals at bound) --")
    for row in head["table"]:
        if row["label"] != "icmpc_default":
            continue
        print(
            f"{row['season']:7s} CO2 {row['co2_at_bound_pct']:5.1f}  "
            f"vent {row['ventilation_at_bound_pct']:5.1f}  "
            f"heat {row['heating_at_bound_pct']:5.1f}  "
            f"all-free {row['all_channels_have_headroom_pct']:5.1f}"
        )

    band = co2_band()
    summary["co2_band"] = band
    print("\n-- CO2 band occupancy --")
    for name, entry in band.items():
        print(
            f"{name:26s} above 90% of ceiling {entry['time_above_90pct_of_ceiling_pct']:.2f}%  "
            f"outside band {entry['time_outside_band_pct']:.2f}%  "
            f"median headroom {entry['median_headroom_ppm']:.0f} ppm"
        )

    seeds = training_seeds()
    if seeds.get("table"):
        summary["training_seeds"] = seeds
        _write_csv("training_seed_arms.csv", seeds["table"])
        print("\n-- proposed controller across transformer training seeds --")
        for row in seeds["table"]:
            print(
                f"{row['arm']:20s} net {row['net_value_mean']:.4f} "
                f"(SD {row['net_value_sd']:.4f})  dry {row['dry_matter_mean']:7.2f}  "
                f"beats zero {row['regimes_beating_zero_context']}/5  "
                f"beats ridge {row['regimes_beating_online_ridge']}/5"
            )

    noise = forecast_noise()
    if noise.get("table"):
        summary["forecast_noise"] = noise
        _write_csv("forecast_noise_arms.csv", noise["table"])
        print("\n-- degraded weather preview --")
        for row in noise["table"]:
            print(
                f"noise {row['forecast_noise_std']}  proposed {row['proposed_net_value_mean']:.4f}  "
                f"zero {row['zero_context_net_value_mean']:.4f}  "
                f"paired {row['paired_net_value_difference_mean']:+.4f}  "
                f"favouring proposed {row['regimes_favouring_proposed']}/5"
            )

    times = {}
    if not args.skip_timing:
        times = timing()
        summary["timing"] = times
        print("\n-- per-decision wall-clock cost --")
        for name, entry in times.items():
            print(
                f"{name:26s} median {entry['median_s']*1000:7.1f} ms  "
                f"p95 {entry['p95_s']*1000:7.1f} ms  max {entry['max_s']*1000:8.1f} ms  "
                f"({entry['max_fraction_of_interval_pct']:.2f}% of the interval)"
            )

    write_revision_tables(seeds, noise, times)

    path = OUT / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return OUT


if __name__ == "__main__":
    main()
