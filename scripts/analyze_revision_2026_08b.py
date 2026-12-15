"""Summarise the ablation, context-capacity, and structural-mismatch arms.

Everything is read from accepted records; nothing is re-simulated. Three
questions, all against the same recorded-weather five-regime design as the
reported table:

  ablations   Which term of the training objective the scheduling benefit
              depends on, by replaying checkpoints trained without the rollout
              loss and without the nearby-action loss.
  context     How much retained operating memory is needed, by replaying the
              reported checkpoint with fewer completed transitions kept.
  mismatch    Whether the benefit survives a plant structure the offline task
              family never contained.

Writes CSV source data and a provenance note for the supplementary figure, in
the form the figure contract requires.

Usage:
    python scripts/analyze_revision_2026_08b.py
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmarks" / "revision_2026_08b" / "analysis"
SOURCE_DATA = ROOT / "paper" / "source_data"
MAIN_RUNS = ROOT / "results/benchmarks/koidra_weather_no_effort_v1/runs.csv"
REGIMES = range(5)


def _accepted(label: str) -> dict[int, dict]:
    with open(MAIN_RUNS, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "ok"]
    return {
        int(r["regime_idx"]): {"profit": float(r["profit"]), "yield": float(r["yield"])}
        for r in rows
        if r["label"] == label
    }


def _by_regime(tag_glob: str) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for record in sorted((ROOT / "experiments" / "records").glob(tag_glob)):
        metrics, config = record / "metrics.json", record / "config.yaml"
        if not (metrics.is_file() and config.is_file()):
            continue
        match = re.search(
            r"^\s*regime_idx:\s*(\d+)\s*$", config.read_text(encoding="utf-8"), re.M
        )
        data = json.loads(metrics.read_text(encoding="utf-8"))
        if match and data.get("steps") == 3360:
            found[int(match.group(1))] = data
    return found


def _mean(arm: dict[int, dict], key: str) -> float:
    return statistics.mean(arm[r][key] for r in sorted(arm))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    proposed = _accepted("icmpc_koidra_weather")
    zero = _accepted("icmpc_no_context_koidra_weather")
    ridge = _accepted("online_ridge_mpc_koidra_weather")
    summary: dict[str, object] = {}
    rows: list[dict] = []

    # -- training-objective ablations ------------------------------------- #
    ablations = [("Full objective", proposed)]
    for stem, name in (
        ("icmpc_koidra_weather_no_rollout-*", "No rollout loss"),
        ("icmpc_koidra_weather_no_nearby-*", "No nearby-action loss"),
    ):
        arm = _by_regime(stem)
        if len(arm) == 5:
            ablations.append((name, arm))
    ablations.append(("Zero context", zero))

    print("-- training-objective ablations --")
    for name, arm in ablations:
        paired = statistics.mean(arm[r]["profit"] - zero[r]["profit"] for r in REGIMES)
        rows.append(
            {
                "panel": "ablation",
                "arm": name,
                "net_value_mean": _mean(arm, "profit"),
                "dry_mass_mean": _mean(arm, "yield"),
                "paired_vs_zero_context": paired,
                "regimes_above_zero_context": sum(
                    arm[r]["profit"] > zero[r]["profit"] for r in REGIMES
                ),
            }
        )
        print(
            f"  {name:24s} net {_mean(arm,'profit'):.4f}  dry {_mean(arm,'yield'):7.2f}"
            f"  paired vs zero {paired:+.4f}"
        )

    # -- retained context capacity ---------------------------------------- #
    print("\n-- retained context capacity --")
    capacity = [(0, zero), (32, _by_regime("icmpc_koidra_weather_ctx32-*")),
                (64, _by_regime("icmpc_koidra_weather_ctx64-*")), (128, proposed)]
    for k, arm in capacity:
        if len(arm) != 5:
            print(f"  K={k:<4d} incomplete ({len(arm)}/5)")
            continue
        rows.append(
            {
                "panel": "capacity",
                "arm": f"K={k}",
                "net_value_mean": _mean(arm, "profit"),
                "dry_mass_mean": _mean(arm, "yield"),
                "paired_vs_zero_context": statistics.mean(
                    arm[r]["profit"] - zero[r]["profit"] for r in REGIMES
                ),
                "regimes_above_zero_context": sum(
                    arm[r]["profit"] > zero[r]["profit"] for r in REGIMES
                ),
            }
        )
        print(f"  K={k:<4d} net {_mean(arm,'profit'):.4f}  dry {_mean(arm,'yield'):7.2f}")

    # -- out-of-family structural mismatch -------------------------------- #
    print("\n-- out-of-family structural mismatch --")
    baseline_paired = statistics.mean(
        proposed[r]["profit"] - zero[r]["profit"] for r in REGIMES
    )
    mismatch = [("None", proposed, zero)]
    for tag, name in (
        ("vent", "Ventilation heat removal"),
        ("envelope", "Envelope heat loss"),
        ("transp", "Canopy transpiration"),
    ):
        p = _by_regime(f"icmpc_koidra_weather_mismatch_{tag}-*")
        z = _by_regime(f"icmpc_no_context_koidra_weather_mismatch_{tag}-*")
        if len(p) == 5 and len(z) == 5:
            mismatch.append((name, p, z))
    for name, p, z in mismatch:
        paired = statistics.mean(p[r]["profit"] - z[r]["profit"] for r in REGIMES)
        rows.append(
            {
                "panel": "mismatch",
                "arm": name,
                "net_value_mean": _mean(p, "profit"),
                "dry_mass_mean": _mean(p, "yield"),
                "paired_vs_zero_context": paired,
                "regimes_above_zero_context": sum(
                    p[r]["profit"] > z[r]["profit"] for r in REGIMES
                ),
            }
        )
        share = 100.0 * paired / baseline_paired
        print(
            f"  {name:26s} paired {paired:+.4f}  "
            f"{sum(p[r]['profit'] > z[r]['profit'] for r in REGIMES)}/5  "
            f"({share:.0f}% of the unperturbed effect)"
        )

    summary["rows"] = rows
    summary["reference"] = {
        "zero_context_net_value": _mean(zero, "profit"),
        "online_ridge_net_value": _mean(ridge, "profit"),
        "unperturbed_paired_effect": baseline_paired,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    path = SOURCE_DATA / "figS3_ablation_capacity_mismatch.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {path.relative_to(ROOT)}")
    print(f"wrote {(OUT / 'summary.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
