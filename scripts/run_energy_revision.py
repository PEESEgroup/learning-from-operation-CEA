"""Two matched-pair closed-loop arms for the energy revision (20 runs total).

Both arms compare *only* the two controllers that differ in whether completed
transitions are supplied.  The other five benchmark controllers are deliberately
not re-run: the question here is whether the completed-transition effect survives
a physical resource budget and a modern relative energy price, not how the
adaptation ranks against thermostats.

Arm A -- equal cycle-total CO2 budget (10 runs)
    Both controllers face an identical enrichment budget over the whole 35-day
    cycle, set to the zero-context design mean across the five regimes in the
    accepted recorded-weather benchmark.  This is a common pre-specified cap,
    not a matched realised total: the adaptive controller is only shown not to
    exceed its comparator after the paired realised totals are checked.  If that
    check passes, any remaining difference is an allocation and timing effect
    rather than resource expansion.

    A 24-h rolling cap was run first and discarded.  It constrains the rate and
    not the total: both controllers sat below the cap early and at it late, and
    the adaptive controller still accumulated about 12 % more total carbon in
    5/5 regimes, leaving the confound intact.  The design was replaced rather
    than relabelled, because a rate-limited arm cannot support the claim this
    one is for.

Arm B -- electrified relative price (10 runs)
    Heat and CO2 coefficients are rescaled so one delivered thermal kWh costs
    10.22x more purchased CO2 than under the 1994 benchmark, matching an
    air-source heat pump on a New York commercial tariff.  The split is
    geometric, so the geometric mean of the two resource coefficients is
    unchanged and net value stays on a comparable scale.  Because the published
    mechanism substitutes carbon for heat, this arm tests whether the effect
    grows when heat is priced the way an electrified facility actually pays.

This driver deliberately does not reuse ``run_35day_benchmark.main``: that entry
point enforces a seven-controller or four-controller comparison contract, and
loosening it to admit a two-controller arm would weaken the guard protecting the
published benchmark.  Instead it calls ``experiments.runner.run`` per cell and
writes a bundle in the same schema, so ``scripts/analyze_energy_efficiency.py``
consumes either source unchanged.

Usage
-----
    python scripts/run_energy_revision.py                  # both arms, 20 runs
    python scripts/run_energy_revision.py --arms equal_co2 # 10 runs
    python scripts/run_energy_revision.py --regime-idxs 0  # 1-regime smoke test
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config
from experiments import runner as R
from modeling.energy_accounting import (
    DEFAULT_CONFIG,
    benchmark_relative_price,
    electrified_relative_price,
    price_multipliers_for_electrified_tariff,
)
from modeling.koidra_lettuce import resolve_koidra_lettuce_root
from scripts.run_35day_benchmark import (
    _sha256,
    _write_native_trace,
    _write_native_trace_manifest,
    parse_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
FIXED_RUN_SEED = 0
DT_SECONDS = 900.0

# Pre-specified before any run: the zero-context design-mean cycle total across
# the five regimes in results/benchmarks/koidra_weather_no_effort_v1
# (0.66972 kg m^-2 over 35 d).  The window spans the whole cycle, so this
# constrains total carbon.  It is a common cap rather than a matched realised
# total, which must be verified per regime after the run.
#
# A 24-h rolling cap of 0.019135 kg m^-2 was run first and discarded. It bounds
# the rate, not the total: both controllers sat below the cap early and at it
# late, and the adaptive controller still accumulated about 12 % more total
# carbon than its comparator in 5/5 regimes. That leaves the resource confound
# this arm exists to remove fully intact, so the design was replaced rather than
# relabelled.
EQUAL_CO2_BUDGET_KG_M2 = 0.66972
EQUAL_CO2_BUDGET_WINDOW_HOURS = 840.0
ELECTRIFIED_HEAT_MULTIPLIER = 3.196929
ELECTRIFIED_CO2_MULTIPLIER = 0.3128

# arm -> (canonical parent, revision config, expected tag, allowed differing keys)
ARMS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "equal_co2": (
        (
            "configs/koidra_weather_benchmark/experiment_default.yaml",
            "configs/energy_revision/equal_co2_proposed.yaml",
            "icmpc_equal_co2",
        ),
        (
            "configs/koidra_weather_benchmark/ablation_no_context.yaml",
            "configs/energy_revision/equal_co2_no_context.yaml",
            "icmpc_no_context_equal_co2",
        ),
    ),
    "ny_price": (
        (
            "configs/koidra_weather_benchmark/experiment_default.yaml",
            "configs/energy_revision/ny_price_proposed.yaml",
            "icmpc_ny_price",
        ),
        (
            "configs/koidra_weather_benchmark/ablation_no_context.yaml",
            "configs/energy_revision/ny_price_no_context.yaml",
            "icmpc_no_context_ny_price",
        ),
    ),
}

ALLOWED_CONTROLLER_KEYS = {
    "equal_co2": {
        "co2_budget_kg_m2",
        "co2_budget_window_hours",
        "allow_budget_window_over_horizon",
    },
    "ny_price": {"heat_price_multipliers", "co2_price_multipliers"},
}

EXPECTED_VALUES = {
    "equal_co2": {
        "co2_budget_kg_m2": EQUAL_CO2_BUDGET_KG_M2,
        "co2_budget_window_hours": EQUAL_CO2_BUDGET_WINDOW_HOURS,
        "allow_budget_window_over_horizon": True,
    },
    "ny_price": {
        "heat_price_multipliers": [ELECTRIFIED_HEAT_MULTIPLIER],
        "co2_price_multipliers": [ELECTRIFIED_CO2_MULTIPLIER],
    },
}

ARM_NOTES = {
    "equal_co2": (
        "Three points, stated rather than absorbed. (1) Activating a CO2 budget "
        "also activates the implementation's terminal ramp-safe cap on the final "
        "horizon enrichment action; both controllers receive it identically, so "
        "the paired contrast is clean, but the arm is not directly comparable to "
        "the unbudgeted published runs. (2) A 15-step horizon is myopic against "
        "a 35-day budget, so a controller spends greedily and may exhaust its "
        "allowance before harvest; both are equally myopic and the pairing holds, "
        "but the carbon trajectory is front-loaded and is not an optimal "
        "allocation. (3) Verify the realised totals before interpreting: this arm "
        "only does its job if the adaptive controller is held at or below the "
        "comparator's total carbon."
    ),
    "ny_price": (
        "Only the heat-to-CO2 coefficient ratio is changed; crop value keeps the "
        "benchmark coefficient. This is a relative-price sensitivity, not a "
        "full present-day re-monetization of lettuce, heat, and carbon."
    ),
}


def _validate_arm_derivation(arm: str) -> list[dict]:
    """Fail before any rollout if a revision config drifted from its parent."""
    provenance: list[dict] = []
    allowed = ALLOWED_CONTROLLER_KEYS[arm]
    expected_values = EXPECTED_VALUES[arm]
    for parent_name, child_name, expected_tag in ARMS[arm]:
        parent_path = (ROOT / parent_name).resolve()
        child_path = (ROOT / child_name).resolve()
        parent = load_config(parent_path).to_dict()
        child = load_config(child_path).to_dict()

        expected = copy.deepcopy(parent)
        expected["run"]["tag"] = expected_tag
        for key, value in expected_values.items():
            expected["controller"][key] = value
        if child != expected:
            differing = _diff_keys(child, expected)
            raise ValueError(
                f"{child_name} drifted from {parent_name}; only run.tag and "
                f"{sorted(allowed)} may differ. Unexpected differences: {differing}"
            )
        if float(child["controller"]["r_effort"]) != 0.0:
            raise ValueError(f"{child_name} must retain r_effort=0.0")
        if int(child["controller"]["horizon"]) != 15:
            raise ValueError(f"{child_name} must retain horizon=15")
        _validate_runtime_artifacts(child_name, child)
        provenance.append(
            {
                "canonical_config": parent_name,
                "canonical_config_sha256": _sha256(parent_path),
                "revision_config": child_name,
                "revision_config_sha256": _sha256(child_path),
                "label": expected_tag,
                "allowed_differences": ",".join(
                    ["run.tag"] + [f"controller.{key}" for key in sorted(allowed)]
                ),
            }
        )
    labels = [item["label"] for item in provenance]
    if len(labels) != len(set(labels)):
        raise ValueError(f"arm {arm} labels must be unique: {labels}")
    return provenance


def _require_runtime_file(
    raw_path: str,
    *,
    field: str,
    config_name: str,
    root: Path = ROOT,
) -> Path:
    """Resolve a required artifact and fail before any expensive rollout."""
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{config_name}: {field} does not exist: {resolved}"
        )
    return resolved


def _validate_runtime_artifacts(config_name: str, config: dict) -> None:
    """Catch stale checkout links and missing model artifacts during preflight."""
    required = (
        (
            "model.biological_calibration_path",
            config["model"].get("biological_calibration_path"),
        ),
        (
            "controller.surrogate_checkpoint",
            config["controller"].get("surrogate_checkpoint"),
        ),
    )
    for field, raw_path in required:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"{config_name}: {field} must name a required file")
        _require_runtime_file(
            raw_path,
            field=field,
            config_name=config_name,
        )
    checkpoint_path = _require_runtime_file(
        config["controller"]["surrogate_checkpoint"],
        field="controller.surrogate_checkpoint",
        config_name=config_name,
    )
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_meta = payload.get("training_metadata", {})
    checkpoint_mismatches: list[str] = []
    R._append_biological_calibration_mismatches(
        checkpoint_mismatches,
        train_meta,
        config["model"]["biological_calibration_path"],
    )
    if checkpoint_mismatches:
        raise ValueError(
            f"{config_name}: incompatible checkpoint calibration: "
            + "; ".join(checkpoint_mismatches)
        )
    if config["model"].get("weather_source") == "koidra_lettuce_2022_1":
        dataset_root = resolve_koidra_lettuce_root(
            config["model"].get("data_root") or None
        )
        _require_runtime_file(
            str(dataset_root / "weather.csv"),
            field="model.weather_source weather.csv",
            config_name=config_name,
        )


def _diff_keys(got: dict, want: dict, prefix: str = "") -> list[str]:
    out: list[str] = []
    for key in sorted(set(got) | set(want)):
        path = f"{prefix}{key}"
        a, b = got.get(key), want.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            out.extend(_diff_keys(a, b, prefix=f"{path}."))
        elif a != b:
            out.append(f"{path}: got {a!r}, want {b!r}")
    return out


# Measured single-run wall clock from the published recorded-weather benchmark
# (results/benchmarks/koidra_weather_singlethread_parts_20260720-131816), which
# ran one process per regime on the same machine class.
MEASURED_MINUTES = {"proposed": 25.3, "zero_context": 14.4}
# The budgeted arm adds a rolling-window constraint and a terminal ramp-safe cap
# to every QP, so allow a margin rather than quoting the unbudgeted time.
ARM_OVERHEAD = {"equal_co2": 1.20, "ny_price": 1.00}


def _estimate(arms: list[str], regimes: list[int], jobs: int) -> dict:
    """Wall-clock estimate for the requested design, before committing to it."""
    per_pair = MEASURED_MINUTES["proposed"] + MEASURED_MINUTES["zero_context"]
    detail = {}
    serial_total = 0.0
    for arm in arms:
        cells = 2 * len(regimes)
        cpu_minutes = per_pair * len(regimes) * ARM_OVERHEAD[arm]
        serial_total += cpu_minutes
        detail[arm] = {
            "closed_loops": cells,
            "cpu_minutes": round(cpu_minutes, 1),
            "wall_minutes_at_requested_jobs": round(
                cpu_minutes / max(1, min(jobs, cells)), 1
            ),
        }
    wall = sum(d["wall_minutes_at_requested_jobs"] for d in detail.values())
    return {
        "arms": detail,
        "total_closed_loops": sum(d["closed_loops"] for d in detail.values()),
        "total_cpu_hours": round(serial_total / 60.0, 2),
        "total_wall_hours_at_requested_jobs": round(wall / 60.0, 2),
        "jobs": jobs,
        "basis": (
            "measured 35-d single-run times of 25.3 min (n_context=128) and "
            "14.4 min (n_context=0) from the published benchmark; the budgeted "
            "arm carries a 20 percent margin for its extra QP constraints"
        ),
    }


def _run_cell(job: tuple[str, str, str, int, Path, float]) -> dict:
    """Execute one (controller, regime) closed loop and write its native trace.

    Each cell is fully independent: its own config load, its own environment, a
    fixed seed, and a deterministic weather replay.  That is what makes the
    regime axis safe to run in parallel processes -- the same partitioning the
    published benchmark used -- without changing any result.
    """
    arm, child_name, label, regime, out_dir, horizon_days = job
    cfg = load_config((ROOT / child_name).resolve())
    cfg.run.horizon_days = horizon_days
    cfg.run.seed = FIXED_RUN_SEED
    started = time.time()
    print(f"[{arm}] {label} regime={regime} start", flush=True)
    try:
        ys, us, infos, met = R.run(
            cfg, regime_split="eval", regime_idx=regime, make_figures=False
        )
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        print(f"[{arm}] {label} regime={regime} FAILED: {exc}", flush=True)
        return {
            "row": {
                "label": label,
                "config": child_name,
                "seed": FIXED_RUN_SEED,
                "regime_idx": regime,
                "horizon_days": horizon_days,
                "status": "error",
                "error": str(exc),
            },
            "trace_row": None,
        }

    relative = Path("native_traces") / f"{label}__seed_0__regime_{regime}.npz"
    info = _write_native_trace(
        out_dir / relative, ys=ys, us=us, infos=infos, dt_seconds=DT_SECONDS
    )
    budget_violation = max(
        (item.co2_budget_violation_kg_m2 for item in infos), default=0.0
    )
    elapsed = time.time() - started
    print(
        f"[{arm}] {label} regime={regime} done in {elapsed / 60.0:.1f} min  "
        f"net={met['profit']:.4f} yield={met['yield']:.2f} "
        f"heat={met['heating_kwh']:.3f} co2={met['co2_kg']:.4f} "
        f"fallback={met['fallback_rate']:.2f}% "
        f"nonopt={met['solver_nonoptimal']:.2f}%",
        flush=True,
    )
    return {
        "row": {
            "label": label,
            "config": child_name,
            "seed": FIXED_RUN_SEED,
            "regime_idx": regime,
            "horizon_days": horizon_days,
            "status": "ok",
            "error": "",
            "co2_budget_violation_max_kg_m2": budget_violation,
            "wall_clock_seconds": elapsed,
            **{k: v for k, v in met.items()},
        },
        "trace_row": {
            "label": label,
            "config": child_name,
            "seed": FIXED_RUN_SEED,
            "regime_idx": regime,
            "horizon_days": horizon_days,
            "n_steps": info["n_steps"],
            # ROOT-relative so the energy analysis resolves it the same way it
            # resolves the published benchmark manifest.
            "trajectory_path": (out_dir / relative).relative_to(ROOT).as_posix(),
            "trajectory_sha256": info["sha256"],
        },
    }


def _run_arm(
    arm: str,
    regimes: list[int],
    out_root: Path,
    horizon_days: float,
    jobs: int = 1,
) -> Path:
    provenance = _validate_arm_derivation(arm)
    run_id = f"energy_revision_{arm}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = out_root / run_id
    (out_dir / "native_traces").mkdir(parents=True, exist_ok=True)

    cells = [
        (arm, child_name, label, regime, out_dir, horizon_days)
        for _, child_name, label in ARMS[arm]
        for regime in regimes
    ]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_run_cell, cells))
    else:
        results = [_run_cell(cell) for cell in cells]

    # Sort into a deterministic order so the bundle does not depend on the
    # completion order of parallel workers.
    order = {(label, regime): i for i, (_, _, label, regime, _, _) in enumerate(cells)}
    results.sort(key=lambda r: order[(r["row"]["label"], r["row"]["regime_idx"])])
    rows = [r["row"] for r in results]
    trace_rows = [r["trace_row"] for r in results if r["trace_row"] is not None]

    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "runs.csv", index=False)
    _write_native_trace_manifest(trace_rows, out_dir / "native_trace_manifest.csv")

    manifest = {
        "run_id": run_id,
        "arm": arm,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "design": (
            "one fixed recorded Koidra outdoor-weather replay crossed with fixed "
            "held-out simulated crop-response regimes; two matched controllers "
            "differing only in whether completed transitions are supplied"
        ),
        "controllers": [label for _, _, label in ARMS[arm]],
        "regime_idxs": regimes,
        "n_runs": int(len(runs)),
        "n_ok": int((runs.status == "ok").sum()) if len(runs) else 0,
        "horizon_days": horizon_days,
        "implementation_seed": FIXED_RUN_SEED,
        "seed_role": (
            "fixed implementation seed; the recorded-weather replay is "
            "deterministic and is not an independent replicate axis"
        ),
        "arm_specification": _arm_specification(arm),
        "arm_caveat": ARM_NOTES[arm],
        "config_derivation": provenance,
        "excluded_controllers": (
            "thermostat, PI-like, deterministic MPC, constraint-tightened MPC, "
            "and online ridge MPC are not re-run in this revision; the published "
            "seven-controller comparison is unchanged and is reported separately"
        ),
        "acceptance": _acceptance(runs),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"\n[{arm}] wrote {out_dir}")
    print(f"[{arm}] acceptance: {json.dumps(manifest['acceptance'])}")
    return out_dir


def _arm_specification(arm: str) -> dict:
    if arm == "equal_co2":
        return {
            "kind": "equal cycle-total CO2 budget",
            "co2_budget_kg_m2_per_cycle": EQUAL_CO2_BUDGET_KG_M2,
            "budget_window_hours": EQUAL_CO2_BUDGET_WINDOW_HOURS,
            "superseded_design": (
                "a 24-h rolling cap of 0.019135 kg m^-2 was run first and "
                "discarded: it constrains the rate, not the total, and left the "
                "adaptive controller using about 12 percent more total carbon "
                "than its comparator in 5/5 regimes"
            ),
            "budget_provenance": (
                "zero-context design-mean cycle total across five regimes in "
                "results/benchmarks/koidra_weather_no_effort_v1 "
                "(0.66972 kg m^-2 over 35 d); pre-specified before these runs; "
                "paired realised totals require post-run verification"
            ),
            "enforcement": (
                "rolling constraint inside every MPC QP against the "
                "environment's realised usage ledger; never action clipping"
            ),
        }
    ratio_old = benchmark_relative_price()
    ratio_new = electrified_relative_price(DEFAULT_CONFIG)
    return {
        "kind": "electrified heat-to-carbon relative price",
        "heat_price_multiplier": ELECTRIFIED_HEAT_MULTIPLIER,
        "co2_price_multiplier": ELECTRIFIED_CO2_MULTIPLIER,
        "anchor": "geometric",
        "target_ratio_change": round(ratio_new / ratio_old, 4),
        "relative_heat_carbon_price_kg_co2_per_kwh_thermal": {
            "historical_benchmark": round(ratio_old, 6),
            "electrified_new_york": round(ratio_new, 6),
        },
        "derived_by": (
            "modeling.energy_accounting."
            "price_multipliers_for_electrified_tariff(anchor='geometric')"
        ),
        "recomputed_now": {
            key: round(value, 4)
            for key, value in price_multipliers_for_electrified_tariff().items()
        },
    }


def _acceptance(runs: pd.DataFrame) -> dict:
    if runs.empty:
        return {"all_ok": False, "reason": "no runs recorded"}
    ok = runs[runs.status == "ok"]
    out = {
        "all_ok": bool(len(ok) == len(runs)),
        "n_runs": int(len(runs)),
        "n_ok": int(len(ok)),
    }
    for column in (
        "fallback_rate",
        "solver_nonoptimal",
        "co2_budget_violation_max_kg_m2",
    ):
        if column in ok:
            out[f"max_{column}"] = float(ok[column].max())
    # A budgeted arm that fell back frequently is not an adaptation result; it is
    # a feasibility result.  Surface it instead of averaging over it.
    out["clean_numerics"] = bool(
        out.get("max_fallback_rate", 0.0) == 0.0
        and out.get("max_solver_nonoptimal", 0.0) == 0.0
    )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=sorted(ARMS),
        default=sorted(ARMS),
        help="which matched-pair arms to run",
    )
    parser.add_argument(
        "--regime-idxs",
        default="0-4",
        help="held-out simulated crop-response regimes; formal arm uses 0-4",
    )
    parser.add_argument("--horizon-days", type=float, default=35.0)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help=(
            "closed loops to run in parallel processes. Cells are independent "
            "(own config, own environment, fixed seed, deterministic weather "
            "replay), so results do not depend on this value. 5 matches the "
            "regime axis and the partitioning the published benchmark used."
        ),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("results/benchmarks/energy_revision"),
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="print the wall-clock estimate for the requested design and exit",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="check config derivation and print the arm specifications, then exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    regimes = parse_seeds(args.regime_idxs)
    out_root = (ROOT / args.out_root).resolve()

    if args.estimate:
        print(json.dumps(_estimate(args.arms, regimes, args.jobs), indent=2))
        return []

    if args.validate_only:
        for arm in args.arms:
            provenance = _validate_arm_derivation(arm)
            print(f"\n=== {arm} ===")
            print(json.dumps(_arm_specification(arm), indent=2))
            for item in provenance:
                print(f"  {item['label']:32s} <- {item['canonical_config']}")
            print(f"  caveat: {ARM_NOTES[arm]}")
        print(
            f"\nderivation OK; a full invocation would run "
            f"{len(args.arms) * 2 * len(regimes)} closed loops"
        )
        return []

    out_dirs = [
        _run_arm(arm, regimes, out_root, args.horizon_days, jobs=args.jobs)
        for arm in args.arms
    ]
    print("\nnext step:")
    for path in out_dirs:
        rel = path.relative_to(ROOT).as_posix()
        print(f"  python scripts/analyze_energy_efficiency.py --primary-dir {rel}")
    return out_dirs


if __name__ == "__main__":
    main()
