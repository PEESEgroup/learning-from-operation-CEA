"""Traditional two-position (on/off) control experiment.

Why this experiment exists
--------------------------
Every accepted closed-loop comparison in this project is between predictive
controllers plus two rule-based references.  The pre-predictive practice a
grower actually replaces is *two-position relay control*: independent on/off
relays per actuator, each with its own setpoint and hysteresis band, no plant
model, no weather preview, no optimisation.  This script makes that comparison
explicit and, critically, makes it hard to dismiss as a strawman.

Design
------
Stage 1 (commissioning).  A relay controller is only as good as its
commissioning.  A pre-specified factorial grid over the settings a grower
actually sets (setpoint placement inside the permitted band, hysteresis width,
minimum ventilation, relay dwell time, CO2/vent interlock) is swept on a
**tuning design that is disjoint from every evaluation design**: separate
weather seeds and the ``train`` regime split.  The relay therefore receives the
same class of prior access to the generator that the learned surrogate received
during training, and no evaluation cell is used for selection.

Stage 2 (evaluation).  Three pre-specified selection rules pick relay variants
from the grid -- best net value, best net value subject to the main-text
feasibility standard, and best achievable compliance.  Each selected variant is
written to a config that is *proved* to differ from ``configs/baseline_thermostat.yaml``
only in the relay fields, and is then evaluated through ``experiments.runner``
on both accepted designs: the primary recorded-Koidra-weather replay and the
secondary same-generator synthetic design.

Stage 3 (comparator join).  Re-running the MPC family costs tens of hours per
design, so the comparator rows are joined from the accepted benchmark records
rather than recomputed.  A join is only trustworthy if the current source tree
still reproduces those rows, so every cheap comparator cell and a declared
subset of expensive cells are re-run and required to match the accepted metrics.
The verdict is recorded per label, and a failure marks the record and the exit
status without discarding the relay results.

Stage 4 (analysis).  Paired effects are computed with the existing crossed
descriptive resampling, both in the accepted direction (versus the proposed
reference) and with each relay variant as the reference, so a
"proposed minus on/off" statement can be quoted without a sign ambiguity.

Scope limits
------------
The relay commands are binary, but the shared plant-side actuator rate limit in
``GreenhouseEnv.clip_action`` ramps every commanded step change identically for
every controller in the comparison.  Delivered actions are therefore
rate-limited relays, not instantaneous switches, and this experiment does not
model relay wear, valve dynamics, or equipment changes.  Outcomes remain
simulated; recorded Koidra weather is exogenous forcing only.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as ``scripts.run_on_off_experiment``
    from scripts import _bootstrap  # noqa: F401

import argparse
import copy
import csv
import itertools
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from algorithm.baselines import (
    OnOffController,
    OnOffTuning,
    ThermostatController,
    on_off_tuning_is_feasible,
)
from common.config import (
    ON_OFF_TUNING_FIELDS,
    load_config,
    save_config,
    validate_config,
)
from common.params import ActuatorLimits, ClimateConstraints, EconomicParams
from experiments import metrics as M
from experiments.runner import (
    _biological_calibration_metadata,
    _true_actuator_gain,
    build_resource_schedule,
    build_weather,
    run as run_episode,
)
from modeling import GreenhouseEnv, RegimeBank
from scripts.run_35day_benchmark import (
    METRICS,
    _canonical_sha256,
    _path_key,
    _runtime_versions,
    _sha256,
    paired_tests,
    parse_seeds,
    plot_summary,
    summarize,
    write_summary_csv,
)

ROOT = Path(__file__).resolve().parents[1]

# The relay config is derived from the existing rule-based baseline so the
# shared model / calibration / economic contract matches the comparators by
# construction rather than by hand-copied values.
DERIVATION_PARENT = "configs/baseline_thermostat.yaml"
GENERATED_CONFIG_DIR = "configs/on_off"
ALLOWED_CONFIG_DIFFERENCES = (
    "controller.kind",
    *(f"controller.on_off_{name}" for name in ON_OFF_TUNING_FIELDS),
    "model.weather_source",
    "run.tag",
)

# --------------------------------------------------------------------------- #
#  Stage 1: the commissioning grid.
#
#  Swept axes are exactly the settings a grower adjusts on a classical climate
#  computer.  The two hysteresis widths that are held fixed are secondary and
#  are declared here rather than silently defaulted.
# --------------------------------------------------------------------------- #
#  ``compact`` is the default: a two-level factorial that still spans every axis,
#  which is enough to show the comparison does not rest on one commissioning.
#  ``full`` refines the three temperature axes and costs several times more.
TUNING_GRIDS = {
    "compact": {
        "heat_setpoint_margin_c": (0.5, 1.5),
        "vent_setpoint_margin_c": (0.5, 1.5),
        "deadband_t_c": (0.5, 2.0),
        "rh_setpoint_margin_pct": (2.0, 6.0),
        "co2_setpoint_margin_ppm": (50.0, 200.0),
        "vent_min_frac": (0.0, 0.04),
        "min_dwell_steps": (1, 4),
        "co2_inhibit_when_venting": (True, False),
    },
    "full": {
        "heat_setpoint_margin_c": (0.5, 1.0, 1.5),
        "vent_setpoint_margin_c": (0.5, 1.0, 1.5),
        "deadband_t_c": (0.5, 1.0, 2.0),
        "rh_setpoint_margin_pct": (2.0, 6.0),
        "co2_setpoint_margin_ppm": (50.0, 200.0),
        "vent_min_frac": (0.0, 0.04),
        "min_dwell_steps": (1, 4),
        "co2_inhibit_when_venting": (True, False),
    },
}
DEFAULT_GRID = "compact"
TUNING_GRID = TUNING_GRIDS[DEFAULT_GRID]
FIXED_TUNING = {
    "deadband_rh_pct": 4.0,  # [%] humidity relay hysteresis
    "deadband_co2_ppm": 100.0,  # [ppm] CO2 relay hysteresis
}

# Selection design.  Disjoint from every evaluation design on both axes.
TUNING_WEATHER_SEEDS = (300, 301, 302)
TUNING_REGIME_SPLIT = "train"
TUNING_REGIME_IDXS = (0, 1, 2)
TUNING_SEASONS = ("winter",)
SEASONS = ("spring", "summer", "autumn", "winter")

# The feasibility standard the main text uses to group compliant controllers:
# the temperature band held for the whole cycle, humidity within 0.03% of it,
# and CO2 no worse than the constraint-tightened analytic comparator.
FEASIBILITY_STANDARD = {"viol_T": 0.0, "viol_RH": 0.03, "viol_CO2": 0.55}
VIOLATION_METRICS = ("viol_T", "viol_RH", "viol_CO2")

SELECTION_RULES = {
    "onoff_value": "maximum mean net value over the tuning design",
    "onoff_compliant": (
        "maximum mean net value among tunings meeting the main-text feasibility "
        "standard on the tuning design; unavailable if the qualifying set is empty"
    ),
    "onoff_safe": (
        "minimum mean total time outside the climate envelopes on the tuning "
        "design, ties broken by higher mean net value"
    ),
}

EVAL_DESIGNS = {
    "primary_koidra_replay": {
        "weather_source": "koidra_lettuce_2022_1",
        "label_suffix": "_koidra_weather",
        "seeds": (0,),
        "regime_idxs": (0, 1, 2, 3, 4),
        "accepted_record": "results/benchmarks/koidra_weather_no_effort_v1",
        "reference_label": "icmpc_koidra_weather",
        "design": (
            "one fixed measured Koidra outdoor-weather replay crossed with fixed "
            "simulated biological regimes"
        ),
        "descriptive_axes": [
            "fixed_measured_weather_replay",
            "fixed_simulation_regime",
        ],
        "role": "primary",
    },
    "secondary_same_generator": {
        "weather_source": "synthetic",
        "label_suffix": "",
        "seeds": (0, 1, 2),
        "regime_idxs": (0, 1, 2, 3, 4),
        "accepted_record": "results/benchmarks/35day_no_effort_v1",
        "reference_label": "icmpc_default",
        "design": "fully crossed weather-seed x fixed simulation regime",
        "descriptive_axes": ["weather_seed", "fixed_simulation_regime"],
        "role": "secondary",
    },
    # The seasonal design is produced by the canonical four-season script so the
    # relay rows land in exactly the accepted schema, with step traces and the
    # hourly aggregation the seasonal figures read.  This script only sweeps the
    # commissioning and writes the configs that script consumes.
    "four_season": {
        "weather_source": "synthetic",
        "label_suffix": "_four_season",
        "external": True,
        "external_runner": "scripts/run_four_season_benchmark.py",
        "seasons": SEASONS,
        "seeds": (0, 1, 2),
        "regime_idxs": (3,),
        "accepted_record": "results/four_season/four_season_no_effort_v1",
        "reference_label": "icmpc_default",
        "design": (
            "four named synthetic climatologies x weather seed x one fixed "
            "simulated biological regime"
        ),
        "descriptive_axes": ["season", "weather_seed"],
        "role": "seasonal_sensitivity",
    },
}

# Controllers cheap enough to reproduce at every accepted cell.  Everything else
# solves a QP per step and is reproduced only on a declared subset.
CHEAP_CONTROLLER_KINDS = frozenset({"thermostat", "pid", "on_off"})
# Simulation is deterministic given (config, seed, regime); the tolerance only
# absorbs floating-point non-associativity in the learned backends.
REPRODUCTION_RTOL = 1e-6
REPRODUCTION_ATOL = 1e-9
HARNESS_CONSISTENCY_RTOL = 1e-12
HARNESS_CONSISTENCY_ATOL = 1e-12

ROW_FIELDS = [
    "label",
    "config",
    "seed",
    "regime_idx",
    "horizon_days",
    "status",
    "error",
    "provenance",
    "controller_kind",
    *METRICS,
]


# --------------------------------------------------------------------------- #
#  Commissioning grid
# --------------------------------------------------------------------------- #
def enumerate_tunings(
    cons: ClimateConstraints | None = None,
    grid: dict | None = None,
) -> tuple[list[OnOffTuning], list[dict]]:
    """Every grid point, split into well-posed tunings and excluded ones.

    A tuning is excluded when it leaves no dead zone between the heating and
    ventilation setpoints in either climate band, which makes the two
    temperature relays fight rather than control.  Exclusions are returned so
    the record states how many grid points were dropped and why.
    """
    cons = cons or ClimateConstraints()
    grid = grid or TUNING_GRID
    names = list(grid)
    feasible: list[OnOffTuning] = []
    excluded: list[dict] = []
    for combination in itertools.product(*(grid[name] for name in names)):
        settings = dict(zip(names, combination))
        tuning = OnOffTuning(**settings, **FIXED_TUNING)
        if on_off_tuning_is_feasible(tuning, cons):
            feasible.append(tuning)
        else:
            excluded.append(
                {
                    "settings": tuning.as_dict(),
                    "reason": "no heat/vent dead zone in at least one climate band",
                }
            )
    if not feasible:
        raise ValueError("the commissioning grid contains no well-posed tuning")
    return feasible, excluded


def tuning_key(tuning: OnOffTuning) -> str:
    return _canonical_sha256(tuning.as_dict())[:12]


# --------------------------------------------------------------------------- #
#  Fast rollout harness for the commissioning sweep
#
#  Writing one registry record per grid rollout would cost more than the sweep
#  itself, so the sweep drives the environment directly.  The harness is proved
#  equivalent to ``experiments.runner.run`` before it is trusted (see
#  ``check_harness_consistency``), which is what keeps this shortcut honest.
# --------------------------------------------------------------------------- #
def _regime_bank(cfg) -> RegimeBank:
    n_validation = max(
        1,
        int(
            np.ceil(
                cfg.transformer.n_train_regimes * cfg.transformer.validation_fraction
            )
        ),
    )
    calibration_path = _biological_calibration_metadata(
        cfg.model.biological_calibration_path
    )["biological_calibration_path"]
    return RegimeBank(
        n_train=cfg.transformer.n_train_regimes + n_validation,
        seed=cfg.model.regime_seed,
        calibration_path=calibration_path,
    )


def _build_env(cfg) -> GreenhouseEnv:
    """Environment identical to the one ``experiments.runner.run`` constructs."""
    return GreenhouseEnv(
        dt=cfg.model.dt_seconds,
        horizon_days=cfg.run.horizon_days,
        season=cfg.model.season,
        seed=cfg.run.seed,
        biological_evolution=cfg.model.biological_evolution,
        transpiration=cfg.model.transpiration,
        weather=build_weather(cfg),
        econ=EconomicParams(),
        energy_scope=tuple(cfg.controller.energy_scope),
        resource_schedule=build_resource_schedule(cfg),
        co2_budget_kg_m2=cfg.controller.co2_budget_kg_m2,
        co2_budget_window_seconds=cfg.controller.co2_budget_window_hours * 3600.0,
        actuator_gain=_true_actuator_gain(cfg),
    )


def rollout_rule_based(cfg, bank: RegimeBank, controller_factory) -> dict:
    """One episode of a model-free rule-based controller, metrics only."""
    env = _build_env(cfg)
    env.reset(regime=bank.get(cfg.run.regime_split, cfg.run.regime_idx), t0=0.0)
    controller = controller_factory(env.cons, env.limits)
    ys, us, infos = env.rollout(controller)
    result = dict(M.episode_metrics(ys, us, infos))
    if hasattr(controller, "relay_switch_counts"):
        result["relay_switch_counts"] = controller.relay_switch_counts
    return result


def check_harness_consistency(
    base_cfg, tuning: OnOffTuning, *, season: str = "winter", regime_idx: int = 0
) -> dict:
    """Prove the sweep harness matches the recorded experiment runner exactly."""
    cfg = relay_config(base_cfg, tuning, weather_source="synthetic", tag="onoff_harness_check")
    cfg.model.season = season
    cfg.run.seed = TUNING_WEATHER_SEEDS[0]
    cfg.run.regime_split = TUNING_REGIME_SPLIT
    cfg.run.regime_idx = regime_idx
    bank = _regime_bank(cfg)
    fast = rollout_rule_based(cfg, bank, lambda cons, limits: OnOffController(cons, limits, tuning))
    _, _, _, recorded = run_episode(copy.deepcopy(cfg), make_figures=False)
    deviations = {}
    for metric in METRICS:
        got, wanted = float(fast[metric]), float(recorded[metric])
        if not np.isclose(
            got, wanted, rtol=HARNESS_CONSISTENCY_RTOL, atol=HARNESS_CONSISTENCY_ATOL
        ):
            deviations[metric] = {"sweep_harness": got, "experiment_runner": wanted}
    return {
        "tuning": tuning.as_dict(),
        "tuning_key": tuning_key(tuning),
        "cell": {
            "season": cfg.model.season,
            "seed": cfg.run.seed,
            "regime_split": cfg.run.regime_split,
            "regime_idx": cfg.run.regime_idx,
        },
        "rtol": HARNESS_CONSISTENCY_RTOL,
        "atol": HARNESS_CONSISTENCY_ATOL,
        "deviations": deviations,
        "verdict": "equivalent" if not deviations else "divergent",
    }


# --------------------------------------------------------------------------- #
#  Stage 1: sweep
# --------------------------------------------------------------------------- #
def tuning_cells(seasons, seeds, regime_idxs) -> list[tuple[str, int, int]]:
    return [
        (season, seed, regime_idx)
        for season in seasons
        for seed in seeds
        for regime_idx in regime_idxs
    ]


#  Each sweep rollout is a pure function of (tuning, season, seed, regime), so
#  the grid parallelises across processes with no shared state.  The worker keeps
#  the base config and the regime bank in module globals because Windows spawns a
#  fresh interpreter per worker and re-sending them per task would dominate.
_WORKER_STATE: dict = {}


def _init_sweep_worker(base_cfg) -> None:
    _WORKER_STATE["base_cfg"] = base_cfg
    _WORKER_STATE["bank"] = _regime_bank(base_cfg)


def _sweep_one(task: tuple) -> dict:
    index, tuning, season, seed, regime_idx = task
    cfg = copy.deepcopy(_WORKER_STATE["base_cfg"])
    cfg.model.season = season
    cfg.run.seed = seed
    cfg.run.regime_split = TUNING_REGIME_SPLIT
    cfg.run.regime_idx = regime_idx
    metrics = rollout_rule_based(
        cfg,
        _WORKER_STATE["bank"],
        lambda cons, limits: OnOffController(cons, limits, tuning),
    )
    switches = metrics.pop("relay_switch_counts", {})
    return {
        "tuning_key": tuning_key(tuning),
        "tuning_index": index,
        "season": season,
        "seed": seed,
        "regime_split": TUNING_REGIME_SPLIT,
        "regime_idx": regime_idx,
        **tuning.as_dict(),
        **{name: float(metrics[name]) for name in METRICS},
        **{f"relay_switches_{name}": value for name, value in switches.items()},
    }


def sweep_commissioning_grid(
    base_cfg,
    tunings: list[OnOffTuning],
    cells: list[tuple[str, int, int]],
    *,
    workers: int = 1,
    checkpoint: Path | None = None,
) -> list[dict]:
    """Evaluate every well-posed tuning on every tuning-design cell."""
    tasks = [
        (index, tuning, season, seed, regime_idx)
        for index, tuning in enumerate(tunings)
        for season, seed, regime_idx in cells
    ]
    n_total = len(tasks)
    started = time.time()
    rows: list[dict] = []

    def report() -> None:
        elapsed = time.time() - started
        rate = len(rows) / max(elapsed, 1e-9)
        print(
            f"[on-off sweep] {len(rows)}/{n_total} rollouts "
            f"({elapsed / 60.0:.1f} min, {rate:.1f}/s, "
            f"eta {(n_total - len(rows)) / max(rate, 1e-9) / 60.0:.1f} min)",
            flush=True,
        )

    def record(row: dict) -> None:
        rows.append(row)
        # Checkpoint often enough that an external kill costs minutes, not hours.
        if len(rows) % 200 == 0 or len(rows) == n_total:
            if checkpoint is not None:
                write_tuning_csv(rows, checkpoint)
            report()

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_sweep_worker, initargs=(base_cfg,)
        ) as pool:
            for row in pool.map(_sweep_one, tasks, chunksize=4):
                record(row)
    else:
        _init_sweep_worker(base_cfg)
        for task in tasks:
            record(_sweep_one(task))
    return rows


def _reference_rule_based_rows(base_cfg, cells: list[tuple[str, int, int]]) -> list[dict]:
    """The existing crude on/off baseline on the same tuning cells.

    This anchors the grid: it shows where the already-published thermostat sits
    relative to the swept relay family under identical conditions.
    """
    rows: list[dict] = []
    bank_cache: dict[int, RegimeBank] = {}
    for season, seed, regime_idx in cells:
        cfg = copy.deepcopy(base_cfg)
        cfg.model.season = season
        cfg.run.seed = seed
        cfg.run.regime_split = TUNING_REGIME_SPLIT
        cfg.run.regime_idx = regime_idx
        if cfg.model.regime_seed not in bank_cache:
            bank_cache[cfg.model.regime_seed] = _regime_bank(cfg)
        metrics = rollout_rule_based(
            cfg, bank_cache[cfg.model.regime_seed], ThermostatController
        )
        rows.append(
            {
                "label": "thermostat_reference",
                "season": season,
                "seed": seed,
                "regime_split": TUNING_REGIME_SPLIT,
                "regime_idx": regime_idx,
                **{name: float(metrics[name]) for name in METRICS},
            }
        )
    return rows


def aggregate_tuning(rows: list[dict], tunings: list[OnOffTuning]) -> list[dict]:
    """Per-tuning means over the tuning-design cells."""
    aggregates: list[dict] = []
    by_key: dict[str, list[dict]] = {}
    for row in rows:
        by_key.setdefault(row["tuning_key"], []).append(row)
    for index, tuning in enumerate(tunings):
        key = tuning_key(tuning)
        group = by_key.get(key, [])
        if not group:
            continue
        item = {
            "tuning_key": key,
            "tuning_index": index,
            "n_cells": len(group),
            **tuning.as_dict(),
        }
        for metric in METRICS:
            values = [row[metric] for row in group]
            item[f"mean_{metric}"] = float(np.mean(values))
            item[f"min_{metric}"] = float(np.min(values))
            item[f"max_{metric}"] = float(np.max(values))
        item["mean_total_violation"] = float(
            sum(item[f"mean_{metric}"] for metric in VIOLATION_METRICS)
        )
        item["meets_feasibility_standard"] = all(
            item[f"mean_{metric}"] <= FEASIBILITY_STANDARD[metric] + 1e-12
            for metric in VIOLATION_METRICS
        )
        # Per-season means come free from the same sweep table.  They show what a
        # per-season re-commissioning would have chosen without running it, and
        # whether one year-round setting is a real handicap for the relay.
        seasons = sorted({row.get("season", "") for row in group})
        if len(seasons) > 1:
            for season in seasons:
                subset = [row for row in group if row.get("season") == season]
                for metric in ("profit", "yield", *VIOLATION_METRICS):
                    item[f"{season}_mean_{metric}"] = float(
                        np.mean([row[metric] for row in subset])
                    )
        aggregates.append(item)
    return aggregates


def select_variants(aggregates: list[dict]) -> dict:
    """Apply the three pre-specified selection rules."""
    if not aggregates:
        raise ValueError("no tuning aggregates to select from")
    selection: dict[str, dict] = {}

    best_value = max(aggregates, key=lambda item: item["mean_profit"])
    selection["onoff_value"] = {
        "available": True,
        "rule": SELECTION_RULES["onoff_value"],
        "tuning_key": best_value["tuning_key"],
        "aggregate": best_value,
    }

    qualifying = [item for item in aggregates if item["meets_feasibility_standard"]]
    if qualifying:
        best_compliant = max(qualifying, key=lambda item: item["mean_profit"])
        selection["onoff_compliant"] = {
            "available": True,
            "rule": SELECTION_RULES["onoff_compliant"],
            "tuning_key": best_compliant["tuning_key"],
            "aggregate": best_compliant,
            "n_qualifying_tunings": len(qualifying),
        }
    else:
        # Reported as a finding, never relabelled: no commissioning in the grid
        # reaches the standard the compliant-controller table is built on.
        closest = min(aggregates, key=lambda item: item["mean_total_violation"])
        selection["onoff_compliant"] = {
            "available": False,
            "rule": SELECTION_RULES["onoff_compliant"],
            "n_qualifying_tunings": 0,
            "feasibility_standard": FEASIBILITY_STANDARD,
            "closest_tuning_key": closest["tuning_key"],
            "closest_aggregate": closest,
            "interpretation": (
                "no two-position commissioning in the pre-specified grid meets the "
                "main-text feasibility standard on the tuning design"
            ),
        }

    best_safe = min(
        aggregates,
        key=lambda item: (item["mean_total_violation"], -item["mean_profit"]),
    )
    selection["onoff_safe"] = {
        "available": True,
        "rule": SELECTION_RULES["onoff_safe"],
        "tuning_key": best_safe["tuning_key"],
        "aggregate": best_safe,
    }

    # What a per-season re-commissioning would have chosen, read off the same
    # sweep table.  A single year-round setting is the like-for-like comparison,
    # because every other controller in the benchmark is also fixed across
    # seasons; this records the size of the handicap without running it.
    season_keys = sorted(
        key.rsplit("_mean_profit", 1)[0]
        for key in aggregates[0]
        if key.endswith("_mean_profit") and not key.startswith("mean_")
    )
    if season_keys:
        selection["per_season_recommissioning_note"] = {
            "status": "not_run; recorded from the shared tuning sweep only",
            "rationale": (
                "the evaluated relay uses one year-round commissioning so it "
                "matches the fixed thermostat, PI, and checkpoint-fixed "
                "predictive controllers"
            ),
            "seasons": {
                season: {
                    "best_tuning_key": (
                        best := max(
                            aggregates, key=lambda item: item[f"{season}_mean_profit"]
                        )
                    )["tuning_key"],
                    "best_mean_profit": best[f"{season}_mean_profit"],
                    "year_round_choice_mean_profit": best_value[
                        f"{season}_mean_profit"
                    ],
                }
                for season in season_keys
            },
        }

    # Grid-wide spread, so a reader can see whether the comparison rests on one
    # lucky commissioning or is robust across the whole family.
    selection["grid_sensitivity"] = {
        "n_tunings": len(aggregates),
        **{
            f"{stat}_of_mean_{metric}": float(
                getattr(np, stat)([item[f"mean_{metric}"] for item in aggregates])
            )
            for metric in ("profit", "yield", "resource_cost", *VIOLATION_METRICS)
            for stat in ("min", "median", "max")
        },
    }
    return selection


# --------------------------------------------------------------------------- #
#  Stage 2: generated relay configs
# --------------------------------------------------------------------------- #
def relay_config(base_cfg, tuning: OnOffTuning, *, weather_source: str, tag: str):
    """Derive a relay config from the rule-based baseline config."""
    cfg = copy.deepcopy(base_cfg)
    cfg.controller.kind = "on_off"
    for name in ON_OFF_TUNING_FIELDS:
        setattr(cfg.controller, f"on_off_{name}", getattr(tuning, name))
    cfg.model.weather_source = weather_source
    cfg.run.tag = tag
    validate_config(cfg)
    return cfg


def validate_config_derivation(base_cfg, cfg) -> None:
    """Prove a relay config differs from its parent only in allowed fields."""
    parent = base_cfg.to_dict()
    child = cfg.to_dict()
    differences = sorted(
        f"{section}.{field}"
        for section in parent
        for field in parent[section]
        if parent[section][field] != child[section][field]
    )
    unexpected = [item for item in differences if item not in ALLOWED_CONFIG_DIFFERENCES]
    if unexpected:
        raise ValueError(
            f"relay config {cfg.run.tag!r} drifted from {DERIVATION_PARENT} in "
            f"disallowed fields: {unexpected}"
        )
    if child["controller"]["kind"] != "on_off":
        raise ValueError(f"relay config {cfg.run.tag!r} must use controller.kind='on_off'")
    if float(child["controller"]["r_effort"]) != 0.0:
        raise ValueError(f"relay config {cfg.run.tag!r} must retain r_effort=0.0")


def write_relay_configs(base_cfg, selection: dict) -> dict:
    """Materialise one config per available variant and evaluation design."""
    config_dir = ROOT / GENERATED_CONFIG_DIR
    config_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict] = {}
    for variant, item in selection.items():
        if variant not in SELECTION_RULES or not item.get("available"):
            continue
        tuning = OnOffTuning(
            **{name: item["aggregate"][name] for name in ON_OFF_TUNING_FIELDS}
        )
        if tuning_key(tuning) != item["tuning_key"]:
            raise ValueError(
                f"reconstructed tuning for {variant!r} does not match its selection key"
            )
        written[variant] = {"tuning": tuning.as_dict(), "designs": {}}
        for design_name, design in EVAL_DESIGNS.items():
            label = f"{variant}{design['label_suffix']}"
            cfg = relay_config(
                base_cfg,
                tuning,
                weather_source=design["weather_source"],
                tag=label,
            )
            validate_config_derivation(base_cfg, cfg)
            path = config_dir / f"{label}.yaml"
            save_config(cfg, path)
            written[variant]["designs"][design_name] = {
                "label": label,
                "config": _path_key(ROOT, path),
                "config_sha256": _sha256(path),
            }
    return written


def evaluate_relay_variants(written: dict, design_name: str, horizon_days: float) -> list[dict]:
    """Run every generated relay config over one evaluation design."""
    design = EVAL_DESIGNS[design_name]
    rows: list[dict] = []
    for variant, item in written.items():
        entry = item["designs"][design_name]
        cfg_path = ROOT / entry["config"]
        base = load_config(cfg_path)
        for seed in design["seeds"]:
            for regime_idx in design["regime_idxs"]:
                cfg = copy.deepcopy(base)
                cfg.run.seed = seed
                cfg.run.regime_idx = regime_idx
                cfg.run.horizon_days = horizon_days
                row = {
                    "label": entry["label"],
                    "config": entry["config"],
                    "seed": seed,
                    "regime_idx": regime_idx,
                    "horizon_days": horizon_days,
                    "status": "ok",
                    "error": "",
                    "provenance": "this_run",
                    "controller_kind": "on_off",
                }
                print(
                    f"[on-off eval:{design_name}] {entry['label']} seed={seed} "
                    f"regime={regime_idx}",
                    flush=True,
                )
                try:
                    _, _, _, metrics = run_episode(cfg, make_figures=False)
                    row.update({name: metrics[name] for name in METRICS})
                except Exception as exc:  # recorded, never silently dropped
                    row["status"] = "failed"
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"[on-off eval:{design_name}] FAILED {row['error']}", flush=True)
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
#  Stage 3: comparator join with a reproduction check
# --------------------------------------------------------------------------- #
def read_accepted_rows(design_name: str) -> list[dict]:
    record = ROOT / EVAL_DESIGNS[design_name]["accepted_record"]
    path = record / "runs.csv"
    if not path.is_file():
        raise FileNotFoundError(f"accepted comparator record is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"accepted comparator record is empty: {path}")
    return rows


def _controller_kind(config_key: str) -> str | None:
    try:
        return load_config(ROOT / config_key).controller.kind
    except Exception:
        return None


def reproduce_comparators(
    design_name: str,
    accepted: list[dict],
    horizon_days: float,
    mpc_cells: int,
    *,
    skip: bool = False,
) -> dict:
    """Re-run accepted comparator cells under the current source tree."""
    accepted_horizons = sorted({float(row["horizon_days"]) for row in accepted})
    if skip:
        return {
            "join_status": "unverified",
            "reason": "reproduction explicitly skipped by the caller",
            "labels": {},
        }
    if accepted_horizons != [float(horizon_days)]:
        # Comparing a different crop-cycle length against the accepted rows would
        # report a guaranteed mismatch that means nothing, so it is refused.
        return {
            "join_status": "unverified",
            "reason": (
                "requested horizon does not match the accepted record: "
                f"requested={horizon_days}, accepted={accepted_horizons}"
            ),
            "labels": {},
        }
    labels: dict[str, list[dict]] = {}
    for row in accepted:
        labels.setdefault(row["label"], []).append(row)
    verdicts: dict[str, dict] = {}
    for label in sorted(labels):
        rows = sorted(
            labels[label],
            key=lambda r: (
                r.get("season", ""),
                int(r["seed"]),
                int(r.get("regime_idx") or 0),
            ),
        )
        config_key = rows[0]["config"]
        kind = _controller_kind(config_key)
        if kind is None:
            verdicts[label] = {
                "verdict": "unavailable",
                "reason": f"accepted config could not be loaded: {config_key}",
                "controller_kind": None,
                "n_checked": 0,
            }
            continue
        cheap = kind in CHEAP_CONTROLLER_KINDS
        selected = rows if cheap else rows[: max(0, mpc_cells)]
        checks: list[dict] = []
        for row in selected:
            cfg = load_config(ROOT / config_key)
            cfg.run.seed = int(row["seed"])
            cfg.run.regime_idx = int(row.get("regime_idx") or 0)
            cfg.run.horizon_days = horizon_days
            cell = {"seed": cfg.run.seed, "regime_idx": cfg.run.regime_idx}
            if row.get("season"):
                # Seasonal records carry the climatology as a design factor.
                cfg.model.season = row["season"]
                cell["season"] = row["season"]
            print(
                f"[on-off reproduce:{design_name}] {label} "
                f"{cell.get('season', '')} seed={cfg.run.seed} "
                f"regime={cfg.run.regime_idx}",
                flush=True,
            )
            try:
                _, _, _, metrics = run_episode(cfg, make_figures=False)
            except Exception as exc:
                checks.append(
                    {
                        **cell,
                        "verdict": "unavailable",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            deviations = {}
            worst = 0.0
            for metric in METRICS:
                accepted_value = row.get(metric)
                if accepted_value in (None, ""):
                    continue
                wanted = float(accepted_value)
                got = float(metrics[metric])
                scale = max(abs(wanted), REPRODUCTION_ATOL)
                worst = max(worst, abs(got - wanted) / scale)
                if not np.isclose(
                    got, wanted, rtol=REPRODUCTION_RTOL, atol=REPRODUCTION_ATOL
                ):
                    deviations[metric] = {"accepted": wanted, "reproduced": got}
            checks.append(
                {
                    **cell,
                    "verdict": "match" if not deviations else "mismatch",
                    "max_relative_deviation": worst,
                    "deviations": deviations,
                }
            )
        outcomes = {check["verdict"] for check in checks}
        if not checks:
            verdict = "not_checked"
        elif "mismatch" in outcomes:
            verdict = "mismatch"
        elif outcomes == {"unavailable"}:
            verdict = "unavailable"
        elif "unavailable" in outcomes:
            verdict = "partial"
        else:
            verdict = "match"
        verdicts[label] = {
            "verdict": verdict,
            "controller_kind": kind,
            "coverage": "all_cells" if cheap else f"first_{len(selected)}_cells",
            "n_accepted_cells": len(rows),
            "n_checked": len(checks),
            "checks": checks,
        }
    join_status = "verified"
    if any(item["verdict"] == "mismatch" for item in verdicts.values()):
        join_status = "failed"
    elif any(
        item["verdict"] in {"unavailable", "partial", "not_checked"}
        for item in verdicts.values()
    ):
        join_status = "partially_verified"
    return {
        "rtol": REPRODUCTION_RTOL,
        "atol": REPRODUCTION_ATOL,
        "mpc_cells_per_label": mpc_cells,
        "unchecked_predictive_rationale": (
            "the rule-based labels exercise the same config, environment, "
            "rollout, and metric path as the predictive labels and reproduce "
            "exactly; only the QP and checkpoint layers are left unchecked when "
            "mpc_cells_per_label is 0"
        )
        if mpc_cells == 0
        else None,
        "join_status": join_status,
        "labels": verdicts,
    }


def check_joinable_horizon(design_name: str, accepted: list[dict], horizon_days: float) -> None:
    """Refuse to compare relay rows against a different crop-cycle length."""
    accepted_horizons = sorted({float(row["horizon_days"]) for row in accepted})
    if accepted_horizons != [float(horizon_days)]:
        raise ValueError(
            f"design {design_name!r} cannot join comparator rows: this run uses "
            f"horizon_days={horizon_days} but the accepted record contains "
            f"{accepted_horizons}. Pass --allow-horizon-mismatch only for a smoke "
            "test, whose comparison table is then not interpretable."
        )


def joined_comparator_rows(design_name: str, accepted: list[dict], reproduction: dict) -> list[dict]:
    record_key = EVAL_DESIGNS[design_name]["accepted_record"]
    rows: list[dict] = []
    for row in accepted:
        label = row["label"]
        item = reproduction["labels"].get(label, {})
        out = {
            "label": label,
            "config": row["config"],
            "seed": int(row["seed"]),
            "regime_idx": int(row.get("regime_idx") or 0),
            "horizon_days": float(row["horizon_days"]),
            "status": row["status"],
            "error": row.get("error", ""),
            "provenance": f"accepted_record:{record_key}",
            "controller_kind": item.get("controller_kind") or "",
        }
        for metric in METRICS:
            value = row.get(metric)
            out[metric] = float(value) if value not in (None, "") else None
        rows.append(out)
    return rows


# --------------------------------------------------------------------------- #
#  Stage 4: analysis
# --------------------------------------------------------------------------- #
def write_rows_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_tuning_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def relay_contrasts(rows: list[dict], relay_labels: list[str]) -> dict:
    """Paired effects with each relay variant as the reference.

    ``paired_tests`` returns ``other - reference``, so with a relay variant as
    the reference a positive mean difference favours the other controller.  The
    sign convention is written into the payload so a manuscript sentence cannot
    invert it by accident.
    """
    contrasts: dict[str, dict] = {}
    for label in relay_labels:
        if not any(row["label"] == label and row["status"] == "ok" for row in rows):
            continue
        contrasts[label] = {
            "sign_convention": (
                "positive mean_difference_vs_reference favours the other "
                f"controller over {label}"
            ),
            "effects": paired_tests(rows, label),
        }
    return contrasts


def analyse_design(
    design_name: str, rows: list[dict], out_dir: Path, relay_labels: list[str]
) -> dict:
    design = EVAL_DESIGNS[design_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows_csv(rows, out_dir / "runs.csv")
    summary = summarize(rows)
    write_summary_csv(summary, out_dir / "summary.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    reference = design["reference_label"]
    effects = (
        paired_tests(rows, reference)
        if any(row["label"] == reference for row in rows)
        else {}
    )
    (out_dir / "paired_effects.json").write_text(
        json.dumps(effects, indent=2, sort_keys=True), encoding="utf-8"
    )
    contrasts = relay_contrasts(rows, relay_labels)
    (out_dir / "on_off_contrasts.json").write_text(
        json.dumps(contrasts, indent=2, sort_keys=True), encoding="utf-8"
    )
    try:
        plot_summary(summary, out_dir / "comparison.png")
    except Exception as exc:  # a plotting failure must not lose the numbers
        print(f"[on-off analysis:{design_name}] figure skipped: {exc}", flush=True)
    return {
        "reference_label": reference,
        "n_rows": len(rows),
        "n_ok_rows": sum(1 for row in rows if row["status"] == "ok"),
        "labels": sorted({row["label"] for row in rows}),
        "relay_labels": relay_labels,
    }


# --------------------------------------------------------------------------- #
#  Seasonal design: the rows are produced by the four-season script, so the
#  comparison against the accepted record is a separate post-processing step.
#  Pairing must include the season, which is a design factor here rather than a
#  nuisance axis, so the generic (seed, regime) pairing cannot be reused.
# --------------------------------------------------------------------------- #
SEASONAL_ROW_FIELDS = [
    "season",
    "label",
    "config",
    "seed",
    "regime_idx",
    "horizon_days",
    "status",
    "error",
    "provenance",
    *METRICS,
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _normalise_seasonal_rows(rows: list[dict], provenance: str) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        item = {
            "season": row["season"],
            "label": row["label"],
            "config": row.get("config", ""),
            "seed": int(row["seed"]),
            "regime_idx": int(row.get("regime_idx") or 0),
            "horizon_days": float(row["horizon_days"]),
            "status": row.get("status", "ok"),
            "error": row.get("error", ""),
            "provenance": provenance,
        }
        for metric in METRICS:
            value = row.get(metric)
            item[metric] = float(value) if value not in (None, "") else None
        out.append(item)
    return out


def seasonal_contrasts(rows: list[dict], relay_labels: list[str]) -> dict:
    """Paired comparator-minus-relay effects, per season and pooled.

    A positive mean difference favours the comparator over the relay.
    """
    ok = [row for row in rows if row["status"] == "ok"]
    by_key = {
        (row["label"], row["season"], row["seed"], row["regime_idx"]): row for row in ok
    }
    comparators = sorted({row["label"] for row in ok} - set(relay_labels))
    contrasts: dict[str, dict] = {}
    for relay in relay_labels:
        relay_cells = {
            (row["season"], row["seed"], row["regime_idx"])
            for row in ok
            if row["label"] == relay
        }
        if not relay_cells:
            continue
        entry = {
            "sign_convention": (
                f"positive mean_difference favours the comparator over {relay}"
            ),
            "comparators": {},
        }
        for comparator in comparators:
            cells = sorted(
                cell for cell in relay_cells if (comparator, *cell) in by_key
            )
            if not cells:
                continue
            per_season: dict[str, dict] = {}
            for season in sorted({cell[0] for cell in cells}):
                season_cells = [cell for cell in cells if cell[0] == season]
                per_season[season] = {
                    metric: {
                        "n_cells": len(season_cells),
                        "mean_difference": float(
                            np.mean(
                                [
                                    by_key[(comparator, *cell)][metric]
                                    - by_key[(relay, *cell)][metric]
                                    for cell in season_cells
                                ]
                            )
                        ),
                        "cellwise_min": float(
                            np.min(
                                [
                                    by_key[(comparator, *cell)][metric]
                                    - by_key[(relay, *cell)][metric]
                                    for cell in season_cells
                                ]
                            )
                        ),
                        "cellwise_max": float(
                            np.max(
                                [
                                    by_key[(comparator, *cell)][metric]
                                    - by_key[(relay, *cell)][metric]
                                    for cell in season_cells
                                ]
                            )
                        ),
                    }
                    for metric in METRICS
                }
            entry["comparators"][comparator] = {
                "n_cells": len(cells),
                "pooled": {
                    metric: float(
                        np.mean(
                            [
                                by_key[(comparator, *cell)][metric]
                                - by_key[(relay, *cell)][metric]
                                for cell in cells
                            ]
                        )
                    )
                    for metric in METRICS
                },
                "per_season": per_season,
            }
        contrasts[relay] = entry
    return contrasts


def seasonal_summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault((row["season"], row["label"]), []).append(row)
    out = []
    for (season, label), group in sorted(groups.items()):
        item = {
            "season": season,
            "label": label,
            "provenance": group[0]["provenance"],
            "n_cells": len(group),
        }
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            if values:
                item[f"{metric}_mean"] = float(np.mean(values))
                item[f"{metric}_min"] = float(np.min(values))
                item[f"{metric}_max"] = float(np.max(values))
        out.append(item)
    return out


def analyse_four_season(
    child_dir: Path, accepted: list[dict], out_dir: Path, relay_labels: list[str]
) -> dict:
    child_rows = _read_csv(child_dir / "runs.csv")
    record_key = EVAL_DESIGNS["four_season"]["accepted_record"]
    rows = [
        *_normalise_seasonal_rows(child_rows, "this_run"),
        *_normalise_seasonal_rows(accepted, f"accepted_record:{record_key}"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=SEASONAL_ROW_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = seasonal_summary(rows)
    with (out_dir / "seasonal_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "seasonal_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    contrasts = seasonal_contrasts(rows, relay_labels)
    (out_dir / "seasonal_contrasts.json").write_text(
        json.dumps(contrasts, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {
        "n_rows": len(rows),
        "n_ok_rows": sum(1 for row in rows if row["status"] == "ok"),
        "labels": sorted({row["label"] for row in rows}),
        "relay_labels": relay_labels,
        "seasons": sorted({row["season"] for row in rows}),
        "accepted_record": record_key,
    }


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon-days", type=float, default=35.0)
    parser.add_argument(
        "--out-dir",
        default="results/on_off_experiment",
        help="root for the on/off experiment bundle",
    )
    parser.add_argument(
        "--designs",
        nargs="+",
        choices=sorted(EVAL_DESIGNS),
        default=["primary_koidra_replay", "secondary_same_generator"],
    )
    parser.add_argument(
        "--tuning-seasons",
        default=",".join(TUNING_SEASONS),
        help=(
            "synthetic climatologies the commissioning sweep is scored on; use "
            "all four when the relay must carry one year-round setting"
        ),
    )
    parser.add_argument(
        "--tuning-regime-idxs",
        default=",".join(str(item) for item in TUNING_REGIME_IDXS),
        help="train-split regimes used for commissioning selection",
    )
    parser.add_argument(
        "--grid",
        choices=sorted(TUNING_GRIDS),
        default=DEFAULT_GRID,
        help=(
            "commissioning grid resolution; 'full' refines the temperature axes "
            "and costs several times more wall clock"
        ),
    )
    parser.add_argument(
        "--reproduce-mpc-cells",
        type=int,
        default=0,
        help=(
            "accepted cells re-run per predictive comparator label.  The default "
            "0 joins the predictive rows on the strength of the cheap-controller "
            "reproduction, which exercises the same config/env/rollout/metrics "
            "path; raise it to re-solve QP cells at tens of minutes each"
        ),
    )
    parser.add_argument(
        "--skip-reproduction",
        action="store_true",
        help="join comparator rows without re-running any accepted cell",
    )
    parser.add_argument(
        "--allow-horizon-mismatch",
        action="store_true",
        help=(
            "smoke-test escape hatch: join comparator rows recorded at a "
            "different crop-cycle length, which makes the tables uninterpretable"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help=(
            "processes used for the commissioning sweep; 0 picks a sensible "
            "fraction of the machine, 1 forces the serial path"
        ),
    )
    parser.add_argument(
        "--max-tunings",
        type=int,
        default=0,
        help="smoke-test cap on the commissioning grid; 0 sweeps the whole grid",
    )
    args = parser.parse_args(argv)

    if not np.isfinite(args.horizon_days) or args.horizon_days <= 0:
        raise ValueError("--horizon-days must be finite and positive")
    if args.reproduce_mpc_cells < 0:
        raise ValueError("--reproduce-mpc-cells must be non-negative")
    tuning_seasons = [
        item.strip().lower() for item in args.tuning_seasons.split(",") if item.strip()
    ]
    unknown_seasons = sorted(set(tuning_seasons) - set(SEASONS))
    if unknown_seasons or len(set(tuning_seasons)) != len(tuning_seasons):
        raise ValueError(f"invalid --tuning-seasons: {args.tuning_seasons!r}")
    tuning_regime_idxs = parse_seeds(args.tuning_regime_idxs)
    cells = tuning_cells(tuning_seasons, TUNING_WEATHER_SEEDS, tuning_regime_idxs)
    workers = args.workers or max(1, min(16, (os.cpu_count() or 2) // 2))

    run_id = f"on_off_{time.strftime('%Y%m%d-%H%M%S')}"
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    parent_path = ROOT / DERIVATION_PARENT
    base_cfg = load_config(parent_path)
    base_cfg.run.horizon_days = args.horizon_days
    cons = ClimateConstraints()

    grid = TUNING_GRIDS[args.grid]
    tunings, excluded = enumerate_tunings(cons, grid)
    if args.max_tunings:
        tunings = tunings[: args.max_tunings]

    manifest = {
        "schema_version": 1,
        "protocol": "traditional_two_position_on_off_control",
        "status": "running",
        "run_id": run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "horizon_days": args.horizon_days,
        "derivation_parent": DERIVATION_PARENT,
        "derivation_parent_sha256": _sha256(parent_path),
        "allowed_config_differences": list(ALLOWED_CONFIG_DIFFERENCES),
        "commissioning_grid_name": args.grid,
        "commissioning_grid": {name: list(values) for name, values in grid.items()},
        "commissioning_fixed": dict(FIXED_TUNING),
        "n_grid_points": int(np.prod([len(values) for values in grid.values()])),
        "n_well_posed_tunings": len(tunings),
        "n_excluded_tunings": len(excluded),
        "tuning_design": {
            "seasons": tuning_seasons,
            "weather_seeds": list(TUNING_WEATHER_SEEDS),
            "regime_split": TUNING_REGIME_SPLIT,
            "regime_idxs": tuning_regime_idxs,
            "n_cells": len(cells),
            "sweep_workers": workers,
            "weather_source": "synthetic",
            "commissioning_scope": (
                "one year-round commissioning selected on the pooled seasonal "
                "mean" if len(tuning_seasons) > 1 else
                "one commissioning selected on a single climatology"
            ),
            "disjointness": (
                "tuning weather seeds and the train regime split are disjoint "
                "from every evaluation cell, so no evaluation cell is used for "
                "commissioning selection"
            ),
        },
        "selection_rules": dict(SELECTION_RULES),
        "feasibility_standard": dict(FEASIBILITY_STANDARD),
        "evaluation_designs": {
            name: {
                key: (list(value) if isinstance(value, tuple) else value)
                for key, value in EVAL_DESIGNS[name].items()
            }
            for name in args.designs
        },
        "common_physical_envelope": {
            "actuator_limits": asdict(ActuatorLimits()),
            "climate_constraints": cons.as_dict(),
            "economics": EconomicParams().as_dict(),
            "rate_limit_note": (
                "relay commands are binary; GreenhouseEnv.clip_action applies the "
                "same du_max_frac rate limit to every controller, so delivered "
                "actions are rate-limited relays"
            ),
        },
        "runtime_versions": _runtime_versions(),
        "scope_limits": [
            "simulated greenhouse, crop, actions, and benchmark net value",
            "recorded Koidra weather is exogenous forcing only",
            "no relay wear, valve dynamics, or equipment change is modelled",
            "comparator rows are joined from accepted records, not recomputed",
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    exit_status = 0
    try:
        tuning_dir = out_dir / "tuning"
        tuning_dir.mkdir(parents=True, exist_ok=True)
        (tuning_dir / "excluded_tunings.json").write_text(
            json.dumps(excluded, indent=2, sort_keys=True), encoding="utf-8"
        )

        print("[on-off] harness consistency check against experiments.runner", flush=True)
        consistency = check_harness_consistency(
            base_cfg, tunings[0], season=tuning_seasons[0], regime_idx=tuning_regime_idxs[0]
        )
        (tuning_dir / "harness_consistency.json").write_text(
            json.dumps(consistency, indent=2, sort_keys=True), encoding="utf-8"
        )
        if consistency["verdict"] != "equivalent":
            raise RuntimeError(
                "the commissioning sweep harness does not reproduce "
                f"experiments.runner: {consistency['deviations']}"
            )

        print(
            f"[on-off] sweeping {len(tunings)} tunings x {len(cells)} tuning cells "
            f"(seasons={tuning_seasons}) on {workers} workers",
            flush=True,
        )
        tuning_rows = sweep_commissioning_grid(
            base_cfg,
            tunings,
            cells,
            workers=workers,
            checkpoint=tuning_dir / "tuning_runs.csv",
        )
        write_tuning_csv(tuning_rows, tuning_dir / "tuning_runs.csv")
        reference_rows = _reference_rule_based_rows(base_cfg, cells)
        write_tuning_csv(reference_rows, tuning_dir / "tuning_reference_runs.csv")

        aggregates = aggregate_tuning(tuning_rows, tunings)
        write_tuning_csv(aggregates, tuning_dir / "tuning_aggregates.csv")
        selection = select_variants(aggregates)
        selection["thermostat_reference_mean"] = {
            f"mean_{metric}": float(
                np.mean([row[metric] for row in reference_rows])
            )
            for metric in METRICS
        }
        (tuning_dir / "selection.json").write_text(
            json.dumps(selection, indent=2, sort_keys=True), encoding="utf-8"
        )
        manifest["selection"] = {
            variant: {
                "available": item.get("available"),
                "tuning_key": item.get("tuning_key"),
                "rule": item.get("rule"),
            }
            for variant, item in selection.items()
            if variant in SELECTION_RULES
        }

        written = write_relay_configs(base_cfg, selection)
        manifest["generated_relay_configs"] = written
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )

        # Designs whose rows are produced by another script only need configs.
        external = [
            name for name in args.designs if EVAL_DESIGNS[name].get("external")
        ]
        internal = [name for name in args.designs if name not in external]
        design_reports: dict[str, dict] = {}
        for design_name in external:
            design = EVAL_DESIGNS[design_name]
            design_dir = out_dir / "designs" / design_name
            entries = {
                variant: item["designs"][design_name] for variant, item in written.items()
            }
            labels = [entry["label"] for entry in entries.values()]
            command = [
                sys.executable,
                str(ROOT / design["external_runner"]),
                "--configs",
                *[str(ROOT / entry["config"]) for entry in entries.values()],
                "--seasons",
                ",".join(design["seasons"]),
                "--seeds",
                ",".join(str(item) for item in design["seeds"]),
                "--regime-idxs",
                ",".join(str(item) for item in design["regime_idxs"]),
                "--horizon-days",
                str(args.horizon_days),
                "--summary-dir",
                str(design_dir / "benchmark"),
                "--proposed",
                labels[0],
                "--operation-comparator",
                labels[1] if len(labels) > 1 else labels[0],
            ]
            report = {
                "runner": design["external_runner"],
                "configs": entries,
                "accepted_record": design["accepted_record"],
                "command": " ".join(command),
            }
            manifest.setdefault("external_designs", {})[design_name] = report
            print(f"[on-off] running {design['external_runner']}", flush=True)
            subprocess.run(command, check=True, cwd=str(ROOT))
            children = sorted((design_dir / "benchmark").glob("four_season_*"))
            if len(children) != 1:
                raise RuntimeError(
                    f"expected exactly one {design_name} child bundle, found {children}"
                )
            report["child_bundle"] = _path_key(ROOT, children[0])
            accepted = read_accepted_rows(design_name)
            if not args.allow_horizon_mismatch:
                check_joinable_horizon(design_name, accepted, args.horizon_days)
            reproduction = reproduce_comparators(
                design_name,
                accepted,
                args.horizon_days,
                args.reproduce_mpc_cells,
                skip=args.skip_reproduction,
            )
            design_dir.mkdir(parents=True, exist_ok=True)
            (design_dir / "reproduction.json").write_text(
                json.dumps(reproduction, indent=2, sort_keys=True), encoding="utf-8"
            )
            analysis = analyse_four_season(children[0], accepted, design_dir, labels)
            analysis["comparator_join_status"] = reproduction["join_status"]
            design_reports[design_name] = {**report, **analysis}
            if reproduction["join_status"] == "failed":
                exit_status = 1
            manifest["designs"] = design_reports
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )

        # Fail before any rollout if a design cannot be joined at all.
        accepted_by_design = {}
        for design_name in internal:
            accepted_by_design[design_name] = read_accepted_rows(design_name)
            if not args.allow_horizon_mismatch:
                check_joinable_horizon(
                    design_name, accepted_by_design[design_name], args.horizon_days
                )

        for design_name in internal:
            design_dir = out_dir / "designs" / design_name
            relay_rows = evaluate_relay_variants(
                written, design_name, args.horizon_days
            )
            accepted = accepted_by_design[design_name]
            reproduction = reproduce_comparators(
                design_name,
                accepted,
                args.horizon_days,
                args.reproduce_mpc_cells,
                skip=args.skip_reproduction,
            )
            design_dir.mkdir(parents=True, exist_ok=True)
            (design_dir / "reproduction.json").write_text(
                json.dumps(reproduction, indent=2, sort_keys=True), encoding="utf-8"
            )
            rows = [*relay_rows, *joined_comparator_rows(design_name, accepted, reproduction)]
            relay_labels = sorted({row["label"] for row in relay_rows})
            report = analyse_design(design_name, rows, design_dir, relay_labels)
            report["comparator_join_status"] = reproduction["join_status"]
            report["accepted_record"] = EVAL_DESIGNS[design_name]["accepted_record"]
            design_reports[design_name] = report
            if reproduction["join_status"] == "failed":
                exit_status = 1
            if any(row["status"] != "ok" for row in relay_rows):
                exit_status = 1
            manifest["designs"] = design_reports
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )

        manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest["status"] = (
            "completed" if exit_status == 0 else "completed_with_failures"
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        print(f"[on-off] wrote bundle to {out_dir}", flush=True)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure_error"] = f"{type(exc).__name__}: {exc}"
        manifest["failure_traceback"] = traceback.format_exc()
        manifest.setdefault("completed_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        raise

    if exit_status:
        raise SystemExit(
            "on/off experiment finished with a failed comparator reproduction or "
            f"a failed relay run; see {manifest_path}"
        )
    return out_dir


if __name__ == "__main__":
    main()
