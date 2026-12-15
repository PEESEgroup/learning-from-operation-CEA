"""Run the seven-controller benchmark under measured Koidra weather forcing.

This protocol changes only the exogenous weather source and controller labels
relative to the canonical main-benchmark configs.  The greenhouse, crop,
biological regimes, objectives, constraints, forecasts, and learned artifacts
remain the same.  Consequently, this is a measured-weather / simulated-plant
closed loop, not a measured greenhouse-control trial.

The formal horizon remains 35 days.  The approximately 43-day duration often
quoted for Koidra is the Reference team's indoor climate record; ``weather.csv``
is a separate 48-day outdoor-forcing file.  Extending the run to the indoor
record length would also extend the simulated crop cycle and would no longer be
a weather-only replication of the main benchmark.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

import argparse
import copy
import math
from datetime import timedelta
from pathlib import Path

from common.config import load_config
from modeling.koidra_lettuce import DATASET_ID, KoidraLettuceWeather
from scripts.run_35day_benchmark import (
    _sha256,
    main as run_benchmark,
    parse_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
FORMAL_HORIZON_DAYS = 35.0
FIXED_RUN_SEED = 0

# Each explicit replay config must remain byte-semantically derived from its
# canonical comparator.  _validate_config_derivation fails before a rollout if
# a future objective, constraint, or checkpoint edit is copied to only one set.
CONFIG_DERIVATIONS = (
    (
        "configs/baseline_thermostat.yaml",
        "configs/koidra_weather_benchmark/baseline_thermostat.yaml",
        "thermostat_koidra_weather",
    ),
    (
        "configs/baseline_pid.yaml",
        "configs/koidra_weather_benchmark/baseline_pid.yaml",
        "pid_koidra_weather",
    ),
    (
        "configs/det_mpc.yaml",
        "configs/koidra_weather_benchmark/det_mpc.yaml",
        "det_mpc_koidra_weather",
    ),
    (
        "configs/robust_mpc.yaml",
        "configs/koidra_weather_benchmark/robust_mpc.yaml",
        "robust_mpc_koidra_weather",
    ),
    (
        "configs/experiment_default.yaml",
        "configs/koidra_weather_benchmark/experiment_default.yaml",
        "icmpc_koidra_weather",
    ),
    (
        "configs/ablation_no_context.yaml",
        "configs/koidra_weather_benchmark/ablation_no_context.yaml",
        "icmpc_no_context_koidra_weather",
    ),
    (
        "configs/online_ridge_mpc.yaml",
        "configs/koidra_weather_benchmark/online_ridge_mpc.yaml",
        "online_ridge_mpc_koidra_weather",
    ),
)
KOIDRA_CONFIGS = [item[1] for item in CONFIG_DERIVATIONS]
REFERENCE = "icmpc_koidra_weather"


def _validate_config_derivation() -> list[dict[str, str]]:
    """Prove that measured-weather configs differ only in weather and label."""

    provenance: list[dict[str, str]] = []
    for base_name, replay_name, replay_tag in CONFIG_DERIVATIONS:
        base_path = (ROOT / base_name).resolve()
        replay_path = (ROOT / replay_name).resolve()
        base = load_config(base_path).to_dict()
        replay = load_config(replay_path).to_dict()
        expected = copy.deepcopy(base)
        expected["model"]["weather_source"] = DATASET_ID
        expected["run"]["tag"] = replay_tag
        if replay != expected:
            raise ValueError(
                f"{replay_name} drifted from {base_name}; only "
                "model.weather_source and run.tag may differ"
            )
        if float(replay["controller"]["r_effort"]) != 0.0:
            raise ValueError(f"{replay_name} must retain r_effort=0.0")
        provenance.append(
            {
                "canonical_config": base_name,
                "canonical_config_sha256": _sha256(base_path),
                "replay_config": replay_name,
                "replay_config_sha256": _sha256(replay_path),
                "allowed_differences": "model.weather_source,run.tag",
            }
        )
    return provenance


def _horizon_role(horizon_days: float, allow_extension: bool) -> str:
    if not math.isfinite(horizon_days) or horizon_days <= 0:
        raise ValueError("horizon-days must be finite and positive")
    if math.isclose(
        horizon_days, FORMAL_HORIZON_DAYS, rel_tol=0.0, abs_tol=1e-12
    ):
        return "formal_35_day_crop_cycle"
    if horizon_days < FORMAL_HORIZON_DAYS:
        return "partial_smoke_or_diagnostic_only"
    if not allow_extension:
        raise ValueError(
            "horizons above 35 days change the crop-cycle protocol; pass "
            "--allow-horizon-over-35-days only for an explicitly nonstandard "
            "extrapolation"
        )
    return "nonstandard_crop_cycle_extension"


def _run_id_prefix(horizon_days: float, horizon_role: str) -> str:
    if horizon_role == "formal_35_day_crop_cycle":
        return "koidra_weather_35day"
    token = f"{horizon_days:g}".replace(".", "p")
    if horizon_role == "partial_smoke_or_diagnostic_only":
        return f"koidra_weather_smoke_{token}day"
    return f"koidra_weather_nonstandard_{token}day"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon-days", type=float, default=FORMAL_HORIZON_DAYS)
    parser.add_argument(
        "--regime-idxs",
        default="0-4",
        help="held-out simulated biological regimes; formal replay uses 0-4",
    )
    parser.add_argument(
        "--full-regime-idxs",
        default="",
        help="complete regime axis when this invocation is one partition",
    )
    parser.add_argument(
        "--summary-dir",
        default="results/benchmarks/koidra_weather",
    )
    parser.add_argument("--batch-id", default="")
    parser.add_argument("--per-run-figures", action="store_true")
    parser.add_argument(
        "--allow-horizon-over-35-days",
        action="store_true",
        help="mark and permit a nonstandard crop-cycle extrapolation",
    )
    args = parser.parse_args(argv)

    horizon_role = _horizon_role(
        args.horizon_days, args.allow_horizon_over_35_days
    )
    regimes = parse_seeds(args.regime_idxs)
    full_regimes = parse_seeds(args.full_regime_idxs or args.regime_idxs)
    derivation = _validate_config_derivation()

    weather = KoidraLettuceWeather(dt=900.0)
    weather_file = (weather.root / "weather.csv").resolve()
    # Every predictive config uses a 15-step perfect preview, so the final
    # action needs 14 additional 15-minute weather samples.
    preview_tail_seconds = 14 * 900.0
    required_seconds = args.horizon_days * 86400.0 + preview_tail_seconds
    if required_seconds > weather.duration_seconds:
        raise ValueError(
            f"Koidra weather covers {weather.duration_days:.6g} days, but the "
            f"run plus preview requires {required_seconds / 86400.0:.6g} days"
        )

    replay_end = weather.start + timedelta(days=args.horizon_days)
    preview_end = weather.start + timedelta(seconds=required_seconds)
    weather_sha256 = _sha256(weather_file)
    metadata = {
        "evidence_scope": (
            "measured Koidra outdoor-weather forcing with simulated greenhouse, "
            "crop, biological regimes, actions, and closed-loop outcomes"
        ),
        "horizon_contract": {
            "role": horizon_role,
            "formal_horizon_days": FORMAL_HORIZON_DAYS,
            "requested_horizon_days": args.horizon_days,
            "rationale": (
                "preserve the main 35-day benchmark; the approximately 43-day "
                "Koidra Reference indoor-climate record is not the weather-file "
                "duration and does not redefine the simulated crop cycle"
            ),
        },
        "weather_provenance": {
            "dataset_id": DATASET_ID,
            "provider": "modeling.koidra_lettuce.KoidraLettuceWeather",
            "resolved_data_root": str(weather.root),
            "weather_file": str(weather_file),
            "weather_file_sha256": weather_sha256,
            "available_start": weather.start.isoformat(),
            "available_duration_days": weather.duration_days,
            "replay_start": weather.start.isoformat(),
            "replay_end": replay_end.isoformat(),
            "perfect_preview_end": preview_end.isoformat(),
            "preview_tail_seconds": preview_tail_seconds,
            "weather_channels": [
                "outdoor_radiation",
                "outdoor_co2_concentration",
                "outdoor_air_temperature",
                "outdoor_vapour_concentration",
            ],
        },
        "replication_contract": {
            "implementation_seed": FIXED_RUN_SEED,
            "seed_role": (
                "fixed implementation seed; Koidra weather replay is deterministic "
                "and this is not an independent weather-replicate axis"
            ),
            "measured_weather_replays": 1,
            "simulation_regime_idxs": regimes,
            "full_simulation_regime_idxs": full_regimes,
            "paired_unit": "fixed measured weather replay x simulated regime",
        },
        "config_derivation": derivation,
    }

    forwarded = [
        "--configs",
        *KOIDRA_CONFIGS,
        "--seeds",
        str(FIXED_RUN_SEED),
        "--full-seeds",
        str(FIXED_RUN_SEED),
        "--regime-idxs",
        args.regime_idxs,
        "--full-regime-idxs",
        args.full_regime_idxs or args.regime_idxs,
        "--horizon-days",
        str(args.horizon_days),
        "--summary-dir",
        args.summary_dir,
        "--reference",
        REFERENCE,
        "--fail-on-missing-checkpoint",
        "--retain-native-traces",
    ]
    if args.batch_id:
        forwarded.extend(["--batch-id", args.batch_id])
    if args.per_run_figures:
        forwarded.append("--per-run-figures")

    canonical_config_paths = [
        (ROOT / item[0]).resolve() for item in CONFIG_DERIVATIONS
    ]
    return run_benchmark(
        forwarded,
        run_id_prefix=_run_id_prefix(args.horizon_days, horizon_role),
        manifest_metadata=metadata,
        external_input_paths=[weather_file, *canonical_config_paths],
        design=(
            "one fixed measured Koidra outdoor-weather replay crossed with "
            "fixed simulated biological regimes"
        ),
        descriptive_axes=[
            "fixed_measured_weather_replay",
            "fixed_simulation_regime",
        ],
    )


if __name__ == "__main__":
    main()
