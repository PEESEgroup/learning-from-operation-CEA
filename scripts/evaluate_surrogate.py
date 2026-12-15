"""Evaluate one-step, free-rollout, and action-response surrogate accuracy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as ``scripts.evaluate_surrogate`` in tests
    from scripts import _bootstrap  # noqa: F401

from algorithm.evaluate_icl import evaluate_checkpoint
from common.config import load_config
from plotting.figures import plot_evolution_capture


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_output_directory(path: Path, *, allow_overwrite: bool = False) -> Path:
    """Create an evaluation directory without silently replacing test results."""

    path = path.expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"evaluation output is not a directory: {path}")
    if path.is_dir() and any(path.iterdir()) and not allow_overwrite:
        raise FileExistsError(
            "refusing to overwrite a non-empty evaluation directory; choose a new "
            f"--out path or explicitly pass --allow-overwrite: {path}"
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def stage_metrics(progress, err_icl, err_no_context):
    """Summarize the continuous 35-day model in four interpretive bins."""

    stages = [
        ("establishment", 0.0, 0.15),
        ("canopy_expansion", 0.15, 0.40),
        ("mid_cycle", 0.40, 0.70),
        ("late_growth", 0.70, 1.0000001),
    ]
    output = {}
    for name, lower, upper in stages:
        mask = (progress >= lower) & (progress < upper)
        if not np.any(mask):
            continue
        adaptive = float(np.sqrt(np.mean(err_icl[mask] ** 2)))
        static = float(np.sqrt(np.mean(err_no_context[mask] ** 2)))
        output[name] = {
            "s_range": [lower, min(upper, 1.0)],
            "n_transitions": int(np.sum(mask)),
            "rmse_icl": adaptive,
            "rmse_no_context": static,
            "relative_improvement_pct": 100.0 * (static - adaptive) / static,
        }
    return output


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_default.yaml")
    ap.add_argument(
        "--n_regimes",
        type=int,
        default=None,
        help="evaluation tasks (default: 20 synthetic, 13 non-overlapping Koidra windows)",
    )
    ap.add_argument("--n_steps", type=int, default=256)
    ap.add_argument("--theta_scale", type=float, default=1.0)
    ap.add_argument("--theta_shift", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="explicitly allow replacement of an existing evaluation output",
    )
    args = ap.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = load_config(config_path)
    is_koidra = cfg.transformer.data_source == "koidra"
    n_regimes = (
        args.n_regimes
        if args.n_regimes is not None
        else (13 if cfg.transformer.data_source == "koidra" else 20)
    )
    checkpoint = Path(cfg.controller.surrogate_checkpoint).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    out = (
        Path(args.out).expanduser()
        if args.out is not None
        else checkpoint.parent / "evaluation"
    )
    # Refuse reuse before Reference is opened, so an accidental rerun cannot
    # become an unrecorded round of test-set inspection.
    out = _prepare_output_directory(out, allow_overwrite=args.allow_overwrite)
    result = evaluate_checkpoint(
        checkpoint,
        n_regimes=n_regimes,
        n_steps=args.n_steps,
        n_context=cfg.controller.n_context,
        dt=cfg.model.dt_seconds,
        seed=cfg.run.seed + 101,
        regime_seed=cfg.model.regime_seed,
        data_root=cfg.model.data_root or None,
        koidra_eval_team=cfg.transformer.koidra_eval_team,
        koidra_validation_team=cfg.transformer.koidra_validation_team,
        synthetic_theta_scale=args.theta_scale,
        synthetic_theta_shift=args.theta_shift,
    )
    curve_payload = {
        "progress": result["progress"],
        "err_icl": result["err_icl"],
        "err_no_context": result["err_no_context"],
        "err_persistence": result["err_persistence"],
        "bin_centers": result["bin_centers"],
        "mean_icl": result["mean_icl"],
        "mean_no_context": result["mean_no_context"],
        "mean_persistence": result["mean_persistence"],
    }
    if is_koidra:
        curve_payload.update(
            {
                "err_positive_nominal": result["err_positive_nominal"],
                "mean_positive_nominal": result["mean_positive_nominal"],
            }
        )
    np.savez(out / "adaptation_curve.npz", **curve_payload)
    summary = {
        "rmse_icl": result["rmse_icl"],
        "rmse_no_context": result["rmse_no_context"],
        "primary_metric": result["primary_metric"],
        "channel_order": result["response_channels"],
        "channel_rmse_icl": result["channel_rmse_icl"],
        "channel_rmse_no_context": result["channel_rmse_no_context"],
        "rmse_all_states_icl": result["rmse_all_states_icl"],
        "rmse_all_states_no_context": result["rmse_all_states_no_context"],
        "persistence": result["persistence"],
        "positive_nominal": result["positive_nominal"],
        "one_step": result["one_step"],
        "error_normalization": result["error_normalization"],
        "free_rollout": result["free_rollout"],
        "action_response": result["action_response"],
        "stage_metrics": (
            {
                "status": "not_applicable_to_climate_only_koidra",
                "reason": (
                    "normalized within-team time is not a measured plant stage; "
                    "sparse biomass remains audit-only"
                ),
            }
            if is_koidra
            else stage_metrics(
                result["progress"], result["err_icl"], result["err_no_context"]
            )
        ),
        "n_regimes": n_regimes,
        "n_steps": args.n_steps,
        "checkpoint_sha256": result["checkpoint_sha256"],
        "checkpoint_metadata": result["checkpoint_metadata"],
        "evaluation_identity": result["evaluation_identity"],
    }
    _write_json_atomic(out / "metrics.json", summary)
    plot_evolution_capture(
        result["bin_centers"],
        result["mean_icl"],
        result["mean_no_context"],
        path=out / "evolution_capture.png",
        xlabel=(
            "normalized position within held-out climate sequence"
            if is_koidra
            else "developmental progress  s $\\in$ [0,1]"
        ),
        title=(
            "Context effect across held-out Koidra climate sequences"
            if is_koidra
            else "Context effect across the simulated crop cycle"
        ),
    )
    output_paths = {
        "adaptation_curve.npz": out / "adaptation_curve.npz",
        "metrics.json": out / "metrics.json",
        "evolution_capture.png": out / "evolution_capture.png",
    }
    manifest = {
        "schema_version": 1,
        "status": "completed",
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "evaluation_identity": result["evaluation_identity"],
        "output_sha256": {
            name: _sha256(path) for name, path in output_paths.items()
        },
    }
    _write_json_atomic(out / "evaluation_manifest.json", manifest)
    print(json.dumps(summary, indent=2))
