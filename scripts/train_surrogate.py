"""Train and select the in-context surrogate from independent random seeds.

Quick edge-scale run:
    python scripts/train_surrogate.py --steps 1500 --d_model 128 --n_layers 6
Paper-scale (needs GPU): create a config with the larger transformer fields, then
    python scripts/train_surrogate.py --config configs/paper_scale.yaml
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from algorithm.train_icl import train_many
from common.config import load_config


def _seed_list(value: str) -> list[int]:
    """Parse ``0,1,2`` or an inclusive range such as ``0-2``."""

    value = value.strip()
    if "," in value:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    elif "-" in value[1:]:
        start_text, end_text = value.split("-", 1)
        start, end = int(start_text), int(end_text)
        if end < start:
            raise argparse.ArgumentTypeError("seed range end must be >= start")
        seeds = list(range(start, end + 1))
    else:
        seeds = [int(value)]
    if not seeds or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be a non-empty unique list")
    return seeds

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_default.yaml")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n_ctx", type=int, default=None)
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--n_layers", type=int, default=None)
    ap.add_argument("--n_heads", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n_tasks", type=int, default=None)
    ap.add_argument("--n_pairs", type=int, default=None)
    ap.add_argument("--rollout_steps", type=int, default=None)
    ap.add_argument("--validation_batches", type=int, default=4)
    ap.add_argument("--seeds", type=_seed_list, default=None)
    ap.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    ap.add_argument("--dataset-cache", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    config_path = Path(a.config).expanduser()
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = load_config(config_path)
    checkpoint = Path(cfg.controller.surrogate_checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    out = Path(a.out).expanduser() if a.out else checkpoint.parent
    if not out.is_absolute():
        out = root / out
    n_ctx = a.n_ctx if a.n_ctx is not None else cfg.controller.n_context
    calibration_path = None
    if cfg.model.biological_calibration_path:
        calibration_path = Path(cfg.model.biological_calibration_path).expanduser()
        if not calibration_path.is_absolute():
            calibration_path = root / calibration_path
    seeds = a.seeds if a.seeds is not None else cfg.transformer.training_seeds
    dataset_cache = None
    if a.dataset_cache:
        dataset_cache = Path(a.dataset_cache).expanduser()
        if not dataset_cache.is_absolute():
            dataset_cache = root / dataset_cache
    train_many(
        seeds=seeds,
        out=out,
        steps=a.steps if a.steps is not None else cfg.transformer.train_steps,
        n_ctx=n_ctx,
        batch=a.batch,
        d_model=a.d_model if a.d_model is not None else cfg.transformer.d_model,
        n_layers=a.n_layers if a.n_layers is not None else cfg.transformer.n_layers,
        n_heads=a.n_heads if a.n_heads is not None else cfg.transformer.n_heads,
        d_ff=cfg.transformer.d_ff,
        dropout=cfg.transformer.dropout,
        lr=cfg.transformer.lr,
        dt=cfg.model.dt_seconds,
        n_tasks=a.n_tasks if a.n_tasks is not None else cfg.transformer.n_train_regimes,
        n_pairs=a.n_pairs if a.n_pairs is not None else cfg.transformer.n_pairs_per_task,
        regime_seed=cfg.model.regime_seed,
        data_source=cfg.transformer.data_source,
        data_root=cfg.model.data_root or None,
        koidra_eval_team=cfg.transformer.koidra_eval_team,
        koidra_validation_team=cfg.transformer.koidra_validation_team,
        transpiration=cfg.model.transpiration,
        target_representation=cfg.transformer.target_representation,
        training_policies=tuple(cfg.transformer.training_policies),
        training_policy_weights=tuple(cfg.transformer.training_policy_weights),
        training_weather_seeds=tuple(cfg.transformer.training_weather_seeds),
        rollout_steps=(
            a.rollout_steps
            if a.rollout_steps is not None
            else cfg.transformer.rollout_steps
        ),
        rollout_loss_weight=cfg.transformer.rollout_loss_weight,
        action_sensitivity_loss_weight=(
            cfg.transformer.action_sensitivity_loss_weight
        ),
        action_probe_fraction=cfg.transformer.action_probe_fraction,
        action_probe_delta_frac=cfg.transformer.action_probe_delta_frac,
        validation_fraction=cfg.transformer.validation_fraction,
        early_stopping_patience=cfg.transformer.patience,
        validation_batches=a.validation_batches,
        mpc_data_horizon=cfg.controller.horizon,
        biological_calibration_path=calibration_path,
        dataset_cache=dataset_cache,
        device=a.device,
        architecture=cfg.transformer.architecture,
    )
