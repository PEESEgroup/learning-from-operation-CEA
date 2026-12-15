"""Run a single experiment from a YAML config and print its KPIs."""

import _bootstrap  # noqa
import argparse
from pathlib import Path
from common.config import load_config
from experiments.runner import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/experiment_default.yaml")
    ap.add_argument("--regime_split", choices=("train", "eval"), default=None)
    ap.add_argument("--regime_idx", type=int, default=None)
    a = ap.parse_args()
    config_path = Path(a.config).expanduser()
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parents[1] / config_path
    cfg = load_config(config_path)
    _, _, _, met = run(cfg, regime_split=a.regime_split, regime_idx=a.regime_idx)
    print("metrics:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items()})
