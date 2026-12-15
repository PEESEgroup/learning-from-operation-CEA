"""Train the scaled LSTM weather forecaster named by an experiment config."""

import _bootstrap  # noqa

import argparse
import hashlib
from pathlib import Path

from algorithm.lstm_forecaster import train_lstm_forecaster
from common.config import load_config
from experiments.runner import build_weather
from modeling.weather import SyntheticWeather


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lstm_det_mpc.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = load_config(config_path)
    weather = build_weather(cfg)
    if weather is None:
        weather = SyntheticWeather(dt=cfg.model.dt_seconds, seed=cfg.run.seed)
        n_rows = max(
            2 * cfg.controller.forecast_window + 1,
            int(cfg.run.horizon_days * 86400 / cfg.model.dt_seconds),
        )
        values = weather.trajectory(n_rows)
        data_metadata = {"weather_source": "synthetic", "data_sha256": None}
    else:
        n_rows = int(weather.duration_seconds // cfg.model.dt_seconds) + 1
        values = weather.trajectory(n_rows)
        weather_file = Path(weather.root) / "weather.csv"
        data_metadata = {
            "weather_source": cfg.model.weather_source,
            "data_root": str(weather.root),
            "data_sha256": hashlib.sha256(weather_file.read_bytes()).hexdigest(),
        }

    checkpoint = Path(cfg.controller.forecaster_checkpoint).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    _, metadata = train_lstm_forecaster(
        values,
        dt=cfg.model.dt_seconds,
        window=cfg.controller.forecast_window,
        hidden=cfg.controller.lstm_hidden,
        layers=cfg.controller.lstm_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=cfg.run.seed,
        out=checkpoint,
        data_metadata=data_metadata,
    )
    print(f"saved -> {checkpoint}")
    print(
        f"final validation MSE (normalized) = {metadata['history'][-1]['val_mse_normalized']:.6f}"
    )
