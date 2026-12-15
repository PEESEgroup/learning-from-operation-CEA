"""Trainable, scaled autoregressive LSTM weather forecaster."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from algorithm.forecasting import PersistenceForecaster, PerfectForecaster  # noqa: F401

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except Exception:  # pragma: no cover - torch optional
    _HAS_TORCH = False


if _HAS_TORCH:

    class LSTMForecaster(nn.Module):
        """One-step normalized LSTM rolled forward over the MPC horizon."""

        def __init__(
            self,
            dim_d: int = 4,
            hidden: int = 64,
            layers: int = 2,
            window: int = 64,
            mean=None,
            std=None,
        ):
            super().__init__()
            if min(dim_d, hidden, layers, window) <= 0:
                raise ValueError("LSTM dimensions, layers, and window must be positive")
            self.dim_d = dim_d
            self.hidden = hidden
            self.layers = layers
            self.window = window
            self.lstm = nn.LSTM(dim_d, hidden, num_layers=layers, batch_first=True)
            self.head = nn.Linear(hidden, dim_d)
            mean = np.zeros(dim_d) if mean is None else np.asarray(mean, dtype=float)
            std = np.ones(dim_d) if std is None else np.asarray(std, dtype=float)
            if mean.shape != (dim_d,) or std.shape != (dim_d,) or np.any(std <= 0):
                raise ValueError("LSTM mean/std must be positive shape-(dim_d,) arrays")
            self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32))
            self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32))

        def forward(self, normalized_seq):
            out, _ = self.lstm(normalized_seq)
            return self.head(out[:, -1, :])

        @torch.no_grad()
        def forecast(self, history: np.ndarray, horizon: int, env=None) -> np.ndarray:
            history = np.asarray(history, dtype=float)
            if (
                history.ndim != 2
                or history.shape[1] != self.dim_d
                or not np.all(np.isfinite(history))
            ):
                raise ValueError(f"history must be finite [time,{self.dim_d}]")
            if horizon <= 0:
                raise ValueError("forecast horizon must be positive")
            self.eval()
            dev = next(self.parameters()).device
            if len(history) < self.window:
                history = np.concatenate(
                    [np.tile(history[0], (self.window - len(history), 1)), history], axis=0
                )
            raw = torch.tensor(history[-self.window :], dtype=torch.float32, device=dev)
            mean, std = self.input_mean.to(dev), self.input_std.to(dev)
            seq = ((raw - mean) / std).unsqueeze(0)
            # MPC index 0 is the measured current disturbance. Predictions start
            # at index 1, which avoids skipping the t+1 forecast when act() later
            # overwrites index 0 with the current measurement.
            predictions = [history[-1].copy()]
            for _ in range(1, horizon):
                next_normalized = self.forward(seq)
                next_raw = next_normalized * std + mean
                next_raw[:, (0, 1, 3)] = torch.clamp(next_raw[:, (0, 1, 3)], min=0.0)
                predictions.append(next_raw.squeeze(0).cpu().numpy())
                next_normalized = (next_raw - mean) / std
                seq = torch.cat([seq[:, 1:, :], next_normalized.unsqueeze(1)], dim=1)
            return np.stack(predictions, axis=0)

    def _sequence_arrays(values: np.ndarray, window: int, first_target: int, last_target: int):
        targets = range(max(window, first_target), last_target)
        X = np.stack([values[index - window : index] for index in targets])
        Y = np.stack([values[index] for index in targets])
        return X, Y

    def train_lstm_forecaster(
        values: np.ndarray,
        *,
        dt: float,
        window: int = 64,
        hidden: int = 64,
        layers: int = 2,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 0,
        out: str | Path = "results/lstm/weather_forecaster.pt",
        data_metadata: dict | None = None,
        device: str | None = None,
    ):
        """Fit one-step weather dynamics with a temporal train/validation split."""

        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != 4 or not np.all(np.isfinite(values)):
            raise ValueError("weather values must be a finite [time,4] array")
        if len(values) <= 2 * window or min(dt, epochs, batch_size, lr) <= 0:
            raise ValueError("insufficient weather rows or invalid training hyperparameters")
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        split = int(0.8 * len(values))
        mean = values[:split].mean(axis=0)
        std = np.maximum(values[:split].std(axis=0), 1e-8)
        normalized = (values - mean) / std
        X_train, y_train = _sequence_arrays(normalized, window, window, split)
        X_val, y_val = _sequence_arrays(normalized, window, split, len(values))
        model = LSTMForecaster(4, hidden, layers, window, mean, std).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(epochs):
            model.train()
            order = rng.permutation(len(X_train))
            train_loss = 0.0
            for first in range(0, len(order), batch_size):
                batch = order[first : first + batch_size]
                xb = torch.tensor(X_train[batch], dtype=torch.float32, device=device)
                yb = torch.tensor(y_train[batch], dtype=torch.float32, device=device)
                loss = loss_fn(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += float(loss.detach()) * len(batch)
            model.eval()
            with torch.no_grad():
                val_pred = model(torch.tensor(X_val, dtype=torch.float32, device=device))
                val_loss = float(
                    loss_fn(val_pred, torch.tensor(y_val, dtype=torch.float32, device=device))
                )
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_mse_normalized": train_loss / len(X_train),
                    "val_mse_normalized": val_loss,
                }
            )
            print(
                f"epoch {epoch + 1:3d}/{epochs} "
                f"train={history[-1]['train_mse_normalized']:.5f} val={val_loss:.5f}"
            )
        metadata = {
            "dt_seconds": float(dt),
            "window": int(window),
            "hidden": int(hidden),
            "layers": int(layers),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(lr),
            "seed": int(seed),
            "n_rows": int(len(values)),
            "temporal_split_index": split,
            "history": history,
            **(data_metadata or {}),
        }
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": {"dim_d": 4, "hidden": hidden, "layers": layers, "window": window},
                "mean": mean,
                "std": std,
                "metadata": metadata,
            },
            out,
        )
        return model, metadata

    def load_lstm_forecaster(path: str | Path, device: str = "cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        model = LSTMForecaster(
            **config,
            mean=checkpoint["mean"],
            std=checkpoint["std"],
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model, checkpoint.get("metadata", {})


else:

    class LSTMForecaster:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise ImportError("LSTMForecaster requires torch")

    def train_lstm_forecaster(*args, **kwargs):  # pragma: no cover
        raise ImportError("training the LSTM forecaster requires torch")

    def load_lstm_forecaster(*args, **kwargs):  # pragma: no cover
        raise ImportError("loading the LSTM forecaster requires torch")
