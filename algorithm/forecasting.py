"""Disturbance (weather) preview for the MPC -- NON-learned by default.

Design note (why there is no LSTM here). The endogenous state (climate + crop)
is already predicted by the in-context ICL surrogate; the only thing left to
preview is the *exogenous* weather. Weather is best taken from an external
forecast (NWP / weather service) and has no task/regime structure for in-context
learning to exploit -- so a learned forecaster is unnecessary. In-context
learning is reserved for the *biology*.

Forecasters expose ``forecast(history, horizon, env=None) -> [horizon, 4]``.
The optional ``env`` lets a preview read the simulator's climatology directly
(a stand-in for an external forecast feed).
"""

from __future__ import annotations

import numpy as np


class PersistenceForecaster:
    """d_{t+k} = d_t. Zero-training, robust, always available."""

    def __init__(self, window: int = 64):
        self.window = window

    def forecast(self, history: np.ndarray, horizon: int, env=None) -> np.ndarray:
        last = history[-1]
        return np.tile(last, (horizon, 1))


class PerfectForecaster:
    """External-forecast preview (recommended default when a forecast exists).

    In simulation, returns the realized future weather trajectory over the
    horizon, optionally with multiplicative noise to emulate NWP forecast error.
    No learned model involved.
    """

    def __init__(self, window: int = 64, noise_std: float = 0.0, seed: int = 0):
        self.window = window
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def forecast(self, history: np.ndarray, horizon: int, env=None) -> np.ndarray:
        if env is None:  # no simulator access -> persistence
            return np.tile(history[-1], (horizon, 1))
        base = np.stack([env.weather.at(env.t + k * env.dt) for k in range(horizon)])
        if self.noise_std > 0:
            base = base * (1.0 + self.rng.normal(0, self.noise_std, base.shape))
            base[:, 0] = np.maximum(base[:, 0], 0.0)  # radiation non-negative
            base[:, 1] = np.maximum(base[:, 1], 0.0)  # CO2 concentration
            base[:, 3] = np.maximum(base[:, 3], 0.0)  # humidity concentration
        return base
