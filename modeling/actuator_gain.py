"""Episode-constant actuator effectiveness for greenhouse transitions.

The controller issues a physical resource command ``u``.  This wrapper maps
that command to the effective action seen by the greenhouse dynamics without
changing the command itself.  Consequently actuator bounds, rate limits,
resource budgets, and monetary costs can continue to be evaluated on the
command, while hidden equipment efficiency changes only the plant response.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class EffectiveActionModel:
    """Apply one fixed diagonal actuator gain throughout an episode."""

    def __init__(self, model: Any, actuator_gain: Any = (1.0, 1.0, 1.0)):
        gain = np.asarray(actuator_gain, dtype=float)
        if gain.shape != (3,) or not np.all(np.isfinite(gain)):
            raise ValueError("actuator_gain must be a finite shape-(3,) vector")
        if np.any(gain <= 0.0):
            raise ValueError("actuator_gain entries must be positive")
        self._model = model
        self._actuator_gain = gain.copy()

    @property
    def actuator_gain(self) -> np.ndarray:
        """Return a defensive copy of the episode-level true gain."""

        return self._actuator_gain.copy()

    def effective_action(self, command: Any) -> np.ndarray:
        command = np.asarray(command, dtype=float)
        if command.shape != (3,) or not np.all(np.isfinite(command)):
            raise ValueError("actuator command must be a finite shape-(3,) vector")
        return self._actuator_gain * command

    def step(self, x, u, d, dt: float = 900.0, crop_mult=None) -> np.ndarray:
        return self._model.step(
            x,
            self.effective_action(u),
            d,
            dt=dt,
            crop_mult=crop_mult,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)
