"""Pluggable one-step dynamics linearisers for the MPC.

Both expose the same interface as ICLSurrogate:
    predict(x, u, d)              -> x_next
    linearize(x, u, d)           -> (A, B, E, c)   s.t. x_next ~= A x + B u + E d + c

* AnalyticLinearizer  -- finite differences of a configured Van Henten model.
  It is used to validate the optimiser independently of the transformer and as
  a strong nominal equation-based reference; it is an oracle only when a test
  explicitly supplies the simulated plant's hidden multipliers.
* (ICLSurrogate in icl_surrogate.py is the learned local-residual version.)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from modeling.van_henten import VanHentenModel


class AnalyticLinearizer:
    STATE_DIM, ACTION_DIM, DIST_DIM = 4, 3, 4

    def __init__(
        self,
        model: Optional[VanHentenModel] = None,
        dt: float = 900.0,
        crop_mult: Optional[dict] = None,
    ):
        self.model = model or VanHentenModel()
        self.dt = dt
        self.crop_mult = crop_mult  # if None, uses nominal params

    def set_crop_mult(self, crop_mult: Optional[dict]):
        self.crop_mult = crop_mult

    def predict(self, x, u, d) -> np.ndarray:
        return self.model.step(
            np.asarray(x, float),
            np.asarray(u, float),
            np.asarray(d, float),
            dt=self.dt,
            crop_mult=self.crop_mult,
        )

    def linearize(self, x, u, d) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, float)
        u = np.asarray(u, float)
        d = np.asarray(d, float)
        y0 = self.predict(x, u, d)

        def jac(base, idx_len, setter):
            J = np.zeros((self.STATE_DIM, idx_len))
            for i in range(idx_len):
                h = 1e-4 * max(abs(base[i]), 1.0)
                bp = base.copy()
                bp[i] += h
                bm = base.copy()
                bm[i] -= h
                J[:, i] = (setter(bp) - setter(bm)) / (2 * h)
            return J

        A = jac(x, self.STATE_DIM, lambda v: self.predict(v, u, d))
        B = jac(u, self.ACTION_DIM, lambda v: self.predict(x, v, d))
        E = jac(d, self.DIST_DIM, lambda v: self.predict(x, u, v))
        c = y0 - (A @ x + B @ u + E @ d)
        return A, B, E, c
