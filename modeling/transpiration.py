"""Optional higher-fidelity transpiration (Stanghellini / Penman-Monteith).

Fully-valued from Kim & You (2025), Applied Energy 391, Table 1. Select
``model.transpiration: stanghellini`` to replace the lumped Van Henten canopy
vapour flux in the humidity state equation. The current four-state model does
not add a separate leaf-temperature state, so this is a humidity-flux coupling,
not the full multi-state Kim & You greenhouse model.
"""

from __future__ import annotations

import numpy as np

from common.params import StanghelliniParams


def canopy_transpiration(
    T_i: float, H_i: float, I_par: float, lai: float, p: StanghelliniParams
) -> float:
    """Return transpiration vapour flux [kg m^-2 s^-1] (approx.)."""
    R_n = 0.86 * (1.0 - np.exp(-0.7 * lai)) * I_par  # net radiation at canopy
    eps = 0.7584 * np.exp(0.0518 * T_i)
    r_s = (82.0 + 570.0 * np.exp(-p.gamma_crop * R_n / max(lai, 1e-3))) * (
        1.0 + 0.023 * (T_i - 20.0) ** 2
    )
    g_e = 2.0 * lai / ((1.0 + eps) * p.r_b + r_s)  # canopy conductance
    H_sat = 5.5638 * np.exp(0.0572 * T_i) / 1000.0  # kg m^-3 (approx)
    H_crop = H_sat + eps * (p.r_b / (2.0 * max(lai, 1e-3))) * (R_n / p.latent_heat)
    return float(g_e * max(H_crop - H_i, 0.0))
