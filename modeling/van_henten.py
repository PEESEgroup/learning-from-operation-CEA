"""Van Henten (1994) four-state lettuce greenhouse model.

The canonical CEA control benchmark: it couples *crop growth* and *indoor
climate* under three actuators and four weather disturbances, which is exactly
the plant we want the in-context MPC to control.

State        x = [W, C, T, H]      (SI units, see common/params.py)
Control      u = [u_co2, u_vent, u_heat]
Disturbance  d = [I, C_out, T_out, H_out]
Output       y = [W_g, CO2_ppm, T_C, RH_pct]

Continuous dynamics are integrated with explicit RK4 at dt = 900 s (15 min),
matching the source papers.  Crop parameters may be modulated online by a
``BiologicalRegime`` (see modeling/crop_evolution.py) so the input->output map
*drifts as the plant develops*, which the in-context surrogate must track online.

Reference: van Henten (1994); benchmark reproduction in Morcego et al. (2023).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from common.params import VanHentenParams, StanghelliniParams
from modeling.transpiration import canopy_transpiration

# physical constants for the CO2 mass<->ppm conversion (ideal gas)
_R_GAS = 8.314  # J mol^-1 K^-1
_M_CO2 = 0.04401  # kg mol^-1
_P_ATM = 101325.0  # Pa

# latent heat of water vaporisation [J kg^-1]; couples canopy transpiration to
# the temperature balance (evaporative cooling).  [Kim2025] Table 1.
_L_VAP = 2.45e6


def saturation_vapour_conc(
    T: np.ndarray | float,
    p: VanHentenParams,
    *,
    calibrated_for_transpiration: bool = False,
) -> np.ndarray | float:
    """Physical saturation water-vapour concentration [kg m^-3].

    Van Henten's ``c_v0`` is a calibration factor for the transpiration flux,
    not part of the relative-humidity denominator.  Callers modeling that flux
    opt in explicitly; weather and output conversion use the physical value.
    """
    physical = (
        p.c_v1 * p.c_h2o / (p.c_v2 * (T + p.c_v3)) * np.exp(p.c_v4 * T / (T + p.c_v5))
    )
    if calibrated_for_transpiration:
        return p.c_v0 * physical
    return physical


class VanHentenModel:
    def __init__(
        self,
        params: Optional[VanHentenParams] = None,
        *,
        transpiration: str = "van_henten",
        stanghellini_params: Optional[StanghelliniParams] = None,
    ):
        if transpiration not in {"van_henten", "stanghellini"}:
            raise ValueError(f"unsupported transpiration model: {transpiration!r}")
        self.p = params or VanHentenParams()
        self.transpiration = transpiration
        self.stanghellini_params = stanghellini_params or StanghelliniParams()

    # ------------------------------------------------------------------ #
    #  crop-parameter modulation hook (biological evolution)
    # ------------------------------------------------------------------ #
    def _effective_params(self, crop_mult: Optional[dict]) -> VanHentenParams:
        if not crop_mult:
            return self.p
        return replace(
            self.p,
            c_rad_photo=self.p.c_rad_photo * crop_mult.get("photo", 1.0),
            c_lai=self.p.c_lai * crop_mult.get("lai", 1.0),
            c_resp=self.p.c_resp * crop_mult.get("resp", 1.0),
            c_resp_co2=self.p.c_resp_co2 * crop_mult.get("resp", 1.0),
            c_ab=self.p.c_ab * crop_mult.get("yield", 1.0),
            # Crop-coupling variation enters the humidity and temperature balances
            # through transpiration (c_trans_mass): transpiration adds vapour to
            # the air (dH) and removes latent heat from it (dT).  The structural
            # cover coefficient c_trans_q is NOT crop-dependent and is left as-is.
            c_trans_mass=self.p.c_trans_mass * crop_mult.get("transpiration", 1.0),
        )

    # ------------------------------------------------------------------ #
    #  continuous-time derivatives
    # ------------------------------------------------------------------ #
    def derivatives(
        self,
        x: np.ndarray,
        u: np.ndarray,
        d: np.ndarray,
        crop_mult: Optional[dict] = None,
    ) -> np.ndarray:
        p = self._effective_params(crop_mult)
        W, C, T, H = x
        u_co2, u_vent, u_heat = u
        radiation, C_out, T_out, H_out = d

        vent = u_vent * 1e-3 + p.c_leak  # total air exchange [m s^-1]

        # --- gross canopy photosynthesis phi [kg m^-2 s^-1] --------------- #
        g_temp = (
            -p.c_co2_1 * T**2 + p.c_co2_2 * T - p.c_co2_3
        )  # temp-limited CO2 conductance
        g_temp = max(g_temp, 0.0)
        light_term = p.c_rad_photo * radiation
        co2_term = g_temp * max(C - p.c_gamma, 0.0)
        denom = light_term + co2_term
        canopy = 1.0 - np.exp(-p.c_lai * W)
        phi = canopy * (light_term * co2_term) / denom if denom > 1e-12 else 0.0

        resp = p.c_resp * W * 2.0 ** (0.1 * T - 2.5)  # maintenance respiration

        # --- canopy transpiration flux [kg m^-2 s^-1] -------------------- #
        # Computed before dT because transpiration both adds vapour to the air
        # (dH) and removes latent heat from it (evaporative cooling in dT).  This
        # is the physical channel through which crop-coupling variation
        # enters the temperature balance (via c_trans_mass), replacing the
        # earlier non-physical modulation of the structural coefficient c_trans_q.
        if self.transpiration == "stanghellini":
            lai = max(p.c_lai * W, 1e-6)
            evap = canopy_transpiration(T, H, radiation, lai, self.stanghellini_params)
        else:
            chi_sat = saturation_vapour_conc(T, p, calibrated_for_transpiration=True)
            evap = p.c_trans_mass * canopy * max(chi_sat - H, 0.0)

        # --- state derivatives ------------------------------------------- #
        dW = p.c_ab * phi - resp

        dC = (1.0 / p.c_cap_co2) * (
            -phi
            + p.c_resp_co2 * W * 2.0 ** (0.1 * T - 2.5)
            + u_co2 * 1e-6
            - vent * (C - C_out)
        )

        dT = (1.0 / p.c_cap_q) * (
            u_heat
            - (p.c_vent_q * u_vent * 1e-3 + p.c_trans_q) * (T - T_out)
            + p.c_rad_q * radiation
            - _L_VAP * evap  # latent-heat cooling from canopy transpiration
        )

        dH = (1.0 / p.c_cap_h) * (evap - vent * (H - H_out))

        return np.array([dW, dC, dT, dH], dtype=float)

    # ------------------------------------------------------------------ #
    #  RK4 discrete step
    # ------------------------------------------------------------------ #
    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        d: np.ndarray,
        dt: float = 900.0,
        crop_mult: Optional[dict] = None,
    ) -> np.ndarray:
        f = self.derivatives
        k1 = f(x, u, d, crop_mult)
        k2 = f(x + 0.5 * dt * k1, u, d, crop_mult)
        k3 = f(x + 0.5 * dt * k2, u, d, crop_mult)
        k4 = f(x + dt * k3, u, d, crop_mult)
        x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # physical guards (concentrations / weight non-negative)
        x_next = np.maximum(x_next, [0.0, 0.0, -50.0, 0.0])
        return x_next

    # ------------------------------------------------------------------ #
    #  measurement / output map  y = g(x)
    # ------------------------------------------------------------------ #
    def output(self, x: np.ndarray) -> np.ndarray:
        W, C, T, H = x
        co2_ppm = C * _R_GAS * (T + 273.15) / (_M_CO2 * _P_ATM) * 1e6
        rh = 100.0 * H / max(saturation_vapour_conc(T, self.p), 1e-9)
        return np.array(
            [W * 1000.0, co2_ppm, T, rh], dtype=float
        )  # [g m^-2, ppm, C, %]
