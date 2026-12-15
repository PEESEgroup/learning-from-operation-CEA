"""Synthetic weather (disturbance) generator.

This module produces physically plausible diurnal weather so the pipeline can
run without external files. The data-backed Koidra provider implements the same
interface in ``modeling/koidra_lettuce.py``.

Disturbance vector d = [I, C_out, T_out, H_out]
    I      incoming shortwave radiation [W m^-2]
    C_out  outdoor CO2                  [kg m^-3]
    T_out  outdoor temperature          [deg C]
    H_out  outdoor humidity (vapour)    [kg m^-3]

``mean_at(t)`` is the deterministic climatology (no noise); ``at(t)`` adds and
caches weather noise. The perfect simulation preview reads that cached realized
trajectory (see algorithm/forecasting.py) -- note that forecasting
the *exogenous* weather needs no in-context learning, so it is intentionally a
simple, non-learned signal here.
"""

from __future__ import annotations

import numpy as np

from common.params import VanHentenParams
from modeling.van_henten import saturation_vapour_conc

_OUTDOOR_CO2_PPM = 420.0
_R_GAS, _M_CO2, _P_ATM = 8.314, 0.04401, 101325.0


def ppm_to_kg_m3(ppm: float, T: float) -> float:
    return ppm * _M_CO2 * _P_ATM / (_R_GAS * (T + 273.15) * 1e6)


class SyntheticWeather:
    def __init__(self, dt: float = 900.0, seed: int = 0, season: str = "winter"):
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        if season not in {"winter", "spring", "summer", "autumn"}:
            raise ValueError(
                "season must be one of 'winter', 'spring', 'summer', or 'autumn'"
            )
        self.season = season
        # These are synthetic scenario assumptions rather than measurements.
        # Autumn makes the previous implicit fallback (8 degC, 400 W m-2)
        # explicit so four-season experiments are named and reproducible.
        self._T_mean = {
            "winter": 5.0,
            "spring": 12.0,
            "summer": 18.0,
            "autumn": 8.0,
        }[season]
        self._I_peak = {
            "winter": 350.0,
            "spring": 600.0,
            "summer": 850.0,
            "autumn": 400.0,
        }[season]
        self._rh_out = 0.85
        self._cache = {}

    def mean_at(self, t_seconds: float) -> np.ndarray:
        """Deterministic climatology at time t (no weather noise)."""
        day = 86400.0
        tod = (t_seconds % day) / day
        solar = max(np.sin(np.pi * (tod - 0.25) / 0.5), 0.0) if 0.25 < tod < 0.75 else 0.0
        radiation = self._I_peak * solar
        T_out = self._T_mean + 6.0 * np.sin(2 * np.pi * (tod - 0.33))
        H_sat = saturation_vapour_conc(T_out, VanHentenParams())
        H_out = self._rh_out * H_sat
        C_out = ppm_to_kg_m3(_OUTDOOR_CO2_PPM, T_out)
        return np.array([radiation, C_out, T_out, H_out], dtype=float)

    def at(self, t_seconds: float) -> np.ndarray:
        """Realised weather = deterministic climatology + noise."""
        key = round(float(t_seconds), 6)
        if key in self._cache:
            return self._cache[key].copy()
        radiation, C_out, T_out, H_out = self.mean_at(t_seconds)
        radiation = max(
            radiation + self.rng.normal(0.0, 0.05 * self._I_peak) * (radiation > 0),
            0.0,
        )
        T_out = T_out + self.rng.normal(0, 0.8)
        H_sat = saturation_vapour_conc(T_out, VanHentenParams())
        H_out = self._rh_out * H_sat * (1.0 + self.rng.normal(0, 0.03))
        C_out = ppm_to_kg_m3(_OUTDOOR_CO2_PPM + self.rng.normal(0, 5), T_out)
        out = np.array([radiation, C_out, T_out, H_out], dtype=float)
        self._cache[key] = out
        return out.copy()

    def trajectory(self, n_steps: int, t0: float = 0.0) -> np.ndarray:
        return np.stack([self.at(t0 + k * self.dt) for k in range(n_steps)], axis=0)
