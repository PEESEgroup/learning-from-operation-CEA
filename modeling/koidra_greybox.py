"""Action-aware Koidra climate transitions for grey-box identification.

The two Koidra lettuce releases expose different actuator channels.  This
module aligns the reliable channels to a common semantic vector while retaining
zeros for unavailable signals.  The result is intended for *within-season*
identification; missing 2022.2 pipe/CO2 commands must not be interpreted as
measured zero actuation in a cross-season controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modeling.koidra_climate import (
    KoidraClimateDataset,
    _datetime_seconds,
    _interp,
)
from modeling.koidra_lettuce import KoidraLettuceDataset


SIGNAL_NAMES = (
    "I_out_W_m2",
    "C_out_kg_m3",
    "T_out_C",
    "H_out_kg_m3",
    "vent_fraction",
    "PAR_in_umol_m2_s",
    "thermal_screen_open_fraction",
    "blackout_screen_open_fraction",
    "positive_pipe_air_delta_C",
    "co2_dose_proxy",
)


@dataclass(frozen=True)
class GreyboxTransitions:
    season: str
    team: str
    timestamps: np.ndarray
    states: np.ndarray  # [C kg/m3, T degC, H kg/m3]
    signals: np.ndarray  # columns follow SIGNAL_NAMES

    @property
    def xi(self) -> np.ndarray:
        return np.concatenate([self.states[:-1], self.signals[:-1]], axis=1)

    @property
    def eta(self) -> np.ndarray:
        return self.states[1:].copy()

    @property
    def delta(self) -> np.ndarray:
        return self.eta - self.states[:-1]


class KoidraGreyboxDataset:
    """Load climate states and facility-aligned actuator proxies."""

    def __init__(self, season: str, *, root=None, dt: float = 900.0):
        self.base = KoidraClimateDataset(season, root=root, dt=dt)
        self.season = season
        self.root = self.base.root
        self.dt = float(dt)

    def teams(self):
        return self.base.teams()

    def fingerprint(self):
        return self.base.fingerprint()

    def transitions(self, team: str) -> GreyboxTransitions:
        base = self.base.transitions(team)
        signals = (
            self._signals_v1(team, base.timestamps, base.states, base.disturbances)
            if self.season == "2022.1"
            else self._signals_v2(team, base.timestamps, base.disturbances)
        )
        if signals.shape != (len(base.states), len(SIGNAL_NAMES)):
            raise ValueError(f"unexpected Koidra signal shape {signals.shape}")
        if not np.all(np.isfinite(signals)):
            raise ValueError(f"non-finite grey-box signals for {self.season}/{team}")
        return GreyboxTransitions(
            self.season,
            team,
            base.timestamps,
            base.states,
            signals,
        )

    def _signals_v1(self, team, grid, states, disturbance):
        dataset = KoidraLettuceDataset(root=self.root, dt=self.dt)
        climate = dataset.climate(team)
        weather = dataset.weather()
        origin = min(climate.start, weather.start)
        climate_t = (climate.start - origin).total_seconds() + climate.time_s

        def column(name):
            return _interp(climate_t, climate.values[:, climate.columns.index(name)], grid)

        vent = np.clip(0.5 * (column("VentLee") + column("VentWind")) / 100.0, 0.0, 1.0)
        par = np.maximum(column("PARin"), 0.0)
        thermal = np.clip(column("EnScr") / 100.0, 0.0, 1.0)
        blackout = np.clip(column("BlckScr") / 100.0, 0.0, 1.0)
        pipe_delta = np.maximum(column("Tpipe") - states[:, 1], 0.0)
        # The release uses both 1/2 and nominal 0/1 encodings despite the README.
        co2_raw = column("CO2reg")
        co2_dose = np.clip(np.where(np.nanmedian(co2_raw) >= 1.0, co2_raw - 1.0, co2_raw), 0.0, 1.0)
        return np.column_stack(
            [disturbance, vent, par, thermal, blackout, pipe_delta, co2_dose]
        )

    def _signals_v2(self, team, grid, disturbance):
        climate = pd.read_csv(self.root / team / "climate_data.csv")
        weather = pd.read_csv(self.root / "weather.csv")
        climate_stamps = pd.to_datetime(climate["timestamp"], errors="coerce")
        weather_stamps = pd.to_datetime(weather["timestamp"], errors="coerce")
        origin = min(climate_stamps.min(), weather_stamps.min()).to_pydatetime()
        climate_t = _datetime_seconds(climate["timestamp"], origin)

        def column(name):
            return _interp(climate_t, pd.to_numeric(climate[name], errors="coerce"), grid)

        def first_available(*names, default=0.0):
            for name in names:
                if name in climate.columns:
                    return column(name)
            return np.full(len(grid), default, dtype=float)

        vent = np.clip(
            0.5
            * (
                first_available("lee_vent", "vent_lee")
                + first_available("wind_vent", "vent_wind")
            )
            / 100.0,
            0.0,
            1.0,
        )
        par = np.maximum(column("par"), 0.0)
        thermal = np.clip(
            first_available("thermal_opening", "thermal_screen") / 100.0,
            0.0,
            1.0,
        )
        blackout = np.clip(first_available("blackout_opening") / 100.0, 0.0, 1.0)
        pipe_delta = np.maximum(
            first_available("T_Rail_Pipe") - first_available("T_Air"), 0.0
        )
        co2_raw = first_available("co2_actuation")
        co2_dose = np.clip(
            np.where(np.nanmedian(co2_raw) >= 1.0, co2_raw - 1.0, co2_raw),
            0.0,
            1.0,
        )
        return np.column_stack(
            [disturbance, vent, par, thermal, blackout, pipe_delta, co2_dose]
        )


__all__ = ["GreyboxTransitions", "KoidraGreyboxDataset", "SIGNAL_NAMES"]
