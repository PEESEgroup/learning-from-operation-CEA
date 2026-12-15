"""Common climate-only transitions for Koidra lettuce seasons 2022.1/2022.2.

The two releases do not share a complete actuator or biomass schema.  Their
reliable intersection is the indoor climate state C/T/H and outdoor weather.
This module aligns that intersection at 15-minute resolution for a clean
cross-season forecasting/adaptation experiment.  It is not an action-conditioned
MPC transition dataset.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from common.params import VanHentenParams
from modeling.koidra_lettuce import KoidraLettuceDataset, resolve_koidra_lettuce_root
from modeling.van_henten import saturation_vapour_conc
from modeling.weather import ppm_to_kg_m3


DATASET_V2_ID = "koidra_lettuce_2022_2"
_V2_RELATIVE = Path(
    "CEA project/Data_and_Documents-20260701T215200Z-3-001/Data_and_Documents/"
    "from_CEA_open_dataset/GH_Lettuce/Koidra.AGC2022.2"
)
_OUTDOOR_CO2_PPM = 420.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_koidra_v2_root(root: Optional[str | Path] = None) -> Path:
    if root:
        return Path(root).expanduser().resolve()
    repo = _repo_root()
    candidates = (
        repo / "data" / "external" / DATASET_V2_ID,
        repo.parent / _V2_RELATIVE,
        repo.parents[1] / _V2_RELATIVE,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[1].resolve()


@dataclass(frozen=True)
class ClimateTransitions:
    season: str
    team: str
    timestamps: np.ndarray
    states: np.ndarray  # [C kg/m3, T degC, H kg/m3]
    disturbances: np.ndarray  # [I W/m2, Cout kg/m3, Tout degC, Hout kg/m3]

    @property
    def xi(self) -> np.ndarray:
        return np.concatenate([self.states[:-1], self.disturbances[:-1]], axis=1)

    @property
    def eta(self) -> np.ndarray:
        return self.states[1:].copy()


def _interp(time_s: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    time_s = np.asarray(time_s, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(time_s) & np.isfinite(values)
    if finite.sum() < 2:
        raise ValueError("climate channel has fewer than two finite samples")
    order = np.argsort(time_s[finite])
    return np.interp(grid, time_s[finite][order], values[finite][order])


def _datetime_seconds(values: pd.Series, origin: datetime) -> np.ndarray:
    stamps = pd.to_datetime(values, errors="coerce")
    return (stamps - pd.Timestamp(origin)).dt.total_seconds().to_numpy(dtype=float)


def _state_from_ppm_rh(co2_ppm, temperature, rh_percent) -> np.ndarray:
    carbon = ppm_to_kg_m3(np.asarray(co2_ppm, dtype=float), np.asarray(temperature))
    humidity = (
        np.asarray(rh_percent, dtype=float)
        / 100.0
        * saturation_vapour_conc(np.asarray(temperature), VanHentenParams())
    )
    return np.column_stack([carbon, temperature, humidity])


def _weather_from_rh(radiation, temperature, rh_percent) -> np.ndarray:
    carbon = ppm_to_kg_m3(_OUTDOOR_CO2_PPM, np.asarray(temperature))
    humidity = (
        np.asarray(rh_percent, dtype=float)
        / 100.0
        * saturation_vapour_conc(np.asarray(temperature), VanHentenParams())
    )
    return np.column_stack([np.maximum(radiation, 0.0), carbon, temperature, humidity])


class KoidraClimateDataset:
    def __init__(
        self,
        season: str,
        *,
        root: Optional[str | Path] = None,
        dt: float = 900.0,
    ):
        if season not in {"2022.1", "2022.2"}:
            raise ValueError("season must be '2022.1' or '2022.2'")
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.season = season
        self.dt = float(dt)
        self.root = (
            resolve_koidra_lettuce_root(root)
            if season == "2022.1"
            else resolve_koidra_v2_root(root)
        )

    def teams(self) -> Tuple[str, ...]:
        filename = "GreenhouseClimate.csv" if self.season == "2022.1" else "climate_data.csv"
        return tuple(
            sorted(
                path.name
                for path in self.root.iterdir()
                if path.is_dir() and (path / filename).is_file()
            )
        )

    def transitions(self, team: str) -> ClimateTransitions:
        if team not in self.teams():
            raise ValueError(f"unknown team {team!r}; available={self.teams()}")
        return self._transitions_v1(team) if self.season == "2022.1" else self._transitions_v2(team)

    def _transitions_v1(self, team: str) -> ClimateTransitions:
        dataset = KoidraLettuceDataset(root=self.root, dt=self.dt)
        climate = dataset.climate(team)
        weather = dataset.weather()
        origin = min(climate.start, weather.start)
        climate_t = (climate.start - origin).total_seconds() + climate.time_s
        weather_t = (weather.start - origin).total_seconds() + weather.time_s
        start = max(climate_t[0], weather_t[0])
        end = min(climate_t[-1], weather_t[-1])
        grid = np.arange(np.ceil(start / self.dt) * self.dt, np.floor(end / self.dt) * self.dt + 1, self.dt)

        def climate_column(name: str):
            return _interp(climate_t, climate.values[:, climate.columns.index(name)], grid)

        temperature = climate_column("Tair")
        state = _state_from_ppm_rh(climate_column("CO2air"), temperature, climate_column("Rhair"))
        disturbance = np.column_stack(
            [_interp(weather_t, weather.values[:, index], grid) for index in range(4)]
        )
        return ClimateTransitions(self.season, team, grid, state, disturbance)

    def _transitions_v2(self, team: str) -> ClimateTransitions:
        climate = pd.read_csv(self.root / team / "climate_data.csv")
        weather = pd.read_csv(self.root / "weather.csv")
        climate_stamps = pd.to_datetime(climate["timestamp"], errors="coerce")
        weather_stamps = pd.to_datetime(weather["timestamp"], errors="coerce")
        origin = min(climate_stamps.min(), weather_stamps.min()).to_pydatetime()
        climate_t = _datetime_seconds(climate["timestamp"], origin)
        weather_t = _datetime_seconds(weather["timestamp"], origin)
        start = max(np.nanmin(climate_t), np.nanmin(weather_t))
        end = min(np.nanmax(climate_t), np.nanmax(weather_t))
        grid = np.arange(np.ceil(start / self.dt) * self.dt, np.floor(end / self.dt) * self.dt + 1, self.dt)

        def climate_column(name: str):
            return _interp(climate_t, pd.to_numeric(climate[name], errors="coerce"), grid)

        def weather_column(name: str):
            return _interp(weather_t, pd.to_numeric(weather[name], errors="coerce"), grid)

        temperature = climate_column("T_Air")
        state = _state_from_ppm_rh(climate_column("co2_Air"), temperature, climate_column("rh_Air"))
        outside_temperature = weather_column("T_Out")
        disturbance = _weather_from_rh(
            weather_column("rad_Out"), outside_temperature, weather_column("rh_Out")
        )
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(disturbance)):
            raise ValueError(f"non-finite aligned climate values for {team}")
        return ClimateTransitions(self.season, team, grid, state, disturbance)

    def fingerprint(self) -> str:
        files = [self.root / "weather.csv"]
        climate_name = "GreenhouseClimate.csv" if self.season == "2022.1" else "climate_data.csv"
        files.extend(self.root / team / climate_name for team in self.teams())
        digest = hashlib.sha256()
        for path in sorted(files):
            digest.update(path.relative_to(self.root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()
