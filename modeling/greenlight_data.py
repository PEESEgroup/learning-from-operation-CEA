"""GreenLight/ExoPrompt climate transitions with explicit provenance.

The GreenLight HPS and LED ground-truth files are measurements from two
adjacent tomato greenhouse compartments.  ExoPrompt ``new_world_sim`` and
``c_leakage`` files are GreenLight simulations and are deliberately exposed as
separate domains; they are not additional real greenhouse experiments.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from modeling.koidra_greybox import GreyboxTransitions, SIGNAL_NAMES


DATASET_ID = "greenlight_exoprompt"
_M_WATER = 0.01801528  # kg mol^-1
_R_GAS = 8.314462618  # J mol^-1 K^-1
_SOLAR_PAR = 2.3  # umol PAR J^-1 for the solar part of global radiation
_LAMP_PPFD = 170.0  # umol m^-2 s^-1, GreenLight experiment specification
_ROOF_SOLAR_TRANSMISSION = 0.76  # proxy; not a measured PAR conversion


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_greenlight_root(root: Optional[str | Path] = None) -> Path:
    """Resolve the local ExoPrompt bundle containing ``gt`` and simulations."""

    if root:
        candidate = Path(root).expanduser().resolve()
    elif os.environ.get("CEA_GREENLIGHT_ROOT"):
        candidate = Path(os.environ["CEA_GREENLIGHT_ROOT"]).expanduser().resolve()
    else:
        matches = sorted(
            path
            for path in (_repo_root() / "data").glob("*ExoPrompt*")
            if (path / "gt" / "gt").is_dir()
        )
        if not matches:
            raise FileNotFoundError(
                "GreenLight/ExoPrompt data not found; set CEA_GREENLIGHT_ROOT"
            )
        candidate = matches[0].resolve()
    if not (candidate / "gt" / "gt").is_dir():
        raise FileNotFoundError(f"invalid GreenLight/ExoPrompt root: {candidate}")
    return candidate


def vapor_pressure_to_density(vapor_pressure_pa, temperature_c):
    """Convert water-vapor partial pressure to density [kg m^-3]."""

    pressure = np.asarray(vapor_pressure_pa, dtype=float)
    temperature = np.asarray(temperature_c, dtype=float)
    return pressure * _M_WATER / (_R_GAS * (temperature + 273.15))


def _interval_mean(values: np.ndarray, stride: int) -> np.ndarray:
    """Mean interval inputs while retaining a final placeholder row."""

    count = (len(values) - 1) // stride
    means = np.stack(
        [values[index * stride : (index + 1) * stride].mean(axis=0) for index in range(count)]
    )
    return np.vstack([means, values[count * stride][None, :]])


def _resample(
    timestamps: pd.Series,
    states: np.ndarray,
    signals: np.ndarray,
    dt: float,
):
    first = str(timestamps.iloc[0])
    day_first = len(first) >= 10 and first[2] == "-" and first[5] == "-"
    stamps = pd.to_datetime(timestamps, dayfirst=day_first, errors="coerce")
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("timestamps must be finite, unique, and increasing")
    base = stamps.diff().dropna().dt.total_seconds().to_numpy(dtype=float)
    base_dt = float(np.median(base))
    stride = int(round(dt / base_dt))
    if stride < 1 or not np.isclose(stride * base_dt, dt):
        raise ValueError(f"dt={dt:g}s is not an integer multiple of source step {base_dt:g}s")
    if not np.allclose(base, base_dt):
        raise ValueError("source data contain timestamp gaps")
    count = (len(states) - 1) // stride
    indices = np.arange(count + 1) * stride
    relative_s = (stamps.iloc[indices] - stamps.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    return relative_s, states[indices], _interval_mean(signals, stride)


def _repair_indoor_temperature(values: np.ndarray):
    repaired = np.asarray(values, dtype=float).copy()
    bad = (~np.isfinite(repaired)) | (repaired < 5.0) | (repaired > 45.0)
    count = int(bad.sum())
    if count:
        repaired[bad] = np.nan
        repaired = pd.Series(repaired).interpolate(limit_direction="both").to_numpy()
    return repaired, count


@dataclass(frozen=True)
class DataQuality:
    source_rows: int
    output_rows: int
    repaired_indoor_temperature_points: int
    source_step_seconds: float
    output_step_seconds: float


@dataclass(frozen=True)
class SyntheticTrajectory:
    path: Path
    collection: str
    scenario: str
    location: str
    lighting: str


class GreenLightMeasuredDataset:
    """Load real 2009--2010 HPS/LED tomato compartment measurements."""

    def __init__(self, *, root: Optional[str | Path] = None, dt: float = 900.0):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.root = resolve_greenlight_root(root)
        self.dt = float(dt)
        self._quality: dict[str, DataQuality] = {}

    @staticmethod
    def domains():
        return ("hps", "led")

    def _path(self, domain: str) -> Path:
        if domain not in self.domains():
            raise ValueError(f"unknown domain {domain!r}; available={self.domains()}")
        return self.root / "gt" / "gt" / domain / f"gt_{domain}_timeseries.csv"

    def transitions(self, domain: str) -> GreyboxTransitions:
        path = self._path(domain)
        frame = pd.read_csv(path)
        temperature, repaired = _repair_indoor_temperature(frame["tAir"].to_numpy())
        states = np.column_stack(
            [
                frame["co2Air"].to_numpy(dtype=float) * 1e-6,
                temperature,
                vapor_pressure_to_density(frame["vpAir"], temperature),
            ]
        )
        outside_temperature = frame["tOut"].to_numpy(dtype=float)
        # shScr/blScr are closure commands.  The common contract stores open fractions.
        lamp = np.clip(frame["lamp"].to_numpy(dtype=float), 0.0, 1.0)
        interlamp = np.clip(frame["intLamp"].to_numpy(dtype=float), 0.0, 1.0)
        pipe_delta = np.maximum(frame["tPipe"].to_numpy(dtype=float) - temperature, 0.0)
        grow_delta = np.maximum(frame["tGroPipe"].to_numpy(dtype=float) - temperature, 0.0)
        signals = np.column_stack(
            [
                np.maximum(frame["iGlob"], 0.0),
                # ExoPrompt GT mixes representations: these two outdoor
                # columns are already kg/m3, while co2Air is mg/m3 and vpAir Pa.
                frame["co2Out"].to_numpy(dtype=float),
                outside_temperature,
                frame["vpOut"].to_numpy(dtype=float),
                np.clip(
                    frame[["roof", "sideLee", "sideWind"]].max(axis=1), 0.0, 1.0
                ),
                _SOLAR_PAR
                * _ROOF_SOLAR_TRANSMISSION
                * np.maximum(frame["iGlob"], 0.0)
                + _LAMP_PPFD * np.clip(lamp + interlamp, 0.0, 1.0),
                1.0 - np.clip(frame["shScr"], 0.0, 1.0),
                1.0 - np.clip(frame["blScr"], 0.0, 1.0),
                pipe_delta + grow_delta,
                np.maximum(frame["extCo2"], 0.0),
            ]
        )
        stamps, states, signals = _resample(frame["date"], states, signals, self.dt)
        if states.shape[1] != 3 or signals.shape[1] != len(SIGNAL_NAMES):
            raise ValueError("unexpected GreenLight transition shape")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(signals)):
            raise ValueError(f"non-finite GreenLight values for {domain}")
        self._quality[domain] = DataQuality(
            source_rows=len(frame),
            output_rows=len(states),
            repaired_indoor_temperature_points=repaired,
            source_step_seconds=300.0,
            output_step_seconds=self.dt,
        )
        return GreyboxTransitions("greenlight_real_2009_2010", domain, stamps, states, signals)

    def quality(self, domain: str) -> DataQuality:
        if domain not in self._quality:
            self.transitions(domain)
        return self._quality[domain]

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for domain in self.domains():
            path = self._path(domain)
            digest.update(path.relative_to(self.root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()


class ExoPromptSyntheticDataset:
    """Inventory and load GreenLight-simulated ExoPrompt trajectories."""

    def __init__(self, *, root: Optional[str | Path] = None, dt: float = 900.0):
        self.root = resolve_greenlight_root(root)
        self.dt = float(dt)

    def inventory(self) -> tuple[SyntheticTrajectory, ...]:
        trajectories = []
        roots = (
            ("new_world_sim", self.root / "new_world_sim" / "new_world_sim"),
            ("c_leakage", _repo_root() / "data" / "ExoPrompt_c_leakage"),
        )
        for collection, base in roots:
            if not base.exists():
                continue
            for path in sorted(base.rglob("*.csv")):
                if "__MACOSX" in path.parts or path.name.lower() in {"gt.csv"}:
                    continue
                stem = path.stem.lower()
                lighting = "led" if "_led_" in stem else "hps" if "_hps_" in stem else "unknown"
                location = stem.split("_")[0]
                trajectories.append(
                    SyntheticTrajectory(path, collection, path.parent.name, location, lighting)
                )
        return tuple(trajectories)

    @staticmethod
    def _column(frame: pd.DataFrame, prefix: str) -> np.ndarray:
        matches = [column for column in frame.columns if column.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"expected one column starting {prefix!r}, found {matches}")
        return frame[matches[0]].to_numpy(dtype=float)

    def transitions(self, trajectory: SyntheticTrajectory | str | Path) -> GreyboxTransitions:
        item = trajectory
        if not isinstance(item, SyntheticTrajectory):
            path = Path(item).resolve()
            matches = [record for record in self.inventory() if record.path.resolve() == path]
            if not matches:
                raise ValueError(f"path is not in ExoPrompt inventory: {path}")
            item = matches[0]
        frame = pd.read_csv(item.path)
        def column(prefix):
            return self._column(frame, prefix)
        temperature, _ = _repair_indoor_temperature(column("Indoor temperature"))
        outside_temperature = column("Outdoor temperature")
        state = np.column_stack(
            [
                column("Indoor CO2 concentration (mg") * 1e-6,
                temperature,
                vapor_pressure_to_density(column("Indoor vapor pressure"), temperature),
            ]
        )
        lamp = np.clip(column("Lamp status"), 0.0, 1.0)
        above_canopy = np.maximum(column("Global radiation above the canopy"), 0.0)
        signals = np.column_stack(
            [
                np.maximum(column("Global solar radiation"), 0.0),
                column("Outdoor CO2 concentration") * 1e-6,
                outside_temperature,
                vapor_pressure_to_density(column("Outdoor vapor pressure"), outside_temperature),
                np.clip(column("Roof ventilation position"), 0.0, 1.0),
                _SOLAR_PAR * above_canopy + (_LAMP_PPFD - _SOLAR_PAR * 65.26) * lamp,
                1.0 - np.clip(column("Thermal screen position"), 0.0, 1.0),
                1.0 - np.clip(column("Blackout screen position"), 0.0, 1.0),
                np.maximum(column("Pipe rail temperature") - temperature, 0.0)
                + np.maximum(column("Grow pipe temperature") - temperature, 0.0),
                np.clip(column("CO2 injection valve position"), 0.0, 1.0),
            ]
        )
        stamps, state, signals = _resample(frame["Time"], state, signals, self.dt)
        domain = f"{item.collection}:{item.location}:{item.lighting}:{item.scenario}"
        return GreyboxTransitions("exoprompt_synthetic", domain, stamps, state, signals)


__all__ = [
    "DATASET_ID",
    "DataQuality",
    "ExoPromptSyntheticDataset",
    "GreenLightMeasuredDataset",
    "SyntheticTrajectory",
    "resolve_greenlight_root",
    "vapor_pressure_to_density",
]
