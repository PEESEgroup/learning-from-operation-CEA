"""Load the local Koidra AGC 2022 lettuce dataset.

The current CEA control model expects a weather object with the same small
interface as ``SyntheticWeather``:

    at(t_seconds) -> [I, C_out, T_out, H_out]
    trajectory(n_steps, t0=0.0) -> array

This module adapts the best local lettuce dataset found in the parent CEA data
folder, without committing the raw files into this repository.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from modeling.van_henten import saturation_vapour_conc
from modeling.weather import ppm_to_kg_m3
from common.params import VanHentenParams


DATASET_ID = "koidra_lettuce_2022_1"
KOIDRA_MEASUREMENT_PROTOCOL = "koidra_climate_cth_no_biomass_interpolation_v2"
KOIDRA_STATE_CHANNELS = ("C", "T", "H")
KOIDRA_PROGRESS_ROLE = "normalized_within_team_time_not_measured_plant_stage"
KOIDRA_INPUT_CHANNELS = (
    "C",
    "T",
    "H",
    "u_co2_proxy",
    "u_vent_proxy",
    "u_heat_proxy",
    "I_out",
    "C_out",
    "T_out",
    "H_out",
)
_OUTDOOR_CO2_PPM = 420.0
_DATASET_RELATIVE = Path(
    "CEA project/Data_and_Documents-20260701T215200Z-3-001/Data_and_Documents/"
    "from_CEA_open_dataset/GH_Lettuce/Koidra.AGC2022.1"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_koidra_lettuce_root(root: Optional[str | Path] = None) -> Path:
    """Resolve the Koidra AGC2022.1 lettuce dataset root.

    Resolution order:
    1. explicit ``root`` argument;
    2. ``CEA_KOIDRA_LETTUCE_ROOT`` environment variable;
    3. ``data/external/koidra_lettuce_2022_1`` inside this repo;
    4. a checkout of the dataset placed beside the repository.

    See ``data/README.md`` for where to obtain the dataset and which layout each
    candidate expects.
    """

    missing_explicit: Optional[Path] = None
    if root:
        explicit = Path(root).expanduser().resolve()
        if explicit.exists():
            return explicit
        missing_explicit = explicit

    env_root = os.environ.get("CEA_KOIDRA_LETTUCE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    repo = _repo_root()
    candidates = [
        repo / "data" / "external" / DATASET_ID,
        # Fallbacks for a dataset checkout kept beside the repository rather than
        # inside it: one level up, then two, for repositories nested one deeper.
        repo.parent / _DATASET_RELATIVE,
        repo.parents[1] / _DATASET_RELATIVE
        if len(repo.parents) > 1
        else repo / _DATASET_RELATIVE,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return missing_explicit if missing_explicit is not None else candidates[-1].resolve()


def _clean_header(row: Dict[str, str]) -> Dict[str, str]:
    return {str(k).strip(): v for k, v in row.items()}


def _float(value: str | None, default: float = np.nan) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _parse_time(text: str) -> datetime:
    text = text.strip()
    for fmt in (
        "%m/%d/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%m/%d/%Y",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"unsupported timestamp format: {text!r}")


def _rh_to_abs_humidity(T_c: float, rh_percent: float) -> float:
    sat = saturation_vapour_conc(T_c, VanHentenParams())
    return float(max(rh_percent, 0.0) / 100.0 * sat)


def _read_weather_rows(path: Path) -> Tuple[np.ndarray, np.ndarray, datetime]:
    if not path.exists():
        raise FileNotFoundError(f"Koidra lettuce weather file not found: {path}")

    times: List[datetime] = []
    values: List[np.ndarray] = []
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = _clean_header(raw)
            if not row.get("Date"):
                continue

            stamp = _parse_time(row["Date"])
            T_out = _float(row.get("Tout"), _float(row.get("T_Out")))
            rh_out = _float(row.get("Rhout"), _float(row.get("rh_Out")))
            radiation = max(_float(row.get("Iglob"), _float(row.get("rad_Out"), 0.0)), 0.0)

            # Koidra AGC2022.1 supplies outdoor absolute humidity in g/m3.  Fall
            # back to RH -> absolute humidity when that column is absent.
            abs_h_g = _float(row.get("AbsHumOut"))
            H_out = abs_h_g / 1000.0 if np.isfinite(abs_h_g) else _rh_to_abs_humidity(T_out, rh_out)
            C_out = ppm_to_kg_m3(_OUTDOOR_CO2_PPM, T_out)

            if not all(np.isfinite(v) for v in (radiation, C_out, T_out, H_out)):
                continue
            times.append(stamp)
            values.append(np.array([radiation, C_out, T_out, H_out], dtype=float))

    if not values:
        raise ValueError(f"no usable weather rows found in {path}")

    t0 = times[0]
    seconds = np.array([(t - t0).total_seconds() for t in times], dtype=float)
    return seconds, np.vstack(values), t0


@dataclass(frozen=True)
class KoidraSeries:
    """Simple container for loaded time-series arrays."""

    name: str
    time_s: np.ndarray
    columns: Tuple[str, ...]
    values: np.ndarray
    start: datetime


@dataclass(frozen=True)
class KoidraTransitions:
    """Measured 15-minute climate transitions for one greenhouse team.

    ``states`` contains only measured/resampled ``[C, T, H]``.  Sparse
    destructive dry weights remain separate audit metadata and are never
    interpolated into a 15-minute input or prediction target.  Koidra does not
    publish actuator flows in Van Henten units, so ``actions`` use the
    documented ``koidra_proxy_v1`` mapping from realised actuator status.
    """

    team: str
    time_s: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    disturbances: np.ndarray
    progress: np.ndarray
    biomass_sample_time_s: np.ndarray
    biomass_dry_g_head: np.ndarray
    action_mapping: str = "koidra_proxy_v1"
    measurement_protocol: str = KOIDRA_MEASUREMENT_PROTOCOL
    state_channels: Tuple[str, ...] = KOIDRA_STATE_CHANNELS
    progress_role: str = KOIDRA_PROGRESS_ROLE

    @property
    def xi(self) -> np.ndarray:
        return np.concatenate([self.states[:-1], self.actions[:-1], self.disturbances[:-1]], axis=1)

    @property
    def eta(self) -> np.ndarray:
        return self.states[1:].copy()


class KoidraLettuceWeather:
    """Deterministic weather replay from Koidra AGC2022.1 lettuce data."""

    def __init__(self, root: Optional[str | Path] = None, dt: float = 900.0):
        self.root = resolve_koidra_lettuce_root(root)
        self.dt = dt
        self.time_s, self.values, self.start = _read_weather_rows(self.root / "weather.csv")
        self.duration_seconds = float(self.time_s[-1])
        self.duration_days = self.duration_seconds / 86400.0

    def at(self, t_seconds: float) -> np.ndarray:
        t = float(t_seconds)
        if t < self.time_s[0] or t > self.time_s[-1]:
            raise IndexError(
                f"weather request t={t} is outside Koidra coverage "
                f"[{self.time_s[0]}, {self.time_s[-1]}] seconds"
            )
        cols = [np.interp(t, self.time_s, self.values[:, j]) for j in range(self.values.shape[1])]
        return np.array(cols, dtype=float)

    def mean_at(self, t_seconds: float) -> np.ndarray:
        """Real-data replay is already deterministic, so mean == realised."""

        return self.at(t_seconds)

    def trajectory(self, n_steps: int, t0: float = 0.0) -> np.ndarray:
        return np.stack([self.at(t0 + k * self.dt) for k in range(n_steps)], axis=0)


class KoidraLettuceDataset:
    """Convenience accessors for AGC2022.1 lettuce climate/control/crop files."""

    def __init__(self, root: Optional[str | Path] = None, dt: float = 900.0):
        self.root = resolve_koidra_lettuce_root(root)
        self.dt = dt

    def weather(self) -> KoidraLettuceWeather:
        return KoidraLettuceWeather(self.root, dt=self.dt)

    def teams(self) -> Tuple[str, ...]:
        return tuple(
            sorted(
                p.name
                for p in self.root.iterdir()
                if p.is_dir() and (p / "GreenhouseClimate.csv").exists()
            )
        )

    def load_numeric_csv(
        self, relative_path: str | Path, time_column: str = "Date"
    ) -> KoidraSeries:
        path = self.root / relative_path
        if not path.exists():
            raise FileNotFoundError(path)

        stamps: List[datetime] = []
        rows: List[List[float]] = []
        columns: Optional[List[str]] = None
        with path.open(newline="", errors="replace") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                row = _clean_header(raw)
                if columns is None:
                    columns = [
                        c.strip() for c in (reader.fieldnames or []) if c.strip() != time_column
                    ]
                stamp_text = row.get(time_column)
                if not stamp_text:
                    continue
                stamps.append(_parse_time(stamp_text))
                rows.append([_float(row.get(c)) for c in columns])

        if columns is None or not rows:
            raise ValueError(f"no usable rows found in {path}")

        start = stamps[0]
        time_s = np.array([(t - start).total_seconds() for t in stamps], dtype=float)
        return KoidraSeries(
            name=str(relative_path),
            time_s=time_s,
            columns=tuple(columns),
            values=np.array(rows, dtype=float),
            start=start,
        )

    def climate(self, team: str = "Reference") -> KoidraSeries:
        return self.load_numeric_csv(Path(team) / "GreenhouseClimate.csv")

    def controls(self, team: str = "Reference") -> KoidraSeries:
        return self.load_numeric_csv(Path(team) / "GreenhouseControls.csv")

    def transition_fingerprint(self, teams: Optional[Tuple[str, ...]] = None) -> str:
        """SHA-256 of every raw file used by the transition builder."""

        selected = teams or self.teams()
        files = [self.root / "weather.csv"]
        for team in selected:
            files.extend(
                [
                    self.root / team / "GreenhouseClimate.csv",
                    self.root / team / "PlantWeight.csv",
                ]
            )
        digest = hashlib.sha256()
        for path in sorted(files):
            if not path.is_file():
                raise FileNotFoundError(path)
            # Use a platform-independent relative-path representation so the
            # same raw files have the same fingerprint on Windows/macOS/Linux.
            digest.update(path.relative_to(self.root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    @staticmethod
    def _interp(time_s: np.ndarray, values: np.ndarray, query_s: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(time_s) & np.isfinite(values)
        if finite.sum() < 2:
            raise ValueError("a Koidra transition channel has fewer than two finite samples")
        return np.interp(query_s, time_s[finite], values[finite])

    def plant_weight(self, team: str = "Reference") -> Tuple[List[datetime], np.ndarray]:
        """Return destructive-sample dates and mean dry weight [g/head]."""

        path = self.root / team / "PlantWeight.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        dates: List[datetime] = []
        dry_mean: List[float] = []
        with path.open(errors="replace") as f:
            reader = csv.reader(f, delimiter=";")
            next(reader, None)
            for row in reader:
                if len(row) < 2 or not row[0].strip() or not row[1].strip():
                    continue
                try:
                    samples = np.asarray(ast.literal_eval(row[1].strip()), dtype=float)
                except (SyntaxError, ValueError):
                    continue
                samples = samples[np.isfinite(samples)]
                if samples.size:
                    dates.append(_parse_time(row[0]))
                    dry_mean.append(float(samples.mean()))
        if len(dates) < 2:
            raise ValueError(f"fewer than two dry-weight dates found in {path}")
        return dates, np.asarray(dry_mean, dtype=float)

    def transitions(
        self,
        team: str = "Reference",
        *,
        dt: Optional[float] = None,
        pipe_heat_w_m2_k: float = 5.0,
    ) -> KoidraTransitions:
        """Build measured ``(z_t, u_t, d_t) -> z_{t+1}`` transitions.

        Here ``z=[C,T,H]`` contains only the high-frequency climate channels.
        Sparse destructive dry weight is returned separately for stage audits;
        it is never interpolated, used as a regressor, or used as a target.

        Action mapping ``koidra_proxy_v1``:
        ``CO2reg`` enum 1/2 -> 0/maximum CO2 supply; mean realised vent opening
        [%] -> Van Henten ventilation range; positive pipe-air temperature
        difference -> heating power using ``pipe_heat_w_m2_k``. These proxies
        are suitable for system identification but are not metered energy data.
        """

        dt = float(self.dt if dt is None else dt)
        if dt <= 0 or pipe_heat_w_m2_k <= 0:
            raise ValueError("dt and pipe_heat_w_m2_k must be positive")
        if team not in self.teams():
            raise ValueError(f"unknown Koidra team {team!r}; available={self.teams()}")

        climate = self.climate(team)
        weather = self.weather()
        weight_dates, dry_g_head = self.plant_weight(team)

        def relative_seconds(start: datetime, time_s: np.ndarray) -> np.ndarray:
            return (start - climate.start).total_seconds() + np.asarray(time_s, dtype=float)

        climate_t = climate.time_s
        weather_t = relative_seconds(weather.start, weather.time_s)
        weight_t = np.array([(stamp - climate.start).total_seconds() for stamp in weight_dates])
        start = max(climate_t[0], weather_t[0])
        end = min(climate_t[-1], weather_t[-1])
        first = np.ceil(start / dt) * dt
        last = np.floor(end / dt) * dt
        grid = np.arange(first, last + 0.5 * dt, dt)
        if grid.size < 2:
            raise ValueError(f"no overlapping transition window for Koidra team {team}")

        def climate_column(name: str) -> np.ndarray:
            return self._interp(climate_t, climate.values[:, climate.columns.index(name)], grid)

        T = climate_column("Tair")
        rh = climate_column("Rhair")
        co2_ppm = climate_column("CO2air")
        C = ppm_to_kg_m3(co2_ppm, T)
        H = rh / 100.0 * saturation_vapour_conc(T, VanHentenParams())
        states = np.column_stack([C, T, H])

        co2_status = climate_column("CO2reg")
        vent_pct = 0.5 * (climate_column("VentLee") + climate_column("VentWind"))
        pipe_temperature = climate_column("Tpipe")
        u_co2 = np.clip(co2_status - 1.0, 0.0, 1.0) * 1.2
        u_vent = np.clip(vent_pct / 100.0, 0.0, 1.0) * 7.5
        u_heat = np.clip(pipe_heat_w_m2_k * np.maximum(pipe_temperature - T, 0.0), 0.0, 150.0)
        actions = np.column_stack([u_co2, u_vent, u_heat])

        disturbances = np.column_stack(
            [self._interp(weather_t, weather.values[:, j], grid) for j in range(4)]
        )
        progress = (grid - grid[0]) / max(grid[-1] - grid[0], dt)
        arrays = (states, actions, disturbances, progress)
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError(f"non-finite values remain in Koidra transitions for {team}")
        return KoidraTransitions(
            team=team,
            time_s=grid,
            states=states,
            actions=actions,
            disturbances=disturbances,
            progress=progress,
            biomass_sample_time_s=weight_t,
            biomass_dry_g_head=dry_g_head,
        )


def build_weather(source: str, root: Optional[str | Path] = None, dt: float = 900.0):
    """Build a weather provider from a config string."""

    if source in ("", "synthetic", None):
        return None
    if source in (DATASET_ID, "koidra", "koidra_lettuce"):
        return KoidraLettuceWeather(root=root, dt=dt)
    raise ValueError(f"unknown weather_source: {source}")
