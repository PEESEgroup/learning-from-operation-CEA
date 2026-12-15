from pathlib import Path

import numpy as np
import pandas as pd

from modeling.greenlight_data import GreenLightMeasuredDataset, vapor_pressure_to_density
from modeling.koidra_greybox import SIGNAL_NAMES


def _write_domain(root: Path, domain: str):
    target = root / "gt" / "gt" / domain
    target.mkdir(parents=True)
    rows = 7
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2009-10-19 15:15", periods=rows, freq="5min"),
            "iGlob": np.arange(rows) * 10.0,
            "tOut": np.full(rows, 10.0),
            "vpOut": np.full(rows, 0.0045),
            "co2Out": np.full(rows, 700e-6),
            "wind": np.ones(rows),
            "tSky": np.zeros(rows),
            "tSoOut": np.zeros(rows),
            "tAir": [20.0, 20.1, 1.9, 20.3, 20.4, 20.5, 20.6],
            "vpAir": np.full(rows, 1200.0),
            "co2Air": np.full(rows, 800.0),
            "shScr": np.zeros(rows),
            "blScr": np.ones(rows),
            "roof": np.linspace(0.0, 0.6, rows),
            "tPipe": np.full(rows, 25.0),
            "tGroPipe": np.full(rows, 20.0),
            "lamp": np.ones(rows),
            "intLamp": np.zeros(rows),
            "extCo2": np.linspace(0.0, 1.0, rows),
            "sideLee": np.zeros(rows),
            "sideWind": np.zeros(rows),
        }
    )
    frame.to_csv(target / f"gt_{domain}_timeseries.csv", index=False)


def test_vapor_pressure_density_is_physical():
    density = vapor_pressure_to_density(2338.8, 20.0)
    assert np.isclose(density, 0.01728, rtol=0.01)


def test_measured_loader_converts_repairs_and_interval_averages(tmp_path):
    _write_domain(tmp_path, "hps")
    _write_domain(tmp_path, "led")
    dataset = GreenLightMeasuredDataset(root=tmp_path, dt=900.0)
    transitions = dataset.transitions("hps")

    assert transitions.states.shape == (3, 3)
    assert transitions.signals.shape == (3, len(SIGNAL_NAMES))
    assert np.allclose(transitions.timestamps, [0.0, 900.0, 1800.0])
    assert np.isclose(transitions.states[0, 0], 800e-6)
    assert np.isclose(transitions.signals[0, 1], 700e-6)
    assert np.isclose(transitions.signals[0, 3], 0.0045)
    assert transitions.states[1, 1] == 20.3
    assert np.isclose(transitions.signals[0, 0], 10.0)
    assert np.isclose(transitions.signals[0, 4], 0.1)
    assert np.isclose(transitions.signals[0, 6], 1.0)
    assert np.isclose(transitions.signals[0, 7], 0.0)
    assert dataset.quality("hps").repaired_indoor_temperature_points == 1
