from pathlib import Path

import numpy as np

import modeling.koidra_lettuce as koidra
from modeling.koidra_lettuce import (
    KOIDRA_MEASUREMENT_PROTOCOL,
    KOIDRA_PROGRESS_ROLE,
    KoidraLettuceDataset,
    KoidraLettuceWeather,
    resolve_koidra_lettuce_root,
)


def test_koidra_auto_discovers_sibling_cea_folder(tmp_path, monkeypatch):
    repo = tmp_path / "project" / "code"
    repo.mkdir(parents=True)
    expected = (repo.parent / koidra._DATASET_RELATIVE).resolve()
    expected.mkdir(parents=True)
    monkeypatch.delenv("CEA_KOIDRA_LETTUCE_ROOT", raising=False)
    monkeypatch.setattr(koidra, "_repo_root", lambda: Path(repo))

    assert resolve_koidra_lettuce_root() == expected


def test_koidra_relocates_a_missing_recorded_absolute_root(tmp_path, monkeypatch):
    repo = tmp_path / "project" / "code"
    repo.mkdir(parents=True)
    expected = (repo.parent / koidra._DATASET_RELATIVE).resolve()
    expected.mkdir(parents=True)
    monkeypatch.delenv("CEA_KOIDRA_LETTUCE_ROOT", raising=False)
    monkeypatch.setattr(koidra, "_repo_root", lambda: Path(repo))

    assert (
        resolve_koidra_lettuce_root(tmp_path / "retired" / "Koidra.AGC2022.1")
        == expected
    )


def test_koidra_weather_interface_and_determinism(tmp_path):
    (tmp_path / "weather.csv").write_text(
        "\n".join(
            [
                "Date,Tout ,Rhout,Iglob,AbsHumOut",
                "2/1/2022 0:00,5.0,80.0,0.0,5.0",
                "2/1/2022 0:15,7.0,70.0,100.0,6.0",
                "2/1/2022 0:30,9.0,60.0,200.0,7.0",
            ]
        )
    )

    weather = KoidraLettuceWeather(root=tmp_path, dt=900.0)
    d0 = weather.at(0.0)
    assert np.allclose(d0, weather.at(0.0))
    assert d0.shape == (4,)
    assert d0[0] == 0.0
    assert np.isclose(d0[3], 0.005)

    mid = weather.at(450.0)
    assert np.isclose(mid[0], 50.0)
    assert np.isclose(mid[2], 6.0)
    assert weather.trajectory(3).shape == (3, 4)


def test_koidra_measured_transition_builder(tmp_path):
    (tmp_path / "Reference").mkdir()
    (tmp_path / "weather.csv").write_text(
        "\n".join(
            [
                "Date,Tout,Rhout,Iglob,AbsHumOut",
                "2/1/2022 0:00,5,80,0,5",
                "2/1/2022 0:15,6,80,100,5.5",
                "2/1/2022 0:30,7,80,200,6",
            ]
        )
    )
    (tmp_path / "Reference" / "GreenhouseClimate.csv").write_text(
        "\n".join(
            [
                "Date,Tair,Rhair,CO2air,VentLee,VentWind,Tpipe,CO2reg",
                "2/1/2022 0:00,15,70,450,0,0,0,1",
                "2/1/2022 0:15,16,72,500,20,10,30,2",
                "2/1/2022 0:30,17,74,550,40,20,35,2",
            ]
        )
    )
    (tmp_path / "Reference" / "GreenhouseControls.csv").write_text("Date,CO2_vip\n")
    (tmp_path / "Reference" / "PlantDensity.csv").write_text(
        "Date,Plant Density\n2/1/2022,80\n2/2/2022,70\n"
    )
    (tmp_path / "Reference" / "PlantWeight.csv").write_text(
        "timestamp; dry_weight; fresh_weight\n"
        "02/01/2022; [1.0, 1.2]; [10, 12]\n"
        "02/02/2022; [3.0, 3.2]; [30, 32]\n"
    )

    transitions = KoidraLettuceDataset(tmp_path, dt=900).transitions("Reference")
    assert transitions.xi.shape == (2, 10)
    assert transitions.eta.shape == (2, 3)
    assert np.allclose(transitions.xi[1, :3], transitions.eta[0])
    assert transitions.action_mapping == "koidra_proxy_v1"
    assert transitions.measurement_protocol == KOIDRA_MEASUREMENT_PROTOCOL
    assert transitions.state_channels == ("C", "T", "H")
    assert transitions.progress_role == KOIDRA_PROGRESS_ROLE
    assert transitions.biomass_dry_g_head.shape == (2,)
    assert np.all(np.isfinite(transitions.xi))

    # A future destructive harvest can change audit metadata, but it cannot
    # change any 15-minute model input or response because biomass is never
    # interpolated into the transition tensors.
    before_xi, before_eta = transitions.xi.copy(), transitions.eta.copy()
    (tmp_path / "Reference" / "PlantWeight.csv").write_text(
        "timestamp; dry_weight; fresh_weight\n"
        "02/01/2022; [1.0, 1.2]; [10, 12]\n"
        "02/02/2022; [3000.0, 3200.0]; [30, 32]\n"
    )
    changed = KoidraLettuceDataset(tmp_path, dt=900).transitions("Reference")
    np.testing.assert_allclose(changed.xi, before_xi)
    np.testing.assert_allclose(changed.eta, before_eta)
    assert not np.allclose(changed.biomass_dry_g_head, transitions.biomass_dry_g_head)
