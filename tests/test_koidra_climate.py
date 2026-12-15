import numpy as np

from modeling.koidra_climate import KoidraClimateDataset
from modeling.koidra_greybox import KoidraGreyboxDataset, SIGNAL_NAMES


def test_koidra_v1_greybox_signal_alignment(tmp_path):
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
                "Date,Tair,Rhair,CO2air,VentLee,VentWind,PARin,EnScr,BlckScr,Tpipe,CO2reg",
                "2/1/2022 0:00,15,70,450,0,10,0,100,100,0,1",
                "2/1/2022 0:15,16,72,500,20,30,100,50,60,30,2",
                "2/1/2022 0:30,17,74,550,40,50,200,0,20,35,2",
            ]
        )
    )

    transition = KoidraGreyboxDataset("2022.1", root=tmp_path, dt=900).transitions(
        "Reference"
    )
    assert transition.xi.shape == (2, 3 + len(SIGNAL_NAMES))
    assert np.isclose(
        transition.signals[1, SIGNAL_NAMES.index("positive_pipe_air_delta_C")], 14
    )
    assert transition.signals[1, SIGNAL_NAMES.index("co2_dose_proxy")] == 1.0


def test_koidra_v2_climate_transition_alignment(tmp_path):
    (tmp_path / "Reference").mkdir()
    (tmp_path / "weather.csv").write_text(
        "\n".join(
            [
                "timestamp,T_Out,rad_Out,rh_Out",
                "2022-05-03 00:00:00,10,0,80",
                "2022-05-03 00:15:00,11,100,75",
                "2022-05-03 00:30:00,12,200,70",
            ]
        )
    )
    (tmp_path / "Reference" / "climate_data.csv").write_text(
        "\n".join(
            [
                "timestamp,co2_Air,rh_Air,T_Air,lee_vent,wind_vent,par,thermal_opening,blackout_opening",
                "2022-05-03 00:00:00,450,70,20,0,10,0,100,100",
                "2022-05-03 00:15:00,500,72,21,20,30,100,50,60",
                "2022-05-03 00:30:00,550,74,22,40,50,200,0,20",
            ]
        )
    )

    dataset = KoidraClimateDataset("2022.2", root=tmp_path, dt=900)
    transition = dataset.transitions("Reference")

    assert dataset.teams() == ("Reference",)
    assert transition.xi.shape == (2, 7)
    assert transition.eta.shape == (2, 3)
    assert np.allclose(transition.xi[1, :3], transition.eta[0])
    assert np.all(np.isfinite(transition.xi))

    greybox = KoidraGreyboxDataset("2022.2", root=tmp_path, dt=900).transitions(
        "Reference"
    )
    assert greybox.xi.shape == (2, 3 + len(SIGNAL_NAMES))
    assert np.isclose(greybox.signals[1, SIGNAL_NAMES.index("vent_fraction")], 0.25)
    assert np.isclose(greybox.signals[1, SIGNAL_NAMES.index("PAR_in_umol_m2_s")], 100)
    assert np.all(greybox.signals[:, -2:] == 0.0)
