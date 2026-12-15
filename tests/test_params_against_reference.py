"""Guard the primary-source benchmark values audited on 2026-07-12."""

from dataclasses import asdict

from common.params import EconomicParams, VanHentenParams


def test_van_henten_primary_source_parameter_contract():
    params = asdict(VanHentenParams())
    expected = {
        "c_ab": 0.544,
        "c_resp": 2.65e-7,
        "c_lai": 53.0,
        "c_rad_photo": 3.55e-9,
        "c_co2_1": 5.11e-6,
        "c_co2_2": 2.3e-4,
        "c_co2_3": 6.29e-4,
        "c_gamma": 5.2e-5,
        "c_cap_co2": 4.1,
        "c_resp_co2": 4.87e-7,
        "c_leak": 7.5e-5,
        "c_cap_q": 3.0e4,
        "c_vent_q": 1290.0,
        "c_trans_q": 6.1,
        "c_rad_q": 0.2,
        "c_cap_h": 4.1,
        "c_trans_mass": 3.6e-3,
        "c_v0": 0.85,
        "c_v1": 611.0,
        "c_h2o": 18.0,
        "c_v2": 8314.0,
        "c_v3": 273.15,
        "c_v4": 17.4,
        "c_v5": 239.0,
    }
    assert params == expected


def test_historical_economic_index_contract():
    assert asdict(EconomicParams()) == {
        "price_fixed": 1.8,
        "price_per_kg": 16.0,
        "cost_heat": 6.35e-9,
        "cost_co2": 0.42,
    }
