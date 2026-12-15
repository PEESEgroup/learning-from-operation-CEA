import numpy as np
from modeling.van_henten import VanHentenModel, saturation_vapour_conc


def test_saturation_monotonic():
    T = np.linspace(5, 35, 10)
    chi = np.array([saturation_vapour_conc(t, VanHentenModel().p) for t in T])
    assert np.all(np.diff(chi) > 0)  # saturation vapour rises with temperature


def test_biomass_grows_in_light():
    m = VanHentenModel()
    x = np.array([0.05, 1.2e-3, 20.0, 0.012])  # W, CO2, T, H
    u = np.array([1.0, 1.0, 60.0])
    d = np.array([400.0, 7.4e-4, 8.0, 0.006])  # daylight
    x1 = m.step(x, u, d, dt=900.0)
    assert x1[0] > x[0]  # dry weight increases


def test_heating_raises_temperature():
    m = VanHentenModel()
    x = np.array([0.05, 1.0e-3, 12.0, 0.008])
    d = np.array([0.0, 7.4e-4, 5.0, 0.005])  # night, cold outside
    hot = m.step(x, np.array([0, 0, 150.0]), d, 900.0)
    cold = m.step(x, np.array([0, 0, 0.0]), d, 900.0)
    assert hot[2] > cold[2]


def test_output_ranges():
    m = VanHentenModel()
    y = m.output(np.array([0.1, 8e-4, 20.0, 0.012]))
    W_g, ppm, T, rh = y
    assert W_g == 100.0 and 300 < ppm < 700 and T == 20.0 and 0 <= rh <= 120
