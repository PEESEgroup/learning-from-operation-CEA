import numpy as np
import pytest

from common.config import ExperimentConfig, validate_config
from modeling.weather import SyntheticWeather


def test_synthetic_weather_is_repeatable_at_same_time():
    weather = SyntheticWeather(seed=7)
    d0 = weather.at(3600.0)
    d1 = weather.at(3600.0)
    assert np.allclose(d0, d1)


def test_all_four_synthetic_seasons_are_explicit_and_distinct():
    expected = {
        "winter": (5.0, 350.0),
        "spring": (12.0, 600.0),
        "summer": (18.0, 850.0),
        "autumn": (8.0, 400.0),
    }
    for season, (temperature, radiation) in expected.items():
        weather = SyntheticWeather(seed=0, season=season)
        assert weather.mean_at(0.33 * 86400.0)[2] == pytest.approx(temperature)
        assert weather.mean_at(0.50 * 86400.0)[0] == pytest.approx(radiation)


def test_unknown_season_fails_configuration_validation():
    cfg = ExperimentConfig()
    cfg.model.season = "monsoon"
    with pytest.raises(ValueError, match="model.season"):
        validate_config(cfg)
