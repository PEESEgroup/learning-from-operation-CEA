import math
from pathlib import Path

import pytest

from common.config import load_config
from scripts import run_35day_benchmark as benchmark
from scripts import run_koidra_weather_benchmark as koidra


def test_explicit_koidra_configs_preserve_canonical_controller_contracts():
    derivation = koidra._validate_config_derivation()
    assert len(derivation) == 7
    assert {
        item["allowed_differences"] for item in derivation
    } == {"model.weather_source,run.tag"}

    configs = [
        ((koidra.ROOT / path).resolve(), load_config(koidra.ROOT / path))
        for path in koidra.KOIDRA_CONFIGS
    ]
    contract = benchmark._validate_formal_comparison_contract(
        configs, reference=koidra.REFERENCE, root=koidra.ROOT
    )

    assert contract["shared_config"]["model"]["weather_source"] == (
        "koidra_lettuce_2022_1"
    )
    assert contract["reference"] == "icmpc_koidra_weather"
    assert contract["mpc_family_shared_config"]["r_effort"] == 0.0


def test_koidra_horizon_policy_preserves_the_35_day_crop_cycle():
    assert koidra._horizon_role(35.0, False) == "formal_35_day_crop_cycle"
    assert koidra._horizon_role(0.02, False) == (
        "partial_smoke_or_diagnostic_only"
    )
    with pytest.raises(ValueError, match="change the crop-cycle protocol"):
        koidra._horizon_role(42.99, False)
    assert koidra._horizon_role(42.99, True) == (
        "nonstandard_crop_cycle_extension"
    )
    for invalid in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            koidra._horizon_role(invalid, False)


def test_external_weather_input_enters_integrity_fingerprint(tmp_path):
    weather_file = tmp_path / "weather.csv"
    weather_file.write_text("timestamp,rad_Out\n2022-02-01,0\n", encoding="utf-8")
    snapshot = benchmark._fingerprint_snapshot(
        tmp_path, [], [], [], [weather_file]
    )
    assert set(snapshot["external_input_sha256"]) == {
        Path("weather.csv").as_posix()
    }
    assert len(snapshot["external_input_sha256"]["weather.csv"]) == 64
