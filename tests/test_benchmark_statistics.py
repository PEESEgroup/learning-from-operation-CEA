from scripts.run_35day_benchmark import paired_tests, summarize


def _rows():
    rows = []
    for weather_seed in range(3):
        for regime_idx in range(5):
            base = 10.0 + weather_seed + 0.1 * regime_idx
            for label, offset in (("reference", 0.0), ("candidate", 2.0)):
                row = {
                    "label": label,
                    "status": "ok",
                    "seed": weather_seed,
                    "regime_idx": regime_idx,
                }
                for metric in (
                    "profit",
                    "energy",
                    "resource_cost",
                    "heating_kwh",
                    "co2_kg",
                    "yield",
                    "viol_T",
                    "viol_RH",
                    "viol_CO2",
                    "fallback_rate",
                    "solver_nonoptimal",
                    "mean_T",
                    "mean_RH",
                ):
                    row[metric] = base + offset
                rows.append(row)
    return rows


def test_summary_uses_crossed_design_axes():
    item = summarize(_rows())["candidate"]["metrics"]["profit"]
    assert item["n_weather_seeds"] == 3
    assert item["n_regimes"] == 5
    assert item["n_cells"] == 15
    assert item["descriptive_range_method"].startswith(
        "crossed percentile resampling"
    )
    assert item["descriptive_range_interpretation"].endswith(
        "not a population confidence interval"
    )
    assert item["crossed_design_available"] is True
    assert not any(key.startswith("ci95") for key in item)


def test_paired_effect_has_descriptive_crossed_range_without_p_value():
    item = paired_tests(_rows(), "reference")["candidate"]["profit"]
    assert item["mean_difference_vs_reference"] == 2.0
    assert item["descriptive_crossed_range_low"] == 2.0
    assert item["descriptive_crossed_range_high"] == 2.0
    assert item["descriptive_range_interpretation"].endswith(
        "not a population confidence interval"
    )
    assert not any(key.startswith("ci95") for key in item)
    assert "p_value" not in item
