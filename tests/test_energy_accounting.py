"""Unit tests for the electrified supply-conversion layer.

The layer only post-processes accepted trajectories, so its failure mode is a
silently wrong constant or a mixed unit rather than a crash.  These tests pin
the conversion chain, the two price conventions, and the documented relationship
between the trajectory and totals routes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modeling.energy_accounting import (
    CO2_SUPPLY_USD_PER_KG,
    NYUP_NONBASELOAD_KG_CO2E_PER_KWH,
    NY_INDUSTRIAL_USD_PER_KWH,
    relative_price_range,
    DEFAULT_CONFIG,
    EnergyAccountingConfig,
    HeatPumpModel,
    J_PER_KWH,
    NY_COMMERCIAL_USD_PER_KWH,
    NYUP_KG_CO2E_PER_KWH,
    benchmark_relative_price,
    electrified_relative_price,
    energy_metrics_from_totals,
    energy_metrics_from_trajectory,
    heating_electricity_kwh,
    price_multipliers_for_electrified_tariff,
    relative_heat_carbon_price,
)


# --------------------------------------------------------------------------- #
#  Regional constants
# --------------------------------------------------------------------------- #
def test_nyup_grid_factor_matches_egrid_publication():
    """eGRID2023 Summary Tables, Table 1, subregion NYUP, read from the EPA PDF.

    An earlier revision of this module carried 241.7 lb CO2e/MWh, taken from a
    third-party compilation. That value appears in no EPA column: the primary
    table gives CO2 242.1 and CO2e 242.8. The literals below are pinned against
    the publication so a secondary source cannot reintroduce the error.
    """
    assert NYUP_KG_CO2E_PER_KWH == pytest.approx(242.8 / 2.20462262 / 1000.0)
    assert NYUP_KG_CO2E_PER_KWH == pytest.approx(0.1101, abs=5e-4)
    # Non-baseload rate for the same subregion, the appropriate convention for
    # an added electric load, is materially larger and must not be conflated.
    assert NYUP_NONBASELOAD_KG_CO2E_PER_KWH == pytest.approx(
        911.8 / 2.20462262 / 1000.0
    )
    assert NYUP_NONBASELOAD_KG_CO2E_PER_KWH / NYUP_KG_CO2E_PER_KWH == pytest.approx(
        3.76, abs=0.01
    )


def test_electricity_prices_match_the_eia_annual_table():
    """EIA Table 4 (forms EIA-861), New York, 2024 annual average.

    The commercial figure must be the annual average, not a winter monthly peak:
    a monthly value inflates the cost of heat, which is the direction that
    flatters the pathway this module evaluates.
    """
    assert NY_COMMERCIAL_USD_PER_KWH == pytest.approx(0.1877)
    assert NY_INDUSTRIAL_USD_PER_KWH == pytest.approx(0.0917)
    assert NY_INDUSTRIAL_USD_PER_KWH < NY_COMMERCIAL_USD_PER_KWH


# --------------------------------------------------------------------------- #
#  Heat-pump model
# --------------------------------------------------------------------------- #
def test_cop_is_monotone_increasing_in_outdoor_temperature():
    hp = HeatPumpModel()
    temperatures = np.linspace(-15.0, 30.0, 200)
    cop = hp.cop(temperatures)
    assert np.all(np.diff(cop) >= -1e-12)


def test_cop_respects_clip_bounds():
    hp = HeatPumpModel(cop_min=1.5, cop_max=5.0)
    assert float(hp.cop(-60.0)) == pytest.approx(1.5)
    assert float(hp.cop(44.0)) == pytest.approx(5.0)


def test_constant_cop_overrides_the_temperature_model():
    hp = HeatPumpModel(constant_cop=3.0)
    assert np.allclose(hp.cop([-20.0, 0.0, 30.0]), 3.0)


def test_cop_realised_range_is_consistent_with_reported_greenhouse_values():
    # The documented claim is overlap with, not containment in, the 2.9-3.4 band
    # measured for greenhouse air-source installations in the cold season.
    hp = HeatPumpModel()
    cold_season = hp.cop(np.linspace(-1.8, 12.4, 200))
    assert float(cold_season.min()) == pytest.approx(2.379, abs=5e-3)
    assert float(cold_season.max()) == pytest.approx(3.416, abs=5e-3)


def test_invalid_heat_pump_parameters_are_rejected():
    with pytest.raises(ValueError):
        HeatPumpModel(carnot_fraction=0.0)
    with pytest.raises(ValueError):
        HeatPumpModel(cop_min=4.0, cop_max=2.0)
    with pytest.raises(ValueError):
        HeatPumpModel(constant_cop=-1.0)


# --------------------------------------------------------------------------- #
#  Unit chain
# --------------------------------------------------------------------------- #
def test_electricity_equals_hand_computed_thermal_energy_over_cop():
    config = EnergyAccountingConfig(heat_pump=HeatPumpModel(constant_cop=3.0))
    heat = np.array([0.0, 50.0, 120.0, 7.5])
    outdoor = np.zeros_like(heat)
    got = heating_electricity_kwh(heat, outdoor, dt_seconds=900.0, config=config)
    want = heat * 900.0 / J_PER_KWH / 3.0
    assert np.allclose(got, want, rtol=0, atol=0)


def test_electricity_scales_linearly_with_interval_length():
    config = EnergyAccountingConfig(heat_pump=HeatPumpModel(constant_cop=3.0))
    heat = np.array([10.0, 20.0])
    outdoor = np.zeros_like(heat)
    short = heating_electricity_kwh(heat, outdoor, 900.0, config).sum()
    long = heating_electricity_kwh(heat, outdoor, 1800.0, config).sum()
    assert long == pytest.approx(2.0 * short)


def test_shape_and_sign_contracts_are_enforced():
    with pytest.raises(ValueError):
        heating_electricity_kwh([1.0, 2.0], [0.0], 900.0)
    with pytest.raises(ValueError):
        heating_electricity_kwh([-1.0], [0.0], 900.0)
    with pytest.raises(ValueError):
        heating_electricity_kwh([1.0], [0.0], 0.0)


def test_trajectory_metrics_are_internally_consistent():
    rng = np.random.default_rng(0)
    steps = 96 * 5
    heat = np.clip(rng.normal(45.0, 20.0, steps), 0.0, None)
    outdoor = 5.0 + 6.0 * np.sin(np.linspace(0.0, 10.0 * np.pi, steps))
    co2 = np.clip(rng.normal(0.6, 0.2, steps), 0.0, None)
    metrics = energy_metrics_from_trajectory(heat, outdoor, co2, 300.0)

    assert metrics["heat_thermal_kwh_m2"] == pytest.approx(
        float(heat.sum()) * 900.0 / J_PER_KWH
    )
    assert metrics["purchased_co2_kg_m2"] == pytest.approx(
        float(co2.sum()) * 900.0 * 1e-6
    )
    # cop_effective is the ratio of the two energy totals by construction.
    assert metrics["cop_effective"] == pytest.approx(
        metrics["heat_thermal_kwh_m2"] / metrics["heat_electric_kwh_m2"]
    )
    assert metrics["grid_co2e_kg_m2"] == pytest.approx(
        metrics["heat_electric_kwh_m2"] * NYUP_KG_CO2E_PER_KWH
    )
    assert metrics["specific_electricity_wh_per_g"] == pytest.approx(
        1000.0 * metrics["heat_electric_kwh_m2"] / 300.0
    )
    assert metrics["electricity_cost_usd_m2"] == pytest.approx(
        metrics["heat_electric_kwh_m2"] * NY_COMMERCIAL_USD_PER_KWH
    )
    # Purchased CO2 carries no embodied emission unless asked to.
    assert metrics["co2_supply_co2e_kg_m2"] == 0.0
    assert metrics["total_co2e_kg_m2"] == pytest.approx(metrics["grid_co2e_kg_m2"])
    assert "primary_energy_kwh_m2" not in metrics


def test_primary_energy_column_appears_only_when_a_factor_is_declared():
    config = EnergyAccountingConfig(primary_energy_factor=2.5)
    metrics = energy_metrics_from_trajectory([100.0], [5.0], [0.5], 10.0, config=config)
    assert metrics["primary_energy_kwh_m2"] == pytest.approx(
        2.5 * metrics["heat_electric_kwh_m2"]
    )


def test_embodied_co2_factor_enters_only_the_total():
    config = EnergyAccountingConfig(co2_supply_factor_kg_per_kg=0.4)
    metrics = energy_metrics_from_trajectory([100.0], [5.0], [1000.0], 10.0, config=config)
    assert metrics["co2_supply_co2e_kg_m2"] == pytest.approx(
        0.4 * metrics["purchased_co2_kg_m2"]
    )
    assert metrics["total_co2e_kg_m2"] == pytest.approx(
        metrics["grid_co2e_kg_m2"] + metrics["co2_supply_co2e_kg_m2"]
    )


# --------------------------------------------------------------------------- #
#  Totals route: the documented understatement is load weighting, not curvature
# --------------------------------------------------------------------------- #
def test_totals_route_understatement_matches_the_documented_magnitude():
    """The docstring quotes 1.3-4.2 % over the recorded replay; pin the range.

    Reproduced here on the real accepted trajectories, so a change to the COP
    model or the clip bounds that silently moves this band fails the test rather
    than leaving a stale number in the docstring and the supplement.
    """
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    manifest = (
        root
        / "results"
        / "benchmarks"
        / "koidra_weather_no_effort_v1"
        / "native_trace_manifest.csv"
    )
    if not manifest.is_file():
        pytest.skip("recorded-weather benchmark bundle is not present")
    rows = pd.read_csv(manifest)
    if not all((root / str(row.trajectory_path)).is_file() for _, row in rows.iterrows()):
        # The published repository ships the manifest and the aggregated summaries but
        # not the native 15-min traces they index; regenerate them with the workflow in
        # docs/formal_v4_workflow.md to run this check.
        pytest.skip("native 15-min traces of the recorded-weather bundle are not present")
    shortfalls = []
    for _, row in rows.iterrows():
        with np.load(root / str(row.trajectory_path), allow_pickle=True) as trace:
            actions = [str(v) for v in trace["action_channels"]]
            disturbances = [str(v) for v in trace["disturbance_channels"]]
            outputs = [str(v) for v in trace["output_channels"]]
            heat = np.asarray(trace["us"])[:, actions.index("heating")]
            outdoor = np.asarray(trace["disturbances"])[
                :, disturbances.index("outdoor_air_temperature")
            ]
            mass = float(np.asarray(trace["ys"])[-1, outputs.index("dry_biomass")])
        resolved = energy_metrics_from_trajectory(
            heat, outdoor, np.zeros_like(heat), mass
        )
        lumped = energy_metrics_from_totals(
            resolved["heat_thermal_kwh_m2"], 0.0, mass, float(np.mean(outdoor))
        )
        shortfalls.append(
            100.0
            * (resolved["heat_electric_kwh_m2"] - lumped["heat_electric_kwh_m2"])
            / resolved["heat_electric_kwh_m2"]
        )
    assert min(shortfalls) == pytest.approx(1.3, abs=0.2)
    assert max(shortfalls) == pytest.approx(4.2, abs=0.2)


def test_totals_route_understates_electricity_when_load_favours_cold_intervals():
    steps = 96 * 10
    outdoor = 5.0 + 8.0 * np.sin(np.linspace(0.0, 20.0 * np.pi, steps))
    # Heating demand anticorrelated with outdoor temperature, as in a greenhouse.
    heat = np.clip(60.0 - 4.0 * outdoor, 0.0, None)
    co2 = np.full(steps, 0.5)
    resolved = energy_metrics_from_trajectory(heat, outdoor, co2, 300.0)
    lumped = energy_metrics_from_totals(
        resolved["heat_thermal_kwh_m2"],
        resolved["purchased_co2_kg_m2"],
        300.0,
        float(np.mean(outdoor)),
    )
    assert lumped["heat_electric_kwh_m2"] < resolved["heat_electric_kwh_m2"]


def test_totals_route_is_exact_when_load_is_uncorrelated_with_temperature():
    # 1/COP is linear in outdoor temperature inside the clip, so a constant load
    # makes the lumped and time-resolved routes agree exactly.  This is the test
    # that pins the mechanism as load weighting rather than curvature.
    steps = 400
    outdoor = np.linspace(-1.0, 12.0, steps)
    heat = np.full(steps, 40.0)
    resolved = energy_metrics_from_trajectory(heat, outdoor, np.zeros(steps), 300.0)
    lumped = energy_metrics_from_totals(
        resolved["heat_thermal_kwh_m2"], 0.0, 300.0, float(np.mean(outdoor))
    )
    assert lumped["heat_electric_kwh_m2"] == pytest.approx(
        resolved["heat_electric_kwh_m2"], rel=1e-9
    )


# --------------------------------------------------------------------------- #
#  Relative price and multiplier anchoring
# --------------------------------------------------------------------------- #
def test_benchmark_relative_price_matches_the_published_coefficients():
    # Independent literals, not a re-implementation of the function body:
    # 6.35e-9 Hfl/J over 3.6e6 J/kWh is 0.02286 Hfl per thermal kWh, against
    # 0.42 Hfl per kg CO2.
    assert benchmark_relative_price() == pytest.approx(0.02286 / 0.42, abs=1e-5)
    assert benchmark_relative_price() == pytest.approx(0.0544, abs=5e-4)


def test_reference_cop_equals_the_realised_load_weighted_value():
    """Pin the reference COP to the number the accounting actually reports.

    The original defect was that the price ratio was quoted at an arbitrary
    reference temperature while a different load-weighted COP was reported two
    sentences away.  Re-deriving the formula from the same field cannot catch
    that, so this test pins the literal against the pooled load-weighted COP of
    the accepted matched-pair trajectories, recomputed here from the published
    absolute totals rather than read back from the module.
    """
    # Design-mean thermal and electric totals over the five matched regimes,
    # as reported in Table 4 of the manuscript and the energy summary.
    pooled_thermal_kwh = 24.330680 + 24.708006
    pooled_electric_kwh = 8.643396 + 8.776651
    load_weighted = pooled_thermal_kwh / pooled_electric_kwh
    assert DEFAULT_CONFIG.reference_cop == pytest.approx(load_weighted, abs=5e-4)


def test_electrified_price_point_estimate_matches_the_reported_figure():
    """Pin the point estimate the supplement quotes as one value in the range."""
    assert electrified_relative_price(DEFAULT_CONFIG) == pytest.approx(
        0.4445, abs=5e-4
    )
    ratio = electrified_relative_price(DEFAULT_CONFIG) / benchmark_relative_price()
    assert ratio == pytest.approx(8.2, abs=0.05)


def test_relative_price_range_is_reported_and_direction_is_robust():
    """The headline must be a range: each input moves it by over a factor of two.

    An earlier revision quoted a single 10.2x figure built from a winter monthly
    tariff and a low-end carbon quote -- favourable-case selection on two axes at
    once. This pins the published range and the one property that survives it.
    """
    band = relative_price_range()
    assert band["multiple_min"] == pytest.approx(1.2, abs=0.05)
    assert band["multiple_max"] == pytest.approx(12.3, abs=0.05)
    # The direction, unlike the magnitude, holds for every admissible pairing.
    assert band["direction_robust"] is True
    assert band["ratio_min"] > band["benchmark_ratio"]


def test_electrified_price_is_quoted_at_the_declared_reference_cop():
    # Guards the wiring: passing the reference COP explicitly must reproduce the
    # default, and a different COP must change the answer.
    assert electrified_relative_price(
        DEFAULT_CONFIG, cop=DEFAULT_CONFIG.reference_cop
    ) == pytest.approx(electrified_relative_price(DEFAULT_CONFIG), rel=1e-12)
    assert electrified_relative_price(
        DEFAULT_CONFIG, cop=2.0
    ) != pytest.approx(electrified_relative_price(DEFAULT_CONFIG), rel=1e-6)


def test_run_configuration_multipliers_lie_inside_the_defensible_range():
    """The price arm probes a round ratio inside the range, not a derived point.

    Tying the configs to a single derived point estimate would be wrong twice
    over: the point estimate is not uniquely defensible, and re-deriving it
    whenever a price input is corrected would silently invalidate an executed
    arm. The contract that matters is that the ratio actually used lies inside
    the range the paper reports, and that the split stays geometric.
    """
    from scripts.run_energy_revision import (
        ELECTRIFIED_CO2_MULTIPLIER,
        ELECTRIFIED_HEAT_MULTIPLIER,
    )

    used_ratio = ELECTRIFIED_HEAT_MULTIPLIER / ELECTRIFIED_CO2_MULTIPLIER
    band = relative_price_range()
    assert band["multiple_min"] <= used_ratio <= band["multiple_max"]
    # Geometric split: the mean resource coefficient scale is preserved, so the
    # reported net value stays on a comparable scale to the published table.
    product = ELECTRIFIED_HEAT_MULTIPLIER * ELECTRIFIED_CO2_MULTIPLIER
    assert np.sqrt(product) == pytest.approx(1.0, abs=2e-4)


def test_energy_revision_preflight_resolves_required_files_from_repo_root(tmp_path):
    from scripts.run_energy_revision import _require_runtime_file

    artifact = tmp_path / "results" / "calibration.json"
    artifact.parent.mkdir()
    artifact.write_text("{}", encoding="utf-8")

    assert _require_runtime_file(
        "results/calibration.json",
        field="model.biological_calibration_path",
        config_name="test.yaml",
        root=tmp_path,
    ) == artifact.resolve()

    with pytest.raises(FileNotFoundError, match="surrogate_checkpoint does not exist"):
        _require_runtime_file(
            "results/missing.pt",
            field="controller.surrogate_checkpoint",
            config_name="test.yaml",
            root=tmp_path,
        )


def test_energy_analysis_accepts_revision_controller_labels():
    from scripts import analyze_energy_efficiency as analysis

    args = analysis.parse_args(
        [
            "--proposed-label",
            "icmpc_equal_co2",
            "--zero-label",
            "icmpc_no_context_equal_co2",
        ]
    )
    rows = []
    for label, offset in (
        (args.proposed_label, 2.0),
        (args.zero_label, 1.0),
    ):
        controller = (
            "Proposed" if label == args.proposed_label else "Zero context"
        )
        rows.append(
            {
                "controller": controller,
                "label": label,
                "regime_idx": 0,
                "closed_loop_heat_price_multiplier": 3.196929,
                "closed_loop_co2_price_multiplier": 0.3128,
                **{metric: offset for metric in analysis.REPORTED},
            }
        )

    paired = analysis.pair_cells(
        pd.DataFrame(rows),
        proposed_label=args.proposed_label,
        zero_label=args.zero_label,
    )

    assert len(paired) == 1
    assert paired.loc[0, "delta_dry_mass_g_m2"] == 1.0
    summary = analysis.summarize(
        pd.DataFrame(rows),
        paired,
        DEFAULT_CONFIG,
        pair_labels=(args.proposed_label, args.zero_label),
        display={
            args.proposed_label: "Proposed",
            args.zero_label: "Zero context",
        },
    )
    assert (
        summary["co2e_breakeven_embodied_factor_kg_per_kg"]["value"]
        is None
    )
    assert "no closed loop was re-run" not in summary["design"]["note"]
    used = summary["closed_loop_optimization_resource_multipliers"]
    assert used["heat_price_multiplier"] == pytest.approx(3.196929)
    assert used["co2_price_multiplier"] == pytest.approx(0.3128)
    assert used["heat_to_co2_ratio_multiple"] == pytest.approx(10.22, rel=1e-4)
    assert "closed_loop_price_multipliers_to_reproduce_electrified_ratio" not in summary


@pytest.mark.parametrize("anchor", ["geometric", "co2", "heat"])
def test_every_anchor_reproduces_the_same_price_ratio(anchor):
    target = electrified_relative_price(DEFAULT_CONFIG) / benchmark_relative_price()
    multipliers = price_multipliers_for_electrified_tariff(anchor=anchor)
    realised = (
        multipliers["heat_price_multiplier"] / multipliers["co2_price_multiplier"]
    )
    assert realised == pytest.approx(target, rel=1e-9)


def test_geometric_anchor_preserves_the_resource_coefficient_scale():
    multipliers = price_multipliers_for_electrified_tariff(anchor="geometric")
    product = (
        multipliers["heat_price_multiplier"] * multipliers["co2_price_multiplier"]
    )
    assert np.sqrt(product) == pytest.approx(1.0, rel=1e-12)


def test_unknown_anchor_is_rejected():
    with pytest.raises(ValueError):
        price_multipliers_for_electrified_tariff(anchor="crop")


def test_config_rejects_negative_or_nonfinite_parameters():
    for field in (
        "grid_kg_co2e_per_kwh",
        "electricity_usd_per_kwh",
        "co2_supply_usd_per_kg",
        "co2_supply_factor_kg_per_kg",
        "reference_cop",
    ):
        with pytest.raises(ValueError):
            EnergyAccountingConfig(**{field: -1.0})
    with pytest.raises(ValueError):
        EnergyAccountingConfig(primary_energy_factor=0.0)
