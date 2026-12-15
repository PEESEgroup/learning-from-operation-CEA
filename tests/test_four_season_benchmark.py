import numpy as np
import pytest

from scripts.run_four_season_benchmark import (
    _hourly_rows,
    _parse_seasons,
    _select_operation_groups,
)


def test_parse_seasons_requires_named_unique_profiles():
    assert _parse_seasons("spring,summer,autumn,winter") == [
        "spring",
        "summer",
        "autumn",
        "winter",
    ]
    with pytest.raises(ValueError, match="unknown seasons"):
        _parse_seasons("spring,monsoon")
    with pytest.raises(ValueError, match="duplicates"):
        _parse_seasons("winter,winter")


def test_hourly_rows_preserve_endpoint_and_sum_step_costs():
    arrays = {
        "ys": np.arange(8 * 4, dtype=float).reshape(8, 4),
        "us": np.arange(8 * 3, dtype=float).reshape(8, 3),
        "disturbances": np.arange(8 * 4, dtype=float).reshape(8, 4) + 100.0,
        "step_resource_cost": np.arange(1, 9, dtype=float),
        "incremental_revenue": np.full(8, 0.5),
        "crop_value": np.arange(8, dtype=float) + 10.0,
        "violations": np.zeros((8, 3), dtype=float),
        "solver_status": np.full(8, "optimal"),
        "solver_name": np.full(8, "GUROBI_DIRECT"),
        "fallback": np.zeros(8, dtype=bool),
    }
    rows = _hourly_rows(
        arrays,
        season="winter",
        label="icmpc_default",
        seed=1,
        regime_idx=3,
        dt_seconds=900,
    )
    assert len(rows) == 2
    assert rows[0]["W_g_m2_last"] == arrays["ys"][3, 0]
    assert rows[0]["resource_cost_sum"] == pytest.approx(10.0)
    assert rows[1]["incremental_revenue_sum"] == pytest.approx(2.0)
    assert rows[1]["crop_value_last"] == arrays["crop_value"][7]
    assert rows[0]["viol_T_rate_fraction"] == 0.0
    assert rows[0]["viol_T_magnitude_mean_C"] == 0.0


def test_operation_selection_ranks_seasons_but_retains_full_receipt():
    rows = []
    effects = {"spring": 0.2, "summer": -0.1, "autumn": 0.5, "winter": 0.1}
    for season, effect in effects.items():
        for seed in (0, 1, 2):
            rows.extend(
                [
                    {
                        "season": season,
                        "seed": seed,
                        "regime_idx": 3,
                        "label": "robust_mpc",
                        "status": "ok",
                        "profit": 10.0,
                    },
                    {
                        "season": season,
                        "seed": seed,
                        "regime_idx": 3,
                        "label": "icmpc_default",
                        "status": "ok",
                        "profit": 10.0 + effect,
                    },
                ]
            )
    selection = _select_operation_groups(
        rows, "icmpc_default", "robust_mpc", n_groups=2
    )
    assert selection["selected_seasons"] == ["autumn", "spring"]
    assert [item["season"] for item in selection["ranked_seasons"]] == [
        "autumn",
        "spring",
        "winter",
        "summer",
    ]
    assert all(item["paired_cells"] == 3 for item in selection["ranked_seasons"])
