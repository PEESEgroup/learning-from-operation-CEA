import numpy as np
import pandas as pd
import pytest

from modeling.lettuce_response import LettuceTreatment
from scripts import analyze_othilie_calibration_sensitivity as sensitivity
from scripts import calibrate_biological_prior as calibration


def _record() -> LettuceTreatment:
    inputs = np.array(
        [
            [2.0, 1.0, 24.0, 24.0, 400.0, 75.0, 85.0],
            [6.0, 3.0, 24.0, 24.0, 400.0, 75.0, 85.0],
        ]
    )
    outputs = np.array(
        [
            [1.15, 0.115, 28.0],
            [5.15, 0.515, 128.0],
        ]
    )
    return LettuceTreatment(
        experiment="EXP1",
        treatment_id="EXP1:Tair=24:Troot=24:PPFD=400",
        inputs=inputs,
        outputs=outputs,
        replicate_counts=np.full(2, 4),
    )


def _raw_frame() -> pd.DataFrame:
    rows = []
    for dap, fresh, dry, leaf in (
        (2.0, 1.15, 0.115, 28.0),
        (6.0, 5.15, 0.515, 128.0),
    ):
        for offset in (-0.15, -0.05, 0.05, 0.15):
            rows.append(
                {
                    "Experiment": "EXP1",
                    "T_air": 24.0,
                    "T_root": 24.0,
                    "PPFD": 400.0,
                    "Days after Transplanting": dap,
                    "FW_Shoot": fresh + offset,
                    "DW_Total": dry + offset / 10.0,
                    "Leaf area": leaf + 10.0 * offset,
                }
            )
    return pd.DataFrame(rows)


def test_retained_cells_reconstruct_means_and_bootstrap_is_seeded():
    record = _record()
    cells = sensitivity.build_retained_cell_outputs(_raw_frame(), (record,))
    assert len(cells) == 2
    assert all(values.shape == (4, 3) for values in cells.values())

    first = sensitivity.bootstrap_records((record,), cells, np.random.default_rng(17))[0]
    second = sensitivity.bootstrap_records((record,), cells, np.random.default_rng(17))[0]
    np.testing.assert_array_equal(first.outputs, second.outputs)
    np.testing.assert_array_equal(first.inputs, record.inputs)
    assert not np.array_equal(first.outputs, record.outputs)
    for index in range(2):
        source = cells[sensitivity._record_cell_key(record, index)]
        assert np.all(first.outputs[index] >= source.min(axis=0))
        assert np.all(first.outputs[index] <= source.max(axis=0))


def test_retained_cells_require_exactly_four_individual_plants():
    with pytest.raises(ValueError, match="four individual plants"):
        sensitivity.build_retained_cell_outputs(_raw_frame().iloc[:-1], (_record(),))


def test_descriptive_quantiles_use_fixed_linear_percentiles():
    values = np.arange(1.0, 101.0)
    summary = sensitivity._quantiles(values)
    expected = np.quantile(values, sensitivity.QUANTILE_LEVELS, method="linear")
    assert list(summary) == list(sensitivity.QUANTILE_LABELS)
    np.testing.assert_allclose(list(summary.values()), expected)
    with pytest.raises(ValueError, match="non-empty finite"):
        sensitivity._quantiles([1.0, np.nan])


def test_nonempty_output_requires_explicit_safe_overwrite(tmp_path):
    output = tmp_path / "sensitivity_v1"
    output.mkdir()
    (output / "summary.json").write_text(
        '{"run": {"draws_requested": 1}}\n',
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        sensitivity.inspect_output_directory(output, allow_overwrite=False)

    replacement = sensitivity.inspect_output_directory(output, allow_overwrite=True)
    assert replacement["replaced_existing_output"] is True
    assert replacement["replaced_run"] == {"draws_requested": 1}
    assert replacement["replaced_file_names"] == ["summary.json"]

    (output / "unrelated.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected existing files"):
        sensitivity.inspect_output_directory(output, allow_overwrite=True)


def test_optional_growth_warm_start_preserves_default_zero_start():
    record = _record()
    knots = np.array([0.0, 1.0])
    lai_log = np.zeros(2)
    default = calibration._fit_photo_and_resp((record,), knots, lai_log)
    explicit_zero = calibration._fit_photo_and_resp(
        (record,),
        knots,
        lai_log,
        initial_log_parameters=np.zeros(3),
    )
    np.testing.assert_allclose(default[0], explicit_zero[0], rtol=0.0, atol=0.0)
    assert default[1] == explicit_zero[1]
    np.testing.assert_allclose(default[2], explicit_zero[2], rtol=0.0, atol=0.0)
    assert default[3] == explicit_zero[3]


@pytest.mark.parametrize(
    "initial,match",
    [
        (np.zeros(2), "one finite value"),
        (np.array([0.0, np.nan, 0.0]), "one finite value"),
        (np.array([3.0, 0.0, 0.0]), "within fit bounds"),
    ],
)
def test_growth_warm_start_is_validated(initial, match):
    with pytest.raises(ValueError, match=match):
        calibration._fit_photo_and_resp(
            (_record(),),
            np.array([0.0, 1.0]),
            np.zeros(2),
            initial_log_parameters=initial,
        )
