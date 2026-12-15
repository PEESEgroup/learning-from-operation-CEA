import numpy as np
import pytest
import torch

from algorithm.evaluate_icl import evaluate_checkpoint
from algorithm.icl_surrogate import StageAwareNominalLinearizer
from algorithm.incontext_transformer import ICTConfig, InContextTransformer
from modeling.van_henten import VanHentenModel
from scripts.evaluate_surrogate import _prepare_output_directory


def _write_zero_residual_checkpoint(path):
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=8,
        n_layers=1,
        n_heads=1,
        d_ff=16,
        dropout=0.0,
        max_pairs=2,
    )
    model = InContextTransformer(cfg)
    for parameter in model.parameters():
        parameter.data.zero_()
    state_scale = np.array([0.08, 0.001, 8.0, 0.01])
    nominal_contract = StageAwareNominalLinearizer(
        VanHentenModel(), dt=900.0
    ).contract
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": cfg.__dict__,
            "x_center": np.zeros(11),
            "x_scale": np.ones(11),
            "y_center": np.zeros(4),
            "y_scale": np.ones(4),
            "state_scale": state_scale,
            "training_metadata": {
                "dt_seconds": 900.0,
                "target_representation": "physics_residual_v1",
                "data_source": "synthetic_van_henten",
                "transpiration": "van_henten",
                "n_tasks": 2,
                "n_validation_tasks": 1,
                "training_weather_seeds": [100],
                "validation_weather_seeds": [10100],
                "nominal_prior_contract": nominal_contract,
                "rollout_transition_contract": (
                    "recursive_nonlinear_nominal_from_previous_prediction_v2"
                ),
                "rollout_future_state_assimilation": False,
            },
        },
        path,
    )
    return state_scale


def test_residual_evaluation_reports_free_rollout_and_action_response(tmp_path):
    checkpoint = tmp_path / "icl_surrogate.pt"
    expected_scale = _write_zero_residual_checkpoint(checkpoint)

    result = evaluate_checkpoint(
        checkpoint,
        n_regimes=1,
        n_steps=4,
        n_context=2,
        nbins=2,
        rollout_horizons=(1, 4),
        seed=8,
        regime_seed=3,
    )

    assert result["error_normalization"]["source"] == "checkpoint_state_scale"
    np.testing.assert_allclose(result["error_normalization"]["state_scale"], expected_scale)
    assert set(result["free_rollout"]["by_horizon"]) == {"1", "4"}
    assert result["free_rollout"]["future_target_assimilation"] is False
    assert result["free_rollout"]["by_horizon"]["4"]["n_rollouts"] == 1
    assert result["persistence"]["definition"] == "copy_current_measured_state_to_next_step"
    assert result["persistence"]["future_target_assimilation"] is False
    assert np.isfinite(result["persistence"]["rmse_all_states"])
    assert len(result["persistence"]["channel_rmse"]) == 4
    assert result["action_response"]["available"] is True
    assert result["action_response"]["n_probes"] == 12
    assert np.isfinite(result["action_response"]["nrmse_icl"])
    assert result["evaluation_identity"]["evaluation_unit"] == "synthetic_parameter_draw"
    assert result["evaluation_identity"]["reserved_training_regimes"] == 2
    assert result["evaluation_identity"]["reserved_validation_regimes"] == 1
    assert result["evaluation_identity"]["evaluation_weather_seeds"] == [20008]
    assert (
        result["evaluation_identity"]["stage_consistent_initialization"]
        == "thermostat_warmup_from_seedling_v1"
    )

    with pytest.raises(ValueError, match="overlap training/validation"):
        evaluate_checkpoint(
            checkpoint,
            n_regimes=1,
            n_steps=2,
            n_context=2,
            nbins=1,
            rollout_horizons=(1,),
            evaluation_weather_seeds=(100,),
        )


def test_evaluation_output_refuses_silent_overwrite(tmp_path):
    output = _prepare_output_directory(tmp_path / "evaluation")
    (output / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _prepare_output_directory(output)

    assert _prepare_output_directory(output, allow_overwrite=True) == output.resolve()
