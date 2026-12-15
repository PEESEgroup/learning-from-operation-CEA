from types import SimpleNamespace

import numpy as np
import pytest
import torch

import algorithm.data_generation as data_generation
import algorithm.evaluate_icl as evaluate_icl
import algorithm.train_icl as train_icl
import experiments.runner as experiment_runner
from algorithm.data_generation import KOIDRA_SPLIT_PROTOCOL, make_koidra_dataset
from algorithm.evaluate_icl import evaluate_checkpoint
from algorithm.incontext_transformer import ICTConfig, InContextTransformer
from common.config import load_config, validate_config
from modeling.koidra_lettuce import (
    KOIDRA_MEASUREMENT_PROTOCOL,
    KOIDRA_PROGRESS_ROLE,
)
from modeling.koidra_nominal import KoidraPositiveClimateNominal


class _FakeKoidraDataset:
    TEAM_ORDER = (
        "CVA",
        "DigitalCucumbers",
        "Koala",
        "MondayLettuce",
        "VeggieMight",
        "Reference",
    )

    def __init__(self, root=None, dt=900.0):
        del root
        self.dt = dt
        self.root = "fake-koidra"

    def teams(self):
        return self.TEAM_ORDER

    def transitions(self, team, *, dt=None):
        del dt
        marker = float(self.TEAM_ORDER.index(team) + 1)
        xi = np.full((16, 10), marker, dtype=float)
        eta = np.full((16, 3), marker + 0.1, dtype=float)
        return SimpleNamespace(
            xi=xi,
            eta=eta,
            progress=np.linspace(0.0, 1.0, 17),
            measurement_protocol=KOIDRA_MEASUREMENT_PROTOCOL,
            progress_role=KOIDRA_PROGRESS_ROLE,
            biomass_sample_time_s=np.array([0.0, 86400.0]),
            biomass_dry_g_head=np.array([1.0, 2.0]),
        )

    def transition_fingerprint(self, teams):
        return "fake:" + ",".join(teams)


def test_koidra_windows_use_disjoint_train_validation_test_teams(monkeypatch):
    monkeypatch.setattr(
        data_generation, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    kwargs = {
        "root": "unused",
        "n_pairs": 4,
        "dt": 900.0,
        "eval_team": "Reference",
        "validation_team": "CVA",
    }

    _, _, training = make_koidra_dataset(
        split="train", n_tasks=6, seed=1, **kwargs
    )
    _, _, validation = make_koidra_dataset(
        split="validation", n_tasks=3, seed=2, **kwargs
    )
    _, _, test = make_koidra_dataset(
        split="eval", n_tasks=4, seed=3, **kwargs
    )

    assert set(training["teams"]) == {
        "DigitalCucumbers",
        "Koala",
        "MondayLettuce",
        "VeggieMight",
    }
    assert validation["teams"] == ["CVA"]
    assert test["teams"] == ["Reference"]
    assert training["split_protocol"] == KOIDRA_SPLIT_PROTOCOL
    assert validation["split_protocol"] == KOIDRA_SPLIT_PROTOCOL
    assert test["split_protocol"] == KOIDRA_SPLIT_PROTOCOL
    assert training["windows_overlap"] is True
    assert validation["windows_overlap"] is False
    assert test["windows_overlap"] is False
    assert training["measurement_protocol"] == KOIDRA_MEASUREMENT_PROTOCOL
    assert training["input_dimension"] == 10
    assert training["target_dimension"] == 3
    assert training["task_progress_role"] == KOIDRA_PROGRESS_ROLE
    assert training["biomass_interpolated"] is False
    assert training["biomass_used_in_input"] is False
    assert training["biomass_used_in_target"] is False
    assert training["transpiration_role"] == "not_in_climate_transition_tensor"
    assert not (
        set(training["task_teams"])
        & set(validation["task_teams"] + test["task_teams"])
    )


def test_koidra_split_fails_fast_when_holdout_capacity_is_exceeded(monkeypatch):
    monkeypatch.setattr(
        data_generation, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    with pytest.raises(ValueError, match="only 4 eligible windows"):
        make_koidra_dataset(
            split="validation",
            n_tasks=5,
            n_pairs=4,
            eval_team="Reference",
            validation_team="CVA",
        )
    with pytest.raises(ValueError, match="must be different"):
        make_koidra_dataset(
            split="train",
            n_tasks=1,
            n_pairs=4,
            eval_team="Reference",
            validation_team="Reference",
        )


def test_koidra_trainer_uses_validation_team_without_touching_test_team(
    monkeypatch, tmp_path
):
    calls = []
    nominal_fit_calls = []
    train_teams = (
        "DigitalCucumbers",
        "Koala",
        "MondayLettuce",
        "VeggieMight",
    )

    class _NominalFitDataset(_FakeKoidraDataset):
        def transitions(self, team, *, dt=None):
            if team in {"CVA", "Reference"}:
                raise AssertionError(f"holdout team {team} entered nominal fitting")
            nominal_fit_calls.append(team)
            return super().transitions(team, dt=dt)

    def fake_make_koidra_dataset(*, split, n_tasks, n_pairs, **kwargs):
        calls.append((split, kwargs["validation_team"], kwargs["eval_team"]))
        marker = {"train": 1.0, "validation": 2.0}[split]
        xi = np.full((n_tasks, n_pairs, 10), marker, dtype=float)
        eta = np.full((n_tasks, n_pairs, 3), marker + 0.1, dtype=float)
        teams = list(train_teams) if split == "train" else ["CVA"]
        return xi, eta, {
            "teams": teams,
            "eval_team": kwargs["eval_team"],
            "validation_team": kwargs["validation_team"],
            "split_role": split,
            "split_protocol": KOIDRA_SPLIT_PROTOCOL,
            "data_root": "fake-koidra",
            "data_sha256": "fake:" + ",".join(teams),
            "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
            "input_dimension": 10,
            "target_dimension": 3,
            "task_progress_role": KOIDRA_PROGRESS_ROLE,
            "input_channels": ["C", "T", "H", "u0", "u1", "u2", "d0", "d1", "d2", "d3"],
            "target_channels": ["C", "T", "H"],
            "biomass_interpolated": False,
            "biomass_used_in_input": False,
            "biomass_used_in_target": False,
            "biomass_role": "sparse_destructive_stage_audit_metadata_only",
            "transpiration_role": "not_in_climate_transition_tensor",
            "task_progress": np.linspace(0.0, 1.0, n_pairs)[None]
            .repeat(n_tasks, axis=0)
            .tolist(),
        }

    monkeypatch.setattr(train_icl, "make_koidra_dataset", fake_make_koidra_dataset)
    monkeypatch.setattr(train_icl, "KoidraLettuceDataset", _NominalFitDataset)
    train_icl.train(
        steps=0,
        n_ctx=1,
        batch=1,
        d_model=8,
        n_layers=1,
        n_heads=1,
        d_ff=16,
        n_tasks=2,
        n_pairs=4,
        data_source="koidra",
        koidra_validation_team="CVA",
        koidra_eval_team="Reference",
        target_representation="physics_residual_v1",
        rollout_steps=1,
        rollout_loss_weight=0.0,
        action_sensitivity_loss_weight=0.0,
        action_probe_fraction=0.0,
        validation_fraction=0.5,
        out=tmp_path,
        device="cpu",
    )

    assert calls == [
        ("train", "CVA", "Reference"),
        ("validation", "CVA", "Reference"),
    ]
    assert nominal_fit_calls == list(train_teams)
    checkpoint = torch.load(
        tmp_path / "icl_surrogate.pt", map_location="cpu", weights_only=False
    )
    metadata = checkpoint["training_metadata"]
    assert metadata["teams"] == [
        "DigitalCucumbers",
        "Koala",
        "MondayLettuce",
        "VeggieMight",
    ]
    assert metadata["validation_dataset"]["teams"] == ["CVA"]
    assert metadata["eval_team"] == "Reference"
    assert metadata["koidra_split_protocol"] == KOIDRA_SPLIT_PROTOCOL
    assert checkpoint["cfg"]["dim_x"] == 10
    assert checkpoint["cfg"]["dim_y"] == 3
    assert metadata["measurement_protocol"] == KOIDRA_MEASUREMENT_PROTOCOL
    assert metadata["biomass_used_in_target"] is False
    assert metadata["target_representation"] == "physics_residual_v1"
    assert metadata["nominal_prior_contract"]["fit_teams"] == list(train_teams)
    assert metadata["nominal_prior_contract"]["fit_split_role"] == "train_teams_only"
    assert metadata["rollout_transition_contract"] == (
        "recursive_koidra_positive_nominal_from_previous_prediction_v1"
    )


def _write_koidra_checkpoint(path, *, protocol=None):
    legacy = protocol is None
    cfg = ICTConfig(
        dim_x=11 if legacy else 10,
        dim_y=4 if legacy else 3,
        d_model=8,
        n_layers=1,
        n_heads=1,
        d_ff=16,
        max_pairs=1,
    )
    model = InContextTransformer(cfg)
    for parameter in model.parameters():
        parameter.data.zero_()
    metadata = {
        "dt_seconds": 900.0,
        "target_representation": (
            "state_delta_v1" if legacy else "physics_residual_v1"
        ),
        "data_source": (
            "koidra_transitions_v1" if legacy else "koidra_climate_transitions_v2"
        ),
        "eval_team": "Reference",
        "validation_team": "CVA",
        "teams": ["DigitalCucumbers", "Koala", "MondayLettuce", "VeggieMight"],
        "validation_dataset": {"teams": ["CVA"]},
    }
    if protocol is not None:
        train_teams = (
            "DigitalCucumbers",
            "Koala",
            "MondayLettuce",
            "VeggieMight",
        )
        train_sha = "fake:" + ",".join(train_teams)
        nominal = KoidraPositiveClimateNominal(
            intercepts=np.zeros(3),
            coefficients=(
                np.array([0.0, 0.0, 1e-3, 0.0]),
                np.array([0.0, 0.0, 1e-3, 1e-3, 0.0]),
                np.zeros(4),
            ),
            feature_scales=(np.ones(4), np.ones(5), np.ones(4)),
            fit_teams=train_teams,
            n_transitions_by_team={team: 16 for team in train_teams},
            dt_seconds=900.0,
            data_sha256=train_sha,
        )
        metadata["koidra_split_protocol"] = protocol
        metadata.update(
            {
                "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
                "input_dimension": 10,
                "target_dimension": 3,
                "task_progress_role": KOIDRA_PROGRESS_ROLE,
                "biomass_interpolated": False,
                "biomass_used_in_input": False,
                "biomass_used_in_target": False,
                "transpiration_role": "not_in_climate_transition_tensor",
                "split_role": "train",
                "data_root": "fake-koidra",
                "data_sha256": train_sha,
                "nominal_prior_contract": nominal.contract,
                "rollout_steps": 15,
                "rollout_loss_weight": 1.0,
                "rollout_transition_contract": (
                    "recursive_koidra_positive_nominal_from_previous_prediction_v1"
                ),
                "rollout_future_state_assimilation": False,
                "action_sensitivity_loss_weight": 0.0,
                "action_probe_fraction": 0.0,
                "validation_dataset": {
                    "teams": ["CVA"],
                    "split_role": "validation",
                    "split_protocol": protocol,
                    "data_sha256": "fake:CVA",
                    "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
                    "input_dimension": 10,
                    "target_dimension": 3,
                    "task_progress_role": KOIDRA_PROGRESS_ROLE,
                    "biomass_interpolated": False,
                    "biomass_used_in_input": False,
                    "biomass_used_in_target": False,
                    "transpiration_role": "not_in_climate_transition_tensor",
                },
            }
        )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": cfg.__dict__,
            "x_center": np.zeros(cfg.dim_x),
            "x_scale": np.ones(cfg.dim_x),
            "y_center": np.zeros(cfg.dim_y),
            "y_scale": np.ones(cfg.dim_y),
            "state_scale": np.ones(cfg.dim_y),
            "training_metadata": metadata,
        },
        path,
    )


def test_koidra_evaluator_rejects_legacy_or_relabelled_test_team(tmp_path):
    legacy = tmp_path / "legacy.pt"
    _write_koidra_checkpoint(legacy)
    with pytest.raises(ValueError, match="legacy Koidra checkpoint"):
        evaluate_checkpoint(
            legacy,
            n_regimes=1,
            n_steps=2,
            n_context=0,
            nbins=1,
            rollout_horizons=(1,),
        )


def test_climate_only_checkpoint_evaluates_three_measured_channels(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        data_generation, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    monkeypatch.setattr(
        evaluate_icl, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    checkpoint = tmp_path / "climate-only.pt"
    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)

    result = evaluate_checkpoint(
        checkpoint,
        n_regimes=1,
        n_steps=15,
        n_context=1,
        nbins=3,
    )

    assert result["response_channels"] == ["C", "T", "H"]
    assert len(result["channel_rmse_icl"]) == 3
    assert len(result["persistence"]["channel_rmse"]) == 3
    assert np.isfinite(result["persistence"]["rmse_all_states"])
    assert result["primary_metric"] == "normalized_rmse_measured_climate_C_T_H"
    assert result["evaluation_identity"]["biomass_used_in_input"] is False
    assert result["evaluation_identity"]["biomass_used_in_target"] is False
    assert result["evaluation_identity"]["checkpoint_frozen_before_eval_data_load"] is True
    assert result["evaluation_identity"]["evaluation_seed"] == 101
    assert result["evaluation_identity"]["n_regimes"] == 1
    assert result["evaluation_identity"]["n_steps"] == 15
    assert len(result["evaluation_identity"]["task_starts"]) == 1
    assert result["evaluation_identity"]["checkpoint_sha256"] == result[
        "checkpoint_sha256"
    ]
    assert result["evaluation_identity"]["split_data_sha256"] == {
        "train": "fake:DigitalCucumbers,Koala,MondayLettuce,VeggieMight",
        "validation_cva": "fake:CVA",
        "test_reference": "fake:Reference",
    }
    assert result["evaluation_identity"]["test_interpretation"] == (
        "locked_reference_re_evaluation_not_pristine_confirmation"
    )
    assert result["one_step"]["predictor_order"] == [
        "persistence",
        "positive_nominal",
        "zero_context_residual",
        "adaptive_residual",
    ]
    assert result["positive_nominal"]["available"] is True
    assert set(result["free_rollout"]["by_horizon"]) == {"1", "4", "8", "15"}
    for horizon in result["free_rollout"]["by_horizon"].values():
        assert list(horizon["predictors"]) == [
            "persistence",
            "positive_nominal",
            "zero_context_residual",
            "adaptive_residual",
        ]
        assert all(
            np.isfinite(item["rmse"])
            for item in horizon["predictors"].values()
        )
    assert result["free_rollout"]["future_measured_state_used"] is False
    assert result["action_response"]["available"] is False
    assert result["action_response"]["status"] == (
        "unavailable_from_observational_logs"
    )

    current = tmp_path / "current.pt"
    _write_koidra_checkpoint(current, protocol=KOIDRA_SPLIT_PROTOCOL)
    with pytest.raises(ValueError, match="differs from the checkpoint test holdout"):
        evaluate_checkpoint(
            current,
            n_regimes=1,
            n_steps=2,
            n_context=0,
            nbins=1,
            rollout_horizons=(1,),
            koidra_eval_team="TrainA",
        )


def test_closed_loop_runner_rejects_koidra_before_opening_reference(
    monkeypatch,
):
    cfg = load_config("configs/koidra_lettuce_weather.yaml")
    cfg.model.biological_calibration_path = ""

    def unexpected_weather_access(_cfg):
        raise AssertionError("runner touched Koidra data before rejecting closed loop")

    monkeypatch.setattr(experiment_runner, "build_weather", unexpected_weather_access)
    with pytest.raises(ValueError, match="evaluation-only"):
        experiment_runner.run(cfg, make_figures=False)


def test_koidra_evaluator_rejects_delta_nominal_hash_and_rollout_tampering(
    tmp_path,
):
    checkpoint = tmp_path / "strict.pt"
    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["training_metadata"]["target_representation"] = "state_delta_v1"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="climate-only measurement contract"):
        evaluate_checkpoint(checkpoint, n_regimes=1, n_steps=1, n_context=0)

    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["training_metadata"]["nominal_prior_contract"]["data_sha256"] = (
        "wrong-training-data"
    )
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="nominal data fingerprint differs"):
        evaluate_checkpoint(checkpoint, n_regimes=1, n_steps=1, n_context=0)

    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    nominal_contract = payload["training_metadata"]["nominal_prior_contract"]
    nominal_contract["fit_teams"][-1] = "Reference"
    nominal_contract["n_transitions_by_team"].pop("VeggieMight")
    nominal_contract["n_transitions_by_team"]["Reference"] = 16
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="nominal fit teams do not match"):
        evaluate_checkpoint(checkpoint, n_regimes=1, n_steps=1, n_context=0)

    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["training_metadata"]["nominal_prior_contract"]["dt_seconds"] = 1800.0
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="nominal dt differs"):
        evaluate_checkpoint(checkpoint, n_regimes=1, n_steps=1, n_context=0)

    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["training_metadata"]["rollout_transition_contract"] = (
        "future_state_leaking_rollout"
    )
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="leak-free recursive rollout contract"):
        evaluate_checkpoint(checkpoint, n_regimes=1, n_steps=1, n_context=0)


def test_koidra_free_rollout_ignores_future_states_but_uses_actions_and_weather(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        data_generation, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    monkeypatch.setattr(
        evaluate_icl, "KoidraLettuceDataset", _FakeKoidraDataset
    )
    checkpoint = tmp_path / "recursive.pt"
    _write_koidra_checkpoint(checkpoint, protocol=KOIDRA_SPLIT_PROTOCOL)
    original_make_dataset = evaluate_icl.make_koidra_dataset

    def run_evaluation():
        return evaluate_checkpoint(
            checkpoint,
            n_regimes=1,
            n_steps=15,
            n_context=1,
            nbins=3,
        )

    baseline = run_evaluation()

    def future_state_perturbed(**kwargs):
        xi, eta, metadata = original_make_dataset(**kwargs)
        xi = xi.copy()
        xi[:, 1:, :3] += np.array([500.0, 50.0, 5.0])
        return xi, eta, metadata

    monkeypatch.setattr(
        evaluate_icl, "make_koidra_dataset", future_state_perturbed
    )
    state_perturbed = run_evaluation()
    assert state_perturbed["free_rollout"] == baseline["free_rollout"]

    def input_perturbed(**kwargs):
        xi, eta, metadata = original_make_dataset(**kwargs)
        xi = xi.copy()
        xi[:, :, 3] += 2.0
        xi[:, :, 5] += 3.0
        xi[:, :, 6] += 5.0
        return xi, eta, metadata

    monkeypatch.setattr(evaluate_icl, "make_koidra_dataset", input_perturbed)
    input_changed = run_evaluation()
    baseline_h15 = baseline["free_rollout"]["by_horizon"]["15"]["predictors"]
    changed_h15 = input_changed["free_rollout"]["by_horizon"]["15"]["predictors"]
    assert changed_h15["persistence"]["rmse"] == pytest.approx(
        baseline_h15["persistence"]["rmse"]
    )
    assert changed_h15["positive_nominal"]["rmse"] != pytest.approx(
        baseline_h15["positive_nominal"]["rmse"]
    )


def test_koidra_config_requires_different_validation_and_test_teams():
    cfg = load_config("configs/koidra_lettuce_weather.yaml")
    cfg.transformer.koidra_validation_team = cfg.transformer.koidra_eval_team
    with pytest.raises(ValueError, match="must be different"):
        validate_config(cfg)
