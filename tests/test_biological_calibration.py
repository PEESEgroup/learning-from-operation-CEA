import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from modeling.biological_calibration import (
    ACTIVE_REGIME_DIRECTIONS,
    CALIBRATION_SCHEMA,
    INACTIVE_REGIME_DIRECTIONS,
    LEGACY_CALIBRATION_SCHEMA,
    MULTIPLIER_KEYS,
    CalibratedBiologicalPrior,
    fit_log_stage_curve,
    piecewise_linear_design,
)
from modeling.crop_evolution import RegimeBank
from modeling.lettuce_response import (
    OUTPUT_NAMES,
    LettuceResponseDataset,
    LettuceTreatment,
    is_othilie_tipburn_excluded,
)
from modeling.van_henten import VanHentenModel
from scripts import calibrate_biological_prior as calibration


def _payload():
    knots = [0.0, 0.5, 1.0]
    return {
        "schema_version": CALIBRATION_SCHEMA,
        "active_regime_directions": list(ACTIVE_REGIME_DIRECTIONS),
        "cycle_days": 35.0,
        "multiplier_keys": list(MULTIPLIER_KEYS),
        "knots": knots,
        "mean_log_multipliers": {
            "photo": np.log([0.8, 1.1, 0.7]).tolist(),
            "lai": np.log([0.5, 1.0, 1.3]).tolist(),
            "resp": np.log([0.95, 0.95, 0.95]).tolist(),
            "yield": [0.0, 0.0, 0.0],
            "transpiration": [0.0, 0.0, 0.0],
        },
        "latent_covariance": np.diag([0.01, 0.02, 0.0, 0.0, 0.0]).tolist(),
        "source_fingerprints": {"fixture": "abc"},
        "identifiability": {
            "photo": {"status": "effective_carbon_gain_with_yield_fixed"},
            "lai": {"status": "directly_calibrated"},
            "resp": {"status": "strong_prior_global_scale"},
            "yield": {"status": "fixed"},
            "transpiration": {"status": "fixed_nominal"},
        },
        "fit_metrics": {"fixture": True},
        "metadata": {
            "claim_limit": "fixture",
            "regime_variation_contract": {
                "active_regime_directions": list(ACTIVE_REGIME_DIRECTIONS),
                "effective_latent_dimension": 2,
            },
        },
    }


def _v1_payload():
    payload = _payload()
    payload["schema_version"] = LEGACY_CALIBRATION_SCHEMA
    payload.pop("active_regime_directions")
    payload["mean_log_multipliers"]["transpiration"] = np.log([0.7, 1.0, 1.2]).tolist()
    payload["latent_covariance"] = np.diag([0.01, 0.02, 0.005, 0.0, 0.01]).tolist()
    return payload


def _treatment(air, root, ppfd):
    inputs = np.array(
        [
            [2.0, 0.0, air, root, ppfd, 70.0, 80.0],
            [6.0, 0.0, air, root, ppfd, 70.0, 80.0],
        ]
    )
    outputs = np.ones((2, 3))
    return LettuceTreatment(
        experiment="fixture",
        treatment_id=f"fixture:{air}:{root}:{ppfd}",
        inputs=inputs,
        outputs=outputs,
        replicate_counts=np.full(2, 4),
    )


def test_published_othilie_tipburn_rule_excludes_exactly_eight_factor_combinations():
    treatments = [
        _treatment(air, root, ppfd)
        for air in (20.0, 24.0, 28.0, 32.0)
        for root in (20.0, 24.0, 28.0, 32.0)
        for ppfd in (200.0, 400.0, 750.0)
    ]
    excluded = [item for item in treatments if is_othilie_tipburn_excluded(item)]
    assert len(treatments) == 48
    assert len(excluded) == 8
    assert all(item.inputs[0, 2] >= 28.0 for item in excluded)
    assert all(item.inputs[0, 3] <= 24.0 for item in excluded)
    assert all(item.inputs[0, 4] >= 400.0 for item in excluded)


def test_othilie_tipburn_rule_requires_treatment_constant_factors():
    treatment = _treatment(28.0, 24.0, 400.0)
    treatment.inputs[1, 2] = 24.0
    with pytest.raises(ValueError, match="constant"):
        is_othilie_tipburn_excluded(treatment)


def test_othilie_dw_total_is_total_dry_mass_per_plant(tmp_path, monkeypatch):
    path = tmp_path / "othilie.xlsx"
    path.touch()
    frame = pd.DataFrame(
        {
            "Experiment": ["EXP1"],
            "T_air": [24.0],
            "T_root": [24.0],
            "PPFD": [400.0],
            "Days after Transplanting": [6.0],
            "cum par (mol/pl)": [3.0],
            "RH_photo": [70.0],
            "RH_dark": [80.0],
            "FW_Shoot": [25.0],
            "DW_Shoot": [1.8],
            "DW_Root": [0.2],
            "DW_Total": [2.0],
            "Leaf area": [150.0],
        }
    )
    monkeypatch.setattr(
        "modeling.lettuce_response.pd.read_excel",
        lambda *_args, **_kwargs: frame.copy(),
    )

    loaded = LettuceResponseDataset(path)._frame()
    assert loaded.loc[0, "DW_Total"] == pytest.approx(
        loaded.loc[0, "DW_Shoot"] + loaded.loc[0, "DW_Root"]
    )
    assert OUTPUT_NAMES == (
        "shoot_fresh_mass_g_plant",
        "total_dry_mass_g_plant",
        "leaf_area_cm2_plant",
    )

    frame.loc[0, "DW_Total"] = 1.8
    with pytest.raises(ValueError, match="total dry mass per plant"):
        LettuceResponseDataset(path)._frame()


class _TrainOnlyKoidraFixture:
    def __init__(self, root):
        self.root = root
        self.dt = 900.0
        self.transition_calls = []
        self.fingerprint_calls = []
        self._start = datetime(2022, 1, 1)
        for team in calibration.KOIDRA_PREDICTOR_TRAIN_TEAMS:
            folder = root / team
            folder.mkdir(parents=True)
            (folder / "PlantDensity.csv").write_text(
                "Date,Plant Density\n2022-01-01,25\n",
                encoding="utf-8",
            )

    def teams(self):
        return (
            "CVA",
            "DigitalCucumbers",
            "Koala",
            "MondayLettuce",
            "Reference",
            "VeggieMight",
        )

    def transition_fingerprint(self, teams):
        self.fingerprint_calls.append(tuple(teams))
        return "training-transitions-sha256"

    def make_transition(self, team):
        n_samples = 193
        time_s = np.arange(n_samples, dtype=float) * self.dt
        states = np.column_stack(
            [
                np.full(n_samples, 7.0e-4),
                np.full(n_samples, 20.0),
                np.full(n_samples, 6.0e-3),
            ]
        )
        disturbances = np.column_stack(
            [
                np.zeros(n_samples),
                np.full(n_samples, 7.0e-4),
                np.full(n_samples, 15.0),
                np.full(n_samples, 4.0e-3),
            ]
        )
        return SimpleNamespace(
            team=team,
            time_s=time_s,
            states=states,
            actions=np.zeros((n_samples, 3)),
            disturbances=disturbances,
            progress=np.linspace(0.0, 1.0, n_samples),
            biomass_sample_time_s=np.array([time_s[0], time_s[-1]]),
            biomass_dry_g_head=np.array([1.0, 3.0]),
        )

    def transitions(self, team):
        if team in {calibration.KOIDRA_VALIDATION_TEAM, calibration.KOIDRA_TEST_TEAM}:
            raise AssertionError(f"held-out Koidra team was accessed: {team}")
        self.transition_calls.append(team)
        return self.make_transition(team)

    def climate(self, team):
        assert team in calibration.KOIDRA_PREDICTOR_TRAIN_TEAMS
        return SimpleNamespace(start=self._start)

    def load_numeric_csv(self, relative_path):
        team = relative_path.parts[0]
        assert team in calibration.KOIDRA_PREDICTOR_TRAIN_TEAMS
        end_s = 192 * self.dt
        return SimpleNamespace(
            start=self._start,
            time_s=np.array([0.0, end_s]),
            columns=("Plant Density",),
            values=np.array([[25.0], [25.0]]),
        )


def test_koidra_transpiration_audit_is_train_only_and_uses_three_state_contract(
    tmp_path,
):
    dataset = _TrainOnlyKoidraFixture(tmp_path)
    scope = calibration._koidra_transpiration_audit_scope(dataset)
    expected_teams = list(calibration.KOIDRA_PREDICTOR_TRAIN_TEAMS)
    assert scope["used_teams"] == expected_teams
    assert scope["excluded_teams"] == ["CVA", "Reference"]
    assert scope["train_only_transition_fingerprint_sha256"] == ("training-transitions-sha256")
    assert dataset.fingerprint_calls == [tuple(expected_teams)]

    transition = dataset.make_transition(expected_teams[0])
    canopy_dry_mass, within_support = calibration._koidra_canopy_dry_mass_kg_m2(
        dataset,
        expected_teams[0],
        transition,
    )
    assert np.all(within_support)
    assert canopy_dry_mass[0] == pytest.approx(1.0 * 25.0 / 1000.0)
    assert canopy_dry_mass[96] == pytest.approx(2.0 * 25.0 / 1000.0)

    rows = calibration._koidra_team_days(
        dataset,
        np.array([0.0, 1.0]),
        np.zeros(2),
        teams=tuple(scope["used_teams"]),
    )
    assert dataset.transition_calls == expected_teams
    assert {row[0] for row in rows} == set(expected_teams)
    assert len(rows) == 2 * len(expected_teams)


def test_piecewise_design_interpolates_and_clips():
    design = piecewise_linear_design([-1.0, 0.25, 0.75, 2.0], [0.0, 0.5, 1.0])
    values = design @ np.array([0.0, 2.0, 4.0])
    assert np.allclose(values, [0.0, 1.0, 3.0, 4.0])
    assert np.allclose(design.sum(axis=1), 1.0)


def test_log_stage_fit_recovers_positive_smooth_curve():
    knots = np.array([0.0, 0.5, 1.0])
    progress = np.linspace(0.0, 1.0, 101)
    truth = np.log([0.6, 1.2, 0.9])
    values = np.exp(piecewise_linear_design(progress, knots) @ truth)
    fitted, covariance, metrics = fit_log_stage_curve(progress, values, knots, smooth_strength=0.0)
    assert np.allclose(fitted, truth, atol=1e-10)
    assert covariance.shape == (3, 3)
    assert metrics["rmse_log"] < 1e-10


def test_calibration_round_trip_and_fixed_yield(tmp_path):
    prior = CalibratedBiologicalPrior.from_dict(_payload())
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(prior.to_dict()), encoding="utf-8")
    loaded = CalibratedBiologicalPrior.load(path)
    mean = loaded.multipliers(0.5)
    sampled = loaded.multipliers(0.5, np.ones(2))
    assert mean["yield"] == sampled["yield"] == 1.0
    assert all(value > 0 for value in sampled.values())
    assert loaded.schema_version == CALIBRATION_SCHEMA
    assert loaded.latent_dim == 2
    assert loaded.active_regime_directions == ACTIVE_REGIME_DIRECTIONS
    assert loaded.calibration_fingerprint == prior.to_dict()["calibration_fingerprint"]


def test_v1_loading_and_multiplier_mapping_are_exactly_backward_compatible():
    prior = CalibratedBiologicalPrior.from_dict(_v1_payload())
    eigenvalues, eigenvectors = np.linalg.eigh(prior.latent_covariance)
    historical_loading = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
    np.testing.assert_array_equal(prior.latent_sqrt(), historical_loading)
    assert prior.latent_dim == 5
    serialized = prior.to_dict()
    assert serialized["schema_version"] == LEGACY_CALIBRATION_SCHEMA
    assert "active_regime_directions" not in serialized

    progress = 0.37
    latent = np.array([0.2, -0.3, 0.4, -0.5, 0.6])
    offsets = historical_loading @ latent
    got = prior.multipliers(progress, latent)
    for index, key in enumerate(MULTIPLIER_KEYS):
        if key == "yield":
            assert got[key] == 1.0
            continue
        mean_log = np.interp(
            progress,
            prior.knots,
            prior.mean_log_multipliers[key],
        )
        assert got[key] == pytest.approx(np.exp(np.clip(mean_log + offsets[index], -3.0, 3.0)))


def test_v2_loading_is_symmetric_rank_two_and_reconstructs_covariance():
    payload = _payload()
    covariance = np.zeros((5, 5))
    covariance[:2, :2] = np.array([[0.04, 0.01], [0.01, 0.09]])
    payload["latent_covariance"] = covariance.tolist()
    prior = CalibratedBiologicalPrior.from_dict(payload)
    loading = prior.latent_sqrt()
    assert loading.shape == (5, 2)
    np.testing.assert_allclose(loading[:2], loading[:2].T, atol=1e-14)
    np.testing.assert_array_equal(loading[2:], np.zeros((3, 2)))
    np.testing.assert_allclose(loading @ loading.T, covariance, atol=1e-14)


def test_v2_rejects_wrong_active_directions():
    payload = _payload()
    payload["active_regime_directions"] = ["photo", "resp"]
    with pytest.raises(ValueError, match="active_regime_directions"):
        CalibratedBiologicalPrior.from_dict(payload)


@pytest.mark.parametrize("key", INACTIVE_REGIME_DIRECTIONS)
def test_v2_rejects_nonzero_inactive_covariance(key):
    payload = _payload()
    covariance = np.asarray(payload["latent_covariance"], dtype=float)
    index = MULTIPLIER_KEYS.index(key)
    covariance[index, index] = 0.01
    payload["latent_covariance"] = covariance.tolist()
    with pytest.raises(ValueError, match="zero"):
        CalibratedBiologicalPrior.from_dict(payload)


@pytest.mark.parametrize("key", ("resp", "transpiration"))
def test_v2_rejects_stage_varying_inactive_mean(key):
    payload = _payload()
    payload["mean_log_multipliers"][key][1] = 0.1
    with pytest.raises(ValueError, match=key):
        CalibratedBiologicalPrior.from_dict(payload)


def test_data_scaled_regime_covariance_has_no_clipping_or_artificial_directions():
    # Both scales exceed the old arbitrary upper clips (0.20 and 0.25), proving
    # that this helper returns the data calculation rather than a clipped value.
    growth_covariance = np.diag([0.09, 0.09, 0.09, 0.01])
    covariance, metrics = calibration._data_scaled_regime_covariance(
        growth_covariance,
        0.4,
        n_knots=3,
    )
    assert covariance[0, 0] == pytest.approx(0.3**2)
    assert covariance[1, 1] == pytest.approx(0.4**2)
    np.testing.assert_array_equal(covariance[2:, :], np.zeros((3, 5)))
    np.testing.assert_array_equal(covariance[:, 2:], np.zeros((5, 3)))
    assert metrics["photo_log_scale"] == pytest.approx(0.3)
    assert metrics["lai_log_scale"] == pytest.approx(0.4)
    assert metrics["clipping_applied"] is False
    assert metrics["effective_latent_dimension"] == 2


def test_calibration_rejects_free_yield():
    payload = _payload()
    payload["mean_log_multipliers"]["yield"][1] = 0.1
    with pytest.raises(ValueError, match="yield"):
        CalibratedBiologicalPrior.from_dict(payload)


def test_regime_bank_accepts_object_or_path_without_changing_legacy_rng(tmp_path):
    legacy = RegimeBank(n_train=2, n_eval=1, seed=7)
    expected_rng = np.random.default_rng(7)
    assert np.allclose(legacy.train[0].theta_bio, expected_rng.normal(size=5))

    prior = CalibratedBiologicalPrior.from_dict(_v1_payload())
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(prior.to_dict()), encoding="utf-8")
    from_object = RegimeBank(n_train=2, n_eval=1, seed=7, calibration=prior)
    from_path = RegimeBank(n_train=2, n_eval=1, seed=7, calibration_path=path)
    assert np.allclose(from_object.train[0].theta_bio, legacy.train[0].theta_bio)
    assert from_object.train[0].multipliers(12345.0) == from_path.train[0].multipliers(12345.0)
    assert from_object.train[0].multipliers(12345.0)["yield"] == 1.0


def test_v2_regime_bank_samples_only_photo_and_lai_directions(tmp_path):
    prior = CalibratedBiologicalPrior.from_dict(_payload())
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(prior.to_dict()), encoding="utf-8")
    bank = RegimeBank(n_train=2, n_eval=1, seed=7, calibration_path=path)
    expected_rng = np.random.default_rng(7)
    assert bank.dim == 2
    assert bank.train[0].theta_bio.shape == (2,)
    np.testing.assert_allclose(bank.train[0].theta_bio, expected_rng.normal(size=2))

    first = bank.train[0].multipliers(12 * 86400.0)
    second = bank.train[1].multipliers(12 * 86400.0)
    assert any(first[key] != second[key] for key in ACTIVE_REGIME_DIRECTIONS)
    for key in INACTIVE_REGIME_DIRECTIONS:
        assert first[key] == second[key]
    with pytest.raises(ValueError, match="require dim=2"):
        RegimeBank(n_train=1, n_eval=0, dim=5, calibration=prior)
    with pytest.raises(ValueError, match="latent must contain 2"):
        prior.multipliers(0.5, np.ones(5))


def test_v2_lai_direction_changes_climate_without_transpiration_latent():
    prior = CalibratedBiologicalPrior.from_dict(_payload())
    low = prior.multipliers(0.5, np.array([0.0, -3.0]))
    high = prior.multipliers(0.5, np.array([0.0, 3.0]))
    assert low["transpiration"] == high["transpiration"] == 1.0
    assert low["resp"] == high["resp"]
    assert low["yield"] == high["yield"] == 1.0
    assert low["lai"] < high["lai"]

    model = VanHentenModel()
    state = np.array([0.08, 8e-4, 20.0, 0.008])
    action = np.array([0.4, 1.0, 30.0])
    disturbance = np.array([300.0, 7e-4, 10.0, 0.006])
    low_derivative = model.derivatives(state, action, disturbance, crop_mult=low)
    high_derivative = model.derivatives(state, action, disturbance, crop_mult=high)
    assert not np.isclose(low_derivative[2], high_derivative[2])
    assert not np.isclose(low_derivative[3], high_derivative[3])


def test_regime_bank_rejects_ambiguous_calibration(tmp_path):
    prior = CalibratedBiologicalPrior.from_dict(_payload())
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(prior.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="not both"):
        RegimeBank(calibration=prior, calibration_path=path)
