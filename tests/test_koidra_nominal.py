import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common.params import VanHentenParams
from modeling.koidra_nominal import (
    KOIDRA_NOMINAL_SCHEMA,
    KoidraPositiveClimateNominal,
    koidra_nominal_features,
    torch_koidra_nominal_step,
)
from modeling.van_henten import saturation_vapour_conc


TRAIN_TEAMS = (
    "DigitalCucumbers",
    "Koala",
    "MondayLettuce",
    "VeggieMight",
)


class _FakeStrictKoidraDataset:
    dt = 900.0

    def __init__(self, n_transitions=64):
        self.calls = []
        self.fingerprint_calls = []
        self.records = {
            team: self._make_record(index, n_transitions)
            for index, team in enumerate(TRAIN_TEAMS)
        }

    @staticmethod
    def _make_record(team_index, n_transitions):
        rng = np.random.default_rng(100 + team_index)
        temperature = rng.uniform(17.0, 27.0, n_transitions)
        saturation = saturation_vapour_conc(temperature, VanHentenParams())
        state = np.column_stack(
            [
                rng.uniform(4.5e-4, 1.4e-3, n_transitions),
                temperature,
                rng.uniform(0.45, 0.9, n_transitions) * saturation,
            ]
        )
        actions = np.column_stack(
            [
                rng.uniform(0.0, 1.2, n_transitions),
                rng.uniform(0.0, 7.5, n_transitions),
                rng.uniform(0.0, 150.0, n_transitions),
            ]
        )
        outside_temperature = rng.uniform(5.0, 30.0, n_transitions)
        outside_saturation = saturation_vapour_conc(
            outside_temperature, VanHentenParams()
        )
        disturbances = np.column_stack(
            [
                rng.uniform(0.0, 700.0, n_transitions),
                rng.uniform(5.5e-4, 8.0e-4, n_transitions),
                outside_temperature,
                rng.uniform(0.3, 0.95, n_transitions) * outside_saturation,
            ]
        )
        xi = np.concatenate([state, actions, disturbances], axis=1)
        feature_blocks = koidra_nominal_features(xi)
        intercepts = np.array([2.0e-6, 0.015, 1.5e-5])
        coefficients = (
            np.array([0.025, 0.004, 8.0e-6, 0.02]),
            np.array([0.006, 0.0015, 1.5e-4, 1.5e-3, 0.8]),
            np.array([0.03, 0.004, 0.015, 8.0e-6]),
        )
        delta = np.column_stack(
            [
                intercept + matrix @ coefficient
                for intercept, coefficient, matrix in zip(
                    intercepts, coefficients, feature_blocks
                )
            ]
        )
        return SimpleNamespace(
            xi=xi,
            eta=state + delta,
            time_s=np.arange(n_transitions + 1, dtype=float) * 900.0,
        )

    def transitions(self, team):
        if team in {"CVA", "Reference"}:
            raise AssertionError(f"holdout team {team} must not be read")
        self.calls.append(team)
        return self.records[team]

    def transition_fingerprint(self, teams):
        teams = tuple(teams)
        self.fingerprint_calls.append(teams)
        return "fake:" + ",".join(teams)


@pytest.fixture
def fitted_nominal():
    dataset = _FakeStrictKoidraDataset()
    return dataset, KoidraPositiveClimateNominal.fit(dataset, TRAIN_TEAMS)


def test_fit_uses_only_four_explicit_unique_continuous_team_sequences(fitted_nominal):
    dataset, nominal = fitted_nominal

    assert dataset.calls == list(TRAIN_TEAMS)
    assert dataset.fingerprint_calls == [TRAIN_TEAMS]
    assert nominal.fit_teams == TRAIN_TEAMS
    assert nominal.n_transitions == 4 * 64
    assert nominal.n_transitions_by_team == {team: 64 for team in TRAIN_TEAMS}
    assert all(np.all(coefficient >= 0.0) for coefficient in nominal.coefficients)
    assert nominal.contract["schema"] == KOIDRA_NOMINAL_SCHEMA
    assert nominal.contract["fit_split_role"] == "train_teams_only"

    with pytest.raises(ValueError, match="four unique explicit teams"):
        KoidraPositiveClimateNominal.fit(dataset, TRAIN_TEAMS[:3])


def test_contract_json_roundtrip_preserves_predictions_and_rejects_negative_coefficients(
    fitted_nominal,
):
    dataset, nominal = fitted_nominal
    payload = json.loads(json.dumps(nominal.to_dict()))
    restored = KoidraPositiveClimateNominal.from_dict(payload)
    xi = dataset.records[TRAIN_TEAMS[0]].xi[:12]

    assert restored.to_dict() == payload
    np.testing.assert_allclose(
        restored.predict_from_regressor(xi),
        nominal.predict_from_regressor(xi),
        rtol=0.0,
        atol=0.0,
    )

    invalid = json.loads(json.dumps(payload))
    invalid["coefficients"][0][0] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        KoidraPositiveClimateNominal.from_dict(invalid)


def test_numpy_and_torch_nominal_steps_match_and_remain_finite_for_15_steps(
    fitted_nominal,
):
    dataset, nominal = fitted_nominal
    record = dataset.records[TRAIN_TEAMS[1]]
    numpy_state = record.xi[0, :3].copy()
    torch_state = torch.tensor(numpy_state, dtype=torch.float64)
    torch_nominal = nominal.to_torch(dtype=torch.float64)

    for index in range(15):
        actions = record.xi[index, 3:6]
        disturbances = record.xi[index, 6:]
        numpy_state = nominal.predict(numpy_state, actions, disturbances)
        torch_state = torch_koidra_nominal_step(
            torch_state,
            torch.tensor(actions, dtype=torch.float64),
            torch.tensor(disturbances, dtype=torch.float64),
            torch_nominal,
        )
        assert np.all(np.isfinite(numpy_state))
        assert torch.all(torch.isfinite(torch_state))

    np.testing.assert_allclose(
        torch_state.detach().numpy(), numpy_state, rtol=2e-12, atol=2e-12
    )


def test_numpy_linearization_reproduces_a_nearby_prediction(fitted_nominal):
    dataset, nominal = fitted_nominal
    row = dataset.records[TRAIN_TEAMS[2]].xi[10]
    state, actions, disturbances = row[:3], row[3:6], row[6:]
    matrix_a, matrix_b, matrix_e, offset = nominal.linearize(
        state, actions, disturbances
    )
    perturbation = np.array(
        [2e-8, 2e-4, 2e-7, 1e-5, 1e-5, 1e-4, 1e-4, 2e-8, 1e-4, 2e-7]
    )
    nearby = row + perturbation
    affine = (
        matrix_a @ nearby[:3]
        + matrix_b @ nearby[3:6]
        + matrix_e @ nearby[6:]
        + offset
    )
    exact = nominal.predict_from_regressor(nearby)

    np.testing.assert_allclose(affine, exact, rtol=1e-8, atol=1e-9)
