"""Sign-constrained three-state nominal model for Koidra climate records.

The model deliberately follows the strict measured-data contract

    [C, T, H, u_co2, u_vent, u_heat, I_out, C_out, T_out, H_out]
        -> [C_next, T_next, H_next].

It is a climate grey-box, not a crop-growth model.  Sparse destructive biomass
measurements never enter its regressors or targets.  Fitting consumes the four
complete greenhouse-team trajectories explicitly supplied by the caller, once
per transition; it does not discover validation or evaluation teams itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

from common.params import VanHentenParams
from modeling.koidra_lettuce import KOIDRA_INPUT_CHANNELS, KOIDRA_STATE_CHANNELS
from modeling.van_henten import saturation_vapour_conc


KOIDRA_NOMINAL_SCHEMA = "koidra_positive_climate_nominal_v1"
KOIDRA_NOMINAL_FEATURE_NAMES = (
    (
        "C_exchange",
        "vent_C_exchange",
        "CO2_dose_proxy",
        "negative_light_CO2_sink_proxy",
    ),
    (
        "T_exchange",
        "vent_T_exchange",
        "outdoor_radiation",
        "heat_proxy",
        "negative_VPD_cooling_proxy",
    ),
    (
        "H_exchange",
        "vent_H_exchange",
        "VPD_source_proxy",
        "radiation_VPD_source_proxy",
    ),
)


def _as_regressor_matrix(xi: np.ndarray) -> tuple[np.ndarray, bool]:
    values = np.asarray(xi, dtype=float)
    single = values.ndim == 1
    values = np.atleast_2d(values)
    expected = len(KOIDRA_INPUT_CHANNELS)
    if values.ndim != 2 or values.shape[1] != expected:
        raise ValueError(f"Koidra regressor must have shape (N, {expected})")
    if not np.all(np.isfinite(values)):
        raise ValueError("Koidra regressor contains non-finite values")
    return values, single


def koidra_nominal_features(xi: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return positive-oriented feature matrices for the C/T/H increments."""

    values, _ = _as_regressor_matrix(xi)
    (
        carbon,
        temperature,
        humidity,
        u_co2,
        u_vent,
        u_heat,
        radiation,
        carbon_out,
        temperature_out,
        humidity_out,
    ) = values.T

    params = VanHentenParams()
    saturation = saturation_vapour_conc(temperature, params)
    vpd_mass = np.maximum(saturation - humidity, 0.0)
    temperature_factor = np.maximum(
        -params.c_co2_1 * temperature**2
        + params.c_co2_2 * temperature
        - params.c_co2_3,
        0.0,
    )
    # Outdoor radiation is the only light channel in the strict 10-input
    # contract.  This term is therefore an oriented sink proxy, not a direct
    # measurement of canopy photosynthesis.
    light_carbon_sink = (
        radiation
        * temperature_factor
        * np.maximum(carbon - params.c_gamma, 0.0)
    )

    carbon_features = np.column_stack(
        [
            carbon_out - carbon,
            u_vent * (carbon_out - carbon),
            u_co2,
            -light_carbon_sink,
        ]
    )
    temperature_features = np.column_stack(
        [
            temperature_out - temperature,
            u_vent * (temperature_out - temperature),
            radiation,
            u_heat,
            -vpd_mass,
        ]
    )
    humidity_features = np.column_stack(
        [
            humidity_out - humidity,
            u_vent * (humidity_out - humidity),
            vpd_mass,
            radiation * vpd_mass,
        ]
    )
    return carbon_features, temperature_features, humidity_features


def _torch_features(
    state: torch.Tensor,
    actions: torch.Tensor,
    disturbances: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    if not state.is_floating_point():
        raise TypeError("Koidra nominal state tensor must use a floating dtype")
    if state.shape[-1] != 3 or actions.shape[-1] != 3 or disturbances.shape[-1] != 4:
        raise ValueError("Koidra nominal tensors must end in state/action/weather 3/3/4")
    if state.shape[:-1] != actions.shape[:-1] or state.shape[:-1] != disturbances.shape[:-1]:
        raise ValueError("Koidra nominal tensors must have matching leading shapes")
    if actions.dtype != state.dtype or disturbances.dtype != state.dtype:
        raise TypeError("Koidra nominal tensors must use one common dtype")
    if actions.device != state.device or disturbances.device != state.device:
        raise ValueError("Koidra nominal tensors must be on one device")

    carbon, temperature, humidity = state.unbind(dim=-1)
    u_co2, u_vent, u_heat = actions.unbind(dim=-1)
    radiation, carbon_out, temperature_out, humidity_out = disturbances.unbind(dim=-1)
    params = VanHentenParams()
    saturation = (
        params.c_v1
        * params.c_h2o
        / (params.c_v2 * (temperature + params.c_v3))
        * torch.exp(params.c_v4 * temperature / (temperature + params.c_v5))
    )
    vpd_mass = torch.clamp(saturation - humidity, min=0.0)
    temperature_factor = torch.clamp(
        -params.c_co2_1 * temperature**2
        + params.c_co2_2 * temperature
        - params.c_co2_3,
        min=0.0,
    )
    light_carbon_sink = (
        radiation
        * temperature_factor
        * torch.clamp(carbon - params.c_gamma, min=0.0)
    )
    carbon_features = torch.stack(
        (
            carbon_out - carbon,
            u_vent * (carbon_out - carbon),
            u_co2,
            -light_carbon_sink,
        ),
        dim=-1,
    )
    temperature_features = torch.stack(
        (
            temperature_out - temperature,
            u_vent * (temperature_out - temperature),
            radiation,
            u_heat,
            -vpd_mass,
        ),
        dim=-1,
    )
    humidity_features = torch.stack(
        (
            humidity_out - humidity,
            u_vent * (humidity_out - humidity),
            vpd_mass,
            radiation * vpd_mass,
        ),
        dim=-1,
    )
    return carbon_features, temperature_features, humidity_features


@dataclass(frozen=True)
class TorchKoidraClimateNominal:
    """Device-local fitted coefficients for differentiable recursive training."""

    intercepts: torch.Tensor
    coefficients: tuple[torch.Tensor, ...]

    def step(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        disturbances: torch.Tensor,
    ) -> torch.Tensor:
        features = _torch_features(state, actions, disturbances)
        if self.intercepts.shape != (3,) or len(self.coefficients) != 3:
            raise ValueError("invalid Torch Koidra nominal parameter shapes")
        increments = torch.stack(
            [
                intercept + torch.sum(matrix * coefficient, dim=-1)
                for intercept, coefficient, matrix in zip(
                    self.intercepts, self.coefficients, features
                )
            ],
            dim=-1,
        )
        return state + increments


def torch_koidra_nominal_step(
    state: torch.Tensor,
    actions: torch.Tensor,
    disturbances: torch.Tensor,
    nominal: TorchKoidraClimateNominal | KoidraPositiveClimateNominal,
) -> torch.Tensor:
    """Apply one differentiable nominal step.

    Training code should call ``nominal.to_torch(...)`` once and pass the
    resulting ``TorchKoidraClimateNominal`` on every recursive horizon step.
    """

    if isinstance(nominal, KoidraPositiveClimateNominal):
        nominal = nominal.to_torch(device=state.device, dtype=state.dtype)
    if not isinstance(nominal, TorchKoidraClimateNominal):
        raise TypeError("nominal must be a fitted NumPy or Torch Koidra nominal model")
    return nominal.step(state, actions, disturbances)


@dataclass(frozen=True)
class KoidraPositiveClimateNominal:
    """Fitted sign-constrained nominal transition for measured Koidra climate."""

    intercepts: np.ndarray
    coefficients: tuple[np.ndarray, ...]
    feature_scales: tuple[np.ndarray, ...]
    fit_teams: tuple[str, ...]
    n_transitions_by_team: Mapping[str, int]
    dt_seconds: float = 900.0
    data_sha256: str | None = None

    def __post_init__(self) -> None:
        intercepts = np.asarray(self.intercepts, dtype=float).copy()
        coefficients = tuple(np.asarray(value, dtype=float).copy() for value in self.coefficients)
        feature_scales = tuple(np.asarray(value, dtype=float).copy() for value in self.feature_scales)
        teams = tuple(str(team) for team in self.fit_teams)
        counts = {str(team): int(count) for team, count in self.n_transitions_by_team.items()}

        if intercepts.shape != (3,) or not np.all(np.isfinite(intercepts)):
            raise ValueError("Koidra nominal intercepts must be three finite values")
        if len(coefficients) != 3 or len(feature_scales) != 3:
            raise ValueError("Koidra nominal requires three coefficient/scale blocks")
        for names, coefficient, scale in zip(
            KOIDRA_NOMINAL_FEATURE_NAMES, coefficients, feature_scales
        ):
            if coefficient.shape != (len(names),) or scale.shape != (len(names),):
                raise ValueError("Koidra nominal coefficient/scale shape mismatch")
            if not np.all(np.isfinite(coefficient)) or np.any(coefficient < 0.0):
                raise ValueError("Koidra nominal coefficients must be finite and non-negative")
            if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
                raise ValueError("Koidra nominal feature scales must be positive and finite")
        if len(teams) != 4 or len(set(teams)) != 4 or any(not team for team in teams):
            raise ValueError("Koidra nominal fitting requires four unique explicit teams")
        if set(counts) != set(teams) or any(count <= 0 for count in counts.values()):
            raise ValueError("transition counts must contain one positive value per fit team")
        if not np.isfinite(self.dt_seconds) or self.dt_seconds <= 0:
            raise ValueError("dt_seconds must be positive and finite")
        if self.data_sha256 is not None and not str(self.data_sha256):
            raise ValueError("data_sha256 must be a non-empty string or None")

        for value in (intercepts, *coefficients, *feature_scales):
            value.setflags(write=False)
        object.__setattr__(self, "intercepts", intercepts)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "feature_scales", feature_scales)
        object.__setattr__(self, "fit_teams", teams)
        object.__setattr__(self, "n_transitions_by_team", counts)
        object.__setattr__(self, "dt_seconds", float(self.dt_seconds))
        object.__setattr__(
            self,
            "data_sha256",
            None if self.data_sha256 is None else str(self.data_sha256),
        )

    @classmethod
    def fit(
        cls,
        dataset: Any,
        teams: Sequence[str],
        *,
        dt_seconds: float | None = None,
    ) -> KoidraPositiveClimateNominal:
        """Fit from four explicitly supplied complete team trajectories.

        The function calls ``dataset.transitions(team)`` exactly once for each
        supplied team and never calls ``dataset.teams()``.  Consequently the
        caller, not this class, controls validation/evaluation exclusion.
        """

        fit_teams = tuple(str(team) for team in teams)
        if len(fit_teams) != 4 or len(set(fit_teams)) != 4:
            raise ValueError("Koidra nominal fitting requires four unique explicit teams")
        if any(not team for team in fit_teams):
            raise ValueError("Koidra nominal team names must be non-empty")

        regressors: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        counts: dict[str, int] = {}
        for team in fit_teams:
            transitions = dataset.transitions(team)
            xi, _ = _as_regressor_matrix(transitions.xi)
            eta = np.asarray(transitions.eta, dtype=float)
            if eta.shape != (len(xi), len(KOIDRA_STATE_CHANNELS)):
                raise ValueError(f"Koidra team {team!r} has incompatible transition shapes")
            if not np.all(np.isfinite(eta)):
                raise ValueError(f"Koidra team {team!r} has non-finite targets")
            time_s = getattr(transitions, "time_s", None)
            if time_s is not None:
                time_s = np.asarray(time_s, dtype=float)
                if len(time_s) != len(xi) + 1 or not np.all(np.diff(time_s) > 0.0):
                    raise ValueError(
                        f"Koidra team {team!r} must provide one strictly increasing "
                        "continuous timestamp sequence"
                    )
            regressors.append(xi)
            targets.append(eta)
            counts[team] = int(len(xi))

        xi_all = np.concatenate(regressors, axis=0)
        eta_all = np.concatenate(targets, axis=0)
        delta = eta_all - xi_all[:, : len(KOIDRA_STATE_CHANNELS)]
        feature_blocks = koidra_nominal_features(xi_all)
        intercepts: list[float] = []
        coefficients: list[np.ndarray] = []
        feature_scales: list[np.ndarray] = []
        for channel, matrix in enumerate(feature_blocks):
            scale = np.maximum(np.sqrt(np.mean(matrix**2, axis=0)), 1e-12)
            estimator = LinearRegression(positive=True).fit(
                matrix / scale, delta[:, channel]
            )
            physical_coefficients = np.maximum(estimator.coef_ / scale, 0.0)
            intercepts.append(float(estimator.intercept_))
            coefficients.append(np.asarray(physical_coefficients, dtype=float))
            feature_scales.append(np.asarray(scale, dtype=float))

        resolved_dt = (
            float(dt_seconds)
            if dt_seconds is not None
            else float(getattr(dataset, "dt", 900.0))
        )
        fingerprint = getattr(dataset, "transition_fingerprint", None)
        data_sha256 = fingerprint(fit_teams) if callable(fingerprint) else None
        return cls(
            intercepts=np.asarray(intercepts),
            coefficients=tuple(coefficients),
            feature_scales=tuple(feature_scales),
            fit_teams=fit_teams,
            n_transitions_by_team=counts,
            dt_seconds=resolved_dt,
            data_sha256=data_sha256,
        )

    @property
    def n_transitions(self) -> int:
        return int(sum(self.n_transitions_by_team.values()))

    @property
    def contract(self) -> dict[str, Any]:
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable reconstruction and provenance contract."""

        return {
            "schema": KOIDRA_NOMINAL_SCHEMA,
            "input_channels": list(KOIDRA_INPUT_CHANNELS),
            "target_channels": list(KOIDRA_STATE_CHANNELS),
            "feature_names": [list(names) for names in KOIDRA_NOMINAL_FEATURE_NAMES],
            "coefficient_constraint": "nonnegative_after_positive_oriented_features",
            "estimator": "sklearn_linear_regression_positive_true",
            "fit_intercept": True,
            "fit_split_role": "train_teams_only",
            "fit_teams": list(self.fit_teams),
            "n_transitions_by_team": dict(self.n_transitions_by_team),
            "n_transitions": self.n_transitions,
            "dt_seconds": self.dt_seconds,
            "data_sha256": self.data_sha256,
            "intercepts": self.intercepts.tolist(),
            "coefficients": [value.tolist() for value in self.coefficients],
            "feature_scales": [value.tolist() for value in self.feature_scales],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> KoidraPositiveClimateNominal:
        """Reconstruct a fitted model while validating the strict contract."""

        if payload.get("schema") != KOIDRA_NOMINAL_SCHEMA:
            raise ValueError("unsupported Koidra nominal schema")
        if tuple(payload.get("input_channels", ())) != tuple(KOIDRA_INPUT_CHANNELS):
            raise ValueError("Koidra nominal input-channel contract mismatch")
        if tuple(payload.get("target_channels", ())) != tuple(KOIDRA_STATE_CHANNELS):
            raise ValueError("Koidra nominal target-channel contract mismatch")
        feature_names = tuple(tuple(names) for names in payload.get("feature_names", ()))
        if feature_names != KOIDRA_NOMINAL_FEATURE_NAMES:
            raise ValueError("Koidra nominal feature contract mismatch")
        counts = payload.get("n_transitions_by_team")
        if not isinstance(counts, Mapping):
            raise ValueError("Koidra nominal transition-count contract is missing")
        model = cls(
            intercepts=np.asarray(payload.get("intercepts"), dtype=float),
            coefficients=tuple(
                np.asarray(value, dtype=float) for value in payload.get("coefficients", ())
            ),
            feature_scales=tuple(
                np.asarray(value, dtype=float) for value in payload.get("feature_scales", ())
            ),
            fit_teams=tuple(payload.get("fit_teams", ())),
            n_transitions_by_team=counts,
            dt_seconds=float(payload.get("dt_seconds", np.nan)),
            data_sha256=payload.get("data_sha256"),
        )
        if payload.get("n_transitions") != model.n_transitions:
            raise ValueError("Koidra nominal total transition count is inconsistent")
        return model

    def clone(self) -> KoidraPositiveClimateNominal:
        return self.from_dict(self.to_dict())

    def predict_delta_from_regressor(self, xi: np.ndarray) -> np.ndarray:
        values, single = _as_regressor_matrix(xi)
        increments = np.column_stack(
            [
                intercept + matrix @ coefficient
                for intercept, coefficient, matrix in zip(
                    self.intercepts,
                    self.coefficients,
                    koidra_nominal_features(values),
                )
            ]
        )
        return increments[0] if single else increments

    def predict_from_regressor(self, xi: np.ndarray) -> np.ndarray:
        values, single = _as_regressor_matrix(xi)
        prediction = values[:, :3] + np.atleast_2d(
            self.predict_delta_from_regressor(values)
        )
        return prediction[0] if single else prediction

    def predict(self, state: np.ndarray, actions: np.ndarray, disturbances: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        actions = np.asarray(actions, dtype=float)
        disturbances = np.asarray(disturbances, dtype=float)
        if state.shape[:-1] != actions.shape[:-1] or state.shape[:-1] != disturbances.shape[:-1]:
            raise ValueError("Koidra nominal arrays must have matching leading shapes")
        if state.shape[-1:] != (3,) or actions.shape[-1:] != (3,) or disturbances.shape[-1:] != (4,):
            raise ValueError("Koidra nominal arrays must end in state/action/weather 3/3/4")
        return self.predict_from_regressor(
            np.concatenate([state, actions, disturbances], axis=-1)
        )

    def linearize(
        self,
        state: np.ndarray,
        actions: np.ndarray,
        disturbances: np.ndarray,
        *,
        relative_step: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``A, B, E, c`` for a local affine one-step approximation."""

        state = np.asarray(state, dtype=float)
        actions = np.asarray(actions, dtype=float)
        disturbances = np.asarray(disturbances, dtype=float)
        if state.shape != (3,) or actions.shape != (3,) or disturbances.shape != (4,):
            raise ValueError("linearize expects one state/action/weather vector of size 3/3/4")
        if not np.isfinite(relative_step) or relative_step <= 0:
            raise ValueError("relative_step must be positive and finite")
        operating_point = np.concatenate([state, actions, disturbances])
        jacobian = np.empty((3, 10), dtype=float)
        for column in range(len(operating_point)):
            step = relative_step * max(1.0, abs(float(operating_point[column])))
            plus, minus = operating_point.copy(), operating_point.copy()
            plus[column] += step
            minus[column] -= step
            jacobian[:, column] = (
                self.predict_from_regressor(plus)
                - self.predict_from_regressor(minus)
            ) / (2.0 * step)
        prediction = self.predict(state, actions, disturbances)
        matrix_a = jacobian[:, :3]
        matrix_b = jacobian[:, 3:6]
        matrix_e = jacobian[:, 6:]
        offset = prediction - matrix_a @ state - matrix_b @ actions - matrix_e @ disturbances
        return matrix_a, matrix_b, matrix_e, offset

    def to_torch(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> TorchKoidraClimateNominal:
        if not dtype.is_floating_point:
            raise TypeError("Torch Koidra nominal dtype must be floating point")
        return TorchKoidraClimateNominal(
            intercepts=torch.as_tensor(self.intercepts.copy(), dtype=dtype, device=device),
            coefficients=tuple(
                torch.as_tensor(value.copy(), dtype=dtype, device=device)
                for value in self.coefficients
            ),
        )


__all__ = [
    "KOIDRA_NOMINAL_FEATURE_NAMES",
    "KOIDRA_NOMINAL_SCHEMA",
    "KoidraPositiveClimateNominal",
    "TorchKoidraClimateNominal",
    "koidra_nominal_features",
    "torch_koidra_nominal_step",
]
