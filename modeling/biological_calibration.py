"""Versioned, auditable biological priors for the synthetic lettuce regimes.

The calibration deliberately separates quantities that are directly observed
from quantities that are only weakly identifiable.  A calibration JSON stores
mean *log*-multiplier curves on a common developmental grid and a covariance
for static between-regime offsets.  Log space guarantees positive physical
multipliers; the yield multiplier is fixed to one because the available dry-
matter data cannot separate conversion yield from photosynthetic efficiency.

Schema v1 retains the original five-dimensional synthetic offset exactly for
artifact reproducibility.  Schema v2 keeps the five physical multiplier slots
but permits only two latent directions: effective carbon gain (``photo``) and
effective canopy area (``lai``).  Respiration, yield conversion, and the extra
transpiration multiplier are fixed across v2 regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


LEGACY_CALIBRATION_SCHEMA = "lettuce_biological_calibration_v1"
CALIBRATION_SCHEMA = "lettuce_biological_calibration_v2"
SUPPORTED_CALIBRATION_SCHEMAS = (
    LEGACY_CALIBRATION_SCHEMA,
    CALIBRATION_SCHEMA,
)
MULTIPLIER_KEYS = ("photo", "lai", "resp", "yield", "transpiration")
ACTIVE_REGIME_DIRECTIONS = ("photo", "lai")
INACTIVE_REGIME_DIRECTIONS = tuple(
    key for key in MULTIPLIER_KEYS if key not in ACTIVE_REGIME_DIRECTIONS
)


def piecewise_linear_design(progress: Sequence[float], knots: Sequence[float]) -> np.ndarray:
    """Return interpolation weights for values defined at ``knots``.

    Values outside the knot range use the nearest endpoint.  Calibration files
    require endpoints zero and one, so this also gives a stable crop-cycle
    extrapolation contract.
    """

    progress = np.asarray(progress, dtype=float).reshape(-1)
    knots = np.asarray(knots, dtype=float).reshape(-1)
    if knots.size < 2 or not np.all(np.isfinite(knots)) or np.any(np.diff(knots) <= 0):
        raise ValueError("knots must contain at least two finite increasing values")
    if not np.all(np.isfinite(progress)):
        raise ValueError("progress contains non-finite values")
    design = np.zeros((progress.size, knots.size), dtype=float)
    clipped = np.clip(progress, knots[0], knots[-1])
    right = np.searchsorted(knots, clipped, side="right")
    right = np.clip(right, 1, knots.size - 1)
    left = right - 1
    span = knots[right] - knots[left]
    weight_right = (clipped - knots[left]) / span
    rows = np.arange(progress.size)
    design[rows, left] = 1.0 - weight_right
    design[rows, right] += weight_right
    return design


def fit_log_stage_curve(
    progress: Sequence[float],
    values: Sequence[float],
    knots: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    smooth_strength: float = 1.0,
    prior_log: Sequence[float] | None = None,
    prior_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit a positive piecewise-linear stage curve with ridge smoothing.

    The returned coefficients and covariance are in log-multiplier space.  The
    covariance is the local least-squares covariance of the knot means, not the
    between-regime covariance stored by :class:`CalibratedBiologicalPrior`.
    """

    progress = np.asarray(progress, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)
    knots = np.asarray(knots, dtype=float).reshape(-1)
    if progress.shape != values.shape or progress.size < knots.size:
        raise ValueError("progress/values must align and contain at least as many rows as knots")
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("stage-curve values must be finite and strictly positive")
    if smooth_strength < 0 or prior_strength < 0:
        raise ValueError("regularization strengths must be non-negative")
    design = piecewise_linear_design(progress, knots)
    log_values = np.log(values)
    if weights is None:
        weights_array = np.ones(progress.size, dtype=float)
    else:
        weights_array = np.asarray(weights, dtype=float).reshape(-1)
        if weights_array.shape != progress.shape or np.any(weights_array <= 0):
            raise ValueError("weights must be positive and align with progress")
    root_weight = np.sqrt(weights_array)
    rows = [design * root_weight[:, None]]
    targets = [log_values * root_weight]
    if knots.size >= 3 and smooth_strength:
        second_difference = np.diff(np.eye(knots.size), n=2, axis=0)
        rows.append(np.sqrt(smooth_strength) * second_difference)
        targets.append(np.zeros(second_difference.shape[0]))
    if prior_strength:
        prior = (
            np.zeros(knots.size, dtype=float)
            if prior_log is None
            else np.asarray(prior_log, dtype=float).reshape(-1)
        )
        if prior.shape != (knots.size,) or not np.all(np.isfinite(prior)):
            raise ValueError("prior_log must provide one finite value per knot")
        rows.append(np.sqrt(prior_strength) * np.eye(knots.size))
        targets.append(np.sqrt(prior_strength) * prior)
    augmented_x = np.vstack(rows)
    augmented_y = np.concatenate(targets)
    coefficients, *_ = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)
    fitted_log = design @ coefficients
    residual = log_values - fitted_log
    degrees = max(progress.size - knots.size, 1)
    sigma2 = float(np.sum(weights_array * residual**2) / degrees)
    covariance = sigma2 * np.linalg.pinv(augmented_x.T @ augmented_x)
    metrics = {
        "n": int(progress.size),
        "rmse_log": float(np.sqrt(np.mean(residual**2))),
        "mae_log": float(np.mean(np.abs(residual))),
    }
    return coefficients, covariance, metrics


def _canonical_fingerprint(payload: Mapping[str, Any]) -> str:
    material = dict(payload)
    material.pop("calibration_fingerprint", None)
    blob = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class CalibratedBiologicalPrior:
    """Mean stage curves and explicitly scoped synthetic regime variation."""

    knots: np.ndarray
    mean_log_multipliers: Mapping[str, np.ndarray]
    latent_covariance: np.ndarray
    cycle_days: float
    source_fingerprints: Mapping[str, str]
    identifiability: Mapping[str, Mapping[str, Any]]
    fit_metrics: Mapping[str, Any]
    calibration_fingerprint: str
    metadata: Mapping[str, Any]
    # Direct construction existed before schema v2.  Defaulting these two
    # fields to the legacy contract preserves that public behavior; v2 artifacts
    # are always validated and populated through ``from_dict``.
    schema_version: str = LEGACY_CALIBRATION_SCHEMA
    active_regime_directions: tuple[str, ...] = MULTIPLIER_KEYS

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibratedBiologicalPrior":
        schema_version = str(payload.get("schema_version", ""))
        if schema_version not in SUPPORTED_CALIBRATION_SCHEMAS:
            raise ValueError(f"unsupported calibration schema: {payload.get('schema_version')!r}")
        if schema_version == CALIBRATION_SCHEMA:
            multiplier_keys = tuple(payload.get("multiplier_keys", ()))
            if multiplier_keys != MULTIPLIER_KEYS:
                raise ValueError(f"schema v2 multiplier_keys must be exactly {MULTIPLIER_KEYS}")
            active_regime_directions = tuple(payload.get("active_regime_directions", ()))
            if active_regime_directions != ACTIVE_REGIME_DIRECTIONS:
                raise ValueError(
                    f"schema v2 active_regime_directions must be exactly {ACTIVE_REGIME_DIRECTIONS}"
                )
        else:
            # Do not infer a lower-rank contract from a v1 covariance: v1 files
            # retain their historical five-coordinate square-root mapping.
            active_regime_directions = MULTIPLIER_KEYS
        knots = np.asarray(payload.get("knots"), dtype=float)
        if (
            knots.ndim != 1
            or knots.size < 2
            or np.any(np.diff(knots) <= 0)
            or not np.isclose(knots[0], 0.0)
            or not np.isclose(knots[-1], 1.0)
        ):
            raise ValueError("calibration knots must increase from exactly 0 to 1")
        raw_mean = payload.get("mean_log_multipliers", {})
        if set(raw_mean) != set(MULTIPLIER_KEYS):
            raise ValueError(f"mean multiplier keys must be exactly {MULTIPLIER_KEYS}")
        means = {key: np.asarray(raw_mean[key], dtype=float) for key in MULTIPLIER_KEYS}
        if any(
            value.shape != knots.shape or not np.all(np.isfinite(value)) for value in means.values()
        ):
            raise ValueError("every mean log-multiplier curve must align with knots")
        if not np.allclose(means["yield"], 0.0, atol=1e-12):
            raise ValueError("yield is non-identifiable and must remain fixed at multiplier one")
        if schema_version == CALIBRATION_SCHEMA:
            if not np.allclose(means["resp"], means["resp"][0], atol=1e-12):
                raise ValueError(
                    "schema v2 respiration must be one global scale fixed across stages"
                )
            if not np.allclose(means["transpiration"], 0.0, atol=1e-12):
                raise ValueError(
                    "schema v2 extra transpiration mean must remain fixed at multiplier one"
                )
        covariance = np.asarray(payload.get("latent_covariance"), dtype=float)
        expected = (len(MULTIPLIER_KEYS), len(MULTIPLIER_KEYS))
        if covariance.shape != expected or not np.all(np.isfinite(covariance)):
            raise ValueError(f"latent_covariance must have shape {expected}")
        if not np.allclose(covariance, covariance.T, atol=1e-10):
            raise ValueError("latent_covariance must be symmetric")
        if np.min(np.linalg.eigvalsh(covariance)) < -1e-10:
            raise ValueError("latent_covariance must be positive semidefinite")
        yield_index = MULTIPLIER_KEYS.index("yield")
        if not np.allclose(covariance[yield_index], 0.0, atol=1e-12) or not np.allclose(
            covariance[:, yield_index], 0.0, atol=1e-12
        ):
            raise ValueError("fixed yield must have zero latent covariance")
        if schema_version == CALIBRATION_SCHEMA:
            for key in INACTIVE_REGIME_DIRECTIONS:
                index = MULTIPLIER_KEYS.index(key)
                if not np.allclose(covariance[index], 0.0, atol=1e-12) or not np.allclose(
                    covariance[:, index], 0.0, atol=1e-12
                ):
                    raise ValueError(
                        "schema v2 inactive regime directions "
                        f"{INACTIVE_REGIME_DIRECTIONS} must have zero covariance rows and columns"
                    )
            active_indices = [MULTIPLIER_KEYS.index(key) for key in ACTIVE_REGIME_DIRECTIONS]
            if np.any(np.diag(covariance)[active_indices] <= 0.0):
                raise ValueError(
                    "schema v2 photo and lai regime variances must be strictly positive"
                )
        cycle_days = float(payload.get("cycle_days", 0.0))
        if not np.isfinite(cycle_days) or cycle_days <= 0:
            raise ValueError("cycle_days must be positive")
        stated_fingerprint = str(payload.get("calibration_fingerprint", ""))
        actual_fingerprint = _canonical_fingerprint(payload)
        if stated_fingerprint and stated_fingerprint != actual_fingerprint:
            raise ValueError("calibration_fingerprint does not match JSON contents")
        identifiability = payload.get("identifiability", {})
        if set(identifiability) != set(MULTIPLIER_KEYS):
            raise ValueError("identifiability must document every biological multiplier")
        return cls(
            knots=knots,
            mean_log_multipliers=means,
            latent_covariance=covariance,
            cycle_days=cycle_days,
            source_fingerprints=dict(payload.get("source_fingerprints", {})),
            identifiability=dict(identifiability),
            fit_metrics=dict(payload.get("fit_metrics", {})),
            calibration_fingerprint=stated_fingerprint or actual_fingerprint,
            metadata=dict(payload.get("metadata", {})),
            schema_version=schema_version,
            active_regime_directions=active_regime_directions,
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibratedBiologicalPrior":
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"biological calibration not found: {path}")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @property
    def latent_dim(self) -> int:
        """Number of standard-normal coordinates consumed by this schema."""

        if self.schema_version == LEGACY_CALIBRATION_SCHEMA:
            return len(MULTIPLIER_KEYS)
        if tuple(self.active_regime_directions) != ACTIVE_REGIME_DIRECTIONS:
            raise ValueError("invalid schema v2 active regime directions")
        return len(ACTIVE_REGIME_DIRECTIONS)

    def latent_sqrt(self) -> np.ndarray:
        """Return a loading whose product with its transpose is the covariance.

        The v1 branch is intentionally byte-for-byte compatible in its numerical
        construction.  V2 returns a 5-by-2 loading with the symmetric square
        root of the active photo/LAI block and exact zeros in inactive rows.
        """

        eigenvalues, eigenvectors = np.linalg.eigh(self.latent_covariance)
        if self.schema_version == LEGACY_CALIBRATION_SCHEMA:
            return eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
        active_indices = [MULTIPLIER_KEYS.index(key) for key in ACTIVE_REGIME_DIRECTIONS]
        active_covariance = self.latent_covariance[np.ix_(active_indices, active_indices)]
        active_eigenvalues, active_eigenvectors = np.linalg.eigh(active_covariance)
        active_sqrt = (
            active_eigenvectors
            @ np.diag(np.sqrt(np.maximum(active_eigenvalues, 0.0)))
            @ active_eigenvectors.T
        )
        loading = np.zeros((len(MULTIPLIER_KEYS), self.latent_dim), dtype=float)
        loading[np.ix_(active_indices, np.arange(self.latent_dim))] = active_sqrt
        return loading

    def multipliers(
        self, progress: float, latent: Sequence[float] | None = None
    ) -> dict[str, float]:
        progress = float(np.clip(progress, 0.0, 1.0))
        if latent is None:
            offsets = np.zeros(len(MULTIPLIER_KEYS), dtype=float)
        else:
            z = np.asarray(latent, dtype=float).reshape(-1)
            if z.shape != (self.latent_dim,) or not np.all(np.isfinite(z)):
                raise ValueError(
                    f"latent must contain {self.latent_dim} finite values for {self.schema_version}"
                )
            offsets = self.latent_sqrt() @ z
        result = {}
        for index, key in enumerate(MULTIPLIER_KEYS):
            if key == "yield":
                result[key] = 1.0
                continue
            mean_log = float(np.interp(progress, self.knots, self.mean_log_multipliers[key]))
            result[key] = float(np.exp(np.clip(mean_log + offsets[index], -3.0, 3.0)))
        return result

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "cycle_days": float(self.cycle_days),
            "multiplier_keys": list(MULTIPLIER_KEYS),
            "knots": self.knots.tolist(),
            "mean_log_multipliers": {
                key: np.asarray(self.mean_log_multipliers[key], dtype=float).tolist()
                for key in MULTIPLIER_KEYS
            },
            "latent_covariance": self.latent_covariance.tolist(),
            "source_fingerprints": dict(self.source_fingerprints),
            "identifiability": dict(self.identifiability),
            "fit_metrics": dict(self.fit_metrics),
            "metadata": dict(self.metadata),
        }
        if self.schema_version == CALIBRATION_SCHEMA:
            payload["active_regime_directions"] = list(self.active_regime_directions)
        payload["calibration_fingerprint"] = _canonical_fingerprint(payload)
        return payload


def write_calibration(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Validate, fingerprint, and write a calibration JSON."""

    material = dict(payload)
    material["calibration_fingerprint"] = _canonical_fingerprint(material)
    prior = CalibratedBiologicalPrior.from_dict(material)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(prior.to_dict(), indent=2), encoding="utf-8")
    return output


__all__ = [
    "ACTIVE_REGIME_DIRECTIONS",
    "CALIBRATION_SCHEMA",
    "INACTIVE_REGIME_DIRECTIONS",
    "LEGACY_CALIBRATION_SCHEMA",
    "MULTIPLIER_KEYS",
    "SUPPORTED_CALIBRATION_SCHEMAS",
    "CalibratedBiologicalPrior",
    "fit_log_stage_curve",
    "piecewise_linear_design",
    "write_calibration",
]
