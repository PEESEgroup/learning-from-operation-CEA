"""Synthetic time-varying crop-coupling tasks for controlled ICL experiments.

The calibrated path combines crop-cycle progress with a latent simulation
offset to produce positive multipliers on selected Van Henten coefficients.
The mean curves are constrained unequally by real lettuce observations. Schema
v2 varies only the two data-supported effective directions (carbon gain and
canopy area); it is a data-scaled simulation stress design, not an estimated
cultivar population. A legacy hand-shaped generator remains only for backward
compatibility when no calibration artifact is supplied.

Train, validation, and evaluation regimes are disjoint draws from the same
generator.  Evaluation therefore measures within-generator generalization and
does not identify biology, cultivar effects, or out-of-distribution transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np

from modeling.biological_calibration import CalibratedBiologicalPrior

# names of the crop multipliers consumed by VanHentenModel._effective_params.
# Temperature is crop-coupled through transpiration (latent-heat cooling in
# dT), so there is no separate structural "thermal" multiplier.
MULTIPLIER_KEYS = ("photo", "lai", "resp", "yield", "transpiration")


@dataclass
class BiologicalRegime:
    """One synthetic crop-coupling task whose response drifts with progress."""

    theta_bio: np.ndarray = field(default_factory=lambda: np.zeros(5))
    # nominal cycle length used to normalise developmental progress
    cycle_days: float = 35.0
    # Legacy uncalibrated-generator sensitivities (unused with a calibration).
    photo_gain: float = 0.35
    lai_gain: float = 0.40
    resp_gain: float = 0.30
    senescence_gain: float = 0.25
    transpiration_gain: float = 0.30
    # Optional real-data-informed prior.  Leaving this unset preserves the
    # original synthetic generator exactly for backward compatibility.
    calibration: CalibratedBiologicalPrior | None = field(default=None, repr=False, compare=False)

    @staticmethod
    def sample(
        rng: np.random.Generator,
        dim: int | None = None,
        calibration: CalibratedBiologicalPrior | None = None,
    ) -> "BiologicalRegime":
        """Draw one parameter regime from the shared synthetic generator."""
        expected_dim = calibration.latent_dim if calibration is not None else 5
        resolved_dim = expected_dim if dim is None else int(dim)
        if resolved_dim <= 0:
            raise ValueError("regime dimension must be positive")
        if calibration is not None and resolved_dim != expected_dim:
            raise ValueError(
                f"{calibration.schema_version} regimes require dim={expected_dim}, "
                f"got {resolved_dim}"
            )
        theta = rng.normal(0.0, 1.0, size=resolved_dim)
        return BiologicalRegime(
            theta_bio=theta,
            cycle_days=calibration.cycle_days if calibration is not None else 35.0,
            calibration=calibration,
        )

    # --------------------------------------------------------------- #
    def progress(self, t_seconds: float) -> float:
        """Developmental progress s in [0, 1] over the growth cycle."""
        return float(np.clip(t_seconds / (self.cycle_days * 86400.0), 0.0, 1.0))

    def multipliers(self, t_seconds: float) -> Dict[str, float]:
        """Time-varying multipliers applied to Van Henten crop parameters.

        The cycle curve and ``theta_bio`` define one synthetic transition task.
        With a calibration, the curve is data-constrained but the latent task
        draw is not a measured plant or cultivar. All multipliers are positive.
        """
        s = self.progress(t_seconds)
        if self.calibration is not None:
            return self.calibration.multipliers(s, self.theta_bio)
        th = self.theta_bio
        th = th if th.size >= 5 else np.pad(th, (0, 5 - th.size))

        # Leaf-area / light interception: rises then plateaus (logistic ontogeny)
        lai_shape = 1.0 / (1.0 + np.exp(-6.0 * (s - 0.35)))
        lai = 0.5 + 1.0 * lai_shape * (1.0 + self.lai_gain * np.tanh(th[0]))

        # Photosynthetic efficiency: peaks mid-cycle, declines with senescence
        photo_shape = np.exp(-((s - 0.5) ** 2) / (2 * 0.22**2))
        photo = (0.6 + 0.6 * photo_shape) * (1.0 + self.photo_gain * np.tanh(th[1]))

        # Maintenance respiration: grows with biomass age
        resp = (0.8 + 0.6 * s) * (1.0 + self.resp_gain * np.tanh(th[2]))

        # Yield conversion: slightly reduced late (senescence)
        yld = (1.0 - self.senescence_gain * max(s - 0.7, 0.0) / 0.3) * (1.0 + 0.15 * np.tanh(th[3]))

        # Canopy transpiration: as the crop develops, leaf area and the sampled
        # crop-coupling offset alter the vapour flux -- which drives humidity
        # response (dH) and, via latent-heat cooling, the temperature response
        # (dT).  This is the crop's physical grip on the climate, beyond biomass.
        transpiration_shape = 0.7 + 0.6 * lai_shape
        transpiration = transpiration_shape * (1.0 + self.transpiration_gain * np.tanh(th[4]))

        out = {
            "photo": photo,
            "lai": lai,
            "resp": resp,
            "yield": yld,
            "transpiration": transpiration,
        }
        return {k: float(max(v, 1e-3)) for k, v in out.items()}


class RegimeBank:
    """Reproducible train/evaluation draws from one regime generator.

    The pools contain non-overlapping samples but share the same distribution.
    They must not be described as measured cultivars or OOD physiology.
    """

    def __init__(
        self,
        n_train: int = 100,
        n_eval: int = 20,
        seed: int = 0,
        dim: int | None = None,
        calibration_path: str | Path | None = None,
        calibration: CalibratedBiologicalPrior | None = None,
    ):
        if calibration_path is not None and calibration is not None:
            raise ValueError("provide calibration_path or calibration, not both")
        if calibration_path is not None:
            calibration = CalibratedBiologicalPrior.load(calibration_path)
        expected_dim = calibration.latent_dim if calibration is not None else 5
        resolved_dim = expected_dim if dim is None else int(dim)
        if resolved_dim <= 0:
            raise ValueError("regime dimension must be positive")
        if calibration is not None and resolved_dim != expected_dim:
            raise ValueError(
                f"{calibration.schema_version} regimes require dim={expected_dim}, "
                f"got {resolved_dim}"
            )
        rng = np.random.default_rng(seed)
        self.dim = resolved_dim
        self.calibration = calibration
        self.train = [
            BiologicalRegime.sample(rng, resolved_dim, calibration=calibration)
            for _ in range(n_train)
        ]
        self.eval = [
            BiologicalRegime.sample(rng, resolved_dim, calibration=calibration)
            for _ in range(n_eval)
        ]

    def get(self, split: str, idx: int) -> BiologicalRegime:
        if split not in {"train", "eval"}:
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
        if idx < 0:
            raise ValueError("regime index must be non-negative")
        pool = self.train if split == "train" else self.eval
        if idx >= len(pool):
            raise IndexError(f"{split} regime index {idx} is outside [0, {len(pool) - 1}]")
        return pool[idx]
