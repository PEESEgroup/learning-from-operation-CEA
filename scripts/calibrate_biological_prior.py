"""Calibrate a conservative lettuce biological prior from local real data.

The output is a *prior for calibrated simulation*, not proof that five crop
processes have been independently identified.  Othilie destructive harvests,
after the source paper's eight-treatment excessive-tip-burn exclusion, inform
the effective canopy-area curve.  Adjacent cohort means inform an effective
carbon-gain curve only after fixing yield conversion to one and strongly
regularising a single respiration scale.  Koidra humidity balances provide a
failed/weak consistency check against optional diagnostic curves.  Schema v2
therefore varies only the photo and LAI directions, using unclipped data-scaled
amplitudes; respiration, yield, and extra transpiration have zero regime spread.
The generator's extra transpiration multiplier remains one because biomass and
the effective canopy coefficient already supply stage dependence; actuator
signals are proxies, so Koidra is not a physiological transpiration calibration.
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # Imported as ``scripts.calibrate_biological_prior`` in tests.
    from scripts import _bootstrap  # noqa: F401

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from common.params import VanHentenParams
from modeling.biological_calibration import (
    ACTIVE_REGIME_DIRECTIONS,
    CALIBRATION_SCHEMA,
    INACTIVE_REGIME_DIRECTIONS,
    MULTIPLIER_KEYS,
    fit_log_stage_curve,
    piecewise_linear_design,
    write_calibration,
)
from modeling.koidra_lettuce import KoidraLettuceDataset
from modeling.lettuce_response import (
    OTHILIE_TIPBURN_EXCLUSION_RULE,
    LettuceResponseDataset,
    is_othilie_tipburn_excluded,
)
from modeling.van_henten import saturation_vapour_conc
from modeling.weather import ppm_to_kg_m3


SOURCE_CYCLE_DAYS = 29.0
SIMULATION_STAGE_CYCLE_DAYS = SOURCE_CYCLE_DAYS
REFERENCE_BENCHMARK_HORIZON_DAYS = 35.0
PLANT_DENSITY_M2 = 25.0
PHOTOPERIOD_HOURS = 16.0
CO2_PPM = 1200.0
# Approximate photosynthetically active radiation conversion.  Its uncertainty
# is absorbed into the fitted effective photo multiplier and documented in the
# calibration output; it must not be interpreted as a gas-exchange estimate.
PPFD_PER_WATT = 4.57
DEFAULT_KNOTS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
KOIDRA_PREDICTOR_TRAIN_TEAMS = (
    "DigitalCucumbers",
    "Koala",
    "MondayLettuce",
    "VeggieMight",
)
KOIDRA_VALIDATION_TEAM = "CVA"
KOIDRA_TEST_TEAM = "Reference"
KOIDRA_TRANSPIRATION_AUDIT_PROTOCOL = "koidra_train_only_sparse_biomass_density_humidity_balance_v2"
KOIDRA_BIOMASS_DENSITY_CONVERSION = (
    "linearly interpolate dry biomass [g/head] and plant density [head/m2] only "
    "within their joint observed time support, then multiply and divide by 1000 "
    "to obtain canopy dry mass [kg/m2]"
)


@dataclass(frozen=True)
class GrowthInterval:
    experiment: str
    start_day: float
    end_day: float
    start_total_dry_mass_g_plant: float
    end_total_dry_mass_g_plant: float
    air_temperature: float
    root_temperature: float
    ppfd: float


def _partition_othilie_prior_records(records):
    """Apply the source paper's treatment-level nominal-analysis exclusion."""

    included, excluded = [], []
    for record in records:
        (excluded if is_othilie_tipburn_excluded(record) else included).append(record)
    if not included:
        raise ValueError("Othilie tip-burn exclusion removed every treatment")
    return tuple(included), tuple(excluded)


def _othilie_filter_metrics(all_records, included, excluded):
    rule = OTHILIE_TIPBURN_EXCLUSION_RULE
    return {
        "source_treatments_total": len(all_records),
        "prior_fit_treatments_included": len(included),
        "prior_fit_treatments_excluded": len(excluded),
        "source_treatment_harvest_means_total": int(sum(len(r.inputs) for r in all_records)),
        "prior_fit_treatment_harvest_means_included": int(sum(len(r.inputs) for r in included)),
        "prior_fit_treatment_harvest_means_excluded": int(sum(len(r.inputs) for r in excluded)),
        "exclusion_rule": (
            "exclude the complete treatment when T_air >= "
            f"{rule['air_temperature_min_C']:g} C, T_root <= "
            f"{rule['root_temperature_max_C']:g} C, and PPFD >= "
            f"{rule['ppfd_min_umol_m2_s']:g} umol m-2 s-1"
        ),
        "source_reason": (
            "the source study reported more than 50% tip-burn from DAT 6 and "
            "excluded these eight combinations from its nominal analysis"
        ),
        "excluded_treatment_ids": [record.treatment_id for record in excluded],
        "claim_limit": (
            "the retained treatments still span different root-zone temperatures; "
            "because Van Henten has no root-zone-temperature state, the fit pools "
            "over those treatments and leaves their effects in model discrepancy"
        ),
    }


def _fit_lai(records, knots):
    progress, multiplier, experiment = [], [], []
    nominal = VanHentenParams().c_lai
    for record in records:
        for inputs, outputs in zip(record.inputs, record.outputs):
            total_dry_mass_g_plant = float(outputs[1])
            leaf_area_cm2_plant = float(outputs[2])
            # cm2/g multiplied by 0.1 gives m2/kg.  Density cancels because
            # both LAI and dry mass are expressed per plant here.
            effective_lai_per_dry_mass = 0.1 * leaf_area_cm2_plant / total_dry_mass_g_plant
            progress.append(float(inputs[0]) / SOURCE_CYCLE_DAYS)
            multiplier.append(effective_lai_per_dry_mass / nominal)
            experiment.append(record.experiment)
    progress = np.clip(np.asarray(progress), 0.0, 1.0)
    multiplier = np.asarray(multiplier)
    coefficients, coefficient_covariance, metrics = fit_log_stage_curve(
        progress,
        multiplier,
        knots,
        smooth_strength=8.0,
        prior_strength=0.2,
    )
    fitted = piecewise_linear_design(progress, knots) @ coefficients
    experiment_offsets = []
    labels = np.asarray(experiment)
    for name in sorted(set(experiment)):
        experiment_offsets.append(
            float(np.median(np.log(multiplier[labels == name]) - fitted[labels == name]))
        )
    metrics.update(
        {
            "measurement_unit": "treatment_by_destructive_harvest_mean",
            "n_experiments": len(set(experiment)),
            "observed_effective_lai_per_dry_mass_m2_kg_median": float(
                np.median(multiplier * nominal)
            ),
            "observed_multiplier_range": [float(multiplier.min()), float(multiplier.max())],
        }
    )
    between_experiment_sd = float(np.std(experiment_offsets, ddof=1))
    return coefficients, coefficient_covariance, metrics, between_experiment_sd


def _growth_intervals(records):
    intervals = []
    for record in records:
        order = np.argsort(record.inputs[:, 0])
        inputs = record.inputs[order]
        outputs = record.outputs[order]
        for first, second in zip(range(len(inputs) - 1), range(1, len(inputs))):
            intervals.append(
                GrowthInterval(
                    experiment=record.experiment,
                    start_day=float(inputs[first, 0]),
                    end_day=float(inputs[second, 0]),
                    start_total_dry_mass_g_plant=float(outputs[first, 1]),
                    end_total_dry_mass_g_plant=float(outputs[second, 1]),
                    air_temperature=float(inputs[first, 2]),
                    root_temperature=float(inputs[first, 3]),
                    ppfd=float(inputs[first, 4]),
                )
            )
    return intervals


def _simulate_interval(interval, photo_log_knots, lai_log_knots, resp_log, knots):
    p = VanHentenParams()
    state_w = interval.start_total_dry_mass_g_plant * PLANT_DENSITY_M2 / 1000.0
    carbon = ppm_to_kg_m3(CO2_PPM, interval.air_temperature)
    hours = max(int(round((interval.end_day - interval.start_day) * 24.0)), 1)
    dt = (interval.end_day - interval.start_day) * 86400.0 / hours
    for hour in range(hours):
        day = interval.start_day + (hour + 0.5) * dt / 86400.0
        progress = np.clip(day / SOURCE_CYCLE_DAYS, 0.0, 1.0)
        photo = float(np.exp(np.interp(progress, knots, photo_log_knots)))
        lai = float(np.exp(np.interp(progress, knots, lai_log_knots)))
        radiation = interval.ppfd / PPFD_PER_WATT if (hour % 24) < PHOTOPERIOD_HOURS else 0.0
        g_temp = max(
            -p.c_co2_1 * interval.air_temperature**2
            + p.c_co2_2 * interval.air_temperature
            - p.c_co2_3,
            0.0,
        )
        light_term = p.c_rad_photo * photo * radiation
        co2_term = g_temp * max(carbon - p.c_gamma, 0.0)
        denominator = light_term + co2_term
        canopy = 1.0 - np.exp(-p.c_lai * lai * max(state_w, 0.0))
        photosynthesis = (
            canopy * light_term * co2_term / denominator if denominator > 1e-12 else 0.0
        )
        respiration = (
            p.c_resp * np.exp(resp_log) * state_w * 2.0 ** (0.1 * interval.air_temperature - 2.5)
        )
        # Yield conversion remains the literature value (multiplier one).
        state_w = max(state_w + dt * (p.c_ab * photosynthesis - respiration), 1e-9)
    return state_w * 1000.0 / PLANT_DENSITY_M2


def _fit_photo_and_resp(
    records,
    knots,
    lai_log_knots,
    *,
    initial_log_parameters=None,
):
    """Fit effective carbon gain and the prior-dominated respiration scale.

    ``initial_log_parameters`` is an optional numerical warm start for repeated
    sensitivity refits.  Leaving it unset preserves the calibration artifact's
    historical zero-start optimization exactly.
    """

    intervals = _growth_intervals(records)
    n_knots = len(knots)

    def objective(parameters, include_priors=True):
        photo_log = parameters[:n_knots]
        resp_log = parameters[-1]
        prediction = np.array(
            [
                _simulate_interval(interval, photo_log, lai_log_knots, resp_log, knots)
                for interval in intervals
            ]
        )
        target = np.array([interval.end_total_dry_mass_g_plant for interval in intervals])
        residual = np.log(np.maximum(prediction, 1e-9)) - np.log(np.maximum(target, 1e-9))
        if not include_priors:
            return residual
        # A smooth photo curve is allowed to move substantially.  Respiration
        # receives a much stronger N(0, 0.10^2) prior in log-multiplier space.
        smooth = np.sqrt(3.0) * np.diff(photo_log, n=2)
        photo_prior = photo_log / 0.8
        resp_prior = np.array([resp_log / 0.10])
        return np.concatenate([residual, smooth, photo_prior, resp_prior])

    lower = np.concatenate([np.full(n_knots, -2.0), [-0.35]])
    upper = np.concatenate([np.full(n_knots, 2.0), [0.35]])
    if initial_log_parameters is None:
        start = np.zeros(n_knots + 1)
    else:
        start = np.asarray(initial_log_parameters, dtype=float).reshape(-1)
        if start.shape != (n_knots + 1,) or not np.all(np.isfinite(start)):
            raise ValueError(
                "initial_log_parameters must contain one finite value per photo knot "
                "plus respiration"
            )
        if np.any(start < lower) or np.any(start > upper):
            raise ValueError("initial_log_parameters must lie within fit bounds")
    fit = least_squares(
        objective,
        start,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.15,
        max_nfev=120,
    )
    data_residual = objective(fit.x, include_priors=False)
    predictions = np.array(
        [
            _simulate_interval(interval, fit.x[:n_knots], lai_log_knots, fit.x[-1], knots)
            for interval in intervals
        ]
    )
    targets = np.array([interval.end_total_dry_mass_g_plant for interval in intervals])
    information = fit.jac.T @ fit.jac
    variance = float(np.sum(data_residual**2) / max(len(data_residual) - len(fit.x), 1))
    covariance = variance * np.linalg.pinv(information)
    metrics = {
        "n_growth_intervals": len(intervals),
        "measurement_unit": "treatment_between_destructive_harvests",
        "rmse_log_dry_mass": float(np.sqrt(np.mean(data_residual**2))),
        "rmse_total_dry_mass_g_plant": float(np.sqrt(np.mean((predictions - targets) ** 2))),
        "resp_multiplier": float(np.exp(fit.x[-1])),
        "yield_multiplier": 1.0,
        "optimizer_success": bool(fit.success),
        "optimizer_message": str(fit.message),
    }
    return fit.x[:n_knots], float(fit.x[-1]), covariance, metrics


def _evaluate_lai_log_residuals(records, knots, lai_log_knots):
    nominal = VanHentenParams().c_lai
    residuals = []
    for record in records:
        for inputs, outputs in zip(record.inputs, record.outputs):
            observed = 0.1 * float(outputs[2]) / float(outputs[1]) / nominal
            progress = np.clip(float(inputs[0]) / SOURCE_CYCLE_DAYS, 0.0, 1.0)
            predicted_log = float(piecewise_linear_design([progress], knots)[0] @ lai_log_knots)
            residuals.append(predicted_log - np.log(observed))
    return np.asarray(residuals, dtype=float)


def _evaluate_growth_residuals(records, knots, lai_log_knots, photo_log_knots, resp_log):
    intervals = _growth_intervals(records)
    predictions = np.asarray(
        [
            _simulate_interval(interval, photo_log_knots, lai_log_knots, resp_log, knots)
            for interval in intervals
        ],
        dtype=float,
    )
    targets = np.asarray(
        [interval.end_total_dry_mass_g_plant for interval in intervals],
        dtype=float,
    )
    log_residuals = np.log(np.maximum(predictions, 1e-9)) - np.log(np.maximum(targets, 1e-9))
    return intervals, log_residuals, predictions - targets


def _rmse(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values**2)))


def _data_scaled_regime_covariance(growth_covariance, lai_between_experiment_sd, n_knots):
    """Build the rank-two v2 stress covariance without arbitrary clipping.

    ``photo`` uses a local sensitivity scale from the penalized growth fit and
    ``lai`` uses the dispersion of four experiment-level offsets.  These are
    data-scaled simulation amplitudes, not sampling standard deviations of a
    plant or cultivar population.  No available observation supports a regime
    spread for respiration, yield conversion, or extra transpiration.
    """

    growth_covariance = np.asarray(growth_covariance, dtype=float)
    if (
        growth_covariance.ndim != 2
        or growth_covariance.shape[0] != growth_covariance.shape[1]
        or growth_covariance.shape[0] < n_knots
        or not np.all(np.isfinite(growth_covariance))
    ):
        raise ValueError("growth covariance must be a finite square matrix")
    photo_knot_variances = np.diag(growth_covariance)[:n_knots]
    if np.any(photo_knot_variances < 0.0):
        raise ValueError("photo knot variances must be non-negative")
    photo_scale = float(np.sqrt(np.mean(photo_knot_variances)))
    lai_scale = float(lai_between_experiment_sd)
    if not np.isfinite(photo_scale) or photo_scale <= 0.0:
        raise ValueError("photo data-sensitivity scale must be positive")
    if not np.isfinite(lai_scale) or lai_scale <= 0.0:
        raise ValueError("LAI between-experiment scale must be positive")

    scales = {"photo": photo_scale, "lai": lai_scale}
    covariance = np.zeros((len(MULTIPLIER_KEYS), len(MULTIPLIER_KEYS)), dtype=float)
    for key, scale in scales.items():
        index = MULTIPLIER_KEYS.index(key)
        covariance[index, index] = scale**2
    metrics = {
        "active_regime_directions": list(ACTIVE_REGIME_DIRECTIONS),
        "inactive_regime_directions": list(INACTIVE_REGIME_DIRECTIONS),
        "effective_latent_dimension": len(ACTIVE_REGIME_DIRECTIONS),
        "photo_log_scale": photo_scale,
        "photo_scale_formula": (
            "sqrt(mean(diag(penalized_local_photo_resp_fit_covariance)[:n_knots]))"
        ),
        "lai_log_scale": lai_scale,
        "lai_scale_formula": "sample_sd(four_experiment_median_log_offsets)",
        "clipping_applied": False,
        "cross_direction_covariance": 0.0,
        "cross_direction_covariance_interpretation": (
            "set to zero as a simulation design assumption; not evidence of independence"
        ),
        "claim_limit": (
            "data-scaled synthetic stress amplitudes, not a posterior covariance, "
            "confidence interval, cultivar distribution, or plant-population variance"
        ),
    }
    return covariance, metrics


def _validate_othilie_leave_one_experiment_out(records, knots):
    """Grouped validation without treating harvest rows as independent trials."""

    experiments = sorted({record.experiment for record in records})
    folds = {}
    pooled_lai, pooled_growth_log, pooled_growth_g = [], [], []
    for held_out in experiments:
        training = tuple(record for record in records if record.experiment != held_out)
        testing = tuple(record for record in records if record.experiment == held_out)
        if not training or not testing:
            raise ValueError(f"empty Othilie LOEO fold for {held_out}")
        lai_log, *_ = _fit_lai(training, knots)
        photo_log, resp_log, *_ = _fit_photo_and_resp(training, knots, lai_log)
        lai_residual = _evaluate_lai_log_residuals(testing, knots, lai_log)
        intervals, growth_log_residual, growth_g_residual = _evaluate_growth_residuals(
            testing,
            knots,
            lai_log,
            photo_log,
            resp_log,
        )
        pooled_lai.append(lai_residual)
        pooled_growth_log.append(growth_log_residual)
        pooled_growth_g.append(growth_g_residual)
        folds[held_out] = {
            "n_test_treatments": len(testing),
            "n_test_treatment_harvest_means": int(sum(len(r.inputs) for r in testing)),
            "n_test_growth_intervals": len(intervals),
            "lai_rmse_log": _rmse(lai_residual),
            "growth_rmse_log_dry_mass": _rmse(growth_log_residual),
            "growth_rmse_total_dry_mass_g_plant": _rmse(growth_g_residual),
        }
    pooled_lai_array = np.concatenate(pooled_lai)
    pooled_growth_log_array = np.concatenate(pooled_growth_log)
    pooled_growth_g_array = np.concatenate(pooled_growth_g)
    return {
        "protocol": "leave_one_destructive_harvest_experiment_out_after_tipburn_exclusion",
        "n_folds": len(experiments),
        "grouping_unit": "source experiment/crop cycle",
        "pooled": {
            "n_treatment_harvest_means": int(pooled_lai_array.size),
            "n_growth_intervals": int(pooled_growth_log_array.size),
            "lai_rmse_log": _rmse(pooled_lai_array),
            "growth_rmse_log_dry_mass": _rmse(pooled_growth_log_array),
            "growth_rmse_total_dry_mass_g_plant": _rmse(pooled_growth_g_array),
        },
        "folds": folds,
        "claim_limit": (
            "the four folds are sequential experimental batches with factor ranges "
            "partly confounded with experiment; they are not independent greenhouses, "
            "cultivars, or population replicates"
        ),
    }


def _koidra_transpiration_audit_fingerprints(dataset, teams):
    """Fingerprint the train-only raw inputs and audit conversion contract."""

    transition_fingerprint = dataset.transition_fingerprint(tuple(teams))
    digest = hashlib.sha256()
    for value in (
        KOIDRA_TRANSPIRATION_AUDIT_PROTOCOL,
        KOIDRA_BIOMASS_DENSITY_CONVERSION,
        f"dt_s={float(dataset.dt):.17g}",
        transition_fingerprint,
    ):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for team in teams:
        path = dataset.root / team / "PlantDensity.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(path.relative_to(dataset.root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return transition_fingerprint, digest.hexdigest()


def _koidra_transpiration_audit_scope(dataset):
    """Freeze the humidity audit to the predictor's four training teams."""

    available = tuple(dataset.teams())
    missing = [team for team in KOIDRA_PREDICTOR_TRAIN_TEAMS if team not in available]
    if missing:
        raise ValueError(
            f"Koidra transpiration audit is missing predictor training teams: {missing}"
        )
    used = tuple(KOIDRA_PREDICTOR_TRAIN_TEAMS)
    excluded = tuple(team for team in available if team not in used)
    if KOIDRA_VALIDATION_TEAM in used or KOIDRA_TEST_TEAM in used:
        raise RuntimeError("validation/test team leaked into the transpiration audit")
    transition_fingerprint, audit_fingerprint = _koidra_transpiration_audit_fingerprints(
        dataset, used
    )
    return {
        "protocol": KOIDRA_TRANSPIRATION_AUDIT_PROTOCOL,
        "used_teams": list(used),
        "excluded_teams": list(excluded),
        "validation_team": KOIDRA_VALIDATION_TEAM,
        "test_team": KOIDRA_TEST_TEAM,
        "train_only_transition_fingerprint_sha256": transition_fingerprint,
        "train_only_audit_fingerprint_sha256": audit_fingerprint,
        "state_contract": "strict measured climate state [C,T,H]",
        "biomass_source": "KoidraTransitions.biomass_dry_g_head sparse metadata",
        "density_source": "team PlantDensity.csv",
        "biomass_density_conversion": KOIDRA_BIOMASS_DENSITY_CONVERSION,
        "dt_s": float(dataset.dt),
    }


def _koidra_canopy_dry_mass_kg_m2(dataset, team, transition):
    """Reconstruct an audit-only canopy covariate without changing predictor state."""

    density = dataset.load_numeric_csv(Path(team) / "PlantDensity.csv")
    if "Plant Density" not in density.columns:
        raise ValueError(f"Koidra {team} PlantDensity.csv lacks 'Plant Density'")
    climate_start = dataset.climate(team).start
    density_time_s = (density.start - climate_start).total_seconds() + np.asarray(
        density.time_s, dtype=float
    )
    density_head_m2 = np.asarray(
        density.values[:, density.columns.index("Plant Density")], dtype=float
    )
    biomass_time_s = np.asarray(transition.biomass_sample_time_s, dtype=float)
    biomass_g_head = np.asarray(transition.biomass_dry_g_head, dtype=float)
    if biomass_time_s.size < 2 or density_time_s.size < 2:
        raise ValueError(f"Koidra {team} has insufficient biomass/density audit metadata")
    if not (
        np.all(np.isfinite(biomass_time_s))
        and np.all(np.isfinite(biomass_g_head))
        and np.all(np.isfinite(density_time_s))
        and np.all(np.isfinite(density_head_m2))
    ):
        raise ValueError(f"Koidra {team} biomass/density audit metadata are non-finite")
    if np.any(biomass_g_head <= 0) or np.any(density_head_m2 <= 0):
        raise ValueError(f"Koidra {team} biomass and plant density must be positive")

    query_s = np.asarray(transition.time_s[:-1], dtype=float)
    support_start = max(float(biomass_time_s.min()), float(density_time_s.min()))
    support_end = min(float(biomass_time_s.max()), float(density_time_s.max()))
    within_support = (query_s >= support_start) & (query_s <= support_end)
    if not np.any(within_support):
        raise ValueError(f"Koidra {team} has no joint biomass/density audit support")
    biomass_g_head_at_query = np.interp(query_s, biomass_time_s, biomass_g_head)
    density_head_m2_at_query = np.interp(query_s, density_time_s, density_head_m2)
    canopy_dry_mass_kg_m2 = biomass_g_head_at_query * density_head_m2_at_query / 1000.0
    return canopy_dry_mass_kg_m2, within_support


def _koidra_team_days(dataset, knots, lai_log_knots, *, teams):
    p = VanHentenParams()
    rows = []
    for team in teams:
        transition = dataset.transitions(team)
        state = transition.states[:-1]
        next_state = transition.states[1:]
        if state.ndim != 2 or state.shape[1] != 3:
            raise ValueError(
                "Koidra transpiration audit requires strict three-state [C,T,H] transitions"
            )
        action = transition.actions[:-1]
        disturbance = transition.disturbances[:-1]
        progress = transition.progress[:-1]
        canopy_dry_mass, within_covariate_support = _koidra_canopy_dry_mass_kg_m2(
            dataset, team, transition
        )
        lai = np.exp(piecewise_linear_design(progress, knots) @ lai_log_knots)
        canopy = 1.0 - np.exp(-p.c_lai * lai * canopy_dry_mass)
        saturation = np.array(
            [
                saturation_vapour_conc(value, p, calibrated_for_transpiration=True)
                for value in state[:, 1]
            ]
        )
        basis = p.c_trans_mass * canopy * np.maximum(saturation - state[:, 2], 0.0)
        vent = action[:, 1] * 1e-3 + p.c_leak
        observed = p.c_cap_h * (next_state[:, 2] - state[:, 2]) / dataset.dt + vent * (
            state[:, 2] - disturbance[:, 3]
        )
        day_index = np.floor((transition.time_s[:-1] - transition.time_s[0]) / 86400.0).astype(int)
        for day in np.unique(day_index):
            mask = (day_index == day) & within_covariate_support
            if mask.sum() < 48:
                continue
            rows.append(
                (
                    team,
                    float(np.mean(progress[mask])),
                    float(np.mean(basis[mask])),
                    float(np.mean(observed[mask])),
                )
            )
    if not rows:
        raise ValueError("Koidra data produced no complete compartment-day humidity balances")
    return rows


def _fit_transpiration(dataset, knots, lai_log_knots, *, audit_scope=None):
    audit_scope = audit_scope or _koidra_transpiration_audit_scope(dataset)
    used_teams = tuple(audit_scope["used_teams"])
    rows = _koidra_team_days(
        dataset,
        knots,
        lai_log_knots,
        teams=used_teams,
    )
    teams = sorted({row[0] for row in rows})
    team_index = {team: index for index, team in enumerate(teams)}
    progress = np.array([row[1] for row in rows])
    basis = np.array([row[2] for row in rows])
    observed = np.array([row[3] for row in rows])
    design = piecewise_linear_design(progress, knots)
    scale = max(float(np.median(np.abs(observed - np.median(observed)))), 1e-8)
    lai_shape = 1.0 / (1.0 + np.exp(-6.0 * (knots - 0.35)))
    prior_curve = np.log(0.7 + 0.6 * lai_shape)
    constant_curve = np.zeros_like(knots)
    n_knots = len(knots)
    # Days within a compartment are serially dependent and must not outvote the
    # compartment-level trajectories.  They share one cultivar, site, season,
    # and weather, so this is a clustering device rather than independent
    # independent biological replicates.
    data_weight = float(np.sqrt(len(teams) / len(rows)))

    def objective(parameters, include_priors=True):
        curve_log = parameters[:n_knots]
        team_log = parameters[n_knots:]
        stage_multiplier = np.exp(design @ curve_log)
        team_multiplier = np.exp(np.array([team_log[team_index[row[0]]] for row in rows]))
        residual = (basis * stage_multiplier * team_multiplier - observed) / scale
        if not include_priors:
            return residual
        # Proxy ventilation/heating make absolute transpiration weakly
        # identifiable.  Keep both the stage curve and team effects close to a
        # pre-specified canopy-development-shaped prior and let data make only
        # conservative moves.
        curve_prior = (curve_log - prior_curve) / 0.15
        team_prior = team_log / 0.15
        smooth = np.sqrt(8.0) * np.diff(curve_log, n=2)
        return np.concatenate([data_weight * residual, curve_prior, team_prior, smooth])

    start = np.concatenate([prior_curve, np.zeros(len(teams))])
    lower = np.concatenate([np.full(n_knots, np.log(0.4)), np.full(len(teams), -0.25)])
    upper = np.concatenate([np.full(n_knots, np.log(2.5)), np.full(len(teams), 0.25)])
    fit = least_squares(
        objective,
        start,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=150,
    )
    residual = objective(fit.x, include_priors=False)

    # A fair fixed-curve baseline re-estimates only the nuisance compartment
    # offsets under the same bounds and prior.  This reveals whether Koidra adds
    # information about the *stage curve*, rather than merely separating control
    # strategies whose actuator channels are proxies.
    def prior_team_objective(team_log, include_priors=True):
        stage_multiplier = np.exp(design @ prior_curve)
        team_multiplier = np.exp(np.array([team_log[team_index[row[0]]] for row in rows]))
        raw_residual = (basis * stage_multiplier * team_multiplier - observed) / scale
        if not include_priors:
            return raw_residual
        return np.concatenate([data_weight * raw_residual, team_log / 0.15])

    prior_team_fit = least_squares(
        prior_team_objective,
        np.zeros(len(teams)),
        bounds=(np.full(len(teams), -0.25), np.full(len(teams), 0.25)),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=150,
    )

    def normalized_rmse(prediction):
        return float(np.sqrt(np.mean(((prediction - observed) / scale) ** 2)))

    prior_curve_multiplier = np.exp(design @ prior_curve)
    constant_curve_multiplier = np.exp(design @ constant_curve)
    updated_curve_multiplier = np.exp(design @ fit.x[:n_knots])
    updated_team_multiplier = np.exp(
        np.array([fit.x[n_knots + team_index[row[0]]] for row in rows])
    )
    prior_team_multiplier = np.exp(np.array([prior_team_fit.x[team_index[row[0]]] for row in rows]))
    prior_curve_only_nrmse = normalized_rmse(basis * prior_curve_multiplier)
    constant_curve_only_nrmse = normalized_rmse(basis * constant_curve_multiplier)
    updated_curve_only_nrmse = normalized_rmse(basis * updated_curve_multiplier)
    prior_with_team_nrmse = normalized_rmse(basis * prior_curve_multiplier * prior_team_multiplier)

    def constant_team_objective(team_log, include_priors=True):
        team_multiplier = np.exp(np.array([team_log[team_index[row[0]]] for row in rows]))
        raw_residual = (basis * constant_curve_multiplier * team_multiplier - observed) / scale
        if not include_priors:
            return raw_residual
        return np.concatenate([data_weight * raw_residual, team_log / 0.15])

    constant_team_fit = least_squares(
        constant_team_objective,
        np.zeros(len(teams)),
        bounds=(np.full(len(teams), -0.25), np.full(len(teams), 0.25)),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=150,
    )
    constant_with_team_nrmse = float(
        np.sqrt(np.mean(constant_team_objective(constant_team_fit.x, False) ** 2))
    )
    updated_with_team_nrmse = normalized_rmse(
        basis * updated_curve_multiplier * updated_team_multiplier
    )
    curve_relative_improvement = (
        prior_curve_only_nrmse - updated_curve_only_nrmse
    ) / prior_curve_only_nrmse
    joint_relative_improvement = (
        prior_with_team_nrmse - updated_with_team_nrmse
    ) / prior_with_team_nrmse
    information = fit.jac.T @ fit.jac
    variance = float(np.sum(residual**2) / max(len(residual) - len(fit.x), 1))
    covariance = variance * np.linalg.pinv(information)
    team_log = fit.x[n_knots:]
    metrics = {
        "n_team_day_balances": len(rows),
        "n_teams": len(teams),
        "effective_independent_units": len(teams),
        "independent_unit_interpretation": (
            f"{len(teams)} clustered training-compartment trajectories in one "
            "shared season and cultivar; not biological or cultivar replicates"
        ),
        "data_scope": dict(audit_scope),
        "serial_dependence_data_weight": data_weight,
        "measurement_unit": "compartment_day_mean_humidity_flux_balance_kg_m-2_s-1",
        "normalization_scale_mad_kg_m2_s": scale,
        "normalized_rmse": float(np.sqrt(np.mean(residual**2))),
        "consistency_audit": {
            "generator_mean_curve": "constant_one",
            "constant_one_curve_only_normalized_rmse": constant_curve_only_nrmse,
            "constant_one_with_refit_team_effects_normalized_rmse": constant_with_team_nrmse,
            "prior_curve_only_normalized_rmse": prior_curve_only_nrmse,
            "diagnostic_regularized_curve_only_normalized_rmse": updated_curve_only_nrmse,
            "diagnostic_curve_only_relative_nrmse_improvement_over_shaped_prior": curve_relative_improvement,
            "prior_curve_with_refit_team_effects_normalized_rmse": prior_with_team_nrmse,
            "diagnostic_regularized_curve_with_joint_team_effects_normalized_rmse": updated_with_team_nrmse,
            "diagnostic_joint_relative_nrmse_improvement_over_shaped_prior": joint_relative_improvement,
            "diagnostic_max_abs_log_knot_update": float(
                np.max(np.abs(fit.x[:n_knots] - prior_curve))
            ),
            "diagnostic_max_abs_multiplier_change_fraction": float(
                np.max(np.abs(np.exp(fit.x[:n_knots] - prior_curve) - 1.0))
            ),
            "evidence_grade": "failed_or_weak_consistency_audit_not_transpiration_identification",
            "decision": (
                "keep generator transpiration mean at one because the high residual, "
                "proxy actions, shared season, and calendar confounding do not justify "
                "an additional stage curve beyond biomass and canopy area"
            ),
        },
        "team_scale_multipliers": {
            team: float(np.exp(team_log[index])) for team, index in team_index.items()
        },
        "optimizer_success": bool(fit.success),
        "optimizer_message": str(fit.message),
        "team_effects_at_bound": [
            team
            for team, index in team_index.items()
            if np.isclose(abs(team_log[index]), 0.25, atol=1e-4)
        ],
        "prior_baseline_team_effects_at_bound": [
            team
            for team, index in team_index.items()
            if np.isclose(abs(prior_team_fit.x[index]), 0.25, atol=1e-4)
        ],
        "biomass_role": "interpolated dry mass is a slow canopy covariate, never a 15-minute target",
        "claim_limit": (
            "the balance uses proxy ventilation and an Othilie-derived canopy-area curve; "
            "it is a weak prior consistency/update diagnostic, not a physiological "
            "transpiration calibration"
        ),
    }
    return constant_curve, covariance, metrics


def calibrate(*, lettuce_path=None, koidra_root=None, output):
    lettuce = LettuceResponseDataset(lettuce_path)
    all_records = lettuce.treatments()
    records, tipburn_excluded = _partition_othilie_prior_records(all_records)
    filter_metrics = _othilie_filter_metrics(all_records, records, tipburn_excluded)
    knots = DEFAULT_KNOTS.copy()
    lai_log, lai_cov, lai_metrics, lai_between_sd = _fit_lai(records, knots)
    photo_log, resp_log, growth_cov, growth_metrics = _fit_photo_and_resp(records, knots, lai_log)
    othilie_validation = _validate_othilie_leave_one_experiment_out(records, knots)
    koidra = KoidraLettuceDataset(root=koidra_root)
    koidra_audit_scope = _koidra_transpiration_audit_scope(koidra)
    trans_log, trans_cov, trans_metrics = _fit_transpiration(
        koidra,
        knots,
        lai_log,
        audit_scope=koidra_audit_scope,
    )

    # V2 uses only the two Othilie-supported effective directions. The numerical
    # scales come directly from the existing penalized-fit sensitivity and four
    # experiment offsets, with no arbitrary clipping. They remain simulation
    # stress amplitudes because the experiments are confounded batches of one
    # cultivar, not independent plant- or cultivar-population samples.
    latent_covariance, regime_variation_metrics = _data_scaled_regime_covariance(
        growth_cov,
        lai_between_sd,
        len(knots),
    )
    payload = {
        "schema_version": CALIBRATION_SCHEMA,
        "active_regime_directions": list(ACTIVE_REGIME_DIRECTIONS),
        "cycle_days": SIMULATION_STAGE_CYCLE_DAYS,
        "multiplier_keys": list(MULTIPLIER_KEYS),
        "knots": knots.tolist(),
        "mean_log_multipliers": {
            "photo": photo_log.tolist(),
            "lai": lai_log.tolist(),
            "resp": np.full(len(knots), resp_log).tolist(),
            "yield": np.zeros(len(knots)).tolist(),
            "transpiration": trans_log.tolist(),
        },
        "latent_covariance": latent_covariance.tolist(),
        "source_fingerprints": {
            "othilie_workbook_sha256": lettuce.fingerprint(),
            "koidra_transpiration_audit_train_only_sha256": koidra_audit_scope[
                "train_only_audit_fingerprint_sha256"
            ],
        },
        "identifiability": {
            "photo": {
                "status": "effective_carbon_gain_with_yield_fixed",
                "evidence": "Othilie adjacent treatment-level destructive-harvest means across retained PPFD and temperature treatments",
                "limit": "not a leaf gas-exchange measurement; Van Henten has no root-zone-temperature state, so retained root-temperature effects and radiation conversion remain model discrepancy",
            },
            "lai": {
                "status": "direct_observation_based_effective_canopy_coefficient",
                "evidence": "Othilie measured leaf area divided by total dry mass",
                "limit": "effective canopy-area coefficient averaged over retained treatments, not an independently measured extinction coefficient or root-temperature response",
            },
            "resp": {
                "status": "strong_prior_global_scale",
                "evidence": "net dry-mass trajectories with a log-scale prior SD of 0.10",
                "limit": "photosynthesis and respiration are confounded without dark-period gas exchange",
            },
            "yield": {
                "status": "fixed",
                "value": 1.0,
                "limit": "conversion yield cannot be separated from photosynthetic efficiency",
            },
            "transpiration": {
                "status": "fixed_nominal_with_failed_or_weak_koidra_consistency_audit",
                "value": 1.0,
                "evidence": "Koidra compartment-day humidity balances audited constant-one and shaped diagnostic curves",
                "limit": "high normalized error, proxy actions, one shared cultivar/season, and calendar confounding do not support an additional transpiration stage curve",
            },
        },
        "fit_metrics": {
            "othilie_treatment_filter": filter_metrics,
            "lai": lai_metrics,
            "growth": growth_metrics,
            "othilie_leave_one_experiment_out": othilie_validation,
            "transpiration": trans_metrics,
            "regime_variation": regime_variation_metrics,
            "coefficient_covariance": {
                "lai_log_knots": lai_cov.tolist(),
                "photo_log_knots_and_resp": growth_cov.tolist(),
                "transpiration_log_knots_and_team_effects": trans_cov.tolist(),
            },
        },
        "metadata": {
            "crop_scope": "lettuce calibrated-simulation prior",
            "othilie_cultivar": "Lactuca sativa cv. Batavia Othilie",
            "koidra_cultivar": "Lugano lettuce",
            "othilie_source_cycle_days": SOURCE_CYCLE_DAYS,
            "simulation_stage_cycle_days": SIMULATION_STAGE_CYCLE_DAYS,
            "reference_benchmark_horizon_days": REFERENCE_BENCHMARK_HORIZON_DAYS,
            "othilie_plant_density_m2": PLANT_DENSITY_M2,
            "othilie_photoperiod_hours": PHOTOPERIOD_HOURS,
            "othilie_co2_ppm": CO2_PPM,
            "ppfd_per_watt_assumption": PPFD_PER_WATT,
            "source_doi": "10.3389/fpls.2020.592171",
            "claim_limit": (
                "calibrates mean curves and a two-direction data-scaled simulation "
                "stress design; does not identify cultivar or plant-population variation"
            ),
            "root_zone_temperature_limit": (
                "Van Henten has no root-zone-temperature state; retained Othilie "
                "root-temperature treatments are pooled when fitting the effective "
                "mean curves, and their effects remain in residual model discrepancy"
            ),
            "koidra_transpiration_audit_scope": koidra_audit_scope,
            "cycle_mapping_limit": (
                "relative stage is s=clip(t/29 days, 0, 1), preserving the Othilie "
                "source clock without a silent 29-to-35-day stretch; in the 35-day "
                "benchmark, days 29-35 hold endpoint multipliers and are not fitted "
                "senescence or continued development"
            ),
            "latent_spread_interpretation": (
                "rank-two data-scaled stress covariance for controlled simulation; "
                "not a posterior, confidence interval, cultivar-population, or "
                "plant-population covariance"
            ),
            "regime_variation_contract": {
                "physical_multiplier_order": list(MULTIPLIER_KEYS),
                "active_regime_directions": list(ACTIVE_REGIME_DIRECTIONS),
                "inactive_regime_directions": list(INACTIVE_REGIME_DIRECTIONS),
                "effective_latent_dimension": len(ACTIVE_REGIME_DIRECTIONS),
                "covariance_storage_shape": [
                    len(MULTIPLIER_KEYS),
                    len(MULTIPLIER_KEYS),
                ],
                "inactive_covariance_rows_and_columns": "exactly_zero",
                "active_loading": "symmetric_square_root_of_photo_lai_block",
            },
            "latent_spread_provenance": {
                "photo": (
                    "unclipped square root of the mean photo-knot diagonal from the "
                    "penalized local fit covariance; correlated destructive-harvest "
                    "intervals prevent a population-variance interpretation"
                ),
                "lai": (
                    "unclipped sample dispersion of four experiment median log "
                    "offsets; experiment and treatment ranges are confounded"
                ),
                "resp": ("zero regime spread; one global scale is strongly prior constrained"),
                "yield": "zero regime spread; the multiplier is fixed to one",
                "transpiration": (
                    "zero regime spread; the Koidra balance is a failed/weak audit and "
                    "its compartment effects are not plant variability"
                ),
            },
        },
    }
    path = write_calibration(payload, output)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lettuce-data", default=None)
    parser.add_argument("--koidra-root", default=None)
    parser.add_argument(
        "--out",
        default="results/calibration/lettuce_biology_v3/calibration.json",
    )
    args = parser.parse_args()
    path = calibrate(
        lettuce_path=args.lettuce_data,
        koidra_root=args.koidra_root,
        output=Path(args.out),
    )
    print(f"saved calibrated biological prior -> {path}")


if __name__ == "__main__":
    main()
