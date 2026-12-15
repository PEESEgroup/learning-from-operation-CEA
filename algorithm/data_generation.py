"""Generate in-context training tasks for the surrogate transformer.

Each *task* corresponds to one sampled synthetic transition regime.  For a
task we collect a chronological sequence of (regressor, response) pairs by
exciting the greenhouse with smooth random-but-plausible actions, recording

    xi  = [x_t, u_t, d_t]      (regressor input)
    eta = x_{t+1}              (response)

Training on tasks drawn from ``RegimeBank.train`` and evaluating on disjoint
``RegimeBank.eval`` samples gives a seen/unseen *parameter-draw* split.  These
samples are not measured cultivars and must not be described as such.
NOTE: this uses the *model* as a data generator; real greenhouse logs can be
plugged in through the data-integration path described in agent.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modeling.van_henten import VanHentenModel, saturation_vapour_conc
from modeling.weather import SyntheticWeather
from modeling.crop_evolution import BiologicalRegime, RegimeBank
from modeling.koidra_lettuce import (
    KOIDRA_INPUT_CHANNELS,
    KOIDRA_MEASUREMENT_PROTOCOL,
    KOIDRA_PROGRESS_ROLE,
    KOIDRA_STATE_CHANNELS,
    KoidraLettuceDataset,
)
from modeling.greenhouse_env import GreenhouseEnv
from common.params import ActuatorLimits, ClimateConstraints


POLICY_NAMES = ("exploration", "thermostat", "pid", "det_mpc", "robust_mpc")
KOIDRA_SPLIT_PROTOCOL = "team_disjoint_train_validation_test_v1"
DEFAULT_KOIDRA_VALIDATION_TEAM = "CVA"


@dataclass(frozen=True)
class TrainingDataset:
    """Synthetic training tasks plus control-aware auxiliary targets."""

    Xi: np.ndarray
    Eta: np.ndarray
    base_eta: np.ndarray
    base_A: np.ndarray
    base_crop_mult: np.ndarray
    probe_xi_plus: np.ndarray
    probe_xi_minus: np.ndarray
    probe_target_diff: np.ndarray
    probe_base_diff: np.ndarray
    progress: np.ndarray
    metadata: dict


def _random_state(rng):
    T = rng.uniform(8, 30)
    return np.array(
        [
            rng.uniform(0.003, 0.25),  # W kg/m^2
            rng.uniform(4e-4, 1.8e-3),  # CO2 kg/m^3
            T,  # T
            rng.uniform(0.3, 1.0) * saturation_vapour_conc(T, VanHentenModel().p),
        ]
    )


def sample_task(
    regime: BiologicalRegime,
    n_pairs: int,
    dt: float,
    rng,
    weather,
    return_progress: bool = False,
    transpiration: str = "van_henten",
):
    """Generate one chronological local trajectory for an ICL task.

    Context and query samples must describe the same *local* biological map.  The
    previous implementation independently randomized developmental time for each
    pair, making the query's stage unknowable from its context.
    """
    if n_pairs <= 0 or dt <= 0:
        raise ValueError("n_pairs and dt must be positive")
    model = VanHentenModel(transpiration=transpiration)
    limits = ActuatorLimits()
    constraints = ClimateConstraints()
    umax = limits.as_array_max()
    xis, etas, progress = [], [], []
    duration = max((n_pairs - 1) * dt, 0.0)
    latest_start = max(regime.cycle_days * 86400.0 - duration, 0.0)
    t = rng.uniform(0.0, latest_start) if latest_start > 0 else 0.0
    x = _random_state(rng)
    u = np.zeros(3)
    du = limits.du_max_frac * umax
    for _ in range(n_pairs):
        # Smooth random excitation is closer to an actuator trajectory than IID
        # controls while still covering the feasible box.
        target = rng.uniform(0, 1, size=3) * umax
        d = weather.at(t)
        if d[0] < constraints.radiation_day_threshold:
            target[0] = 0.0
        u = np.clip(u + np.clip(target - u, -du, du), 0.0, umax)
        x_next = model.step(x, u, d, dt=dt, crop_mult=regime.multipliers(t))
        xis.append(np.concatenate([x, u, d]))
        etas.append(x_next)
        progress.append(regime.progress(t))
        x = x_next
        t += dt
    arrays = (np.array(xis), np.array(etas))
    if return_progress:
        return (*arrays, np.array(progress))
    return arrays


class _ExplorationPolicy:
    """Rate-aware boundary-biased excitation for system identification."""

    def __init__(self, rng, limits: ActuatorLimits):
        self.rng = rng
        self.limits = limits
        self.target = np.zeros(3, dtype=float)

    def act(self, y, env):
        umax = self.limits.as_array_max()
        if self.rng.random() < 0.12:
            # Deliberately revisit off/low-actuation corners that an economic
            # MPC commonly selects but uniform random targets under-sample.
            corner = self.rng.choice([0.0, 0.03, 0.15, 0.5, 1.0], size=3)
            self.target = corner * umax
        elif self.rng.random() < 0.25:
            self.target = self.rng.beta(0.55, 2.2, size=3) * umax
        if env.disturbance()[0] < env.cons.radiation_day_threshold:
            self.target[0] = 0.0
        return self.target.copy()


def _thermostat_action(model, x, d, u_prev, limits, constraints):
    """Small dependency-free policy used to create a stage-consistent warm-up."""
    _, co2, temp, rh = model.output(x)
    day = d[0] >= constraints.radiation_day_threshold
    t_min = constraints.T_min_day if day else constraints.T_min_night
    t_max = constraints.T_max_day if day else constraints.T_max_night
    target = np.array(
        [
            limits.u_co2_max if day and co2 < constraints.CO2_max else 0.0,
            limits.u_vent_max if temp > t_max or rh > constraints.RH_max else 0.3,
            limits.u_heat_max if temp < t_min else 0.0,
        ],
        dtype=float,
    )
    umax = limits.as_array_max()
    du = limits.du_max_frac * umax
    return np.clip(np.clip(target, 0.0, umax), u_prev - du, u_prev + du)


def _stage_consistent_state(regime, start_t, dt, weather, transpiration):
    """Warm a seedling from day zero so biomass and stage cannot be shuffled."""
    model = VanHentenModel(transpiration=transpiration)
    limits = ActuatorLimits()
    constraints = ClimateConstraints()
    d0 = weather.at(0.0)
    x = np.array(
        [0.0027, d0[1], 15.0, 0.9 * saturation_vapour_conc(15.0, model.p)],
        dtype=float,
    )
    u = np.zeros(3, dtype=float)
    n_steps = int(max(start_t, 0.0) // dt)
    for k in range(n_steps):
        t = k * dt
        d = weather.at(t)
        u = _thermostat_action(model, x, d, u, limits, constraints)
        x = model.step(x, u, d, dt=dt, crop_mult=regime.multipliers(t))
    return x


def _build_training_policy(name, env, rng, mpc_horizon, robust_uncertainty):
    if name not in POLICY_NAMES:
        raise ValueError(f"unknown training policy {name!r}; expected one of {POLICY_NAMES}")
    if name == "exploration":
        return _ExplorationPolicy(rng, env.limits)
    if name in {"thermostat", "pid"}:
        from algorithm.baselines import PIDController, ThermostatController

        cls = ThermostatController if name == "thermostat" else PIDController
        return cls(env.cons, env.limits)

    from algorithm.forecasting import PerfectForecaster
    from algorithm.in_context_mpc import InContextMPC
    from algorithm.icl_surrogate import StageAwareNominalLinearizer

    uncertainty = robust_uncertainty if name == "robust_mpc" else np.zeros(4)
    nominal = StageAwareNominalLinearizer(
        model=VanHentenModel(transpiration=env.model.transpiration),
        dt=env.dt,
        calibration=env.regime.calibration,
        progress=env.regime.progress(env.t),
    )
    return InContextMPC(
        nominal,
        PerfectForecaster(noise_std=0.0),
        horizon=mpc_horizon,
        dt=env.dt,
        econ=env.econ.p,
        cons=env.cons,
        limits=env.limits,
        vhp=env.model.p,
        robust_state_uncertainty=uncertainty,
        linearization_mode="trajectory",
    )


def sample_policy_task(
    regime: BiologicalRegime,
    n_pairs: int,
    dt: float,
    rng,
    *,
    weather_seed: int,
    policy_name: str,
    transpiration: str = "van_henten",
    mpc_horizon: int = 8,
    action_dither_std: float = 0.02,
    action_probe_delta_frac: float = 0.02,
    robust_uncertainty=(1e-5, 2e-5, 0.15, 1.5e-4),
):
    """Generate one physically staged, policy-aware synthetic ICL task."""
    if n_pairs <= 0 or dt <= 0 or mpc_horizon <= 0:
        raise ValueError("n_pairs/dt/mpc_horizon must be positive")
    if action_dither_std < 0 or action_probe_delta_frac <= 0:
        raise ValueError("action dither must be non-negative and probe delta positive")
    duration = max((n_pairs - 1) * dt, 0.0)
    latest_start = max(regime.cycle_days * 86400.0 - duration, 0.0)
    start_t = rng.uniform(0.0, latest_start) if latest_start > 0 else 0.0
    weather = SyntheticWeather(dt=dt, seed=int(weather_seed))
    x0 = _stage_consistent_state(regime, start_t, dt, weather, transpiration)
    env = GreenhouseEnv(
        dt=dt,
        horizon_days=max(n_pairs * dt / 86400.0, dt / 86400.0),
        seed=int(weather_seed),
        transpiration=transpiration,
        biological_evolution=True,
        weather=weather,
    )
    y = env.reset(regime=regime, x0=x0, t0=start_t)
    policy = _build_training_policy(
        policy_name,
        env,
        rng,
        mpc_horizon,
        np.asarray(robust_uncertainty, dtype=float),
    )
    nominal_model = VanHentenModel(transpiration=transpiration)
    from algorithm.icl_surrogate import StageAwareNominalLinearizer

    nominal = StageAwareNominalLinearizer(
        nominal_model,
        dt=dt,
        calibration=regime.calibration,
        progress=regime.progress(start_t),
    )
    limits = env.limits
    umax = limits.as_array_max()
    noise = np.zeros(3, dtype=float)
    arrays = {
        "xi": [],
        "eta": [],
        "base_eta": [],
        "base_A": [],
        "base_crop_mult": [],
        "probe_plus": [],
        "probe_minus": [],
        "probe_diff": [],
        "probe_base_diff": [],
        "progress": [],
    }
    fallback_count = 0
    for _ in range(n_pairs):
        x = env.x.copy()
        d = env.disturbance().copy()
        requested = np.asarray(policy.act(y, env), dtype=float)
        noise = 0.85 * noise + rng.normal(0.0, action_dither_std, size=3) * umax
        requested = requested + noise
        if d[0] < env.cons.radiation_day_threshold:
            requested[0] = 0.0
        y, _, _, info = env.step(requested)
        u = info.u_applied.copy()
        x_next = info.x.copy()
        transition_time = env.t - dt
        stage = regime.progress(transition_time)
        crop_mult = regime.multipliers(transition_time)
        nominal.set_progress(stage)
        base_next = nominal.predict(x, u, d)
        A0, _, _, _ = nominal.linearize(x, u, d)
        plus_rows, minus_rows, target_diffs, base_diffs = [], [], [], []
        for action_idx in range(3):
            delta = action_probe_delta_frac * umax[action_idx]
            u_plus = u.copy()
            u_minus = u.copy()
            u_plus[action_idx] = min(umax[action_idx], u[action_idx] + delta)
            u_minus[action_idx] = max(0.0, u[action_idx] - delta)
            true_plus = env.model.step(x, u_plus, d, dt=dt, crop_mult=crop_mult)
            true_minus = env.model.step(x, u_minus, d, dt=dt, crop_mult=crop_mult)
            base_plus = nominal.predict(x, u_plus, d)
            base_minus = nominal.predict(x, u_minus, d)
            plus_rows.append(np.concatenate([x, u_plus, d]))
            minus_rows.append(np.concatenate([x, u_minus, d]))
            target_diffs.append(true_plus - true_minus)
            base_diffs.append(base_plus - base_minus)
        arrays["xi"].append(np.concatenate([x, u, d]))
        arrays["eta"].append(x_next)
        arrays["base_eta"].append(base_next)
        arrays["base_A"].append(A0)
        mean_mult = nominal.crop_mult or {
            "photo": 1.0,
            "lai": 1.0,
            "resp": 1.0,
            "yield": 1.0,
            "transpiration": 1.0,
        }
        arrays["base_crop_mult"].append(
            [
                mean_mult["photo"],
                mean_mult["lai"],
                mean_mult["resp"],
                mean_mult["yield"],
                mean_mult["transpiration"],
            ]
        )
        arrays["probe_plus"].append(plus_rows)
        arrays["probe_minus"].append(minus_rows)
        arrays["probe_diff"].append(target_diffs)
        arrays["probe_base_diff"].append(base_diffs)
        arrays["progress"].append(stage)
        fallback_count += int(getattr(policy, "last_fallback_used", False))
    result = {key: np.asarray(value, dtype=float) for key, value in arrays.items()}
    result["metadata"] = {
        "policy": policy_name,
        "weather_seed": int(weather_seed),
        "start_time_seconds": float(start_t),
        "fallback_count": int(fallback_count),
        "stage_consistent_initialization": "thermostat_warmup_from_seedling_v1",
        "nominal_prior_contract": nominal.contract,
    }
    return result


def _policy_schedule(n_tasks, policies, weights, rng):
    policies = tuple(policies)
    weights = np.asarray(weights, dtype=float)
    if not policies or any(name not in POLICY_NAMES for name in policies):
        raise ValueError(f"policies must be selected from {POLICY_NAMES}")
    if weights.shape != (len(policies),) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("policy weights must be non-negative and match policies")
    raw = n_tasks * weights / weights.sum()
    counts = np.floor(raw).astype(int)
    for idx in np.argsort(-(raw - counts))[: n_tasks - counts.sum()]:
        counts[idx] += 1
    labels = np.concatenate(
        [np.repeat(name, count) for name, count in zip(policies, counts)]
    ).astype(object)
    rng.shuffle(labels)
    return labels.tolist()


def make_training_dataset(
    regimes,
    *,
    n_pairs: int,
    dt: float,
    seed: int,
    policies=("exploration", "thermostat", "pid", "det_mpc", "robust_mpc"),
    policy_weights=(0.30, 0.20, 0.10, 0.20, 0.20),
    weather_seeds=(100, 101, 102, 103, 104),
    transpiration="van_henten",
    mpc_horizon=8,
    action_dither_std=0.02,
    action_probe_delta_frac=0.02,
):
    """Create the policy-aware dataset used by the hybrid ICL trainer."""
    regimes = list(regimes)
    if not regimes or n_pairs <= 0 or dt <= 0:
        raise ValueError("regimes and positive n_pairs/dt are required")
    if not weather_seeds:
        raise ValueError("at least one training weather seed is required")
    rng = np.random.default_rng(seed)
    labels = _policy_schedule(len(regimes), policies, policy_weights, rng)
    weather_assignment = np.resize(np.asarray(weather_seeds, dtype=int), len(regimes))
    rng.shuffle(weather_assignment)
    tasks = [
        sample_policy_task(
            regime,
            n_pairs,
            dt,
            rng,
            weather_seed=int(weather_seed),
            policy_name=policy,
            transpiration=transpiration,
            mpc_horizon=mpc_horizon,
            action_dither_std=action_dither_std,
            action_probe_delta_frac=action_probe_delta_frac,
        )
        for regime, policy, weather_seed in zip(regimes, labels, weather_assignment)
    ]
    nominal_contracts = [task["metadata"]["nominal_prior_contract"] for task in tasks]
    if any(contract != nominal_contracts[0] for contract in nominal_contracts[1:]):
        raise ValueError("all tasks must share one nominal-prior contract")
    def stack(key):
        return np.stack([task[key] for task in tasks])
    counts = {name: labels.count(name) for name in policies}
    metadata = {
        "policy_names": list(policies),
        "policy_weights": [float(value) for value in policy_weights],
        "policy_task_counts": counts,
        "weather_seeds": sorted({int(value) for value in weather_assignment}),
        "task_policies": labels,
        "task_weather_seeds": [int(value) for value in weather_assignment],
        "task_start_times_seconds": [task["metadata"]["start_time_seconds"] for task in tasks],
        "policy_fallback_count": int(
            sum(task["metadata"]["fallback_count"] for task in tasks)
        ),
        "stage_consistent_initialization": "thermostat_warmup_from_seedling_v1",
        "action_probe_delta_frac": float(action_probe_delta_frac),
        "action_dither_std_frac": float(action_dither_std),
        "nominal_prior_contract": nominal_contracts[0],
    }
    return TrainingDataset(
        Xi=stack("xi"),
        Eta=stack("eta"),
        base_eta=stack("base_eta"),
        base_A=stack("base_A"),
        base_crop_mult=stack("base_crop_mult"),
        probe_xi_plus=stack("probe_plus"),
        probe_xi_minus=stack("probe_minus"),
        probe_target_diff=stack("probe_diff"),
        probe_base_diff=stack("probe_base_diff"),
        progress=stack("progress"),
        metadata=metadata,
    )


def make_dataset(
    bank: RegimeBank,
    split: str,
    n_tasks: int,
    n_pairs: int,
    dt: float = 900.0,
    seed: int = 0,
    transpiration: str = "van_henten",
):
    if split not in {"train", "eval"}:
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if n_tasks <= 0 or n_pairs <= 0 or dt <= 0:
        raise ValueError("n_tasks, n_pairs, and dt must be positive")
    rng = np.random.default_rng(seed)
    weather = SyntheticWeather(dt=dt, seed=seed)
    pool = bank.train if split == "train" else bank.eval
    if n_tasks > len(pool):
        raise ValueError(
            f"requested {n_tasks} {split} tasks but the regime bank contains {len(pool)}"
        )
    Xi, Eta = [], []
    for i in range(n_tasks):
        regime = pool[i]
        xi, eta = sample_task(regime, n_pairs, dt, rng, weather, transpiration=transpiration)
        Xi.append(xi)
        Eta.append(eta)
    return np.array(Xi), np.array(Eta)  # [n_tasks, n_pairs, dim]


def make_koidra_dataset(
    *,
    root=None,
    split: str,
    n_tasks: int,
    n_pairs: int,
    dt: float = 900.0,
    seed: int = 0,
    eval_team: str = "Reference",
    validation_team: str = DEFAULT_KOIDRA_VALIDATION_TEAM,
):
    """Build climate-only ICL tasks from measured Koidra transitions.

    The split is by complete greenhouse team/control strategy: ``eval_team`` is
    used only for final testing, ``validation_team`` is used only for model
    selection, and the remaining teams provide training windows.  Validation
    and test windows are non-overlapping within their team; overlapping windows
    are allowed only as training augmentation.  Teams are compartments/control
    strategies for one lettuce cultivar, not independent cultivars.  Each
    regressor is ``[C,T,H,u_co2,u_vent,u_heat,I,C_out,T_out,H_out]`` and each
    response is the next measured ``[C,T,H]``. Destructive biomass remains
    sparse metadata and never enters either tensor.

    Returns ``(Xi, Eta, metadata)``.
    """

    if split not in {"train", "validation", "eval"}:
        raise ValueError(
            f"split must be 'train', 'validation', or 'eval', got {split!r}"
        )
    if n_tasks <= 0 or n_pairs <= 0 or dt <= 0:
        raise ValueError("n_tasks, n_pairs, and dt must be positive")
    dataset = KoidraLettuceDataset(root=root, dt=dt)
    available = dataset.teams()
    if eval_team not in available:
        raise ValueError(f"eval_team={eval_team!r} is not in Koidra teams {available}")
    if validation_team not in available:
        raise ValueError(
            f"validation_team={validation_team!r} is not in Koidra teams {available}"
        )
    if validation_team == eval_team:
        raise ValueError("Koidra validation_team and eval_team must be different")
    if split == "eval":
        teams = (eval_team,)
    elif split == "validation":
        teams = (validation_team,)
    else:
        teams = tuple(
            team for team in available if team not in {eval_team, validation_team}
        )
        if not teams:
            raise ValueError("Koidra training split has no teams after validation/test holdout")
    # Overlapping windows are useful augmentation for training, but treating
    # them as separate held-out evaluation units creates pseudo-replication.
    # Evaluation windows are therefore non-overlapping.
    stride = n_pairs if split in {"validation", "eval"} else max(1, n_pairs // 4)
    candidates = []
    team_audits = {}
    for team in teams:
        transitions = dataset.transitions(team, dt=dt)
        xi, eta = transitions.xi, transitions.eta
        if (
            transitions.measurement_protocol != KOIDRA_MEASUREMENT_PROTOCOL
            or transitions.progress_role != KOIDRA_PROGRESS_ROLE
            or xi.shape[1] != len(KOIDRA_INPUT_CHANNELS)
            or eta.shape[1] != len(KOIDRA_STATE_CHANNELS)
        ):
            raise ValueError(
                f"Koidra team {team!r} does not satisfy the climate-only "
                f"measurement contract {KOIDRA_MEASUREMENT_PROTOCOL}"
            )
        team_audits[team] = {
            "n_sparse_biomass_samples": int(len(transitions.biomass_dry_g_head)),
            "biomass_time_range_seconds": (
                [
                    float(np.min(transitions.biomass_sample_time_s)),
                    float(np.max(transitions.biomass_sample_time_s)),
                ]
                if len(transitions.biomass_sample_time_s)
                else None
            ),
        }
        for start in range(0, len(xi) - n_pairs + 1, stride):
            candidates.append(
                (
                    team,
                    start,
                    xi[start : start + n_pairs],
                    eta[start : start + n_pairs],
                    transitions.progress[start : start + n_pairs],
                )
            )
    if n_tasks > len(candidates):
        raise ValueError(
            f"requested {n_tasks} Koidra {split} tasks but only {len(candidates)} "
            f"eligible windows are available under {KOIDRA_SPLIT_PROTOCOL}; "
            f"teams={teams}, stride={stride}"
        )
    rng = np.random.default_rng(seed)
    selected = rng.permutation(len(candidates))[:n_tasks]
    chosen = [candidates[int(index)] for index in selected]
    metadata = {
        "teams": list(teams),
        "eval_team": eval_team,
        "validation_team": validation_team,
        "split_role": split,
        "split_protocol": KOIDRA_SPLIT_PROTOCOL,
        "window_stride": stride,
        "windows_overlap": stride < n_pairs,
        "task_teams": [item[0] for item in chosen],
        "task_starts": [int(item[1]) for item in chosen],
        "task_progress": [item[4].tolist() for item in chosen],
        "task_progress_role": KOIDRA_PROGRESS_ROLE,
        "task_progress_ranges": [
            [float(np.min(item[4])), float(np.max(item[4]))] for item in chosen
        ],
        "action_mapping": "koidra_proxy_v1",
        "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
        "input_channels": list(KOIDRA_INPUT_CHANNELS),
        "target_channels": list(KOIDRA_STATE_CHANNELS),
        "input_dimension": len(KOIDRA_INPUT_CHANNELS),
        "target_dimension": len(KOIDRA_STATE_CHANNELS),
        "biomass_role": "sparse_destructive_stage_audit_metadata_only",
        "biomass_interpolated": False,
        "biomass_used_in_input": False,
        "biomass_used_in_target": False,
        "transpiration_role": "not_in_climate_transition_tensor",
        "sparse_biomass_audit": team_audits,
        "data_root": str(dataset.root),
        "data_sha256": dataset.transition_fingerprint(teams),
    }
    return (
        np.stack([item[2] for item in chosen]),
        np.stack([item[3] for item in chosen]),
        metadata,
    )


def compute_scales(Xi, Eta, eps=1e-6):
    x_scale = np.maximum(Xi.reshape(-1, Xi.shape[-1]).std(0), eps)
    y_scale = np.maximum(Eta.reshape(-1, Eta.shape[-1]).std(0), eps)
    return x_scale, y_scale


def compute_normalization(Xi, Eta, eps=1e-6):
    """Return train-only centers and scales for regressors and responses."""

    flat_x = Xi.reshape(-1, Xi.shape[-1])
    flat_y = Eta.reshape(-1, Eta.shape[-1])
    return (
        flat_x.mean(0),
        np.maximum(flat_x.std(0), eps),
        flat_y.mean(0),
        np.maximum(flat_y.std(0), eps),
    )
