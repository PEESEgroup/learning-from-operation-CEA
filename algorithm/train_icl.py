"""Train the in-context transformer surrogate across biological regimes.

Objective: for every prefix length the model must predict the response of the
query from the in-context pairs of the *same* regime (standard in-context
regression training).  We optimise the mean prediction error over positions/tasks.
Training tasks can come from synthetic biological regimes or measured Koidra
greenhouse transitions, selected by ``transformer.data_source``.

Usage:
    python -m algorithm.train_icl --steps 2000 --out results/icl
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from algorithm.incontext_transformer import InContextTransformer, ICTConfig
from algorithm.causal_history_predictor import CausalHistoryPredictor
from algorithm.data_generation import (
    DEFAULT_KOIDRA_VALIDATION_TEAM,
    KOIDRA_SPLIT_PROTOCOL,
    TrainingDataset,
    compute_normalization,
    make_koidra_dataset,
    make_training_dataset,
)
from modeling.crop_evolution import RegimeBank
from modeling.koidra_lettuce import (
    KOIDRA_MEASUREMENT_PROTOCOL,
    KOIDRA_PROGRESS_ROLE,
    KoidraLettuceDataset,
)
from modeling.koidra_nominal import KoidraPositiveClimateNominal
from common.params import StanghelliniParams, VanHentenParams
from common.seeding import seed_everything


_DATASET_ARRAY_FIELDS = (
    "Xi",
    "Eta",
    "base_eta",
    "base_A",
    "base_crop_mult",
    "probe_xi_plus",
    "probe_xi_minus",
    "probe_target_diff",
    "probe_base_diff",
    "progress",
)


def _write_dataset_cache(path, training, validation, contract):
    """Persist deterministic policy trajectories once for all optimiser seeds."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"contract_json": np.asarray(json.dumps(contract, sort_keys=True))}
    for prefix, dataset in (("train", training), ("validation", validation)):
        for name in _DATASET_ARRAY_FIELDS:
            payload[f"{prefix}_{name}"] = getattr(dataset, name)
        payload[f"{prefix}_metadata_json"] = np.asarray(
            json.dumps(dataset.metadata, sort_keys=True)
        )
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def _read_dataset_cache(path, expected_contract):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        contract = json.loads(str(archive["contract_json"].item()))
        if contract != expected_contract:
            raise ValueError(
                "training dataset cache contract differs from the requested run; "
                f"remove or change {path}"
            )

        def restore(prefix):
            values = {
                name: np.asarray(archive[f"{prefix}_{name}"])
                for name in _DATASET_ARRAY_FIELDS
            }
            values["metadata"] = json.loads(
                str(archive[f"{prefix}_metadata_json"].item())
            )
            return TrainingDataset(**values)

        return restore("train"), restore("validation")


def _batch(Xi, Eta, x_center, x_scale, y_center, y_scale, n_ctx, batch, rng, device):
    if n_ctx >= Xi.shape[1]:
        raise ValueError(f"n_ctx={n_ctx} requires at least {n_ctx + 1} pairs per task")
    T = Xi.shape[0]
    tasks = rng.integers(0, T, size=batch)
    # One context length per batch keeps tensors rectangular while repeated
    # batches cover the complete deployment protocol N=0..n_ctx.
    n_used = int(rng.integers(0, n_ctx + 1))
    xs, ys, xq, yq = [], [], [], []
    for t in tasks:
        q = int(rng.integers(n_used, Xi.shape[1]))
        ctx = slice(q - n_used, q)
        xs.append((Xi[t, ctx] - x_center) / x_scale)
        ys.append((Eta[t, ctx] - y_center) / y_scale)
        xq.append((Xi[t, q] - x_center) / x_scale)
        yq.append((Eta[t, q] - y_center) / y_scale)

    def to(a):
        return torch.tensor(np.array(a), dtype=torch.float32, device=device)

    return to(xs), to(ys), to(xq), to(yq)


def _sequence_batch(
    dataset: TrainingDataset,
    targets: np.ndarray,
    x_center,
    x_scale,
    y_center,
    y_scale,
    *,
    n_ctx,
    rollout_steps,
    batch,
    rng,
    device,
):
    """Sample chronological context plus a contiguous future rollout window."""
    n_tasks, n_pairs = dataset.Xi.shape[:2]
    max_query = n_pairs - rollout_steps
    if rollout_steps <= 0 or max_query < n_ctx:
        raise ValueError(
            "rollout_steps must be positive and leave room for the maximum context"
        )
    tasks = rng.integers(0, n_tasks, size=batch)
    n_used = int(rng.integers(0, n_ctx + 1))
    queries = rng.integers(n_used, max_query + 1, size=batch)

    def tensor(value):
        return torch.tensor(np.asarray(value), dtype=torch.float32, device=device)

    ctx_x, ctx_y, query_x, query_y = [], [], [], []
    future_x, future_u, future_d, future_eta = [], [], [], []
    rollout_initial_state, rollout_base_crop_mult = [], []
    probe_plus, probe_minus, probe_diff, probe_base_diff = [], [], [], []
    state_dim = dataset.Eta.shape[-1]
    action_start = state_dim
    disturbance_start = action_start + 3
    for task, query in zip(tasks, queries):
        context = slice(query - n_used, query)
        future = slice(query, query + rollout_steps)
        ctx_x.append((dataset.Xi[task, context] - x_center) / x_scale)
        ctx_y.append((targets[task, context] - y_center) / y_scale)
        query_x.append((dataset.Xi[task, query] - x_center) / x_scale)
        query_y.append((targets[task, query] - y_center) / y_scale)
        future_x.append(dataset.Xi[task, future, :state_dim])
        future_u.append(dataset.Xi[task, future, action_start:disturbance_start])
        future_d.append(dataset.Xi[task, future, disturbance_start:])
        future_eta.append(dataset.Eta[task, future])
        # Only the state observed at the forecast origin may initialize a free
        # rollout.  Later logged states are retained for diagnostics but are
        # never used as nominal-model anchors.
        rollout_initial_state.append(dataset.Xi[task, query, :state_dim])
        # Deployment sample-holds the current calibrated-mean stage throughout
        # one MPC horizon; training uses the identical contract.
        rollout_base_crop_mult.append(dataset.base_crop_mult[task, query])
        probe_plus.append(dataset.probe_xi_plus[task, query])
        probe_minus.append(dataset.probe_xi_minus[task, query])
        probe_diff.append(dataset.probe_target_diff[task, query])
        probe_base_diff.append(dataset.probe_base_diff[task, query])
    return {
        "ctx_x": tensor(ctx_x),
        "ctx_y": tensor(ctx_y),
        "query_x": tensor(query_x),
        "query_y": tensor(query_y),
        "future_x": tensor(future_x),
        "future_u": tensor(future_u),
        "future_d": tensor(future_d),
        "future_eta": tensor(future_eta),
        "rollout_initial_state": tensor(rollout_initial_state),
        "rollout_base_crop_mult": tensor(rollout_base_crop_mult),
        "probe_plus": tensor(probe_plus),
        "probe_minus": tensor(probe_minus),
        "probe_diff": tensor(probe_diff),
        "probe_base_diff": tensor(probe_base_diff),
    }


def _torch_van_henten_step(
    x: torch.Tensor,
    u: torch.Tensor,
    d: torch.Tensor,
    crop_mult: torch.Tensor,
    *,
    dt: float,
    transpiration: str,
    lower=None,
) -> torch.Tensor:
    """Differentiable batched RK4 nominal transition used by free rollouts.

    This mirrors :class:`modeling.van_henten.VanHentenModel`.  Crucially, its
    input state is the previous *prediction*, never a future logged state.
    ``crop_mult`` is the latent-zero calibrated mean at the rollout origin and
    is sample-held for the complete prediction horizon.
    """

    if transpiration not in {"van_henten", "stanghellini"}:
        raise ValueError(f"unsupported nominal transpiration: {transpiration!r}")
    p = VanHentenParams()
    sp = StanghelliniParams()
    latent_heat = 2.45e6

    def derivatives(state: torch.Tensor) -> torch.Tensor:
        W, C, T, H = state.unbind(dim=-1)
        u_co2, u_vent, u_heat = u.unbind(dim=-1)
        radiation, C_out, T_out, H_out = d.unbind(dim=-1)
        photo, lai_mult, resp_mult, yield_mult, transp_mult = crop_mult.unbind(
            dim=-1
        )

        c_lai = p.c_lai * lai_mult
        g_temp = torch.clamp(
            -p.c_co2_1 * T**2 + p.c_co2_2 * T - p.c_co2_3,
            min=0.0,
        )
        light_term = p.c_rad_photo * photo * radiation
        co2_term = g_temp * torch.clamp(C - p.c_gamma, min=0.0)
        denom = light_term + co2_term
        canopy = 1.0 - torch.exp(-c_lai * W)
        phi = torch.where(
            denom > 1e-12,
            canopy * light_term * co2_term / torch.clamp(denom, min=1e-12),
            torch.zeros_like(denom),
        )
        respiration = p.c_resp * resp_mult * W * 2.0 ** (0.1 * T - 2.5)

        if transpiration == "stanghellini":
            lai = torch.clamp(c_lai * W, min=1e-6)
            net_radiation = 0.86 * (1.0 - torch.exp(-0.7 * lai)) * radiation
            epsilon = 0.7584 * torch.exp(0.0518 * T)
            stomatal_resistance = (
                82.0
                + 570.0
                * torch.exp(-sp.gamma_crop * net_radiation / torch.clamp(lai, min=1e-3))
            ) * (1.0 + 0.023 * (T - 20.0) ** 2)
            conductance = 2.0 * lai / ((1.0 + epsilon) * sp.r_b + stomatal_resistance)
            humidity_sat = 5.5638 * torch.exp(0.0572 * T) / 1000.0
            humidity_crop = humidity_sat + epsilon * (
                sp.r_b / (2.0 * torch.clamp(lai, min=1e-3))
            ) * (net_radiation / sp.latent_heat)
            evap = conductance * torch.clamp(humidity_crop - H, min=0.0)
        else:
            physical_sat = (
                p.c_v1
                * p.c_h2o
                / (p.c_v2 * (T + p.c_v3))
                * torch.exp(p.c_v4 * T / (T + p.c_v5))
            )
            calibrated_sat = p.c_v0 * physical_sat
            evap = (
                p.c_trans_mass
                * transp_mult
                * canopy
                * torch.clamp(calibrated_sat - H, min=0.0)
            )

        vent = u_vent * 1e-3 + p.c_leak
        dW = p.c_ab * yield_mult * phi - respiration
        dC = (1.0 / p.c_cap_co2) * (
            -phi
            + p.c_resp_co2 * resp_mult * W * 2.0 ** (0.1 * T - 2.5)
            + u_co2 * 1e-6
            - vent * (C - C_out)
        )
        dT = (1.0 / p.c_cap_q) * (
            u_heat
            - (p.c_vent_q * u_vent * 1e-3 + p.c_trans_q) * (T - T_out)
            + p.c_rad_q * radiation
            - latent_heat * evap
        )
        dH = (1.0 / p.c_cap_h) * (evap - vent * (H - H_out))
        return torch.stack([dW, dC, dT, dH], dim=-1)

    k1 = derivatives(x)
    k2 = derivatives(x + 0.5 * dt * k1)
    k3 = derivatives(x + 0.5 * dt * k2)
    k4 = derivatives(x + dt * k3)
    result = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if lower is None:
        lower = torch.as_tensor(
            [0.0, 0.0, -50.0, 0.0], dtype=result.dtype, device=result.device
        )
    return torch.maximum(result, lower)


def _recursive_rollout_predictions(
    model,
    item,
    *,
    x_center,
    x_scale,
    y_center,
    y_scale,
    target_representation,
    dt,
    nominal_transpiration,
    koidra_nominal=None,
) -> torch.Tensor:
    """Return a true recursive rollout with context frozen at its origin."""

    device = item["ctx_x"].device
    x_center_t = torch.as_tensor(x_center, dtype=torch.float32, device=device)
    x_scale_t = torch.as_tensor(x_scale, dtype=torch.float32, device=device)
    y_center_t = torch.as_tensor(y_center, dtype=torch.float32, device=device)
    y_scale_t = torch.as_tensor(y_scale, dtype=torch.float32, device=device)
    state = item["rollout_initial_state"]
    predictions = []
    prepare_context = getattr(model, "encode_training_context", None)
    fixed_context = prepare_context(item["ctx_x"], item["ctx_y"]) if prepare_context else None
    for horizon in range(item["future_u"].shape[1]):
        u = item["future_u"][:, horizon]
        d = item["future_d"][:, horizon]
        regressor = torch.cat([state, u, d], dim=1)
        normalized = (regressor - x_center_t) / x_scale_t
        if fixed_context is None:
            predicted_target, _ = model(item["ctx_x"], item["ctx_y"], normalized)
        else:
            predicted_target = model.predict_with_context(fixed_context, normalized)
        learned = predicted_target * y_scale_t + y_center_t
        if target_representation == "physics_residual_v1":
            if koidra_nominal is not None:
                nominal = koidra_nominal.step(state, u, d)
            else:
                nominal = _torch_van_henten_step(
                    state,
                    u,
                    d,
                    item["rollout_base_crop_mult"],
                    dt=dt,
                    transpiration=nominal_transpiration,
                )
            state = nominal + learned
        elif target_representation == "state_delta_v1":
            state = state + learned
        else:
            state = learned
        predictions.append(state)
    return torch.stack(predictions, dim=1)


def _loss_components(
    model,
    item,
    *,
    x_center,
    x_scale,
    y_center,
    y_scale,
    state_scale,
    target_representation,
    rollout_loss_weight,
    action_sensitivity_loss_weight,
    dt=900.0,
    nominal_transpiration="van_henten",
    koidra_nominal=None,
):
    """Prediction, genuinely recursive rollout, and action-response losses."""
    lossf = nn.MSELoss()
    prediction, reconstructed = model(item["ctx_x"], item["ctx_y"], item["query_x"])
    query_loss = lossf(prediction, item["query_y"])
    prefix_loss = (
        lossf(reconstructed, item["ctx_y"])
        if item["ctx_x"].shape[1]
        else query_loss.new_zeros(())
    )

    x_center_t = torch.as_tensor(x_center, dtype=torch.float32, device=prediction.device)
    x_scale_t = torch.as_tensor(x_scale, dtype=torch.float32, device=prediction.device)
    y_scale_t = torch.as_tensor(y_scale, dtype=torch.float32, device=prediction.device)
    state_scale_t = torch.as_tensor(
        state_scale, dtype=torch.float32, device=prediction.device
    )

    rollout_loss = query_loss.new_zeros(())
    if rollout_loss_weight > 0:
        rollout = _recursive_rollout_predictions(
            model,
            item,
            x_center=x_center,
            x_scale=x_scale,
            y_center=y_center,
            y_scale=y_scale,
            target_representation=target_representation,
            dt=dt,
            nominal_transpiration=nominal_transpiration,
            koidra_nominal=koidra_nominal,
        )
        weighted = query_loss.new_zeros(())
        normalizer = 0.0
        for horizon in range(rollout.shape[1]):
            error = (rollout[:, horizon] - item["future_eta"][:, horizon]) / state_scale_t
            horizon_weight = 1.0 / np.sqrt(horizon + 1.0)
            weighted = weighted + horizon_weight * torch.mean(error**2)
            normalizer += horizon_weight
        rollout_loss = weighted / normalizer

    sensitivity_loss = query_loss.new_zeros(())
    if action_sensitivity_loss_weight > 0:
        batch_size, n_actions, _ = item["probe_plus"].shape
        repeat_context_x = item["ctx_x"].repeat_interleave(n_actions, dim=0)
        repeat_context_y = item["ctx_y"].repeat_interleave(n_actions, dim=0)
        plus = item["probe_plus"].reshape(batch_size * n_actions, -1)
        minus = item["probe_minus"].reshape(batch_size * n_actions, -1)
        plus_pred, _ = model(
            repeat_context_x,
            repeat_context_y,
            (plus - x_center_t) / x_scale_t,
        )
        minus_pred, _ = model(
            repeat_context_x,
            repeat_context_y,
            (minus - x_center_t) / x_scale_t,
        )
        predicted_diff = (plus_pred - minus_pred).reshape(
            batch_size, n_actions, -1
        )
        target_diff = item["probe_diff"]
        if target_representation == "physics_residual_v1":
            target_diff = target_diff - item["probe_base_diff"]
        target_diff = target_diff / y_scale_t
        sensitivity_loss = lossf(predicted_diff, target_diff)

    total = (
        query_loss
        + prefix_loss
        + rollout_loss_weight * rollout_loss
        + action_sensitivity_loss_weight * sensitivity_loss
    )
    return {
        "total": total,
        "query": query_loss,
        "prefix": prefix_loss,
        "rollout": rollout_loss,
        "sensitivity": sensitivity_loss,
    }


def train(
    steps=2000,
    n_ctx=128,
    batch=32,
    lr=1e-4,
    d_model=128,
    n_layers=6,
    n_heads=4,
    d_ff=512,
    dropout=0.0,
    n_tasks=100,
    n_pairs=200,
    dt=900.0,
    seed=0,
    data_seed=0,
    regime_seed=None,
    data_source="synthetic",
    data_root=None,
    koidra_eval_team="Reference",
    koidra_validation_team=DEFAULT_KOIDRA_VALIDATION_TEAM,
    transpiration="van_henten",
    target_representation="physics_residual_v1",
    training_policies=("exploration", "thermostat", "pid", "det_mpc", "robust_mpc"),
    training_policy_weights=(0.30, 0.20, 0.10, 0.20, 0.20),
    training_weather_seeds=(100, 101, 102, 103, 104),
    validation_weather_seeds=None,
    rollout_steps=15,
    rollout_loss_weight=1.0,
    action_sensitivity_loss_weight=0.1,
    action_probe_fraction=0.25,
    action_probe_delta_frac=0.02,
    action_dither_std=0.02,
    validation_fraction=0.10,
    early_stopping_patience=200,
    validation_batches=4,
    mpc_data_horizon=8,
    biological_calibration_path=None,
    dataset_cache=None,
    out="results/icl",
    device=None,
    architecture="transformer",
):
    if steps < 0 or n_ctx < 0 or batch <= 0 or lr <= 0:
        raise ValueError("steps/n_ctx must be non-negative; batch/lr must be positive")
    if n_pairs < n_ctx + rollout_steps:
        raise ValueError("n_pairs must leave room for context plus rollout_steps")
    if target_representation not in {"state_delta_v1", "physics_residual_v1"}:
        raise ValueError("training supports state_delta_v1 or physics_residual_v1")
    if min(rollout_loss_weight, action_sensitivity_loss_weight) < 0:
        raise ValueError("loss weights must be non-negative")
    if not 0 <= action_probe_fraction <= 1 or action_probe_delta_frac <= 0:
        raise ValueError("action probe fraction must be in [0,1] and delta positive")
    if action_sensitivity_loss_weight > 0 and action_probe_fraction == 0:
        raise ValueError("positive action-sensitivity loss requires action probes")
    if data_source == "koidra" and (
        action_sensitivity_loss_weight != 0 or action_probe_fraction != 0
    ):
        raise ValueError(
            "measured Koidra logs have no counterfactual action outcomes; "
            "action-sensitivity loss and action probes must both be zero"
        )
    if not 0 < validation_fraction < 1 or early_stopping_patience < 0:
        raise ValueError("validation_fraction must be in (0,1) and patience non-negative")
    if validation_batches <= 0:
        raise ValueError("validation_batches must be positive")
    seed_everything(seed)
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    regime_seed = data_seed if regime_seed is None else regime_seed
    if validation_weather_seeds is None:
        validation_weather_seeds = tuple(int(value) + 10_000 for value in training_weather_seeds)
    overlap = set(map(int, training_weather_seeds)) & set(map(int, validation_weather_seeds))
    if overlap:
        raise ValueError(f"training and validation weather seeds overlap: {sorted(overlap)}")
    n_val = max(1, int(np.ceil(n_tasks * validation_fraction)))
    calibration_sha256 = None
    calibration_fingerprint = None
    calibration_schema = None
    calibration_active_directions = None
    calibration_latent_dim = None
    calibration_covariance_rank = None
    calibration = None
    koidra_nominal = None
    torch_koidra_nominal = None
    if biological_calibration_path:
        biological_calibration_path = Path(biological_calibration_path).expanduser().resolve()
        if not biological_calibration_path.is_file():
            raise FileNotFoundError(
                f"biological calibration not found: {biological_calibration_path}"
            )
        calibration_bytes = biological_calibration_path.read_bytes()
        calibration_sha256 = hashlib.sha256(calibration_bytes).hexdigest()
        calibration_fingerprint = json.loads(calibration_bytes).get(
            "calibration_fingerprint"
        )
        from modeling.biological_calibration import CalibratedBiologicalPrior

        calibration = CalibratedBiologicalPrior.load(biological_calibration_path)
        calibration_schema = calibration.schema_version
        calibration_active_directions = list(calibration.active_regime_directions)
        calibration_latent_dim = int(calibration.latent_dim)
        calibration_covariance_rank = int(
            np.count_nonzero(np.linalg.eigvalsh(calibration.latent_covariance) > 1.0e-12)
        )
    if data_source == "synthetic":
        from algorithm.icl_surrogate import StageAwareNominalLinearizer
        from modeling.van_henten import VanHentenModel

        nominal_prior_contract = StageAwareNominalLinearizer(
            VanHentenModel(transpiration=transpiration),
            dt=dt,
            calibration=calibration,
        ).contract
        cache_contract = {
            "schema": "policy_training_dataset_v2_stage_mean",
            "n_tasks": int(n_tasks),
            "n_validation_tasks": int(n_val),
            "n_pairs": int(n_pairs),
            "dt_seconds": float(dt),
            "data_generation_seed": int(data_seed),
            "regime_seed": int(regime_seed),
            "training_policies": list(training_policies),
            "training_policy_weights": [
                float(value) for value in training_policy_weights
            ],
            "training_weather_seeds": [
                int(value) for value in training_weather_seeds
            ],
            "validation_weather_seeds": [
                int(value) for value in validation_weather_seeds
            ],
            "transpiration": transpiration,
            "mpc_data_horizon": int(mpc_data_horizon),
            "action_dither_std_frac": float(action_dither_std),
            "action_probe_delta_frac": float(action_probe_delta_frac),
            "biological_calibration_sha256": calibration_sha256,
            "biological_calibration_schema": calibration_schema,
            "biological_active_regime_directions": calibration_active_directions,
            "biological_latent_dimension": calibration_latent_dim,
            "biological_latent_covariance_rank": calibration_covariance_rank,
            "nominal_prior_contract": nominal_prior_contract,
        }
        cache_path = Path(dataset_cache).expanduser().resolve() if dataset_cache else None
        if cache_path is not None and cache_path.is_file():
            training_data, validation_data = _read_dataset_cache(
                cache_path, cache_contract
            )
        else:
            bank_kwargs = {"n_train": n_tasks + n_val, "seed": regime_seed}
            if biological_calibration_path:
                bank_kwargs["calibration_path"] = biological_calibration_path
            bank = RegimeBank(**bank_kwargs)
            training_data = make_training_dataset(
                bank.train[:n_tasks],
                n_pairs=n_pairs,
                dt=dt,
                seed=data_seed,
                policies=training_policies,
                policy_weights=training_policy_weights,
                weather_seeds=training_weather_seeds,
                transpiration=transpiration,
                mpc_horizon=mpc_data_horizon,
                action_dither_std=action_dither_std,
                action_probe_delta_frac=action_probe_delta_frac,
            )
            validation_data = make_training_dataset(
                bank.train[n_tasks : n_tasks + n_val],
                n_pairs=n_pairs,
                dt=dt,
                seed=data_seed + 1_000_003,
                policies=training_policies,
                policy_weights=training_policy_weights,
                weather_seeds=validation_weather_seeds,
                transpiration=transpiration,
                mpc_horizon=mpc_data_horizon,
                action_dither_std=action_dither_std,
                action_probe_delta_frac=action_probe_delta_frac,
            )
            if cache_path is not None:
                _write_dataset_cache(
                    cache_path, training_data, validation_data, cache_contract
                )
        for label, dataset in (
            ("training", training_data),
            ("validation", validation_data),
        ):
            got_contract = dataset.metadata.get("nominal_prior_contract")
            if got_contract != nominal_prior_contract:
                raise ValueError(
                    f"{label} dataset nominal-prior contract differs from the trainer: "
                    f"dataset={got_contract!r}, trainer={nominal_prior_contract!r}"
                )
        data_metadata = {
            "data_source": "synthetic_van_henten",
            "regime_seed": int(regime_seed),
            "regime_split": "train_pool_with_disjoint_validation_regimes",
            "transpiration": transpiration,
            "training_dataset": training_data.metadata,
            "validation_dataset": validation_data.metadata,
            "biological_calibration_path": (
                str(biological_calibration_path) if biological_calibration_path else None
            ),
            "biological_calibration_sha256": calibration_sha256,
            "biological_calibration_fingerprint": calibration_fingerprint,
            "biological_calibration_schema": calibration_schema,
            "biological_active_regime_directions": calibration_active_directions,
            "biological_latent_dimension": calibration_latent_dim,
            "biological_latent_covariance_rank": calibration_covariance_rank,
            "nominal_prior_contract": nominal_prior_contract,
            "dataset_cache": str(cache_path) if cache_path is not None else None,
            "dataset_cache_sha256": (
                hashlib.sha256(cache_path.read_bytes()).hexdigest()
                if cache_path is not None
                else None
            ),
        }
    elif data_source == "koidra":
        if target_representation != "physics_residual_v1":
            raise ValueError(
                "the strict Koidra method requires physics_residual_v1 so that "
                "the transformer learns only the measured climate-model residual"
            )
        Xi, Eta, data_metadata = make_koidra_dataset(
            root=data_root,
            split="train",
            n_tasks=n_tasks,
            n_pairs=n_pairs,
            dt=dt,
            seed=data_seed,
            eval_team=koidra_eval_team,
            validation_team=koidra_validation_team,
        )
        val_Xi, val_Eta, validation_metadata = make_koidra_dataset(
            root=data_root,
            split="validation",
            n_tasks=n_val,
            n_pairs=n_pairs,
            dt=dt,
            seed=data_seed + 1_000_003,
            eval_team=koidra_eval_team,
            validation_team=koidra_validation_team,
        )
        required_measurement = {
            "measurement_protocol": KOIDRA_MEASUREMENT_PROTOCOL,
            "input_dimension": 10,
            "target_dimension": 3,
            "task_progress_role": KOIDRA_PROGRESS_ROLE,
            "biomass_interpolated": False,
            "biomass_used_in_input": False,
            "biomass_used_in_target": False,
            "transpiration_role": "not_in_climate_transition_tensor",
        }
        for label, metadata in (
            ("training", data_metadata),
            ("validation", validation_metadata),
        ):
            mismatches = {
                key: (metadata.get(key), expected)
                for key, expected in required_measurement.items()
                if metadata.get(key) != expected
            }
            if mismatches:
                raise ValueError(
                    f"{label} Koidra dataset violates the measured-climate contract: "
                    f"{mismatches}"
                )

        fit_teams = tuple(data_metadata.get("teams", ()))
        if set(fit_teams) & {koidra_validation_team, koidra_eval_team}:
            raise ValueError("Koidra nominal fit teams include a validation/test holdout")
        koidra_dataset = KoidraLettuceDataset(root=data_root, dt=dt)
        koidra_nominal = KoidraPositiveClimateNominal.fit(
            koidra_dataset,
            fit_teams,
            dt_seconds=dt,
        )
        if koidra_nominal.data_sha256 != data_metadata.get("data_sha256"):
            raise ValueError(
                "Koidra nominal data fingerprint differs from the training split"
            )
        torch_koidra_nominal = koidra_nominal.to_torch(
            device=device,
            dtype=torch.float32,
        )

        def wrap_koidra(xi, eta, metadata):
            n_t, n_p = xi.shape[:2]
            state_dim = eta.shape[-1]
            repeated = np.repeat(xi[:, :, None, :], 3, axis=2)
            base_eta = koidra_nominal.predict_from_regressor(
                xi.reshape(-1, xi.shape[-1])
            ).reshape(n_t, n_p, state_dim)
            return TrainingDataset(
                Xi=xi,
                Eta=eta,
                base_eta=base_eta,
                base_A=np.broadcast_to(
                    np.eye(state_dim), (n_t, n_p, state_dim, state_dim)
                ).copy(),
                base_crop_mult=np.ones((n_t, n_p, 5), dtype=float),
                probe_xi_plus=repeated.copy(),
                probe_xi_minus=repeated.copy(),
                probe_target_diff=np.zeros((n_t, n_p, 3, state_dim)),
                probe_base_diff=np.zeros((n_t, n_p, 3, state_dim)),
                progress=np.asarray(
                    metadata.get("task_progress", np.zeros((n_t, n_p))),
                    dtype=float,
                ),
                metadata=metadata,
            )

        training_data = wrap_koidra(Xi, Eta, data_metadata)
        validation_data = wrap_koidra(val_Xi, val_Eta, validation_metadata)
        data_metadata.update(
            {
                "data_source": "koidra_climate_transitions_v2",
                "regime_seed": None,
                "regime_split": "team_disjoint_train_validation_test",
                "transpiration": "not_in_climate_transition_tensor",
                "validation_team": koidra_validation_team,
                "koidra_split_protocol": KOIDRA_SPLIT_PROTOCOL,
                "validation_dataset": validation_metadata,
                "nominal_prior_contract": koidra_nominal.contract,
            }
        )
    else:
        raise ValueError(f"unsupported data_source: {data_source!r}")
    if target_representation == "physics_residual_v1":
        Targets = training_data.Eta - training_data.base_eta
        ValidationTargets = validation_data.Eta - validation_data.base_eta
    else:
        state_dim = training_data.Eta.shape[-1]
        Targets = training_data.Eta - training_data.Xi[:, :, :state_dim]
        ValidationTargets = (
            validation_data.Eta - validation_data.Xi[:, :, :state_dim]
        )
    x_center, x_scale, y_center, y_scale = compute_normalization(
        training_data.Xi, Targets
    )
    state_scale = np.maximum(
        training_data.Eta.reshape(-1, training_data.Eta.shape[-1]).std(axis=0),
        1e-6,
    )

    cfg = ICTConfig(
        dim_x=training_data.Xi.shape[-1],
        dim_y=training_data.Eta.shape[-1],
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=dropout,
        max_pairs=n_ctx,
    )
    model = (InContextTransformer(cfg) if architecture == "transformer"
             else CausalHistoryPredictor(cfg, architecture)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    validation_seed = data_seed + 2_000_003
    evaluation_interval = max(1, steps // 20) if steps else 1
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recovery_path = out / "validation_best_recovery.pt"
    history = []
    best_validation = float("inf")
    best_step = -1
    best_state = copy.deepcopy(model.state_dict())
    stopped_early = False
    for step in range(steps):
        model.train()
        item = _sequence_batch(
            training_data,
            Targets,
            x_center,
            x_scale,
            y_center,
            y_scale,
            n_ctx=n_ctx,
            rollout_steps=rollout_steps,
            batch=batch,
            rng=rng,
            device=device,
        )
        use_sensitivity = rng.random() <= action_probe_fraction
        losses = _loss_components(
            model,
            item,
            x_center=x_center,
            x_scale=x_scale,
            y_center=y_center,
            y_scale=y_scale,
            state_scale=state_scale,
            target_representation=target_representation,
            rollout_loss_weight=rollout_loss_weight,
            action_sensitivity_loss_weight=(
                action_sensitivity_loss_weight if use_sensitivity else 0.0
            ),
            dt=dt,
            nominal_transpiration=transpiration,
            koidra_nominal=torch_koidra_nominal,
        )
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % evaluation_interval == 0 or step == steps - 1:
            model.eval()
            val_values = []
            with torch.no_grad():
                val_rng = np.random.default_rng(validation_seed)
                for _ in range(validation_batches):
                    val_item = _sequence_batch(
                        validation_data,
                        ValidationTargets,
                        x_center,
                        x_scale,
                        y_center,
                        y_scale,
                        n_ctx=n_ctx,
                        rollout_steps=rollout_steps,
                        batch=min(batch, max(1, len(validation_data.Xi))),
                        rng=val_rng,
                        device=device,
                    )
                    val_loss = _loss_components(
                        model,
                        val_item,
                        x_center=x_center,
                        x_scale=x_scale,
                        y_center=y_center,
                        y_scale=y_scale,
                        state_scale=state_scale,
                        target_representation=target_representation,
                        rollout_loss_weight=rollout_loss_weight,
                        action_sensitivity_loss_weight=action_sensitivity_loss_weight,
                        dt=dt,
                        nominal_transpiration=transpiration,
                        koidra_nominal=torch_koidra_nominal,
                    )
                    val_values.append(
                        {name: float(value.detach()) for name, value in val_loss.items()}
                    )
            val_mean = {
                name: float(np.mean([value[name] for value in val_values]))
                for name in val_values[0]
            }
            record = {
                "step": int(step),
                **{f"train_{name}": float(value.detach()) for name, value in losses.items()},
                **{f"validation_{name}": value for name, value in val_mean.items()},
            }
            history.append(record)
            print(
                f"step {step:5d} train={record['train_total']:.4f} "
                f"validation={record['validation_total']:.4f} "
                f"rollout={record['validation_rollout']:.4f}",
                flush=True,
            )
            if val_mean["total"] < best_validation - 1e-8:
                best_validation = val_mean["total"]
                best_step = step
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                temporary_recovery = recovery_path.with_suffix(".tmp")
                torch.save(
                    {
                        "state_dict": best_state,
                        "best_step": int(best_step),
                        "best_validation_loss": float(best_validation),
                    },
                    temporary_recovery,
                )
                temporary_recovery.replace(recovery_path)
            else:
                if (
                    early_stopping_patience
                    and best_step >= 0
                    and step - best_step >= early_stopping_patience
                ):
                    stopped_early = True
                    break

    model.load_state_dict(best_state)

    training_metadata = {
        "dt_seconds": float(dt),
        "n_context_max": int(n_ctx),
        "context_protocol": "chronological_variable_0_to_n",
        "normalization": "center_std_v1",
        "target_representation": target_representation,
        "surrogate_mode": (
            "physics_residual" if target_representation == "physics_residual_v1" else "learned_delta"
        ),
        "n_tasks": int(n_tasks),
        "n_validation_tasks": int(n_val),
        "n_pairs": int(n_pairs),
        "train_steps": int(steps),
        "completed_train_steps": int((history[-1]["step"] + 1) if history else 0),
        "batch_size": int(batch),
        "learning_rate": float(lr),
        "seed": int(seed),
        "data_generation_seed": int(data_seed),
        "rollout_steps": int(rollout_steps),
        "rollout_loss_weight": float(rollout_loss_weight),
        "rollout_transition_contract": (
            (
                "recursive_koidra_positive_nominal_from_previous_prediction_v1"
                if data_source == "koidra"
                else "recursive_nonlinear_nominal_from_previous_prediction_v2"
            )
            if target_representation == "physics_residual_v1"
            else "recursive_learned_state_transition_v1"
        ),
        "rollout_future_state_assimilation": False,
        "action_sensitivity_loss_weight": float(action_sensitivity_loss_weight),
        "action_probe_fraction": float(action_probe_fraction),
        "action_probe_delta_frac": float(action_probe_delta_frac),
        "action_dither_std_frac": float(action_dither_std),
        "validation_fraction": float(validation_fraction),
        "early_stopping_patience": int(early_stopping_patience),
        "stopped_early": bool(stopped_early),
        "best_step": int(best_step),
        "best_validation_loss": (
            float(best_validation) if np.isfinite(best_validation) else None
        ),
        "training_weather_seeds": [int(value) for value in training_weather_seeds],
        "validation_weather_seeds": [int(value) for value in validation_weather_seeds],
        "training_policies": list(training_policies),
        "training_policy_weights": [float(value) for value in training_policy_weights],
        **data_metadata,
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": cfg.__dict__,
            "architecture": architecture,
            "x_scale": x_scale,
            "x_center": x_center,
            "y_scale": y_scale,
            "y_center": y_center,
            "state_scale": state_scale,
            "history": history,
            "training_metadata": training_metadata,
        },
        out / "icl_surrogate.pt",
    )
    print(f"saved -> {out / 'icl_surrogate.pt'}", flush=True)
    return model, x_center, x_scale, y_center, y_scale


def train_many(*, seeds, out, **kwargs):
    """Train independent seeds, select by validation loss, and keep provenance."""
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be a non-empty unique sequence")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    kwargs = dict(kwargs)
    if kwargs.get("data_source", "synthetic") == "synthetic":
        if kwargs.get("dataset_cache") is None:
            kwargs["dataset_cache"] = (
                root / "policy_training_dataset_v2_stage_mean.npz"
            )
    runs = []
    for seed in seeds:
        seed_dir = root / f"seed_{seed}"
        train(seed=seed, out=seed_dir, **kwargs)
        checkpoint = seed_dir / "icl_surrogate.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata = payload.get("training_metadata", {})
        runs.append(
            {
                "seed": seed,
                "checkpoint": str(checkpoint),
                "best_step": metadata.get("best_step"),
                "best_validation_loss": metadata.get("best_validation_loss"),
            }
        )
    valid = [
        item
        for item in runs
        if item["best_validation_loss"] is not None
        and np.isfinite(float(item["best_validation_loss"]))
    ]
    if len(valid) != len(runs):
        raise RuntimeError(
            "every optimizer seed must finish with a finite CVA/validation loss "
            "before a primary checkpoint can be selected"
        )
    selected = min(
        valid,
        key=lambda item: float(item["best_validation_loss"]),
    )
    selected_path = Path(selected["checkpoint"])
    primary = root / "icl_surrogate.pt"
    shutil.copy2(selected_path, primary)
    manifest = {
        "selection_metric": "validation_total_loss",
        "selected_seed": selected["seed"],
        "selected_checkpoint": str(selected_path),
        "primary_checkpoint": str(primary),
        "runs": runs,
    }
    manifest_path = root / "training_manifest.json"
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    verified = verify_and_finalize_training_manifest(root)
    return primary, verified


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _declared_manifest_path(root: Path, raw_value, expected: Path, label: str) -> Path:
    if not isinstance(raw_value, str) or not raw_value:
        raise ValueError(f"training manifest is missing {label}")
    declared = Path(raw_value).expanduser()
    candidates = (
        (declared.resolve(),)
        if declared.is_absolute()
        else (declared.resolve(), (root / declared).resolve())
    )
    expected = expected.resolve()
    if expected not in candidates:
        raise ValueError(
            f"training manifest {label} does not resolve to the expected run path: "
            f"declared={raw_value!r}, expected={expected}"
        )
    return expected


def verify_and_finalize_training_manifest(root: str | Path, *, write: bool = True) -> dict:
    """Verify a completed multiseed selection and add immutable checkpoint hashes.

    This post-hoc path is intentionally safe for jobs that started with older
    source code: it never changes a checkpoint or the selected seed.  It writes
    only ``training_manifest.json``, and only after independently verifying the
    per-seed metadata, the CVA/validation argmin, and byte identity between the
    selected and primary checkpoints.
    """

    root = Path(root).expanduser().resolve()
    manifest_path = root / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"completed training manifest does not exist: {manifest_path}"
        )
    manifest_bytes_sha256 = _sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("selection_metric") != "validation_total_loss":
        raise ValueError("multiseed selection metric must be validation_total_loss")
    raw_runs = manifest.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("training manifest runs must be a non-empty list")

    verified_runs = []
    seen_seeds: set[int] = set()
    for raw_item in raw_runs:
        if not isinstance(raw_item, dict):
            raise TypeError("each training manifest run must be a mapping")
        seed = int(raw_item.get("seed"))
        if seed in seen_seeds:
            raise ValueError(f"training manifest repeats optimizer seed {seed}")
        seen_seeds.add(seed)
        checkpoint = _declared_manifest_path(
            root,
            raw_item.get("checkpoint"),
            root / f"seed_{seed}" / "icl_surrogate.pt",
            f"seed {seed} checkpoint",
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"seed checkpoint does not exist: {checkpoint}")
        checkpoint_sha256 = _sha256_file(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if _sha256_file(checkpoint) != checkpoint_sha256:
            raise RuntimeError(f"seed checkpoint changed while verifying: {checkpoint}")
        metadata = payload.get("training_metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"seed {seed} checkpoint lacks training_metadata")
        if int(metadata.get("seed", -1)) != seed:
            raise ValueError(
                f"seed directory/metadata mismatch: directory={seed}, "
                f"metadata={metadata.get('seed')!r}"
            )
        validation_loss = metadata.get("best_validation_loss")
        if (
            not isinstance(validation_loss, (int, float))
            or isinstance(validation_loss, bool)
            or not np.isfinite(float(validation_loss))
        ):
            raise ValueError(f"seed {seed} has no finite best validation loss")
        best_step = metadata.get("best_step")
        if not isinstance(best_step, int) or best_step < 0:
            raise ValueError(f"seed {seed} has no completed best validation step")
        manifest_loss = raw_item.get("best_validation_loss")
        if (
            raw_item.get("best_step") != best_step
            or not isinstance(manifest_loss, (int, float))
            or isinstance(manifest_loss, bool)
            or float(manifest_loss) != float(validation_loss)
        ):
            raise ValueError(
                f"seed {seed} manifest summary differs from checkpoint metadata"
            )
        verified_runs.append(
            {
                **raw_item,
                "checkpoint_sha256": checkpoint_sha256,
            }
        )

    selected = min(
        verified_runs, key=lambda item: float(item["best_validation_loss"])
    )
    if int(manifest.get("selected_seed", -1)) != int(selected["seed"]):
        raise ValueError(
            "manifest selected seed is not the minimum validation-loss run: "
            f"declared={manifest.get('selected_seed')!r}, expected={selected['seed']}"
        )
    selected_checkpoint = _declared_manifest_path(
        root,
        manifest.get("selected_checkpoint"),
        root / f"seed_{selected['seed']}" / "icl_surrogate.pt",
        "selected_checkpoint",
    )
    primary_checkpoint = _declared_manifest_path(
        root,
        manifest.get("primary_checkpoint"),
        root / "icl_surrogate.pt",
        "primary_checkpoint",
    )
    if not primary_checkpoint.is_file():
        raise FileNotFoundError(f"primary checkpoint does not exist: {primary_checkpoint}")
    selected_sha256 = _sha256_file(selected_checkpoint)
    primary_sha256 = _sha256_file(primary_checkpoint)
    if selected_sha256 != selected["checkpoint_sha256"]:
        raise RuntimeError("selected checkpoint changed during manifest verification")
    if primary_sha256 != selected_sha256:
        raise ValueError(
            "primary checkpoint bytes do not match the validation-selected checkpoint"
        )

    verified_manifest = {
        **manifest,
        "schema_version": 2,
        "checkpoint_hash_algorithm": "sha256",
        "runs": verified_runs,
        "selected_checkpoint_sha256": selected_sha256,
        "primary_checkpoint_sha256": primary_sha256,
        "selection_verified": True,
        "selection_verification": (
            "minimum_validation_total_loss_and_primary_byte_identity"
        ),
        "manifest_finalizer_checkpoint_mutation_performed": False,
    }
    if write:
        if _sha256_file(manifest_path) != manifest_bytes_sha256:
            raise RuntimeError(
                "training manifest changed while it was being verified; retry after "
                "the training process has fully exited"
            )
        current_seed_hashes = {
            int(item["seed"]): _sha256_file(
                root / f"seed_{int(item['seed'])}" / "icl_surrogate.pt"
            )
            for item in verified_runs
        }
        verified_seed_hashes = {
            int(item["seed"]): item["checkpoint_sha256"]
            for item in verified_runs
        }
        if current_seed_hashes != verified_seed_hashes:
            raise RuntimeError("a seed checkpoint changed during manifest verification")
        if (
            _sha256_file(selected_checkpoint) != selected_sha256
            or _sha256_file(primary_checkpoint) != primary_sha256
        ):
            raise RuntimeError(
                "selected or primary checkpoint changed during manifest verification"
            )
        temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(verified_manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(manifest_path)
    return verified_manifest


def load_surrogate(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ICTConfig(**ckpt["cfg"])
    architecture = ckpt.get("architecture", "transformer")
    model = (InContextTransformer(cfg) if architecture == "transformer"
             else CausalHistoryPredictor(cfg, architecture))
    model.load_state_dict(ckpt["state_dict"])
    if "x_center" not in ckpt or "y_center" not in ckpt:
        raise ValueError("legacy surrogate checkpoint lacks centered-normalization metadata")
    return (
        model,
        ckpt["x_center"],
        ckpt["x_scale"],
        ckpt["y_center"],
        ckpt["y_scale"],
        ckpt.get("training_metadata", {}),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--n_ctx", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--out", type=str, default="results/icl")
    ap.add_argument(
        "--finalize-manifest",
        type=str,
        default=None,
        help=(
            "only verify a completed multiseed run and add checkpoint hashes to "
            "its training_manifest.json; checkpoints are never modified"
        ),
    )
    a = ap.parse_args()
    if a.finalize_manifest is not None:
        finalized = verify_and_finalize_training_manifest(a.finalize_manifest)
        print(
            json.dumps(
                {
                    "manifest": str(
                        Path(a.finalize_manifest).expanduser().resolve()
                        / "training_manifest.json"
                    ),
                    "selected_seed": finalized["selected_seed"],
                    "primary_checkpoint_sha256": finalized[
                        "primary_checkpoint_sha256"
                    ],
                    "manifest_finalizer_checkpoint_mutation_performed": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        train(
            steps=a.steps,
            n_ctx=a.n_ctx,
            d_model=a.d_model,
            n_layers=a.n_layers,
            out=a.out,
        )
