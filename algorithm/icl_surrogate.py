"""In-context-learning surrogate of the greenhouse dynamics.

Wraps ``InContextTransformer`` as a plug-in one-step dynamics model

        x_{t+1} ~= H_theta( [x_t, u_t, d_t] | context )

where ``context`` is a rolling buffer of recent (regressor, response) pairs from
the current trajectory.  Because the transformer conditions on that context,
recent completed transitions can adapt its local input--output prediction
without re-training.  Context alone does not identify whether a recurring
residual was caused by crop development, equipment, weather response, or
operation.

The preferred representation is a *physics residual*: a declared nominal model
supplies the base transition and the transformer learns only the
context-dependent correction.  Closed-loop lettuce checkpoints use the
stage-aware Van Henten nominal model; measured climate-only checkpoints may use
a separately serialized three-state nominal model.  Legacy full-state-delta
checkpoints remain loadable for reproducibility.

The wrapper also exposes single-point and batched Jacobians so the MPC can
linearise the hybrid model along an entire nominal prediction trajectory.
"""

from __future__ import annotations

from collections import deque
import copy
from time import perf_counter
from typing import Optional, Tuple

import numpy as np
import torch

from algorithm.incontext_transformer import ICTContextCache, InContextTransformer
from algorithm.linearizer import AnalyticLinearizer
from modeling.biological_calibration import CalibratedBiologicalPrior
from modeling.van_henten import VanHentenModel


NOMINAL_PRIOR_SCHEMA = "stage_aware_mean_crop_prior_v1"
NOMINAL_PROGRESS_POLICY = "current_progress_sample_hold_over_prediction_horizon_v1"


class StageAwareNominalLinearizer:
    """Van Henten nominal model with the calibrated latent-zero mean curve.

    ``progress`` is set explicitly by the caller.  It is sample-held during one
    MPC prediction call so that nonlinear predictions and all Jacobians use the
    same deterministic crop multipliers.  The true simulated plant still uses
    its sampled latent regime; this class never receives that latent draw.
    """

    def __init__(
        self,
        model: Optional[VanHentenModel] = None,
        *,
        dt: float = 900.0,
        calibration: Optional[CalibratedBiologicalPrior] = None,
        progress: float = 0.0,
    ):
        self.model = model or VanHentenModel()
        self.dt = float(dt)
        self.calibration = calibration
        self._progress = 0.0
        self.set_progress(progress)
        self._linearizer = AnalyticLinearizer(self.model, dt=self.dt)

    @property
    def progress(self) -> float:
        return self._progress

    @property
    def crop_mult(self) -> Optional[dict[str, float]]:
        if self.calibration is None:
            return None
        return self.calibration.multipliers(self._progress, latent=None)

    @property
    def contract(self) -> dict:
        calibration_contract = (
            {
                "schema_version": self.calibration.schema_version,
                "active_regime_directions": list(
                    self.calibration.active_regime_directions
                ),
                "latent_dimension": int(self.calibration.latent_dim),
                "latent_covariance_rank": int(
                    np.count_nonzero(
                        np.linalg.eigvalsh(self.calibration.latent_covariance)
                        > 1.0e-12
                    )
                ),
            }
            if self.calibration is not None
            else {
                "schema_version": None,
                "active_regime_directions": [],
                "latent_dimension": 0,
                "latent_covariance_rank": 0,
            }
        )
        return {
            "schema": NOMINAL_PRIOR_SCHEMA,
            "crop_curve": (
                "calibrated_mean_latent_zero"
                if self.calibration is not None
                else "identity_multipliers_without_calibration"
            ),
            "calibration_fingerprint": (
                self.calibration.calibration_fingerprint
                if self.calibration is not None
                else None
            ),
            "biological_variation_contract": calibration_contract,
            "progress_policy": NOMINAL_PROGRESS_POLICY,
            "prediction_integrator": "van_henten_rk4",
        }

    def clone(self) -> "StageAwareNominalLinearizer":
        return StageAwareNominalLinearizer(
            model=copy.deepcopy(self.model),
            dt=self.dt,
            calibration=self.calibration,
            progress=self._progress,
        )

    def set_progress(self, progress: float) -> None:
        progress = float(progress)
        if not np.isfinite(progress):
            raise ValueError("nominal-prior progress must be finite")
        self._progress = float(np.clip(progress, 0.0, 1.0))

    def predict(self, x, u, d) -> np.ndarray:
        self._linearizer.set_crop_mult(self.crop_mult)
        return self._linearizer.predict(x, u, d)

    def linearize(self, x, u, d) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._linearizer.set_crop_mult(self.crop_mult)
        return self._linearizer.linearize(x, u, d)


class ICLSurrogate:
    STATE_DIM = 4
    ACTION_DIM = 3
    DIST_DIM = 4
    CONTEXT_COMPONENT_MODES = {"full", "offset_only", "jacobian_only"}

    def __init__(
        self,
        model: InContextTransformer,
        n_context: int = 128,
        x_center: Optional[np.ndarray] = None,
        x_scale: Optional[np.ndarray] = None,
        y_center: Optional[np.ndarray] = None,
        y_scale: Optional[np.ndarray] = None,
        device: str = "cpu",
        predict_delta: bool = False,
        target_representation: Optional[str] = None,
        base_linearizer=None,
        context_component_mode: str = "full",
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.n_context = n_context
        if target_representation is None:
            target_representation = "state_delta_v1" if predict_delta else "next_state_v0"
        supported = {"next_state_v0", "state_delta_v1", "physics_residual_v1"}
        if target_representation not in supported:
            raise ValueError(
                f"unsupported target_representation={target_representation!r}; "
                f"expected one of {sorted(supported)}"
            )
        if target_representation == "physics_residual_v1" and base_linearizer is None:
            raise ValueError("physics_residual_v1 requires a nominal base_linearizer")
        self.target_representation = target_representation
        self.predict_delta = target_representation == "state_delta_v1"
        self.base_linearizer = base_linearizer
        if (
            not isinstance(context_component_mode, str)
            or context_component_mode not in self.CONTEXT_COMPONENT_MODES
        ):
            raise ValueError(
                f"unsupported context_component_mode={context_component_mode!r}; "
                f"expected one of {sorted(self.CONTEXT_COMPONENT_MODES)}"
            )
        self.context_component_mode = context_component_mode
        self.state_dim = int(model.cfg.dim_y)
        self.action_dim = self.ACTION_DIM
        self.dist_dim = int(model.cfg.dim_x) - self.state_dim - self.action_dim
        if self.state_dim <= 0 or self.dist_dim <= 0:
            raise ValueError("surrogate dimensions do not define state/action/disturbance blocks")
        if n_context < 0 or n_context > model.cfg.max_pairs:
            raise ValueError(f"n_context={n_context} must be within [0, {model.cfg.max_pairs}]")
        self.buf_xi = deque(maxlen=n_context)  # regressor inputs  [dim_x]
        self.buf_eta = deque(maxlen=n_context)  # responses         [dim_y]
        self._context_cache: Optional[ICTContextCache] = None
        self._empty_context_cache: Optional[ICTContextCache] = None
        # Wall-clock spent encoding the completed-transition context, in
        # seconds.  The caller resets this once per decision; the encode is
        # cached, so a decision pays it at most once.  Measurement only.
        self.context_encode_seconds = 0.0
        dim_x = self.state_dim + self.action_dim + self.dist_dim
        self.x_center = x_center if x_center is not None else np.zeros(dim_x)
        self.x_scale = x_scale if x_scale is not None else np.ones(dim_x)
        self.y_center = y_center if y_center is not None else np.zeros(self.state_dim)
        self.y_scale = y_scale if y_scale is not None else np.ones(self.state_dim)
        if (
            np.shape(self.x_center) != (dim_x,)
            or np.shape(self.x_scale) != (dim_x,)
            or np.shape(self.y_center) != (self.state_dim,)
            or np.shape(self.y_scale) != (self.state_dim,)
            or np.any(np.asarray(self.x_scale) <= 0)
            or np.any(np.asarray(self.y_scale) <= 0)
        ):
            raise ValueError("surrogate normalization arrays have incompatible shapes/scales")

    def set_progress(self, progress: float) -> None:
        """Set the sample-held stage used by the deterministic nominal prior."""
        if self.target_representation == "physics_residual_v1":
            setter = getattr(self.base_linearizer, "set_progress", None)
            if setter is not None:
                setter(progress)

    # ---- context management ------------------------------------------- #
    @staticmethod
    def regressor(x, u, d) -> np.ndarray:
        return np.concatenate([np.asarray(x), np.asarray(u), np.asarray(d)]).astype(float)

    def update_context(self, x, u, d, x_next):
        # A zero-length deque discards appended values, so there is no context
        # state to update.  Returning here also preserves the reusable empty
        # context cache and avoids evaluating a nominal residual that would be
        # thrown away immediately.
        if self.n_context == 0:
            return
        self.buf_xi.append((self.regressor(x, u, d) - self.x_center) / self.x_scale)
        target = np.asarray(x_next, dtype=float)
        if self.target_representation == "state_delta_v1":
            target = target - np.asarray(x, dtype=float)
        elif self.target_representation == "physics_residual_v1":
            target = target - np.asarray(self.base_linearizer.predict(x, u, d), dtype=float)
        self.buf_eta.append((target - self.y_center) / self.y_scale)
        self._context_cache = None

    def clear_context(self) -> None:
        """Remove all observations and invalidate the frozen-context cache."""

        self.buf_xi.clear()
        self.buf_eta.clear()
        self._context_cache = None

    def _context_tensors(self):
        if len(self.buf_xi) == 0:
            dim_x = self.state_dim + self.action_dim + self.dist_dim
            xs = torch.empty(1, 0, dim_x, device=self.device)
            ys = torch.empty(1, 0, self.state_dim, device=self.device)
            return xs, ys
        xs = torch.tensor(np.array(self.buf_xi), dtype=torch.float32, device=self.device).unsqueeze(
            0
        )
        ys = torch.tensor(
            np.array(self.buf_eta), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return xs, ys

    def _cached_context(self) -> ICTContextCache:
        if self._context_cache is None:
            if len(self.buf_xi) == 0:
                self._context_cache = self._cached_empty_context()
            else:
                xs, ys = self._context_tensors()
                # Deployment differentiates predictions only with respect to the
                # query.  Detaching the frozen context also makes the same cache
                # safe to reuse across multiple Jacobian calls.
                encode_started = perf_counter()
                with torch.no_grad():
                    self._context_cache = self.model.encode_context(xs, ys)
                self.context_encode_seconds += perf_counter() - encode_started
        return self._context_cache

    def _cached_empty_context(self) -> ICTContextCache:
        """Return one immutable cache representing no completed transitions."""

        if self._empty_context_cache is None:
            dim_x = self.state_dim + self.action_dim + self.dist_dim
            xs = torch.empty(1, 0, dim_x, device=self.device)
            ys = torch.empty(1, 0, self.state_dim, device=self.device)
            with torch.no_grad():
                self._empty_context_cache = self.model.encode_context(xs, ys)
        return self._empty_context_cache

    # ---- prediction ---------------------------------------------------- #
    def _decoded_network_output_with_cache(
        self, vec: torch.Tensor, context_cache: ICTContextCache
    ) -> torch.Tensor:
        """Decode one normalized network output using an explicit context cache."""
        center = torch.as_tensor(self.x_center, dtype=torch.float32, device=self.device)
        scale = torch.as_tensor(self.x_scale, dtype=torch.float32, device=self.device)
        y_center = torch.as_tensor(self.y_center, dtype=torch.float32, device=self.device)
        y_scale = torch.as_tensor(self.y_scale, dtype=torch.float32, device=self.device)
        xi = ((vec - center) / scale).unsqueeze(0)
        y_q = self.model.predict_with_context(context_cache, xi)
        return y_q.squeeze(0) * y_scale + y_center

    def _decoded_network_output(self, vec: torch.Tensor) -> torch.Tensor:
        """Return the adaptive-context output (the legacy/default path)."""

        return self._decoded_network_output_with_cache(vec, self._cached_context())

    def _decoded_value_output(self, vec: torch.Tensor) -> torch.Tensor:
        """Network value selected by the declared mechanism ablation."""

        if self.n_context == 0 or self.context_component_mode != "jacobian_only":
            return self._decoded_network_output(vec)
        return self._decoded_network_output_with_cache(
            vec, self._cached_empty_context()
        )

    def _decoded_jacobian_output(self, vec: torch.Tensor) -> torch.Tensor:
        """Differentiable network value whose query Jacobian is used by MPC."""

        if self.n_context == 0 or self.context_component_mode != "offset_only":
            return self._decoded_network_output(vec)
        return self._decoded_network_output_with_cache(
            vec, self._cached_empty_context()
        )

    def _value_and_jacobian_contexts_match(self) -> bool:
        return self.context_component_mode == "full" or len(self.buf_xi) == 0

    def _compose_prediction(self, x, u, d, learned_output: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.target_representation == "state_delta_v1":
            return x + learned_output
        if self.target_representation == "physics_residual_v1":
            base = np.asarray(self.base_linearizer.predict(x, u, d), dtype=float)
            return base + learned_output
        return learned_output

    def predict(self, x, u, d) -> np.ndarray:
        vec = torch.tensor(
            self.regressor(x, u, d), dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            learned = self._decoded_value_output(vec).cpu().numpy()
        return self._compose_prediction(x, u, d, learned)

    # ---- linearisation for MPC ---------------------------------------- #
    def linearize(self, x, u, d) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (A, B, E, c) with x_{t+1} ~= A x + B u + E d + c around (x,u,d)."""
        base = np.concatenate([x, u, d]).astype(float)
        vec = torch.tensor(base, dtype=torch.float32, device=self.device, requires_grad=True)
        J_learned = torch.autograd.functional.jacobian(
            self._decoded_jacobian_output, vec
        ).cpu().numpy()
        J = J_learned
        if self.target_representation == "state_delta_v1":
            J = J.copy()
            J[:, : self.state_dim] += np.eye(self.state_dim)
        elif self.target_representation == "physics_residual_v1":
            A0, B0, E0, _ = self.base_linearizer.linearize(x, u, d)
            J = J.copy()
            J[:, : self.state_dim] += A0
            J[:, self.state_dim : self.state_dim + self.action_dim] += B0
            J[:, self.state_dim + self.action_dim :] += E0
        y0 = self.predict(x, u, d)
        A = J[:, : self.state_dim]
        B = J[:, self.state_dim : self.state_dim + self.action_dim]
        E = J[:, self.state_dim + self.action_dim :]
        c = y0 - (A @ x + B @ u + E @ d)
        return A, B, E, c

    def linearize_batch(self, xs, us, ds):
        """Linearise a batch of operating points with one shared real context.

        Returns ``(A, B, E, c)`` with leading dimension ``N``.  Transformer
        Jacobians are vectorised when ``torch.func`` is available; nominal
        physics Jacobians are then added for residual checkpoints.
        """
        xs = np.asarray(xs, dtype=float)
        us = np.asarray(us, dtype=float)
        ds = np.asarray(ds, dtype=float)
        if xs.ndim != 2 or xs.shape[1] != self.state_dim:
            raise ValueError(f"xs must have shape (N, {self.state_dim})")
        if us.shape != (len(xs), self.action_dim) or ds.shape != (
            len(xs),
            self.dist_dim,
        ):
            raise ValueError(
                f"us/ds must have shapes (N, {self.action_dim})/(N, {self.dist_dim})"
            )
        vecs = torch.tensor(
            np.concatenate([xs, us, ds], axis=1),
            dtype=torch.float32,
            device=self.device,
        )
        try:
            from torch.func import jacrev, vmap

            def learned_output_with_aux(vec):
                learned = self._decoded_jacobian_output(vec)
                # ``jacrev`` already evaluates the network once.  Returning
                # that same value as auxiliary output avoids a second set of N
                # sequential transformer queries solely to construct c below.
                return learned, learned

            with torch.enable_grad():
                J_tensor, learned_tensor = vmap(
                    jacrev(learned_output_with_aux, has_aux=True)
                )(vecs)
            J = J_tensor.detach().cpu().numpy()
            if self._value_and_jacobian_contexts_match():
                learned_outputs = learned_tensor.detach().cpu().numpy()
            else:
                # The mechanism ablations deliberately take the local value and
                # query derivative from different frozen contexts.  Re-evaluate
                # only the values needed to anchor c at each operating point.
                with torch.no_grad():
                    learned_outputs = (
                        torch.stack(
                            [self._decoded_value_output(vec) for vec in vecs]
                        )
                        .cpu()
                        .numpy()
                    )
        except (ImportError, RuntimeError, NotImplementedError):
            return tuple(
                np.stack(items)
                for items in zip(
                    *(self.linearize(x, u, d) for x, u, d in zip(xs, us, ds))
                )
            )

        if self.target_representation == "state_delta_v1":
            J[:, :, : self.state_dim] += np.eye(self.state_dim)[None, :, :]
        elif self.target_representation == "physics_residual_v1":
            for idx, (x, u, d) in enumerate(zip(xs, us, ds)):
                A0, B0, E0, _ = self.base_linearizer.linearize(x, u, d)
                J[idx, :, : self.state_dim] += A0
                J[idx, :, self.state_dim : self.state_dim + self.action_dim] += B0
                J[idx, :, self.state_dim + self.action_dim :] += E0

        if self.target_representation == "state_delta_v1":
            predictions = xs + learned_outputs
        elif self.target_representation == "physics_residual_v1":
            # Keep the nominal prediction path identical to ``predict``.  The
            # expensive learned part is reused from ``jacrev`` above, while the
            # declared nominal model remains responsible for physical units.
            nominal_predictions = np.stack(
                [self.base_linearizer.predict(x, u, d) for x, u, d in zip(xs, us, ds)]
            )
            predictions = nominal_predictions + learned_outputs
        else:
            predictions = learned_outputs
        A = J[:, :, : self.state_dim]
        B = J[:, :, self.state_dim : self.state_dim + self.action_dim]
        E = J[:, :, self.state_dim + self.action_dim :]
        c = predictions - (
            np.einsum("nij,nj->ni", A, xs)
            + np.einsum("nij,nj->ni", B, us)
            + np.einsum("nij,nj->ni", E, ds)
        )
        return A, B, E, c
