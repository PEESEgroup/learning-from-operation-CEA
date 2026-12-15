# Algorithm mapping — voltage in-context MPC → CEA in-context MPC

Source: Jena, Ding, Wang, Yao, Xie (2025), *LLM-Based Adaptive Distribution
Voltage Regulation under Frequent Topology Changes: an In-context MPC Framework*
(`../code/LLM-Based_Adaptive_Distribution_Voltage_Regula.pdf`).

## 1. The original method (grid)

Two-stage adaptive system identification + MPC:

- **State progression** `X_{t+1} = f(X_t)` where `X = [P_load, Q_load]` (topology-
  agnostic). Approximated by an **LSTM** load forecaster `Ĝ_θ̃`.
- **Topology-dependent output** `Y_i,t = g_i(X_t, U_t)` where `Y` = bus voltages,
  `U` = PV setpoints, and `i` indexes the (possibly unseen) topology. Approximated
  by a **GPT-2 in-context surrogate** `H_θ`: trained across `K_tr` topologies, it
  predicts `Y` for *any* topology given `N_y` in-context `(X,U)→Y` examples
  (Eqs. 5–6). It needs only 128 examples to adapt (0.17% of a linear model's data).
- **MPC** (Eqs. 7a–7d): receding horizon `T_h=15`, objective
  `Σ (Y−Y_ref)ᵀQ(Y−Y_ref) + UᵀRU`, with the in-context surrogate **linearized**
  around equilibrium (`∇H_θ`) to keep the QP convex.

## 2. Dynamic-transition adaptation in this repo

The computational pattern is reused, but the scientific objects are not
equated. In particular, crop biology is not the greenhouse analogue of a known
grid topology. A local transition task can in principle mix operation,
calibration, equipment, weather-response, and crop effects. The current paper
tests none of lamp replacement, equipment upgrades, ventilation-capacity changes,
or heating-capacity changes. Its experiments are lettuce-only; one Koidra
Reference record audits measured indoor-climate prediction, and a distinct
Koidra outdoor-weather file supplies exogenous forcing for the primary simulated
closed loop. Four named synthetic climatologies are used only for same-generator
seasonal sensitivity.

| Symbol | Grid meaning | CEA meaning |
|---|---|---|
| `X_t` | load injections | synthetic control state `[W, CO₂, T, H]`; measured Koidra state `[C,T,H]` |
| `U_t` | PV active/reactive setpoints | actuators `[CO₂ inj, vent, heat]` |
| `Y` | bus voltages | one-step response `x_{t+1}` (and, for constraints, `[T, RH, CO₂ppm]`) |
| topology `L` | switch statuses | hidden local transition relation `psi_t` (the latent task) |
| `g_i` | topology `i` power flow | disturbance-conditioned dynamic transition map |
| `f` (LSTM) | load-shape progression | **weather** progression `d_{t+1}=f(d_t,…)` |
| `H_θ` (GPT-2) | topology-adaptive power-flow surrogate | fixed-weight contextual transition surrogate |
| `D_i` fine-tune set | samples from topology `i` | rolling buffer of completed local transitions |
| unseen topology | never-trained switch config | non-overlapping in-distribution synthetic regime |

### Stage 1 — disturbance preview (NOT a learned forecaster by default)
Is an LSTM needed? **No.** In the grid paper the LSTM identifies the *endogenous*
load-state progression `f`. In the CEA transplant the endogenous state
(climate + crop) is already predicted by the ICL dynamics surrogate below, so the
LSTM's role is largely subsumed. What remains is the *exogenous* weather, which
is (i) best obtained from an external forecast / NWP feed, and (ii) a single
near-stationary time series with no task/regime structure for in-context learning
to exploit. So the default preview is **non-learned** (`algorithm/forecasting.py`):
`PerfectForecaster` (external / simulation-truth ± NWP-error noise) or
`PersistenceForecaster`. A learned, centered/scaled `LSTMForecaster` is available
as a sensor-only ablation through `scripts/train_weather_forecaster.py`; its
checkpoint sampling interval, architecture, source, and raw-data SHA are checked
before MPC use. Net: **one learned model by default; two only in the explicit
LSTM ablation.**

### Stage 2 — in-context surrogate
`algorithm/incontext_transformer.py` + `algorithm/icl_surrogate.py`:
a decoder-only transformer consumes an interleaved prompt
`[ξ_1,η_1,…,ξ_N,η_N, ξ_query]` where `ξ = [x,u,d]`. In both branches, `η` is a
residual around a nominal transition. The synthetic branch uses the calibrated
four-state lettuce equations. The Koidra branch uses a separate sign-constrained
three-state nominal climate model fitted only on four training teams. It predicts
`η` at every `ξ` position (Garg et al. 2022 construction; the paper's Eq. 5
objective). At deployment it conditions on a **rolling buffer of the current
greenhouse's recent tuples**, so it adapts to its present local transition task
with no weight update. The same network at zero context is the primary causal
ablation.

`ICLSurrogate.linearize(x,u,d)` returns `(A,B,E,c)` via an autograd Jacobian of
the surrogate — the CEA analogue of the paper's `∇H_θ` linearization (Eq. 7c).

### Stage 3 — MPC

**Current biological prior.** Othilie destructive harvests constrain only two
effective mean curves after the source-defined tip-burn exclusion: effective
canopy area (`c_lai`) and effective carbon gain (`c_I`). They do not identify five
physiological traits. Calibration v3 varies only `photo` and `lai`, with two
data-scaled simulation amplitudes. Respiration uses one strongly
prior-constrained global multiplier with zero regime spread; yield conversion
and extra transpiration are fixed at one with zero spread. The five-entry model
interface is not five plants, cultivars, independent traits, or a posterior.
The five formal regimes are fixed two-direction simulation scenarios. Koidra
humidity balances are a failed/weak audit and do not calibrate the synthetic
plant. Calibration v3 retains 40 of 48 treatments,
356 treatment-harvest means, and 316 adjacent intervals; grouped dry-mass RMSE is
1.5416 g/plant. Its Koidra audit uses only four training teams, excludes CVA and
Reference, contains 143 team-days, and has NRMSE 3.0896. Calibration fingerprint
is `408a4870dd1d789e06d420257661584ab92791976ceff01fa82c25d82f7727bc`;
file SHA-256 is
`c9bd2c27cd03df034bc2e360ac3a20a43f311308d0c11b43a29891a6d4c6c5e6`.
A separate 100-draw endpoint-sampling analysis resamples four individual plants
within each fixed treatment-by-harvest cell; all draws succeed. On the fixed
original treatment means, the 2.5th--97.5th percentile LAI log-RMSE, growth
log-RMSE, and dry-mass RMSE ranges are `0.33184--0.33286`,
`0.26945--0.27290`, and `1.5076--1.5295` g/plant. Treatments and source
experiments stay fixed, so these are descriptive endpoint-sampling sensitivity
ranges, not confidence intervals, cultivar/population variation, persistent
plant coefficients, or regime covariance. They neither change calibration v3
nor supply regime-generation amplitudes.

**Current hybrid target and training.** The synthetic control target is the physics
residual `x_next - f_nom(x,u,d)`, so a zero learned correction recovers the
nominal Van Henten transition exactly. The residual Jacobian is added to the
analytic nominal Jacobian. Offline trajectories mix exploration, thermostat,
deterministic-MPC, and constraint-tightened analytic-MPC policies. The last is
the code configuration `robust_mpc`, not a complete min-max or stochastic robust
formulation. The objective combines one-step,
15-step recursive-rollout, and finite-difference action-response losses; optimizer
seeds share one disjoint validation set and are selected only by validation
loss. Koidra also uses nominal-model residuals and a recursive 15-step loss, but
it has no outcomes for actions that were not executed. Its action-sensitivity
weight and action-probe fraction are therefore both zero.

**Matched online-update comparator.** `online_ridge_mpc` uses the same nominal
physics, synthetic training cache, counterfactual action-probe pairs,
normalization, 128 most recent completed transitions, weather preview, MPC
objective, constraint tightening, and two-pass optimization/fallback contract as
the learned controller. Its offline coefficient prior is fitted to every training
transition and every probe-difference equation, using the transformer's
per-probe coefficient 0.1. This matches offline information, not the complete
numerical objective: the Transformer samples probes in 25% of mini-batches and
also uses prefix and 15-step losses. The ridge penalty is chosen on synthetic
validation tasks using causal pre-update one-step error; validation probes do not
select it. Deployment updates only a small linear residual map from completed
transitions and receives no probe response, hidden regime coordinate, or future
target.

`algorithm/in_context_mpc.py`: receding-horizon QP (direct `gurobipy`). Unlike the
voltage paper's tracking objective, the CEA objective is a historical van
Henten/Tap **benchmark net value**
`Σ [dry-mass value·ΔW − resource_cost(u)]` with **soft crop-comfort constraints** (T day/night
band, RH ceiling, CO₂ ceiling; CO₂ enrichment daytime-only) and actuator box +
rate limits. Accepted configurations set `r_effort=0`; no unrelated
absolute-action regularizer is allowed to reprice CO2 or heat. Climate slack has
an explicit feasibility penalty, which is excluded from reported benchmark net
value. The controller shifts its previous action plan, rolls out a nominal
trajectory, linearizes at every horizon point, solves the LTV QP, and repeats
this real-time iteration twice. The old one-point frozen linearization remains
only as a named ablation.

## 3. Edge-deployability (why not a cloud LLM)

The paper uses a **from-scratch GPT-2 architecture** as an in-context regressor,
not a pretrained language model and not an API. We keep that: a compact
`InContextTransformer` (default d_model=128, 6 layers, 4 heads — scale to the
paper's 512/12/8 with a GPU). This runs locally on a greenhouse controller, which
is essential because CEA edge devices cannot depend on network round-trips inside
a real-time loop.

## 4. Current experiments and acceptance gates

1. **Koidra climate-only prediction:** four complete teams provide 16,701 unique
   transitions to fit the sign-constrained nominal model. The residual Transformer
   uses 250 overlapping 200-step windows at stride 50, giving 50,000 windowed
   transition appearances that cover 16,550 unique transitions. CVA selects seed
   0. Reference is used for a locked re-evaluation; earlier
   project iterations had inspected it, so the result is not pristine
   confirmation. On 2,600 one-step transitions, persistence / nominal /
   zero-context / adaptive NRMSE is
   `0.18351695 / 0.18129399 / 0.18234577 / 0.17534528`. On 169 recursive 15-step
   rollouts it is `0.61411998 / 0.62130761 / 0.63909997 / 0.55867245`.
   Adaptive aggregate error is lower, but its 15-step CO2 error is adverse:
   `0.58485` versus persistence `0.36567`. Any 13-window summary uses
   non-overlapping descriptive windows from one continuous record, not
   independent replicates. Checkpoint SHA-256 is
   `e9056ea9a981b2bbd61a06f8cf33612a62272bc173667b1e929f075d2fbbcb27`.
2. **Synthetic 15-step residual prediction:** complete in the locked v4 audit.
   Validation selected seed 2 at step 825; checkpoint SHA-256 is
   `9ebb313c9e6d3d15d48e705bd7d5541af5931b27ab8e9174f75b09be2310a7eb`.
   On 20 new parameter draws from the same generator, adaptive versus zero-context
   normalized RMSE is `0.00833 / 0.02054` at one step (59.5% lower) and
   `0.05657 / 0.11541` at 15 steps (51.0% lower). Across 960 simulated action
   probes, aggregate error is 0.18% higher with context; ventilation and T/H
   improve, whereas CO2-supply/heating and W/C worsen. Recursive rollouts insert
   no future target state. The 20 draws are simulated scenarios, not real
   cultivars, and this prediction audit is not control evidence.
3. **Primary recorded-weather closed loop:** the first 35 days of one 48-day
   Koidra outdoor-weather file are replayed across five fixed simulated regimes
   and seven controllers (35 runs). Radiation, outdoor temperature, and humidity
   are recorded; outdoor CO2 is derived from fixed 420 ppm. Crop, indoor climate,
   actions, resources, violations, and net value remain simulated. This is one
   deterministic forcing record, not five weather replicates or a measured
   greenhouse-control trial.
4. **Secondary same-generator closed loop:** the design has three synthetic
   weather seeds x five fixed regimes x seven controllers = 105 cells in 15
   weather-seed-by-regime partitions. Controllers are adaptive ICL, identical
   zero-context ICL, thermostat, the PI-like climate rule (`baseline_pid`),
   deterministic MPC, `robust_mpc`, and matched `online_ridge_mpc`. Acceptance
   requires all 105 corrected-objective rows, zero fallback/non-optimal steps,
   and hash-verified native trajectories. Historical nonzero-effort numbers are
   audit snapshots only and cannot be copied into the corrected record.
5. **Synthetic seasonal operation sensitivity:** four named synthetic profiles
   x three weather seeds x fixed regime 3 x seven controllers = 84 additional
   35-d corrected-objective runs. Acceptance requires 282,240 verified native
   controller steps, zero fallback/non-optimal steps, and all seven absolute
   controller outcomes for every season. Two operation groups may be selected
   only by the frozen seasonal ranking receipt; all three seeds remain in each
   selected group. This is not measured cross-season validation, and
   within-trajectory hours or steps are not independent replicates.

> **ARCHIVED ONLY:** GreenLight, retired cross-season protocols and earlier within-season Koidra,
> the retired Koidra `11 -> 4` loader, one-step/state-delta checkpoints, and the
> four-controller 60-run benchmark used different scientific contracts. They may
> remain in the repository for audit but cannot support the current method or
> replace the current Koidra residual result, verified synthetic-v4 audit, primary
> closed-loop result, or synthetic seasonal-sensitivity result.
