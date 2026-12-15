# CEA model synthesis — taking the best from each paper

This document records *why* the unified model is built the way it is, mapping
each design choice to the source paper it was drawn from. Sources are in
`../CEA/paper/`; the review paper is the taxonomy backbone.

## The papers

| # | Paper | Venue | Best contribution reused here |
|---|---|---|---|
| P1 | AI framework: **PINN + predictive control** for food production | Applied Energy 348 (2023) | Physics-informed surrogate idea; adaptive-linearization → robust MPC pipeline; 21-state tomato-greenhouse ODEs |
| P2 | **AI-enabled cyber-physical-biological** systems, plant factory | Applied Energy 356 (2024) | **Profit objective** `min Σcᵢuᵢ − k·Σx_crop`; LED→canopy coupling; Farquhar photosynthesis tying light to biomass |
| P3 | Energy-efficient greenhouse, **learning-based MPC via Gaussian process** | Applied Energy 391 (2025) | **Fully-valued** 3-state (T,H,CO₂) climate model + Stanghellini transpiration (Table 1); GP-on-residual learning-MPC recipe |
| P4 | **PV-integrated indoor farming**, US cities | Applied Energy 399 (2025) | 24-state linearized SSM harness; **environmental KPI equations** (carbon intensity, N₂O, light pollution); PV-offset energy story |
| P5 | **Cyber-physical-biological system** in CEA (review) | Energy 325 (2025) | The **CPBS three-layer framework**; the "closed-loop RL-RMPC" and "PiNN surrogate" future directions; biology-as-model-mismatch framing |
| P6 | Renewable-powered **semi-closed greenhouse**, MPC+ML | Renew. Sust. Energy Rev. 168 (2022) | Multi-node thermal model (cover/mat/tray/floor/soil); **k-means+PCA+KDE** disjunctive uncertainty sets |
| P7 | Multi-zone building control, **data-driven robust MPC** under disjunctive uncertainty | Adv. Applied Energy 9 (2023) | The concrete **robust-MPC-with-affine-feedback** QP; the robustness ladder CEMPC < box < KDE < KM-KDE |

## What we adopted, and from where

**Integrated plant model → van Henten (1994) 4-state benchmark.**
The You-group papers each carry rich but *partly un-tabulated* models (P1/P2 crop
coefficients live in cited theses; P6 heat-transfer coefficients are un-valued).
For a reproducible control testbed we use a **latent-heat-augmented van Henten
lettuce greenhouse testbed**, whose benchmark skeleton is fully specified and couples crop growth to the three
climate states under the same three actuators, and is *the* standard CEA control
benchmark. It plays the role of P3's "3-state climate model" but with an explicit
**biomass state**, which is needed to connect climate control to crop growth.
→ `modeling/van_henten.py`

**Transpiration/humidity fidelity → Stanghellini (P3, Kim & You 2025, Table 1).**
The lumped van Henten transpiration term is fine for control; when richer latent-
heat/humidity dynamics are needed, P3's Stanghellini formulation with *valued*
coefficients is available as a drop-in.
→ `modeling/transpiration.py`

**Objective → historical benchmark net value.**
The van Henten/Tap objective values modeled lettuce dry mass and charges heating
and CO2 using historical Dutch-guilder coefficients. It is a controlled
comparison score, not current commercial profit. Physical heating kWh and CO2
kg are reported separately.
→ `modeling/energy.py`, `algorithm/in_context_mpc.py`

**Robustness → bounded state-error propagation (first rung toward P6/P7).**
`robust_mpc` propagates a configured additive state-error box through `|A|` and
tightens temperature, RH, CO2, and non-negativity constraints at every horizon
step. The k-means + PCA/KDE disjunctive set remains a higher-fidelity follow-up;
it is not implied by the current `analytic_robust` label.
→ `algorithm/in_context_mpc.py`, `configs/robust_mpc.yaml`

**Real-data-informed simulation prior; biology is not independently identified.**
The review (P5) repeatedly frames the open problem as *model mismatch under
changing biology* and calls for **online adaptivity without retraining**. That is
one candidate use of in-context learning. We encode time-varying crop coupling
as a calibrated-simulation prior for controlled testing. Othilie leaf area and
dry-mass treatment data constrain the mean effective-canopy and carbon-gain
curves after excluding the eight excessive-tip-burn treatments specified by the
source paper. Four leave-one-experiment-out folds check sensitivity to source
batch, but those folds are not independent facilities or cultivars. Koidra
humidity balances provide only a failed/weak consistency audit: normalized
error remains high, and a regularized stage curve does not improve on its shaped
diagnostic baseline once compartment effects are refit. The generator therefore
keeps the extra transpiration multiplier at one; biomass and the Othilie-based
effective canopy coefficient already provide stage dependence.
Respiration is held close to its literature value as one global multiplier and
has zero cross-regime spread. Yield conversion and extra transpiration are fixed
at one with zero spread because the available data cannot identify those effects.
Calibration v3 therefore varies only effective carbon gain (`photo`) and canopy
area (`lai`). Their two simulation amplitudes are scaled from fit diagnostics
without clipping. This rank-two stress design is not a posterior, a cultivar or
plant-population covariance, or five biological replicates. Van Henten has no root-zone-temperature state, so the
retained Othilie root-temperature response is averaged into model discrepancy.
The source 29-day stage clock is preserved; days 29--35 of the benchmark hold
the endpoint multipliers and are not fitted senescence.
→ `modeling/crop_evolution.py`

## The unified state-space

```
state        x = [ W ,  C_CO2 ,  T ,  H ]          (kg/m², kg/m³, °C, kg/m³)
control      u = [ u_CO2 , u_vent , u_heat ]        (mg/m²/s, mm/s, W/m²)
disturbance  d = [ I , C_out , T_out , H_out ]      (W/m², kg/m³, °C, kg/m³)
output       y = [ W_g , CO2_ppm , T , RH ]         (g/m², ppm, °C, %)
regime       θ      (synthetic task parameter)     → time-varying crop multipliers
```

Dynamics: van Henten photosynthesis/respiration (biomass), CO₂ mass balance,
lumped thermal balance, and canopy-transpiration humidity balance, integrated
with **RK4 at 15-min steps**. The model interface exposes five named multiplier
slots `{photo, LAI, respiration, yield, transpiration}`, but the calibration's
effective latent dimension is two. Only `photo` and `LAI` are modulated by the
synthetic task parameter `θ`; respiration is one fixed global curve, while yield and
extra transpiration are fixed at one. Train and evaluation tasks remain
same-generator simulation, not cultivar/OOD evidence. The five formal benchmark
regimes are fixed scenarios along the two active coordinates, not five plants,
cultivars, or replicates.

The extra `transpiration` multiplier scales canopy vapour flux
`c_trans_mass`, but calibration v3 fixes it at one in every regime. Humidity and
temperature still couple through physical canopy transpiration and latent-heat
cooling (`-L·evap` in `dT`); regime differences enter through the active
`photo`/`LAI` directions and the resulting crop state, not an independently
varied transpiration coefficient. The latent term is an explicit extension and
was not re-calibrated as the unchanged canonical model. The structural
coefficient `c_trans_q` remains a fixed aggregate non-ventilation heat-loss
property.

## Measured-transition contract

Koidra climate, realised actuator status, and weather are aligned into measured
15-minute climate transitions with the strict 10-to-3 contract
`[C,T,H,u_proxy(3),weather(4)] -> [C_next,T_next,H_next]`. Sparse destructive
crop weight is retained only as timestamped audit metadata; crop weight and
density are not model inputs or targets. Actions use the documented
`koidra_proxy_v1` mapping described in [`../data/README.md`](../data/README.md).
The climate-only checkpoint is rejected by the four-state biomass MPC.
