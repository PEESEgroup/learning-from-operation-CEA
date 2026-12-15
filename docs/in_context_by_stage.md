# What "in context" means during a lettuce cycle

The model does not receive a categorical crop-stage label. For the synthetic
lettuce model, relative progress is continuous:

`s = clip(t / 29 days, 0, 1)`.

The 29-day clock comes from the Othilie source data. In a 35-day control run,
days 29--35 hold the day-29 endpoint values; they are not fitted senescence or a
silent stretch of the measured growth cycle.

## What changes in calibration v3

The model interface stores five crop multipliers, but only two vary between
simulation regimes:

| Multiplier | Stage behavior | Between-regime behavior |
|---|---|---|
| effective carbon gain (`photo`) | Othilie-constrained mean curve | nonzero data-scaled simulation spread |
| effective canopy area (`lai`) | Othilie-constrained mean curve | nonzero data-scaled simulation spread |
| respiration (`resp`) | one strongly prior-constrained global curve | exactly zero spread |
| dry-matter conversion (`yield`) | fixed at one | exactly zero spread |
| extra transpiration | fixed at one | exactly zero spread |

Thus the synthetic latent coordinate is two-dimensional. The five formal
benchmark regimes are fixed simulation scenarios along `photo` and `lai`; they
are not five plants, cultivars, or biological replicates. The two amplitudes are
scaled from fit diagnostics, not estimated as a cultivar/population posterior or
confidence interval.

## Context supplied to the synthetic model

At time `j`, the input is

`xi_j = [W_j, C_j, T_j, H_j, uCO2_j, uvent_j, uheat_j, I_j, Cout_j, Tout_j, Hout_j]`.

The label is the residual around the nominal calibrated transition:

`eta_j = x_(j+1) - f_nom(x_j, u_j, d_j)`.

All values are centered and scaled with training-only statistics. The current
query contains the current state, candidate action, and disturbance, but no day,
stage, cultivar ID, hidden regime coordinate, or future target. The Transformer
can therefore adapt only from completed local transitions. The first prediction
has no context; after 24 hours it has 96 transitions; after 32 hours the rolling
buffer reaches its 128-transition limit.

## Measured Koidra context is different

Koidra 2022.1 contains one named cultivar, Lugano. Its six teams are greenhouse
compartments and control strategies, not six cultivars. Sparse destructive crop
weights remain audit metadata and are not interpolated into a 15-minute state.
The measured climate contract is

`[C,T,H,u_proxy(3),weather(4)] -> [C_next,T_next,H_next]`.

The Koidra checkpoint therefore supports climate-prediction auditing only and
cannot drive the four-state biomass MPC. Its stored progress value is only a
time index for audit and plotting, not an observed plant stage.

## Fair adaptation comparison and evidence limit

The primary comparison is the same trained Transformer with `n_context=128`
versus `n_context=0`, on the same samples and with identical weights,
normalization, nominal physics, and disturbances. Turning crop evolution off
changes the plant and is not the no-context control.

The earlier measured dry-weight-threshold/stage experiment is archived because
it used a different protocol. Its numbers are not current evidence. Present
results do not isolate biological evolution from time, weather, operation, or
compartment effects, and they do not establish cultivar or cross-season
generalization.
