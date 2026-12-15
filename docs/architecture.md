# Code architecture

```
                         configs/*.yaml  (the agent-editable control surface)
                                │  ExperimentConfig
                                ▼
                       experiments/runner.run()
             ┌──────────────────┼───────────────────────────┐
             ▼                  ▼                           ▼
     modeling.GreenhouseEnv   algorithm controller     experiments.metrics
   ┌─────────┴─────────┐    ┌──────┴─────────┐               │
   │ VanHentenModel    │    │ InContextMPC   │               ▼
   │ BiologicalRegime  │◄───┤  ├ forecaster  │        experiments.registry
   │ SyntheticWeather  │    │  └ linearizer ─┼── ICLSurrogate (learned)
   │ EnergyEconomics   │    │                │   └ InContextTransformer
   └───────────────────┘    │                └── AnalyticLinearizer (oracle)
             │                                     │
             └──────────── plotting.figures ◄──────┘  → figures/<id>/
```

## Layers

- **modeling/** — the plant. Pure numpy; no torch/gurobipy. `GreenhouseEnv` is the
  reset/step simulator coupling dynamics + weather + biological regime + economics.
- **algorithm/** — the controller. `InContextMPC` consumes a *forecaster* and a
  *linearizer* (pluggable surrogate). The learned surrogate is the in-context
  transformer. The matched online comparator is an online ridge residual
  linearizer whose offline prior uses the same cached training transitions and
  action-probe pairs as the Transformer; its deployment update uses completed
  transitions only. Analytic linearizers support nominal, constraint-tightened, and
  explicitly privileged diagnostic configurations.
- **experiments/** — orchestration + reproducible records; KPIs; registry.
- **plotting/** — pure functions from arrays → figures.
- **common/** — params (cited), config dataclasses, seeding, logging.

## Key interfaces (keep stable)

```python
# controller
controller.act(y, env) -> u                      # np.ndarray shape (3,)
# surrogate / linearizer
lin.predict(x, u, d)   -> x_next                  # np.ndarray shape (4,)
lin.linearize(x, u, d) -> (A, B, E, c)            # (4,4),(4,3),(4,4),(4,)
# forecaster
fc.forecast(history, horizon) -> d_hat            # np.ndarray (horizon, 4)
```

## Extending

- New controller → add a class with `.act(y, env)` and a `controller.kind` branch
  in `experiments/runner.build_controller`.
- New surrogate (e.g. PINN) → implement `predict`/`linearize`; drop into the MPC.
- New plant model → subclass/replace `VanHentenModel`; keep the state layout or
  update the output map + constraints together.

Unimplemented config choices must raise `NotImplementedError`; they must not
fall through to a different controller or plant. Learned checkpoints are
validated against architecture, context capacity, and sampling interval before
rollout.

## Current formal comparison

The closed-loop controller is a single scalar penalized economic program, not a
Pareto multi-objective solver. Absolute action effort is disabled
(`r_effort=0`); CO2 and delivered heat enter only through the declared economic
coefficients, climate slack has an explicit feasibility penalty, and actuator
rate limits regularize move-to-move changes. Evaluation remains multi-criteria:
benchmark net value is pre-specified as the primary economic endpoint, while dry
biomass, CO2, heat, resource cost, and climate-envelope violations are reported
separately without a post-hoc aggregate rank.

All formal designs use the same seven controllers: adaptive ICL, the same
network with zero context, thermostat, the PI-like climate rule (configuration
key `baseline_pid`), deterministic MPC, constraint-tightened analytic MPC
(`robust_mpc`), and matched `online_ridge_mpc`. The primary design is one
deterministic 35-d Koidra recorded-outdoor-weather replay x five fixed simulated
regimes (35 runs). A three-weather-seed x five-regime design (105 runs) and a
four-climatology x three-seed x fixed-regime design (84 runs) are secondary
same-generator sensitivities. No result is accepted until every cell passes the
corrected-objective, calibration-v3, synthetic-v4, online-ridge, native-trace,
solver, and provenance gates.
