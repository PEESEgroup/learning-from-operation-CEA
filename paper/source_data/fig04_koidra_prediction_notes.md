# Figure 4 measured-prediction notes

- Panel a exposes all ten channels in the implemented Koidra predictor for the deterministic first 48 h after alignment. Rows are min-max normalized only for display; physical values and units remain in `fig04_koidra_inputs.csv`.
- Panels b--c use the locked Reference re-evaluation at `results/icl/koidra_hybrid_v2/evaluation_locked_v2/metrics.json`. Reference is one previously inspected continuous record, so the 13 non-overlapping windows are descriptive units rather than independent greenhouse replicates.
- Recursive horizons are 1, 4, 8 and 15 steps. Logged actions and weather are replayed; no future measured state is used.
- Complete one-step and 15-step channel values, including the adverse long-horizon CO2 comparison, remain in `fig04_koidra_one_step.csv`, `fig04_koidra_rollout.csv`, and Supplementary Table S5 rather than being repeated as a fourth main-text panel.
- Panel a's dense 10-channel time raster and colour ramp are the only raster image objects inside the SVG/PDF container; axes, labels, points and all other panels remain editable vectors.
- Actuator channels are documented proxies and do not identify counterfactual responses or metered resource use.
- Evaluation manifest SHA-256: `afbcdcc488d0623d546842279963f8e7a111600c5eeefda478bbfae01e0abd4e`.
- Checkpoint SHA-256: `e9056ea9a981b2bbd61a06f8cf33612a62272bc173667b1e929f075d2fbbcb27`.
