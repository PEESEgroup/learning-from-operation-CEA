# Figure 9 seasonal controller trajectories source-data notes

## Fixed design and selection rule

- all four named synthetic seasons; weather seeds 0, 1, and 2; fixed regime 3; complete 35-day horizon; Proposed, zero-context ICL-MPC, and independently commissioned Two-position control; no outcome-ranked season, seed, day, or clock-window selection.
- Source benchmark: `results/four_season/four_season_no_effort_v1_context_receipt`.
- Source CSV: `paper/source_data/fig09_seasonal_operations.csv`.
- The design contains 4 seasons x 3 weather seeds x 1 fixed regime x 3 displayed
  controllers = 36 complete 35-day trajectories (120,960 native 15-min steps).
- Proposed and zero-context use the same controller, forecast, objective,
  constraints, weather and evolving plant; their formal context lengths are
  128 and 0 completed transitions, respectively.
- The Two-position trajectories come from the independently commissioned
  relay experiment and retain the same four seasons, seeds, regime, horizon,
  plant, weather, prices and physical envelope.

## Panel construction

- Each seasonal row displays paired running-net-value effects against zero
  context and Two-position, plus absolute Proposed, zero-context, and
  Two-position CO2 and delivered-heat trajectories.
- Running net value is crop value minus cumulative historical benchmark
  resource cost at every hourly endpoint. Terminal Proposed-minus-comparator
  seed-mean gaps are printed inside the net-value panels.
- Daily CO2 and delivered heat integrate the 24 hourly mean commands in physical
  units. Lines are three-seed means and bands span the seed minimum to maximum.
- The dashed CO2 reference line is the maximum daily delivery present in this
  source file. Actuator capacity, the command rate limit and the night cap
  together bound one day's predictive-controller injection profile; the
  Two-position relay follows its independently commissioned schedule.
- Daily temperature out-of-range time is exported in this CSV as the mean of the
  hourly within-band violation rate over each crop day, expressed as a
  percentage of steps. Its 35-day cycle mean reproduces the absolute per-run
  value reported in the supplementary controller table. The channel is retained
  in the source data but is not plotted here: the absolute seasonal levels are
  shown in Figure 10's paired panel, which uses the same trajectories.
- The same axis limits are used across seasons for each metric. The paired
  net-value column and absolute resource columns retain every season and seed;
  no outcome-ranked seasonal subset is used.

## Validation and interpretation boundary

- Terminal profit closure maximum absolute error: `1.634e-13`.
- Terminal resource-cost closure maximum absolute error: `1.623e-13`.
- Native NPZ/step maximum absolute error: `1.137e-13`.
- Hourly/native aggregation maximum absolute error: `3.411e-13`.
- Maximum fallback rate and non-optimal count: `0` and
  `0`.
- These are controlled simulations under declared synthetic seasonal
  climatologies, not measured four-season greenhouse trials. Seed ranges are
  descriptive finite-design ranges, not population confidence intervals.
- Hourly, daily and 15-min values within a trajectory are repeated measures,
  not independent replicates. The benchmark economic assumptions determine the
  displayed net value.

## Artwork

- `paper/artwork/fig09_seasonal_operations.svg`
- `paper/artwork/fig09_seasonal_operations.pdf`
- `paper/artwork/fig09_seasonal_operations.png`
- `paper/artwork/fig09_seasonal_operations.tiff`

All figures are 164.5 mm wide. SVG text remains editable; PDF text uses
TrueType embedding; PNG and LZW-compressed TIFF exports are 300 and 600 dpi.
