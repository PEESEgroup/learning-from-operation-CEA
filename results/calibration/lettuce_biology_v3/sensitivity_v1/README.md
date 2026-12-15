# Othilie calibration sensitivity v1

This directory is a read-only sensitivity analysis around the pinned
`lettuce_biology_v3/calibration.json` artifact. It does not replace or modify
that artifact and is not consumed by surrogate training or regime generation.

Protocol: independently resample four individual plants with replacement inside
each of the 356 retained treatment-by-harvest cells, then refit the existing LAI
and effective-carbon-gain mean curves. This run requested 100
draws and completed 100 successfully with seed
20260713.

Interpretation: the CSV percentile envelopes are descriptive calibration
sensitivity conditional on the fixed treatments and four sequential source
experiments. They are not population confidence intervals, cultivar variance,
or a new regime covariance. `loeo_reference.csv` reproduces the already pinned
grouped leave-one-experiment-out result; LOEO was not repeated in every draw.

Files:

- `summary.json`: protocol, provenance hashes, limitations, and compact results.
- `bootstrap_draws.csv`: one row per successful resampling draw.
- `curve_knot_envelopes.csv`: descriptive percentile envelopes at six stage knots.
- `metric_envelopes.csv`: descriptive ranges for fit and fixed-original-mean errors.
- `loeo_reference.csv`: existing calibration-v3 grouped batch check.
- `failures.csv`: failed draws, if any.
- `manifest.json`: SHA-256 hashes for the result files.
