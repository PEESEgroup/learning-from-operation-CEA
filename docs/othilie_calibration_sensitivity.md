# Othilie calibration sensitivity v1

`scripts/analyze_othilie_calibration_sensitivity.py` measures how the four
individual destructive samples in each retained Othilie treatment-by-harvest
cell affect the fitted effective-canopy-area and effective-carbon-gain mean
curves. It is a side analysis: it reads and verifies
`results/calibration/lettuce_biology_v3/calibration.json` but never changes it,
and its output is not read by surrogate training or regime generation.

Run the pinned protocol from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\analyze_othilie_calibration_sensitivity.py `
  --draws 100 `
  --seed 20260713 `
  --run-note "100 draws selected after a 9.44 s/draw warm-start timing pilot; descriptive sensitivity only"
```

The script samples four plants with replacement independently inside every
retained treatment-by-harvest cell, rebuilds the cell means, and calls the same
LAI and effective-carbon-gain fitting functions used by calibration-v3. A
fixed seed and one spawned random sequence per draw make the first draws stable
if the requested draw count changes. Before starting, the current source and
code must reproduce the pinned calibration-v3 mean curves at absolute tolerance
`1e-12`.

Outputs are written under
`results/calibration/lettuce_biology_v3/sensitivity_v1/`. `summary.json` records
the source workbook SHA-256, calibration JSON SHA-256 and fingerprint, relevant
code-bundle SHA-256, repository commit and dirty flag, environment versions,
seed, runtime, requested/successful/failed draws, and interpretation limits.
CSV files contain draw-level values, six-knot percentile envelopes, metric
envelopes, failures, and the existing grouped leave-one-experiment-out result.
A manifest hashes every result file.

The script refuses a non-empty output directory by default. A deliberate rerun
must use `--allow-overwrite`; even then, replacement is allowed only when every
existing entry belongs to the known sensitivity-v1 result file set. The prior
summary hash and run metadata are recorded in the replacement summary. Unknown
files are never deleted or silently mixed into a formal result.

The 2.5%, 50%, and 97.5% bootstrap percentiles are **descriptive calibration
sensitivity, not confidence intervals**. Treatments and the four sequential
experiments remain fixed; experimental batches are partly confounded with
factor ranges; and each plant is observed only once. The output therefore does
not identify persistent plant coefficients, cultivar variability, respiration,
conversion yield, transpiration, cross-process covariance, or a regime
distribution. In particular, no bootstrap quantity is copied into
`latent_covariance`.

The overwrite guard was added after the
formal run, so its result summary retains the exact pre-guard computational
code-bundle SHA. The guard changes output handling only, not sampling, fitting,
or summary calculations.
