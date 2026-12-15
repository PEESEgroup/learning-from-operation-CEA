Suggested caption

Fig. 4 | Measured lettuce data used to anchor crop-response variation. a, Effective canopy-area multipliers computed from measured leaf area divided by total dry mass for 356 treatment-by-harvest means (four destructively sampled plants per mean); the line is the fitted stage-dependent mean and the light band is the descriptive range from 100 within-cell four-plant resampling refits. Eight published severe tip-burn treatments were excluded as complete treatments, leaving 40 treatments. b, End dry mass predicted from one destructive-harvest cohort mean to the next versus the observed mean of a different cohort (316 adjacent intervals). The dashed line denotes identity; colours and marker shapes denote four source experiment batches. c, Leave-one-experiment-out errors for each held-out sequential batch and the pooled out-of-fold prediction. The band in a summarizes endpoint-sampling sensitivity; the points in c are grouped holdout results. Neither is a population confidence interval, and the four batches are not independent greenhouses, cultivars, or population replicates. Source data are provided as CSV files.

Risk and interpretation notes

- Panels a and b show the retained Othilie fit data; panel c is the grouped out-of-fold check.
- The light band in panel a is the descriptive 2.5th--97.5th percentile range from 100 nonparametric refits that resample four plants within each fixed treatment-by-harvest cell. It is not a confidence interval or plant-population distribution.
- Adjacent harvests are different destructive cohorts, not repeated measurements on the same plants.
- Root-zone temperature is not a state of the Van Henten model, so retained root-temperature effects are absorbed into effective curves and model discrepancy.
- The four leave-one-experiment-out folds are sequential batches with partly confounded factor ranges; no confidence interval or independent-greenhouse claim is made.
- The Koidra humidity balance used to audit the calibration uses only the four predictor-training teams; CVA and Reference are excluded. It is not a physiological transpiration calibration, and the generator mean remains fixed at one.
- Developmental progress uses the 29-day Othilie clock. Endpoint holding beyond day 29 is not fitted senescence or continued development.

Reproduction and QA

- Command: `.venv\Scripts\python.exe paper\make_figures.py --only calibration`
- Othilie source DOI: `10.3389/fpls.2020.592171`
- Calibration fingerprint: `408a4870dd1d789e06d420257661584ab92791976ceff01fa82c25d82f7727bc`
- Within-cell sensitivity manifest: `results/calibration/lettuce_biology_v3/sensitivity_v1/manifest.json` (SHA-256 `e1fca839bdc6e29532a326fa8488dd6e0dfec15f8c1abcce1bf9c548312096ba`).
- Raw workbook SHA-256: `dd947d6a0859a2ec1e2457da8130416e3b7cf950468ae78339fa2849b00fafe6`
- Designed size: 178 mm by 104 mm; editable SVG/PDF plus 300-dpi PNG and 600-dpi LZW TIFF.
- All quantitative panel inputs and treatment exclusions are written to `paper/source_data/fig03_calibration_*.csv`.
