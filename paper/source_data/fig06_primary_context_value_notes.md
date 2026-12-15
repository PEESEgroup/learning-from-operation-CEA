# Fig. 6 primary CEA operating-value source notes

## Figure contract

- Core conclusion: under one fixed recorded Koidra outdoor-weather replay, completed-transition
  ICL-MPC raises crop-cycle benchmark value against the identical zero-context ablation, matched
  online ridge, and independently commissioned Two-position control in all five fixed regimes;
  relative to Two-position control, it preserves mean dry biomass while reducing heat, purchased
  CO2, resource cost, and climate-band violations.
- Archetype: quantitative grid with one hero paired-value panel and two CEA operating panels.
- Hero evidence: panel a retains every fixed regime for all three declared comparisons.
- Validation evidence: panel b retains production and physical inputs, while panel c retains
  absolute temperature, relative-humidity and CO2 out-of-range time for Proposed and
  Two-position control in every regime.
- Backend: Python/matplotlib only.
- Final canvas: 164.5 mm x 84.0 mm; editable SVG text;
  minimum declared text size 7.0 pt.

## Evidence boundary and design

- Primary input: `results/benchmarks/koidra_weather_no_effort_v1`.
- The manifest describes one fixed measured Koidra outdoor-weather replay crossed with five fixed
  simulated biological regimes. Indoor climate, crop growth, actions, resources and closed-loop
  outcomes are simulated; this is not a five-weather-record or real-greenhouse control trial.
- Two-position control is the value-tuned commissioning selected on a separate four-season tuning
  design before its primary Koidra replay was read. The public name does not expose its internal
  configuration label.
- The implementation seed is fixed at 0 and is not treated as weather replication. Points are
  fixed design cells. Means are arithmetic summaries; no confidence interval, hypothesis test or
  population inference is reported.
- The frozen benchmark contains 35 rows = seven formal controllers x five regimes, 117,600 native
  15-min steps, status `ok` throughout, zero logged fallback actions and zero non-optimal solver
  steps.
- The commissioned Two-position replay adds five accepted 35-d cells at the same 15-min control
  interval, with status `ok`, zero fallback actions and zero non-optimal solver steps.
- The manifest and every current replay config agree on the corrected scalar economic objective
  with `r_effort=0`. Proposed and zero context share the same transformer checkpoint; Proposed and
  online ridge share the declared horizon, forecast, profit objective, linearization and robust
  state margin. The comparators differ in their declared adaptation model, not in weather replay.
- The complete public controller rankings remain in the supplementary tables. Figure 6 combines
  the pre-specified context estimand with the separately commissioned traditional-control
  comparison; the latter is not presented as an additional pre-specified ablation.

## Panel definitions

- Panel a: terminal net-value difference, Proposed minus comparator, in each regime.
- Panel b: Proposed-minus-Two-position relative changes in dry biomass, benchmark resource cost,
  delivered heat and purchased CO2. Small points retain each regime; diamonds show the ratio of
  the absolute arithmetic means.
- Panel c: absolute percentages of native 15-min steps outside each common climate guardrail for
  Proposed and Two-position control. Small points retain each regime and large markers are means.
- No error bar is drawn because the five regimes are fixed design cells rather than a sampled
  biological population.

## Fixed-design results

### Net value

- Proposed minus Zero context: mean +0.1534 Hfl m^-2; range +0.1097 to +0.1948; positive in 5/5 fixed regimes.
- Proposed minus Online ridge MPC: mean +0.0735 Hfl m^-2; range +0.0178 to +0.1469; positive in 5/5 fixed regimes.
- Proposed minus Two-position control: mean +0.1760 Hfl m^-2; range +0.1294 to +0.2177; positive in 5/5 fixed regimes.

### Proposed relative to Two-position control

- Dry biomass: mean difference -0.125 g m^-2
  (-0.04% of the Two-position mean).
- Resource cost: mean difference -0.1780
  Hfl m^-2 (-17.08%).
- Delivered heat: mean difference -1.771
  kWh m^-2 (-6.78%).
- Purchased CO2: mean difference -0.3274
  kg m^-2 (-30.87%).

### Mean absolute guardrails across the same five regimes

- Temperature out of range: Proposed 0.00000%,
  Two-position 27.67857%.
- Relative humidity out of range: Proposed 0.02976%,
  Two-position 14.61310%.
- CO2 out of range: Proposed 0.01786%,
  Two-position 10.89881%.

## Source data

- `fig06_primary_context_value_paired_cells.csv`: 15 plotted paired rows = one primary metric x three comparators
  x five regimes, including absolute endpoints and native and relative paired differences.
- `fig06_primary_context_value_operational_outcomes.csv`: 20 plotted rows = four CEA production/resource metrics x
  five regimes, retaining absolute endpoints and relative changes.
- `fig06_primary_context_value_guardrails.csv`: 30 plotted guardrail rows = three guardrails x two methods x
  five regimes, in absolute percentages of native 15-min steps.

## Integrity receipt

- Input SHA-256: `{"manifest.json": "e09385ef40141fe6631184033e505c01ec9d63c1dbe20e00317dec8328268e3d", "native_trace_manifest.csv": "1259dbd1586f120b5c8df5db1e6fdbf9cfc3306132cae07bb1b2e5b932ebf838", "runs.csv": "45e34f682c046b204cfbe8443f26bbdfdfe6b563083548babac87260fd89da6b", "two_position_manifest.json": "7bbcfe96001d4423e51d533e2237ec190e5e347a9f8bf9570869b577bf9c21d9", "two_position_primary_runs.csv": "4d7e69559ac12b7622a7b8bd8b14d9c415d6aa6f349426db788d2ab8c5cd9449", "two_position_selection.json": "0ffe95427dffb4a753118734ccc45969a4bf7430e10ca10531b6492bcb5d3bda"}`.
- Manifest final identity: `2458db2a96f5e9e6f792e712a4c1aa492d78909b889bfa0d0914242b6a576289`.
- Manifest formal-comparison contract: `2325cf32b92d78ad15939037990e252849a15129ab4d5ddc1ed09706b52cf801`.
- Validated current replay-config hashes: `{"configs/koidra_weather_benchmark/ablation_no_context.yaml": "b1f979e37b7719c339ce35ade9144a2ef113a1240a20a7641908e858c69de021", "configs/koidra_weather_benchmark/baseline_pid.yaml": "7ad94d8acb584fa72a7f5cd541104197f645e622939bce80b81606b72513d30f", "configs/koidra_weather_benchmark/baseline_thermostat.yaml": "9d6bc527eea6b8d5caff8d4c9e98bdf131e904eae859feee1cd3c3546fe66697", "configs/koidra_weather_benchmark/det_mpc.yaml": "c42c6f2f6cae1cce134421e37e5fcadc5a9719917c996987dad9fe08bf3b08eb", "configs/koidra_weather_benchmark/experiment_default.yaml": "79213461e0824283db44995cec9935bb035b9beb480f701a1a0af23b8dba382d", "configs/koidra_weather_benchmark/online_ridge_mpc.yaml": "146f8f8fe0ec1db8c7ff2a583330fb3748e8a09c7e8829f0c9c4fc4a347cdff9", "configs/koidra_weather_benchmark/robust_mpc.yaml": "f21e354973632fca06dfb5a76ab131f568aa25b24cf125a9a1986bc963a373c9"}`.
- Figure-generator SHA-256: `2efaf0ff2cd2dad1148ffdb187c4fe008c9302cb5bdd62c5b7da2b234502a878`.
- Output SHA-256: `{"paper/artwork/fig06_primary_context_value.pdf": "7baa756543015a31e5f1bacf3d63a95e4bd376c026d388983a712888b30f21ba", "paper/artwork/fig06_primary_context_value.png": "5218727d9104da7c13b6d321a3cd42768826c8f215ac17cf4d5c8245580fe675", "paper/artwork/fig06_primary_context_value.svg": "2fb40e364ac20b64a596239de07c508bec077e8b362ed5768be402ac354ec24a", "paper/artwork/fig06_primary_context_value.tiff": "53a3f082f75ba2ce04a29bbedfd1044bbe00322abf20f97f5936ea3e4eb32404", "paper/source_data/fig06_primary_context_value_guardrails.csv": "050882915b7563050e827a5ef2114c6f3613ee7fb515973b421d5cdf641d2b11", "paper/source_data/fig06_primary_context_value_operational_outcomes.csv": "af19b1a2783974550fad40924557506f13f7938f447be02c19be988e625a7cb5", "paper/source_data/fig06_primary_context_value_paired_cells.csv": "7e40edef3278db9a3cd5480ea8057d9cb28226d3d30d57b5157bf81f9ec78247"}`.

## Export QA

- SVG size: 164.500 mm x 84.000 mm.
- SVG editable text nodes: 52.
- PNG pixels: 1942 x 992 at 300 dpi.
- TIFF pixels: 3885 x 1984 at 600 dpi;
  compression code 5 (LZW).
- No raster, microscopy, photographic or locally contrast-adjusted scientific image is used.
