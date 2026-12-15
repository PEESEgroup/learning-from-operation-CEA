# Figure 10 seasonal differential-operation source notes

## Figure contract

- Core conclusion: Proposed-minus-selected-predictive-comparator outcomes remain visible over the
  full four-season design, while the explicitly post-hoc Spring and Summer rows show, across
  all three seeds, how
  economic accumulation, actuator shifts, resource use and near-capacity operation produce the
  two largest seasonal-mean Proposed-minus-zero terminal net-value effects.
- Archetype: complete-design paired summary plus two matched, multi-modal descriptive operation
  rows (economic trajectory, control shift and resource/capacity boundary).
- Evidence scope: controlled simulation sensitivity across assumed seasonal climatologies; not measured four-season greenhouse validation.
- Final canvas: 164.5 mm × 190 mm; minimum text size
  7 pt; editable SVG and TrueType PDF text.

## Comparison and descriptive-selection contract

- Panel a uses the complete four seasons × three weather seeds × regime 3 paired design.
- Panels b-c show Spring and Summer because `selected_operation_groups.json` ranks them first and
  second by seasonal mean paired terminal net-value difference (Proposed minus zero-context).
  This season choice is post hoc and descriptive. All three seeds are retained; no single seed,
  day or operating interval is selected.
- The receipt ranking is independently recomputed from `runs.csv` and rejected if stale.
- The runner and merger must use `--operation-comparator icmpc_no_context`; Figure 10 rejects the
  producer defaults if that explicit override was omitted.
- Panel a uses every seed-regime cell for Proposed minus zero-context, constraint-tightened MPC
  and deterministic MPC. Panels b-c use Proposed minus zero-context across all three paired seeds
  in each displayed season.
- The panel-a temperature axis is a paired difference, not an absolute safety claim. The absolute
  Proposed mean time outside range is therefore printed above each seasonal tick, in the Proposed
  colour, so that a near-zero paired difference in a warm capacity-stress season cannot be read as
  absolute compliance; the two post-hoc descriptive rows are Spring (29.1%), Summer (64.6%), each
  computed over all three formal seeds.
- In the panels b-c resource sub-axis, open circles are single seeds and filled diamonds are the
  three-seed mean; a positive change means the Proposed controller used more of that resource than
  zero context. Each control-shift row is scaled to its own channel, so the plotted range is
  printed in every axis label.

## Time and economic definitions

- Native operation trace: 3,360 consecutive 15-minute intervals per method and cell over 35 days.
  The generator validates all 80,640 native Proposed/zero rows against the indexed compressed
  traces and NPZ files. Each control-shift curve first averages the 96 paired native command
  differences within one crop day and seed, then takes the mean across the three seeds; its band
  is the full seed minimum-to-maximum range. Commands are expressed as a percentage of declared
  capacity (CO2 1.2 mg m-2 s-1, ventilation 7.5 mm s-1, heating 150 W m-2).
- Hourly operation trace: 840 non-overlapping four-step blocks per method and cell.
  The generator validates all 20,160 Proposed/zero hourly rows. Economic curves in panels b-c
  use every hourly point from the three paired seeds; lines are seed means and bands are full seed
  ranges.
- Running net value is `crop_value_last - cumulative_sum(resource_cost_sum)`. It is a
  harvest-value-to-date diagnostic, not a stream of independent hourly profits. Its final value
  equals the benchmark terminal `profit`.
- Crop-value effect plus resource-cost contribution closes exactly to net-value effect at every
  plotted time and seed. The Spring economic arrow marks the first hourly mean
  reaching 10% of that row's signed terminal mean net-value effect, and its CO2-control arrow
  identifies the largest absolute daily three-seed mean shift. Both are defined from the full
  trace, not selected favourable windows; Summer is left unannotated rather than
  forcing a callout.
- Resource-use panels show each paired-seed Proposed-minus-zero total plus the three-seed mean.
  Near-capacity panels show all seed values and means for both Proposed and zero-context commands.
- Neither hourly points nor native commands are treated as independent replicates. No smoothing,
  interpolation or post-hoc temporal-window selection is applied.

## Source data

- `fig10_seasonal_paired_effects.csv`: all four seasons × every fixed seed-regime cell × four paired
  comparators (zero context, constraint-tightened MPC, deterministic MPC and independently
  commissioned Two-position control), including absolute and percentage differences for value,
  biomass, resources and climate violations.
- `fig10_selected_hourly_operations.csv`: all 10,080 native hourly summary records used by the two descriptive rows
  (two seasons × three seeds × two methods × 840 hours), including crop value, hourly resource
  cost, cumulative resource cost and running net value. The plotted economic components
  are recomputed by pairing Proposed and zero-context within season, seed, regime and hour.
- `fig10_selected_step_actions.csv`: all 40,320 native 15-minute action records used by the two descriptive rows
  (two seasons × three seeds × two methods × 3,360 steps), including actuator commands, climate
  violations, solver status, fallback flags and trace/NPZ hashes. Daily shifts, resource totals
  and near-capacity fractions are recomputed from these native records without selecting a day.
- The `selected_` substrings identify the two explicitly post-hoc descriptive seasons; they do not
  imply selection of a seed, day or operating interval.
- `fig10_co2_price_revaluation.csv`: trajectory-fixed arithmetic revaluation of every Proposed/zero seasonal
  cell at 1x, 2x, 5x and 10x the historical CO2 unit price. It is a sensitivity of the already
  simulated outcomes, not a price-varying controller re-optimization or equal-budget experiment.

## Integrity receipt

- Benchmark executable-source fingerprint: `1accf7a9a02766dd3fe0ff199389ff0a12e1ceb944a62698dbef85855e1132cc`.
- Expected locked execution identity: `1accf7a9a02766dd3fe0ff199389ff0a12e1ceb944a62698dbef85855e1132cc`;
  match: `True`.
- Current broad source fingerprint: `a22d7639bcfef8e07e54a1d62b4585148dbbb7b9db1a6231e745f51cc0ce4808`; exact match:
  `False`.
- The current fingerprint is audit metadata only. The figure is generated from locked inputs
  whose declared hashes are rechecked below; later repository development is not represented
  as the code that executed the accepted experiment.
- Top-level input SHA-256:
  - `manifest.json`: `87075fd9e86e5e27de33524f7ebd402defaeb8c69f3d86bccba1260ca32c9267`
  - `runs.csv`: `613f26fc7339e5883629d707b123506591da14ded33e0b90f1c213402e5d5db1`
  - `hourly_operations.csv`: `808401aaad35d5b8442a2bf53a4ba17b1c67314f1f330ab29a5964c12f9cb873`
  - `trajectory_index.csv`: `e96471bda7a3dce73d29b77ef803df57c046558b95008784265ce2adf28329b7`
  - `selected_operation_groups.json`: `67b01cbcfc37bf7c5d21af8ad1e8bf4d97b3b9560d09716e428cbef344cf093c`
- All 24 Proposed/zero operation-trajectory hashes:
  - winter / seed 0 / icmpc_default: step `9648131179035406f10d57adf1e9eb8d5c98ce952b82fabbdfc165a331adf263`, NPZ `3a57c6a9b57c4fcb65f426b74cdebc0d54bd33d7b947626431e67931484b3a64`
  - winter / seed 0 / icmpc_no_context: step `e92a4b940cd2b67b2b7ece1acda1d0637c9d0c36851976f870ee23cfcfd738c7`, NPZ `d32e5b7ddb54d488151c5037f29bd68080823f521811929643ff5362d4f81b28`
  - winter / seed 1 / icmpc_default: step `ca9e8dc1b228afeb81b4ef3cabf45318d34b0347ef221a8cd3d9c2fb5850a279`, NPZ `808f46980fb960a5cc8bc6a19c38d4f7eb1a153299ccfc9b4eec1eb041d9e304`
  - winter / seed 1 / icmpc_no_context: step `731da16cce5780616f3da435171e39e878e4faca1e233619adc6444dcaf270bd`, NPZ `8cd9b8637cb06403212472aa6d0d2d2f203faf1e1a67b5836e2d7489026adecd`
  - winter / seed 2 / icmpc_default: step `df1a0278d6c98343a722801b7329f3faabd365b9910db95f84f62a32d4e6921f`, NPZ `67d4d94445589c6cafdda5c8b038585fe4bcba3026cdbf5ceb7de4a2aeebabf2`
  - winter / seed 2 / icmpc_no_context: step `6d313eb809e72e4ddd81d95566d60734c1faee808534486490bc6ea0abab4820`, NPZ `c04643188a3946d9807f39a72f6ee22f721d02c1c43d5a992031f6cd05d9e78e`
  - spring / seed 0 / icmpc_default: step `4b48fad82364ab6275cd434b4654da281989d31a5e5bab1863026908f4282efb`, NPZ `226146a44e997c34846d0e70d8195660eb27bd55e2bbfbae2017b7a3b4a09aa4`
  - spring / seed 0 / icmpc_no_context: step `aa1f8dc96144a1cec10ac400a34109b38af89e1882ae3ef7ec48c05967928d5d`, NPZ `454be1dc938358ab380bbac1876ef5426d24fac1ecc6b8a76291828ce67d710f`
  - spring / seed 1 / icmpc_default: step `755566bec6e4c6889c21eb2d0e093b08a9fe996168a1020ac844838b7e0a6a50`, NPZ `3b79e038fd7e8a175df2ac164ae723b67998420b175995c825f3c3a2f4f52539`
  - spring / seed 1 / icmpc_no_context: step `d12b507af41e25efd444b8d844226c547b68bcec7b8dcae1fa5efb1f22fb7b65`, NPZ `2f58a9f80b901d610e6a5888a7cbf8bb2473e21508024396c6e5f3f29080e71a`
  - spring / seed 2 / icmpc_default: step `618756e9c4267e8c0135a18b10052c30b9d6605a420c2ab6adfe16df4726af30`, NPZ `53db6fad200fba07705d4b9460f69fd97271506fd4329e6d6551806707c0d657`
  - spring / seed 2 / icmpc_no_context: step `a7939aaa919e5f9a8bd7a46264b9dee0d1dad6f59274bbd7972753542e75bca3`, NPZ `6752d65807bcc36c31c60770661bbfb75a2e72636d50c7738681f559e2647c00`
  - summer / seed 0 / icmpc_default: step `d89dc70a6de95e204b445b6cb1bc52db14abb8bbbe7c41bc445bc765370c0146`, NPZ `12a40ee33f30917bd156c46d042e1ff5d6014afa5c9b7e15a48548043df518de`
  - summer / seed 0 / icmpc_no_context: step `b1c70eba7a8a5a8bc3baac50fb36a0f52a1db6f9d96602a9aca8109ffb483395`, NPZ `b76232229837e84e66374c779e8440476207b93833ec5fdfed39206bc5c77b0e`
  - summer / seed 1 / icmpc_default: step `23a1348a51e4a476815d05faf1808a8786e0fc95518a7a3eadc45688d1d8f94f`, NPZ `b36d4124ba428dbcba033b042ec944fefb1faceffcbd7070a7b82c053d64c12f`
  - summer / seed 1 / icmpc_no_context: step `7ee68e90d19d4bd8fe1037ce12878ff3131ef8796e2fee4bb80499e58882e068`, NPZ `1bb3408582fd8f458b4a0039c93dbb41bdf19448fcbe1cef0023db511063c027`
  - summer / seed 2 / icmpc_default: step `12c98dff292b7fba644564edde4a39937607a4b0f07a31eab9dfa4168cb0cbb5`, NPZ `82186c035f715911fd41bbad3456bb5bc99e4ea3866fbf18fa9c9826c5fe7347`
  - summer / seed 2 / icmpc_no_context: step `acab4c6dc256308ad9617d7550116476e461c7ae1616b0d299a867b36cb511e7`, NPZ `21f21e8db42c97780d8742fea2d35ec4391954e031155ad6027179c81b80e36b`
  - autumn / seed 0 / icmpc_default: step `a2e9c95199aed50218f7bfded8f82e277a3592f818df99f1cdef914459127d64`, NPZ `98a561a7a5cb4147fb696a23e8a6bf204c298ba969603f832970dc9e96243d5a`
  - autumn / seed 0 / icmpc_no_context: step `b68680f58faa97891942ef1715db300929b22aaa2f9219a1011f2782c9055c2d`, NPZ `16c11811fbe8868b0bacfa6c51527b78d44044e15ef3f2d122d639bf3b1f965e`
  - autumn / seed 1 / icmpc_default: step `5403c465bd68a5b914841a3a61cd339da032750272a18b4b72782d6d07f87ccf`, NPZ `27d2e1275f7747d830045b8b4ffe48a498861d4fec03dd01d5d9ef17b4d96abb`
  - autumn / seed 1 / icmpc_no_context: step `2f9ba2016bcf4b793bdd6ef1759af8caf812c50a10309b62f7d3b5b8016787d3`, NPZ `d7876a26a901b08d90edeedb4215c39f28f1b54668de738ee544cd4cc7111fbf`
  - autumn / seed 2 / icmpc_default: step `0c6ca98d9cb6e78dbf2ac96cef764dce4bd0f09bba266a4b4a9436084f4b81c4`, NPZ `9b5c369703c92a2bdbe31fd6494dbcd3d10be79a4c43ebea747b3efa554d94b8`
  - autumn / seed 2 / icmpc_no_context: step `dbc26f5bac74fdb4275e97ba770b70f3aa5037e2e8e14ccdb5f1b3c6902ff657`, NPZ `88ad8c5413c7695eea158369833571064c6c6be183d1b8e1f14953dbbb6228cd`
- Maximum absolute terminal profit error: 1.634e-13.
- Maximum absolute terminal resource-cost error: 1.623e-13.
- Maximum absolute terminal yield error: 0.000e+00.
- Maximum NPZ-to-step value error: 1.137e-13.
- Maximum hourly-to-step aggregation error: 3.411e-13.
- Maximum full-design `viol_T` trace-to-run error: 7.105e-15.
- Maximum full-design fallback trace-to-run error: 0.000e+00.
- Maximum full-design non-optimal trace-to-run error:
  0.000e+00.
- Maximum observed fallback rate across all 84 formal cells:
  0%.
- Maximum observed solver non-optimal rate across all 84 formal cells:
  0%.
- Every formal-run NPZ and compressed step trace matched its declared SHA-256 before plotting.

## Export bundle

  - `fig10_seasonal_differential_operations.svg`
  - `fig10_seasonal_differential_operations.pdf`
  - `fig10_seasonal_differential_operations.png`
  - `fig10_seasonal_differential_operations.tiff`
- PNG resolution: 300 dpi. TIFF resolution: 600 dpi with LZW compression.
- SVG contains editable text nodes; vector/raster exports retain the declared
  164.5-mm manuscript width.

## Interpretation boundary

These are controlled simulations under named synthetic seasonal climatologies, not measured
four-season greenhouse trials and not measured cross-season validation. The seasonal weather
drivers come from the declared same-generator assumptions. Panel a contains the complete
four-season design; panels b-c are transparently post-hoc descriptive views of the two highest
seasonal-mean effects. Seed
dispersion is descriptive, and neither hourly nor native-step values are independent replicates.
The net-value curves reflect the benchmark price and resource-cost assumptions rather than an
equal-resource causal comparison.
