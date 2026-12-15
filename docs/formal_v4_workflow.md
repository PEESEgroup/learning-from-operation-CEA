# Formal corrected-objective evaluation workflow

Run every command below from the repository root with the same `.venv` used for
tests.  Do not edit Python sources, the seven YAML files, the calibration, or
learned artifacts after the formal benchmark partitions have started.

Historical closed-loop records generated with `r_effort=1e-3` are superseded.
The accepted controller is a scalar penalized economic QP with `r_effort=0`;
CO2 and delivered heat are priced only through the declared economic
coefficients. Run the objective/configuration guards before launching any formal
partition:

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_mechanism_variants.py `
  tests\test_semantic_config_contract.py `
  tests\test_koidra_weather_benchmark.py
```

The frozen surrogate and online-ridge artifacts predate this objective
correction and are intentionally held fixed. The formal reruns isolate the QP
change; they are not end-to-end retraining under the corrected objective.

## 1. Training invocation and immutable selection manifest

The active paper run was launched with batch size 16:

```powershell
.\.venv\Scripts\python.exe scripts\train_surrogate.py `
  --config configs\experiment_hybrid_v4_training.yaml `
  --seeds 0-2 `
  --out results\icl_hybrid_v4 `
  --device cuda `
  --batch 16
```

`training_metadata.batch_size` in every seed checkpoint is the authoritative
record of this command-line-only choice.  Wait until both the launcher and its
child Python process have exited.  Then independently recheck seed selection and
checkpoint byte identity:

```powershell
.\.venv\Scripts\python.exe -m algorithm.train_icl `
  --finalize-manifest results\icl_hybrid_v4
```

This command may update only `training_manifest.json`; it does not change a
checkpoint.  Run it before fitting online ridge, because the ridge artifact is
bound to the finalized manifest bytes.

## 2. Locked same-generator prediction evaluation

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_surrogate.py `
  --config configs\experiment_hybrid_v4_training.yaml `
  --n_regimes 20 `
  --n_steps 256 `
  --out results\icl_hybrid_v4\evaluation_locked_v1
```

Do not pass `--allow-overwrite` for the formal run.  A non-empty output directory
must be treated as an already opened evaluation and given a new versioned path.

## 3. Probe-matched online-ridge comparator

```powershell
.\.venv\Scripts\python.exe scripts\fit_online_ridge_baseline.py
```

The defaults bind the ridge NPZ to the v4 policy cache, calibration v3, the
validation-selected transformer, and its finalized manifest.  The public loader
rechecks all four SHA-256 values before reporting success.

The offline ridge prior uses every synthetic training transition and every
counterfactual probe-difference equation from that shared cache, with per-probe
weight 0.1. This matches the transformer's offline information, not its model
capacity or complete numerical objective. Ridge strength is selected only by
causal pre-update error on ordinary validation transitions; validation probes do
not select it, and no probe response or future target is available at deployment.

## 4. Seven-controller one-cell smoke check

This is a wiring check, not formal evidence and must not be sent to the strict
merge command:

```powershell
.\.venv\Scripts\python.exe scripts\run_35day_benchmark.py `
  --seeds 0 `
  --regime-idxs 0 `
  --full-seeds 0-2 `
  --full-regime-idxs 0-4 `
  --horizon-days 0.02 `
  --batch-id hybrid-v4-smoke `
  --summary-dir results\benchmarks\hybrid_v4_smoke `
  --fail-on-missing-checkpoint
```

It must produce seven `status=ok` rows, with zero fallback and non-optimal-solver
counts.

## 5. Formal 15-partition launch

Each process runs all seven controllers for exactly one weather-seed/regime
cell.  Gurobi is already limited to one thread per QP; the environment variables
also prevent nested numerical-library oversubscription.

```powershell
$repo = (Get-Location).Path
$py = Join-Path $repo '.venv\Scripts\python.exe'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$batch = "no-effort-v1-$stamp"
$partRoot = "results/benchmarks/35day_no_effort_v1_parts_$stamp"
$logRoot = Join-Path $repo "$partRoot/logs"
New-Item -ItemType Directory -Force $logRoot | Out-Null

$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

$jobs = @()
foreach ($seed in 0..2) {
  foreach ($regime in 0..4) {
    $name = "s${seed}_r${regime}"
    $argv = @(
      'scripts\run_35day_benchmark.py',
      '--seeds', "$seed",
      '--regime-idxs', "$regime",
      '--full-seeds', '0-2',
      '--full-regime-idxs', '0-4',
      '--horizon-days', '35',
      '--batch-id', $batch,
      '--summary-dir', "$partRoot/$name",
      '--fail-on-missing-checkpoint'
    )
    $jobs += Start-Process -FilePath $py -ArgumentList $argv `
      -WorkingDirectory $repo -WindowStyle Hidden `
      -RedirectStandardOutput (Join-Path $logRoot "$name.stdout.log") `
      -RedirectStandardError (Join-Path $logRoot "$name.stderr.log") `
      -PassThru
  }
}

$jobs | Wait-Process
```

Every partition directory contains one nested `35day_<timestamp>` directory.
If a partition must be rerun, use a fresh directory and pass only the successful
directory to the merge; a directory containing two `runs.csv` files is rejected.

## 6. Strict 105-cell merge

Keep `$partRoot` from the launch shell.  The merge requires exactly 15 positional
inputs and refuses an existing output directory:

```powershell
$inputs = @(
  foreach ($seed in 0..2) {
    foreach ($regime in 0..4) {
      "$partRoot/s${seed}_r${regime}"
    }
  }
)

& $py scripts\merge_35day_benchmarks.py @inputs `
  --output results\benchmarks\35day_no_effort_v1 `
  --reference icmpc_default `
  --expected-seeds 0-2 `
  --expected-regime-idxs 0-4 `
  --expected-labels thermostat_baseline,pid_baseline,det_mpc,robust_mpc,icmpc_default,icmpc_no_context,online_ridge_mpc
```

The merge accepts only 35.0 days, weather seeds 0--2, regimes 0--4, seven
controllers, 15 partitions, 105 finite unique rows, all `status=ok`, and zero
fallback/non-optimal counts.  It also re-hashes executable sources, seven
configs, calibration v3, the transformer, policy cache, finalized selection
manifest, and online-ridge checkpoint.

## 7. Primary Koidra recorded-weather replay

Use one partition per simulated regime. Every invocation has the same batch ID
and declares the full `0-4` regime axis:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$batch = "koidra-weather-35d-no-effort-v1-r0-4-$stamp"
$partRoot = "results/benchmarks/koidra_weather_parts_$stamp"
foreach ($regime in 0..4) {
  & $py scripts\run_koidra_weather_benchmark.py `
    --horizon-days 35 `
    --regime-idxs "$regime" `
    --full-regime-idxs 0-4 `
    --summary-dir "$partRoot/r_$regime" `
    --batch-id $batch
}

$koidraInputs = foreach ($regime in 0..4) {
  Get-ChildItem "$partRoot/r_$regime" -Directory
}
if ($koidraInputs.Count -ne 5) {
  throw "Expected exactly one leaf run directory per Koidra regime"
}

& $py paper\merge_koidra_weather_benchmarks.py $koidraInputs.FullName `
  --output results\benchmarks\koidra_weather_no_effort_v1
```

The strict merger accepts exactly 35 rows and 117,600 native 15-min steps. It
binds all five partitions to one weather-file hash, source/config identities,
controller grid, and corrected objective. The weather record is deterministic;
regimes are the only paired comparison axis and are not weather replicates.

## 8. Four-climatology secondary sensitivity

Launch one season--seed partition for each of the 12 fixed cells, declaring all
four seasons, seeds `0-2`, and regime `3` as the full design. After every
partition is complete, merge only the 12 leaf directories:

```powershell
$parts = Get-ChildItem `
  results\four_season\four_season_no_effort_v1_parts `
  -Directory | Where-Object Name -ne logs

& $py scripts\merge_four_season_benchmarks.py $parts.FullName `
  --output results\four_season\four_season_no_effort_v1 `
  --proposed icmpc_default `
  --operation-comparator icmpc_no_context `
  --operation-groups 2
```

The accepted merge must contain 84 rows, 282,240 native steps, and the frozen
two-group selection receipt. These climatologies are same-generator assumptions,
not measured seasonal trials.
