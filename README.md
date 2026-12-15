# Learning from Operation without Retraining

### In-context adaptation for constrained model predictive control of coupled crop–climate dynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/manuscript-under%20review-orange.svg)](#citing-this-work)

Xiao Liu, Fengqi You  ·  [PEESE Group](https://github.com/PEESEgroup), Cornell University
(College of Engineering · Cornell AI for Sustainability Initiative · Cornell Institute for Digital Agriculture)

Code, per-figure source data, and accepted evaluation records for a greenhouse controller that
adapts by **reading its own operating record** — not by retraining. This repository exists so the
results in the paper can be reproduced end to end; see [Reproducing the paper](#reproducing-the-paper).

![Greenhouse crop and climate control](paper/artwork/fig01_system_framework.png)

> **Fig. 1.** Greenhouse crop and climate control. Weather and the CO<sub>2</sub>, ventilation and
> heating commands drive the four-state model. The predictor uses completed transitions to update
> its forecasts with fixed weights. MPC plans 15 steps ahead and applies the first command. The
> state includes model-derived dry mass (Section 4.4).

---

## The problem

Model predictive control can schedule carbon enrichment, ventilation, and heating well — but its
internal model is normally frozen at commissioning, so it can rank candidate actions wrongly even
when its forecasts look accurate. Methods that adapt online fix this by changing the model itself,
which undoes the settings the grower signed off at installation.

## The idea

Adapt through **context**, not through weights. The controller keeps a running list of *completed*
transitions — each holding the greenhouse state, the action applied, the weather, and the response
that followed. A residual model trained offline reads that list and corrects the local crop and
actuator response at decision time. Everything a grower or control engineer signed off stays fixed:

| Changes during operation | Frozen during operation |
|---|---|
| The ordered buffer of completed transitions (up to `N_c = 128` pairs ≈ 32 h) | Transformer weights `θ` and input normalization |
| — | Nominal crop–climate physics `f₀` and crop parameters |
| — | Equipment limits, actuator rate limits, climate bands |
| — | Economic coefficients and the MPC objective |

No gradient steps, no parameter estimation, and no recommissioning at deployment.

![How recent observations enter constrained MPC](paper/artwork/fig02_icl_mpc_algorithm.png)

> **Fig. 2.** How recent observations enter constrained MPC. The residual predictor is trained
> offline and deployed with fixed weights, normalization and nominal crop–climate equations. At each
> decision, the corrected forecast and its local derivatives enter the quadratic program. The
> controller updates the context once it observes the response to the applied command.

---

## Repository layout

```
modeling/       van Henten crop–climate dynamics, weather, Koidra loaders, benchmark economics
algorithm/      causal transformer, recurrent/convolutional history encoders, contextual surrogate,
                AD linearization, ICL–MPC, baselines
experiments/    run registry, metrics, provenance-stamped runner
configs/        one YAML per controller / ablation / training run
scripts/        calibration, training, evaluation, benchmark, and merge entry points
plotting/       figure style and shared plot helpers
tests/          contract tests — objective, split, provenance, and merge guards
docs/           architecture, algorithm mapping, data-usage registry, reproduction workflow
paper/          per-figure source data, the plotting script for Fig. 7 and Figs. S4–S11, and the two schematics above
results/        the three accepted closed-loop records (summaries and manifests)
data/           placeholder for the external datasets listed in data/README.md
```

### Accepted evaluation records

| Record | Design | Rows | Native 15-min steps |
|---|---|---:|---:|
| `results/benchmarks/koidra_weather_no_effort_v1` | primary: recorded weather × 5 regimes × 7 controllers | 35 | 117,600 |
| `results/benchmarks/35day_no_effort_v1` | secondary: 3 weather seeds × 5 regimes × 7 controllers | 105 | 352,800 |
| `results/four_season/four_season_no_effort_v1` | sensitivity: 4 climatologies × 3 seeds × 7 controllers | 84 | 282,240 |

Each record was produced by a merge that re-hashes the executable sources, configs, calibration,
transformer checkpoint, policy cache, selection manifest and online-ridge artifact.

In 11 provenance JSON records and one example in `scripts/analyze_revision_2026_08.py`, absolute
paths use the root `C:\cea-icl-mpc\…`, which the loaders resolve. The input hashes stored in these
records (`checkpoint_sha256`, `config_sha256`, calibration and policy-cache fingerprints) are
those of the original runs; the file hashes listed in `paper/source_data/*_notes.md` refer to the
records before the path change.

---

## Installation

```bash
git clone https://github.com/PEESEgroup/learning-from-operation-CEA.git
cd learning-from-operation-CEA
python -m venv .venv && . .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
```

Requires Python ≥ 3.10 and a working [Gurobi](https://www.gurobi.com/) licence (free for academics)
for every MPC controller. PyTorch runs on CPU; training the residual model is much faster on a GPU.

## Reproducing the paper

First obtain the datasets listed in [`data/README.md`](data/README.md); the steps that use measured
data read them from there.

The ordered command sequence (training and seed selection, prediction evaluation, the
probe-matched ridge comparator, a smoke check, the 15-partition launch and the three merges) is in
[`docs/formal_v4_workflow.md`](docs/formal_v4_workflow.md), with the configs used for the paper.

A minimal path:

```bash
python scripts/calibrate_biological_prior.py                                  # calibration v3
python scripts/train_surrogate.py  --config configs/experiment_hybrid_v4_training.yaml --seeds 0-2
python scripts/evaluate_surrogate.py --config configs/experiment_hybrid_v4_training.yaml
python scripts/fit_online_ridge_baseline.py                                   # matched comparator
python scripts/run_koidra_weather_benchmark.py --horizon-days 35 --regime-idxs 0-4
```

`python paper/figures.py` redraws Fig. 7 and Supplementary Figs. S4–S11 from the tables in
`paper/source_data/`; `sources.json` there records the SHA-256 of the evaluation record behind each
table.

The two-position comparison runs as a separate bundle (`python scripts/run_on_off_experiment.py`,
about 1 h at default settings). It tunes the relay on a design separate from the evaluation cells,
re-runs the rule-based cells of the accepted records, and joins their rows; the exit status reports
whether the re-run matches.

**Budget.** Rule-based controllers run in seconds; `det_mpc`/`robust_mpc` take about 21 min per
35-day episode, and `in_context_mpc` about 62 min. The full seven-controller comparator set over one
accepted design is 50+ CPU-hours — the partitioned launch in the workflow doc parallelizes it.

## Citing this work

```bibtex
@article{liu2026learning,
  title   = {Learning from operation without retraining: in-context adaptation for
             constrained model predictive control of coupled crop--climate dynamics},
  author  = {Liu, Xiao and You, Fengqi},
  journal = {Manuscript under review},
  year    = {2026}
}
```

See [`CITATION.cff`](CITATION.cff). Please update the entry once the DOI is issued, and cite the
external datasets separately using the references in [`data/README.md`](data/README.md).

### Method precedents

van Henten (1994) for the lettuce dynamics and the historical economic benchmark; Garg et al. (2022)
and von Oswald et al. (2023) for in-context inference of numerical tasks; Jena et al. (2025) for
fixed-weight contextualization inside predictive control.

## License

[MIT](LICENSE). The external greenhouse datasets are **not** covered by this licence and remain
subject to their original terms.
