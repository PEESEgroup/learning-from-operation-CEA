"""Run the 2026-08 revision cells requested during manuscript review.

Three questions are answered, all under the same measured Koidra outdoor
weather and the same five fixed crop-response regimes as the primary
seven-controller replay, so every new row is directly comparable to Table 6:

  training-seed replicates
      The reported closed-loop results use the validation-selected transformer
      (``seed_2``).  Two further offline optimisation seeds are replayed so the
      closed-loop advantage can be reported across trained instances instead of
      attributed to one.

  imperfect weather preview
      Every accepted record so far previews the realised weather exactly.  The
      proposed controller and its zero-context ablation are replayed with a
      multiplicative preview error, which bounds the perfect-foresight claim.

  per-decision wall-clock cost
      Timing is recorded by every run, so the proposed controller's cost comes
      from the cells above.  Two comparator rows are re-run here only so the
      comparison is made on identical hardware and in the same session.

Each cell is an independent process, so an interrupted sweep loses at most the
cells in flight; completed cells are already durable in ``experiments/records``
and are skipped on a re-run unless ``--force`` is given.

Usage:
    python scripts/run_revision_2026_08.py --workers 16
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # imported as ``scripts.run_revision_2026_08``
    from scripts import _bootstrap  # noqa: F401

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "revision_2026_08"
SUMMARY_DIR = ROOT / "results" / "benchmarks" / "revision_2026_08"
REGIMES = (0, 1, 2, 3, 4)

# (config stem, arm, regimes) -- the arm names group cells in the summary.
CELLS = (
    ("icl_trainseed0", "training_seed", REGIMES),
    ("icl_trainseed1", "training_seed", REGIMES),
    ("icl_fcnoise0p10", "forecast_noise", REGIMES),
    ("zero_fcnoise0p10", "forecast_noise", REGIMES),
    ("icl_fcnoise0p20", "forecast_noise", REGIMES),
    ("zero_fcnoise0p20", "forecast_noise", REGIMES),
    ("det_mpc_timing", "timing_reference", (0,)),
    ("online_ridge_timing", "timing_reference", (0,)),
)


def _cell_list() -> list[dict]:
    cells = []
    for stem, arm, regimes in CELLS:
        for regime in regimes:
            cells.append(
                {
                    "stem": stem,
                    "arm": arm,
                    "regime_idx": int(regime),
                    "config": f"configs/revision_2026_08/{stem}.yaml",
                }
            )
    return cells


def _run_cell(cell: dict) -> dict:
    """Run one closed-loop episode in its own process."""

    env = dict(os.environ)
    # One BLAS/OMP thread per worker.  Without this the workers oversubscribe
    # the machine and the recorded per-decision timings stop being meaningful.
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"

    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_experiment.py"),
        "--config",
        cell["config"],
        "--regime_split",
        "eval",
        "--regime_idx",
        str(cell["regime_idx"]),
    ]
    started = time.time()
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    elapsed = time.time() - started
    record = dict(cell)
    record["returncode"] = int(completed.returncode)
    record["status"] = "ok" if completed.returncode == 0 else "failed"
    record["wall_seconds"] = round(elapsed, 3)
    record["stdout_tail"] = completed.stdout[-2000:]
    record["stderr_tail"] = completed.stderr[-4000:]
    return record


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="restrict to these arms (training_seed, forecast_noise, timing_reference)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-run cells that already have a completed-cell receipt",
    )
    args = parser.parse_args(argv)

    missing = [
        cell["config"]
        for cell in _cell_list()
        if not (ROOT / cell["config"]).is_file()
    ]
    if missing:
        raise SystemExit(f"missing configs: {sorted(set(missing))}")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    receipts = SUMMARY_DIR / "cells"
    receipts.mkdir(exist_ok=True)

    cells = _cell_list()
    if args.arms:
        cells = [c for c in cells if c["arm"] in set(args.arms)]

    pending = []
    for cell in cells:
        receipt = receipts / f"{cell['stem']}_r{cell['regime_idx']}.json"
        if receipt.is_file() and not args.force:
            continue
        pending.append(cell)

    manifest = {
        "schema_version": 1,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "workers": int(args.workers),
        "requested_cells": len(cells),
        "pending_cells": len(pending),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "protocol": (
            "measured Koidra outdoor weather, 35 d crop cycle, 15 min control "
            "interval, five fixed crop-response regimes; identical to the "
            "primary seven-controller replay except for the varied field "
            "declared in each config header"
        ),
    }
    (SUMMARY_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"revision sweep: {len(pending)} pending of {len(cells)} cells "
        f"on {args.workers} workers"
    )
    if not pending:
        return SUMMARY_DIR

    done = 0
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_cell, cell): cell for cell in pending}
        for future in as_completed(futures):
            record = future.result()
            done += 1
            if record["status"] != "ok":
                failures += 1
            receipt = receipts / f"{record['stem']}_r{record['regime_idx']}.json"
            receipt.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(
                f"[{done}/{len(pending)}] {record['status']:6s} "
                f"{record['stem']} regime {record['regime_idx']} "
                f"({record['wall_seconds'] / 60:.1f} min)",
                flush=True,
            )
            if record["status"] != "ok":
                print(record["stderr_tail"][-1200:], flush=True)

    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["completed_cells"] = done
    manifest["failed_cells"] = failures
    manifest["status"] = "ok" if failures == 0 else "partial"
    (SUMMARY_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"revision sweep finished: {done - failures} ok, {failures} failed")
    return SUMMARY_DIR


if __name__ == "__main__":
    main()
