"""Run the ablation and structural-mismatch cells requested in review.

Two questions are answered, both under the same measured Koidra weather, the
same 35 d crop cycle, and the same five fixed crop-response regimes as the
primary seven-controller replay, so every row is comparable to the main table.

  ablations       Which part of the training objective the scheduling benefit
                  comes from: the rollout loss, the nearby-action loss, and how
                  much retained operating memory is needed.

  mismatch        Whether the benefit survives a plant structure the offline
                  task family never contained. The crop-response regimes vary
                  carbon gain and canopy area only, so scaling the ventilation
                  heat-removal, envelope heat-loss, or canopy latent-transfer
                  coefficient puts the plant outside that family. The
                  controller's nominal model keeps the published coefficients.

The ``ablations`` arms need checkpoints from scripts/train_surrogate.py; the
``mismatch`` and ``context`` arms reuse the reported checkpoint and can run
first. Each cell is an independent process and leaves a receipt, so an
interrupted sweep loses only the cells in flight.

Usage:
    python scripts/run_revision_2026_08b.py --arms mismatch context
    python scripts/run_revision_2026_08b.py --arms ablations
"""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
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
CONFIG_DIR = ROOT / "configs" / "revision_2026_08b"
SUMMARY_DIR = ROOT / "results" / "benchmarks" / "revision_2026_08b"
REGIMES = (0, 1, 2, 3, 4)

CELLS = (
    # arm, config stem
    ("ablations", "icl_no_rollout"),
    ("context", "icl_ctx32"),
    ("context", "icl_ctx64"),
    # 256 is omitted deliberately: it exceeds both the trained positional
    # capacity of 128 and the 200 transitions a training task contains, so it
    # could only be trained by enlarging the per-task data, which would confound
    # retained context length with training-data volume.
    ("mismatch", "icl_mismatch_vent"),
    ("mismatch", "zero_mismatch_vent"),
    ("mismatch", "icl_mismatch_envelope"),
    ("mismatch", "zero_mismatch_envelope"),
    ("mismatch", "icl_mismatch_transp"),
    ("mismatch", "zero_mismatch_transp"),
)


def _cell_list(arms: set[str] | None) -> list[dict]:
    cells = []
    for arm, stem in CELLS:
        if arms and arm not in arms:
            continue
        for regime in REGIMES:
            cells.append(
                {
                    "arm": arm,
                    "stem": stem,
                    "regime_idx": int(regime),
                    "config": f"configs/revision_2026_08b/{stem}.yaml",
                }
            )
    return cells


def _run_cell(cell: dict) -> dict:
    env = dict(os.environ)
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
    done = subprocess.run(
        command, cwd=str(ROOT), env=env, capture_output=True, text=True, errors="replace"
    )
    record = dict(cell)
    record["returncode"] = int(done.returncode)
    record["status"] = "ok" if done.returncode == 0 else "failed"
    record["wall_seconds"] = round(time.time() - started, 3)
    record["stdout_tail"] = done.stdout[-2000:]
    record["stderr_tail"] = done.stderr[-4000:]
    return record


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--stems", nargs="+", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    arms = set(args.arms) if args.arms else None
    cells = _cell_list(arms)
    if args.stems:
        cells = [c for c in cells if c["stem"] in set(args.stems)]
    missing = [c["config"] for c in cells if not (ROOT / c["config"]).is_file()]
    if missing:
        raise SystemExit(f"missing configs: {sorted(set(missing))}")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    receipts = SUMMARY_DIR / "cells"
    receipts.mkdir(exist_ok=True)

    pending = [
        c
        for c in cells
        if args.force
        or not (receipts / f"{c['stem']}_r{c['regime_idx']}.json").is_file()
    ]

    manifest_path = SUMMARY_DIR / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"schema_version": 1, "runs": []}
    )
    manifest["runs"].append(
        {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "arms": sorted(arms) if arms else "all",
            "requested_cells": len(cells),
            "pending_cells": len(pending),
            "workers": int(args.workers),
        }
    )
    manifest["hardware"] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"{len(pending)} pending of {len(cells)} cells on {args.workers} workers")
    if not pending:
        return SUMMARY_DIR

    done_count = failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_cell, c): c for c in pending}
        for future in as_completed(futures):
            record = future.result()
            done_count += 1
            failures += record["status"] != "ok"
            (receipts / f"{record['stem']}_r{record['regime_idx']}.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
            print(
                f"[{done_count}/{len(pending)}] {record['status']:6s} "
                f"{record['stem']} regime {record['regime_idx']} "
                f"({record['wall_seconds'] / 60:.1f} min)",
                flush=True,
            )
            if record["status"] != "ok":
                print(record["stderr_tail"][-1200:], flush=True)

    manifest["runs"][-1].update(
        {
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "completed_cells": done_count,
            "failed_cells": failures,
            "status": "ok" if failures == 0 else "partial",
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"finished: {done_count - failures} ok, {failures} failed")
    return SUMMARY_DIR


if __name__ == "__main__":
    main()
