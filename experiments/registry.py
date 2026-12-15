"""Experiment record registry.

Every run drops a self-describing record under ``experiments/records/<id>/``:
    config.yaml   -- the exact ExperimentConfig
    metrics.json  -- KPIs
    record.md     -- human/agent-readable notes (auto-seeded)
Artifacts (arrays, checkpoints, figures) go to ``results/<id>/`` and
``figures/<id>/``. IDs are ``<tag>-<confighash>-<backendhash>`` so regime,
backend, checkpoint, code, and data changes cannot silently overwrite one another.
"""

from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path
from typing import Dict

from common.config import ExperimentConfig, save_config

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "experiments" / "records"
FIGURES = ROOT / "figures"


def _identity_hash(metadata: Dict | None) -> str:
    if metadata:
        payload = {
            key: metadata.get(key)
            for key in (
                "backend",
                "checkpoint_sha256",
                "biological_calibration_sha256",
                "forecaster_checkpoint_sha256",
                "git_commit",
                "source_tree_sha256",
                "weather_source",
                "data_sha256",
            )
        }
    else:
        payload = {"backend": "unresolved"}
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def experiment_id(cfg: ExperimentConfig, metadata: Dict | None = None) -> str:
    return f"{cfg.run.tag}-{cfg.hash()}-{_identity_hash(metadata)}"


def paths(cfg: ExperimentConfig, metadata: Dict | None = None) -> Dict[str, Path]:
    eid = experiment_id(cfg, metadata)
    result_root = Path(cfg.run.out_dir).expanduser()
    if not result_root.is_absolute():
        result_root = ROOT / result_root
    return {
        "id": eid,
        "record": RECORDS / eid,
        "results": result_root / eid,
        "figures": FIGURES / eid,
    }


def open_record(cfg: ExperimentConfig, metadata: Dict | None = None) -> Dict[str, Path]:
    p = paths(cfg, metadata)
    for k in ("record", "results", "figures"):
        p[k].mkdir(parents=True, exist_ok=True)
    save_config(cfg, p["record"] / "config.yaml")
    with open(p["record"] / "metadata.json", "w") as f:
        json.dump(metadata or {}, f, indent=2, sort_keys=True, default=str)
    seed = p["record"] / "record.md"
    if not seed.exists():
        seed.write_text(
            f"# Experiment {p['id']}\n\n"
            f"- created: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- tag: {cfg.run.tag}\n"
            f"- controller: {cfg.controller.kind}\n"
            f"- backend: {(metadata or {}).get('backend', 'unresolved')}\n"
            f"- regime: {cfg.run.regime_split}/{cfg.run.regime_idx}\n"
            f"- model: {cfg.model.kind} (bio-evolution={cfg.model.biological_evolution})\n\n"
            "## Hypothesis / purpose\n\n_TODO (agent): state what this run tests._\n\n"
            "## Result summary\n\n_auto-filled by runner; add interpretation._\n"
        )
    return p


def write_metrics(cfg: ExperimentConfig, metrics: Dict, metadata: Dict | None = None) -> None:
    p = paths(cfg, metadata)
    (p["record"]).mkdir(parents=True, exist_ok=True)
    with open(p["record"] / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    # Replace the generated table on a rerun; preserve human notes around it.
    rec = p["record"] / "record.md"
    start, end = "<!-- metrics:start -->", "<!-- metrics:end -->"
    lines = [start, "\n## Metrics\n", "| KPI | value |", "|---|---|"]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v:.4g} |" if isinstance(v, (int, float)) else f"| {k} | {v} |")
    lines.append(end)
    block = "\n".join(lines) + "\n"
    text = rec.read_text() if rec.exists() else ""
    if start in text and end in text:
        before = text.split(start, 1)[0]
        after = text.split(end, 1)[1]
        text = before + block + after.lstrip("\n")
    else:
        text = text.rstrip() + "\n\n" + block
    rec.write_text(text)
