"""Merge disjoint seasonal partitions from ``run_four_season_benchmark.py``."""

from __future__ import annotations

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    from scripts import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from scripts.run_four_season_benchmark import (
    HOURLY_COLUMNS,
    SEASONS,
    _select_operation_groups,
    _summaries,
    _write_csv,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _require_unique(rows: list[dict], keys: tuple[str, ...], *, source: Path) -> set:
    observed = [tuple(row[key] for key in keys) for row in rows]
    unique = set(observed)
    if len(unique) != len(observed):
        raise ValueError(f"duplicate key {keys} in {source}")
    return unique


def _contract(manifest: dict) -> dict:
    return {
        "schema_version": manifest["schema_version"],
        "protocol": manifest["protocol"],
        "evidence_scope": manifest["evidence_scope"],
        "horizon_days": manifest["horizon_days"],
        "dt_seconds": manifest["dt_seconds"],
        "labels": manifest["labels"],
        "config_sha256": manifest["config_sha256"],
        "weather_assumptions": manifest["weather_assumptions"],
        "batch_id": manifest["batch_id"],
        "full_design": manifest["full_design"],
        "full_design_sha256": manifest["full_design_sha256"],
        "source_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "calibration_sha256": manifest["calibration_sha256"],
        "artifact_sha256": manifest["artifact_sha256"],
        "runtime_versions": manifest["runtime_versions"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposed", default="icmpc_default")
    parser.add_argument("--operation-comparator", default="robust_mpc")
    parser.add_argument("--operation-groups", type=int, default=2)
    parser.add_argument("--allow-incomplete-seasons", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    parts = [path.resolve() if path.is_absolute() else (root / path).resolve() for path in args.parts]
    output = (
        args.output.resolve()
        if args.output.is_absolute()
        else (root / args.output).resolve()
    )
    if output.exists():
        raise FileExistsError(f"merge output already exists: {output}")

    manifests = []
    for part in parts:
        manifest_path = part / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"partition is not complete: {manifest_path}")
        if manifest.get("observed_rows") != manifest.get("expected_rows"):
            raise ValueError(f"partition row count is incomplete: {manifest_path}")
        manifests.append((part, manifest_path, manifest))

    reference_contract = _contract(manifests[0][2])
    seen_cells: set[tuple[str, int, int]] = set()
    for part, _, manifest in manifests:
        if _contract(manifest) != reference_contract:
            raise ValueError(f"partition contract differs: {part}")
        partition_cells = {
            (season, int(seed), int(regime))
            for season in manifest["seasons"]
            for seed in manifest["weather_seeds"]
            for regime in manifest["regime_idxs"]
        }
        overlap = seen_cells.intersection(partition_cells)
        if overlap:
            raise ValueError(f"partitions overlap at {sorted(overlap)}")
        seen_cells.update(partition_cells)
    full_design = reference_contract["full_design"]
    expected_cells = {
        (season, int(seed), int(regime))
        for season in full_design["seasons"]
        for seed in full_design["weather_seeds"]
        for regime in full_design["regime_idxs"]
    }
    if not args.allow_incomplete_seasons and seen_cells != expected_cells:
        raise ValueError(
            "partitions do not cover the declared full season x seed x regime design"
        )

    runs: list[dict] = []
    hourly: list[dict] = []
    trajectories: list[dict] = []
    part_receipts = []
    for part, manifest_path, manifest in manifests:
        part_runs = _read_csv(part / "runs.csv")
        part_hourly = _read_csv(part / "hourly_operations.csv")
        part_index = _read_csv(part / "trajectory_index.csv")
        if len(part_runs) != manifest["observed_rows"]:
            raise ValueError(f"runs.csv count differs from manifest: {part}")
        dt_seconds = int(manifest["dt_seconds"])
        expected_steps = int(float(manifest["horizon_days"]) * 86400 / dt_seconds)
        if expected_steps * dt_seconds % 3600:
            raise ValueError(f"partition does not contain complete hours: {part}")
        expected_hours = expected_steps * dt_seconds // 3600
        if len(part_hourly) != expected_hours * len(part_runs):
            raise ValueError(f"hourly_operations.csv count is incomplete: {part}")
        if len(part_index) != len(part_runs):
            raise ValueError(f"trajectory_index.csv count is incomplete: {part}")
        run_keys = _require_unique(
            part_runs,
            ("season", "label", "seed", "regime_idx"),
            source=part / "runs.csv",
        )
        index_keys = _require_unique(
            part_index,
            ("season", "label", "seed", "regime_idx"),
            source=part / "trajectory_index.csv",
        )
        hourly_keys = _require_unique(
            part_hourly,
            ("season", "label", "seed", "regime_idx", "hour_index"),
            source=part / "hourly_operations.csv",
        )
        if run_keys != index_keys:
            raise ValueError(f"trajectory and run keys differ: {part}")
        hourly_run_keys = {key[:-1] for key in hourly_keys}
        if run_keys != hourly_run_keys:
            raise ValueError(f"hourly and run keys differ: {part}")
        for item in part_index:
            for path_key, hash_key in (
                ("npz", "npz_sha256"),
                ("step_trace", "step_trace_sha256"),
            ):
                artifact = part / item[path_key]
                if not artifact.is_file() or _sha256(artifact) != item[hash_key]:
                    raise ValueError(f"trajectory artifact hash mismatch: {artifact}")
            trajectories.append(
                {
                    **item,
                    "partition": part.relative_to(root).as_posix(),
                    "npz": (part / item["npz"]).relative_to(root).as_posix(),
                    "step_trace": (
                        part / item["step_trace"]
                    ).relative_to(root).as_posix(),
                }
            )
        runs.extend(part_runs)
        hourly.extend(part_hourly)
        part_receipts.append(
            {
                "path": part.relative_to(root).as_posix(),
                "manifest_sha256": _sha256(manifest_path),
                "seasons": manifest["seasons"],
                "observed_rows": manifest["observed_rows"],
            }
        )

    for row in runs:
        for key in ("seed", "regime_idx"):
            row[key] = int(row[key])
        for key, value in list(row.items()):
            if key not in {
                "season",
                "label",
                "config",
                "status",
                "seed",
                "regime_idx",
            }:
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
    summaries = _summaries(runs)
    selection = _select_operation_groups(
        runs,
        proposed=args.proposed,
        comparator=args.operation_comparator,
        n_groups=args.operation_groups,
    )

    output.mkdir(parents=True)
    _write_csv(output / "runs.csv", runs, list(runs[0]))
    _write_csv(output / "summary.csv", summaries, list(summaries[0]))
    _write_csv(output / "hourly_operations.csv", hourly, HOURLY_COLUMNS)
    _write_csv(output / "trajectory_index.csv", trajectories, list(trajectories[0]))
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    (output / "selected_operation_groups.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    merged_manifest = {
        **reference_contract,
        "status": "complete",
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seasons": [
            season for season in SEASONS if season in {cell[0] for cell in seen_cells}
        ],
        "observed_rows": len(runs),
        "partitions": part_receipts,
        "selected_operation_groups": selection,
    }
    (output / "manifest.json").write_text(
        json.dumps(merged_manifest, indent=2), encoding="utf-8"
    )
    print(f"Merged {len(parts)} seasonal partitions into {output}")


if __name__ == "__main__":
    main()
