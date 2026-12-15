"""Strictly merge partitioned 35-day benchmark outputs.

Schema-v2 partitions may split either or both crossed design axes.  A formal
merge accepts only one complete, finite controller x weather x regime grid
whose executable inputs still match the partition manifests.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from scripts import _bootstrap  # noqa: F401

from scripts.run_35day_benchmark import (
    DESCRIPTIVE_CROSSED_RANGE_METHOD,
    DESCRIPTIVE_RANGE_INTERPRETATION,
    LEGACY_ROW_METRICS,
    METRICS,
    _canonical_sha256,
    _experiment_fingerprint,
    _hash_paths,
    _runtime_versions,
    _sha256,
    paired_tests,
    parse_seeds,
    plot_summary,
    summarize,
    write_rows_csv,
    write_summary_csv,
)

IDENTITY_KEYS = [
    "schema_version",
    "protocol",
    "horizon_days",
    "labels",
    "label_to_config",
    "batch_id",
    "full_design",
    "full_design_sha256",
    "batch_identity_sha256",
    "source_fingerprint_sha256",
    "config_sha256",
    "checkpoint_sha256",
    "calibration_sha256",
    "artifact_sha256",
    "runtime_versions",
    "design",
    "descriptive_axes",
    "descriptive_range_interpretation",
    "formal_comparison_contract",
]
FORMAL_HORIZON_DAYS = 35.0
FORMAL_WEATHER_SEEDS = [0, 1, 2]
FORMAL_REGIME_IDXS = [0, 1, 2, 3, 4]
FORMAL_CONTROLLER_COUNT = 7
FORMAL_PARTITION_COUNT = 15
PRIMARY_PROTOCOL = "primary"
MECHANISM_PROTOCOL = "mechanism"
MECHANISM_LABELS = [
    "icmpc_default",
    "icmpc_no_context",
    "icmpc_offset_only",
    "icmpc_jacobian_only",
]


def _validate_protocol(protocol: str) -> None:
    if protocol not in {PRIMARY_PROTOCOL, MECHANISM_PROTOCOL}:
        raise ValueError(
            f"unsupported merge protocol {protocol!r}; expected 'primary' or 'mechanism'"
        )


def _validate_formal_design(
    *,
    expected_seeds: list[int],
    expected_regimes: list[int],
    expected_labels: list[str],
    n_inputs: int,
    horizon_days: float | None = None,
    protocol: str = PRIMARY_PROTOCOL,
) -> None:
    """Reject complete-looking smoke or transposed designs as formal evidence."""

    _validate_protocol(protocol)
    if sorted(expected_seeds) != FORMAL_WEATHER_SEEDS:
        raise ValueError(
            "formal 35-day merge requires weather seeds exactly 0,1,2; "
            f"received {sorted(expected_seeds)}"
        )
    if sorted(expected_regimes) != FORMAL_REGIME_IDXS:
        raise ValueError(
            "formal 35-day merge requires regime indices exactly 0,1,2,3,4; "
            f"received {sorted(expected_regimes)}"
        )
    if protocol == MECHANISM_PROTOCOL and expected_labels != MECHANISM_LABELS:
        raise ValueError(
            "mechanism 35-day merge requires these four labels in exact order: "
            f"{MECHANISM_LABELS}; received {expected_labels}"
        )
    if protocol == PRIMARY_PROTOCOL and len(expected_labels) != FORMAL_CONTROLLER_COUNT:
        raise ValueError(
            "formal 35-day merge requires exactly seven controller labels; "
            f"received {len(expected_labels)}"
        )
    if n_inputs != FORMAL_PARTITION_COUNT:
        raise ValueError(
            "formal 35-day merge requires exactly 15 seed-by-regime partitions; "
            f"received {n_inputs}"
        )
    if horizon_days is not None and not math.isclose(
        float(horizon_days), FORMAL_HORIZON_DAYS, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            "formal merge accepts only 35.0-day partitions; "
            f"received horizon_days={horizon_days}"
        )


def _resolve_runs(path: Path) -> Path:
    if path.is_file():
        if path.name != "runs.csv":
            raise ValueError(f"benchmark input file must be runs.csv: {path}")
        return path
    candidates = sorted(path.glob("**/runs.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one runs.csv below {path}, found {len(candidates)}"
        )
    return candidates[0]


def _normalise_path(value: str) -> str:
    return value.replace("\\", "/")


def _unique_int_axis(manifest: dict, key: str, manifest_path: Path) -> list[int]:
    raw = manifest.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{key} must be a non-empty list in {manifest_path}")
    try:
        values = [int(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must contain integers in {manifest_path}") from exc
    if len(values) != len(set(values)):
        raise ValueError(f"{key} contains duplicates in {manifest_path}: {values}")
    return values


def _require_hash_mapping(manifest: dict, key: str, manifest_path: Path) -> dict:
    value = manifest.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping in {manifest_path}")
    return {_normalise_path(str(path)): str(digest) for path, digest in value.items()}


def _require_formal_comparison_contract(
    manifest: dict,
    *,
    labels: list[str],
    checkpoint_hashes: dict[str, str],
    manifest_path: Path,
) -> dict:
    contract = manifest.get("formal_comparison_contract")
    if not isinstance(contract, dict):
        raise ValueError(f"formal comparison contract is missing in {manifest_path}")
    if contract.get("schema_version") != 2:
        raise ValueError(f"unsupported formal comparison contract in {manifest_path}")
    digest = contract.get("contract_sha256")
    unsigned = dict(contract)
    unsigned.pop("contract_sha256", None)
    if not isinstance(digest, str) or _canonical_sha256(unsigned) != digest:
        raise ValueError(f"formal comparison contract SHA mismatch in {manifest_path}")
    if contract.get("labels") != labels:
        raise ValueError(f"formal comparison labels mismatch in {manifest_path}")

    roles = contract.get("controller_roles")
    if not isinstance(roles, dict) or set(roles) != set(labels):
        raise ValueError(f"formal controller-role coverage mismatch in {manifest_path}")
    expected_counts = {
        "thermostat": 1,
        "pid": 1,
        "det_mpc": 1,
        "robust_mpc": 1,
        "in_context_mpc": 2,
        "online_ridge_mpc": 1,
    }
    observed_counts = {
        kind: sum(role.get("kind") == kind for role in roles.values())
        for kind in expected_counts
    }
    if observed_counts != expected_counts:
        raise ValueError(
            f"formal seven-controller roles mismatch in {manifest_path}: "
            f"{observed_counts}"
        )

    online = [role for role in roles.values() if role.get("kind") == "online_ridge_mpc"]
    adaptive = [
        role
        for role in roles.values()
        if role.get("kind") == "in_context_mpc" and role.get("n_context") == 128
    ]
    zero = [
        role
        for role in roles.values()
        if role.get("kind") == "in_context_mpc" and role.get("n_context") == 0
    ]
    if len(online) != 1 or online[0].get("n_context") != 128:
        raise ValueError(f"online ridge must use context 128 in {manifest_path}")
    if len(adaptive) != 1 or len(zero) != 1:
        raise ValueError(f"ICL context roles are malformed in {manifest_path}")
    if online[0].get("checkpoint_field") != "controller.online_ridge_checkpoint":
        raise ValueError(f"online ridge checkpoint field mismatch in {manifest_path}")

    match = contract.get("online_ridge_match")
    if (
        not isinstance(match, dict)
        or match.get("n_context") != 128
        or match.get("robust_tightening") is not True
    ):
        raise ValueError(f"online ridge matching contract is malformed in {manifest_path}")
    shared_dependency_fields = (
        "shared_transformer_checkpoint",
        "shared_dataset_cache",
        "shared_training_manifest",
    )
    if any(not isinstance(match.get(field), str) or not match[field] for field in shared_dependency_fields):
        raise ValueError(
            f"online ridge dependency closure is incomplete in {manifest_path}"
        )
    adaptive_checkpoint = adaptive[0].get("checkpoint_path")
    if match["shared_transformer_checkpoint"] != adaptive_checkpoint:
        raise ValueError(
            f"online ridge does not share the ICL transformer in {manifest_path}"
        )

    expected_checkpoint_paths = {
        _normalise_path(str(role["checkpoint_path"]))
        for role in roles.values()
        if role.get("checkpoint_path")
    }
    expected_checkpoint_paths.update(
        _normalise_path(match[field]) for field in shared_dependency_fields
    )
    if set(checkpoint_hashes) != expected_checkpoint_paths:
        raise ValueError(
            f"formal controller checkpoint closure mismatch in {manifest_path}: "
            f"expected={sorted(expected_checkpoint_paths)}, "
            f"observed={sorted(checkpoint_hashes)}"
        )
    return contract


def _require_mechanism_comparison_contract(
    manifest: dict,
    *,
    labels: list[str],
    checkpoint_hashes: dict[str, str],
    manifest_path: Path,
) -> dict:
    """Validate the four-way context value/Jacobian mechanism comparison."""

    contract = manifest.get("formal_comparison_contract")
    if not isinstance(contract, dict):
        raise ValueError(f"mechanism comparison contract is missing in {manifest_path}")
    if contract.get("schema_version") != 2:
        raise ValueError(f"unsupported mechanism comparison contract in {manifest_path}")
    digest = contract.get("contract_sha256")
    unsigned = dict(contract)
    unsigned.pop("contract_sha256", None)
    if not isinstance(digest, str) or _canonical_sha256(unsigned) != digest:
        raise ValueError(f"mechanism comparison contract SHA mismatch in {manifest_path}")
    if labels != MECHANISM_LABELS or contract.get("labels") != MECHANISM_LABELS:
        raise ValueError(f"mechanism comparison labels mismatch in {manifest_path}")
    if contract.get("reference") != "icmpc_default":
        raise ValueError(f"mechanism comparison reference mismatch in {manifest_path}")

    roles = contract.get("controller_roles")
    if not isinstance(roles, dict) or set(roles) != set(MECHANISM_LABELS):
        raise ValueError(
            f"mechanism controller-role coverage mismatch in {manifest_path}"
        )
    expected = {
        "icmpc_default": (128, "full"),
        "icmpc_no_context": (0, "full"),
        "icmpc_offset_only": (128, "offset_only"),
        "icmpc_jacobian_only": (128, "jacobian_only"),
    }
    checkpoint_paths = set()
    for label, (n_context, component_mode) in expected.items():
        role = roles[label]
        if (
            not isinstance(role, dict)
            or role.get("kind") != "in_context_mpc"
            or role.get("n_context") != n_context
            or role.get("context_component_mode") != component_mode
            or role.get("checkpoint_field") != "controller.surrogate_checkpoint"
            or not role.get("checkpoint_path")
        ):
            raise ValueError(
                f"mechanism controller role {label!r} is malformed in {manifest_path}"
            )
        checkpoint_paths.add(_normalise_path(str(role["checkpoint_path"])))
    if len(checkpoint_paths) != 1 or set(checkpoint_hashes) != checkpoint_paths:
        raise ValueError(
            f"mechanism controllers must share exactly one surrogate checkpoint in "
            f"{manifest_path}"
        )
    return contract


def _load_partition(
    path: Path, *, protocol: str = PRIMARY_PROTOCOL
) -> tuple[list[dict], dict, Path]:
    _validate_protocol(protocol)
    runs_path = _resolve_runs(path)
    manifest_path = runs_path.parent / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest beside {runs_path}; partial run rejected")
    input_hashes = {
        "runs_sha256": _sha256(runs_path),
        "manifest_sha256": _sha256(manifest_path),
    }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_protocol = manifest.get("protocol", PRIMARY_PROTOCOL)
    if manifest_protocol != protocol:
        raise ValueError(
            f"partition protocol mismatch in {manifest_path}: "
            f"manifest={manifest_protocol!r}, requested={protocol!r}"
        )
    if protocol == MECHANISM_PROTOCOL and "protocol" not in manifest:
        raise ValueError(f"mechanism protocol is missing in {manifest_path}")
    schema = manifest.get("schema_version")
    if schema == 1:
        raise ValueError(
            f"legacy schema-v1 partition is read-only and cannot enter a formal merge: "
            f"{manifest_path}"
        )
    if schema != 2:
        raise ValueError(f"unsupported benchmark manifest schema in {manifest_path}")

    required_manifest = {
        "status",
        "integrity_status",
        "horizon_days",
        "labels",
        "label_to_config",
        "weather_seeds",
        "regime_idxs",
        "batch_id",
        "full_design",
        "full_design_sha256",
        "batch_identity_sha256",
        "partition_identity_sha256",
        "expected_rows",
        "observed_rows",
        "source_fingerprint_sha256",
        "config_sha256",
        "checkpoint_sha256",
        "calibration_sha256",
        "artifact_sha256",
        "runtime_versions",
        "final_identity_sha256",
        "design",
        "descriptive_axes",
        "descriptive_range_interpretation",
        "formal_comparison_contract",
    }
    missing_manifest = sorted(required_manifest.difference(manifest))
    if missing_manifest:
        raise ValueError(
            f"incomplete schema-v2 manifest {manifest_path}; missing {missing_manifest}"
        )
    if manifest["status"] != "completed":
        raise ValueError(
            f"partition is not complete: {manifest_path} "
            f"status={manifest['status']!r}"
        )
    if manifest["integrity_status"] != "verified":
        raise ValueError(
            f"partition integrity is not verified: {manifest_path} "
            f"integrity_status={manifest['integrity_status']!r}"
        )
    if manifest["descriptive_axes"] != [
        "weather_seed",
        "fixed_simulation_regime",
    ]:
        raise ValueError(f"partition descriptive axes are invalid: {manifest_path}")
    if (
        manifest["descriptive_range_interpretation"]
        != DESCRIPTIVE_RANGE_INTERPRETATION
    ):
        raise ValueError(
            f"partition descriptive-range interpretation is invalid: {manifest_path}"
        )

    labels = manifest["labels"]
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(labels) != len(set(labels))
    ):
        raise ValueError(f"labels must be unique non-empty strings in {manifest_path}")
    seeds = _unique_int_axis(manifest, "weather_seeds", manifest_path)
    regimes = _unique_int_axis(manifest, "regime_idxs", manifest_path)

    full_design = manifest["full_design"]
    if not isinstance(full_design, dict):
        raise ValueError(f"full_design must be a mapping in {manifest_path}")
    if _canonical_sha256(full_design) != manifest["full_design_sha256"]:
        raise ValueError(f"full_design_sha256 mismatch in {manifest_path}")
    if full_design.get("batch_id") != manifest["batch_id"]:
        raise ValueError(f"batch_id/full_design mismatch in {manifest_path}")
    if full_design.get("labels") != labels:
        raise ValueError(f"labels/full_design mismatch in {manifest_path}")
    if float(full_design.get("horizon_days", math.nan)) != float(
        manifest["horizon_days"]
    ):
        raise ValueError(f"horizon/full_design mismatch in {manifest_path}")
    full_seeds = _unique_int_axis(
        {"axis": full_design.get("weather_seeds")}, "axis", manifest_path
    )
    full_regimes = _unique_int_axis(
        {"axis": full_design.get("regime_idxs")}, "axis", manifest_path
    )
    if not set(seeds).issubset(full_seeds) or not set(regimes).issubset(full_regimes):
        raise ValueError(f"partition axes fall outside full_design in {manifest_path}")

    label_to_config_raw = manifest["label_to_config"]
    if not isinstance(label_to_config_raw, dict):
        raise ValueError(f"label_to_config must be a mapping in {manifest_path}")
    label_to_config = {
        str(label): _normalise_path(str(config))
        for label, config in label_to_config_raw.items()
    }
    if set(label_to_config) != set(labels):
        raise ValueError(f"label_to_config coverage mismatch in {manifest_path}")

    config_hashes = _require_hash_mapping(manifest, "config_sha256", manifest_path)
    checkpoint_hashes = _require_hash_mapping(
        manifest, "checkpoint_sha256", manifest_path
    )
    calibration_hashes = _require_hash_mapping(
        manifest, "calibration_sha256", manifest_path
    )
    artifact_hashes = _require_hash_mapping(manifest, "artifact_sha256", manifest_path)
    if set(config_hashes) != set(label_to_config.values()):
        raise ValueError(f"config hashes do not match label_to_config in {manifest_path}")
    expected_artifacts = dict(sorted({**checkpoint_hashes, **calibration_hashes}.items()))
    if artifact_hashes != expected_artifacts:
        raise ValueError(f"artifact hash closure mismatch in {manifest_path}")
    if protocol == PRIMARY_PROTOCOL:
        _require_formal_comparison_contract(
            manifest,
            labels=labels,
            checkpoint_hashes=checkpoint_hashes,
            manifest_path=manifest_path,
        )
    else:
        _require_mechanism_comparison_contract(
            manifest,
            labels=labels,
            checkpoint_hashes=checkpoint_hashes,
            manifest_path=manifest_path,
        )
    runtime_versions = manifest["runtime_versions"]
    if not isinstance(runtime_versions, dict) or not runtime_versions:
        raise ValueError(f"runtime_versions must be non-empty in {manifest_path}")

    fingerprint = {
        "source_fingerprint_sha256": manifest["source_fingerprint_sha256"],
        "config_sha256": config_hashes,
        "checkpoint_sha256": checkpoint_hashes,
        "calibration_sha256": calibration_hashes,
        "artifact_sha256": artifact_hashes,
        "runtime_versions": runtime_versions,
    }
    batch_identity = {
        "batch_id": manifest["batch_id"],
        "full_design_sha256": manifest["full_design_sha256"],
        **fingerprint,
    }
    if "protocol" in manifest:
        batch_identity = {"protocol": manifest["protocol"], **batch_identity}
    if _canonical_sha256(batch_identity) != manifest["batch_identity_sha256"]:
        raise ValueError(f"batch_identity_sha256 mismatch in {manifest_path}")
    partition_identity = {
        "batch_identity_sha256": manifest["batch_identity_sha256"],
        "weather_seeds": seeds,
        "regime_idxs": regimes,
    }
    if _canonical_sha256(partition_identity) != manifest["partition_identity_sha256"]:
        raise ValueError(f"partition_identity_sha256 mismatch in {manifest_path}")
    if _canonical_sha256(fingerprint) != manifest["final_identity_sha256"]:
        raise ValueError(f"final identity does not match manifest inputs in {manifest_path}")

    with runs_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        raw_rows = list(reader)
    required_columns = {
        "label",
        "config",
        "seed",
        "regime_idx",
        "horizon_days",
        "status",
        "error",
        *LEGACY_ROW_METRICS,
        *METRICS,
    }
    missing_columns = sorted(required_columns.difference(fieldnames))
    if missing_columns:
        raise ValueError(
            f"incompatible runs schema in {runs_path}; missing columns {missing_columns}"
        )

    expected_count = len(labels) * len(seeds) * len(regimes)
    try:
        declared_expected = int(manifest["expected_rows"])
        declared_observed = int(manifest["observed_rows"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid manifest row counts in {manifest_path}") from exc
    if (
        declared_expected != expected_count
        or declared_observed != expected_count
        or len(raw_rows) != expected_count
    ):
        raise ValueError(
            f"partition row-count mismatch in {runs_path}: expected grid={expected_count}, "
            f"manifest expected={declared_expected}, manifest observed={declared_observed}, "
            f"CSV={len(raw_rows)}"
        )

    numeric_fields = ["horizon_days", *LEGACY_ROW_METRICS, *METRICS]
    rows: list[dict] = []
    for index, raw in enumerate(raw_rows, start=2):
        label = raw["label"]
        if label not in label_to_config:
            raise ValueError(f"unexpected label at {runs_path}:{index}: {label!r}")
        if raw["status"] != "ok":
            raise ValueError(
                f"non-ok benchmark row at {runs_path}:{index}: {raw['status']!r}"
            )
        if raw["error"].strip():
            raise ValueError(f"non-empty benchmark error at {runs_path}:{index}")
        if _normalise_path(raw["config"]) != label_to_config[label]:
            raise ValueError(f"label/config mismatch at {runs_path}:{index}")
        try:
            seed = int(raw["seed"])
            regime = int(raw["regime_idx"])
            numeric = {field: float(raw[field]) for field in numeric_fields}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-numeric benchmark value at {runs_path}:{index}") from exc
        nonfinite = [field for field, value in numeric.items() if not math.isfinite(value)]
        if nonfinite:
            raise ValueError(
                f"non-finite benchmark values at {runs_path}:{index}: {nonfinite}"
            )
        if numeric["horizon_days"] != float(manifest["horizon_days"]):
            raise ValueError(f"horizon mismatch at {runs_path}:{index}")
        if numeric["fallback_rate"] != 0.0:
            raise ValueError(f"non-zero fallback_rate at {runs_path}:{index}")
        if numeric["solver_nonoptimal"] != 0.0:
            raise ValueError(f"non-zero solver_nonoptimal at {runs_path}:{index}")
        row = dict(raw)
        row.update(numeric)
        row["seed"] = seed
        row["regime_idx"] = regime
        row["config"] = _normalise_path(raw["config"])
        rows.append(row)

    cells = [(row["label"], row["seed"], row["regime_idx"]) for row in rows]
    if len(cells) != len(set(cells)):
        raise ValueError(f"duplicate controller/weather/regime cell in {runs_path}")
    expected_cells = set(itertools.product(labels, seeds, regimes))
    observed_cells = set(cells)
    if observed_cells != expected_cells:
        raise ValueError(
            f"incomplete partition {runs_path}; "
            f"missing={sorted(expected_cells - observed_cells)}, "
            f"unexpected={sorted(observed_cells - expected_cells)}"
        )
    final_input_hashes = {
        "runs_sha256": _sha256(runs_path),
        "manifest_sha256": _sha256(manifest_path),
    }
    if final_input_hashes != input_hashes:
        raise ValueError(f"partition files changed while being read: {runs_path}")
    manifest["_input_file_sha256"] = input_hashes
    return rows, manifest, runs_path


def _combine_partitions(
    partitions: list[tuple[list[dict], dict, Path]],
    *,
    expected_seeds: list[int],
    expected_regimes: list[int],
    expected_labels: list[str],
    reference: str,
) -> tuple[list[dict], dict, set[tuple[int, int]]]:
    if not partitions:
        raise ValueError("at least one benchmark partition is required")
    if len(expected_seeds) != len(set(expected_seeds)) or not expected_seeds:
        raise ValueError("expected weather seeds must be unique and non-empty")
    if len(expected_regimes) != len(set(expected_regimes)) or not expected_regimes:
        raise ValueError("expected regimes must be unique and non-empty")
    if len(expected_labels) != len(set(expected_labels)) or not expected_labels:
        raise ValueError("expected labels must be unique and non-empty")
    if reference not in expected_labels:
        raise ValueError(f"reference {reference!r} is absent from expected labels")

    manifests = [manifest for _, manifest, _ in partitions]
    first = manifests[0]
    incompatible = {
        key: [manifest.get(key) for manifest in manifests]
        for key in IDENTITY_KEYS
        if any(manifest.get(key) != first.get(key) for manifest in manifests[1:])
    }
    if incompatible:
        raise ValueError(f"incompatible benchmark partitions: {incompatible}")

    expected_seeds = sorted(expected_seeds)
    expected_regimes = sorted(expected_regimes)
    full_design = first["full_design"]
    expected_design = {
        "batch_id": first["batch_id"],
        "horizon_days": first["horizon_days"],
        "labels": expected_labels,
        "reference": reference,
        "weather_seeds": expected_seeds,
        "regime_idxs": expected_regimes,
    }
    if full_design != expected_design:
        raise ValueError(
            f"CLI expected design does not match partition full_design: "
            f"expected={expected_design}, manifest={full_design}"
        )

    rows = [row for partition_rows, _, _ in partitions for row in partition_rows]
    cells = [(row["label"], row["seed"], row["regime_idx"]) for row in rows]
    if len(cells) != len(set(cells)):
        duplicates = sorted({cell for cell in cells if cells.count(cell) > 1})
        raise ValueError(f"duplicate controller/weather/regime cells: {duplicates}")
    expected_cells = set(
        itertools.product(expected_labels, expected_seeds, expected_regimes)
    )
    observed_cells = set(cells)
    if observed_cells != expected_cells or len(rows) != len(expected_cells):
        raise ValueError(
            "incomplete global Cartesian grid; "
            f"missing={sorted(expected_cells - observed_cells)}, "
            f"unexpected={sorted(observed_cells - expected_cells)}, "
            f"rows={len(rows)}, expected_rows={len(expected_cells)}"
        )

    label_order = {label: index for index, label in enumerate(expected_labels)}
    rows.sort(key=lambda row: (label_order[row["label"]], row["seed"], row["regime_idx"]))
    reference_cells = {
        (row["seed"], row["regime_idx"])
        for row in rows
        if row["label"] == reference
    }
    return rows, first, reference_cells


def _resolve_input(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _verify_current_identity(manifest: dict, root: Path) -> None:
    config_paths = [_resolve_input(root, path) for path in manifest["config_sha256"]]
    checkpoint_paths = [
        _resolve_input(root, path) for path in manifest["checkpoint_sha256"]
    ]
    calibration_paths = [
        _resolve_input(root, path) for path in manifest["calibration_sha256"]
    ]
    source_hash, config_hashes, checkpoint_hashes = _experiment_fingerprint(
        root, config_paths, checkpoint_paths
    )
    calibration_hashes = _hash_paths(root, calibration_paths)
    artifact_hashes = dict(sorted({**checkpoint_hashes, **calibration_hashes}.items()))
    current = {
        "source_fingerprint_sha256": source_hash,
        "config_sha256": config_hashes,
        "checkpoint_sha256": checkpoint_hashes,
        "calibration_sha256": calibration_hashes,
        "artifact_sha256": artifact_hashes,
        "runtime_versions": _runtime_versions(),
    }
    expected = {key: manifest[key] for key in current}
    drift = {
        key: {"manifest": expected[key], "current": current[key]}
        for key in current
        if current[key] != expected[key]
    }
    if drift:
        raise ValueError(f"current benchmark inputs differ from manifests: {drift}")


def _parse_labels(text: str) -> list[str]:
    labels = [item.strip() for item in text.split(",") if item.strip()]
    if not labels:
        raise ValueError("at least one expected label is required")
    if len(labels) != len(set(labels)):
        raise ValueError(f"expected labels contain duplicates: {labels}")
    return labels


def _input_provenance(partitions: list[tuple[list[dict], dict, Path]]) -> list[dict]:
    provenance = []
    for _, manifest, runs_path in partitions:
        manifest_path = runs_path.parent / "manifest.json"
        current = {
            "runs_sha256": _sha256(runs_path),
            "manifest_sha256": _sha256(manifest_path),
        }
        if current != manifest.get("_input_file_sha256"):
            raise ValueError(f"partition files changed after validation: {runs_path}")
        provenance.append(
            {
                "runs_path": str(runs_path),
                "runs_sha256": current["runs_sha256"],
                "manifest_path": str(manifest_path),
                "manifest_sha256": current["manifest_sha256"],
            }
        )
    return provenance


def _create_output_dir(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", default="icmpc_default")
    parser.add_argument(
        "--protocol",
        choices=(PRIMARY_PROTOCOL, MECHANISM_PROTOCOL),
        default=PRIMARY_PROTOCOL,
        help="strict merge gate: seven-controller primary or four-way context mechanism",
    )
    parser.add_argument("--expected-seeds", required=True)
    parser.add_argument("--expected-regime-idxs", required=True)
    parser.add_argument(
        "--expected-labels",
        required=True,
        help="comma-separated controller labels in canonical order",
    )
    args = parser.parse_args()

    expected_seeds = parse_seeds(args.expected_seeds)
    expected_regimes = parse_seeds(args.expected_regime_idxs)
    expected_labels = _parse_labels(args.expected_labels)
    if args.protocol == MECHANISM_PROTOCOL and args.reference != "icmpc_default":
        raise ValueError("mechanism merge requires reference='icmpc_default'")
    _validate_formal_design(
        expected_seeds=expected_seeds,
        expected_regimes=expected_regimes,
        expected_labels=expected_labels,
        n_inputs=len(args.inputs),
        protocol=args.protocol,
    )

    partitions = [
        _load_partition(path.resolve(), protocol=args.protocol) for path in args.inputs
    ]
    rows, first, reference_cells = _combine_partitions(
        partitions,
        expected_seeds=expected_seeds,
        expected_regimes=expected_regimes,
        expected_labels=expected_labels,
        reference=args.reference,
    )
    _validate_formal_design(
        expected_seeds=expected_seeds,
        expected_regimes=expected_regimes,
        expected_labels=expected_labels,
        n_inputs=len(args.inputs),
        horizon_days=first["horizon_days"],
        protocol=args.protocol,
    )
    root = Path(__file__).resolve().parents[1]
    _verify_current_identity(first, root)
    inputs = _input_provenance(partitions)

    output = args.output.resolve()
    _create_output_dir(output)

    summary = summarize(rows)
    tests = paired_tests(rows, args.reference)
    write_rows_csv(rows, output / "runs.csv")
    write_summary_csv(summary, output / "summary.csv")
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "paired_effects.json").write_text(
        json.dumps(tests, indent=2, sort_keys=True), encoding="utf-8"
    )
    plot_summary(summary, output / "comparison.png")
    if _input_provenance(partitions) != inputs:
        raise ValueError("benchmark partition inputs changed during merge")
    provenance = {
        "schema_version": 2,
        "status": "completed",
        "input_files": inputs,
        "reference": args.reference,
        "n_partitions": len(partitions),
        "n_rows": len(rows),
        "n_cells_per_controller": len(reference_cells),
        "expected_weather_seeds": sorted(expected_seeds),
        "expected_regime_idxs": sorted(expected_regimes),
        "expected_labels": expected_labels,
        "full_design": first["full_design"],
        "full_design_sha256": first["full_design_sha256"],
        "batch_identity_sha256": first["batch_identity_sha256"],
        "design": "fully crossed weather-seed x fixed simulation regime",
        "descriptive_axes": ["weather_seed", "fixed_simulation_regime"],
        "descriptive_range_method": DESCRIPTIVE_CROSSED_RANGE_METHOD,
        "descriptive_range_interpretation": DESCRIPTIVE_RANGE_INTERPRETATION,
        "horizon_days": first["horizon_days"],
        "source_fingerprint_sha256": first["source_fingerprint_sha256"],
        "config_sha256": first["config_sha256"],
        "checkpoint_sha256": first["checkpoint_sha256"],
        "calibration_sha256": first["calibration_sha256"],
        "artifact_sha256": first["artifact_sha256"],
        "runtime_versions": first["runtime_versions"],
        "formal_comparison_contract": first["formal_comparison_contract"],
    }
    if args.protocol == MECHANISM_PROTOCOL:
        provenance["protocol"] = MECHANISM_PROTOCOL
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"wrote merged benchmark to {output}")


if __name__ == "__main__":
    main()
