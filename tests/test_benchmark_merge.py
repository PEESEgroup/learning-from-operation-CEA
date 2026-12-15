import csv
import itertools
import json

import pytest

from scripts.merge_35day_benchmarks import (
    MECHANISM_LABELS,
    _combine_partitions,
    _create_output_dir,
    _input_provenance,
    _load_partition,
    _validate_formal_design,
)
from scripts.run_35day_benchmark import (
    LEGACY_ROW_METRICS,
    METRICS,
    _canonical_sha256,
)

FORMAL_LABELS = (
    "thermostat_baseline",
    "pid_baseline",
    "det_mpc",
    "robust_mpc",
    "icmpc_default",
    "icmpc_no_context",
    "online_ridge_mpc",
)
FORMAL_REFERENCE = "icmpc_default"
ICL_CHECKPOINT = "results/icl_hybrid_v4/icl_surrogate.pt"
ONLINE_RIDGE_CHECKPOINT = "results/online_ridge_v1/online_ridge_residual.npz"
POLICY_CACHE = "results/icl_hybrid_v4/policy_training_dataset_v2_stage_mean.npz"
TRAINING_MANIFEST = "results/icl_hybrid_v4/training_manifest.json"


def _mechanism_contract(labels):
    expected = {
        "icmpc_default": (128, "full"),
        "icmpc_no_context": (0, "full"),
        "icmpc_offset_only": (128, "offset_only"),
        "icmpc_jacobian_only": (128, "jacobian_only"),
    }
    contract = {
        "schema_version": 2,
        "protocol": "mechanism",
        "labels": list(labels),
        "reference": FORMAL_REFERENCE,
        "controller_roles": {
            label: {
                "kind": "in_context_mpc",
                "n_context": expected[label][0],
                "context_component_mode": expected[label][1],
                "checkpoint_field": "controller.surrogate_checkpoint",
                "checkpoint_path": ICL_CHECKPOINT,
            }
            for label in labels
        },
    }
    contract["contract_sha256"] = _canonical_sha256(contract)
    return contract


def _formal_contract(labels):
    roles = {
        "thermostat_baseline": {
            "kind": "thermostat",
            "n_context": 0,
            "checkpoint_field": None,
            "checkpoint_path": None,
        },
        "pid_baseline": {
            "kind": "pid",
            "n_context": 0,
            "checkpoint_field": None,
            "checkpoint_path": None,
        },
        "det_mpc": {
            "kind": "det_mpc",
            "n_context": 0,
            "checkpoint_field": None,
            "checkpoint_path": None,
        },
        "robust_mpc": {
            "kind": "robust_mpc",
            "n_context": 0,
            "checkpoint_field": None,
            "checkpoint_path": None,
        },
        "icmpc_default": {
            "kind": "in_context_mpc",
            "n_context": 128,
            "checkpoint_field": "controller.surrogate_checkpoint",
            "checkpoint_path": ICL_CHECKPOINT,
        },
        "icmpc_no_context": {
            "kind": "in_context_mpc",
            "n_context": 0,
            "checkpoint_field": "controller.surrogate_checkpoint",
            "checkpoint_path": ICL_CHECKPOINT,
        },
        "online_ridge_mpc": {
            "kind": "online_ridge_mpc",
            "n_context": 128,
            "checkpoint_field": "controller.online_ridge_checkpoint",
            "checkpoint_path": ONLINE_RIDGE_CHECKPOINT,
        },
    }
    contract = {
        "schema_version": 2,
        "labels": list(labels),
        "reference": FORMAL_REFERENCE,
        "controller_roles": {label: roles[label] for label in labels},
        "online_ridge_match": {
            "reference": FORMAL_REFERENCE,
            "candidate": "online_ridge_mpc",
            "n_context": 128,
            "robust_tightening": True,
            "shared_transformer_checkpoint": ICL_CHECKPOINT,
            "shared_dataset_cache": POLICY_CACHE,
            "shared_training_manifest": TRAINING_MANIFEST,
        },
    }
    contract["contract_sha256"] = _canonical_sha256(contract)
    return contract


def _write_partition(
    root,
    *,
    seeds=(0,),
    regimes=(0, 1),
    full_seeds=(0,),
    full_regimes=(0, 1),
    labels=FORMAL_LABELS,
    reference=FORMAL_REFERENCE,
    status="completed",
    integrity_status="verified",
    row_status="ok",
    row_error="",
    drop=None,
    metric_override=None,
    source="source",
    schema=2,
):
    root.mkdir(parents=True)
    labels = list(labels)
    seeds = list(seeds)
    regimes = list(regimes)
    full_seeds = list(full_seeds)
    full_regimes = list(full_regimes)
    label_to_config = {label: f"configs/{label}.yaml" for label in labels}
    config_hashes = {path: f"hash-{label}" for label, path in label_to_config.items()}
    calibration_hashes = {
        "results/calibration/lettuce_biology_v3/calibration.json": "calibration-hash"
    }
    checkpoint_hashes = {
        ICL_CHECKPOINT: "icl-checkpoint-hash",
        ONLINE_RIDGE_CHECKPOINT: "online-ridge-checkpoint-hash",
        POLICY_CACHE: "policy-cache-hash",
        TRAINING_MANIFEST: "training-manifest-hash",
    }
    mechanism = labels == list(MECHANISM_LABELS)
    if mechanism:
        checkpoint_hashes = {ICL_CHECKPOINT: "icl-checkpoint-hash"}
    artifact_hashes = dict(sorted({**checkpoint_hashes, **calibration_hashes}.items()))
    fingerprint = {
        "source_fingerprint_sha256": source,
        "config_sha256": config_hashes,
        "checkpoint_sha256": checkpoint_hashes,
        "calibration_sha256": calibration_hashes,
        "artifact_sha256": artifact_hashes,
        "runtime_versions": {"python": "test"},
    }
    batch_id = "batch-test"
    full_design = {
        "batch_id": batch_id,
        "horizon_days": 35.0,
        "labels": labels,
        "reference": reference,
        "weather_seeds": full_seeds,
        "regime_idxs": full_regimes,
    }
    full_design_sha = _canonical_sha256(full_design)
    batch_identity = {
        "batch_id": batch_id,
        "full_design_sha256": full_design_sha,
        **fingerprint,
    }
    if mechanism:
        batch_identity = {"protocol": "mechanism", **batch_identity}
    batch_identity_sha = _canonical_sha256(batch_identity)
    expected_rows = len(labels) * len(seeds) * len(regimes)
    manifest = {
        "schema_version": schema,
        "status": status,
        "integrity_status": integrity_status,
        "horizon_days": 35.0,
        "labels": labels,
        "label_to_config": label_to_config,
        "weather_seeds": seeds,
        "regime_idxs": regimes,
        "batch_id": batch_id,
        "full_design": full_design,
        "full_design_sha256": full_design_sha,
        "batch_identity_sha256": batch_identity_sha,
        "partition_identity_sha256": _canonical_sha256(
            {
                "batch_identity_sha256": batch_identity_sha,
                "weather_seeds": seeds,
                "regime_idxs": regimes,
            }
        ),
        "expected_rows": expected_rows,
        "observed_rows": expected_rows,
        "final_identity_sha256": _canonical_sha256(fingerprint),
        "design": "fully crossed weather-seed x fixed simulation regime",
        "descriptive_axes": ["weather_seed", "fixed_simulation_regime"],
        "descriptive_range_interpretation": (
            "finite-design sensitivity only; not a population confidence interval"
        ),
        "formal_comparison_contract": (
            _mechanism_contract(labels) if mechanism else _formal_contract(labels)
        ),
        **fingerprint,
    }
    if mechanism:
        manifest["protocol"] = "mechanism"
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    fields = [
        "label",
        "config",
        "seed",
        "regime_idx",
        "horizon_days",
        "status",
        "error",
        *LEGACY_ROW_METRICS,
        *METRICS,
    ]
    rows = []
    for label, seed, regime in itertools.product(labels, seeds, regimes):
        if drop == (label, seed, regime):
            continue
        metrics = {metric: 1.0 for metric in [*LEGACY_ROW_METRICS, *METRICS]}
        metrics["fallback_rate"] = 0.0
        metrics["solver_nonoptimal"] = 0.0
        if metric_override:
            metrics.update(metric_override)
        rows.append(
            {
                "label": label,
                "config": label_to_config[label],
                "seed": seed,
                "regime_idx": regime,
                "horizon_days": 35.0,
                "status": row_status,
                "error": row_error,
                **metrics,
            }
        )
    with (root / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_complete_schema_v2_partition_is_accepted(tmp_path):
    rows, manifest, path = _load_partition(_write_partition(tmp_path / "partition"))
    assert len(rows) == 14
    assert manifest["status"] == "completed"
    assert manifest["integrity_status"] == "verified"
    assert path.name == "runs.csv"


def test_schema_v1_is_rejected_for_formal_merge(tmp_path):
    root = _write_partition(tmp_path / "partition", schema=1)
    with pytest.raises(ValueError, match="schema-v1"):
        _load_partition(root)


def test_non_ok_partition_is_rejected(tmp_path):
    root = _write_partition(tmp_path / "partition", row_status="skipped")
    with pytest.raises(ValueError, match="non-ok"):
        _load_partition(root)


def test_non_empty_error_is_rejected(tmp_path):
    root = _write_partition(tmp_path / "partition", row_error="solver failed")
    with pytest.raises(ValueError, match="non-empty benchmark error"):
        _load_partition(root)


def test_incomplete_partition_is_rejected(tmp_path):
    root = _write_partition(
        tmp_path / "partition", drop=("online_ridge_mpc", 0, 1)
    )
    with pytest.raises(ValueError, match="row-count mismatch"):
        _load_partition(root)


@pytest.mark.parametrize(
    ("metric", "value", "message"),
    [
        ("profit", float("nan"), "non-finite"),
        ("energy", float("inf"), "non-finite"),
        ("fallback_rate", 1.0, "non-zero fallback_rate"),
        ("solver_nonoptimal", 1.0, "non-zero solver_nonoptimal"),
    ],
)
def test_unsafe_metric_is_rejected(tmp_path, metric, value, message):
    root = _write_partition(
        tmp_path / "partition", metric_override={metric: value}
    )
    with pytest.raises(ValueError, match=message):
        _load_partition(root)


def test_fifteen_single_cell_partitions_form_exact_105_row_grid(tmp_path):
    labels = FORMAL_LABELS
    partitions = []
    for seed in range(3):
        for regime in range(5):
            root = _write_partition(
                tmp_path / f"s{seed}_r{regime}",
                seeds=(seed,),
                regimes=(regime,),
                full_seeds=(0, 1, 2),
                full_regimes=(0, 1, 2, 3, 4),
                labels=labels,
                reference="icmpc_default",
            )
            partitions.append(_load_partition(root))

    rows, manifest, reference_cells = _combine_partitions(
        partitions,
        expected_seeds=[0, 1, 2],
        expected_regimes=[0, 1, 2, 3, 4],
        expected_labels=list(labels),
        reference="icmpc_default",
    )
    assert len(rows) == 105
    assert len(reference_cells) == 15
    assert manifest["full_design"]["weather_seeds"] == [0, 1, 2]


def test_mechanism_protocol_accepts_exact_four_way_sixty_row_grid(tmp_path):
    partitions = []
    for seed in range(3):
        for regime in range(5):
            root = _write_partition(
                tmp_path / f"mechanism_s{seed}_r{regime}",
                seeds=(seed,),
                regimes=(regime,),
                full_seeds=(0, 1, 2),
                full_regimes=(0, 1, 2, 3, 4),
                labels=MECHANISM_LABELS,
                reference=FORMAL_REFERENCE,
            )
            partitions.append(_load_partition(root, protocol="mechanism"))

    _validate_formal_design(
        expected_seeds=[0, 1, 2],
        expected_regimes=[0, 1, 2, 3, 4],
        expected_labels=list(MECHANISM_LABELS),
        n_inputs=15,
        horizon_days=35.0,
        protocol="mechanism",
    )
    rows, _, reference_cells = _combine_partitions(
        partitions,
        expected_seeds=[0, 1, 2],
        expected_regimes=[0, 1, 2, 3, 4],
        expected_labels=list(MECHANISM_LABELS),
        reference=FORMAL_REFERENCE,
    )
    assert len(rows) == 60
    assert len(reference_cells) == 15
    assert [row["label"] for row in rows[::15]] == list(MECHANISM_LABELS)


def test_mechanism_protocol_rejects_wrong_label_order_or_primary_contract(tmp_path):
    wrong_order = list(MECHANISM_LABELS)
    wrong_order[-2:] = reversed(wrong_order[-2:])
    with pytest.raises(ValueError, match="exact order"):
        _validate_formal_design(
            expected_seeds=[0, 1, 2],
            expected_regimes=[0, 1, 2, 3, 4],
            expected_labels=wrong_order,
            n_inputs=15,
            horizon_days=35.0,
            protocol="mechanism",
        )

    primary = _write_partition(tmp_path / "primary")
    with pytest.raises(ValueError, match="partition protocol mismatch"):
        _load_partition(primary, protocol="mechanism")


def test_formal_design_rejects_transposed_or_smoke_axes():
    with pytest.raises(ValueError, match="weather seeds exactly"):
        _validate_formal_design(
            expected_seeds=[0, 1, 2, 3, 4],
            expected_regimes=[0, 1, 2],
            expected_labels=list(FORMAL_LABELS),
            n_inputs=15,
            horizon_days=35.0,
        )

    with pytest.raises(ValueError, match="only 35.0-day"):
        _validate_formal_design(
            expected_seeds=[0, 1, 2],
            expected_regimes=[0, 1, 2, 3, 4],
            expected_labels=list(FORMAL_LABELS),
            n_inputs=15,
            horizon_days=0.02,
        )


def test_formal_design_requires_all_fifteen_partitions():
    with pytest.raises(ValueError, match="exactly 15"):
        _validate_formal_design(
            expected_seeds=[0, 1, 2],
            expected_regimes=[0, 1, 2, 3, 4],
            expected_labels=list(FORMAL_LABELS),
            n_inputs=14,
            horizon_days=35.0,
        )


def test_overlapping_seed_regime_partition_is_rejected(tmp_path):
    first = _load_partition(
        _write_partition(
            tmp_path / "first",
            seeds=(0,),
            regimes=(0,),
            full_seeds=(0,),
            full_regimes=(0,),
        )
    )
    second = _load_partition(
        _write_partition(
            tmp_path / "second",
            seeds=(0,),
            regimes=(0,),
            full_seeds=(0,),
            full_regimes=(0,),
        )
    )
    with pytest.raises(ValueError, match="duplicate controller"):
        _combine_partitions(
            [first, second],
            expected_seeds=[0],
            expected_regimes=[0],
            expected_labels=list(FORMAL_LABELS),
            reference=FORMAL_REFERENCE,
        )


def test_diagonal_only_design_is_rejected(tmp_path):
    partitions = [
        _load_partition(
            _write_partition(
                tmp_path / f"p{seed}",
                seeds=(seed,),
                regimes=(seed,),
                full_seeds=(0, 1),
                full_regimes=(0, 1),
            )
        )
        for seed in (0, 1)
    ]
    with pytest.raises(ValueError, match="incomplete global Cartesian grid"):
        _combine_partitions(
            partitions,
            expected_seeds=[0, 1],
            expected_regimes=[0, 1],
            expected_labels=list(FORMAL_LABELS),
            reference=FORMAL_REFERENCE,
        )


def test_partition_identity_mismatch_is_rejected(tmp_path):
    first = _load_partition(_write_partition(tmp_path / "first", source="source-a"))
    second = _load_partition(_write_partition(tmp_path / "second", source="source-b"))
    with pytest.raises(ValueError, match="incompatible benchmark partitions"):
        _combine_partitions(
            [first, second],
            expected_seeds=[0],
            expected_regimes=[0, 1],
            expected_labels=list(FORMAL_LABELS),
            reference=FORMAL_REFERENCE,
        )


def test_online_ridge_checkpoint_must_close_into_artifact_hashes(tmp_path):
    root = _write_partition(tmp_path / "partition")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact_sha256"].pop(ONLINE_RIDGE_CHECKPOINT)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact hash closure"):
        _load_partition(root)


def test_input_provenance_hashes_manifest_and_runs(tmp_path):
    partition = _load_partition(_write_partition(tmp_path / "partition"))
    provenance = _input_provenance([partition])
    assert len(provenance) == 1
    assert len(provenance[0]["runs_sha256"]) == 64
    assert len(provenance[0]["manifest_sha256"]) == 64


def test_input_mutation_after_validation_is_rejected(tmp_path):
    partition = _load_partition(_write_partition(tmp_path / "partition"))
    runs_path = partition[2]
    runs_path.write_text(
        runs_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="changed after validation"):
        _input_provenance([partition])


def test_merge_output_directory_is_never_overwritten(tmp_path):
    output = tmp_path / "formal-output"
    _create_output_dir(output)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _create_output_dir(output)
