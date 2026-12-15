import copy
import json
import sys
from pathlib import Path

import pytest

from common.config import load_config
from experiments.registry import experiment_id
from scripts import run_35day_benchmark as benchmark
from scripts.merge_35day_benchmarks import _verify_current_identity


def _safe_metrics():
    values = {metric: 1.0 for metric in [*benchmark.LEGACY_ROW_METRICS, *benchmark.METRICS]}
    values["fallback_rate"] = 0.0
    values["solver_nonoptimal"] = 0.0
    return values


def test_calibration_sha_changes_experiment_registry_identity():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "baseline_thermostat.yaml")
    common = {
        "backend": "thermostat",
        "source_tree_sha256": "source",
    }
    first = experiment_id(
        cfg, {**common, "biological_calibration_sha256": "calibration-a"}
    )
    second = experiment_id(
        cfg, {**common, "biological_calibration_sha256": "calibration-b"}
    )
    assert first != second


def test_partition_marks_integrity_drift_and_raises(tmp_path, monkeypatch):
    original_snapshot = benchmark._fingerprint_snapshot
    calls = 0

    def drifting_snapshot(*args, **kwargs):
        nonlocal calls
        calls += 1
        snapshot = original_snapshot(*args, **kwargs)
        if calls >= 2:
            snapshot = copy.deepcopy(snapshot)
            snapshot["source_fingerprint_sha256"] = "drifted-source"
        return snapshot

    monkeypatch.setattr(benchmark, "_fingerprint_snapshot", drifting_snapshot)
    monkeypatch.setattr(
        benchmark,
        "_validate_formal_comparison_contract",
        lambda *_args, **_kwargs: {"schema_version": 1, "test_only": True},
    )
    monkeypatch.setattr(benchmark, "_calibration_paths", lambda *_args: [])
    monkeypatch.setattr(
        benchmark,
        "run",
        lambda *_args, **_kwargs: (None, None, None, _safe_metrics()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_35day_benchmark.py",
            "--configs",
            "configs/baseline_thermostat.yaml",
            "--seeds",
            "0",
            "--regime-idxs",
            "0",
            "--horizon-days",
            "0.02",
            "--summary-dir",
            str(tmp_path),
            "--reference",
            "thermostat_baseline",
            "--batch-id",
            "integrity-drift-test",
        ],
    )

    with pytest.raises(RuntimeError, match="inputs changed"):
        benchmark.main()

    manifests = list(tmp_path.glob("35day_*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["status"] == "failed_integrity"
    assert manifest["integrity_status"] == "failed"
    assert manifest["observed_rows"] == 1
    assert "source_fingerprint_sha256" in manifest["integrity_drift"]


def test_default_seven_controller_comparison_contract_is_fair_and_precise():
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]

    contract = benchmark._validate_formal_comparison_contract(
        configs, reference="icmpc_default", root=root
    )

    robust = contract["controller_roles"]["robust_mpc"]
    online = contract["controller_roles"]["online_ridge_mpc"]
    assert robust["description"].startswith("constraint_tightened_analytic_mpc")
    assert online["description"] == "physics_residual_online_ridge_mpc"
    assert online["n_context"] == 128
    assert online["checkpoint_field"] == "controller.online_ridge_checkpoint"
    assert contract["online_ridge_match"]["n_context"] == 128
    assert contract["online_ridge_match"]["robust_tightening"] is True
    assert contract["online_ridge_match"]["shared_transformer_checkpoint"] == (
        "results/icl_hybrid_v4/icl_surrogate.pt"
    )
    assert contract["online_ridge_match"]["shared_dataset_cache"].endswith(
        "policy_training_dataset_v2_stage_mean.npz"
    )
    assert contract["robust_comparator_limit"].endswith(
        "not min-max or stochastic robust MPC"
    )
    assert contract["shared_config"]["model"]["dt_seconds"] == 900
    assert contract["metric_contract"]["implementation"] == (
        "experiments.metrics.episode_metrics"
    )
    assert set(contract["common_physical_envelope"]) == {
        "actuator_limits",
        "climate_constraints",
        "economics",
    }
    assert len(contract["contract_sha256"]) == 64


def test_mechanism_comparison_contract_is_exact_and_merge_compatible():
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.MECHANISM_CONFIGS
    ]

    contract = benchmark._validate_mechanism_comparison_contract(
        configs, reference="icmpc_default", root=root
    )

    assert contract["protocol"] == "mechanism"
    assert contract["labels"] == benchmark.MECHANISM_LABELS
    assert {
        label: (role["n_context"], role["context_component_mode"])
        for label, role in contract["controller_roles"].items()
    } == {
        "icmpc_default": (128, "full"),
        "icmpc_no_context": (0, "full"),
        "icmpc_offset_only": (128, "offset_only"),
        "icmpc_jacobian_only": (128, "jacobian_only"),
    }
    assert {
        role["checkpoint_path"] for role in contract["controller_roles"].values()
    } == {"results/icl_hybrid_v4/icl_surrogate.pt"}
    assert len(contract["contract_sha256"]) == 64


def test_mechanism_contract_rejects_wrong_factor_checkpoint_or_other_change():
    root = Path(__file__).resolve().parents[1]

    def configs():
        return [
            ((root / value).resolve(), load_config(root / value))
            for value in benchmark.MECHANISM_CONFIGS
        ]

    wrong_mode = configs()
    wrong_mode[2][1].controller.context_component_mode = "full"
    with pytest.raises(ValueError, match="requires n_context"):
        benchmark._validate_mechanism_comparison_contract(
            wrong_mode, reference="icmpc_default", root=root
        )

    wrong_checkpoint = configs()
    wrong_checkpoint[3][1].controller.surrogate_checkpoint = "results/other/model.pt"
    with pytest.raises(ValueError, match="same surrogate checkpoint"):
        benchmark._validate_mechanism_comparison_contract(
            wrong_checkpoint, reference="icmpc_default", root=root
        )

    wrong_horizon = configs()
    wrong_horizon[3][1].controller.horizon += 1
    with pytest.raises(ValueError, match="differ only"):
        benchmark._validate_mechanism_comparison_contract(
            wrong_horizon, reference="icmpc_default", root=root
        )


def test_online_ridge_must_match_icl_context_and_mpc_contract():
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]
    online = next(
        cfg for _, cfg in configs if cfg.controller.kind == "online_ridge_mpc"
    )
    online.controller.n_context = 64

    with pytest.raises(ValueError, match="same 128-pair context"):
        benchmark._validate_formal_comparison_contract(
            configs, reference="icmpc_default", root=root
        )

    online.controller.n_context = 128
    online.controller.horizon += 1
    with pytest.raises(ValueError, match="forecast/horizon/objective/linearization"):
        benchmark._validate_formal_comparison_contract(
            configs, reference="icmpc_default", root=root
        )


def test_online_ridge_must_bind_the_same_transformer_checkpoint_as_icl():
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]
    online = next(
        cfg for _, cfg in configs if cfg.controller.kind == "online_ridge_mpc"
    )
    online.controller.surrogate_checkpoint = "results/other/icl_surrogate.pt"

    with pytest.raises(ValueError, match="same validation-selected transformer"):
        benchmark._validate_formal_comparison_contract(
            configs, reference="icmpc_default", root=root
        )


def test_online_ridge_checkpoint_is_in_checkpoint_and_artifact_closure(tmp_path):
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    icl_checkpoint = checkpoint_dir / "icl.pt"
    ridge_checkpoint = checkpoint_dir / "online_ridge.npz"
    dataset_cache = checkpoint_dir / "policy_training_dataset_v2_stage_mean.npz"
    training_manifest = checkpoint_dir / "training_manifest.json"
    icl_checkpoint.write_bytes(b"fixed ICL checkpoint")
    ridge_checkpoint.write_bytes(b"fixed online-ridge checkpoint")
    dataset_cache.write_bytes(b"fixed shared policy cache")
    training_manifest.write_bytes(b"fixed seed-selection manifest")
    for _, cfg in configs:
        if cfg.controller.kind == "in_context_mpc":
            cfg.controller.surrogate_checkpoint = str(icl_checkpoint)
        elif cfg.controller.kind == "online_ridge_mpc":
            cfg.controller.online_ridge_checkpoint = str(ridge_checkpoint)
            cfg.controller.surrogate_checkpoint = str(icl_checkpoint)

    checkpoint_paths = benchmark._controller_checkpoint_paths(root, configs)
    snapshot = benchmark._fingerprint_snapshot(
        root,
        [path for path, _ in configs],
        checkpoint_paths,
        [],
    )
    expected = {
        benchmark._path_key(root, icl_checkpoint),
        benchmark._path_key(root, ridge_checkpoint),
        benchmark._path_key(root, dataset_cache),
        benchmark._path_key(root, training_manifest),
    }
    assert set(snapshot["checkpoint_sha256"]) == expected
    assert snapshot["artifact_sha256"] == snapshot["checkpoint_sha256"]


def test_figure_five_requires_online_ridge_checkpoint_closure():
    # The figure scripts are not part of this repository, which publishes the code,
    # the records, and the plotted source data rather than the typesetting pipeline.
    make_figures = pytest.importorskip(
        "paper.make_figures", reason="figure scripts are not published here"
    )
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]
    contract = benchmark._validate_formal_comparison_contract(
        configs, reference="icmpc_default", root=root
    )
    checkpoint_hashes = {
        role["checkpoint_path"]: "a" * 64
        for role in contract["controller_roles"].values()
        if role["checkpoint_path"]
    }
    match = contract["online_ridge_match"]
    checkpoint_hashes.update(
        {
            match[field]: "a" * 64
            for field in (
                "shared_transformer_checkpoint",
                "shared_dataset_cache",
                "shared_training_manifest",
            )
        }
    )
    provenance = {"formal_comparison_contract": contract}
    make_figures._verify_closed_loop_method_contract(
        provenance, checkpoint_hashes
    )

    checkpoint_hashes.pop("results/online_ridge_v1/online_ridge_residual.npz")
    with pytest.raises(ValueError, match="online-ridge checkpoint-hash closure"):
        make_figures._verify_closed_loop_method_contract(
            provenance, checkpoint_hashes
        )


def test_formal_comparison_rejects_shared_model_mismatch():
    root = Path(__file__).resolve().parents[1]
    configs = [
        ((root / value).resolve(), load_config(root / value))
        for value in benchmark.DEFAULT_CONFIGS
    ]
    configs[1][1].model.dt_seconds = 1800

    with pytest.raises(ValueError, match="shared model/weather/calibration"):
        benchmark._validate_formal_comparison_contract(
            configs, reference="icmpc_default", root=root
        )


def test_merge_rechecks_calibration_artifact_on_disk(tmp_path):
    config = tmp_path / "configs" / "controller.yaml"
    calibration = tmp_path / "results" / "calibration.json"
    config.parent.mkdir(parents=True)
    calibration.parent.mkdir(parents=True)
    config.write_text("controller: test\n", encoding="utf-8")
    calibration.write_text('{"version": 1}\n', encoding="utf-8")

    source, configs, checkpoints = benchmark._experiment_fingerprint(
        tmp_path, [config], []
    )
    calibration_hashes = benchmark._hash_paths(tmp_path, [calibration])
    manifest = {
        "source_fingerprint_sha256": source,
        "config_sha256": configs,
        "checkpoint_sha256": checkpoints,
        "calibration_sha256": calibration_hashes,
        "artifact_sha256": calibration_hashes,
        "runtime_versions": benchmark._runtime_versions(),
    }
    _verify_current_identity(manifest, tmp_path)

    calibration.write_text('{"version": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="current benchmark inputs differ"):
        _verify_current_identity(manifest, tmp_path)
