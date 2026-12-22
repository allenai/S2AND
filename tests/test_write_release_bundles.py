"""Publish and validate the Minimal release with real frozen linker tasks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import read_arrow_collection_root
from s2and.arrow_provenance import PROVENANCE_FILENAME
from s2and.arrow_tables import write_name_counts_index
from s2and.featurizer import DEFAULT_FEATURE_GROUPS, FeaturizationInfo
from s2and.incremental_linking.features import promoted_linker_feature_columns
from s2and.production_bundle import write_pairwise_production_bundle
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.block_roles import load_block_roles
from scripts.common.plan_datasets import benchmark_source_digests
from scripts.common.release_root_checks import (
    EXTRA_MAIN_TRAIN_DIR,
    TRAINING_CONFIG,
    pairwise_release_files,
    validate_release_root,
)
from scripts.common.stage0_invariants import fit_pool_task_content_digest
from scripts.linker import build_linker_inputs, train_linker_and_finalize
from scripts.linker.build_linker_task_tables import build_linker_task_tables
from scripts.pairwise.production_supervision import write_extra_main_train_bundle
from scripts.release.write_release_bundles import main, write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import tiny_name_counts_tuple
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_dataset
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.stage0_world import build_stage0_world
from tests.test_giant_eps_release import stamp_test_model, synthetic_final_decision

pytestmark = pytest.mark.tooling


def _write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _stage_pairwise(work: Path, counts: Path, permissions: dict[str, str], *, fixed_dataset: str = "augmented") -> Path:
    sources = work / "benchmark_source"
    write_pairwise_dataset(sources, "qian")
    write_pairwise_dataset(sources, fixed_dataset)["clusters"].unlink()
    fixed_source = sources / fixed_dataset
    for split, right in (("train", "1"), ("val", "2"), ("test", "3")):
        (fixed_source / f"{split}_pairs.csv").write_text(
            f"signature_id_1,signature_id_2,label\nsignature-0-0,signature-0-{right},1\n", encoding="utf-8"
        )
    fixed_pairs = [{"signature_id_1": "signature-0-0", "signature_id_2": "signature-0-3", "label": 1}]
    if fixed_dataset == "augmented":
        _write(fixed_source / "test_pairs.json", fixed_pairs)
    qian = convert_release_arrow(sources, "qian", work / "benchmarks", counts, redact_emails=True)
    fixed = convert_release_arrow(
        sources,
        fixed_dataset,
        work / ("pairwise" if fixed_dataset == "augmented" else "benchmarks"),
        counts,
        redact_emails=True,
    )
    fixed_heldout = fixed if fixed_dataset == "augmented" else work / "pairwise/heldout" / fixed_dataset
    pairs = [{"signature_id_1": "signature-0-0", "signature_id_2": "signature-0-1", "label": 1}]
    heldout = work / "pairwise/heldout/qian"
    plan_path = work / "pairwise/model_plan.json"
    roles = {
        "qian": {
            "arrow": qian / "manifest.json",
            "clusters": qian / "qian_clusters.json",
            "heldout_pairs": _write(heldout / "test_pairs.json", pairs),
            "heldout_blocks": _write(heldout / "test_blocks.json", {"a adams": ["signature-0-0", "signature-0-1"]}),
            "dev_splits": _write(
                work / "pairwise/dev_splits/qian.json",
                {"train": ["a baker"], "val": ["a clark"], "unused_internal_test": ["a davis"]},
            ),
            "excluded_signatures": _write(work / "pairwise/excluded/qian.json", ["signature-0-3"]),
            "unknown_signatures": _write(qian / "restored_unknown_signature_ids_qian.json", ["signature-0-3"]),
        },
        fixed_dataset: {
            "arrow": fixed / "manifest.json",
            "train_pairs": fixed / "train_pairs.csv",
            "val_pairs": fixed / "val_pairs.csv",
            "heldout_pairs": _write(fixed_heldout / "test_pairs.json", fixed_pairs),
        },
    }
    receipt = _write(
        work / "pairwise/permissions.json",
        {
            "permission_sha256": permissions,
            "dataset_source_sha256": {
                name: benchmark_source_digests(sources / name, files["heldout_pairs"]) for name, files in roles.items()
            },
        },
    )
    return _write(
        plan_path,
        {
            "release_version": "1.5",
            "permissions_sha256": sha256_file(receipt),
            "eps": {"grid": [0.5, 0.6], "minimum_dataset_f1": 0.0, "minimum_signature_weighted_f1": 0.0},
            "datasets": {
                name: {
                    role: {
                        "path": f"../{path.relative_to(work).as_posix()}",
                        "sha256": sha256_file(path),
                    }
                    for role, path in files.items()
                }
                for name, files in roles.items()
            },
        },
    )


@pytest.fixture(scope="module")
def _work_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work = tmp_path_factory.mktemp("release_bundles")
    counts, _ = write_name_counts_index(work, tiny_name_counts_tuple())
    private = work / "linker"
    private.mkdir()
    world = build_stage0_world(private, name_counts_index=Path(counts))
    permissions = _read(private / "requests/datasets/a_ross/request_source.json")["permission_sha256"]
    plan = load_model_plan(_stage_pairwise(work, Path(counts), permissions))
    authority = load_packaged_artifact_authority(name_counts_index_root=world.name_counts)
    pairwise = work / "pairwise-model"
    clusterer = write_synthetic_pairwise_bundle(
        work / "temporary-pairwise", artifact_hashes=authority.hashes, release_version=plan.release_version
    )
    write_pairwise_production_bundle(
        clusterer,
        pairwise,
        release_version=plan.release_version,
        eps_calibration="calibrated",
        pairwise_training_config={
            "input_artifact_hashes": authority.hashes,
            "source_dataset_names": list(plan.datasets),
            "model_plan_content_sha256": plan.content_sha256,
        },
        pairwise_training_summary={"training_scope": "synthetic"},
    )

    def singleton_seeds(blocks, *_args, **_kwargs):
        return {sid: [sid] for signatures in blocks.values() for sid in signatures}, None

    inputs = private / "linker-inputs"
    tasks = private / "linker-tasks"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            build_linker_inputs,
            "load_clusterer",
            lambda *_a, **_kw: SimpleNamespace(predict_from_arrow=singleton_seeds),
        )
        build_linker_inputs.build_linker_inputs(
            world.ledger, world.inputs.keys(), inputs, pairwise, queries_per_block=1
        )
    build_linker_task_tables(
        world.roles_path,
        inputs / "inputs.json",
        tasks,
        blocks=list(world.inputs),
        holdout_fraction=1,
        identity_evidence=world.evidence_path,
    )
    features = promoted_linker_feature_columns()
    target = _write(
        private / "linker-target.json",
        {"feature_count": len(features), "features": features, "params": {"n_estimators": 2}, "metrics": {}},
    )
    train_linker_and_finalize.run(
        train_linker_and_finalize.build_parser().parse_args(
            [
                f"--linker-task-manifest={tasks / 'linker_tasks.json'}",
                f"--block-role-assignments={world.roles_path}",
                f"--target-json={target}",
                f"--pairwise-model-path={pairwise}",
                f"--name-counts-index-root={counts}",
                f"--output-dir={work / 'trained'}",
                "--gate-cutoffs",
                "0.63",
                "0.81",
                "--n-jobs=1",
            ]
        )
    )
    # A fresh fit carries provisional cutoffs; the reviewed stamp makes it publishable.
    trained = work / "trained/pairwise-model"
    assert (trained / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").exists()
    eps = _read(trained / "clusterer.json")["cluster_model"]["eps"]
    stamp_test_model(trained, work / "stamped-model", eps, (0.63, 0.81))
    task_path = tasks / "linker_tasks.json"
    task_manifest = _read(task_path)
    # The fixture has a private gate block. A gate table and its receipt never reach the public fit pool.
    gate = tasks / "gate_thresh.parquet"
    pq.write_table(pa.table({"dataset": ["c lane"], "private": ["gate"]}), gate)
    task_manifest["tables"]["gate_thresh"] = {"path": gate.name, "sha256": sha256_file(gate), "blocks": {"c lane": {}}}
    _write(task_path, task_manifest)
    for directory in (
        ".private",
        ".linker-work",
        "mining-inputs",
        "mined",
        "evidence",
        "source",
        ".qian.staging-0",
        ".qian.previous-0",
    ):
        _write(work / directory / "private.json", {"note": "private"})
    return work


@pytest.fixture
def work(_work_template: Path, tmp_path: Path) -> Path:
    root = tmp_path / "work"
    copy_template(_work_template, root)
    return root


def _options(work: Path) -> dict[str, Any]:
    return {
        "model": work / "stamped-model",
        "decision": synthetic_final_decision(work / "stamped-model", work / "linker/roles.json"),
        "linker_tasks": work / "linker/linker-tasks/linker_tasks.json",
        "block_role_assignments": work / "linker/roles.json",
    }


def _rebind_training_config(options: dict[str, Any], **fields: Any) -> None:
    model = options["model"]
    config = model / TRAINING_CONFIG
    _write(config, _read(config) | fields)
    manifest = _read(model / "manifest.json")
    manifest["sha256"][TRAINING_CONFIG] = sha256_file(config)
    _write(model / "manifest.json", manifest)
    options["decision"] = synthetic_final_decision(model, options["block_role_assignments"])


def _extra_main_train(work: Path, **provenance: Any) -> Path:
    """Write a numeric main-head supplement beside its private pair lists, as the producer does."""
    source = work / "extra-main-train"
    columns = len(FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS)).get_feature_names())
    manifest = write_extra_main_train_bundle(
        source,
        np.linspace(0, 1, 4 * columns, dtype=np.float32).reshape(4, columns),
        np.array([1, 0, 1, 0], dtype=np.int8),
        name_counts_manifest_sha256=sha256_file(work / "name_counts_index/manifest.json"),
        sources={"B_sparse_gold": {"rows": 4}},
        provenance=provenance,
    )
    for name in ("B.parquet", "L.parquet"):
        pq.write_table(pa.table({"block": ["a ross"], "left_id": ["signature-0-0"]}), source / name)
    return manifest


def _bind_extra_main_train(options: dict[str, Any], manifest: Path, **changes: str) -> None:
    payload = _read(manifest)
    binding = {
        "manifest_sha256": sha256_file(manifest),
        "npz_sha256": payload["npz_sha256"],
        "name_counts_manifest_sha256": payload["name_counts_manifest_sha256"],
        "rows": payload["rows"],
        "repeat": 6,
    }
    _rebind_training_config(options, extra_main_train=binding | changes)


def _user_root(bundles: Path, root: Path) -> Path:
    shutil.copytree(bundles / "inference", root)
    shutil.copytree(bundles / "dataset", root, dirs_exist_ok=True)
    return root


def _nothing_published(output: Path) -> None:
    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.staging-*"))


def test_publish_fit_pool_and_open_merged_release(work: Path, tmp_path: Path) -> None:
    bundles = tmp_path / "release"
    options = _options(work)
    for directory in ("benchmarks/qian", "linker/requests/datasets/a_ross", "name_counts_index"):
        _write(work / directory / ".staging-0/private.json", {"contact": "private@example.org"})
    main(
        [f"--data-root={work}", f"--output-root={bundles}"]
        + [f"--{name.replace('_', '-')}={value}" for name, value in options.items()]
    )
    assert {path.name for path in bundles.iterdir()} == {"inference", "dataset"}
    assert not list(bundles.rglob("private.json"))
    assert {path.name for path in (bundles / "inference").iterdir()} == {
        "LICENSE.txt",
        "name_counts_index",
        "production_model_v1.5",
    }
    root = _user_root(bundles, tmp_path / "merged")
    assert validate_release_root(root)["dataset_manifest_count"] == 1
    assert {path.name for path in (root / "linker").iterdir()} == {"requests", "freeze", "tasks"}
    assert {path.name for path in (root / "linker/requests/datasets").iterdir()} == {"a_ross", "b_crane"}
    assert {path.name for path in (root / "linker/tasks").iterdir()} == {"manifest.json", "fit_pool.parquet", "seeds"}
    assert not list(root.rglob("request_source.json"))
    assert not list(root.rglob("gate_thresh*"))
    qian = root / "benchmarks/qian"
    manifest, legacy, version = read_arrow_collection_root(root / "manifest.json")
    assert (manifest, legacy, version) == ({"qian": qian / "manifest.json"}, {}, "1.5")
    assert _read(root / "manifest.json").keys() == {"kind", "format_version", "release_version", "dataset_manifests"}
    assert (root / "pairwise/model_plan.json").read_bytes() == (work / "pairwise/model_plan.json").read_bytes()
    for directory in ("benchmarks/qian", "pairwise/augmented", "linker/requests/datasets/a_ross"):
        assert (root / directory / "manifest.json").read_bytes() == (work / directory / "manifest.json").read_bytes()
    original_provenance = _read(work / "benchmarks/qian" / PROVENANCE_FILENAME)
    public_provenance = _read(qian / PROVENANCE_FILENAME)
    assert all("path" in entry for entry in original_provenance["sources"].values())
    assert all("path" not in entry for entry in public_provenance["sources"].values())
    assert _read(root / "checksums.json") == {
        path.relative_to(bundles / "dataset").as_posix(): sha256_file(path)
        for path in (bundles / "dataset").rglob("*")
        if path.is_file()
        and path.relative_to(bundles / "dataset").as_posix() not in {"manifest.json", "checksums.json"}
    }
    tasks = root / "linker/tasks"
    public = _read(tasks / "manifest.json")
    private = _read(options["linker_tasks"])
    assert public["tables"].keys() == {"fit_pool"}
    assert "linker_input_binding" not in public
    for block, spec in public["tables"]["fit_pool"]["blocks"].items():
        seed = private["tables"]["fit_pool"]["blocks"][block]["seeds"]
        assert (tasks / spec["seeds"]).read_bytes() == (options["linker_tasks"].parent / seed).read_bytes()
        assert "input_manifest" not in spec
    assert (
        fit_pool_task_content_digest(public, manifest_dir=tasks)
        == _read(options["model"] / "incremental_linker/metadata.json")["fit_pool_task_content_sha256"]
    )
    role_path = root / "linker/freeze/assignments.json"
    roles = load_block_roles(role_path, allow_fit_pool_projection=True)
    assert roles.projected
    assert roles.block_to_role == {"a ross": "fit_pool", "b crane": "fit_pool"}
    assert roles.pairwise_validation_blocks == {"b crane"}
    assert not (roles.block_orcids or roles.gate_block_orcids or roles.evidence_blocks)
    with pytest.raises(ValueError, match="Full frozen block roles required"):
        load_block_roles(role_path)
    with pytest.raises(ValueError, match="requires full frozen block roles"):
        roles.bindings_for({"a ross"})
    with pytest.raises(ValueError, match="requires full frozen block roles"):
        roles.require_current_exclusions()


def test_stage_data_without_model_and_refuse_existing_output(work: Path, tmp_path: Path) -> None:
    bundles = tmp_path / "release"
    result = write_release_bundles(work, bundles)
    assert result["files"]["inference"] == 6
    assert not (bundles / "dataset/linker").exists()
    assert (bundles / "dataset/LICENSE.txt").read_bytes() == Path("LICENSE-DATA").read_bytes()
    with pytest.raises(FileExistsError):
        write_release_bundles(work, bundles)
    with pytest.raises(ValueError, match="--linker-tasks requires"):
        write_release_bundles(work, tmp_path / "missing-model", linker_tasks=_options(work)["linker_tasks"])


def test_complete_model_requires_linker_artifacts(work: Path, tmp_path: Path) -> None:
    bundles = tmp_path / "release"
    model = _options(work)["model"]
    with pytest.raises(ValueError, match="requires --linker-tasks and --block-role-assignments"):
        write_release_bundles(work, bundles, model=model)
    _nothing_published(bundles)
    write_release_bundles(work, bundles)
    root = _user_root(bundles, tmp_path / "merged")
    shutil.copytree(model, root / "production_model_v1.5")
    with pytest.raises(ValueError, match="requires linker/ artifacts"):
        validate_release_root(root)


def test_stage_fixed_pair_benchmark(tmp_path: Path) -> None:
    work = tmp_path / "work"
    counts, _ = write_name_counts_index(work, tiny_name_counts_tuple())
    plan = load_model_plan(
        _stage_pairwise(work, Path(counts), dict.fromkeys(("s2ag", "abstracts"), "0" * 64), fixed_dataset="medline")
    )
    assert {
        Path("benchmarks/medline/train_pairs.csv"),
        Path("benchmarks/medline/val_pairs.csv"),
        Path("benchmarks/medline/test_pairs.csv"),
        Path("pairwise/heldout/medline/test_pairs.json"),
    } <= pairwise_release_files(work, plan)
    bundles = tmp_path / "release"
    write_release_bundles(work, bundles)
    root = _user_root(bundles, tmp_path / "merged")
    assert validate_release_root(root)["dataset_manifest_count"] == 2


def _replace_task_table(tasks: Path, table: pa.Table) -> None:
    payload = _read(tasks)
    spec = payload["tables"]["fit_pool"]
    path = tasks.parent / spec["path"]
    pq.write_table(table, path)
    spec["sha256"] = sha256_file(path)
    _write(tasks, payload)


def test_reject_changed_fit_pool_table(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    tasks = options["linker_tasks"]
    table = pq.read_table(tasks.parent / "fit_pool.parquet")
    labels = table.column("label")
    table = table.set_column(
        table.schema.get_field_index("label"),
        "label",
        pa.array([1 - label for label in labels.to_pylist()], labels.type),
    )
    _replace_task_table(tasks, table)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match="fit_pool_task_content_sha256 does not match"):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("permission", "Request permission digests differ"),
        ("plaintext", "Plaintext email scan"),
        ("smoke", "SMOKE_MODE_DO_NOT_SHIP"),
        ("mined", "trained with mined_pairs"),
        ("wrong_index_path", "must resolve to the publication root index"),
    ],
)
def test_publish_rejects_private_or_inconsistent_artifacts(
    work: Path,
    tmp_path: Path,
    change: str,
    message: str,
) -> None:
    options = _options(work)
    model = options["model"]
    if change == "permission":
        path = work / "linker/requests/datasets/a_ross/request_source.json"
        receipt = _read(path)
        receipt["permission_sha256"]["abstracts"] = "0" * 64
        _write(path, receipt)
    elif change == "plaintext":
        _write(work / "pairwise/population_corrections.json", {"note": "someone@example.org"})
    elif change == "mined":
        _rebind_training_config(options, mined_pairs={})
    elif change == "smoke":
        _write(model / "SMOKE_MODE_DO_NOT_SHIP.json", {})
    else:  # wrong_index_path
        path = work / "benchmarks/qian/manifest.json"
        manifest = _read(path)
        manifest["paths"]["name_counts_index"] = "../name_counts_index"
        _write(path, manifest)
        _rebind_arrow_manifest(work, "qian", path)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match=message):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


def test_check_dataset_checksums_after_sync(work: Path, tmp_path: Path) -> None:
    output = tmp_path / "release"
    write_release_bundles(work, output, **_options(work))
    root = _user_root(output, tmp_path / "merged")
    stray = root / "linker/tasks/gate_thresh.parquet"
    stray.touch()
    with pytest.raises(ValueError, match="Unexpected or missing release files: .*gate_thresh"):
        validate_release_root(root)
    stray.unlink()
    (root / "LICENSE.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset checksum mismatch: LICENSE.txt"):
        validate_release_root(root)
    (root / "checksums.json").unlink()
    with pytest.raises(FileNotFoundError):
        validate_release_root(root)


def test_publish_rejects_an_extra_request_arrow_column(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    request = work / "linker/requests/datasets/a_ross"
    signatures = request / "signatures.arrow"
    with pa.ipc.open_file(signatures) as reader:
        table = reader.read_all()
    table = table.append_column("private", pa.array([1] * len(table)))
    with pa.OSFile(str(signatures), "wb") as stream, pa.ipc.new_file(stream, table.schema) as writer:
        writer.write_table(table)
    manifest_path = request / "manifest.json"
    manifest = _read(manifest_path)
    manifest["files"]["signatures"] = {"sha256": sha256_file(signatures), "byte_count": signatures.stat().st_size}
    _write(manifest_path, manifest)
    receipt = request / "request_source.json"
    _write(receipt, _read(receipt) | {"dataset_manifest_sha256": sha256_file(manifest_path)})
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match="Unexpected columns in signatures.arrow.*private"):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


def test_publish_rejects_a_plan_without_the_permission_binding(work: Path, tmp_path: Path) -> None:
    plan_path = work / "pairwise/model_plan.json"
    plan = _read(plan_path)
    del plan["permissions_sha256"]
    _write(plan_path, plan)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match="binds pairwise/permissions.json"):
        write_release_bundles(work, bundles, **_options(work))
    _nothing_published(bundles)


def test_publish_requires_final_approval_for_the_same_candidate(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError):
        write_release_bundles(work, bundles, **(options | {"decision": None}))
    _nothing_published(bundles)
    # Successor release versions (e.g. 1.5.1, 1.6) must also enforce final CLEAR approval.
    plan_path = work / "pairwise/model_plan.json"
    original_plan = _read(plan_path)
    _write(plan_path, {**original_plan, "release_version": "1.5.1"})
    with pytest.raises(ValueError):
        write_release_bundles(work, bundles, **(options | {"decision": None}))
    _nothing_published(bundles)
    _write(plan_path, original_plan)
    record = _read(options["decision"])
    _write(options["decision"], {**record, "model_manifest_sha256": "b" * 64})
    with pytest.raises(ValueError):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


def test_publish_rejects_unreviewed_cutoffs(work: Path, tmp_path: Path) -> None:
    options = _options(work) | {"model": work / "trained/pairwise-model"}
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match="PROVISIONAL_CUTOFFS_DO_NOT_SHIP"):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


def _rebind_arrow_manifest(work: Path, name: str, manifest_path: Path) -> None:
    plan_path = work / "pairwise/model_plan.json"
    plan = _read(plan_path)
    plan["datasets"][name]["arrow"]["sha256"] = sha256_file(manifest_path)
    _write(plan_path, plan)


def test_public_release_validation_rejects_mismatched_fit_pool_without_report(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    bundles = tmp_path / "release"
    write_release_bundles(work, bundles, **options)

    merged = tmp_path / "merged"
    shutil.copytree(bundles / "inference", merged)
    shutil.copytree(bundles / "dataset", merged, dirs_exist_ok=True)
    # Public validation succeeds without any private training report.
    validate_release_root(merged)

    # Alter a published seed file and re-sync the dataset manifest + checksums.json.
    manifest_path = merged / "linker/tasks/manifest.json"
    manifest = _read(manifest_path)
    block, spec = next(iter(manifest["tables"]["fit_pool"]["blocks"].items()))
    seed_path = manifest_path.parent / spec["seeds"]
    seed_table = pq.read_table(seed_path)
    mutated = seed_table.set_column(
        1,
        "component_key",
        pa.array([f"mutated_{value}" for value in seed_table.column("component_key").to_pylist()]),
    )
    pq.write_table(mutated, seed_path)
    spec["seeds_sha256"] = sha256_file(seed_path)
    _write(manifest_path, manifest)

    checksums_path = merged / "checksums.json"
    checksums = _read(checksums_path)
    for rel in (
        manifest_path.relative_to(merged).as_posix(),
        seed_path.relative_to(merged).as_posix(),
    ):
        checksums[rel] = sha256_file(merged / rel)
    _write(checksums_path, checksums)

    with pytest.raises(ValueError, match="fit_pool_task_content_sha256 does not match"):
        validate_release_root(merged)


def test_publish_only_the_bound_extra_main_train(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    manifest = _extra_main_train(work)
    _bind_extra_main_train(options, manifest)
    bundles = tmp_path / "release"
    write_release_bundles(work, bundles, **options, extra_main_train=manifest.parent)
    staged = bundles / "dataset" / EXTRA_MAIN_TRAIN_DIR
    assert sorted(path.name for path in staged.iterdir()) == ["extra_main_train.json", "extra_main_train.npz"]
    for path in staged.iterdir():
        assert path.read_bytes() == (manifest.parent / path.name).read_bytes()
        assert _read(bundles / "dataset/checksums.json")[f"{EXTRA_MAIN_TRAIN_DIR}/{path.name}"] == sha256_file(path)
    assert not {"B.parquet", "L.parquet"} & {path.name for path in bundles.rglob("*")}
    root = _user_root(bundles, tmp_path / "merged")
    validate_release_root(root)
    # A synced private pair list fails even when checksums.json lists it.
    stray = root / EXTRA_MAIN_TRAIN_DIR / "B.parquet"
    shutil.copy2(manifest.parent / "B.parquet", stray)
    _write(
        root / "checksums.json",
        _read(root / "checksums.json") | {f"{EXTRA_MAIN_TRAIN_DIR}/B.parquet": sha256_file(stray)},
    )
    with pytest.raises(ValueError, match="requires exactly extra_main_train.json and extra_main_train.npz"):
        validate_release_root(root)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("omitted", "pass its --extra-main-train"),
        ("unbound", "trained without extra_main_train"),
        ("manifest_sha256", "differs from the model's extra_main_train.manifest_sha256"),
        ("npz_sha256", "differs from the model's extra_main_train.npz_sha256"),
        ("npz_path", "npz_path must be 'extra_main_train.npz'"),
        ("local_path", "contains a local filesystem path"),
        ("extra_array", "must contain only numeric X and y arrays"),
    ],
)
def test_publish_rejects_an_unbound_extra_main_train(work: Path, tmp_path: Path, change: str, message: str) -> None:
    options = _options(work)
    manifest = _extra_main_train(work, **({"source": "D:/private/B.parquet"} if change == "local_path" else {}))
    if change == "npz_path":
        _write(manifest, _read(manifest) | {"npz_path": "../extra-main-train/extra_main_train.npz"})
    if change == "extra_array":
        npz_path = manifest.parent / "extra_main_train.npz"
        with np.load(npz_path, allow_pickle=False) as archive:
            np.savez_compressed(
                npz_path,
                X=archive["X"],
                y=archive["y"],
                signature_ids=np.array(["sig-0", "sig-1", "sig-2", "sig-3"]),
            )
        _write(manifest, _read(manifest) | {"npz_sha256": sha256_file(npz_path)})
    if change in {"manifest_sha256", "npz_sha256"}:
        _bind_extra_main_train(options, manifest, **{change: "0" * 64})
    elif change != "unbound":
        _bind_extra_main_train(options, manifest)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match=message):
        write_release_bundles(work, bundles, **options, extra_main_train=None if change == "omitted" else manifest)
    _nothing_published(bundles)
