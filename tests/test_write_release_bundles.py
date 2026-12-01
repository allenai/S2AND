"""Publish and validate the Minimal release with real frozen linker tasks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import read_arrow_collection_root
from s2and.arrow_provenance import PROVENANCE_FILENAME
from s2and.arrow_tables import write_name_counts_index
from s2and.incremental_linking.features import promoted_linker_feature_columns
from s2and.production_bundle import write_pairwise_production_bundle
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.block_roles import load_block_roles
from scripts.common.release_root_checks import TRAINING_CONFIG, validate_release_root
from scripts.common.stage0_invariants import fit_pool_task_content_digest
from scripts.linker import build_linker_inputs, train_linker_and_finalize
from scripts.linker.build_linker_task_tables import build_linker_task_tables
from scripts.release.write_release_bundles import main, write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import tiny_name_counts_tuple
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_dataset
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.stage0_world import build_stage0_world

pytestmark = pytest.mark.tooling


def _write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _stage_pairwise(work: Path, counts: Path) -> Path:
    sources = work / "benchmark_source"
    write_pairwise_dataset(sources, "qian")
    write_pairwise_dataset(sources, "augmented")
    qian = convert_release_arrow(sources, "qian", work / "benchmarks", counts, redact_emails=True)
    augmented = convert_release_arrow(sources, "augmented", work / "pairwise", counts, redact_emails=True)
    # Fixed-pair conversion has pair files in place of cluster labels.
    (augmented / "augmented_clusters.json").unlink()
    arrow_manifest = _read(augmented / "manifest.json")
    del arrow_manifest["paths"]["clusters"]
    _write(augmented / "manifest.json", arrow_manifest)
    for split in ("train", "val"):
        (augmented / f"{split}_pairs.csv").write_text(
            "signature_id_1,signature_id_2,label\nsignature-0-0,signature-0-1,1\n", encoding="utf-8"
        )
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
        "augmented": {
            "arrow": augmented / "manifest.json",
            "train_pairs": augmented / "train_pairs.csv",
            "val_pairs": augmented / "val_pairs.csv",
            "heldout_pairs": _write(augmented / "test_pairs.json", pairs),
        },
    }
    return _write(
        plan_path,
        {
            "release_version": "1.5",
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
    plan = load_model_plan(_stage_pairwise(work, Path(counts)))
    private = work / "linker"
    private.mkdir()
    world = build_stage0_world(private, name_counts_index=Path(counts))
    permissions = _read(private / "requests/datasets/a_ross/request_source.json")["permission_sha256"]
    _write(work / "pairwise/permissions.json", {"permission_sha256": permissions})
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
        "model": work / "trained/pairwise-model",
        "linker_tasks": work / "linker/linker-tasks/linker_tasks.json",
        "requests_root": work / "linker/requests",
        "block_role_assignments": work / "linker/roles.json",
        "linker_training_report": work / "trained/linker_training_report.json",
    }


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
    main(
        [f"--data-root={work}", f"--output-root={bundles}"]
        + [f"--{name.replace('_', '-')}={value}" for name, value in options.items()]
    )
    assert {path.name for path in bundles.iterdir()} == {"inference", "dataset"}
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
        == _read(options["linker_training_report"])["fit_pool_task_content_sha256"]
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


def test_stage_previous_augmented_plan_without_rebinding(work: Path, tmp_path: Path) -> None:
    pairwise = work / "pairwise"
    plan = pairwise / "model_plan.json"
    payload = _read(plan)
    legacy_path = "heldout/augmented/test_pairs.json"
    (pairwise / legacy_path).parent.mkdir()
    (pairwise / "augmented/test_pairs.json").rename(pairwise / legacy_path)
    payload["datasets"]["augmented"]["heldout_pairs"]["path"] = legacy_path
    _write(plan, payload)
    bundles = tmp_path / "release"
    write_release_bundles(work, bundles)
    staged = bundles / "dataset/pairwise"
    assert (staged / "model_plan.json").read_bytes() == plan.read_bytes()
    assert (staged / "augmented/test_pairs.json").read_bytes() == (staged / legacy_path).read_bytes()


def _replace_task_table(tasks: Path, table: pa.Table) -> None:
    payload = _read(tasks)
    spec = payload["tables"]["fit_pool"]
    path = tasks.parent / spec["path"]
    pq.write_table(table, path)
    spec["sha256"] = sha256_file(path)
    _write(tasks, payload)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("extra_column", "Unexpected columns"),
        ("wrong_role", "do not match the frozen fit_pool block counts"),
        ("substitute_table", "fit_pool_task_content_sha256 does not match"),
    ],
)
def test_reject_wrong_fit_pool_table(work: Path, tmp_path: Path, change: str, message: str) -> None:
    options = _options(work)
    tasks = options["linker_tasks"]
    table = pq.read_table(tasks.parent / "fit_pool.parquet")
    if change == "extra_column":
        table = table.append_column("orcid", pa.array(["private"] * len(table)))
    elif change == "wrong_role":
        table = table.set_column(table.schema.get_field_index("dataset"), "dataset", pa.array(["c lane"] * len(table)))
    else:
        labels = table.column("label")
        table = table.set_column(
            table.schema.get_field_index("label"),
            "label",
            pa.array([1 - label for label in labels.to_pylist()], labels.type),
        )
    _replace_task_table(tasks, table)
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match=message):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("permission", "Request permission digests differ"),
        ("plaintext", "Plaintext email scan"),
        ("structured_email", "emails intake did not redact"),
        ("machine_path", "Machine-local path in pairwise_training_config.json"),
        ("smoke", "SMOKE_MODE_DO_NOT_SHIP"),
        ("mined", "trained with mined_pairs"),
        ("wrong_index_path", "must resolve to the publication root index"),
        ("stray_source_file", "Unexpected release files"),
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
    elif change == "structured_email":
        path = work / "benchmarks/qian/signatures.arrow"
        with pa.ipc.open_file(path) as reader:
            table = reader.read_all()
        table = table.set_column(
            table.schema.get_field_index("author_email"), "author_email", pa.array(["unhashed"] * len(table))
        )
        with pa.OSFile(str(path), "wb") as stream, pa.ipc.new_file(stream, table.schema) as writer:
            writer.write_table(table)
    elif change in {"machine_path", "mined"}:
        config = model / TRAINING_CONFIG
        extra = {"note": r"D:\Users\example\model"} if change == "machine_path" else {"mined_pairs": {}}
        _write(config, _read(config) | extra)
        manifest = _read(model / "manifest.json")
        manifest["sha256"][TRAINING_CONFIG] = sha256_file(config)
        _write(model / "manifest.json", manifest)
    elif change == "smoke":
        _write(model / "SMOKE_MODE_DO_NOT_SHIP.json", {})
    elif change == "wrong_index_path":
        path = work / "benchmarks/qian/manifest.json"
        manifest = _read(path)
        manifest["paths"]["name_counts_index"] = "../name_counts_index"
        _write(path, manifest)
    else:
        _write(work / "benchmarks/qian/.qian.staging-0/private.json", {})
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match=message):
        write_release_bundles(work, bundles, verify_no_plaintext_emails=False, **options)
    _nothing_published(bundles)


def test_check_public_inventory_and_digest_after_sync(work: Path, tmp_path: Path) -> None:
    output = tmp_path / "release"
    write_release_bundles(work, output, **_options(work))
    root = _user_root(output, tmp_path / "merged")
    gate = root / "linker/tasks/gate_thresh.parquet"
    gate.touch()
    with pytest.raises(ValueError, match="Unexpected public dataset artifact: .*gate_thresh.parquet"):
        validate_release_root(root)
    gate.unlink()
    request = root / "linker/requests/datasets/c_lane"
    request.mkdir()
    with pytest.raises(ValueError, match="Unexpected public dataset artifact: .*c_lane"):
        validate_release_root(root)
    request.rmdir()
    (root / "LICENSE.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset checksum mismatch: LICENSE.txt"):
        validate_release_root(root)
    (root / "checksums.json").unlink()
    with pytest.raises(ValueError, match="requires dataset/checksums.json"):
        validate_release_root(root)


@pytest.mark.parametrize("field", ["ranker_booster_sha256", "target_spec_digest", "pairwise_bundle_binding_digest"])
def test_publish_requires_the_training_report_to_bind_the_model(work: Path, tmp_path: Path, field: str) -> None:
    options = _options(work)
    report = options["linker_training_report"]
    _write(report, _read(report) | {field: "0" * 64})
    bundles = tmp_path / "release"
    with pytest.raises(ValueError, match=field):
        write_release_bundles(work, bundles, **options)
    _nothing_published(bundles)


def test_publish_rejects_an_extra_request_arrow_column(work: Path, tmp_path: Path) -> None:
    options = _options(work)
    request = options["requests_root"] / "datasets/a_ross"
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
