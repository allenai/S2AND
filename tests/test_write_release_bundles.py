"""Release bundles rebuild the prepared populations from published Arrow data."""

from __future__ import annotations

import copy
import gzip
import json
import os
import shutil
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.feature_port import read_arrow_signature_ids
from s2and.production_bundle import finalize_production_bundle, write_pairwise_production_bundle
from s2and.production_bundle_contract import PAIRWISE_ONLY_MANIFEST_FILES, PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.arrow_roots import write_root_manifest
from scripts.common.email_redaction import hash_feature_email, redact_source_tree
from scripts.common.plan_datasets import (
    load_development_dataset,
    open_plan_arrow,
    plan_unknown_signatures,
)
from scripts.common.release_fit_artifacts import bind_fit_manifest, publish_fit_inputs
from scripts.common.release_root_checks import validate_release_root
from scripts.eps.sweep_eps_on_linking_gold import _hash_directory
from scripts.intake.requests_to_datasets import convert_requests
from scripts.release.write_release_bundles import write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import request_bundle, write_arrow_tables_bundle
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_artifacts, write_pairwise_dataset
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.test_production_model import _write_synthetic_linker

pytestmark = pytest.mark.tooling


def _write(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def _subset(clusters: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    selected = {}
    for cluster_id, cluster in clusters.items():
        members = [member for member in cluster["signature_ids"] if member in keep]
        if members:
            selected[cluster_id] = {**cluster, "signature_ids": members}
    return selected


def _write_roots(snapshot: Path, replay: Iterable[str]) -> None:
    """Write the public and replay root manifests the way packaging does."""

    write_root_manifest(snapshot, dataset_manifests={name: f"datasets/{name}/manifest.json" for name in replay})
    (snapshot / "manifest.json").replace(snapshot / "replay_manifest.json")
    write_root_manifest(
        snapshot,
        dataset_manifests={"qian": "benchmarks/qian/manifest.json"},
        replay_bundles={"incremental": "replay_manifest.json"},
        release_version="1.3",
    )


def _write_snapshot(tmp_path: Path) -> Path:
    """Write a prepared snapshot whose pre-cut sources match its benchmark Arrow."""

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _, counts, _ = write_pairwise_artifacts(artifacts)
    snapshot = tmp_path / "snapshot"
    shutil.copytree(counts, snapshot / "name_counts_index")
    sources = tmp_path / "sources"
    files = write_pairwise_dataset(sources)
    signatures = json.loads(files["signatures"].read_text(encoding="utf-8"))
    clusters = json.loads(files["clusters"].read_text(encoding="utf-8"))
    keep = list(signatures)[:4]
    development = [key for key in signatures if key not in keep]
    benchmark = convert_release_arrow(
        sources, "qian", snapshot / "benchmarks", snapshot / "name_counts_index", redact_emails=True
    )
    _write(benchmark / "restored_unknown_signature_ids_test.json", [keep[3], development[0]])

    pairwise = snapshot / "pairwise"
    rows = [{"signature_id_1": keep[0], "signature_id_2": keep[1], "label": 1}]
    populations = {
        "model": (development, {}, [development[0]]),
        "evaluation": (keep, {"blocks": {"a adams": keep}, "pairs": rows}, [keep[3]]),
    }
    inputs: dict[str, Any] = {"release_version": "1.3", "arrow": {"model": "arrow/release"}, "sources": {}}
    for mode, (members, extra, unknown) in populations.items():
        directory = pairwise / "sources" / mode / "qian"
        roles = {
            "signatures": _write(directory / "qian_signatures.json", {key: signatures[key] for key in members}),
            "clusters": _write(directory / "qian_clusters.json", _subset(clusters, set(members))),
            "papers": files["papers"],
            "specter_embeddings": files["specter_embeddings"],
            "unknown_signatures": _write(directory / "restored_unknown_signature_ids_test.json", unknown),
        }
        roles.update({role: _write(directory / f"test_{role}.json", value) for role, value in extra.items()})
        inputs["sources"][mode] = {"qian": roles}

    augmented_source = sources / "augmented"
    copies = {}
    for key in (*keep, *development[:4]):
        signature = copy.deepcopy(signatures[key])
        signature["signature_id"] = f"qian___{key}"
        copies[signature["signature_id"]] = signature
    _write(augmented_source / "augmented_signatures.json", copies)
    for role in ("papers", "specter_embeddings"):
        (augmented_source / f"augmented_{files[role].name.partition('_')[2]}").write_bytes(files[role].read_bytes())
    convert_release_arrow(
        sources, "augmented", pairwise / "arrow" / "release", snapshot / "name_counts_index", redact_emails=True
    )
    augmented = pairwise / "sources" / "model" / "augmented"
    augmented.mkdir(parents=True)
    for path in augmented_source.iterdir():
        shutil.copyfile(path, augmented / path.name)
    (augmented / "train_pairs.csv").write_text(
        f"signature_id_1,signature_id_2,label\nqian___{development[0]},qian___{development[1]},1\n", encoding="utf-8"
    )
    (augmented / "val_pairs.csv").write_text(
        f"signature_id_1,signature_id_2,label\nqian___{development[2]},qian___{development[3]},0\n", encoding="utf-8"
    )
    test_pairs = _write(
        pairwise / "sources" / "evaluation" / "augmented" / "test_pairs.json",
        [{"signature_id_1": f"qian___{keep[0]}", "signature_id_2": f"qian___{keep[1]}", "label": 1}],
    )
    inputs["sources"]["model"]["augmented"] = {
        role: augmented / name
        for role, name in (
            ("signatures", "augmented_signatures.json"),
            ("papers", "augmented_papers.json"),
            ("specter_embeddings", "augmented_specter2.pkl"),
            ("train_pairs", "train_pairs.csv"),
            ("val_pairs", "val_pairs.csv"),
        )
    }
    inputs["sources"]["evaluation"]["augmented"] = {"pairs": test_pairs}
    # Intake redacts the pairwise sources before inputs.json pins their hashes.
    redact_source_tree(pairwise / "sources")
    for mode in inputs["sources"].values():
        for roles in mode.values():
            for role, path in roles.items():
                roles[role] = {"path": os.path.relpath(path, pairwise), "sha256": sha256_file(path)}
    _write(pairwise / "inputs.json", inputs)
    _write(
        pairwise / "model_plan.json",
        {
            "release_version": "1.3",
            "datasets": {name: {} for name in ("qian", "augmented")},
            "eps": {"grid": [0.5, 0.6], "minimum_dataset_f1": 0.0, "minimum_signature_weighted_f1": 0.0},
        },
    )
    for name in ("LICENSE.txt", "bundle.json"):
        _write(snapshot / name, {"file": name})
    _write(snapshot / "orcid_error_query_signatures.json", [["a_khan", "error0"]])
    for name in ("datasets", "labels", "components", "splits", "corrected_sources", "corrected_replay"):
        _write(snapshot / name / "placeholder.json", {"folder": name})
    shutil.copytree(benchmark, snapshot / "datasets" / "qian")
    _write_roots(snapshot, ["qian"])
    return snapshot


@pytest.fixture(scope="module")
def _snapshot_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("release_bundles")
    _write_snapshot(root)
    return root


@pytest.fixture
def snapshot(_snapshot_template: Path, tmp_path: Path) -> Path:
    copy_template(_snapshot_template, tmp_path)
    return tmp_path / "snapshot"


def _user_root(output: Path, root: Path) -> Path:
    """Merge inference and dataset the way two S3 syncs into one folder do."""

    for bundle in ("inference", "dataset"):
        shutil.copytree(output / bundle, root, dirs_exist_ok=True)
    return root


def test_bundles_rebuild_the_prepared_training_population(snapshot: Path, tmp_path: Path) -> None:
    model = snapshot / "pairwise/sources/model/qian"
    signatures = json.loads((model / "qian_signatures.json").read_text(encoding="utf-8"))
    reserved = sorted(signatures)[-1]
    del signatures[reserved]
    _write(model / "qian_signatures.json", signatures)
    clusters = json.loads((model / "qian_clusters.json").read_text(encoding="utf-8"))
    _write(model / "qian_clusters.json", _subset(clusters, set(signatures)))

    giant = snapshot / "datasets/a_khan"
    shutil.copytree(snapshot / "benchmarks/qian", giant)
    _write_roots(snapshot, ["qian", "a_khan"])
    source = snapshot / "corrected_replay/raw/a_khan/signatures.json"
    _write(source, {"s1": {"author_info": {"email": "J.Smith@MIT.edu."}}})
    original_sha = sha256_file(giant / "signatures.arrow")
    with pa.memory_map(str(giant / "signatures.arrow"), "r") as stream:
        original_emails = pa.ipc.open_file(stream).read_all()["author_email"].to_pylist()

    correction = {"qian": {"original_block_membership_sha256": "a" * 64, "corrected_block_membership_sha256": "b" * 64}}
    corrections_path = _write(snapshot / "pairwise/population_corrections.json", correction)
    output = tmp_path / "bundles"
    summary = write_release_bundles(snapshot, output)
    assert (output / "dataset/pairwise" / corrections_path.name).read_bytes() == corrections_path.read_bytes()

    for written in ("pairwise/model_plan.json", "pairwise/augmented/manifest.json"):
        assert b"\r\n" not in (output / "dataset" / written).read_bytes()
    plan = load_model_plan(output / "dataset" / "pairwise" / "model_plan.json")
    assert summary["model_plan_sha256"] == sha256_file(output / "dataset" / "pairwise" / "model_plan.json")
    assert set(plan.datasets) == {"qian", "augmented"}
    assert set(plan.datasets["qian"].files) == {
        "arrow",
        "clusters",
        "heldout_blocks",
        "heldout_pairs",
        "unknown_signatures",
        "excluded_signatures",
    }
    assert set(plan.datasets["augmented"].files) == {"arrow", "train_pairs", "val_pairs", "heldout_pairs"}
    assert plan.eps.grid == (0.5, 0.6)
    assert (output / "source" / "augmented" / "augmented_signatures.json").is_file()
    assert (output / "source" / "corrected_sources" / "placeholder.json").is_file()
    assert not (output / "dataset" / "corrected_sources").exists()
    assert not (output / "dataset" / "name_counts_index").exists()
    assert (output / "inference" / "name_counts_index" / "manifest.json").is_file()

    root = _user_root(output, tmp_path / "user_root")
    assert validate_release_root(root)["dataset_manifest_count"] == 1
    user_plan = load_model_plan(root / "pairwise" / "model_plan.json")
    authority = load_packaged_artifact_authority(name_counts_index_root=root / "name_counts_index")
    model_ids = set(json.loads((snapshot / "pairwise/sources/model/qian/qian_signatures.json").read_text("utf-8")))
    with open_plan_arrow(user_plan.datasets["qian"]) as arrow_dataset:
        development = load_development_dataset(
            "qian",
            user_plan.datasets["qian"],
            arrow_dataset,
            name_tuples=authority.name_tuples.pairs,
            random_seed=1111,
            n_jobs=1,
        )
        assert set(development.signatures) == model_ids
    with open_plan_arrow(user_plan.datasets["augmented"]) as arrow_dataset:
        assert arrow_dataset.name_counts_index is not None
    assert plan_unknown_signatures(user_plan.datasets["qian"]).ids == {"signature-0-3", "signature-1-0"}

    excluded = plan.datasets["qian"].files["excluded_signatures"]
    assert json.loads(excluded.read_text(encoding="utf-8")) == [reserved]

    # Intake hashed the replay emails; the release only verifies them and publishes the same file.
    assert sha256_file(output / "dataset/datasets/a_khan/signatures.arrow") == original_sha
    assert any(original_emails) and all(value == hash_feature_email(value) for value in original_emails)
    assert not any(summary["email_redaction"]["datasets"].values())
    public_source = json.loads((output / "source/corrected_replay/raw/a_khan/signatures.json").read_text())
    assert public_source["s1"]["author_info"]["email"] == hash_feature_email("J.Smith@MIT.edu.")
    assert json.loads(source.read_text())["s1"]["author_info"]["email"] == "J.Smith@MIT.edu."

    with pytest.raises(FileExistsError):
        write_release_bundles(snapshot, output)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("clusters", "do not rebuild the model labels"),
        ("blocks", "held-out blocks differ"),
        ("unknown", "unknown list is not the benchmark list"),
        ("duplicate", "duplicate IDs"),
        ("orcid_errors", "orcid_error_query_signatures.json"),
    ],
)
def test_bundles_reject_a_snapshot_that_arrow_cannot_rebuild(
    snapshot: Path, tmp_path: Path, change: str, message: str
) -> None:
    sources = snapshot / "pairwise" / "sources"
    if change == "clusters":
        clusters = json.loads((sources / "model/qian/qian_clusters.json").read_text(encoding="utf-8"))
        first = next(iter(clusters.values()))
        first["signature_ids"] = list(reversed(first["signature_ids"]))
        _write(sources / "model/qian/qian_clusters.json", clusters)
    elif change == "blocks":
        _write(sources / "evaluation/qian/test_blocks.json", {"a adams": ["signature-0-0"]})
    elif change == "unknown":
        _write(sources / "model/qian/restored_unknown_signature_ids_test.json", [])
    elif change == "duplicate":
        _write(sources / "model/qian/restored_unknown_signature_ids_test.json", ["signature-1-0", "signature-1-0"])
    else:
        (snapshot / "orcid_error_query_signatures.json").unlink()

    with pytest.raises((ValueError, FileNotFoundError), match=message):
        write_release_bundles(snapshot, tmp_path / "bundles")


def _assert_nothing_published(output: Path) -> None:
    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.staging-*"))


@pytest.mark.parametrize(("block", "problem"), [(None, "null"), ("", "empty")])
def test_bundles_validate_training_blocks_separately_from_signature_ids(
    snapshot: Path, tmp_path: Path, block: str | None, problem: str
) -> None:
    benchmark = snapshot / "benchmarks/qian"
    original = benchmark.rename(tmp_path / "original_benchmark")
    tables = {}
    for name in ("signatures", "papers", "paper_authors"):
        with pa.memory_map(str(original / f"{name}.arrow"), "r") as source:
            tables[name] = pa.ipc.open_file(source).read_all()
    signatures = tables["signatures"]
    field = signatures.schema.get_field_index("author_block")
    blocks = signatures.column(field).to_pylist()
    blocks[0] = block
    tables["signatures"] = signatures.set_column(field, signatures.schema.field(field), pa.array(blocks))
    write_arrow_tables_bundle(benchmark, tables)

    with ArrowDataset.open(benchmark) as arrow_dataset:
        assert read_arrow_signature_ids(arrow_dataset) == set(signatures["signature_id"].to_pylist())

    output = tmp_path / "bundles"
    with pytest.raises(ValueError, match=f"benchmark training signatures contain {problem} author_block"):
        write_release_bundles(snapshot, output)
    _assert_nothing_published(output)


@pytest.mark.parametrize("tree", ["benchmarks", "datasets"])
def test_bundles_only_verify_intake_redaction(snapshot: Path, tmp_path: Path, tree: str) -> None:
    # Reconvert a benchmark or replay dataset without intake redaction, so its real root manifest
    # and provenance pin plaintext emails that the release may not rewrite.
    convert_release_arrow(
        snapshot.parent / "sources", "qian", snapshot / tree, snapshot / "name_counts_index", redact_emails=False
    )
    output = tmp_path / "bundles"

    with pytest.raises(ValueError, match="re-run intake") as caught:
        write_release_bundles(snapshot, output)

    assert "example.org" not in str(caught.value)
    _assert_nothing_published(output)


def test_bundles_refuse_a_leftover_conversion_folder(snapshot: Path, tmp_path: Path) -> None:
    shutil.copytree(snapshot / "benchmarks/qian", snapshot / "benchmarks/.qian.staging-abc123")
    output = tmp_path / "bundles"

    with pytest.raises(ValueError, match="interrupted conversion"):
        write_release_bundles(snapshot, output, skip_source_bundle=True)
    _assert_nothing_published(output)


@pytest.mark.parametrize("change", ["provenance", "replay_binding", "missing_provenance"])
def test_bundles_refuse_a_dataset_root_the_reader_rejects(snapshot: Path, tmp_path: Path, change: str) -> None:
    if change == "provenance":
        record_path = snapshot / "benchmarks/qian/conversion_provenance.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["arrow_files"]["signatures"] = "0" * 64
        _write(record_path, record)
        message = "differ from the conversion"
    elif change == "replay_binding":
        _write(snapshot / "datasets/qian/manifest.json", {"tampered": True})
        message = "sha256 mismatch"
    else:
        (snapshot / "benchmarks/qian/conversion_provenance.json").unlink()
        message = "no conversion provenance"
    output = tmp_path / "bundles"

    with pytest.raises(ValueError, match=message):
        write_release_bundles(snapshot, output, skip_source_bundle=True)
    _assert_nothing_published(output)


def test_bundles_leave_nothing_after_a_corrupt_gzip(snapshot: Path, tmp_path: Path) -> None:
    (snapshot / "datasets" / "broken.json.gz").write_bytes(b"\x1f\x8b\x08\x00not a gzip stream")
    output = tmp_path / "bundles"

    with pytest.raises((OSError, EOFError, zlib.error)):
        write_release_bundles(snapshot, output, skip_source_bundle=True)
    _assert_nothing_published(output)


def test_bundles_reject_a_model_bound_to_another_index(snapshot: Path, tmp_path: Path) -> None:
    model = tmp_path / "production_model_v9.9"
    _write(model / "clusterer.json", {"feature_contract": {"name_counts_manifest_sha256": "0" * 64}})
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="bound to name-count index"):
        write_release_bundles(snapshot, output, model=model)
    assert not output.exists()


def test_bundles_support_skip_source_and_plaintext_email_verification(snapshot: Path, tmp_path: Path) -> None:
    out_skip = tmp_path / "no_source"
    summary = write_release_bundles(snapshot, out_skip, skip_source_bundle=True)
    assert set(summary["files"]) == {"inference", "dataset"}
    assert not (out_skip / "source").exists()

    # The intake already hashed the benchmark emails, so the release keeps them as they are.
    with pa.memory_map(str(out_skip / "dataset/benchmarks/qian/signatures.arrow"), "r") as stream:
        emails = [value for value in pa.ipc.open_file(stream).read_all()["author_email"].to_pylist() if value]
    assert emails and all(value == hash_feature_email(value) for value in emails)
    assert set(summary["email_redaction"]) == {"datasets", "benchmarks", "pairwise"}

    # A file outside the redaction policy still carries an address, so the scan fails and the
    # staged directory is removed.
    _write(snapshot / "datasets" / "placeholder.json", {"contact": "someone@example.org"})
    out_verify = tmp_path / "verify_fail"
    with pytest.raises(ValueError, match="Plaintext email scan found"):
        write_release_bundles(snapshot, out_verify, skip_source_bundle=True)
    assert not out_verify.exists()


@pytest.fixture
def fit_view(snapshot: Path, tmp_path: Path) -> Path:
    """Stage allowlisted files for validator probes on the pre-1.5 test snapshot."""
    output = tmp_path / "bundles"
    write_release_bundles(snapshot, output, skip_source_bundle=True)
    root = _user_root(output, tmp_path / "synced")
    stage = tmp_path / "producer"
    fit = stage / "fit"
    shutil.copytree(root / "name_counts_index", stage / "name_counts_index")
    archives = [
        request_bundle(tmp_path / "raw", "a lovelace", [("1", None), ("2", None)]),
        request_bundle(tmp_path / "raw", "b lovelace", [("1", None)]),
    ]
    convert_requests(
        archives,
        fit / "requests",
        stage / "name_counts_index",
        allowed_papers=frozenset({"1"}),
        abstract_allowed_papers=frozenset(),
    )
    assert "permission_papers" not in json.loads((fit / "requests/intake_manifest.json").read_bytes())
    request = fit / "requests/datasets/a_lovelace"
    assert "permission_filtered_papers" not in json.loads((request / "request_source.json").read_bytes())
    with pa.ipc.open_file(request / "signatures.arrow") as stream:
        assert stream.read_all()["paper_id"].to_pylist() == ["1"]
    roles = {"fit_pool": ["b lovelace"], "gate_thresh": ["a lovelace"]}
    blocks = {block: block.replace(" ", "_") for members in roles.values() for block in members}
    (fit / "evidence").mkdir()
    evidence = {}
    for index, (block, name) in enumerate(blocks.items()):
        filename = f"block-{index:06d}.parquet"
        pq.write_table(pa.table({"signature_id": ["1-0"]}), fit / "evidence" / filename)
        dataset = fit / "requests/datasets" / name
        evidence[block] = {
            "dataset": name,
            "path": filename,
            "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
            "request_source_sha256": sha256_file(dataset / "request_source.json"),
        }
    _write(
        fit / "evidence/manifest.json",
        {
            "snapshot_root": "../requests",
            "snapshot_sha256": sha256_file(fit / "requests/manifest.json"),
            "blocks": evidence,
        },
    )
    for directory in ("mining-inputs", "linker-inputs"):
        for name in ("inputs.json", "inputs_binding.json"):
            _write(fit / directory / name, {})
    for name in (
        "mined/pairs.csv.manifest.json",
        "pairwise-model/manifest.json",
        *(f"pairwise-model/{path}" for path in PAIRWISE_ONLY_MANIFEST_FILES.values()),
        *(f"pairwise-model/{path}" for path in PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES.values()),
    ):
        _write(fit / name, {})
    _write(fit / "linker-target.json", {"note": "https://example.org/fit"})
    _write(
        fit / "freeze/assignments.json",
        {
            "roles": roles,
            "block_orcids": {block: [] for block in blocks},
            "verification": {"cross_role_orcid_overlap": 0},
            "pairwise_validation_blocks": [],
        },
    )
    inputs = {}
    tables = {}
    for role, (block,) in roles.items():
        name = blocks[block]
        entry = {
            "input_manifest": f"{name}/manifest.json",
            "seeds": f"{name}/seeds.parquet",
            "queries": f"{name}/queries.json",
        }
        inputs[block] = entry
        _write(fit / "linker-inputs" / entry["input_manifest"], {})
        _write(fit / "linker-inputs" / entry["queries"], [])
        pq.write_table(
            pa.table({"signature_id": ["1-0"], "component_key": ["seed"]}), fit / "linker-inputs" / entry["seeds"]
        )
        tables[role] = {
            "path": f"{role}.parquet",
            "blocks": {
                block: {
                    "arrow_dir": f"../requests/datasets/{name}",
                    **{key: f"../linker-inputs/{entry[key]}" for key in ("input_manifest", "seeds")},
                }
            },
        }
        (fit / "linker-tasks").mkdir(exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "dataset": [block],
                    "label": pa.array([None if role == "gate_thresh" else 1], type=pa.int8()),
                    **dict.fromkeys(
                        ("query_gold_scored", "candidate_gold_scored", "gold_safe_target", "whole_author_holdout"),
                        [False],
                    ),
                }
            ),
            fit / "linker-tasks" / f"{role}.parquet",
        )
    _write(fit / "linker-inputs/inputs.json", inputs)
    _write(fit / "linker-tasks/linker_tasks.json", {"tables": tables})
    (fit / "freeze/assignments.csv").write_text("block_key,role\n", encoding="utf-8")
    (fit / "mined/pairs.csv").write_text("block_key\n", encoding="utf-8")
    publish_fit_inputs(fit, root, place=_copy_fit_file)
    assert {path.relative_to(fit): sha256_file(path) for path in fit.rglob("*") if path.is_file()} == {
        path.relative_to(root / "fit"): sha256_file(path)
        for path in (root / "fit").rglob("*")
        if path.is_file() and path != root / "fit/manifest.json"
    }
    return root.rename(tmp_path / "relocated")


def _copy_fit_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def test_fit_manifest_checks_inventory_and_paths(fit_view: Path) -> None:
    root = fit_view
    table = root / "fit/linker-target.json"
    validate_release_root(root)

    extra = _write(root / "fit/private-judgments.json", {})
    with pytest.raises(ValueError, match="Fit manifest inventory mismatch"):
        validate_release_root(root)
    receipt = root / "fit/manifest.json"
    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Fit manifest inventory mismatch"):
        validate_release_root(root)
    extra.unlink()
    receipt.unlink()
    bind_fit_manifest(root)
    _write(table, {"note": r"Trained from D:\Users\example\fit"})
    with pytest.raises(ValueError, match="Fit artifact digest mismatch"):
        validate_release_root(root)

    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Machine-local path"):
        validate_release_root(root)

    _write(table, {"note": "published fit"})
    with gzip.open(root / "note.txt.gz", "wt", encoding="utf-8") as stream:
        stream.write("Trained from /var/run/fit.")
    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Machine-local path in note.txt.gz"):
        validate_release_root(root)


@pytest.mark.parametrize("version", ["1.4", "1.4.12", "1.5", "1.6", "1.10", "2.0"])
def test_fitless_release_version(snapshot: Path, version: str) -> None:
    manifest = snapshot / "manifest.json"
    _write(manifest, {**json.loads(manifest.read_bytes()), "release_version": version})
    if version.startswith("1.4"):
        assert validate_release_root(snapshot)["dataset_manifest_count"] == 1
    else:
        with pytest.raises(ValueError, match="must bind its fit directory"):
            validate_release_root(snapshot)


@pytest.mark.parametrize(
    "column", ["label", "judge_notes", "query_gold_scored", "gold_safe_target", "whole_author_holdout"]
)
def test_fit_manifest_rejects_private_gate_columns(fit_view: Path, column: str) -> None:
    root = fit_view
    gate = root / "fit/linker-tasks/gate_thresh.parquet"
    values = pq.read_table(gate).to_pydict()
    pq.write_table(pa.table({**values, column: [True]}), gate)
    (root / "fit/manifest.json").unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Unexpected columns" if column == "judge_notes" else "judged labels"):
        validate_release_root(root)


@pytest.mark.parametrize("change", ["intake", "source", "permission", "row_role", "gate_only", "wrong_blocks"])
def test_fit_manifest_checks_public_metadata_and_frozen_roles(fit_view: Path, change: str) -> None:
    fit = fit_view / "fit"
    if change in {"intake", "source", "permission"}:
        path = (
            fit
            / "requests"
            / ("datasets/a_lovelace/request_source.json" if change == "source" else "intake_manifest.json")
        )
        payload = json.loads(path.read_bytes())
        target = payload["permission_sha256"] if change == "permission" else payload
        target["judge_notes"] = "private notes"
        _write(path, payload)
        message = "Unexpected fit request metadata"
    elif change == "row_role":
        pq.write_table(pa.table({"dataset": ["a lovelace"], "label": [1]}), fit / "linker-tasks/fit_pool.parquet")
        message = "Rows .* do not match the frozen block roles"
    else:
        path = fit / "linker-tasks/linker_tasks.json"
        manifest = json.loads(path.read_bytes())
        if change == "gate_only":
            del manifest["tables"]["fit_pool"]
            (path.parent / "fit_pool.parquet").unlink()
            message = "Linker task tables do not match the frozen block roles"
        else:
            manifest["tables"]["fit_pool"]["blocks"] = {}
            message = "Unexpected linker task table"
        _write(path, manifest)
    (fit / "manifest.json").unlink()
    bind_fit_manifest(fit_view)
    with pytest.raises(ValueError, match=message):
        validate_release_root(fit_view)


@pytest.fixture
def complete_fit(snapshot: Path, fit_view: Path, tmp_path: Path) -> tuple[Path, Path]:
    for path in (
        snapshot / "manifest.json",
        snapshot / "pairwise/model_plan.json",
        fit_view / "pairwise/model_plan.json",
    ):
        _write(path, {**json.loads(path.read_bytes()), "release_version": "1.5"})
    fit = tmp_path / "producer/fit"
    pairwise = fit / "pairwise-model"
    shutil.rmtree(pairwise)
    authority = load_packaged_artifact_authority(name_counts_index_root=snapshot / "name_counts_index")
    plan = load_model_plan(fit_view / "pairwise/model_plan.json")
    clusterer = write_synthetic_pairwise_bundle(
        tmp_path / "temporary-pairwise", artifact_hashes=authority.hashes, release_version="1.5"
    )
    write_pairwise_production_bundle(
        clusterer,
        pairwise,
        release_version="1.5",
        eps_calibration="calibrated",
        pairwise_training_config={
            "input_artifact_hashes": authority.hashes,
            "source_dataset_names": list(plan.datasets),
            "model_plan_content_sha256": plan.content_sha256,
        },
        pairwise_training_summary={"training_scope": "synthetic"},
    )
    linker = tmp_path / "linker"
    target = _write_synthetic_linker(pairwise, linker, expected_artifact_hashes=authority.hashes)
    shutil.copyfile(target, fit / "linker-target.json")
    complete = tmp_path / "complete"
    finalize_production_bundle(
        pairwise_bundle_dir=pairwise,
        incremental_linker_artifact_dir=linker,
        target_json=target,
        output_bundle_dir=complete,
    )
    _write(fit / "linker-inputs/inputs_binding.json", {"model_sha256": _hash_directory(pairwise)[2]})
    evidence = fit / "evidence/manifest.json"
    _write(
        evidence,
        {**json.loads(evidence.read_bytes()), "name_counts_index_sha256": authority.name_counts_index.manifest_sha256},
    )
    return complete, fit


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("clean", ""),
        ("pending", "lifecycle mismatch"),
        ("stale_table", "Fit artifact digest mismatch: papers.arrow"),
        ("rewritten_manifest", "Fit artifact digest mismatch: manifest.json"),
        ("rewritten_source", "Fit artifact digest mismatch: request_source.json"),
        ("private_file", "Unexpected files in evaluation_inputs"),
        ("email", "Plaintext email scan found"),
        ("smoke", "SMOKE_MODE_DO_NOT_SHIP"),
        ("dataset_order", "different model plan dataset order"),
    ],
)
def test_publish_complete_fit(
    snapshot: Path, complete_fit: tuple[Path, Path], tmp_path: Path, change: str, message: str
) -> None:
    model, fit = complete_fit
    output = tmp_path / "release"
    if change in {"clean", "dataset_order"}:
        write_release_bundles(snapshot, output, model=model, fit_root=fit, skip_source_bundle=True)
        root = _user_root(output, tmp_path / "synced-final")
        if change == "dataset_order":
            path = root / "pairwise/model_plan.json"
            plan = json.loads(path.read_bytes())
            plan["datasets"] = dict(reversed(list(plan["datasets"].items())))
            _write(path, plan)
            with pytest.raises(ValueError, match=message):
                validate_release_root(root)
        else:
            assert validate_release_root(root)["dataset_manifest_count"] == 1
        return
    if change == "pending":
        calibrated = fit / "pairwise-model"
        manifest = calibrated / "manifest.json"
        _write(manifest, {**json.loads(manifest.read_bytes()), "eps_calibration": "pending"})
        _write(fit / "linker-inputs/inputs_binding.json", {"model_sha256": _hash_directory(calibrated)[2]})
    elif change in {"stale_table", "rewritten_manifest"}:
        path = fit / "requests/datasets/a_lovelace/papers.arrow"
        with pa.ipc.open_file(path) as reader:
            table = reader.read_all()
        table = table.set_column(table.schema.get_field_index("title"), "title", pa.array(["Revised fixture title"]))
        with pa.OSFile(str(path), "wb") as stream, pa.ipc.new_file(stream, table.schema) as writer:
            writer.write_table(table)
        if change == "rewritten_manifest":
            manifest = path.parent / "manifest.json"
            payload = json.loads(manifest.read_bytes())
            payload["files"]["papers"] = {"sha256": sha256_file(path), "byte_count": path.stat().st_size}
            _write(manifest, payload)
            collection = fit / "requests/manifest.json"
            payload = json.loads(collection.read_bytes())
            payload["dataset_manifests"]["a_lovelace"]["sha256"] = sha256_file(manifest)
            _write(collection, payload)
            evidence = fit / "evidence/manifest.json"
            _write(evidence, {**json.loads(evidence.read_bytes()), "snapshot_sha256": sha256_file(collection)})
    elif change == "rewritten_source":
        path = fit / "requests/datasets/a_lovelace/request_source.json"
        _write(path, {**json.loads(path.read_bytes()), "source_bundle_sha256": "0" * 64})
    elif change == "private_file":
        _write(snapshot / "evaluation_inputs/private-judgments.json", {"verdict": "same"})
    elif change == "email":
        _write(fit / "mined/pairs.csv.manifest.json", {"note": "Contact someone@example.org"})
    else:
        model = model.rename(tmp_path / "smoke_model_DO_NOT_SHIP")
        _write(model / "SMOKE_MODE_DO_NOT_SHIP.json", {"smoke_mode": True})
    with pytest.raises(ValueError, match=message):
        write_release_bundles(
            snapshot,
            output,
            model=model,
            fit_root=fit,
            skip_source_bundle=True,
            verify_no_plaintext_emails=change != "email",
        )
    _assert_nothing_published(output)
