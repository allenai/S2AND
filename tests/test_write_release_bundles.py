"""Release bundles rebuild the prepared populations from published Arrow data."""

from __future__ import annotations

import copy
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

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.feature_port import read_arrow_signature_ids
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.arrow_roots import write_root_manifest
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, ROLE_SHA256_FIELD, load_block_roles
from scripts.common.email_redaction import hash_feature_email, redact_source_tree
from scripts.common.plan_datasets import (
    load_development_dataset,
    open_plan_arrow,
    plan_unknown_signatures,
)
from scripts.common.release_root_checks import validate_release_root
from scripts.eps.sweep_eps_on_linking_gold import _hash_directory
from scripts.intake import assign_block_roles, build_freeze_input, build_identity_evidence, requests_to_datasets
from scripts.linker.build_linker_task_tables import build_linker_task_tables
from scripts.pairwise.mine_pairwise_pairs import mine_pairs, read_fit_pool_inputs
from scripts.release.write_release_bundles import write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import request_bundle, write_arrow_tables_bundle
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_artifacts, write_pairwise_dataset
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle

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

    output = tmp_path / "bundles"
    summary = write_release_bundles(snapshot, output)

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
    assert "fit_coverage" not in validate_release_root(root)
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
def fit_source(snapshot: Path, tmp_path: Path) -> Path:
    from scripts.common.identity_ledger import load_identity_ledger

    fit_block, gate_block = "a lovelace", "g hopper"
    orcid = "0000-0001-5000-0007"
    raw = tmp_path / "raw"
    requests = tmp_path / "requests"
    index = snapshot / "name_counts_index"
    bundles = [
        request_bundle(raw, fit_block, [(paper, orcid) for paper in ("1", "2", "3", "9")]),
        request_bundle(raw, gate_block, [("4", None), ("5", None)]),
    ]
    requests_to_datasets.convert_requests(
        bundles, requests, index, allowed_papers=frozenset("12345"), abstract_allowed_papers=frozenset()
    )
    gold = tmp_path / "gold.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_block_key": [fit_block] * 3,
                "corpus_paper_id": [1, 2, 3],
                "position": [0, 0, 0],
                "orcid": [orcid] * 3,
                "split": ["development"] * 3,
                "scored": [True] * 3,
            }
        ),
        gold,
    )
    blocks = tmp_path / "gold-blocks.parquet"
    pq.write_table(pa.table({"cluster_block_key": [fit_block, gate_block], "split": ["development"] * 2}), blocks)
    fit = tmp_path / "fit-source"
    build_identity_evidence.build_identity_evidence(requests, gold, fit / "evidence")
    evidence = fit / "evidence" / "manifest.json"
    freeze_input = tmp_path / "freeze.parquet"
    build_freeze_input.build_freeze_input(evidence, blocks, freeze_input)
    pins = _write(tmp_path / "pins.json", {fit_block: "fit_pool", gate_block: "gate_thresh"})
    targets = _write(tmp_path / "targets.json", {"fit_pool": 1, "gate_thresh": 1})
    assert (
        assign_block_roles.main(
            [
                "--blocks",
                str(freeze_input),
                "--identity-evidence",
                str(evidence),
                "--targets-json",
                str(targets),
                "--extra-pins-json",
                str(pins),
                "--output-dir",
                str(fit / "freeze"),
            ]
        )
        == 0
    )
    roles_path = fit / "freeze" / "assignments.json"
    roles = load_block_roles(roles_path)
    ledger = load_identity_ledger(evidence, roles)
    model = fit / "pairwise-model"
    authority = load_packaged_artifact_authority(name_counts_index_root=index)
    write_synthetic_pairwise_bundle(model, artifact_hashes=authority.hashes, release_version="1.5")
    config_name = "reproducibility/pairwise_training_config.json"
    config = {
        "dataset_inputs": {"qian": {"arrow_dir": str(tmp_path), "files": {"arrow": str(tmp_path / "manifest.json")}}},
        "unknown_signature_inputs": {"augmented": {"path": None, "sha256": None, "signature_count": 0}},
    }
    config_path = _write(model / config_name, config)
    summary_path = model / "reproducibility/pairwise_training_summary.json"
    write_fresh_json(summary_path, {})
    model_manifest = json.loads((model / "manifest.json").read_bytes())
    for artifact in (config_path, summary_path):
        model_manifest["sha256"][artifact.relative_to(model).as_posix()] = sha256_file(artifact)
    _write(model / "manifest.json", model_manifest)
    common = {
        "index_sha256": authority.name_counts_index.manifest_sha256,
        "model_sha256": _hash_directory(model)[2],
        ROLE_SHA256_FIELD: roles.sha256,
    }
    for name, partitions in (
        ("mining-inputs", {fit_block: ("1", ["2", "3"])}),
        ("linker-inputs", {fit_block: ("1", ["2", "3"]), gate_block: ("4", ["5"])}),
    ):
        directory = fit / name
        _write(directory / "inputs_binding.json", common)
        entries = {}
        for block, (query, seeds) in partitions.items():
            part = directory / block.replace(" ", "_")
            queries = _write(part / "queries.json", [f"{query}-0"])
            seed_path = part / "seeds.parquet"
            pq.write_table(
                pa.table({"signature_id": [f"{seed}-0" for seed in seeds], "component_key": seeds}), seed_path
            )
            with ArrowDataset.open(ledger.evidence.dataset_dirs({block})[block]) as arrow:
                receipt = _write(
                    part / "manifest.json",
                    {
                        "binding": {
                            **common,
                            "generation": arrow.generation_id,
                            BLOCK_BINDINGS_FIELD: roles.bindings_for({block}),
                        },
                        "files": {file.name: sha256_file(file) for file in (queries, seed_path)},
                    },
                )
            entries[block] = {"input_manifest": str(receipt), "queries": str(queries), "seeds": str(seed_path)}
        _write(directory / "inputs.json", entries)
    mine_pairs(
        roles_path,
        read_fit_pool_inputs(ledger, fit / "mining-inputs/inputs.json"),
        fit / "mined/pairs.csv",
        per_block=2,
        per_block_floor=0,
        identity_evidence=evidence,
    )
    build_linker_task_tables(
        roles_path, fit / "linker-inputs/inputs.json", fit / "linker-tasks", identity_evidence=evidence
    )
    shutil.copyfile(
        Path(__file__).parent / "fixtures/incremental_linker_training_target.json", fit / "linker-target.json"
    )
    return fit


def test_publish_fit_inputs_and_rebuild_after_relocation(snapshot: Path, fit_source: Path, tmp_path: Path) -> None:
    output = tmp_path / "bundles"
    report = write_release_bundles(snapshot, output, fit_root=fit_source, skip_source_bundle=True)
    root = _user_root(output, tmp_path / "synced").rename(tmp_path / "relocated")
    fit = root / "fit"
    fit_source.rename(tmp_path / "old-fit-source")
    (tmp_path / "requests").rename(tmp_path / "old-requests")
    assert validate_release_root(root)["fit_coverage"] == report["fit_coverage"]
    assert report["fit_coverage"]["a lovelace"]["ledger_rows"] == 3
    assert report["fit_coverage"]["a lovelace"]["unpublished_task_rows"] == 0
    assert not (output / "inference" / "fit").exists()
    native_path = json.dumps(str(tmp_path))[1:-1].encode("utf-8")
    for path in fit.rglob("*.json"):
        contents = path.read_bytes()
        assert b"\r\n" not in contents
        assert native_path not in contents
        assert tmp_path.as_posix().encode("utf-8") not in contents
    request = fit / "requests/datasets/a_lovelace"
    with pa.ipc.open_file(request / "signatures.arrow") as stream:
        assert stream.read_all().select(["paper_id", "author_orcid"]).to_pylist() == [
            {"paper_id": key, "author_orcid": "0000-0001-5000-0007"} for key in "123"
        ]
    assert "permission_filtered_papers" not in json.loads((request / "request_source.json").read_bytes())
    build_linker_task_tables(
        fit / "freeze/assignments.json",
        fit / "linker-inputs/inputs.json",
        tmp_path / "rebuilt",
        identity_evidence=fit / "evidence/manifest.json",
    )
    for filename in ("fit_pool.parquet", "gate_thresh.parquet"):
        assert sha256_file(fit / "linker-tasks" / filename) == sha256_file(tmp_path / "rebuilt" / filename)

    task = fit / "linker-tasks" / "fit_pool.parquet"
    original = task.read_bytes()
    task.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Fit artifact digest mismatch: fit_pool.parquet"):
        validate_release_root(root)
    task.write_bytes(original)
    incomplete = tmp_path / "missing-fit"
    shutil.copytree(output / "inference", incomplete)
    shutil.copytree(output / "dataset", incomplete, dirs_exist_ok=True, ignore=shutil.ignore_patterns("fit"))
    with pytest.raises(ValueError, match="fit"):
        validate_release_root(incomplete)


def test_publish_fit_rejects_the_retired_email_token(snapshot: Path, fit_source: Path, tmp_path: Path) -> None:
    target = fit_source / "linker-target.json"
    payload = json.loads(target.read_bytes())
    payload["legacy_value"] = "s2e1:old-token"
    _write(target, payload)
    output = tmp_path / "bundles"
    with pytest.raises(ValueError, match="former_email_token"):
        write_release_bundles(snapshot, output, fit_root=fit_source, skip_source_bundle=True)
    _assert_nothing_published(output)


def test_publish_fit_rejects_stale_paper_permissions(snapshot: Path, fit_source: Path, tmp_path: Path) -> None:
    intake = tmp_path / "requests" / "intake_manifest.json"
    record = json.loads(intake.read_bytes())
    record["permission_papers"]["s2ag"].remove("1")
    record["permission_sha256"]["s2ag"] = requests_to_datasets._permission_digest(
        frozenset(record["permission_papers"]["s2ag"])
    )
    _write(intake, record)
    output = tmp_path / "bundles"
    with pytest.raises(ValueError, match="outside paper permissions"):
        write_release_bundles(snapshot, output, fit_root=fit_source, skip_source_bundle=True)
    _assert_nothing_published(output)
