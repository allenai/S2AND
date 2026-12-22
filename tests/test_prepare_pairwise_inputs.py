"""Exercise accepted names, corrected gold, and augmented split boundaries."""

from __future__ import annotations

import csv
import pickle
import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from s2and._sha256 import sha256_file
from s2and.arrow_tables import write_name_counts_index
from s2and.featurizer import resolve_selection_pairs
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_training_contract import ModelDataset, block_membership_sha256, load_model_plan
from scripts.common.plan_datasets import (
    development_split_members,
    excluded_signature_ids,
    load_development_dataset,
    load_heldout_dataset,
    load_population_corrections,
    open_plan_arrow,
)
from scripts.intake.convert_to_arrow import benchmark_dataset_sources, convert_runtime_dataset_to_arrow
from scripts.intake.gate_prepared_benchmarks import gate_prepared_benchmarks
from scripts.pairwise._pairwise_augmentation import (
    build_augmentation,
    finalize_augmentation,
    make_variant,
    validate_augmented_sources,
)
from scripts.pairwise._pairwise_plan import write_model_plan
from scripts.pairwise.prepare_pairwise_inputs import (
    ModelExclusions,
    _pinned_populations,
    dataset_for_split,
    load_model_exclusions,
    main,
    members,
    prepare_benchmark,
    read,
    subset_clusters,
    write,
)
from scripts.pairwise.release_pairwise import _heldout_dataset
from scripts.release.write_release_bundles import write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import tiny_name_counts_tuple
from tests.pairwise_release_helpers import convert_release_arrow, write_pairwise_dataset

pytestmark = pytest.mark.tooling

UNKNOWN = "restored_unknown_signature_ids_test.json"
IDENTITIES = Path("populations/identities/qian.json")
BENCHMARK = Path("benchmark_source/qian")
HELDOUT = Path("heldout/qian")
DEV_SPLITS = Path("dev_splits/qian.json")
EXCLUDED = Path("excluded/qian.json")
DEVELOPMENT_ROLES = ("train", "validation", "unused_internal_test")
SIGNATURES = "qian_signatures.json"
CLUSTERS = "qian_clusters.json"
PAPERS = "qian_papers.json"
PAIR_FIELDS = ("signature_id_1", "signature_id_2", "label")
Inputs = tuple[Path, Path, Path]
COMPOUND_NAME = {"first": "Jae-Hoon", "middle": "M", "last": "van der Lee"}


@pytest.fixture(scope="module")
def _source_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("pairwise-source")
    source = root / "source/qian"
    signatures: dict[str, Any] = {}
    clusters: dict[str, Any] = {}
    papers: dict[str, Any] = {}
    for block in range(40):
        pid = str(block)
        for position in (2, 0, 3, 1):
            sid = str(block * 4 + position)
            signatures[sid] = {
                "signature_id": sid,
                "paper_id": pid,
                "author_info": {
                    **COMPOUND_NAME,
                    "suffix": None,
                    "position": position,
                    "block": f"b{block}",
                    "affiliations": ["Institute"],
                    "emails": [],
                },
            }
        for group in range(2):
            cid = f"c{block}-{group}"
            clusters[cid] = {"signature_ids": [str(block * 4 + group * 2 + index) for index in range(2)]}
        papers[pid] = {
            "paper_id": pid,
            "title": "Current title",
            "abstract": "",
            "references": ["ref"],
            "venue": "Venue",
            "journal_name": "Journal",
            "year": 2020,
            "authors": [{"author_name": "Author", "position": index} for index in range(4)],
        }
    for name, value in (
        (SIGNATURES, signatures),
        (CLUSTERS, clusters),
        (PAPERS, papers),
        ("qian_added_signatures.json", []),
        (UNKNOWN, ["0"]),
    ):
        write(source / name, value)
    with (source / "qian_specter2.pkl").open("wb") as stream:
        pickle.dump((np.ones((40, 768), dtype=np.float32), np.asarray(list(papers))), stream, protocol=4)
    copy_template(source, root / "legacy/qian")
    write(root / "legacy/augmented/augmented_papers.json", {})
    yield from _unchanged_template(root)


def _unchanged_template(root: Path) -> Iterator[Path]:
    def snapshot() -> dict[Path, str]:
        return {path.relative_to(root): sha256_file(path) for path in root.rglob("*") if path.is_file()}

    original = snapshot()
    yield root
    assert snapshot() == original


def _copy_inputs(template: Path, root: Path) -> Inputs:
    copy_template(template, root)
    return root / "source", root / "legacy", root / "prepared"


@pytest.fixture
def inputs(_source_template: Path, tmp_path: Path) -> Inputs:
    return _copy_inputs(_source_template, tmp_path)


def prepare(inputs: Inputs, **options: Any) -> dict:
    source, legacy, output = inputs
    with threadpool_limits(limits=1):
        return prepare_benchmark(
            "qian",
            source_root=source,
            fixed_pair_root=legacy,
            output_root=output,
            unknown_filename=UNKNOWN,
            evaluation_pairs=10,
            **options,
        )


def augment(inputs: Inputs, destination: Path, *, use_legacy: bool = True, **options: Any) -> dict:
    pytest.importorskip("ijson")
    _, legacy, prepared = inputs
    with threadpool_limits(limits=1):
        return build_augmentation(
            prepared_root=prepared,
            legacy_root=legacy if use_legacy else None,
            output=destination,
            datasets=("qian",),
            unknown_filename=UNKNOWN,
            train_candidates=100,
            train_pool_cap=100,
            evaluation_candidates=10,
            train_positive_cap=5,
            evaluation_positive_cap=2,
            **options,
        )


def _finalize(destination: Path, prepared: Path) -> dict:
    return finalize_augmentation(root=destination, prepared_root=prepared, datasets=("qian",), unknown_filename=UNKNOWN)


def _write_pairs(path: Path, *rows: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_names_order_and_nested_real_split(inputs: tuple[Path, Path, Path]) -> None:
    source, _, output = inputs
    (source / "qian" / "qian_added_signatures.json").unlink()
    report = prepare(inputs, seed=1234)
    assert not (output / "benchmark_source" / "qian" / "qian_added_signatures.json").exists()
    original = read(source / "qian" / "qian_signatures.json")
    prepared = read(output / "benchmark_source" / "qian" / "qian_signatures.json")
    assert list(prepared) == list(original)
    assert prepared["2"]["author_info"]["first"] == "Jae-Hoon"
    assert prepared["2"]["author_info"]["middle"] == "M"
    assert report["canonical_names"]["changed_signatures"] == 0
    populations = read(output / "populations" / "identities" / "qian.json")
    assert set(populations) == {"train", "validation", "unused_internal_test", "external_test"}
    assert "model_exclusions" not in report
    assert list(output.rglob(SIGNATURES)) == [output / BENCHMARK / SIGNATURES]
    assert list(output.rglob(CLUSTERS)) == [output / BENCHMARK / CLUSTERS]
    outer = read(output / HELDOUT / "test_blocks.json")
    assert outer == populations["external_test"]
    external = {sid for ids in outer.values() for sid in ids}
    pairs = read(output / HELDOUT / "test_pairs.json")
    assert len(pairs) == 10
    assert {row[field] for row in pairs for field in PAIR_FIELDS[:2]} <= external
    model = {sid: row for sid, row in prepared.items() if sid not in external}
    clusters = subset_clusters(read(output / BENCHMARK / CLUSTERS), set(model))
    with threadpool_limits(limits=1):
        inner = dataset_for_split("qian", model, clusters, seed=1234).split_cluster_signatures()
    for actual, key in zip(inner, DEVELOPMENT_ROLES, strict=True):
        assert actual == populations[key]
    assert external | model.keys() == original.keys()


def test_refresh_keeps_prior_folds_and_placed_names(inputs: Inputs, tmp_path: Path) -> None:
    source, legacy, baseline = inputs
    prepare(inputs)
    prior = read(baseline / IDENTITIES)
    signatures = read(source / "qian" / SIGNATURES)
    heldout = next(iter(prior["external_test"]))
    moved = prior["external_test"][heldout].pop()
    signatures[moved]["author_info"]["block"] = "corrected"
    signatures[moved].update(
        author_provenance="AUTHOR_ON_LIST_NO_ROW", name_source="list", name_disputed=True, repeat_of=None
    )
    prior["external_test"]["corrected"] = [moved]
    reserved = next(iter(prior["train"]))
    prior["reserved_incremental"] = {reserved: prior["train"].pop(reserved)}
    write(source / "qian" / SIGNATURES, signatures)
    output = tmp_path / "refresh"
    prepare(
        (source, legacy, output),
        seed=42,
        pinned_identities=(baseline / IDENTITIES).parent,
        model_exclusions=ModelExclusions(reserved_block_ids=(reserved,)),
    )
    assert read(output / IDENTITIES) == prior
    record = read(output / BENCHMARK / SIGNATURES)[moved]
    assert record["name_source"] == "list" and record["name_disputed"]
    assert record["author_info"]["position"] == signatures[moved]["author_info"]["position"]


def test_refresh_new_blocks_are_independent_of_other_additions(inputs: Inputs) -> None:
    _, _, baseline = inputs
    prepare(inputs)
    path = baseline / IDENTITIES
    blocks = {block: ids for fold in read(path).values() for block, ids in fold.items()}
    blocks["new"] = ["a", "b"]
    first = _pinned_populations(path, blocks, 1111)
    second = _pinned_populations(path, {"another": ["c"], **blocks}, 1111)
    fold = next(role for role, rows in first.items() if "new" in rows)
    assert second[fold]["new"] == ["a", "b"]


def test_refresh_rejects_heldout_signature_moving_into_train(inputs: Inputs, tmp_path: Path) -> None:
    source, legacy, baseline = inputs
    prepare(inputs)
    prior = read(baseline / IDENTITIES)
    sid = next(iter(prior["external_test"].values()))[0]
    signatures = read(source / "qian" / SIGNATURES)
    signatures[sid]["author_info"]["block"] = next(iter(prior["train"]))
    write(source / "qian" / SIGNATURES, signatures)
    with pytest.raises(ValueError, match="external_test"):
        prepare((source, legacy, tmp_path / "refresh"), pinned_identities=(baseline / IDENTITIES).parent)


@pytest.mark.parametrize("fields", [{"repeat_of": "0"}, {"author_provenance": "AUTHOR_NOT_ON_LIST"}])
def test_refresh_requires_resolved_author_slots(inputs: Inputs, fields: dict[str, str]) -> None:
    path = inputs[0] / "qian" / SIGNATURES
    signatures = read(path)
    signatures["1"].update(fields)
    write(path, signatures)
    with pytest.raises(ValueError, match="signature"):
        prepare(inputs)


@pytest.fixture(scope="module")
def _gate_template(_source_template: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("pairwise-gate")
    inputs = _copy_inputs(_source_template, root)
    source, _, prepared = inputs
    prepare((source, source, root / "baseline"))
    reserved = next(iter(read(root / "baseline" / IDENTITIES)["train"]))
    report = prepare(inputs, model_exclusions=ModelExclusions(reserved_block_ids=(reserved,)))
    write(prepared / "population_summary.json", {"datasets": {"qian": report}})
    yield from _unchanged_template(root)


def test_gate_keeps_prepared_roles_and_checks_augmented_origins(_gate_template: Path, tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    copy_template(_gate_template / "prepared", prepared)
    roles = read(prepared / IDENTITIES)
    reserved = next(iter(roles["reserved_incremental"]))
    external = next(iter(roles["external_test"]))
    development = next(iter(roles["train"]))
    dropped = {external[1:], reserved[1:], development[1:]}
    papers = read(_gate_template / "source/qian" / PAPERS)
    retained = list(papers.keys() - dropped)
    restricted, unrestricted = sorted(retained)[:2]
    write(tmp_path / "papers.json", sorted(retained))
    write(tmp_path / "abstracts.json", sorted(set(retained) - {restricted}))

    augmented = prepared / "augmented"
    ids = [
        (f"qian___{int(pid) * 4}", f"qian___{int(pid) * 4}___{pid}") for pid in (external[1:], restricted, unrestricted)
    ]
    write(augmented / "augmented_signatures.json", {sid: {"paper_id": pid} for sid, pid in ids})
    write(augmented / "augmented_papers.json", {pid: {"paper_id": pid, "abstract": "Full text"} for _, pid in ids})
    with (augmented / "augmented_specter2.pkl").open("wb") as stream:
        pickle.dump({pid: [1.0] for _, pid in ids}, stream)
    pair = {"signature_id_1": ids[0][0], "signature_id_2": ids[1][0], "label": 1}
    retained_pair = {"signature_id_1": ids[1][0], "signature_id_2": ids[2][0], "label": 0}
    write(augmented / "test_pairs.json", [pair, retained_pair])
    _write_pairs(augmented / "train_pairs.csv", pair, retained_pair)

    gated = tmp_path / "gated"
    gate_prepared_benchmarks(
        prepared, gated, allowed_papers=tmp_path / "papers.json", abstract_allowed_papers=tmp_path / "abstracts.json"
    )
    expected = {
        role: {block: ids for block, ids in blocks.items() if block[1:] not in dropped}
        for role, blocks in roles.items()
    }
    assert read(gated / IDENTITIES) == expected
    assert read(gated / HELDOUT / "test_blocks.json") == expected["external_test"]
    outer_ids = {sid for ids in expected["external_test"].values() for sid in ids}
    assert read(gated / HELDOUT / "test_pairs.json") == [
        row
        for row in read(prepared / HELDOUT / "test_pairs.json")
        if row["signature_id_1"] in outer_ids and row["signature_id_2"] in outer_ids
    ]
    assert read(gated / DEV_SPLITS) == {
        "train": list(expected["train"]),
        "val": list(expected["validation"]),
        "unused_internal_test": list(expected["unused_internal_test"]),
    }
    assert not (gated / EXCLUDED).exists()
    assert list(gated.rglob(SIGNATURES)) == [gated / BENCHMARK / SIGNATURES]
    receipt = read(gated / "permissions.json")
    assert receipt["permission_sha256"] == {
        "s2ag": canonical_json_digest(sorted(retained)),
        "abstracts": canonical_json_digest(sorted(set(retained) - {restricted})),
    }
    assert receipt["dataset_source_sha256"] == {
        "qian": {
            "signatures": sha256_file(gated / BENCHMARK / SIGNATURES),
            "papers": sha256_file(gated / BENCHMARK / PAPERS),
            "clusters": sha256_file(gated / BENCHMARK / CLUSTERS),
            "specter_embeddings": sha256_file(gated / BENCHMARK / "qian_specter2.pkl"),
            "heldout_pairs": sha256_file(gated / HELDOUT / "test_pairs.json"),
        },
        "augmented": {
            "signatures": sha256_file(gated / "augmented/augmented_signatures.json"),
            "papers": sha256_file(gated / "augmented/augmented_papers.json"),
            "specter_embeddings": sha256_file(gated / "augmented/augmented_specter2.pkl"),
            "train_pairs": sha256_file(gated / "augmented/train_pairs.csv"),
            "heldout_pairs": sha256_file(gated / "augmented/test_pairs.json"),
        },
    }
    summary = read(gated / "population_summary.json")["datasets"]["qian"]
    assert summary["model_exclusions"]["excluded_development_signatures"] == 0
    assert summary["canonical_names"]["rows"] == summary["signature_count"] == 4 * len(retained)
    assert not list(gated.rglob("preparation_report.public_gate.json"))
    original_blocks = roles["train"] | roles["validation"] | roles["unused_internal_test"]
    gated_blocks = expected["train"] | expected["validation"] | expected["unused_internal_test"]
    assert load_population_corrections(gated) == {
        "qian": {
            "original_block_membership_sha256": block_membership_sha256(original_blocks),
            "corrected_block_membership_sha256": block_membership_sha256(gated_blocks),
        }
    }
    assert read(gated / "augmented/test_pairs.json") == [retained_pair]
    assert _read_pairs(gated / "augmented/train_pairs.csv") == [{**retained_pair, "label": "0"}]
    augmented_papers = read(gated / "augmented/augmented_papers.json")
    assert {pid: row["abstract"] for pid, row in augmented_papers.items()} == {
        ids[1][1]: "Has Abstract",
        ids[2][1]: "Full text",
    }
    with (gated / "augmented/augmented_specter2.pkl").open("rb") as stream:
        assert pickle.load(stream).keys() == augmented_papers.keys()


def _gate_and_convert_qian(prepared: Path, work: Path, *, drop_papers: set[str]) -> Path:
    allowed = work.with_suffix(".json")
    write(allowed, sorted(read(prepared / BENCHMARK / PAPERS).keys() - drop_papers))
    gate_prepared_benchmarks(prepared, work, allowed_papers=allowed, abstract_allowed_papers=allowed)
    index, _ = write_name_counts_index(work, tiny_name_counts_tuple())
    arrow = work / "benchmarks/qian"
    convert_runtime_dataset_to_arrow(
        sources=benchmark_dataset_sources(work / BENCHMARK.parent, "qian"),
        output_dir=arrow,
        root_manifest_dir=arrow.parent,
        name_counts_index_root=Path(index),
        n_jobs=1,
        overwrite=False,
        skip_name_counts_index=False,
        redact_emails=True,
    )
    return arrow / "manifest.json"


def _loaded_qian_folds(dataset: ModelDataset, *, seed: int) -> tuple[dict[str, list[str]], ...]:
    with open_plan_arrow(dataset) as arrow:
        development = load_development_dataset(
            "qian",
            dataset,
            arrow,
            name_tuples=frozenset(),
            random_seed=seed,
            n_jobs=1,
            train_pairs_size=10,
            val_pairs_size=10,
        )
        folds = development.split_cluster_signatures()
        heldout = load_heldout_dataset("qian", dataset, arrow, name_tuples=frozenset(), n_jobs=1)
        outer = heldout.get_blocks()
        excluded = excluded_signature_ids(dataset)
        assert excluded
        for population in (development, heldout):
            assert excluded.isdisjoint(population.signatures)
        for pairs, blocks in zip(resolve_selection_pairs(development), folds[:2], strict=True):
            assert pairs
            assert {sid for left, right, _ in pairs for sid in (left, right)} <= {
                sid for ids in blocks.values() for sid in ids
            }
        return (*folds, outer)


def test_direct_plan_preserves_surviving_folds_and_excludes_reserved_signatures(
    _gate_template: Path, tmp_path: Path
) -> None:
    prepared = _gate_template / "prepared"
    identities = read(prepared / IDENTITIES)
    dropped_block = next(iter(identities["train"]))
    original = tmp_path / "original"
    _gate_and_convert_qian(prepared, original, drop_papers=set())
    write_model_plan(work_root=original, release_version="1.5")
    baseline = load_model_plan(original / "pairwise/model_plan.json").datasets["qian"]
    before = _loaded_qian_folds(baseline, seed=1111)
    assert before == tuple(identities[role] for role in (*DEVELOPMENT_ROLES, "external_test"))

    work = tmp_path / "work"
    manifest = _gate_and_convert_qian(prepared, work, drop_papers={dropped_block[1:]})
    args = ["plan", "--work-root", str(work), "--release-version", "1.5", "--datasets", "qian"]
    plan_path = work / "pairwise/model_plan.json"
    manifest_bytes = manifest.read_bytes()
    payload = read(manifest)
    assert payload["paths"]["name_counts_index"] == "../../name_counts_index"
    payload["paths"]["name_counts_index"] = "../../other/name_counts_index"
    write(manifest, payload)
    with pytest.raises(ValueError, match="Arrow manifest must reference the work root's name_counts_index"):
        main(args)
    manifest.write_bytes(manifest_bytes)

    for relative_path in (Path("permissions.json"), DEV_SPLITS):
        path = work / relative_path
        contents = path.read_bytes()
        path.unlink()
        with pytest.raises(FileNotFoundError) as error:
            main(args)
        assert error.value.filename == str(path)
        path.write_bytes(contents)
    assert not plan_path.exists()

    assert main(args) == 0
    plan = load_model_plan(plan_path)
    assert plan.release_version == "1.5"
    (dataset_name,) = plan.datasets
    assert dataset_name == "qian"
    dataset = plan.datasets[dataset_name]
    assert dataset.files["arrow"] == manifest
    assert dataset.files["dev_splits"] == work / "pairwise" / DEV_SPLITS
    assert dataset.files["excluded_signatures"] == work / "pairwise" / EXCLUDED
    assert dataset.files["heldout_blocks"] == work / "pairwise" / HELDOUT / "test_blocks.json"
    assert (work / "pairwise/permissions.json").read_bytes() == (work / "permissions.json").read_bytes()
    assert excluded_signature_ids(dataset) == set(read(original / EXCLUDED))

    after = _loaded_qian_folds(dataset, seed=1111)
    for prior_fold, gated_fold in zip(before, after, strict=True):
        survivors = {block: ids for block, ids in prior_fold.items() if block != dropped_block}
        assert gated_fold == survivors
        assert list(gated_fold) == list(survivors)
    assert development_split_members("qian", dataset, random_seed=42) == tuple(
        {sid for members in fold.values() for sid in members} for fold in after[:2]
    )


def test_direct_plan_rejects_missing_arrow_block_metadata(_gate_template: Path, tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    copy_template(_gate_template / "prepared", prepared)
    path = prepared / BENCHMARK / SIGNATURES
    signatures = read(path)
    signatures["2"]["author_info"]["block"] = ""
    write(path, signatures)
    work = tmp_path / "work"
    _gate_and_convert_qian(prepared, work, drop_papers=set())

    with pytest.raises(ValueError, match="empty or null author_block in signatures batch"):
        write_model_plan(work_root=work, release_version="1.5")
    assert not (work / "pairwise/model_plan.json").exists()


def test_publish_rejects_replaced_gated_policy_receipt(_gate_template: Path, tmp_path: Path) -> None:
    prepared = _gate_template / "prepared"
    work = tmp_path / "work"
    _gate_and_convert_qian(prepared, work, drop_papers=set())
    write_model_plan(work_root=work, release_version="1.5")
    broadened = tmp_path / "broader-policy.json"
    write(broadened, sorted(read(prepared / BENCHMARK / PAPERS).keys() | {"500"}))
    other = tmp_path / "other-gate"
    gate_prepared_benchmarks(prepared, other, allowed_papers=broadened, abstract_allowed_papers=broadened)
    original = read(work / "permissions.json")
    replacement = read(other / "permissions.json")
    assert original["dataset_source_sha256"] == replacement["dataset_source_sha256"]
    assert original["permission_sha256"] != replacement["permission_sha256"]
    (work / "pairwise/permissions.json").write_bytes((other / "permissions.json").read_bytes())
    with pytest.raises(ValueError, match="permissions.json digest mismatch"):
        write_release_bundles(work, tmp_path / "release")
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("fold", ("train", "unused_internal_test"))
def test_direct_plan_requires_train_and_validation_folds(_gate_template: Path, tmp_path: Path, fold: str) -> None:
    prepared = _gate_template / "prepared"
    blocks = read(prepared / IDENTITIES)[fold]
    work = tmp_path / "work"
    _gate_and_convert_qian(prepared, work, drop_papers={block[1:] for block in blocks})
    if fold == "unused_internal_test":
        write_model_plan(work_root=work, release_version="1.5")
        assert read(work / "pairwise" / DEV_SPLITS)[fold] == []
    else:
        with pytest.raises(ValueError, match="train and validation development folds must be nonempty"):
            write_model_plan(work_root=work, release_version="1.5")


def test_regate_matches_the_population_recorded_by_heldout_evaluation(_gate_template: Path, tmp_path: Path) -> None:
    prepared = _gate_template / "prepared"
    first, second, *_ = read(prepared / IDENTITIES)["train"]
    previous = tmp_path / "previous"
    _gate_and_convert_qian(prepared, previous, drop_papers={first[1:]})
    write_model_plan(work_root=previous, release_version="1.5")
    baseline = load_model_plan(previous / "pairwise/model_plan.json").datasets["qian"]
    with open_plan_arrow(baseline) as arrow:
        trained = load_development_dataset("qian", baseline, arrow, name_tuples=frozenset(), random_seed=1111, n_jobs=1)
    recorded = block_membership_sha256(trained.get_blocks())
    assert load_population_corrections(previous)["qian"]["original_block_membership_sha256"] != recorded
    work = tmp_path / "regated"
    _gate_and_convert_qian(previous, work, drop_papers={second[1:]})
    write_model_plan(work_root=work, release_version="1.5")
    evaluation = load_model_plan(work / "pairwise/model_plan.json").datasets["qian"]
    with open_plan_arrow(evaluation) as arrow:
        _, blocks = _heldout_dataset(
            "qian",
            evaluation,
            arrow,
            recorded={"qian": {"block_membership_sha256": recorded}},
            corrections=load_population_corrections(work / "pairwise"),
            random_seed=1111,
            name_tuples=frozenset(),
            n_jobs=1,
        )
    assert blocks == read(previous / HELDOUT / "test_blocks.json")


@pytest.mark.parametrize("change", ["none", "train_csv", "heldout_json"])
def test_plan_checks_gated_fixed_pair_labels(tmp_path: Path, change: str) -> None:
    sources = tmp_path / "sources"
    files = write_pairwise_dataset(sources, "medline")
    fixed = sources / "medline"
    for split, right in (("train", "1"), ("val", "2"), ("test", "3")):
        _write_pairs(
            fixed / f"{split}_pairs.csv",
            dict(zip(PAIR_FIELDS, ("signature-0-0", f"signature-0-{right}", 1), strict=True)),
        )
    prepared = tmp_path / "prepared"
    report = prepare_benchmark("medline", source_root=sources, output_root=prepared, fixed_pair_root=sources)
    write(prepared / "population_summary.json", {"datasets": {"medline": report}})
    if change == "heldout_json":
        path = prepared / "heldout/medline/test_pairs.json"
        write(path, [read(path)[0] | {"label": 0}])
    allowed = tmp_path / "allowed.json"
    write(allowed, sorted(read(files["papers"])))
    work = tmp_path / "work"
    gate_prepared_benchmarks(prepared, work, allowed_papers=allowed, abstract_allowed_papers=allowed)
    index, _ = write_name_counts_index(work, tiny_name_counts_tuple())
    convert_release_arrow(work / "benchmark_source", "medline", work / "benchmarks", Path(index), redact_emails=True)
    if change == "train_csv":
        path = work / "benchmark_source/medline/train_pairs.csv"
        _write_pairs(path, _read_pairs(path)[0] | {"label": 0})
        message = "dataset source digests differ from the gated permission receipt"
    else:
        message = "gated test_pairs.csv differs from test_pairs.json"
    if change == "none":
        write_model_plan(work_root=work, release_version="1.5")
        write_release_bundles(work, tmp_path / "release")
        assert (tmp_path / "release/dataset/benchmarks/medline/test_pairs.csv").is_file()
    else:
        with pytest.raises(ValueError, match=message):
            write_model_plan(work_root=work, release_version="1.5")


def test_prepare_rejects_multiple_unknown_sidecars(inputs: Inputs) -> None:
    source, _, output = inputs
    write(source / "qian/restored_unknown_signature_ids_other.json", [])
    with pytest.raises(ValueError, match="Multiple unknown-signature sidecars beside labels"):
        prepare(inputs)
    assert not output.exists()


def test_reserved_scope_stays_out_of_pairs_and_eps(inputs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    source, legacy, baseline = inputs
    signatures_path = source / "qian" / "qian_signatures.json"
    clusters_path = source / "qian" / "qian_clusters.json"
    signatures, clusters = read(signatures_path), read(clusters_path)
    for row in signatures.values():
        row["author_info"]["email"] = None
    with threadpool_limits(limits=1):
        dataset = dataset_for_split("qian", signatures, clusters)
        outer_train, outer_val, outer_test = dataset.split_cluster_signatures()
    selected = [block for block in (*outer_train, *outer_val) if block != "b0"][:5]
    reserved_block, author_block, paper_block, explicit_author_block, explicit_paper_block = selected
    blocks = dataset.get_blocks()
    labels = members(clusters)
    reserved_member = blocks[reserved_block][0]
    author_member = blocks[author_block][0]
    old_cluster = labels[author_member]
    clusters[old_cluster]["signature_ids"].remove(author_member)
    clusters[labels[reserved_member]]["signature_ids"].append(author_member)
    signatures[blocks[paper_block][0]]["paper_id"] = signatures[reserved_member]["paper_id"]
    write(signatures_path, signatures)
    write(clusters_path, clusters)
    originals = {path: path.read_bytes() for path in (signatures_path, clusters_path)}
    prepare(inputs)
    exclusion_path = tmp_path / "exclusions.json"
    write(
        exclusion_path,
        {
            "qian": {
                "reserved_block_ids": [reserved_block, next(iter(outer_test))],
                "reserved_author_ids": [labels[blocks[explicit_author_block][0]]],
                "reserved_query_paper_ids": [str(signatures[blocks[explicit_paper_block][0]]["paper_id"])],
                "rationale": "Reserve fresh incremental query scope.",
                "reference": "fresh_inventory.json",
            }
        },
    )
    output = tmp_path / "reserved"
    args = [
        "benchmarks",
        f"--source-root={source}",
        f"--fixed-pair-root={legacy}",
        f"--output={output}",
        "--datasets=qian",
        f"--unknown-filename={UNKNOWN}",
        "--evaluation-pairs=10",
        f"--model-exclusions={exclusion_path}",
    ]
    assert main(args) == 0
    summary = read(output / "population_summary.json")
    assert summary["model_exclusions"]["sha256"] == sha256_file(exclusion_path)
    report = summary["datasets"]["qian"]
    populations = read(output / "populations" / "identities" / "qian.json")
    previous = read(baseline / "populations" / "identities" / "qian.json")
    assert populations["external_test"] == previous["external_test"]
    for path, original in originals.items():
        assert path.read_bytes() == original
    for filename in (SIGNATURES, CLUSTERS, UNKNOWN):
        assert (output / "benchmark_source" / "qian" / filename).read_bytes() == (
            baseline / "benchmark_source" / "qian" / filename
        ).read_bytes()
    for filename in ("test_blocks.json", "test_pairs.json"):
        assert (output / HELDOUT / filename).read_bytes() == (baseline / HELDOUT / filename).read_bytes()
    reserved_ids = {sid for ids in populations["reserved_incremental"].values() for sid in ids}
    assert read(output / EXCLUDED) == sorted(reserved_ids)
    assert set(blocks[reserved_block]) <= reserved_ids
    assert author_member in reserved_ids
    assert blocks[paper_block][0] in reserved_ids
    assert not set(blocks[author_block][1:]) & reserved_ids
    assert not set(blocks[paper_block][1:]) & reserved_ids
    outer_ids = {sid for ids in populations["external_test"].values() for sid in ids}
    assert not reserved_ids & outer_ids
    development_ids = signatures.keys() - outer_ids - reserved_ids
    model = {sid: row for sid, row in read(output / BENCHMARK / SIGNATURES).items() if sid in development_ids}
    model_clusters = subset_clusters(read(output / BENCHMARK / CLUSTERS), development_ids)
    assert not model_clusters.keys() & set(report["model_exclusions"]["reserved_author_ids"])
    assert not {str(row["paper_id"]) for row in model.values()} & set(report["model_exclusions"]["reserved_paper_ids"])
    assert report["model_exclusions"]["excluded_development_signatures"] == len(reserved_ids)
    assert report["model_exclusions"]["scope_in_external_test_signatures"] >= len(next(iter(outer_test.values())))
    with threadpool_limits(limits=1):
        model_dataset = dataset_for_split("qian", model, model_clusters)
        train, eps_validation, unused = model_dataset.split_cluster_signatures()
        pairs = model_dataset.pair_sampling(10, train)
    for actual, key in zip((train, eps_validation, unused), DEVELOPMENT_ROLES, strict=True):
        assert actual == populations[key]
        assert not reserved_ids & {sid for ids in actual.values() for sid in ids}
    assert not reserved_ids & {sid for left, right, _ in pairs for sid in (left, right)}


def test_reserved_scope_rejects_an_absent_block(inputs: Inputs) -> None:
    with pytest.raises(ValueError, match="Reserved blocks are absent from source"):
        prepare(inputs, model_exclusions=ModelExclusions(reserved_block_ids=("absent",)))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"qian": {"reserved_block_ids": ["b0", "b0"]}}, "Duplicate model exclusion reserved_block_ids"),
        ({"qian": {"reserved_block_id": ["b0"]}}, r"Unknown model exclusion fields: qian \['reserved_block_id'\]"),
    ],
    ids=["duplicate-block", "unknown-field"],
)
def test_model_exclusions_reject_bad_inventory(tmp_path: Path, payload: object, message: str) -> None:
    path = tmp_path / "exclusions.json"
    write(path, payload)
    with pytest.raises(ValueError, match=message):
        load_model_exclusions(path)


def test_correction_restores_unknown_and_keeps_known_move(inputs: tuple[Path, Path, Path], tmp_path: Path) -> None:
    source, _, output = inputs
    original_path = source / "qian" / "qian_clusters.json"
    staged = read(original_path)
    staged["c0-1"]["signature_ids"].remove("2")
    staged["c0-0"]["signature_ids"].append("2")
    staged["c0-1"]["signature_ids"].remove("3")
    stage_path = tmp_path / "corrections" / "qian" / "qian_clusters.json"
    write(stage_path, staged)
    receipt = tmp_path / "receipt.json"
    write(
        receipt,
        {
            "datasets": {
                "qian": {
                    "before_sha256": sha256_file(original_path),
                    "staged_sha256": sha256_file(stage_path),
                    "unlabeled_ids": ["3"],
                    "rows": 1,
                    "moved": 1,
                }
            }
        },
    )
    prepare(inputs, correction_receipt=receipt, correction_root=tmp_path / "corrections")
    current = members(read(output / "benchmark_source" / "qian" / "qian_clusters.json"))
    assert current["2"] == "c0-0"
    assert current["3"] == "c0-1"
    assert read(output / "benchmark_source" / "qian" / "restored_unknown_signature_ids_test.json") == ["0", "3"]


def test_augmentation_without_legacy_preserves_variant_ownership(inputs: Inputs, tmp_path: Path) -> None:
    prepare(inputs)
    destination = tmp_path / "augmented"
    report = augment(inputs, destination, omission_rate=0, use_legacy=False)
    assert report["unique_embedding_texts_to_refresh"] == 0
    signatures = read(destination / "augmented_signatures.json")
    papers = read(destination / "augmented_papers.json")
    owners = {row["paper_id"] for row in signatures.values()}
    assert len(owners) == len(signatures) == len(papers)
    assert owners == papers.keys()
    assert all(len(paper["authors"]) == 4 for paper in papers.values())
    assert all(row["author_info"]["first"] == "Jae-Hoon" for row in signatures.values())
    assert _finalize(destination, inputs[2])["vector_rows"] == len(signatures)


@pytest.fixture(scope="module")
def _augmentation_template(_source_template: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("pairwise-augmentation")
    inputs = _copy_inputs(_source_template, root)
    prepare(inputs)
    augment(inputs, root / "augmented", omission_rate=0)
    yield from _unchanged_template(root)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("label", "Stale augmentation label: qian "),
        ("unknown", "Unknown augmentation member: qian$"),
        ("heldout", "Population leakage: qian train$"),
    ],
    ids=["stale-label", "unknown-member", "heldout-pair"],
)
def test_finalizer_rejects_bad_training_pairs(
    _augmentation_template: Path, tmp_path: Path, fault: str, message: str
) -> None:
    copy_template(_augmentation_template, tmp_path)
    destination = tmp_path / "augmented"
    prepared = tmp_path / "prepared"
    pair_path = destination / "train_pairs.csv"
    first, *remaining = _read_pairs(pair_path)
    member = first["signature_id_1"].partition("___")[2]
    if fault == "label":
        first["label"] = str(1 - int(first["label"]))
    elif fault == "unknown":
        write(prepared / "benchmark_source/qian" / UNKNOWN, [member])
    else:
        test_path = destination / "test_pairs.csv"
        first, *test_rows = _read_pairs(test_path)
        _write_pairs(test_path, *test_rows)
    _write_pairs(pair_path, first, *remaining)
    with pytest.raises(ValueError, match=message):
        _finalize(destination, prepared)


def test_medline_augmentation_requires_the_correct_fixed_pair_split(tmp_path: Path) -> None:
    source = tmp_path / "medline"
    source.mkdir()
    for split, right in (("train", "2"), ("val", "3"), ("test", "4")):
        _write_pairs(source / f"{split}_pairs.csv", dict(zip(PAIR_FIELDS, ("1", right, 1), strict=True)))
    pair = ("medline___4", "medline___1", 1)
    with pytest.raises(ValueError, match="fixed-pair-root"):
        validate_augmented_sources({"train": [pair]}, tmp_path, (), seed=1111)
    with pytest.raises(ValueError, match="population leakage"):
        validate_augmented_sources({"train": [pair]}, tmp_path, (), seed=1111, fixed_pair_root=tmp_path)
    validate_augmented_sources({"test": [pair]}, tmp_path, (), seed=1111, fixed_pair_root=tmp_path)
    with pytest.raises(ValueError, match="leakage"):
        validate_augmented_sources(
            {"train": [("medline___1", "medline___2", 1)], "test": [pair]},
            tmp_path,
            (),
            seed=1111,
            fixed_pair_root=tmp_path,
        )


def test_augmentation_leaves_blank_vectors_absent(inputs: Inputs, tmp_path: Path) -> None:
    source, _, prepared = inputs
    paper_path = source / "qian" / PAPERS
    papers = read(paper_path)
    for paper in papers.values():
        paper.update(title="", abstract="")
    write(paper_path, papers)
    with (source / "qian/qian_specter2.pkl").open("wb") as stream:
        pickle.dump((np.empty((0, 768), dtype=np.float32), np.asarray([], dtype="U1")), stream, protocol=4)
    prepare(inputs)
    destination = tmp_path / "augmented"
    report = augment(inputs, destination, omission_rate=0)
    assert report["unique_embedding_texts_to_refresh"] == 0
    assert read(destination / "vector_ids.json") == []
    counts = _finalize(destination, prepared)
    assert counts["vector_rows"] == 0
    assert counts["absent_blank_vectors"] == report["signature_count"]


def _variant_paper(**fields: Any) -> dict[str, Any]:
    return {
        "title": "Title",
        "abstract": "",
        "paper_id": "p",
        "references": [],
        "venue": None,
        "journal_name": None,
        "authors": [],
        **fields,
    }


def _variant(
    signature: dict[str, Any],
    paper: dict[str, Any],
    *,
    old_paper: dict[str, Any] | None = None,
    cached_paper: dict[str, Any] | None = None,
    omission_rate: float = 0,
    **options: Any,
) -> tuple[dict, dict, Counter[str]]:
    return make_variant(
        "qian",
        signature["signature_id"],
        signature,
        paper,
        rng=random.Random(1111),
        old_paper=paper if old_paper is None else old_paper,
        cached_paper=cached_paper,
        omission_rate=omission_rate,
        **options,
    )


def test_variants_keep_separate_author_rows_and_raw_compound_names() -> None:
    paper = _variant_paper(abstract="Abstract", authors=[{"position": 0}, {"position": 1}])
    signatures: list[dict[str, Any]] = [
        {
            "signature_id": str(index),
            "paper_id": "p",
            "author_info": dict(COMPOUND_NAME, position=index, affiliations=[]),
        }
        for index in range(2)
    ]
    (first, first_paper, _), (second, second_paper, _) = [
        _variant(signature, paper, omission_rate=1) for signature in signatures
    ]
    assert first["paper_id"] != second["paper_id"]
    assert first_paper["authors"] == [{"position": 0}]
    assert second_paper["authors"] == [{"position": 1}]
    assert len(paper["authors"]) == 2
    assert all(signature["author_info"]["first"] == "Jae-Hoon" for signature in signatures)
    full, _, _ = _variant(signatures[0], paper)
    assert (full["author_info"]["first"], full["author_info"]["middle"]) == ("Jae-Hoon", "M")


def test_translation_cache_ignores_changed_source_titles() -> None:
    title, old_title = "Unicode Standard Version 8.0", "Unicode Standard Version 3.0"
    signature = {
        "signature_id": "s",
        "paper_id": "p",
        "author_info": dict(first="Jae-Hoon", middle=None, last="Lee", position=0, affiliations=[]),
    }
    _, variant, counts = _variant(
        signature,
        _variant_paper(title=title),
        old_paper=_variant_paper(title=old_title),
        cached_paper={"title": "French translation of version 3.0"},
    )
    assert variant["title"] == title
    assert counts["cached_translation_source_change"] == 1
    assert not counts["cached_translation_applied"]
