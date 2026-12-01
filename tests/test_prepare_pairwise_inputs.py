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
from s2and.production_training_contract import block_membership_sha256
from scripts.common.plan_datasets import POPULATION_CORRECTIONS_NAME, load_population_corrections
from scripts.intake.gate_prepared_benchmarks import gate_prepared_benchmarks
from scripts.pairwise._pairwise_augmentation import (
    build_augmentation,
    finalize_augmentation,
    make_variant,
    vector_action,
)
from scripts.pairwise.prepare_pairwise_inputs import (
    ModelExclusions,
    dataset_for_split,
    load_model_exclusions,
    main,
    members,
    prepare_benchmark,
    read,
    write,
)
from tests.fixture_templates import copy_template

pytestmark = pytest.mark.tooling

UNKNOWN = "restored_unknown_signature_ids_test.json"
IDENTITIES = Path("populations/identities/qian.json")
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
    model = read(output / "populations" / "model_source" / "qian" / "qian_signatures.json")
    clusters = read(output / "populations" / "model_source" / "qian" / "qian_clusters.json")
    with threadpool_limits(limits=1):
        inner = dataset_for_split("qian", model, clusters, seed=1234).split_cluster_signatures()
    for actual, key in zip(inner, ("train", "validation", "unused_internal_test"), strict=True):
        assert actual == populations[key]
    external = {sid for block in populations["external_test"].values() for sid in block}
    assert not external & model.keys()
    assert external | model.keys() == original.keys()
    assert list(model) == [sid for sid in original if sid not in external]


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


@pytest.mark.parametrize("drop_development", [False, True], ids=["holdout-only", "development-too"])
def test_gate_keeps_prepared_roles_and_checks_augmented_origins(
    _gate_template: Path, tmp_path: Path, drop_development: bool
) -> None:
    prepared = tmp_path / "prepared"
    copy_template(_gate_template / "prepared", prepared)
    roles = read(prepared / IDENTITIES)
    reserved = next(iter(roles["reserved_incremental"]))
    external = next(iter(roles["external_test"]))
    development = next(iter(roles["train"]))
    dropped = {external[1:], reserved[1:]}
    if drop_development:
        dropped.add(development[1:])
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
    assert read(gated / "populations/evaluation_source/qian/test_blocks.json") == expected["external_test"]
    summary = read(gated / "population_summary.json")["datasets"]["qian"]
    assert summary["model_exclusions"]["excluded_development_signatures"] == 0
    assert summary["canonical_names"]["rows"] == summary["signature_count"] == 4 * len(retained)
    assert not list(gated.rglob("preparation_report.public_gate.json"))
    corrections = load_population_corrections(gated)
    if drop_development:
        original_blocks = roles["train"] | roles["validation"] | roles["unused_internal_test"]
        gated_blocks = expected["train"] | expected["validation"] | expected["unused_internal_test"]
        assert corrections == {
            "qian": {
                "original_block_membership_sha256": block_membership_sha256(original_blocks),
                "corrected_block_membership_sha256": block_membership_sha256(gated_blocks),
            }
        }
    else:
        assert not corrections and not (gated / POPULATION_CORRECTIONS_NAME).exists()
    assert read(gated / "augmented/test_pairs.json") == [retained_pair]
    assert _read_pairs(gated / "augmented/train_pairs.csv") == [{**retained_pair, "label": "0"}]
    augmented_papers = read(gated / "augmented/augmented_papers.json")
    assert {pid: row["abstract"] for pid, row in augmented_papers.items()} == {
        ids[1][1]: "Has Abstract",
        ids[2][1]: "Full text",
    }
    with (gated / "augmented/augmented_specter2.pkl").open("rb") as stream:
        assert pickle.load(stream).keys() == augmented_papers.keys()


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("restored_unknown_signature_ids_.json", "Unknown-signature filename must be a plain basename"),
        ("restored_unknown_signature_ids_*.json", "Unknown-signature filename must be a plain basename"),
        (UNKNOWN, "Multiple unknown-signature sidecars beside labels"),
    ],
    ids=["missing-suffix", "wildcard", "multiple-sidecars"],
)
def test_prepare_rejects_invalid_unknown_sidecars(inputs: Inputs, filename: str, message: str) -> None:
    source, legacy, output = inputs
    if filename == UNKNOWN:
        write(source / "qian/restored_unknown_signature_ids_other.json", [])
    else:
        source = legacy = output.parent / "absent"
    with pytest.raises(ValueError, match=message):
        prepare_benchmark(
            "qian", source_root=source, fixed_pair_root=legacy, output_root=output, unknown_filename=filename
        )
    assert not output.exists()


def test_finalize_cli_rejects_invalid_unknown_filename(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error:
        main(["finalize", "--prepared-root", "absent", "--root", str(output), "--unknown-filename", "unknown.json"])
    assert error.value.code == 2
    assert (
        "argument --unknown-filename: invalid validate_unknown_filename value: 'unknown.json'"
        in capsys.readouterr().err
    )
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
    for path in (baseline / "populations" / "evaluation_source" / "qian").iterdir():
        assert (output / "populations" / "evaluation_source" / "qian" / path.name).read_bytes() == path.read_bytes()
    model_root = output / "populations" / "model_source" / "qian"
    model, model_clusters = read(model_root / "qian_signatures.json"), read(model_root / "qian_clusters.json")
    reserved_ids = {sid for ids in populations["reserved_incremental"].values() for sid in ids}
    assert set(blocks[reserved_block]) <= reserved_ids
    assert author_member in reserved_ids
    assert blocks[paper_block][0] in reserved_ids
    assert not set(blocks[author_block][1:]) & reserved_ids
    assert not set(blocks[paper_block][1:]) & reserved_ids
    assert not model.keys() & reserved_ids
    assert model.keys() | reserved_ids == read(baseline / "populations/model_source/qian/qian_signatures.json").keys()
    assert not model_clusters.keys() & set(report["model_exclusions"]["reserved_author_ids"])
    assert not {str(row["paper_id"]) for row in model.values()} & set(report["model_exclusions"]["reserved_paper_ids"])
    assert report["model_exclusions"]["excluded_development_signatures"] == len(reserved_ids)
    assert report["model_exclusions"]["scope_in_external_test_signatures"] >= len(next(iter(outer_test.values())))
    with threadpool_limits(limits=1):
        model_dataset = dataset_for_split("qian", model, model_clusters)
        train, eps_validation, unused = model_dataset.split_cluster_signatures()
        pairs = model_dataset.pair_sampling(10, train)
    for actual, key in zip(
        (train, eps_validation, unused), ("train", "validation", "unused_internal_test"), strict=True
    ):
        assert actual == populations[key]
        assert not reserved_ids & {sid for ids in actual.values() for sid in ids}
    assert not reserved_ids & {sid for left, right, _ in pairs for sid in (left, right)}


@pytest.mark.parametrize(
    ("exclusions", "message"),
    [
        (ModelExclusions(reserved_block_ids=("absent",)), "Reserved blocks are absent from source"),
        (ModelExclusions(reserved_author_ids=("absent",)), "Reserved authors are absent from source"),
        (ModelExclusions(reserved_query_paper_ids=("absent",)), "Reserved query papers are absent from source"),
    ],
    ids=["block", "author", "query-paper"],
)
def test_reserved_scope_rejects_absent_ids(
    inputs: tuple[Path, Path, Path], exclusions: ModelExclusions, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        prepare(inputs, model_exclusions=exclusions)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "Model exclusions must contain a dataset-keyed object"),
        ({"qian": {"reserved_block_ids": "b0"}}, "Model exclusion reserved_block_ids must contain nonempty string IDs"),
        ({"qian": {"reserved_block_ids": ["b0", "b0"]}}, "Duplicate model exclusion reserved_block_ids"),
        (
            {"qian": {"reserved_author_ids": [123]}},
            "Model exclusion reserved_author_ids must contain nonempty string IDs",
        ),
        ({"qian": {"reserved_block_id": ["b0"]}}, r"Unknown model exclusion fields: qian \['reserved_block_id'\]"),
    ],
    ids=["non-object", "non-list", "duplicate-block", "non-string-author", "unknown-field"],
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
        ("population", "Population leakage: qian train$"),
        ("heldout", "Population leakage: qian train$"),
    ],
    ids=["stale-label", "unknown-member", "outside-train", "heldout-pair"],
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
    elif fault == "population":
        populations = read(prepared / IDENTITIES)
        populations["train"] = {
            block: [sid for sid in ids if sid != member] for block, ids in populations["train"].items()
        }
        write(prepared / IDENTITIES, populations)
    else:
        test_path = destination / "test_pairs.csv"
        first, *test_rows = _read_pairs(test_path)
        _write_pairs(test_path, *test_rows)
    _write_pairs(pair_path, first, *remaining)
    with pytest.raises(ValueError, match=message):
        _finalize(destination, prepared)


@pytest.mark.parametrize("omit_abstract", [False, True], ids=["missing-blank-vectors", "omitted-only-text"])
def test_augmentation_leaves_blank_vectors_absent(inputs: Inputs, tmp_path: Path, omit_abstract: bool) -> None:
    source, _, prepared = inputs
    paper_path = source / "qian" / PAPERS
    papers = read(paper_path)
    for paper in papers.values():
        paper.update(title="", abstract="Only source text" if omit_abstract else "")
    write(paper_path, papers)
    if not omit_abstract:
        with (source / "qian/qian_specter2.pkl").open("wb") as stream:
            pickle.dump((np.empty((0, 768), dtype=np.float32), np.asarray([], dtype="U1")), stream, protocol=4)
    prepare(inputs)
    destination = tmp_path / "augmented"
    report = augment(inputs, destination, omission_rate=int(omit_abstract))
    assert report["unique_embedding_texts_to_refresh"] == 0
    assert read(destination / "vector_ids.json") == []
    if omit_abstract:
        counts = report["datasets"]["qian"]["corruptions"]
    else:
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


def test_vector_policy_without_stream_dependencies() -> None:
    original = {"title": "Title", "abstract": "Abstract"}
    assert vector_action({"title": " ", "abstract": ""}, original, has_source_vector=True) == "absent"
    assert vector_action(original, original, has_source_vector=False) == "refresh"
    assert vector_action(original, original, has_source_vector=True) == "reuse"


@pytest.mark.parametrize(
    ("title", "old_title"),
    [
        ("Unicode Standard Version 8.0", "Unicode Standard Version 3.0"),
        ("unicode standard version 8.0", "Unicode Standard Version 8.0"),
    ],
    ids=["version-change", "capitalization-change"],
)
def test_translation_cache_ignores_changed_source_titles(title: str, old_title: str) -> None:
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
