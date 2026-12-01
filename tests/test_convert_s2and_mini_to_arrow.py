from __future__ import annotations

import json
import pickle
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from s2and.arrow_inputs import ArrowDataset, MissingArrowArtifactError
from s2and.arrow_training import build_training_anddata_from_arrow
from s2and.incremental_linking.feature_block import (
    write_arrow_ipc_table,
    write_raw_arrow_batch_lookup_indexes,
)
from s2and.incremental_linking.feature_block_arrow import write_name_counts_index
from s2and.text import detect_language
from scripts.common import arrow_conversion_helpers, email_redaction
from scripts.intake import convert_to_arrow
from scripts.intake.convert_to_arrow import RuntimeDatasetSources
from tests.fixture_templates import copy_template
from tests.helpers import tiny_name_counts_tuple, write_test_arrow_artifact_manifest

# These publish datasets, which needs the release email key.
pytestmark = pytest.mark.tooling


def _sources(source_dir: Path, dataset: str) -> RuntimeDatasetSources:
    return RuntimeDatasetSources(
        dataset=dataset,
        source_dir=source_dir,
        signatures_path=source_dir / f"{dataset}_signatures.json",
        papers_path=source_dir / f"{dataset}_papers.json",
    )


def _minimal_tables(row_count: int = 1) -> dict[str, pa.Table]:
    paper_ids = [f"p{i + 1}" for i in range(row_count)]
    positions = list(range(row_count))
    empty = [""] * row_count
    signatures = pa.table(
        dict(
            signature_id=[f"s{i + 1}" for i in range(row_count)],
            paper_id=paper_ids,
            author_first=["Ada"] * row_count,
            author_middle=empty,
            author_last=["Lovelace"] * row_count,
            author_suffix=empty,
            author_affiliations=[["Analytical Engine"]] * row_count,
            author_orcid=empty,
            author_position=positions,
        )
    )
    papers = pa.table(
        dict(
            paper_id=paper_ids,
            title=["Notes"] * row_count,
            venue=["Proceedings"] * row_count,
            journal_name=["Journal"] * row_count,
        )
    )
    authors = pa.table(dict(paper_id=paper_ids, position=positions, author_name=["Ada Lovelace"] * row_count))
    return {"signatures": signatures, "papers": papers, "paper_authors": authors}


def _write_tables(root: Path, tables: dict[str, pa.Table]) -> dict[str, str]:
    return {name: write_arrow_ipc_table(table, root / f"{name}.arrow") for name, table in tables.items()}


def test_join_canonical_benchmark_names_replaces_only_name_fields() -> None:
    signatures = {
        signature_id: dict(
            signature_id=signature_id,
            paper_id=paper_id,
            author_info=dict(first=first, middle=None, last=last, block="keep"),
        )
        for signature_id, paper_id, first, last in [
            ("s2", "p2", "Jean Marie", "Müller"),
            ("s1", "p1", "Ada", "Lovelace"),
        ]
    }
    original = json.loads(json.dumps(signatures))
    canonical_rows = [
        dict(signature_id="s1", first="ada", middle="", last="lovelace"),
        dict(signature_id="s2", first="jean-marie", middle="", last="muller"),
    ]

    joined, report = convert_to_arrow.join_canonical_benchmark_names(signatures, canonical_rows)

    assert signatures == original
    assert set(joined) == {"s1", "s2"}
    assert joined["s2"]["author_info"] == dict(first="jean-marie", middle="", last="muller", block="keep")
    assert joined["s2"]["paper_id"] == "p2"
    assert report == dict(rows=2, changed_signatures=2, field_changes=dict(first=2, middle=2, last=2))


@pytest.mark.parametrize(
    ("canonical_ids", "message"),
    [
        (["s1", "s1"], "canonical name rows contains duplicate signature_id: 's1'"),
        ([], "missing=['s1'], extra=[]"),
        (["s1", "s2"], "missing=[], extra=['s2']"),
    ],
    ids=["duplicate", "missing", "extra"],
)
def test_join_canonical_benchmark_names_rejects_invalid_ids(canonical_ids: list[str], message: str) -> None:
    original_name = dict(first="Ada", middle=None, last="Lovelace")
    signatures = {"s1": dict(signature_id="s1", paper_id="p1", author_info=original_name)}
    canonical_rows = [dict(signature_id=key, first="ada", middle="", last="lovelace") for key in canonical_ids]
    with pytest.raises(ValueError, match=rf"{re.escape(message)}$"):
        convert_to_arrow.join_canonical_benchmark_names(signatures, canonical_rows)


def test_arrow_manifest_files_exclude_request_local_sidecars(tmp_path: Path) -> None:
    signatures_path = tmp_path / "signatures.arrow"
    signatures_path.write_bytes(b"signatures")
    sidecar_keys = ["query_signatures", "cluster_seeds", "cluster_seed_disallows", "altered_cluster_signatures"]
    sidecar_paths = {key: tmp_path / f"{key.replace('_', '-')}.arrow" for key in sidecar_keys}
    for key, path in sidecar_paths.items():
        path.write_bytes(key.encode("utf-8"))
    paths = {"signatures": str(signatures_path), **{key: str(path) for key, path in sidecar_paths.items()}}

    first = convert_to_arrow.build_arrow_artifact_manifest(paths, tmp_path)["files"]
    for path in sidecar_paths.values():
        path.write_bytes(b"request-local replacement")
    second = convert_to_arrow.build_arrow_artifact_manifest(paths, tmp_path)["files"]

    assert set(first) == {"signatures"}
    assert second == first


@pytest.mark.parametrize(
    ("command", "selection", "datasets"),
    [
        ("benchmark", ["--run-full"], ["first", "second"]),
        ("linker-replay", ["--run-full"], ["pubmed"]),
        ("linker-replay", ["--datasets", "pubmed"], ["pubmed"]),
    ],
    ids=["benchmark-full", "linker-replay-full", "linker-replay-explicit"],
)
def test_runtime_cli_selects_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    selection: list[str],
    datasets: list[str],
) -> None:
    calls: list[dict[str, Any]] = []
    discovered: list[str] = []

    def record_conversion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        # Production conversion reports omit the dataset name.
        return {"kind": "s2and_arrow_dataset", "paths": {}, "files": {}}

    def discover(*_roots: Path) -> list[str]:
        discovered.extend(datasets)
        return datasets

    source_args = ["--source-root", str(tmp_path / "source")]
    output_root = datasets_root = tmp_path / "out"
    if command == "linker-replay":
        source_args = ["--raw-root", str(tmp_path / "raw"), "--embeddings-root", str(tmp_path / "embeddings")]
        output_root = tmp_path / "linker_replay_20260513"
        datasets_root = output_root / "datasets"
    source_kind = command.replace("-", "_")

    def dataset_sources(root: Path, *args: Path | str) -> RuntimeDatasetSources:
        dataset = str(args[-1])
        return _sources(root / dataset, dataset)

    monkeypatch.setattr(convert_to_arrow, f"discover_{source_kind}_datasets", discover)
    monkeypatch.setattr(convert_to_arrow, f"{source_kind}_dataset_sources", dataset_sources)
    monkeypatch.setattr(convert_to_arrow, "convert_runtime_dataset_to_arrow", record_conversion)
    argv = ["convert_to_arrow.py", command, *source_args, "--output-root", str(output_root)]
    monkeypatch.setattr(sys, "argv", [*argv, *selection, "--skip-validation"])

    convert_to_arrow.main()

    assert discovered == (datasets if "--run-full" in selection else [])
    assert [call["sources"].dataset for call in calls] == datasets
    assert [call["selected_embedding"] for call in calls] == ["specter2"] * len(datasets)
    assert [call["output_dir"] for call in calls] == [datasets_root / name for name in datasets]
    assert [call["root_manifest_dir"] for call in calls] == [output_root] * len(datasets)
    output = capsys.readouterr().out
    assert json.loads(output[output.rindex('{\n  "datasets"') :])["datasets"] == datasets


def _convert(
    tmp_path: Path,
    sources: RuntimeDatasetSources,
    *,
    overwrite: bool = False,
    name_counts_index_root: Path | None = None,
    skip_name_counts_index: bool = True,
) -> dict[str, Any]:
    output_root = tmp_path / "out"
    return convert_to_arrow.convert_runtime_dataset_to_arrow(
        redact_emails=True,
        sources=sources,
        output_dir=output_root / sources.dataset,
        root_manifest_dir=output_root,
        name_counts_index_root=name_counts_index_root,
        n_jobs=1,
        overwrite=overwrite,
        skip_name_counts_index=skip_name_counts_index,
    )


def test_runtime_conversion_requires_selected_specter2_before_writing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="^Dataset 'dummy' has no specter2 source; .*requires SPECTER2$"):
        _convert(tmp_path, _sources(tmp_path / "source" / "dummy", "dummy"))
    assert not (tmp_path / "out" / "dummy").exists()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _file_bytes(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def source_templates(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("conversion_sources")
    source_dir = root / "dummy"
    source_dir.mkdir()
    sources = _sources(source_dir, "dummy")
    author: dict[str, Any] = dict(position=0, block="a lovelace", first="Ada", middle=None, last="Lovelace")
    author.update(suffix=None, affiliations=[], email=None)
    paper: dict[str, Any] = dict(
        paper_id="p1", title="Notes on the Analytical Engine", abstract=None, venue=None, journal_name=None
    )
    paper.update(authors=[dict(position=0, author_name="Ada Lovelace")], year=1843)
    _write_json(sources.signatures_path, {"s1": dict(signature_id="s1", paper_id="p1", author_info=author)})
    _write_json(sources.papers_path, {"p1": paper})
    for filename, value in (("dummy_specter.pickle", 1.0), ("dummy_specter2.pkl", 2.0)):
        (source_dir / filename).write_bytes(pickle.dumps({"p1": np.full(2, value, dtype=np.float32)}))

    pair_dir = root / "pairsonly"
    pair_dir.mkdir()
    dummy_dir = Path(__file__).parent / "dummy"
    (pair_dir / "pairsonly_signatures.json").write_bytes((dummy_dir / "signatures.json").read_bytes())
    papers = json.loads((dummy_dir / "papers.json").read_text(encoding="utf-8"))
    _write_json(pair_dir / "pairsonly_papers.json", papers)
    rng = np.random.default_rng(0)
    vectors = {paper_id: rng.normal(size=4).astype(np.float32) for paper_id in papers}
    (pair_dir / "pairsonly_specter2.pkl").write_bytes(pickle.dumps(vectors))
    before = _file_bytes(root)
    yield root
    assert _file_bytes(root) == before


@pytest.fixture
def signature_sources(tmp_path: Path, source_templates: Path) -> RuntimeDatasetSources:
    source_dir = tmp_path / "source" / "dummy"
    copy_template(source_templates / "dummy", source_dir)
    return convert_to_arrow.benchmark_dataset_sources(source_dir.parent, "dummy")


@pytest.mark.parametrize("operation", ["validate", "upsert"], ids=["validate", "upsert"])
def test_generic_root_updates_reject_published_roots(tmp_path: Path, operation: str) -> None:
    dataset_dir = tmp_path / "qian"
    dataset_dir.mkdir()
    _write_json(dataset_dir / "manifest.json", {"dataset": "qian"})
    convert_to_arrow.write_root_manifest(
        tmp_path, dataset_manifests={"qian": "qian/manifest.json"}, release_version="1.3"
    )
    root_manifest = tmp_path / "manifest.json"
    original = root_manifest.read_bytes()

    with pytest.raises(ValueError, match="^Generic Arrow conversion cannot modify a published root:"):
        if operation == "validate":
            convert_to_arrow._validate_existing_root_manifest(root_manifest)
        else:
            convert_to_arrow._upsert_root_manifest(tmp_path, dataset_name="qian", dataset_dir=dataset_dir)

    assert root_manifest.read_bytes() == original


def test_validate_manifest_require_embeddings_reports_missing_specter_rows(tmp_path: Path) -> None:
    tables = _minimal_tables(row_count=2)
    tables["paper_authors"] = tables["paper_authors"].set_column(2, "author_name", pa.array(["", "   "]))
    vector = pa.FixedSizeListArray.from_arrays(pa.array([0.1, 0.2], type=pa.float32()), 2)
    tables["specter"] = pa.table({"paper_id": ["p1"], "embedding": vector})
    paths = _write_tables(tmp_path, tables)

    def validate(*, require_complete_embeddings: bool = False) -> dict[str, Any]:
        return convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=True,
            require_name_counts_index=False,
            require_complete_embeddings=require_complete_embeddings,
        )

    with pytest.raises(
        FileNotFoundError, match="^manifest is missing required raw-planner batch index: signatures_batch_index$"
    ):
        validate()
    paths, _ = write_raw_arrow_batch_lookup_indexes(paths, tmp_path)
    metrics = validate()
    assert metrics["paper_author_count"] == 2
    assert metrics["specter_count"] == 1
    assert metrics["missing_specter_paper_count"] == 1
    assert metrics["missing_specter_paper_examples"] == ["p2"]

    paths["name_counts_index"], _ = write_name_counts_index(tmp_path / "name_counts_index", tiny_name_counts_tuple())
    write_test_arrow_artifact_manifest(tmp_path, paths)
    metrics = convert_to_arrow.validate_arrow_dataset_dir(
        tmp_path, require_embeddings=True, require_name_counts_index=True
    )
    assert metrics["signature_count"] == 2
    assert metrics["name_counts_index_present"] is True

    missing = r"require_complete_embeddings=True but specter Arrow is missing embeddings"
    with pytest.raises(ValueError, match=rf"^{missing} for referenced paper ids: \['p2'\]$"):
        validate(require_complete_embeddings=True)


@pytest.fixture(scope="module")
def manifest_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("manifest_tables")
    _write_tables(root, _minimal_tables())
    before = _file_bytes(root)
    yield root
    assert _file_bytes(root) == before


@pytest.mark.parametrize(
    ("table_name", "column_name", "message"),
    [
        ("papers", "language_reliability", r"^Arrow papers column 'language_reliability' expected float64, got float$"),
        ("signatures", "author_position", r"^signatures\.author_position contains null value$"),
        ("paper_authors", "author_name", r"^paper_authors\.author_name contains null value at row 0$"),
        (None, None, r"files\.first target.*first\.bin"),
    ],
    ids=["optional-column-type", "null-author-position", "null-author-name", "incomplete-name-counts-index"],
)
def test_validate_arrow_dataset_manifest_rejects_invalid_artifacts(
    tmp_path: Path,
    manifest_template: Path,
    table_name: str | None,
    column_name: str | None,
    message: str,
) -> None:
    copy_template(manifest_template, tmp_path)
    paths = {path.stem: str(path) for path in tmp_path.glob("*.arrow")}
    if table_name is None:
        paths["name_counts_index"], _ = write_name_counts_index(tmp_path, tiny_name_counts_tuple())
        (Path(paths["name_counts_index"]) / "first.bin").unlink()
    else:
        assert column_name is not None
        path = Path(paths[table_name])
        table = pa.ipc.open_file(str(path)).read_all()
        index = table.schema.get_field_index(column_name)
        if index == -1:
            table = table.append_column(column_name, pa.array([0.75], type=pa.float32()))
        else:
            table = table.set_column(index, column_name, pa.nulls(1, type=table.schema.field(index).type))
        write_arrow_ipc_table(table, path)

    with pytest.raises(ValueError, match=message):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=False,
            require_name_counts_index=table_name is None,
        )


def test_write_specter_arrow_skips_zero_size_vectors(tmp_path: Path) -> None:
    source_path = tmp_path / "specter.pkl"
    output_path = tmp_path / "specter.arrow"
    vectors = {"p1": [0.1, 0.2], "p2": [], "p3": [0.3, 0.4]}
    source_path.write_bytes(pickle.dumps({key: np.array(value, dtype=np.float32) for key, value in vectors.items()}))

    report = convert_to_arrow._write_specter_arrow(
        source_path=source_path, output_path=output_path, needed_paper_ids={"p1", "p2"}, overwrite=True
    )
    assert report["row_count"] == 1
    assert report["dropped_empty_embedding_count"] == 1


def test_runtime_conversion_binds_explicit_name_counts_index_directory(
    tmp_path: Path,
    signature_sources: RuntimeDatasetSources,
) -> None:
    # The writer returns the index directory. The parent lacks the index manifest.
    index_dir, _ = write_name_counts_index(tmp_path / "counts", tiny_name_counts_tuple())
    index = Path(index_dir)
    output_dir = tmp_path / "out" / "dummy"

    with pytest.raises(MissingArrowArtifactError, match=r"runtime dataset conversion.*name_counts_index"):
        _convert(tmp_path, signature_sources, name_counts_index_root=index.parent, skip_name_counts_index=False)
    assert not output_dir.exists()

    manifest = _convert(tmp_path, signature_sources, name_counts_index_root=index, skip_name_counts_index=False)

    assert (output_dir / manifest["paths"]["name_counts_index"]).resolve() == index.resolve()
    assert Path(manifest["paths"]["specter"]).name == "specter2.arrow"
    assert (output_dir / "specter2.arrow").is_file()
    assert not (output_dir / "specter.arrow").exists()


_PAIR_ROWS = {"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "6", "NO")]}
_PAIR_HEADER = "signature_id_1,signature_id_2,label"


def _write_pairs(
    dataset_dir: Path, pair_rows: dict[str, list[tuple[str, str, str]]], *, test_header: str = _PAIR_HEADER
) -> None:
    for split, rows in pair_rows.items():
        header = test_header if split == "test_pairs" else _PAIR_HEADER
        lines = [header, *(",".join(row) for row in rows)]
        (dataset_dir / f"{split}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def pair_source(tmp_path: Path, source_templates: Path) -> Path:
    dataset_dir = tmp_path / "source" / "pairsonly"
    copy_template(source_templates / "pairsonly", dataset_dir)
    return dataset_dir


def _pair_sources(root: Path) -> RuntimeDatasetSources:
    return convert_to_arrow.benchmark_dataset_sources(root / "source", "pairsonly")


@pytest.fixture(scope="module")
def converted_pairs_template(tmp_path_factory: pytest.TempPathFactory, source_templates: Path) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("converted_pairs")
    dataset_dir = root / "source" / "pairsonly"
    copy_template(source_templates / "pairsonly", dataset_dir)
    _write_pairs(dataset_dir, {**_PAIR_ROWS, "val_pairs": [("2", "3", "NO")]})
    _convert(root, _pair_sources(root))
    before = _file_bytes(root)
    yield root
    assert _file_bytes(root) == before


@pytest.fixture
def converted_pairs(tmp_path: Path, converted_pairs_template: Path) -> Path:
    copy_template(converted_pairs_template, tmp_path)
    return tmp_path / "out" / "pairsonly"


def test_benchmark_conversion_publishes_usable_fixed_pair_labels(tmp_path: Path, pair_source: Path) -> None:
    train = [("0", "1", "1.0"), ("3", "4", "0.0"), ("0", "3", "0.0")]
    # Keep consistent duplicates in the explicit test split.
    test = [("5", "6", "YES"), ("1", "7", "NO"), ("6", "5", "YES")]
    _write_pairs(pair_source, {"train_pairs": train, "test_pairs": test}, test_header="pair1,pair2,label")
    write_name_counts_index(tmp_path / "out", tiny_name_counts_tuple())

    manifest = _convert(tmp_path, _pair_sources(tmp_path), skip_name_counts_index=False)

    output_dir = tmp_path / "out" / "pairsonly"
    assert {"train_pairs", "test_pairs"} <= set(manifest["paths"])
    assert "val_pairs" not in manifest["paths"] and "clusters" not in manifest["paths"]
    train_path = output_dir / manifest["paths"]["train_pairs"]
    assert train_path.read_text() == (pair_source / "train_pairs.csv").read_text()
    test_path = output_dir / manifest["paths"]["test_pairs"]
    assert test_path.read_text().splitlines() == [_PAIR_HEADER, *(",".join(row) for row in test)]

    with ArrowDataset.open(output_dir, require_specter=True, require_name_counts_index=True) as arrow_dataset:
        dataset = build_training_anddata_from_arrow(
            arrow_dataset,
            "pairsonly",
            train_pairs=str(train_path),
            test_pairs=str(test_path),
        )
        train_pairs, val_pairs, test_pairs = dataset.fixed_pairs()

    assert sorted(int(label) for _, _, label in [*train_pairs, *val_pairs]) == [0, 0, 1]
    assert sorted((str(a), str(b), int(label)) for a, b, label in test_pairs) == [
        ("1", "7", 0),
        ("5", "6", 1),
        ("6", "5", 1),
    ]


@pytest.mark.parametrize(
    ("pair_rows", "message"),
    [
        (
            {"train_pairs": [("0", "1", "YES")]},
            r"fixed-pair labels require train_pairs\.csv and test_pairs\.csv; found \['train_pairs'\]$",
        ),
        (
            {**_PAIR_ROWS, "test_pairs": [("5", "missing", "NO")]},
            r"test_pairs\.csv references signatures absent from dataset 'pairsonly': \['missing'\]$",
        ),
        (
            {**_PAIR_ROWS, "test_pairs": [("1", "0", "YES")]},
            r"fixed-pair splits 'test_pairs' and 'train_pairs' share 1 unordered pairs, for example \[\('0', '1'\)\]$",
        ),
        (
            {**_PAIR_ROWS, "train_pairs": [("0", "1", "maybe")]},
            r"^Unknown fixed-pair labels in train_pairs split: \['maybe'\]$",
        ),
        (
            {**_PAIR_ROWS, "train_pairs": [("0", "1", "YES"), ("1", "0", "NO")]},
            r"train_pairs\.csv contains conflicting labels for unordered pair: \('0', '1'\)$",
        ),
        ({**_PAIR_ROWS, "train_pairs": [("0", "0", "YES")]}, r"train_pairs\.csv contains self-pair: '0'$"),
    ],
    ids=[
        "missing-test-split",
        "unknown-signature",
        "cross-split-overlap",
        "invalid-label",
        "conflicting-reverse",
        "positive-self",
    ],
)
def test_benchmark_conversion_rejects_invalid_fixed_pair_labels(
    tmp_path: Path,
    pair_source: Path,
    pair_rows: dict[str, list[tuple[str, str, str]]],
    message: str,
) -> None:
    _write_pairs(pair_source, pair_rows)

    with pytest.raises(ValueError, match=message):
        _convert(tmp_path, _pair_sources(tmp_path))

    assert not (tmp_path / "out" / "pairsonly").exists()


def test_fixed_pair_validation_preserves_string_ids(tmp_path: Path, pair_source: Path) -> None:
    _write_pairs(pair_source, {"train_pairs": [("001", "NA", "YES")], "test_pairs": [("NA", "002", "NO")]})
    rows = convert_to_arrow._validated_fixed_pair_labels(_pair_sources(tmp_path), {"001", "002", "NA"})
    assert rows["train_pairs"] == [("001", "NA", "YES")]


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        (ValueError, r"^Publication scan failed for 'pairsonly': operator-notes\.json \(.*\)$"),
        (OSError, r"^simulated root manifest failure$"),
    ],
    ids=["retained-plaintext", "root-manifest-write"],
)
def test_overwrite_preserves_previous_output_on_failure(
    tmp_path: Path,
    converted_pairs: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    message: str,
) -> None:
    root_manifest = converted_pairs.parent / "manifest.json"
    root_before = root_manifest.read_bytes()

    if error_type is ValueError:
        # The retained note passes through staging and must fail the publication scan.
        _write_json(converted_pairs / "operator-notes.json", {"contact": "someone@example.org"})
    else:

        def fail(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("simulated root manifest failure")

        monkeypatch.setattr(convert_to_arrow, "_write_root_manifest_entry", fail)
    before = _file_bytes(converted_pairs)

    with pytest.raises(error_type, match=message) as caught:
        _convert(tmp_path, _pair_sources(tmp_path), overwrite=True)

    assert "someone" not in str(caught.value)
    assert _file_bytes(converted_pairs) == before
    assert root_manifest.read_bytes() == root_before
    assert not list(converted_pairs.parent.glob(".pairsonly.*"))


def test_swap_restores_the_old_output_when_the_rename_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output_dir = tmp_path / "final"
    output_dir.mkdir()
    (output_dir / "old.txt").write_text("old")
    staging = tmp_path / ".final.staging-x"
    staging.mkdir()
    (staging / "new.txt").write_text("new")
    original_replace = Path.replace

    def fail_for_staging(self: Path, target: Any) -> Path:
        if self == staging:
            raise OSError("simulated rename failure")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_for_staging)
    with pytest.raises(OSError, match="^simulated rename failure$"):
        convert_to_arrow._swap_into_place(staging, output_dir)

    assert (output_dir / "old.txt").read_text() == "old"
    assert (staging / "new.txt").read_text() == "new"
    assert not list(tmp_path.glob(".final.previous-*"))


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("arrow", "Source files changed during conversion: ['clusters']; rerun from stable inputs"),
        ("provenance", "Source files changed while writing conversion provenance; rerun from stable inputs"),
    ],
    ids=["during-conversion", "while-writing-provenance"],
)
def test_runtime_conversion_rejects_changed_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    signature_sources: RuntimeDatasetSources,
    stage: str,
    message: str,
) -> None:
    if stage == "arrow":
        path = signature_sources.source_dir / "clusters.json"
        _write_json(path, {"c": {"signature_ids": ["s1"]}})
        signature_sources = replace(signature_sources, clusters_path=path)
        module, function = arrow_conversion_helpers, "write_raw_planner_arrow_from_anddata"
    else:
        path = signature_sources.papers_path
        module, function = convert_to_arrow, "write_conversion_provenance"
    original = getattr(module, function)

    def append_whitespace() -> None:
        # Change the file digest while keeping the JSON valid.
        with path.open("ab") as stream:
            stream.write(b"\n")

    def write_and_change_source(*args: Any, **kwargs: Any) -> Any:
        if stage == "provenance":
            append_whitespace()
        result = original(*args, **kwargs)
        if stage == "arrow":
            append_whitespace()
        return result

    monkeypatch.setattr(module, function, write_and_change_source)
    with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
        _convert(tmp_path, signature_sources)

    assert not (tmp_path / "out" / "manifest.json").exists()
    assert not (tmp_path / "out" / "dummy" / "conversion_provenance.json").exists()


@pytest.fixture
def raw_text_sources(signature_sources: RuntimeDatasetSources) -> RuntimeDatasetSources:
    """Add raw punctuation, an empty journal, and emails in both text and a field."""
    signatures = json.loads(signature_sources.signatures_path.read_text(encoding="utf-8"))
    signatures["s1"]["author_info"].update(
        affiliations=["Analytical Engine Lab, ada@ engine.ac.uk", None, ""],
        email="Ada@Engine.ac.uk",
    )
    _write_json(signature_sources.signatures_path, signatures)
    papers = json.loads(signature_sources.papers_path.read_text(encoding="utf-8"))
    papers["p1"].update(
        title="Notes on the Analytical Engine: Part I!",
        journal_name="",
        venue="R. Soc.",
        authors=[{"position": 0, "author_name": "Ada  Lovelace (ada [at] engine [dot] uk)"}],
    )
    _write_json(signature_sources.papers_path, papers)
    return signature_sources


def test_runtime_conversion_publishes_raw_text_with_emails_obfuscated(
    tmp_path: Path,
    raw_text_sources: RuntimeDatasetSources,
) -> None:
    report = _convert(tmp_path, raw_text_sources)
    out = tmp_path / "out" / "dummy"
    signatures = pa.ipc.open_file(str(out / "signatures.arrow")).read_all().to_pylist()[0]
    papers = pa.ipc.open_file(str(out / "papers.arrow")).read_all().to_pylist()[0]
    authors = pa.ipc.open_file(str(out / "paper_authors.arrow")).read_all().to_pylist()[0]
    assert signatures["author_affiliations"] == [f"Analytical Engine Lab, {email_redaction.EMAIL_REDACTED_TOKEN}", ""]
    assert signatures["author_email"] == email_redaction.hash_feature_email("Ada@Engine.ac.uk")
    assert papers["title"] == "Notes on the Analytical Engine: Part I!"
    assert papers["journal_name"] == "" and papers["venue"] == "R. Soc."
    detected = detect_language("Notes on the Analytical Engine: Part I!")
    assert papers["predicted_language"] == detected.predicted_language == "en"
    assert papers["language_reliability"] == detected.language_reliability
    assert authors["author_name"] == f"Ada  Lovelace ({email_redaction.EMAIL_REDACTED_TOKEN})"
    assert report["email_redaction"]["signature_arrow_values"] == 2
    assert not list((tmp_path / "out").glob(".*staging*"))


def test_runtime_conversion_leaves_nothing_when_the_scan_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_text_sources: RuntimeDatasetSources,
) -> None:
    finding = [{"path": "papers.arrow", "location": "column:title", "match_sha256": "0"}]
    monkeypatch.setattr(email_redaction, "scan_tree_for_plaintext_emails", lambda *_a, **_k: finding)
    with pytest.raises(ValueError, match=r"^Publication scan failed for 'dummy': papers\.arrow \(column:title\)$"):
        _convert(tmp_path, raw_text_sources)
    assert not (tmp_path / "out" / "dummy").exists()
    assert not list((tmp_path / "out").glob(".*staging*"))


def test_overwrite_keeps_operator_files_and_drops_stale_artifacts(tmp_path: Path, converted_pairs: Path) -> None:
    notes = converted_pairs / "operator-notes.txt"
    hidden_notes = converted_pairs / ".operator-notes.txt"
    for path in (notes, hidden_notes):
        path.write_text("keep", encoding="utf-8")
    sidecar = pa.table({"paper_id": ["p1"], "note": ["checked by hand"]})
    sidecar_path = converted_pairs / "papers.audit.arrow"
    write_arrow_ipc_table(sidecar, sidecar_path)
    leftover = converted_pairs / ".pairsonly.previous-abc"
    leftover.mkdir()
    (leftover / "signatures.arrow").write_bytes(b"stale")
    (tmp_path / "source" / "pairsonly" / "val_pairs.csv").unlink()

    report = _convert(tmp_path, _pair_sources(tmp_path), overwrite=True)

    assert "val_pairs" not in report["paths"]
    assert not (converted_pairs / "val_pairs.csv").exists()
    assert notes.read_text(encoding="utf-8") == hidden_notes.read_text(encoding="utf-8") == "keep"
    assert pa.ipc.open_file(str(sidecar_path)).read_all() == sidecar
    assert not leftover.exists()
    assert not list(converted_pairs.parent.glob(".pairsonly.*"))


def test_publication_rechecks_the_output_under_the_root_lock(
    tmp_path: Path,
    pair_source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_pairs(pair_source, _PAIR_ROWS)
    output_dir = tmp_path / "out" / "pairsonly"
    real_lock = convert_to_arrow._root_manifest_lock

    @contextmanager
    def lock_after_another_conversion(output_root: Path) -> Iterator[None]:
        # Another conversion publishes while this one waits for the lock.
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "other.txt").write_text("other", encoding="utf-8")
        with real_lock(output_root):
            yield

    monkeypatch.setattr(convert_to_arrow, "_root_manifest_lock", lock_after_another_conversion)
    with pytest.raises(FileExistsError, match="^output directory was filled by another conversion:"):
        _convert(tmp_path, _pair_sources(tmp_path))

    assert [path.name for path in output_dir.iterdir()] == ["other.txt"]
    assert not list(output_dir.parent.glob(".pairsonly.*"))


def test_raw_conversion_keeps_empty_name_strings(tmp_path: Path, raw_text_sources: RuntimeDatasetSources) -> None:
    signatures = json.loads(raw_text_sources.signatures_path.read_text(encoding="utf-8"))
    signatures["s1"]["author_info"].update(middle="", suffix="")
    _write_json(raw_text_sources.signatures_path, signatures)
    _convert(tmp_path, raw_text_sources)

    row = pa.ipc.open_file(str(tmp_path / "out" / "dummy" / "signatures.arrow")).read_all().to_pylist()[0]
    assert (row["author_middle"], row["author_suffix"]) == ("", "")
