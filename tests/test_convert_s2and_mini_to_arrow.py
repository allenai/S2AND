from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

import scripts.intake.convert_to_arrow as convert_to_arrow
from s2and.arrow_inputs import MissingArrowArtifactError
from s2and.incremental_linking.feature_block import (
    write_arrow_ipc_table,
    write_raw_arrow_batch_lookup_indexes,
)
from s2and.incremental_linking.feature_block_arrow import write_name_counts_index
from s2and.text import detect_language
from scripts.intake.convert_to_arrow import RuntimeDatasetSources
from tests.helpers import tiny_name_counts_tuple, write_test_arrow_artifact_manifest

# These publish datasets, which needs the release email key.
pytestmark = [pytest.mark.tooling, pytest.mark.usefixtures("email_hmac_key")]


def _fake_sources(tmp_path: Path, dataset: str) -> RuntimeDatasetSources:
    source_dir = tmp_path / "source" / dataset
    return RuntimeDatasetSources(
        dataset=dataset,
        source_dir=source_dir,
        signatures_path=source_dir / f"{dataset}_signatures.json",
        papers_path=source_dir / f"{dataset}_papers.json",
    )


def _converted_report_shape() -> dict[str, Any]:
    """Return the key shape of a real conversion report, which carries no dataset name."""
    return {
        "kind": "s2and_arrow_dataset",
        "format_version": 1,
        "paths": {},
        "files": {},
        "signature_count": 1,
        "paper_count": 1,
        "timings_seconds": {},
        "validation": None,
    }


def _printed_dataset_summary(output: str) -> list[str]:
    """Parse the final multi-line ``{"datasets": [...]}`` summary a converter command prints."""
    return json.loads(output[output.rindex('{\n  "datasets"') :])["datasets"]


def _minimal_tables(row_count: int = 1) -> dict[str, pa.Table]:
    paper_ids = [f"p{i + 1}" for i in range(row_count)]
    return {
        "signatures": pa.table(
            {
                "signature_id": pa.array([f"s{i + 1}" for i in range(row_count)], type=pa.string()),
                "paper_id": pa.array(paper_ids, type=pa.string()),
                "author_first": pa.array(["Ada"] * row_count, type=pa.string()),
                "author_middle": pa.array([""] * row_count, type=pa.string()),
                "author_last": pa.array(["Lovelace"] * row_count, type=pa.string()),
                "author_suffix": pa.array([""] * row_count, type=pa.string()),
                "author_affiliations": pa.array([["Analytical Engine"]] * row_count, type=pa.list_(pa.string())),
                "author_orcid": pa.array([""] * row_count, type=pa.string()),
                "author_position": pa.array(list(range(row_count)), type=pa.int64()),
            }
        ),
        "papers": pa.table(
            {
                "paper_id": pa.array(paper_ids, type=pa.string()),
                "title": pa.array(["Notes"] * row_count, type=pa.string()),
                "venue": pa.array(["Proceedings"] * row_count, type=pa.string()),
                "journal_name": pa.array(["Journal"] * row_count, type=pa.string()),
            }
        ),
        "paper_authors": pa.table(
            {
                "paper_id": pa.array(paper_ids, type=pa.string()),
                "position": pa.array(list(range(row_count)), type=pa.int64()),
                "author_name": pa.array(["Ada Lovelace"] * row_count, type=pa.string()),
            }
        ),
    }


def _write_tables(tmp_path: Path, tables: dict[str, pa.Table]) -> dict[str, str]:
    paths = {name: str(tmp_path / f"{name}.arrow") for name in tables}
    for name, table in tables.items():
        write_arrow_ipc_table(table, Path(paths[name]))
    return paths


def test_join_canonical_benchmark_names_replaces_only_name_fields() -> None:
    signatures = {
        "s2": {
            "signature_id": "s2",
            "paper_id": "p2",
            "author_info": {"first": "Jean Marie", "middle": None, "last": "Müller", "block": "keep"},
        },
        "s1": {
            "signature_id": "s1",
            "paper_id": "p1",
            "author_info": {"first": "Ada", "middle": None, "last": "Lovelace", "block": "keep"},
        },
    }
    original = json.loads(json.dumps(signatures))

    joined, report = convert_to_arrow.join_canonical_benchmark_names(
        signatures,
        [
            {"signature_id": "s1", "first": "ada", "middle": "", "last": "lovelace"},
            {"signature_id": "s2", "first": "jean-marie", "middle": "", "last": "muller"},
        ],
    )

    assert signatures == original
    assert set(joined) == {"s1", "s2"}
    assert joined["s2"]["author_info"] == {
        "first": "jean-marie",
        "middle": "",
        "last": "muller",
        "block": "keep",
    }
    assert joined["s2"]["paper_id"] == "p2"
    assert report == {
        "rows": 2,
        "changed_signatures": 2,
        "field_changes": {"first": 2, "middle": 2, "last": 2},
    }


def test_join_canonical_benchmark_names_rejects_duplicate_missing_or_extra_ids() -> None:
    signatures = {
        "s1": {
            "signature_id": "s1",
            "paper_id": "p1",
            "author_info": {"first": "Ada", "middle": None, "last": "Lovelace"},
        }
    }
    cases = (
        ("duplicate", ["s1", "s1"], "duplicate signature_id"),
        ("missing", [], "missing=['s1']"),
        ("extra", ["s1", "s2"], "extra=['s2']"),
    )
    for case_id, canonical_ids, message in cases:
        canonical_rows = [
            {"signature_id": signature_id, "first": "ada", "middle": "", "last": "lovelace"}
            for signature_id in canonical_ids
        ]

        try:
            convert_to_arrow.join_canonical_benchmark_names(signatures, canonical_rows)
        except ValueError as error:
            assert message in str(error), f"{case_id}: {error}"
        else:
            raise AssertionError(f"{case_id}: invalid canonical IDs were accepted")


def test_arrow_manifest_files_exclude_request_local_sidecars(tmp_path: Path) -> None:
    signatures_path = tmp_path / "signatures.arrow"
    signatures_path.write_bytes(b"signatures")
    sidecar_paths = {
        "query_signatures": tmp_path / "query-signatures.arrow",
        "cluster_seeds": tmp_path / "cluster-seeds.arrow",
        "cluster_seed_disallows": tmp_path / "cluster-seed-disallows.arrow",
        "altered_cluster_signatures": tmp_path / "altered-cluster-signatures.arrow",
    }
    for key, path in sidecar_paths.items():
        path.write_bytes(key.encode("utf-8"))
    paths = {
        "signatures": str(signatures_path),
        **{key: str(path) for key, path in sidecar_paths.items()},
    }

    first = convert_to_arrow.build_arrow_artifact_manifest(paths, tmp_path)["files"]
    for path in sidecar_paths.values():
        path.write_bytes(b"request-local replacement")
    second = convert_to_arrow.build_arrow_artifact_manifest(paths, tmp_path)["files"]

    assert set(first) == {"signatures"}
    assert second == first


def test_run_full_discovers_datasets_only_when_explicit(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_convert_runtime_dataset_to_arrow(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _converted_report_shape()

    monkeypatch.setattr(convert_to_arrow, "discover_benchmark_datasets", lambda _source_root: ["first", "second"])
    monkeypatch.setattr(
        convert_to_arrow, "benchmark_dataset_sources", lambda _source_root, dataset: _fake_sources(tmp_path, dataset)
    )
    monkeypatch.setattr(convert_to_arrow, "convert_runtime_dataset_to_arrow", fake_convert_runtime_dataset_to_arrow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_to_arrow.py",
            "benchmark",
            "--source-root",
            str(tmp_path / "source"),
            "--output-root",
            str(tmp_path / "out"),
            "--run-full",
            "--skip-validation",
        ],
    )

    convert_to_arrow.main()

    assert [call["sources"].dataset for call in calls] == ["first", "second"]
    assert [call["selected_embedding"] for call in calls] == ["specter2", "specter2"]
    assert _printed_dataset_summary(capsys.readouterr().out) == ["first", "second"]

    calls.clear()

    def fake_linker_sources(_raw_root: Path, _embeddings_root: Path, dataset: str) -> RuntimeDatasetSources:
        return RuntimeDatasetSources(
            dataset=dataset,
            source_dir=tmp_path / "raw" / dataset,
            signatures_path=tmp_path / "raw" / dataset / "signatures.json",
            papers_path=tmp_path / "raw" / dataset / "papers.json",
            specter2_path=tmp_path / "embeddings" / dataset / "specter2.pkl",
        )

    monkeypatch.setattr(
        convert_to_arrow, "discover_linker_replay_datasets", lambda _raw_root, _embeddings_root: ["pubmed"]
    )
    monkeypatch.setattr(convert_to_arrow, "linker_replay_dataset_sources", fake_linker_sources)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_to_arrow.py",
            "linker-replay",
            "--raw-root",
            str(tmp_path / "raw"),
            "--embeddings-root",
            str(tmp_path / "embeddings"),
            "--output-root",
            str(tmp_path / "linker_replay_20260513"),
            "--run-full",
            "--skip-validation",
        ],
    )

    convert_to_arrow.main()

    assert [call["sources"].dataset for call in calls] == ["pubmed"]
    assert calls[0]["selected_embedding"] == "specter2"
    assert _printed_dataset_summary(capsys.readouterr().out) == ["pubmed"]


def test_runtime_conversion_requires_selected_specter2_before_writing(tmp_path: Path) -> None:
    output_dir = tmp_path / "out" / "dummy"

    with pytest.raises(FileNotFoundError, match="requires SPECTER2"):
        convert_to_arrow.convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=_fake_sources(tmp_path, "dummy"),
            output_dir=output_dir,
            root_manifest_dir=tmp_path / "out",
            name_counts_index_root=None,
            n_jobs=1,
            overwrite=False,
            skip_name_counts_index=True,
        )

    assert not output_dir.exists()


def _write_one_signature_sources(tmp_path: Path) -> RuntimeDatasetSources:
    """Write one signature, one paper, and distinct SPECTER1/SPECTER2 vectors."""
    source_dir = tmp_path / "source" / "dummy"
    source_dir.mkdir(parents=True)
    signatures_path = source_dir / "dummy_signatures.json"
    papers_path = source_dir / "dummy_papers.json"
    specter1_path = source_dir / "dummy_specter.pickle"
    specter2_path = source_dir / "dummy_specter2.pkl"
    signatures_path.write_text(
        json.dumps(
            {
                "s1": {
                    "signature_id": "s1",
                    "paper_id": "p1",
                    "author_info": {
                        "position": 0,
                        "block": "a lovelace",
                        "first": "Ada",
                        "middle": None,
                        "last": "Lovelace",
                        "suffix": None,
                        "affiliations": [],
                        "email": None,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    papers_path.write_text(
        json.dumps(
            {
                "p1": {
                    "paper_id": "p1",
                    "title": "Notes on the Analytical Engine",
                    "abstract": None,
                    "authors": [{"position": 0, "author_name": "Ada Lovelace"}],
                    "venue": None,
                    "journal_name": None,
                    "year": 1843,
                }
            }
        ),
        encoding="utf-8",
    )
    with specter1_path.open("wb") as stream:
        pickle.dump({"p1": np.asarray([1.0, 1.0], dtype=np.float32)}, stream)
    with specter2_path.open("wb") as stream:
        pickle.dump({"p1": np.asarray([2.0, 2.0], dtype=np.float32)}, stream)

    return RuntimeDatasetSources(
        dataset="dummy",
        source_dir=source_dir,
        signatures_path=signatures_path,
        papers_path=papers_path,
        specter_path=specter1_path,
        specter2_path=specter2_path,
    )


def test_generic_root_updates_reject_published_roots(tmp_path: Path) -> None:
    output_root = tmp_path / "release"
    output_root.mkdir()
    dataset_dir = output_root / "qian"
    dataset_dir.mkdir()
    (dataset_dir / "manifest.json").write_text(
        json.dumps({"dataset": "qian"}),
        encoding="utf-8",
    )
    convert_to_arrow.write_root_manifest(
        output_root,
        dataset_manifests={"qian": "qian/manifest.json"},
        release_version="1.3",
    )
    original_manifest = (output_root / "manifest.json").read_bytes()

    for operation in (
        lambda: convert_to_arrow._validate_existing_root_manifest(output_root / "manifest.json"),
        lambda: convert_to_arrow._upsert_root_manifest(
            output_root,
            dataset_name="qian",
            dataset_dir=dataset_dir,
        ),
    ):
        with pytest.raises(ValueError, match="cannot modify a published root"):
            operation()

    assert (output_root / "manifest.json").read_bytes() == original_manifest


def test_linker_replay_main_writes_datasets_under_release_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_linker_sources(_raw_root: Path, _embeddings_root: Path, dataset: str) -> RuntimeDatasetSources:
        return RuntimeDatasetSources(
            dataset=dataset,
            source_dir=tmp_path / "raw" / dataset,
            signatures_path=tmp_path / "raw" / dataset / "signatures.json",
            papers_path=tmp_path / "raw" / dataset / "papers.json",
            specter2_path=tmp_path / "embeddings" / dataset / "specter2.pkl",
        )

    def fake_convert_runtime_dataset_to_arrow(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _converted_report_shape()

    monkeypatch.setattr(convert_to_arrow, "linker_replay_dataset_sources", fake_linker_sources)
    monkeypatch.setattr(convert_to_arrow, "convert_runtime_dataset_to_arrow", fake_convert_runtime_dataset_to_arrow)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_to_arrow.py",
            "linker-replay",
            "--raw-root",
            str(tmp_path / "raw"),
            "--embeddings-root",
            str(tmp_path / "embeddings"),
            "--output-root",
            str(tmp_path / "linker_replay_20260513"),
            "--datasets",
            "pubmed",
            "--skip-validation",
        ],
    )

    convert_to_arrow.main()

    assert calls[0]["output_dir"] == tmp_path / "linker_replay_20260513" / "datasets" / "pubmed"
    assert calls[0]["root_manifest_dir"] == tmp_path / "linker_replay_20260513"
    assert calls[0]["selected_embedding"] == "specter2"


def test_validate_manifest_require_embeddings_reports_missing_specter_rows(tmp_path: Path) -> None:
    tables = _minimal_tables(row_count=2)
    tables["paper_authors"] = tables["paper_authors"].set_column(2, "author_name", pa.array(["", "   "]))
    tables["specter"] = pa.table(
        {
            "paper_id": pa.array(["p1"], type=pa.string()),
            "embedding": pa.FixedSizeListArray.from_arrays(pa.array([0.1, 0.2], type=pa.float32()), 2),
        }
    )
    unindexed = _write_tables(tmp_path, tables)
    with pytest.raises(FileNotFoundError, match="signatures_batch_index"):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": unindexed},
            require_embeddings=True,
            require_name_counts_index=False,
        )
    paths, _metrics = write_raw_arrow_batch_lookup_indexes(unindexed, tmp_path)

    metrics = convert_to_arrow.validate_arrow_dataset_manifest(
        {"paths": paths},
        require_embeddings=True,
        require_name_counts_index=False,
    )
    assert metrics["paper_author_count"] == 2
    assert metrics["specter_count"] == 1
    assert metrics["missing_specter_paper_count"] == 1
    assert metrics["missing_specter_paper_examples"] == ["p2"]

    paths["name_counts_index"], _metrics = write_name_counts_index(
        tmp_path / "name_counts_index",
        tiny_name_counts_tuple(),
    )
    write_test_arrow_artifact_manifest(tmp_path, paths)

    metrics = convert_to_arrow.validate_arrow_dataset_dir(
        tmp_path, require_embeddings=True, require_name_counts_index=True
    )
    assert metrics["signature_count"] == 2
    assert metrics["name_counts_index_present"] is True

    with pytest.raises(ValueError, match="require_complete_embeddings=True.*p2"):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=True,
            require_name_counts_index=False,
            require_complete_embeddings=True,
        )


def test_validate_arrow_dataset_manifest_rejects_malformed_optional_column(tmp_path: Path) -> None:
    tables = _minimal_tables()
    tables["papers"] = tables["papers"].append_column("language_reliability", pa.array([0.75], type=pa.float32()))
    paths = _write_tables(tmp_path, tables)

    with pytest.raises(ValueError, match="language_reliability.*expected float64"):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=False,
            require_name_counts_index=False,
        )


@pytest.mark.parametrize(
    ("table_name", "column_name"),
    [("signatures", "author_position"), ("paper_authors", "author_name")],
)
def test_validate_arrow_dataset_manifest_rejects_null_required_values(
    tmp_path: Path, table_name: str, column_name: str
) -> None:
    tables = _minimal_tables()
    table = tables[table_name]
    tables[table_name] = table.set_column(
        table.schema.get_field_index(column_name),
        column_name,
        pa.array([None], type=table.schema.field(column_name).type),
    )
    paths = _write_tables(tmp_path, tables)

    with pytest.raises(ValueError, match=rf"{table_name}\.{column_name} contains null value"):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=False,
            require_name_counts_index=False,
        )


def test_write_specter_arrow_skips_zero_size_vectors(tmp_path: Path) -> None:
    source_path = tmp_path / "specter.pkl"
    output_path = tmp_path / "specter.arrow"
    with source_path.open("wb") as outfile:
        pickle.dump(
            {
                "p1": np.array([0.1, 0.2], dtype=np.float32),
                "p2": np.array([], dtype=np.float32),
                "p3": np.array([0.3, 0.4], dtype=np.float32),
            },
            outfile,
        )

    report = convert_to_arrow._write_specter_arrow(
        source_path=source_path,
        output_path=output_path,
        needed_paper_ids={"p1", "p2"},
        overwrite=True,
    )

    assert report["row_count"] == 1
    assert report["dropped_empty_embedding_count"] == 1


def test_validate_arrow_dataset_manifest_rejects_incomplete_name_counts_index(tmp_path: Path) -> None:
    paths = _write_tables(tmp_path, _minimal_tables())
    paths["name_counts_index"], _metrics = write_name_counts_index(tmp_path, tiny_name_counts_tuple())
    (Path(paths["name_counts_index"]) / "first.bin").unlink()

    with pytest.raises(ValueError, match=r"files\.first target"):
        convert_to_arrow.validate_arrow_dataset_manifest(
            {"paths": paths},
            require_embeddings=False,
            require_name_counts_index=True,
        )


def test_runtime_conversion_binds_explicit_name_counts_index_directory(tmp_path: Path) -> None:
    # The writer publishes <root>/name_counts_index; the converter must use that directory as given.
    index_dir, _metrics = write_name_counts_index(tmp_path / "counts", tiny_name_counts_tuple())
    output_root = tmp_path / "out"
    output_dir = output_root / "dummy"

    sources = _write_one_signature_sources(tmp_path)

    with pytest.raises(MissingArrowArtifactError, match="name_counts_index"):
        convert_to_arrow.convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=sources,
            output_dir=output_dir,
            root_manifest_dir=tmp_path / "out",
            name_counts_index_root=Path(index_dir).parent,
            n_jobs=1,
            overwrite=False,
            skip_name_counts_index=False,
        )
    assert not output_dir.exists()

    manifest = convert_to_arrow.convert_runtime_dataset_to_arrow(
        redact_emails=True,
        sources=sources,
        output_dir=output_dir,
        root_manifest_dir=output_root,
        name_counts_index_root=Path(index_dir),
        n_jobs=1,
        overwrite=False,
        skip_name_counts_index=False,
    )

    assert (output_dir / manifest["paths"]["name_counts_index"]).resolve() == Path(index_dir).resolve()
    assert Path(manifest["paths"]["specter"]).name == "specter2.arrow"
    assert (output_dir / "specter2.arrow").is_file()
    assert not (output_dir / "specter.arrow").exists()


def _write_pair_only_benchmark(source_root: Path, pair_rows: dict[str, list[tuple[str, str, str]]]) -> None:
    """Write a MEDLINE-shaped benchmark: signatures, papers, SPECTER2, and pair CSVs but no clusters."""
    dummy_dir = Path(__file__).parent / "dummy"
    dataset_dir = source_root / "pairsonly"
    dataset_dir.mkdir(parents=True)
    signatures = json.loads((dummy_dir / "signatures.json").read_text(encoding="utf-8"))
    papers = json.loads((dummy_dir / "papers.json").read_text(encoding="utf-8"))
    (dataset_dir / "pairsonly_signatures.json").write_text(json.dumps(signatures), encoding="utf-8")
    (dataset_dir / "pairsonly_papers.json").write_text(json.dumps(papers), encoding="utf-8")
    rng = np.random.default_rng(0)
    with (dataset_dir / "pairsonly_specter2.pkl").open("wb") as stream:
        pickle.dump({str(paper_id): rng.normal(size=4).astype(np.float32) for paper_id in papers}, stream)
    for split, rows in pair_rows.items():
        lines = ["signature_id_1,signature_id_2,label", *(",".join(row) for row in rows)]
        (dataset_dir / f"{split}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _convert_pair_only_benchmark(
    tmp_path: Path, *, skip_name_counts_index: bool = True, overwrite: bool = False
) -> dict[str, Any]:
    output_root = tmp_path / "out"
    return convert_to_arrow.convert_runtime_dataset_to_arrow(
        redact_emails=True,
        sources=convert_to_arrow.benchmark_dataset_sources(tmp_path / "source", "pairsonly"),
        output_dir=output_root / "pairsonly",
        root_manifest_dir=output_root,
        name_counts_index_root=None,
        n_jobs=1,
        overwrite=overwrite,
        skip_name_counts_index=skip_name_counts_index,
    )


def test_benchmark_conversion_publishes_usable_fixed_pair_labels(tmp_path: Path) -> None:
    train = [("0", "1", "1.0"), ("3", "4", "0.0"), ("0", "3", "0.0")]
    # Keep consistent duplicates in the explicit test split.
    test = [("5", "6", "YES"), ("1", "7", "NO"), ("6", "5", "YES")]
    _write_pair_only_benchmark(tmp_path / "source", {"train_pairs": train, "test_pairs": test})
    source_path = tmp_path / "source" / "pairsonly" / "test_pairs.csv"
    source_path.write_text(source_path.read_text().replace("signature_id_1,signature_id_2", "pair1,pair2"))
    write_name_counts_index(tmp_path / "out", tiny_name_counts_tuple())

    manifest = _convert_pair_only_benchmark(tmp_path, skip_name_counts_index=False)

    output_dir = tmp_path / "out" / "pairsonly"
    assert {"train_pairs", "test_pairs"} <= set(manifest["paths"])
    assert "val_pairs" not in manifest["paths"] and "clusters" not in manifest["paths"]
    train_path = output_dir / manifest["paths"]["train_pairs"]
    assert train_path.read_text() == (tmp_path / "source" / "pairsonly" / "train_pairs.csv").read_text()
    test_path = output_dir / manifest["paths"]["test_pairs"]
    assert test_path.read_text().splitlines() == [
        "signature_id_1,signature_id_2,label",
        *[",".join(row) for row in test],
    ]

    from s2and.arrow_inputs import ArrowDataset
    from s2and.arrow_training import build_training_anddata_from_arrow

    with ArrowDataset.open(output_dir, require_specter=True, require_name_counts_index=True) as arrow_dataset:
        dataset = build_training_anddata_from_arrow(
            arrow_dataset,
            "pairsonly",
            train_pairs=str(output_dir / manifest["paths"]["train_pairs"]),
            test_pairs=str(output_dir / manifest["paths"]["test_pairs"]),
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
        ({"train_pairs": [("0", "1", "YES")]}, "require train_pairs.csv and test_pairs.csv"),
        ({"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "missing", "NO")]}, "absent from dataset"),
        ({"train_pairs": [("0", "1", "YES")], "test_pairs": [("1", "0", "YES")]}, "share 1 unordered pairs"),
        ({"train_pairs": [("0", "1", "maybe")], "test_pairs": [("5", "6", "NO")]}, "Unknown fixed-pair labels"),
        (
            {"train_pairs": [("0", "1", "YES"), ("1", "0", "NO")], "test_pairs": [("5", "6", "NO")]},
            "conflicting labels",
        ),
        ({"train_pairs": [("0", "0", "YES")], "test_pairs": [("5", "6", "NO")]}, "self-pair"),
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
    tmp_path: Path, pair_rows: dict[str, list[tuple[str, str, str]]], message: str
) -> None:
    _write_pair_only_benchmark(tmp_path / "source", pair_rows)

    with pytest.raises(ValueError, match=message):
        _convert_pair_only_benchmark(tmp_path)
    assert not (tmp_path / "out" / "pairsonly").exists()


def test_fixed_pair_validation_preserves_string_ids(tmp_path: Path) -> None:
    _write_pair_only_benchmark(
        tmp_path / "source", {"train_pairs": [("001", "NA", "YES")], "test_pairs": [("NA", "002", "NO")]}
    )
    rows = convert_to_arrow._validated_fixed_pair_labels(
        convert_to_arrow.benchmark_dataset_sources(tmp_path / "source", "pairsonly"), {"001", "002", "NA"}
    )
    assert rows["train_pairs"] == [("001", "NA", "YES")]


def test_benchmark_overwrite_removes_only_stale_pair_artifacts(tmp_path: Path) -> None:
    _write_pair_only_benchmark(
        tmp_path / "source",
        {"train_pairs": [("0", "1", "YES")], "val_pairs": [("2", "3", "NO")], "test_pairs": [("5", "6", "NO")]},
    )
    _convert_pair_only_benchmark(tmp_path)
    output_dir = tmp_path / "out" / "pairsonly"
    unrelated = output_dir / "operator-notes.txt"
    unrelated.write_text("keep")
    (tmp_path / "source" / "pairsonly" / "val_pairs.csv").unlink()

    report = _convert_pair_only_benchmark(tmp_path, overwrite=True)

    assert "val_pairs" not in report["paths"]
    assert not (output_dir / "val_pairs.csv").exists()
    assert unrelated.read_text() == "keep"
    assert not list((tmp_path / "out").glob(".pairsonly.*"))


def test_overwrite_scans_retained_files_and_keeps_the_old_output_on_failure(tmp_path: Path) -> None:
    _write_pair_only_benchmark(
        tmp_path / "source", {"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "6", "NO")]}
    )
    _convert_pair_only_benchmark(tmp_path)
    output_dir = tmp_path / "out" / "pairsonly"
    before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    # Redaction rewrites only known tables, so a retained note with an address must fail the scan.
    (output_dir / "operator-notes.json").write_text('{"contact": "someone@example.org"}', encoding="utf-8")

    with pytest.raises(ValueError, match="Publication scan failed") as caught:
        _convert_pair_only_benchmark(tmp_path, overwrite=True)

    assert "someone" not in str(caught.value)
    assert {name: (output_dir / name).read_bytes() for name in before} == before
    assert not list((tmp_path / "out").glob(".pairsonly.*"))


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
    with pytest.raises(OSError, match="simulated"):
        convert_to_arrow._swap_into_place(staging, output_dir)

    assert (output_dir / "old.txt").read_text() == "old"
    assert (staging / "new.txt").read_text() == "new"
    assert not list(tmp_path.glob(".final.previous-*"))


def test_runtime_conversion_rejects_sources_changed_during_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.common.arrow_conversion_helpers as helpers

    sources = _write_one_signature_sources(tmp_path)
    clusters_path = sources.source_dir / "clusters.json"
    clusters_path.write_text(json.dumps({"c": {"signature_ids": ["s1"]}}))
    from dataclasses import replace

    sources = replace(sources, clusters_path=clusters_path)
    path = clusters_path
    original_write = helpers.write_raw_planner_arrow_from_anddata

    def write_and_change_source(*args: Any, **kwargs: Any) -> Any:
        result = original_write(*args, **kwargs)
        assert path is not None
        # Whitespace keeps JSON usable; trailing data is valid for pickle.load.
        with path.open("ab") as stream:
            stream.write(b"\n")
        return result

    monkeypatch.setattr(helpers, "write_raw_planner_arrow_from_anddata", write_and_change_source)
    output_root = tmp_path / "out"
    with pytest.raises(ValueError, match="Source files changed during conversion.*clusters"):
        convert_to_arrow.convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=sources,
            output_dir=output_root / "dummy",
            root_manifest_dir=output_root,
            name_counts_index_root=None,
            n_jobs=1,
            overwrite=False,
            skip_name_counts_index=True,
        )
    assert not (output_root / "manifest.json").exists()
    assert not (output_root / "dummy" / "conversion_provenance.json").exists()


def test_runtime_conversion_rejects_sources_changed_while_writing_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _write_one_signature_sources(tmp_path)
    write_provenance = convert_to_arrow.write_conversion_provenance

    def change_source_and_write(*args: Any, **kwargs: Any) -> Path:
        with sources.papers_path.open("a") as stream:
            stream.write("\n")
        return write_provenance(*args, **kwargs)

    monkeypatch.setattr(convert_to_arrow, "write_conversion_provenance", change_source_and_write)
    output_root = tmp_path / "out"
    with pytest.raises(ValueError, match="Source files changed while writing conversion provenance"):
        convert_to_arrow.convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=sources,
            output_dir=output_root / "dummy",
            root_manifest_dir=output_root,
            name_counts_index_root=None,
            n_jobs=1,
            overwrite=False,
            skip_name_counts_index=True,
        )
    assert not (output_root / "manifest.json").exists()
    assert not (output_root / "dummy" / "conversion_provenance.json").exists()


def _raw_text_sources(tmp_path: Path) -> RuntimeDatasetSources:
    """One-signature sources with raw punctuation, an empty journal, and emails in text and field."""
    sources = _write_one_signature_sources(tmp_path)
    signatures = json.loads(sources.signatures_path.read_text(encoding="utf-8"))
    info = signatures["s1"]["author_info"]
    info["affiliations"] = ["Analytical Engine Lab, ada@ engine.ac.uk", None, ""]
    info["email"] = "Ada@Engine.ac.uk"
    sources.signatures_path.write_text(json.dumps(signatures), encoding="utf-8")
    papers = json.loads(sources.papers_path.read_text(encoding="utf-8"))
    papers["p1"].update({"title": "Notes on the Analytical Engine: Part I!", "journal_name": "", "venue": "R. Soc."})
    papers["p1"]["authors"] = [{"position": 0, "author_name": "Ada  Lovelace (ada [at] engine [dot] uk)"}]
    sources.papers_path.write_text(json.dumps(papers), encoding="utf-8")
    return sources


def _convert_raw(tmp_path: Path, sources: RuntimeDatasetSources) -> dict[str, Any]:
    return convert_to_arrow.convert_runtime_dataset_to_arrow(
        redact_emails=True,
        sources=sources,
        output_dir=tmp_path / "out" / "dummy",
        root_manifest_dir=tmp_path / "out",
        name_counts_index_root=None,
        n_jobs=1,
        overwrite=False,
        skip_name_counts_index=True,
    )


def test_runtime_conversion_publishes_raw_text_with_emails_obfuscated(tmp_path: Path) -> None:
    from scripts.common.email_redaction import EMAIL_REDACTED_TOKEN, hash_feature_email

    report = _convert_raw(tmp_path, _raw_text_sources(tmp_path))
    out = tmp_path / "out" / "dummy"
    signatures = pa.ipc.open_file(str(out / "signatures.arrow")).read_all().to_pylist()[0]
    papers = pa.ipc.open_file(str(out / "papers.arrow")).read_all().to_pylist()[0]
    authors = pa.ipc.open_file(str(out / "paper_authors.arrow")).read_all().to_pylist()[0]
    assert signatures["author_affiliations"] == [f"Analytical Engine Lab, {EMAIL_REDACTED_TOKEN}", ""]
    assert signatures["author_email"] == hash_feature_email("Ada@Engine.ac.uk")
    assert papers["title"] == "Notes on the Analytical Engine: Part I!"
    assert papers["journal_name"] == "" and papers["venue"] == "R. Soc."
    detected = detect_language("Notes on the Analytical Engine: Part I!")
    assert papers["predicted_language"] == detected.predicted_language == "en"
    assert papers["language_reliability"] == detected.language_reliability
    assert authors["author_name"] == f"Ada  Lovelace ({EMAIL_REDACTED_TOKEN})"
    assert report["email_redaction"]["signature_arrow_values"] == 2
    assert not list((tmp_path / "out").glob(".*staging*"))


def test_runtime_conversion_leaves_nothing_when_the_scan_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.common.email_redaction as redaction

    finding = [{"path": "papers.arrow", "location": "column:title", "match_sha256": "0"}]
    monkeypatch.setattr(redaction, "scan_tree_for_plaintext_emails", lambda *_a, **_k: finding)
    with pytest.raises(ValueError, match="Publication scan failed"):
        _convert_raw(tmp_path, _raw_text_sources(tmp_path))
    assert not (tmp_path / "out" / "dummy").exists()
    assert not list((tmp_path / "out").glob(".*staging*"))


def test_runtime_conversion_requires_the_email_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.common.email_redaction import EMAIL_HMAC_KEY_ENV, EmailHmacKeyError

    monkeypatch.delenv(EMAIL_HMAC_KEY_ENV)
    with pytest.raises(EmailHmacKeyError):
        _convert_raw(tmp_path, _raw_text_sources(tmp_path))
    assert not (tmp_path / "out" / "dummy").exists()


def test_overwrite_keeps_operator_files_and_drops_leftovers(tmp_path: Path) -> None:
    _write_pair_only_benchmark(
        tmp_path / "source", {"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "6", "NO")]}
    )
    _convert_pair_only_benchmark(tmp_path)
    output_dir = tmp_path / "out" / "pairsonly"
    (output_dir / ".operator-notes.txt").write_text("keep", encoding="utf-8")
    sidecar = pa.table({"paper_id": ["p1"], "note": ["checked by hand"]})
    with pa.OSFile(str(output_dir / "papers.audit.arrow"), "wb") as sink, pa.ipc.new_file(sink, sidecar.schema) as w:
        w.write_table(sidecar)
    leftover = output_dir / ".pairsonly.previous-abc"
    leftover.mkdir()
    (leftover / "signatures.arrow").write_bytes(b"stale")

    _convert_pair_only_benchmark(tmp_path, overwrite=True)

    assert (output_dir / ".operator-notes.txt").read_text(encoding="utf-8") == "keep"
    assert pa.ipc.open_file(str(output_dir / "papers.audit.arrow")).read_all() == sidecar
    assert not leftover.exists()
    assert not list((tmp_path / "out").glob(".pairsonly.*"))


def test_root_manifest_failure_restores_the_previous_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_pair_only_benchmark(
        tmp_path / "source", {"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "6", "NO")]}
    )
    _convert_pair_only_benchmark(tmp_path)
    output_dir = tmp_path / "out" / "pairsonly"
    before = {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()}
    root_before = (tmp_path / "out" / "manifest.json").read_bytes()

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated root manifest failure")

    monkeypatch.setattr(convert_to_arrow, "_write_root_manifest_entry", fail)
    with pytest.raises(OSError, match="simulated"):
        _convert_pair_only_benchmark(tmp_path, overwrite=True)

    assert {path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()} == before
    assert (tmp_path / "out" / "manifest.json").read_bytes() == root_before
    assert not list((tmp_path / "out").glob(".pairsonly.*"))


def test_publication_rechecks_the_output_under_the_root_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib

    _write_pair_only_benchmark(
        tmp_path / "source", {"train_pairs": [("0", "1", "YES")], "test_pairs": [("5", "6", "NO")]}
    )
    output_dir = tmp_path / "out" / "pairsonly"
    real_lock = convert_to_arrow._root_manifest_lock

    @contextlib.contextmanager
    def lock_after_another_conversion(output_root: Path) -> Any:
        # Another conversion publishes while this one waits for the lock.
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "other.txt").write_text("other", encoding="utf-8")
        with real_lock(output_root):
            yield

    monkeypatch.setattr(convert_to_arrow, "_root_manifest_lock", lock_after_another_conversion)
    with pytest.raises(FileExistsError, match="another conversion"):
        _convert_pair_only_benchmark(tmp_path)

    assert [path.name for path in output_dir.iterdir()] == ["other.txt"]
    assert not list((tmp_path / "out").glob(".pairsonly.*"))


def test_raw_conversion_keeps_empty_name_strings(tmp_path: Path) -> None:
    sources = _raw_text_sources(tmp_path)
    signatures = json.loads(sources.signatures_path.read_text(encoding="utf-8"))
    signatures["s1"]["author_info"].update({"middle": "", "suffix": ""})
    sources.signatures_path.write_text(json.dumps(signatures), encoding="utf-8")

    _convert_raw(tmp_path, sources)

    row = pa.ipc.open_file(str(tmp_path / "out" / "dummy" / "signatures.arrow")).read_all().to_pylist()[0]
    assert (row["author_middle"], row["author_suffix"]) == ("", "")
