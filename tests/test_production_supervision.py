from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from s2and.arrow_inputs import build_arrow_artifact_manifest, write_arrow_artifact_manifest
from s2and.arrow_tables import write_arrow_ipc_table, write_raw_arrow_batch_lookup_indexes
from s2and.featurizer import DEFAULT_FEATURE_GROUPS, FeaturizationInfo
from s2and.name_counts_index import NameCountsIndex
from s2and.production_training_contract import load_packaged_artifact_authority
from scripts.common.orcid_free_arrow import write_orcid_free_dataset
from scripts.pairwise.production_supervision import (
    featurize_block_pairs,
    filter_judged_direct_pairs,
    load_extra_main_train_bundle,
    sample_sparse_gold_pairs,
    should_strip_coauthors,
    write_extra_main_train_bundle,
    write_sparse_gold_arrow_view,
)
from tests.helpers import tiny_name_counts_index_path

pytestmark = pytest.mark.tooling


def _write_block_dataset(
    block_dir: Path,
    *,
    name_counts_index: Path,
    block_name: str,
    sig_rows: Sequence[Mapping[str, object]],
    paper_rows: Sequence[Mapping[str, object]],
    author_rows: Sequence[Mapping[str, object]],
    specter_rows: Sequence[tuple[str, list[float]]],
) -> Path:
    block_dir.mkdir(parents=True, exist_ok=True)
    sig_schema = pa.schema(
        [
            ("signature_id", pa.string()),
            ("paper_id", pa.string()),
            ("author_first", pa.string()),
            ("author_middle", pa.string()),
            ("author_last", pa.string()),
            ("author_suffix", pa.string()),
            ("author_affiliations", pa.list_(pa.string())),
            ("author_email", pa.string()),
            ("author_orcid", pa.string()),
            ("source_author_ids", pa.list_(pa.string())),
            ("author_position", pa.int64()),
            ("author_block", pa.string()),
        ]
    )
    paper_schema = pa.schema(
        [
            ("paper_id", pa.string()),
            ("title", pa.string()),
            ("abstract", pa.string()),
            ("venue", pa.string()),
            ("journal_name", pa.string()),
            ("year", pa.int64()),
            ("predicted_language", pa.string()),
            ("is_reliable", pa.bool_()),
            ("language_reliability", pa.float64()),
        ]
    )
    author_schema = pa.schema(
        [
            ("paper_id", pa.string()),
            ("position", pa.int64()),
            ("author_name", pa.string()),
        ]
    )
    specter_schema = pa.schema(
        [
            ("paper_id", pa.string()),
            ("embedding", pa.list_(pa.float32(), 4)),
        ]
    )
    tables = {
        "signatures": pa.Table.from_pylist([{**r, "author_block": block_name} for r in sig_rows], schema=sig_schema),
        "papers": pa.Table.from_pylist(paper_rows, schema=paper_schema),
        "paper_authors": pa.Table.from_pylist(author_rows, schema=author_schema),
        "specter": pa.Table.from_pylist(
            [{"paper_id": pid, "embedding": emb} for pid, emb in specter_rows],
            schema=specter_schema,
        ),
    }
    paths = {
        name: write_arrow_ipc_table(table, block_dir / f"{name}.arrow")
        for name, table in tables.items()
    }
    paths, _ = write_raw_arrow_batch_lookup_indexes(paths, block_dir, durable=False)
    paths["name_counts_index"] = str(name_counts_index.resolve())
    write_arrow_artifact_manifest(build_arrow_artifact_manifest(paths, block_dir), block_dir)
    return block_dir


def _build_fixture_block(tmp_path: Path) -> tuple[Path, Path]:
    index_dir = Path(tiny_name_counts_index_path())
    # Re-open once to ensure manifest is valid under native index loader.
    NameCountsIndex.open(index_dir)

    req_root = tmp_path / "datasets"
    sig_rows = [
        # Two exact-first "alice" signatures with same ORCID (1 English, 1 German -> non-English priority),
        # plus one exact-first "alice" with a different ORCID sharing paper p2, plus an alias "ali" (A-class).
        {
            "signature_id": "p1-0",
            "paper_id": "p1",
            "author_first": "Alice",
            "author_middle": "",
            "author_last": "Smith",
            "author_suffix": "",
            "author_affiliations": ["MIT"],
            "author_email": "alice@example.edu",
            "author_orcid": "0000-0001-0000-0001",
            "source_author_ids": ["orcid:0000-0001-0000-0001"],
            "author_position": 0,
        },
        {
            "signature_id": "p2-1",
            "paper_id": "p2",
            "author_first": "Alice",
            "author_middle": "M",
            "author_last": "Smith",
            "author_suffix": "",
            "author_affiliations": ["ETH Zurich"],
            "author_email": "asmith@ethz.ch",
            "author_orcid": "0000-0001-0000-0001",
            "source_author_ids": ["orcid:0000-0001-0000-0001"],
            "author_position": 1,
        },
        {
            "signature_id": "p2-0",
            "paper_id": "p2",
            "author_first": "Alice",
            "author_middle": "",
            "author_last": "Smith",
            "author_suffix": "",
            "author_affiliations": ["Other Inst"],
            "author_email": "other@example.org",
            "author_orcid": "0000-0001-0000-0002",
            "source_author_ids": ["orcid:0000-0001-0000-0002"],
            "author_position": 0,
        },
        {
            "signature_id": "p3-0",
            "paper_id": "p3",
            "author_first": "Ali",
            "author_middle": "",
            "author_last": "Smith",
            "author_suffix": "",
            "author_affiliations": ["Stanford"],
            "author_email": None,
            "author_orcid": "0000-0001-0000-0001",
            "source_author_ids": ["orcid:0000-0001-0000-0001"],
            "author_position": 0,
        },
    ]
    paper_rows = [
        {
            "paper_id": "p1",
            "title": "Graph neural networks for protein folding",
            "abstract": "We study graph neural networks.",
            "venue": "NeurIPS",
            "journal_name": "NeurIPS Proceedings",
            "year": 2021,
            "predicted_language": "en",
            "is_reliable": True,
            "language_reliability": 0.99,
        },
        {
            "paper_id": "p2",
            "title": "Graphennetze in der Bioinformatik",
            "abstract": "Eine Studie ueber Graphennetze.",
            "venue": "GI Jahrestagung",
            "journal_name": "LNI",
            "year": 2022,
            "predicted_language": "de",
            "is_reliable": True,
            "language_reliability": 0.98,
        },
        {
            "paper_id": "p3",
            "title": "Protein structure prediction with graphs",
            "abstract": "Structure prediction methods.",
            "venue": "ICML",
            "journal_name": "PMLR",
            "year": 2023,
            "predicted_language": "en",
            "is_reliable": True,
            "language_reliability": 0.99,
        },
    ]
    author_rows = [
        {"paper_id": "p1", "position": 0, "author_name": "Alice Smith"},
        {"paper_id": "p1", "position": 1, "author_name": "Bob Jones"},
        {"paper_id": "p2", "position": 0, "author_name": "Alice Smith"},
        {"paper_id": "p2", "position": 1, "author_name": "Alice M Smith"},
        {"paper_id": "p2", "position": 2, "author_name": "Carol White"},
        {"paper_id": "p3", "position": 0, "author_name": "Ali Smith"},
    ]
    specter_rows = [
        ("p1", [1.0, 0.0, 0.0, 0.0]),
        ("p2", [0.8, 0.6, 0.0, 0.0]),
        ("p3", [0.9, 0.1, 0.0, 0.0]),
    ]
    _write_block_dataset(
        req_root / "a_smith",
        name_counts_index=index_dir,
        block_name="a smith",
        sig_rows=sig_rows,
        paper_rows=paper_rows,
        author_rows=author_rows,
        specter_rows=specter_rows,
    )
    return req_root, index_dir


def test_sample_sparse_gold_pairs_enforces_leakage_caps_and_emits_only_b(tmp_path: Path) -> None:
    req_root, _ = _build_fixture_block(tmp_path)
    scored = {
        "a smith": {
            "p1-0": "0000-0001-0000-0001",
            "p2-1": "0000-0001-0000-0001",
            "p2-0": "0000-0001-0000-0002",
            "p3-0": "0000-0001-0000-0001",
        }
    }
    aliases = {("alice", "ali"), ("ali", "alice")}

    with pytest.raises(ValueError):
        sample_sparse_gold_pairs(
            req_root,
            gold_fit_blocks=set(),
            scored_orcids_by_block=scored,
            origin_by_block={"a smith": "northern_european"},
            forbidden_orcids=set(),
            aliases=aliases,
        )

    with pytest.raises(ValueError):
        sample_sparse_gold_pairs(
            req_root,
            gold_fit_blocks={"a smith"},
            scored_orcids_by_block=scored,
            origin_by_block={"a smith": "northern_european"},
            forbidden_orcids={"0000-0001-0000-0002"},
            aliases=aliases,
        )

    rows, summary = sample_sparse_gold_pairs(
        req_root,
        gold_fit_blocks={"a smith"},
        scored_orcids_by_block=scored,
        origin_by_block={"a smith": "northern_european"},
        forbidden_orcids={"0000-0009-9999-9999"},
        aliases=aliases,
        max_per_identity_pair=3,
        max_per_orcid=50,
        max_per_origin_cell=10,
    )
    # Only exact-first B pairs are emitted; alias pairs ("p3-0") are excluded after shared cap accounting.
    assert rows
    assert all(row["dataset"] == "B" and row["name_class"] == "exact" for row in rows)
    assert all("p3-0" not in (row["left_id"], row["right_id"]) for row in rows)
    assert summary["rows"] == len(rows)
    # Same-ORCID pair (p1-0, p2-1) has label 1 and non_english=True (p2 is 'de'); diff-ORCID has label 0.
    by_pair = {(row["left_id"], row["right_id"]): row for row in rows}
    assert by_pair[("p1-0", "p2-1")]["label"] == 1
    assert by_pair[("p1-0", "p2-1")]["non_english"] is True
    assert any(row["label"] == 0 for row in rows)

    # Shared A+B cap accounting: with cap=2, the two alias (A) pairs for ORCID 1 consume both slots of
    # (ORCID 1, ORCID 1), suppressing ("p1-0", "p2-1") while leaving one B slot for (ORCID 1, ORCID 2).
    capped_rows, _ = sample_sparse_gold_pairs(
        req_root,
        gold_fit_blocks={"a smith"},
        scored_orcids_by_block=scored,
        origin_by_block={"a smith": "northern_european"},
        forbidden_orcids={"0000-0009-9999-9999"},
        aliases=aliases,
        max_per_identity_pair=2,
        max_per_orcid=50,
        max_per_origin_cell=10,
    )
    assert len(capped_rows) == 1
    assert capped_rows[0]["label"] == 0


def test_filter_judged_direct_pairs_enforces_leakage_and_conflict_guards() -> None:
    records = [
        {"block": "a smith", "ids": ["p1-0", "p2-1"], "kind": "direct", "answer": "same", "study": "v6"},
        # Duplicate in reverse order with same label -> deduplicated cleanly.
        {"block": "a smith", "ids": ["p2-1", "p1-0"], "kind": "direct", "answer": "same", "study": "v6"},
        # Conflicting duplicate -> both dropped.
        {"block": "a smith", "ids": ["p1-0", "p2-0"], "kind": "direct", "answer": "same", "study": "v5"},
        {"block": "a smith", "ids": ["p2-0", "p1-0"], "kind": "direct", "answer": "different", "study": "v6"},
        # Rejected by anchor_v1 study guard.
        {"block": "a smith", "ids": ["p1-0", "p3-0"], "kind": "direct", "answer": "same", "study": "anchor_v1"},
        # Rejected by forbidden block (e.g., dev_eval / cal_select).
        {"block": "b lee", "ids": ["q1-0", "q2-0"], "kind": "direct", "answer": "different", "study": "v6"},
        # Rejected by cross-role ORCID denial.
        {"block": "a smith", "ids": ["p2-1", "p3-0"], "kind": "direct", "answer": "same", "study": "v6"},
        # Rejected by non-decisive answer and self-pair.
        {"block": "a smith", "ids": ["p1-0", "p4-0"], "kind": "direct", "answer": "uncertain", "study": "v6"},
        {"block": "a smith", "ids": ["p1-0", "p1-0"], "kind": "direct", "answer": "same", "study": "v6"},
    ]
    clean, summary = filter_judged_direct_pairs(
        records,
        gold_fit_blocks={"a smith", "b lee"},
        forbidden_blocks={"b lee"},
        forbidden_signatures={"p9-0"},
        denied_signatures_by_block={"a smith": {"p3-0"}},
    )
    assert [(row["block"], row["left_id"], row["right_id"], row["label"]) for row in clean] == [
        ("a smith", "p1-0", "p2-1", 1),
    ]
    assert summary["conflicts_dropped"] == 1
    assert summary["skipped"]["anchor_v1"] == 1
    assert summary["skipped"]["forbidden_block"] == 1
    assert summary["skipped"]["cross_role_orcid_denied"] == 1


def test_sparse_view_masking_and_rust_featurization_bundle_roundtrip(tmp_path: Path) -> None:
    req_root, index_dir = _build_fixture_block(tmp_path)
    sig_ids = {"p1-0", "p2-1", "p2-0"}
    view_dir, solo_count = write_sparse_gold_arrow_view(
        req_root / "a_smith",
        tmp_path / "sparse_view",
        sig_ids,
        name_counts_index=index_dir,
        seed=20261214,
        solo_fraction=1.0,
    )
    assert solo_count == len(sig_ids)

    with pa.memory_map(str(view_dir / "signatures.arrow"), "r") as fh:
        sigs = ipc.open_file(fh).read_all().to_pylist()
    with pa.memory_map(str(view_dir / "papers.arrow"), "r") as fh:
        papers = {row["paper_id"]: row for row in ipc.open_file(fh).read_all().to_pylist()}
    with pa.memory_map(str(view_dir / "paper_authors.arrow"), "r") as fh:
        authors_by_pid: dict[str, list[dict[str, object]]] = {}
        for row in ipc.open_file(fh).read_all().to_pylist():
            authors_by_pid.setdefault(str(row["paper_id"]), []).append(row)

    # Shared paper p2 must be cloned to distinct view_<sid> IDs so masking doesn't collide.
    assert len({s["paper_id"] for s in sigs}) == len(sig_ids)
    for sig in sigs:
        assert sig["author_affiliations"] == []
        assert sig["author_orcid"] is None
        assert sig["author_email"] is None
        assert sig["source_author_ids"] is None
        assert sig["author_position"] == 0
        paper = papers[sig["paper_id"]]
        assert paper["venue"] is None and paper["journal_name"] is None
        assert paper["title"] and paper["year"] is not None
        assert len(authors_by_pid[sig["paper_id"]]) == 1
        assert authors_by_pid[sig["paper_id"]][0]["position"] == 0

    authority = load_packaged_artifact_authority(name_counts_index_root=index_dir)
    pair_rows = [
        {"block": "a smith", "left_id": "p1-0", "right_id": "p2-1", "label": 1},
        {"block": "a smith", "left_id": "p1-0", "right_id": "p2-0", "label": 0},
    ]
    bx, by, b_summary = featurize_block_pairs(
        req_root,
        pair_rows,
        authority=authority,
        name_counts_index=index_dir,
        n_jobs=1,
        sparse_view=True,
        seed=20261214,
    )
    lx, ly, _ = featurize_block_pairs(
        req_root,
        pair_rows,
        authority=authority,
        name_counts_index=index_dir,
        n_jobs=1,
        sparse_view=False,
    )
    n_main = len(FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS)).get_feature_names())
    assert bx.shape == lx.shape == (2, n_main)
    assert by.tolist() == ly.tolist() == [1, 0]
    # Contract 4: p2 is 'de', so specter_cosine_sim must be NaN on both pairs.
    assert b_summary["specter_nan_count"] == 2
    assert should_strip_coauthors("p1-0", seed=20261214, solo_fraction=0.0) is False

    manifest_path = write_extra_main_train_bundle(
        tmp_path / "extra_bundle",
        np.concatenate([bx, lx], axis=0),
        np.concatenate([by, ly], axis=0),
        name_counts_manifest_sha256=authority.hashes["name_counts_manifest_sha256"],
        sources={"B_sparse_gold": b_summary},
    )
    loaded = load_extra_main_train_bundle(
        manifest_path,
        expected_name_counts_manifest_sha256=authority.hashes["name_counts_manifest_sha256"],
    )
    rx, ry = loaded.load_arrays()
    assert loaded.rows == 4 and loaded.positives == 2 and loaded.negatives == 2
    np.testing.assert_array_equal(rx, np.concatenate([bx, lx], axis=0))
    np.testing.assert_array_equal(ry, np.concatenate([by, ly], axis=0))

    # Outside caller guard: mismatched name_counts_manifest_sha256 must be rejected.
    with pytest.raises(ValueError):
        load_extra_main_train_bundle(manifest_path, expected_name_counts_manifest_sha256="0" * 64)
    # Outside caller guard: mismatched feature names must be rejected.
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["feature_names"] = bad_manifest["feature_names"][:-1]
    bad_path = tmp_path / "extra_bundle" / "bad.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_extra_main_train_bundle(bad_path)


def test_orcid_free_dataset_scrubs_both_author_orcid_and_source_author_ids(tmp_path: Path) -> None:
    req_root, _ = _build_fixture_block(tmp_path)
    copy_dir = write_orcid_free_dataset(req_root / "a_smith", tmp_path / "masked")
    with pa.memory_map(str(copy_dir / "signatures.arrow"), "r") as fh:
        table = ipc.open_file(fh).read_all()
    assert table["author_orcid"].null_count == table.num_rows == 4
    assert table["source_author_ids"].null_count == table.num_rows == 4


def test_filter_judged_direct_pairs_supports_allowed_blocks_and_source_allowlist() -> None:
    records = [
        {
            "block": "a smith",
            "ids": ["p1-0", "p2-1"],
            "kind": "direct",
            "answer": "same",
            "source": "v6_clean",
            "stratum": "S1_disagree",
        },
        {
            "block": "c jones",
            "ids": ["r1-0", "r2-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v6_clean",
            "stratum": "S2_close",
        },
        {
            "block": "c jones",
            "ids": ["r1-0", "r4-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v6_clean",
            "stratum": "S1_init1_disagree",
        },
        {
            "block": "c jones",
            "ids": ["r1-0", "r3-0"],
            "kind": "direct",
            "answer": "same",
            "source": "legacy_v483",
            "stratum": "S1_disagree",
        },
        {
            "block": "d eval",
            "ids": ["e1-0", "e2-0"],
            "kind": "direct",
            "answer": "same",
            "source": "v6_clean",
            "stratum": "S1_disagree",
        },
    ]
    clean, summary = filter_judged_direct_pairs(
        records,
        allowed_blocks={"a smith", "c jones", "d eval"},
        allowed_sources={"v6_clean"},
        excluded_strata={"S1_init1_disagree", "S2_init1_close"},
        forbidden_blocks={"d eval"},
    )
    assert [(r["block"], r["left_id"], r["right_id"], r["label"]) for r in clean] == [
        ("a smith", "p1-0", "p2-1", 1),
        ("c jones", "r1-0", "r2-0", 0),
    ]
    assert summary["skipped"]["excluded_source"] == 1
    assert summary["skipped"]["excluded_stratum"] == 1
    assert summary["skipped"]["forbidden_block"] == 1
