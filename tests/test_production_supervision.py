from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import build_arrow_artifact_manifest, write_arrow_artifact_manifest
from s2and.arrow_tables import write_arrow_ipc_table, write_raw_arrow_batch_lookup_indexes
from s2and.featurizer import DEFAULT_FEATURE_GROUPS, FeaturizationInfo
from s2and.name_counts_index import NameCountsIndex
from s2and.production_training_contract import load_packaged_artifact_authority
from scripts.common.orcid_free_arrow import write_orcid_free_dataset
from scripts.intake.assign_block_roles import freeze_identity_roles
from scripts.intake.build_freeze_input import build_freeze_input
from scripts.intake.build_identity_evidence import build_identity_evidence
from scripts.intake.requests_to_datasets import convert_requests
from scripts.pairwise import production_supervision
from scripts.pairwise.production_supervision import (
    _staging_parent,
    deduplicate_b_and_l_pairs,
    featurize_block_pairs,
    filter_judged_direct_pairs,
    load_direct_case_records,
    load_extra_main_train_bundle,
    sample_sparse_gold_pairs,
    should_strip_coauthors,
    write_extra_main_train_bundle,
    write_sparse_gold_arrow_view,
)
from scripts.pairwise.production_supervision import (
    main as supervision_main,
)
from tests.helpers import request_bundle, tiny_name_counts_index_path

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
    paths = {name: write_arrow_ipc_table(table, block_dir / f"{name}.arrow") for name, table in tables.items()}
    paths, _ = write_raw_arrow_batch_lookup_indexes(paths, block_dir, durable=False)
    paths["name_counts_index"] = str(name_counts_index.resolve())
    write_arrow_artifact_manifest(build_arrow_artifact_manifest(paths, block_dir), block_dir)
    return block_dir


def _build_fixture_block(tmp_path: Path) -> tuple[dict[str, Path], Path]:
    index_dir = Path(tiny_name_counts_index_path())
    NameCountsIndex.open(index_dir)

    block_dir = tmp_path / "datasets" / "a_smith"
    sig_rows = [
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
        block_dir,
        name_counts_index=index_dir,
        block_name="a smith",
        sig_rows=sig_rows,
        paper_rows=paper_rows,
        author_rows=author_rows,
        specter_rows=specter_rows,
    )
    return {"a smith": block_dir}, index_dir


def test_sample_sparse_gold_pairs_enforces_leakage_caps_and_emits_only_b(tmp_path: Path) -> None:
    block_dirs, _ = _build_fixture_block(tmp_path)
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
            block_dirs,
            allowed_blocks=set(),
            scored_orcids_by_block=scored,
            origin_by_block={"a smith": "northern_european"},
            forbidden_orcids=set(),
            aliases=aliases,
        )

    # Compact unnormalized excluded ORCID must still be caught by EXCLUDED_ORCID_GROUPS.
    with pytest.raises(ValueError):
        sample_sparse_gold_pairs(
            block_dirs,
            allowed_blocks={"a smith"},
            scored_orcids_by_block={"a smith": {"p1-0": "0000000218250097", "p2-1": "0000-0001-0000-0001"}},
            origin_by_block={"a smith": "northern_european"},
            forbidden_orcids=set(),
            aliases=aliases,
        )

    rows, _ = sample_sparse_gold_pairs(
        block_dirs,
        allowed_blocks={"a smith"},
        scored_orcids_by_block=scored,
        origin_by_block={"a smith": "northern_european"},
        forbidden_orcids={"0000-0009-9999-9999"},
        aliases=aliases,
        max_per_identity_pair=3,
        max_per_orcid=50,
        max_per_origin_cell=10,
    )
    assert rows and all(row["dataset"] == "B" and row["name_class"] == "exact" for row in rows)
    assert all("p3-0" not in (row["left_id"], row["right_id"]) for row in rows)
    by_pair = {(row["left_id"], row["right_id"]): row for row in rows}
    assert by_pair[("p1-0", "p2-1")]["label"] == 1 and by_pair[("p1-0", "p2-1")]["non_english"] is True

    # Shared A+B cap accounting: cap=2 lets alias (A) pairs consume both (ORCID 1, ORCID 1) slots.
    capped_rows, _ = sample_sparse_gold_pairs(
        block_dirs,
        allowed_blocks={"a smith"},
        scored_orcids_by_block=scored,
        origin_by_block={"a smith": "northern_european"},
        forbidden_orcids={"0000-0009-9999-9999"},
        aliases=aliases,
        max_per_identity_pair=2,
        max_per_orcid=50,
        max_per_origin_cell=10,
    )
    assert len(capped_rows) == 1 and capped_rows[0]["label"] == 0


def test_filter_and_deduplicate_pairs_enforce_leakage_conflicts_and_strict_labels() -> None:
    records = [
        {
            "block": "a smith",
            "ids": ["p1-0", "p2-1"],
            "kind": "direct",
            "answer": "same",
            "source": "v6",
            "stratum": "S1",
        },
        {
            "block": "a smith",
            "ids": ["p2-1", "p1-0"],
            "kind": "direct",
            "answer": "same",
            "source": "v6",
            "stratum": "S1",
        },
        # Internal L conflict on (p2-0, p2-1) must drop from L AND also drop B's row for that pair.
        {
            "block": "a smith",
            "ids": ["p2-0", "p2-1"],
            "kind": "direct",
            "answer": "same",
            "source": "v5",
            "stratum": "S1",
        },
        {
            "block": "a smith",
            "ids": ["p2-1", "p2-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v6",
            "stratum": "S1",
        },
        # Track-filtered source kept vs dropped, excluded stratum, anchor_v1, forbidden block, ineligible sig.
        {
            "block": "a smith",
            "ids": ["p1-0", "p2-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v8",
            "stratum": "S2",
            "track": "T2_gaps",
        },
        {
            "block": "a smith",
            "ids": ["p1-0", "p4-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v8",
            "stratum": "S2",
            "track": "T1_init1",
        },
        {
            "block": "a smith",
            "ids": ["p1-0", "p5-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v6",
            "stratum": "S1_init1_disagree",
        },
        {
            "block": "a smith",
            "ids": ["p1-0", "p3-0"],
            "kind": "direct",
            "answer": "same",
            "source": "v6",
            "stratum": "S1",
            "study": "anchor_v1",
        },
        {
            "block": "b lee",
            "ids": ["q1-0", "q2-0"],
            "kind": "direct",
            "answer": "different",
            "source": "v6",
            "stratum": "S1",
        },
        {
            "block": "a smith",
            "ids": ["p2-1", "p9-0"],
            "kind": "direct",
            "answer": "same",
            "source": "v6",
            "stratum": "S1",
        },
    ]
    l_conflicts: set[tuple[str, str, str]] = set()
    l_rows, _ = filter_judged_direct_pairs(
        records,
        allowed_blocks={"a smith", "b lee"},
        allowed_sources={"v5", "v6", "v8"},
        excluded_strata={"S1_init1_disagree"},
        allowed_tracks={"T2_gaps"},
        track_filtered_sources={"v8"},
        forbidden_blocks={"b lee"},
        eligible_signatures_by_block={"a smith": {"p1-0", "p2-0", "p2-1", "p3-0", "p4-0", "p5-0"}},
        conflicting_keys_out=l_conflicts,
    )
    b_rows = [
        {"block": "a smith", "left_id": "p1-0", "right_id": "p2-1", "label": 1},
        {"block": "a smith", "left_id": "p2-0", "right_id": "p2-1", "label": 1},
    ]
    b_clean, l_clean, _ = deduplicate_b_and_l_pairs(b_rows, l_rows, excluded_keys=l_conflicts)
    assert [(r["left_id"], r["right_id"], r["label"]) for r in b_clean] == [("p1-0", "p2-1", 1)]
    assert [(r["left_id"], r["right_id"], r["label"]) for r in l_clean] == [("p1-0", "p2-0", 0)]

    # Missing stratum on a candidate record must fail closed when excluded_strata is active.
    with pytest.raises(ValueError):
        filter_judged_direct_pairs(
            [{"block": "a smith", "ids": ["p1-0", "p2-1"], "kind": "direct", "answer": "same", "source": "v6"}],
            allowed_blocks={"a smith"},
            excluded_strata={"S1_init1_disagree"},
        )


def test_sparse_view_masking_and_rust_featurization_bundle_roundtrip(tmp_path: Path) -> None:
    block_dirs, index_dir = _build_fixture_block(tmp_path)
    sig_ids = {"p1-0", "p2-1", "p2-0"}
    view_dir, solo_count = write_sparse_gold_arrow_view(
        block_dirs["a smith"],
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
        assert sig["author_affiliations"] == [] and sig["author_orcid"] is None and sig["author_email"] is None
        assert sig["source_author_ids"] is None and sig["author_position"] == 0
        paper = papers[sig["paper_id"]]
        assert paper["venue"] is None and paper["journal_name"] is None
        assert len(authors_by_pid[sig["paper_id"]]) == 1 and authors_by_pid[sig["paper_id"]][0]["position"] == 0

    authority = load_packaged_artifact_authority(name_counts_index_root=index_dir)
    pair_rows = [
        {"block": "a smith", "left_id": "p1-0", "right_id": "p2-1", "label": 1},
        {"block": "a smith", "left_id": "p1-0", "right_id": "p2-0", "label": 0},
    ]
    bx, by, b_summary = featurize_block_pairs(
        block_dirs,
        pair_rows,
        authority=authority,
        name_counts_index=index_dir,
        n_jobs=1,
        sparse_view=True,
        seed=20261214,
    )
    lx, ly, _ = featurize_block_pairs(
        block_dirs,
        pair_rows,
        authority=authority,
        name_counts_index=index_dir,
        n_jobs=1,
        sparse_view=False,
    )
    n_main = len(FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS)).get_feature_names())
    assert bx.shape == lx.shape == (2, n_main) and by.tolist() == ly.tolist() == [1, 0]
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

    with pytest.raises(ValueError):
        load_extra_main_train_bundle(manifest_path, expected_name_counts_manifest_sha256="0" * 64)
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["feature_names"] = bad_manifest["feature_names"][:-1]
    bad_path = tmp_path / "extra_bundle" / "bad.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_extra_main_train_bundle(bad_path)


def test_orcid_free_dataset_scrubs_both_author_orcid_and_source_author_ids(tmp_path: Path) -> None:
    block_dirs, _ = _build_fixture_block(tmp_path)
    copy_dir = write_orcid_free_dataset(block_dirs["a smith"], tmp_path / "masked")
    with pa.memory_map(str(copy_dir / "signatures.arrow"), "r") as fh:
        table = ipc.open_file(fh).read_all()
    assert table["author_orcid"].null_count == table.num_rows == 4
    assert table["source_author_ids"].null_count == table.num_rows == 4


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows paths carry a drive")
def test_sparse_view_staging_stays_on_the_name_counts_index_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "index"
    other = "Q:" if tmp_path.drive.upper() != "Q:" else "R:"
    assert _staging_parent(index, None) is None
    monkeypatch.setattr(tempfile, "gettempdir", lambda: f"{other}\\temp")
    assert _staging_parent(index, None) == index.resolve().parent
    assert _staging_parent(index, Path(f"{other}\\out")) == index.resolve().parent
    assert _staging_parent(index, tmp_path / "out") == (tmp_path / "out").resolve()


def test_load_direct_case_records_joins_tracks_drops_shifted_and_handles_missing_stratum(tmp_path: Path) -> None:
    links_path = tmp_path / "links.parquet"
    cases_path = tmp_path / "cases.parquet"
    tracks_path = tmp_path / "tracks.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "a smith",
                    "ids": ["p1-0", "p2-0"],
                    "kind": "direct",
                    "source": "v8",
                    "reference": "r1",
                    "shifted": False,
                },
                {
                    "block": "a smith",
                    "ids": ["p1-0", "p3-0"],
                    "kind": "direct",
                    "source": "v8",
                    "reference": "r2",
                    "shifted": True,
                },
            ]
        ),
        links_path,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "a smith",
                    "ids": ["p1-0", "p2-0"],
                    "kind": "direct",
                    "source": "v8",
                    "reference": "r1",
                    "answer": "same",
                    "study": "v8",
                },
                {
                    "block": "a smith",
                    "ids": ["p1-0", "p3-0"],
                    "kind": "direct",
                    "source": "v8",
                    "reference": "r2",
                    "answer": "different",
                    "study": "v8",
                },
            ]
        ),
        cases_path,
    )
    records_no_tracks, _ = load_direct_case_records(
        links_path, cases_path, allowed_blocks={"a smith"}, allowed_sources={"v8"}
    )
    assert len(records_no_tracks) == 1 and records_no_tracks[0]["stratum"] is None
    with pytest.raises(ValueError):
        load_direct_case_records(
            links_path, cases_path, allowed_blocks={"a smith"}, allowed_sources={"v8"}, require_stratum=True
        )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "a smith",
                    "left_id": "p1-0",
                    "right_id": "p2-0",
                    "track": "T2_gaps",
                    "stratum": "S1_gap",
                    "verdict": "same",
                }
            ]
        ),
        tracks_path,
    )
    records, _ = load_direct_case_records(
        links_path, cases_path, allowed_blocks={"a smith"}, allowed_sources={"v8"}, tracks_parquet=tracks_path
    )
    assert len(records) == 1 and records[0]["track"] == "T2_gaps" and records[0]["stratum"] == "S1_gap"


def test_end_to_end_main_builds_b_and_l_from_first_class_pairwise_fit_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = Path(tiny_name_counts_index_path())
    NameCountsIndex.open(index_dir)
    snapshot = tmp_path / "requests"
    papers = {"a ross": [10, 11, 12, 13, 14, 15], "b crane": [20, 21]}
    first_names = {
        "10": "Alice",
        "11": "Alice",
        "12": "Alice",
        "13": "Alice",
        "14": "A",
        "15": "A",
        "20": "Bob",
        "21": "Bob",
    }
    convert_requests(
        [
            request_bundle(tmp_path / "raw", block, [(str(paper), None) for paper in ids], first_names=first_names)
            for block, ids in papers.items()
        ],
        snapshot,
        index_dir,
        allowed_papers=frozenset(str(paper) for ids in papers.values() for paper in ids),
        abstract_allowed_papers=frozenset(),
    )
    shared_orcid = "0000-0002-1694-233X"
    clean_orcid_1 = "0000-0001-5109-3700"
    clean_orcid_2 = "0000-0002-9079-593X"
    gold_path = tmp_path / "gold.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "cluster_block_key": "a ross",
                    "corpus_paper_id": 10,
                    "position": 0,
                    "orcid": shared_orcid,
                    "scored": True,
                    "split": "development",
                },
                {
                    "cluster_block_key": "a ross",
                    "corpus_paper_id": 11,
                    "position": 0,
                    "orcid": clean_orcid_1,
                    "scored": True,
                    "split": "development",
                },
                {
                    "cluster_block_key": "a ross",
                    "corpus_paper_id": 12,
                    "position": 0,
                    "orcid": clean_orcid_1,
                    "scored": True,
                    "split": "development",
                },
                {
                    "cluster_block_key": "a ross",
                    "corpus_paper_id": 13,
                    "position": 0,
                    "orcid": clean_orcid_2,
                    "scored": True,
                    "split": "development",
                },
                {
                    "cluster_block_key": "b crane",
                    "corpus_paper_id": 20,
                    "position": 0,
                    "orcid": shared_orcid,
                    "scored": True,
                    "split": "development",
                },
                {
                    "cluster_block_key": "b crane",
                    "corpus_paper_id": 21,
                    "position": 0,
                    "orcid": shared_orcid,
                    "scored": True,
                    "split": "development",
                },
            ]
        ),
        gold_path,
    )
    ev_dir = tmp_path / "evidence"
    evidence_path = ev_dir / "manifest.json"
    build_identity_evidence(snapshot, gold_path, ev_dir, reviewed_errors={"a ross": ["15-0"]})
    source_path = tmp_path / "source.parquet"
    pq.write_table(
        pa.table({"cluster_block_key": ["a ross", "b crane"], "split": ["development", "development"]}), source_path
    )
    freeze_path = tmp_path / "freeze.parquet"
    build_freeze_input(evidence_path, source_path, freeze_path)
    frozen = freeze_identity_roles(
        freeze_path,
        evidence_path,
        {"pairwise_fit": 1, "fit_pool": 1},
        extra_pins={"a ross": "pairwise_fit", "b crane": "fit_pool"},
        seed=7,
    )
    roles_path = tmp_path / "assignments.json"
    roles_path.write_text(json.dumps(frozen), encoding="utf-8")

    links_path = tmp_path / "case_links.parquet"
    cases_path = tmp_path / "cases.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "a ross",
                    "ids": ["10-0", "11-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r1",
                    "shifted": False,
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "15-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r_err",
                    "shifted": False,
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "999-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r_unk",
                    "shifted": False,
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "13-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r2",
                    "shifted": False,
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "14-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r2b",
                    "shifted": False,
                },
                {
                    "block": "b crane",
                    "ids": ["20-0", "21-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r3",
                    "shifted": False,
                },
            ]
        ),
        links_path,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "block": "a ross",
                    "ids": ["10-0", "11-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r1",
                    "stratum": "S1",
                    "answer": "different",
                    "study": "v6",
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "15-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r_err",
                    "stratum": "S1",
                    "answer": "same",
                    "study": "v6",
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "999-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r_unk",
                    "stratum": "S1",
                    "answer": "same",
                    "study": "v6",
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "13-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r2",
                    "stratum": "S1",
                    "answer": "different",
                    "study": "v6",
                },
                {
                    "block": "a ross",
                    "ids": ["11-0", "14-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r2b",
                    "stratum": "S1",
                    "answer": "same",
                    "study": "v6",
                },
                {
                    "block": "b crane",
                    "ids": ["20-0", "21-0"],
                    "kind": "direct",
                    "source": "v6",
                    "reference": "r3",
                    "stratum": "S1",
                    "answer": "same",
                    "study": "v6",
                },
            ]
        ),
        cases_path,
    )

    out_dir = tmp_path / "bundle"
    base_argv = [
        "--block-role-assignments",
        str(roles_path),
        "--identity-evidence",
        str(evidence_path),
        "--case-links-parquet",
        str(links_path),
        "--cases-parquet",
        str(cases_path),
        "--allowed-source",
        "v6",
        "--name-counts-index-root",
        str(index_dir),
        "--output-dir",
        str(out_dir),
        "--n-jobs",
        "1",
    ]

    def fail_featurization(*args: object, **kwargs: object) -> None:
        raise RuntimeError("featurization failed")

    # A failed featurization writes no pairs, so the same command can run again.
    with monkeypatch.context() as patch:
        patch.setattr(production_supervision, "featurize_block_pairs", fail_featurization)
        with pytest.raises(RuntimeError, match="featurization failed"):
            supervision_main(base_argv)
    assert not (out_dir / "B.parquet").exists()
    supervision_main(base_argv)
    b_written = pq.read_table(out_dir / "B.parquet", use_threads=False).to_pylist()
    l_written = pq.read_table(out_dir / "L.parquet", use_threads=False).to_pylist()
    # Cross-role 10-0, reviewed-error 15-0, unknown 999-0, and fit_pool b crane must all be absent.
    assert b_written and all("10-0" not in (r["left_id"], r["right_id"]) for r in b_written)
    assert all("|" not in str(r["origin"]) for r in b_written)
    assert [(r["left_id"], r["right_id"], r["label"]) for r in l_written] == [("11-0", "14-0", 1)]
    loaded = load_extra_main_train_bundle(out_dir / "extra_main_train.json")
    assert loaded.rows == len(b_written) + len(l_written)

    # Rerunning into an occupied output dir must fail before touching existing artifacts.
    before_sha = sha256_file(out_dir / "extra_main_train.npz")
    with pytest.raises(SystemExit):
        supervision_main(base_argv)
    assert sha256_file(out_dir / "extra_main_train.npz") == before_sha

    # Requested L source producing 0 rows must fail closed.
    with pytest.raises(SystemExit):
        supervision_main(
            [
                "--block-role-assignments",
                str(roles_path),
                "--identity-evidence",
                str(evidence_path),
                "--case-links-parquet",
                str(links_path),
                "--cases-parquet",
                str(cases_path),
                "--allowed-source",
                "nonexistent_source",
                "--name-counts-index-root",
                str(index_dir),
                "--output-dir",
                str(tmp_path / "empty_l_out"),
                "--n-jobs",
                "1",
            ]
        )
