from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from scripts.common.arrow_roots import write_root_manifest
from scripts.judging.review_packets import sanitize_paper_item, validate_blind_packet_records
from tests.helpers import write_arrow_tables_bundle

pytestmark = pytest.mark.tooling
_ORCID_FINDING = "ORCID pattern found in blind packet text"
_EMAIL_FINDING = "plaintext email found in blind packet text"


def _paper(idx: int) -> dict[str, Any]:
    # The title and abstract carry an email and an ORCID that displays must scrub.
    return {
        "signature_id": f"visibleq:s{idx}",
        "paper_id": f"visiblep:p{idx}",
        "title": f"Paper {idx} contact a@b.edu",
        "abstract": f"Abstract {idx} ORCID 000000021694233X",
        "venue": "NeurIPS",
        "year": 2020 + (idx % 5),
        "author_name": f"A. Author{idx}",
        "affiliations": ["Univ"],
    }


@pytest.fixture(scope="module")
def frozen_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("packet-snapshot")
    records = [_paper(i) for i in range(112)]
    columns = {field: [record[field] for record in records] for field in records[0]}
    paper_ids, names = columns["paper_id"], columns["author_name"]
    positions, empty = [0] * len(records), [""] * len(records)
    signatures = {
        "signature_id": columns["signature_id"],
        "paper_id": paper_ids,
        "author_position": positions,
        "author_first": names,
        "author_affiliations": columns["affiliations"],
        **dict.fromkeys(("author_middle", "author_last", "author_suffix"), empty),
    }
    papers = {field: columns[field] for field in ("paper_id", "title", "abstract", "venue", "year")}
    embedding = pa.array([[1.0, 0.0]] * len(records), type=pa.list_(pa.float32(), 2))
    tables = {
        "signatures": pa.table(signatures),
        "papers": pa.table({**papers, "journal_name": empty}),
        "paper_authors": pa.table({"paper_id": paper_ids, "position": positions, "author_name": names}),
        "specter": pa.table({"paper_id": paper_ids, "embedding": embedding}),
    }
    datasets = ("a_smith", "a_lee", "b_lee")
    for dataset in datasets:
        write_arrow_tables_bundle(root / dataset, tables)
    write_root_manifest(root, dataset_manifests={dataset: f"{dataset}/manifest.json" for dataset in datasets})
    return root


def test_blind_review_hides_corpus_placeholder_years() -> None:
    record = {"item_id": "test", "block_key": "a smith", "paper_a": {"year": " 1800 "}, "paper_b": {"year": 1801}}
    assert validate_blind_packet_records([record], packet_type="pair")
    record["paper_a"] = sanitize_paper_item(record["paper_a"])
    assert record["paper_a"] == {"year": None}
    assert sanitize_paper_item(record["paper_b"]) == {"year": 1801}
    assert validate_blind_packet_records([record], packet_type="pair") == []


def test_blind_pair_validator_reports_top_level_and_nested_violations_together() -> None:
    record = {
        "item_id": "pair_1",
        "block_key": "a_smith",
        "model_score": 0.9,
        "paper_a": {"authors": [{"identity": "0000000218250097", "decision": "same author"}]},
        "paper_b": {"title": "Contact foo@bar.edu", "abstract": "Mail foo [at] bar [dot] edu"},
    }
    findings = validate_blind_packet_records([record], packet_type="pair")
    assert "records[0]: disallowed top-level keys ['model_score']" in findings
    assert "records[0].paper_a.authors: must be a list of plain strings" in findings
    assert f"records[0].paper_a.authors[0].identity: {_ORCID_FINDING}" in findings
    assert "records[0].paper_a.authors[0].decision: forbidden key" in findings
    assert f"records[0].paper_b.title: {_EMAIL_FINDING}" in findings
    assert f"records[0].paper_b.abstract: {_EMAIL_FINDING}" in findings
