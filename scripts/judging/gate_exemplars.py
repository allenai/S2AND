"""Load blind review papers from the frozen Arrow dataset."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from scripts.common.arrow_roots import generic_dataset_manifests
from scripts.common.block_roles import normalize_block_key
from scripts.common.identity_ledger import IdentityEvidence


def _paper_items(arrow: ArrowDataset, signature_ids: set[str]) -> dict[str, dict[str, Any]]:
    def read_rows(key: str, id_column: str, ids: set[str], columns: list[str]) -> list[dict[str, Any]]:
        with arrow.use() as lease, lease.open_file(key) as file, pa.PythonFile(file, mode="r") as source:
            table = pa.ipc.open_file(source).read_all()
            table = table.select([column for column in columns if column in table.column_names])
            return table.filter(
                pc.is_in(table[id_column], value_set=pa.array(sorted(ids), type=pa.string()))
            ).to_pylist()

    names = ["author_first", "author_middle", "author_last", "author_suffix"]
    signatures = read_rows(
        "signatures", "signature_id", signature_ids, ["signature_id", "paper_id", *names, "author_affiliations"]
    )
    if {row["signature_id"] for row in signatures} != signature_ids:
        raise ValueError("Frozen query or exemplar signatures are missing from the Arrow dataset")
    paper_ids = {row["paper_id"] for row in signatures}
    papers = {
        row["paper_id"]: row
        for row in read_rows("papers", "paper_id", paper_ids, ["paper_id", "title", "abstract", "venue", "year"])
    }
    authors: dict[str, list[str]] = defaultdict(list)
    author_rows = read_rows("paper_authors", "paper_id", paper_ids, ["paper_id", "position", "author_name"])
    for row in sorted(author_rows, key=lambda row: (row["paper_id"], row["position"])):
        authors[row["paper_id"]].append(row["author_name"])
    return {
        row["signature_id"]: {
            **papers[row["paper_id"]],
            "signature_id": row["signature_id"],
            "authors": authors[row["paper_id"]],
            "author_name": " ".join(row[field] for field in names if row[field]),
            "affiliations": row.get("author_affiliations"),
        }
        for row in signatures
    }


def frozen_packet_papers(
    signature_ids_by_block: Mapping[str, set[str]], *, snapshot: Path | None, evidence: IdentityEvidence | None
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load every displayed paper from the frozen Arrow collection."""
    if evidence is not None:
        if snapshot is not None and snapshot.resolve() != evidence.snapshot_root.resolve():
            raise ValueError("Packet snapshot differs from the identity evidence snapshot")
        snapshot = evidence.snapshot_root
    if snapshot is None:
        raise ValueError("Blind packet displays require --snapshot or ledger-backed identity evidence")
    manifests = generic_dataset_manifests(snapshot)
    by_block = {normalize_block_key(dataset): path for dataset, path in manifests.items()}
    if len(by_block) != len(manifests):
        raise ValueError("Duplicate canonical block keys in the packet snapshot")
    papers = {}
    for block, signatures in signature_ids_by_block.items():
        if block not in by_block:
            raise ValueError(f"Packet block {block!r} is absent from the frozen snapshot")
        manifest = by_block[block]
        if evidence is not None and sha256_file(manifest) != evidence.blocks[block]["dataset_manifest_sha256"]:
            raise ValueError(f"Packet snapshot generation differs from the identity evidence for {block!r}")
        with ArrowDataset.open(manifest.parent) as arrow:
            papers.update(((block, sid), paper) for sid, paper in _paper_items(arrow, signatures).items())
    return papers
