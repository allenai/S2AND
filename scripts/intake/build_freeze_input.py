"""Build the role allocator input from exported signature evidence and source strata."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.common.block_roles import normalize_block_key, size_band
from scripts.common.identity_ledger import (
    EVIDENCE_SHA256_FIELD,
    MentionEvidence,
    evidence_identities,
    gate_veto_identities,
    load_identity_evidence,
)
from scripts.common.orcid_references import EXCLUDED_ORCID_GROUPS

SCHEMA = pa.schema(
    [
        ("block_key", pa.string()),
        ("signature_count", pa.int64()),
        ("orcids", pa.list_(pa.string())),
        ("orcid_mention_counts", pa.map_(pa.string(), pa.int64())),
        ("source_split", pa.string()),
        ("stratum", pa.string()),
    ]
)


def mention_counts(rows: dict[str, MentionEvidence]) -> Counter[str]:
    """Count each distinct corpus position once per non-excluded identity."""
    mentions = {
        (row["corpus_paper_id"], row["position"], orcid)
        for row in rows.values()
        if not row["reviewed_error"]
        for orcid in evidence_identities(row) - EXCLUDED_ORCID_GROUPS
    }
    return Counter(orcid for _, _, orcid in mentions)


def _source_splits(path: Path, blocks: set[str], *, require_all: bool = True) -> dict[str, str]:
    """Use normalized metadata only. Role assignment requires a split for every block."""
    parquet = pq.ParquetFile(path)
    result = {}
    for batch in parquet.iter_batches(columns=["cluster_block_key", "split"], use_threads=False):
        for item in batch.to_pylist():
            block = normalize_block_key(item["cluster_block_key"])
            if block not in blocks:
                continue
            if block in result or item["split"] not in {"development", "holdout"}:
                raise ValueError(f"Duplicate or invalid source split for {block!r}")
            result[block] = item["split"]
    if require_all and (missing := blocks - result.keys()):
        raise ValueError(f"Source split missing for exported blocks: {sorted(missing)}")
    return result


def _read_origins(path: Path) -> dict[str, str]:
    """Use the explicit Slavic subcategory for the upgrade slice and broad origins elsewhere."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"surname", "broad"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected surname and broad columns in {path}")
        origins: dict[str, tuple[str, str]] = {}
        for row in reader:
            surname, broad = normalize_block_key(row["surname"]), (row["broad"] or "").strip()
            fine = (row.get("fine") or "").strip().casefold()
            if broad.casefold() == "eastern_european" and not fine:
                raise ValueError(f"Missing fine origin for Eastern European surname {surname!r} in {path}")
            origin = "slavic" if fine == "slavic" else broad
            if not surname or not broad or "|" in broad or (surname in origins and origins[surname] != (broad, origin)):
                raise ValueError(f"Invalid or conflicting origin for surname {surname!r} in {path}")
            origins[surname] = broad, origin
        return {surname: origin for surname, (_, origin) in origins.items()}


def build_freeze_input(
    evidence_path: Path, gold_blocks: Path, output: Path, *, surname_origin_csv: Path | None = None
) -> list[dict[str, Any]]:
    """Write signatures, source split, stratum, and both sources of identities per exported block."""
    origins = _read_origins(surname_origin_csv) if surname_origin_csv is not None else {}
    return _write_freeze_input(evidence_path, gold_blocks, output, origins)


def _write_freeze_input(
    evidence_path: Path,
    gold_blocks: Path,
    output: Path,
    origins: dict[str, str],
    *,
    development_exposure: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    evidence = load_identity_evidence(evidence_path)
    source_splits = _source_splits(gold_blocks, set(evidence.blocks))
    rows = []
    for block, entry in sorted(evidence.blocks.items()):
        mentions = evidence.read_block(block)
        identities = mention_counts(mentions)
        if development_exposure is not None and source_splits[block] == "development":
            # Collect vetoes during the existing read. Never put rejected identities in the scoring input.
            development_exposure[block] = {oid for row in mentions.values() for oid in gate_veto_identities(row)}
        del mentions
        count = entry["signature_count"]
        surname = block.partition(" ")[2]
        rows.append(
            {
                "block_key": block,
                "signature_count": count,
                "orcids": sorted(identities),
                "orcid_mention_counts": sorted(identities.items()),
                "source_split": source_splits[block],
                "stratum": f"{size_band(count)}|{origins.get(surname, 'other')}",
            }
        )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    schema = SCHEMA.with_metadata(
        {
            EVIDENCE_SHA256_FIELD: evidence.sha256,
            "snapshot_sha256": evidence.snapshot_sha256,
            "intake_sha256": evidence.intake_sha256,
        }
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Generate the Parquet input for assign_block_roles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-evidence", required=True, type=Path)
    parser.add_argument("--gold-blocks", required=True, type=Path)
    parser.add_argument("--surname-origin-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    origins = _read_origins(args.surname_origin_csv)
    rows = _write_freeze_input(args.identity_evidence, args.gold_blocks, args.output, origins)
    surnames = Counter(row["block_key"].partition(" ")[2] for row in rows)
    missing = surnames.keys() - origins.keys()
    missing_blocks = sum(surnames[surname] for surname in missing)
    print(
        json.dumps(
            {
                "blocks": len(rows),
                "signatures": sum(row["signature_count"] for row in rows),
                "surname_origin_coverage": {
                    "matched_blocks": len(rows) - missing_blocks,
                    "missing_blocks": missing_blocks,
                    "matched_surnames": len(surnames) - len(missing),
                    "missing_surnames": len(missing),
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
