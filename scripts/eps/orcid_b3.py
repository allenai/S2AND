"""Score frozen-role ORCID references against Arrow predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc

from s2and.arrow_inputs import ArrowDataset
from s2and.text import normalize_orcid
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, BlockRoles, load_block_roles, normalize_block_key
from scripts.common.block_roles import ROLE_SHA256_FIELD as BLOCK_ROLE_SHA256_FIELD
from scripts.common.identity_ledger import IdentityLedger, ledger_for_roles
from scripts.common.orcid_references import EXCLUDED_ORCID_GROUPS, read_external_reference_identity_evidence

REFERENCE_POLICY_ALL_IDENTITIES = "all_reference_identities_block_disjoint"


def load_external_reference_labels(path: Path, *, dataset: str | None = None) -> dict[str, str]:
    """Load verified external (signature_id, orcid) reference labels from parquet.

    If a ``dataset`` column is present and ``dataset`` is given, filters to rows matching
    that dataset (preventing signature-ID collisions across multi-block label files).
    """
    return read_external_reference_identity_evidence(path, dataset=dataset, include_unscored=False)[1]


@dataclass(frozen=True)
class OrcidReference:
    """Known ORCID identities for EPS curves, with the populations they exclude.

    The sweep review uses ``repeated``. The ``with_singletons`` view adds
    merge penalties for one-record ORCID groups.
    """

    repeated: dict[str, str]
    with_singletons: dict[str, str]
    stats: dict[str, Any]


def read_reference(
    arrow_dataset: ArrowDataset,
    dataset: str,
    *,
    external_labels: Mapping[str, str] | None = None,
    block_roles: BlockRoles | None = None,
    require_repeated: bool = True,
    ledger: IdentityLedger | None = None,
) -> OrcidReference:
    """Build repeated and singleton-inclusive truth from the ledger or Arrow labels."""
    if ledger is not None:
        if external_labels is not None:
            raise ValueError("Ledger references require scoring without external labels")
        eligible = ledger.for_block(dataset, dataset_dir=arrow_dataset.root)
        labels = eligible.scored()
        counts = Counter(labels.values())
        repeated = {sid: orcid for sid, orcid in labels.items() if counts[orcid] >= 2}
        if require_repeated and not repeated:
            raise ValueError(f"No repeated ORCID references for dataset={dataset}")
        return OrcidReference(
            repeated=repeated,
            with_singletons=labels,
            stats={
                "reference_kind": "repeated_orcid_identity",
                "reference_policy": REFERENCE_POLICY_ALL_IDENTITIES,
                "reference_source": "identity_ledger",
                **ledger.bindings,
                BLOCK_BINDINGS_FIELD: ledger.roles.bindings_for({dataset}),
                "reference_signatures": len(repeated),
                "reference_groups": len(set(repeated.values())),
                "singleton_inclusive_signatures": len(labels),
                "singleton_inclusive_groups": len(counts),
            },
        )
    if block_roles is not None:
        block_roles.role_for(dataset)
    with arrow_dataset.use() as lease, lease.open_file("signatures") as infile:
        with pa.PythonFile(infile, mode="r") as source:
            reader = ipc.open_file(source)
            has_arrow_orcid = "author_orcid" in reader.schema.names
            columns = ["signature_id", "author_orcid"] if has_arrow_orcid else ["signature_id"]
            if block_roles is not None:
                columns.append("author_block")
            table = reader.read_all().select(columns)
    rows = table.to_pydict()
    sig_ids = [str(sid) for sid in rows["signature_id"]]
    arrow_orcids = rows["author_orcid"] if has_arrow_orcid else [None] * len(sig_ids)
    candidates: dict[str, str] = {}
    excluded_rows = 0
    excluded_non_home = 0
    matched_external = 0
    for index, (signature_id, raw_arrow_orcid) in enumerate(zip(sig_ids, arrow_orcids, strict=True)):
        if block_roles is not None and normalize_block_key(rows["author_block"][index]) != normalize_block_key(dataset):
            raise ValueError(f"ORCID reference for {dataset!r} contains a signature from another block: {signature_id}")
        raw_orcid = external_labels.get(signature_id) if external_labels is not None else raw_arrow_orcid
        if raw_orcid is None:
            continue
        if external_labels is not None:
            matched_external += 1
        orcid = normalize_orcid(raw_orcid)
        if orcid in EXCLUDED_ORCID_GROUPS:
            excluded_rows += 1
        elif orcid:
            if block_roles is not None and not block_roles.scores(dataset, orcid):
                excluded_non_home += 1
            else:
                candidates[signature_id] = orcid
    counts = Counter(candidates.values())
    repeated = {signature: orcid for signature, orcid in candidates.items() if counts[orcid] >= 2}
    if require_repeated and not repeated:
        raise ValueError(f"No repeated ORCID references for dataset={dataset}")
    extra_external_stats: dict[str, Any] = {}
    if external_labels is not None:
        extra_external_stats = {
            "external_labels_total": len(external_labels),
            "external_labels_matched": matched_external,
            "external_labels_unmatched": max(0, len(external_labels) - matched_external),
        }
    return OrcidReference(
        repeated=repeated,
        with_singletons=candidates,
        stats={
            "reference_kind": "repeated_orcid_identity",
            "reference_policy": REFERENCE_POLICY_ALL_IDENTITIES,
            "reference_source": "external_labels" if external_labels is not None else "arrow_author_orcid",
            **extra_external_stats,
            **({BLOCK_ROLE_SHA256_FIELD: block_roles.sha256} if block_roles is not None else {}),
            "reference_signatures": len(repeated),
            "reference_groups": len(set(repeated.values())),
            "singleton_inclusive_signatures": len(candidates),
            "singleton_inclusive_groups": len(counts),
            "excluded_non_home_role_records": excluded_non_home,
            "excluded_mixed_orcid_rows": excluded_rows,
            "excluded_orcid_groups": sorted(EXCLUDED_ORCID_GROUPS),
        },
    )


def planning_targets(dataset: str, reference: Mapping[str, str]) -> pd.DataFrame:
    """Supply target IDs to the existing planner without an expanded pair table."""
    signature_ids = sorted(reference)
    return pd.DataFrame(
        {
            "dataset": dataset,
            "query_signature_id": signature_ids,
            "member_signature_id": signature_ids,
            "label": 1,
        }
    )


def score_assignments(reference: Mapping[str, str], assignments: Mapping[str, str], eps: float) -> dict[str, Any]:
    """Compute unrounded B3 on covered references, including cross-subblock splits."""
    known = {signature: orcid for signature, orcid in reference.items() if signature in assignments}
    if not known:
        raise ValueError("The selected subblocks cover no ORCID references")
    truth_sizes = Counter(known.values())
    predicted_sizes = Counter(assignments[signature] for signature in known)
    intersections = Counter((orcid, assignments[signature]) for signature, orcid in known.items())
    count = len(known)
    precision = sum(size * size / predicted_sizes[cluster] for (_, cluster), size in intersections.items()) / count
    recall = sum(size * size / truth_sizes[orcid] for (orcid, _), size in intersections.items()) / count
    return {
        "eps": eps,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
        "reference_signatures": len(reference),
        "scored_signatures": count,
        "reference_coverage": count / len(reference),
        "scored_reference_groups": len(truth_sizes),
    }


def score_block_role(
    arrow_dataset: ArrowDataset,
    block: str,
    *,
    roles_path: Path,
    role: str,
    assignments: Mapping[str, str],
    eps: float,
    external_labels: Mapping[str, str] | None = None,
    identity_evidence: Path | None = None,
) -> dict[str, Any]:
    """Score B3 on the frozen role reference for one assigned block."""
    roles = load_block_roles(roles_path)
    ledger = ledger_for_roles(identity_evidence, roles)
    if roles.role_for(block) != role:
        raise ValueError(f"Block {block!r} is outside role {role!r}")
    reference = read_reference(
        arrow_dataset,
        block,
        external_labels=external_labels,
        block_roles=roles,
        require_repeated=False,
        ledger=ledger,
    )
    if unmatched := reference.stats.get("external_labels_unmatched", 0):
        raise ValueError(f"Unmatched external ORCID labels for {block!r}: {unmatched}")
    if missing := reference.with_singletons.keys() - assignments.keys():
        raise ValueError(f"Incomplete ORCID reference coverage for {block!r}: missing {len(missing)} assignments")
    return {
        "block": normalize_block_key(block),
        "role": role,
        "reference": reference.stats,
        "repeated": (score_assignments(reference.repeated, assignments, eps) if reference.repeated else None),
        "with_singletons": score_assignments(reference.with_singletons, assignments, eps),
    }


def main(argv: list[str] | None = None) -> int:
    """Score stored assignments against a frozen-role reference."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--identity-evidence", type=Path)
    parser.add_argument("--block-role-assignments", type=Path, required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--arrow-dir", type=Path, required=True)
    parser.add_argument("--assignments-json", type=Path, required=True, help="Map signature IDs to predicted clusters.")
    parser.add_argument("--external-labels", type=Path)
    parser.add_argument("--eps", type=float, required=True)
    args = parser.parse_args(argv)
    assignments = json.loads(args.assignments_json.read_text(encoding="utf-8"))
    if not isinstance(assignments, dict) or any(
        not key or not isinstance(value, str) or not value for key, value in assignments.items()
    ):
        raise ValueError("Expected a JSON object mapping signature IDs to nonempty cluster IDs")
    with ArrowDataset.open(args.arrow_dir) as arrow:
        report = score_block_role(
            arrow,
            args.block,
            roles_path=args.block_role_assignments,
            role=args.role,
            assignments=assignments,
            eps=args.eps,
            identity_evidence=args.identity_evidence,
            external_labels=(
                load_external_reference_labels(args.external_labels, dataset=args.block)
                if args.external_labels
                else None
            ),
        )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
