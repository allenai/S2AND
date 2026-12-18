"""Build, validate, and featurize production-distribution main-head supervision (B sparse Gold + L judged pairs).

Repeatable S2AND 1.5 main-head supervision procedure:
- Keep ``Clean7``, ``Current Aug``, and the ``nameless`` head untouched.
- Read ONLY the first-class ``pairwise_fit`` role from frozen ``BlockRoles`` through
  ``IdentityLedger`` (disjoint from ``fit_pool`` linker blocks, ``pairwise_validation_blocks``,
  and all calibration/evaluation roles).
- Build ``B`` (exact-first sparse-view Gold ORCID pairs) and ``L`` (clean direct judged pairs)
  using positive ``fit_ok`` ledger eligibility and evidence-bound Arrow dataset directories.
- Re-calibrate linker gates and global ``EPS`` on each fresh export rather than freezing constants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and._atomic_io import write_fresh_json  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_inputs import (  # noqa: E402
    RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS,
    ArrowDataset,
    build_arrow_artifact_manifest,
    write_arrow_artifact_manifest,
)
from s2and.arrow_tables import write_arrow_ipc_table, write_raw_arrow_batch_lookup_indexes  # noqa: E402
from s2and.feature_port import build_verified_rust_featurizer, featurize_pairs_with_rust  # noqa: E402
from s2and.featurizer import DEFAULT_FEATURE_GROUPS, FeaturizationInfo  # noqa: E402
from s2and.incremental_linking.contracts import canonical_json_digest  # noqa: E402
from s2and.production_bundle_contract import PAIRWISE_FEATURE_CONTRACT_VERSION  # noqa: E402
from s2and.production_training_contract import (  # noqa: E402
    ProductionArtifactAuthority,
    load_packaged_artifact_authority,
)
from s2and.text import canonicalize_name_parts, normalize_orcid  # noqa: E402
from scripts.common.block_roles import PAIRWISE_FIT_ROLE, load_block_roles, normalize_block_key  # noqa: E402
from scripts.common.identity_ledger import (  # noqa: E402
    gate_veto_identities,
    load_identity_ledger,
)
from scripts.common.orcid_references import EXCLUDED_ORCID_GROUPS  # noqa: E402

MAIN_EXTRA_FORMAT_VERSION = 1
DEFAULT_SPARSE_VIEW_SEED = 20261214
DEFAULT_MAX_PER_IDENTITY_PAIR = 3
DEFAULT_MAX_PER_ORCID = 50
DEFAULT_MAX_PER_ORIGIN_CELL = 1500
DEFAULT_SOLO_FRACTION = 0.55


@dataclass(frozen=True, slots=True)
class LoadedExtraMainTrain:
    """Validated extra training rows appended exclusively to the main pairwise head."""

    manifest_path: Path
    manifest_sha256: str
    npz_path: Path
    npz_sha256: str
    feature_names: tuple[str, ...]
    name_counts_manifest_sha256: str
    rows: int
    positives: int
    negatives: int
    sources: dict[str, Any]

    def load_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Load and re-check the bound NPZ arrays."""
        if sha256_file(self.npz_path) != self.npz_sha256:
            raise ValueError(f"Extra main training NPZ digest mismatch: {self.npz_path}")
        with np.load(self.npz_path, allow_pickle=False) as payload:
            if not {"X", "y"} <= set(payload.files):
                raise ValueError(f"Extra main training NPZ must contain 'X' and 'y': {self.npz_path}")
            features = np.asarray(payload["X"])
            labels = np.asarray(payload["y"])
        _validate_extra_arrays(features, labels, expected_cols=len(self.feature_names), expected_rows=self.rows)
        return features, labels


@dataclass(frozen=True, slots=True)
class PairwiseFitContext:
    """Ledger-verified block, dataset, eligibility, and Gold-ORCID context for ``pairwise_fit``."""

    allowed_blocks: frozenset[str]
    forbidden_blocks: frozenset[str]
    block_dirs: dict[str, Path]
    eligible_by_block: dict[str, set[str]]
    scored_by_block: dict[str, dict[str, str]]
    origin_by_block: dict[str, str]
    forbidden_orcids: frozenset[str]
    provenance: dict[str, Any]


def _normalize_orcid_strict(value: object) -> str:
    """Normalize one ORCID string to canonical hyphenated form or raise ``ValueError``."""
    normalized = normalize_orcid(value)
    if normalized is None:
        raise ValueError(f"Invalid ORCID value: {value!r}")
    return normalized


def _origin_from_stratum(stratum: str) -> str:
    """Extract bare surname origin from either ``size|origin`` intake strata or plain origin names."""
    text = str(stratum).strip()
    return text.rpartition("|")[2].strip() if "|" in text else text


def _seeded_digest(seed: int, *parts: object) -> bytes:
    payload = "|".join(str(part) for part in (seed, *parts)).encode("utf-8")
    return hashlib.sha256(payload).digest()


def should_strip_coauthors(
    signature_id: str,
    *,
    seed: int = DEFAULT_SPARSE_VIEW_SEED,
    solo_fraction: float = DEFAULT_SOLO_FRACTION,
) -> bool:
    """Deterministically decide whether a signature's sparse view strips coauthors."""
    if not 0.0 <= solo_fraction <= 1.0:
        raise ValueError(f"solo_fraction must be in [0, 1], got {solo_fraction}")
    threshold = round(solo_fraction * 10_000)
    digest = _seeded_digest(seed, "solo", signature_id)
    return int.from_bytes(digest, "big") * 10_000 < threshold * (1 << 256)


def load_pairwise_fit_context(
    block_roles_path: Path,
    identity_evidence_path: Path,
) -> PairwiseFitContext:
    """Bind ``pairwise_fit`` blocks, datasets, ``fit_ok`` eligibility, and Gold ORCIDs to ``IdentityLedger``."""
    roles_obj = load_block_roles(block_roles_path)
    ledger = load_identity_ledger(identity_evidence_path, roles_obj)
    evidence = ledger.evidence

    allowed_blocks = frozenset(ledger.role_blocks(PAIRWISE_FIT_ROLE))
    forbidden_blocks = frozenset(set(roles_obj.block_to_role) - allowed_blocks)
    forbidden_orcids_mut: set[str] = set(EXCLUDED_ORCID_GROUPS)
    for block in forbidden_blocks:
        forbidden_orcids_mut.update(_normalize_orcid_strict(oid) for oid in roles_obj.block_orcids.get(block, ()))
        forbidden_orcids_mut.update(_normalize_orcid_strict(oid) for oid in roles_obj.gate_block_orcids.get(block, ()))
    forbidden_orcids = frozenset(forbidden_orcids_mut)

    block_dirs = evidence.dataset_dirs(sorted(allowed_blocks))
    origins = {
        b: _origin_from_stratum(roles_obj.block_strata[b])
        for b in allowed_blocks
        if roles_obj.block_strata.get(b) and _origin_from_stratum(roles_obj.block_strata[b])
    }
    missing_origins = sorted(allowed_blocks - set(origins))
    if missing_origins:
        raise ValueError(
            f"pairwise_fit blocks missing surname origin in BlockRoles.block_strata: {missing_origins[:5]}"
        )

    eligible_by_block: dict[str, set[str]] = {}
    scored_by_block: dict[str, dict[str, str]] = {}
    total_signatures = 0
    eligible_signatures = 0
    ineligible_signatures = 0

    for block in sorted(allowed_blocks):
        view = ledger.for_block(block, dataset_dir=block_dirs[block])
        eligible: set[str] = set()
        scored: dict[str, str] = {}
        for sid, row in view.rows.items():
            total_signatures += 1
            elig = view.eligibility(sid)
            if elig.fit_ok and gate_veto_identities(row).isdisjoint(forbidden_orcids):
                eligible.add(sid)
                eligible_signatures += 1
                if elig.score_orcid is not None:
                    scored[sid] = _normalize_orcid_strict(elig.score_orcid)
            else:
                ineligible_signatures += 1
        eligible_by_block[block] = eligible
        scored_by_block[block] = scored

    provenance: dict[str, Any] = {
        "allowed_role": PAIRWISE_FIT_ROLE,
        "block_roles_sha256": roles_obj.sha256,
        "identity_evidence_sha256": evidence.sha256,
        "dataset_dirs_source": "identity_evidence",
        "origin_source": "block_roles_strata",
        "identity_eligibility": {
            "blocks_checked": len(eligible_by_block),
            "total_signatures": total_signatures,
            "eligible_signatures": eligible_signatures,
            "ineligible_signatures": ineligible_signatures,
        },
    }
    return PairwiseFitContext(
        allowed_blocks=allowed_blocks,
        forbidden_blocks=forbidden_blocks,
        block_dirs=block_dirs,
        eligible_by_block=eligible_by_block,
        scored_by_block=scored_by_block,
        origin_by_block=origins,
        forbidden_orcids=forbidden_orcids,
        provenance=provenance,
    )


def load_direct_case_records(
    case_links_parquet: Path,
    cases_parquet: Path,
    *,
    allowed_blocks: AbstractSet[str] | None = None,
    allowed_sources: AbstractSet[str] | None = None,
    tracks_parquet: Path | None = None,
    require_stratum: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Join snapshot ``case-links.parquet`` with master ``cases.parquet`` for clean direct pairs."""
    links_tbl = pq.read_table(
        case_links_parquet,
        columns=["block", "ids", "kind", "source", "reference", "shifted"],
        use_threads=False,
    )
    has_case_stratum = "stratum" in set(pq.read_schema(cases_parquet).names)
    if require_stratum and not has_case_stratum and tracks_parquet is None:
        raise ValueError(f"--excluded-stratum requires a 'stratum' column in {cases_parquet} or --tracks-parquet")
    case_columns = ["block", "ids", "kind", "source", "reference", "answer", "study"]
    if has_case_stratum:
        case_columns.append("stratum")
    cases_tbl = pq.read_table(cases_parquet, columns=case_columns, use_threads=False)

    cases_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in cases_tbl.to_pylist():
        if row.get("kind") != "direct":
            continue
        src = str(row.get("source") or "")
        if allowed_sources is not None and src not in allowed_sources:
            continue
        cases_by_key[(src, str(row.get("reference") or ""))] = row

    tracks_by_pair: dict[tuple[str, str, str], tuple[str, str]] = {}
    if tracks_parquet is not None:
        track_tbl = pq.read_table(
            tracks_parquet,
            columns=["block", "left_id", "right_id", "track", "stratum", "verdict"],
            use_threads=False,
        )
        for row in track_tbl.to_pylist():
            if row.get("verdict") not in ("same", "different"):
                continue
            block = normalize_block_key(row.get("block"))
            left_id, right_id = sorted((str(row["left_id"]), str(row["right_id"])))
            tracks_by_pair[(block, left_id, right_id)] = (
                str(row.get("track") or ""),
                str(row.get("stratum") or ""),
            )

    counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    for link in links_tbl.to_pylist():
        counts["links_scanned"] += 1
        if link.get("kind") != "direct":
            counts["non_direct_links"] += 1
            continue
        src = str(link.get("source") or "")
        if allowed_sources is not None and src not in allowed_sources:
            counts["excluded_source_links"] += 1
            continue
        block = normalize_block_key(link.get("block"))
        if allowed_blocks is not None and block not in allowed_blocks:
            counts["outside_block_links"] += 1
            continue
        if bool(link.get("shifted")):
            counts["shifted_links_dropped"] += 1
            continue
        ref = str(link.get("reference") or "")
        case = cases_by_key.get((src, ref))
        if case is None:
            counts["unmatched_case_links"] += 1
            continue
        if normalize_block_key(case.get("block")) != block:
            counts["mismatched_block_links"] += 1
            continue
        link_ids = list(link.get("ids") or ())
        case_ids = list(case.get("ids") or ())
        if len(link_ids) != 2 or link_ids != case_ids:
            counts["mismatched_ids_links"] += 1
            continue
        left_id, right_id = sorted((str(link_ids[0]), str(link_ids[1])))
        track = None
        stratum = case.get("stratum")
        if (block, left_id, right_id) in tracks_by_pair:
            track, track_stratum = tracks_by_pair[(block, left_id, right_id)]
            if track_stratum:
                stratum = track_stratum
        records.append(
            {
                "block": block,
                "ids": [left_id, right_id],
                "kind": "direct",
                "answer": case.get("answer"),
                "study": case.get("study"),
                "source": src,
                "stratum": stratum,
                "track": track,
                "reference": ref,
            }
        )
    counts["records_kept"] = len(records)
    return records, dict(sorted(counts.items()))


def deduplicate_b_and_l_pairs(
    b_rows: Sequence[Mapping[str, Any]],
    l_rows: Sequence[Mapping[str, Any]],
    *,
    excluded_keys: AbstractSet[tuple[str, str, str]] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Deduplicate ``B`` and ``L`` pairs and drop both sides of any internal or cross-source conflict."""
    normalized_excluded = {
        (normalize_block_key(block_raw), *sorted((str(left_raw), str(right_raw))))
        for block_raw, left_raw, right_raw in excluded_keys
    }

    b_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    b_order: list[tuple[str, str, str]] = []
    b_conflicts: set[tuple[str, str, str]] = set()
    cross_conflicts: set[tuple[str, str, str]] = set()
    b_internal_dups = 0
    for row in b_rows:
        block = normalize_block_key(str(row["block"]))
        left_id, right_id = sorted((str(row["left_id"]), str(row["right_id"])))
        key = (block, left_id, right_id)
        if key in normalized_excluded:
            cross_conflicts.add(key)
            continue
        label = int(row["label"])
        if key in b_by_key:
            if b_by_key[key]["label"] != label:
                b_conflicts.add(key)
            else:
                b_internal_dups += 1
            continue
        b_order.append(key)
        b_by_key[key] = {**dict(row), "block": block, "left_id": left_id, "right_id": right_id, "label": label}
    for key in b_conflicts:
        b_by_key.pop(key, None)

    l_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    l_order: list[tuple[str, str, str]] = []
    l_conflicts: set[tuple[str, str, str]] = set()
    l_internal_dups = 0
    cross_dups = 0
    for row in l_rows:
        block = normalize_block_key(str(row["block"]))
        left_id, right_id = sorted((str(row["left_id"]), str(row["right_id"])))
        key = (block, left_id, right_id)
        label = int(row["label"])
        if key in normalized_excluded or key in b_conflicts or key in cross_conflicts:
            continue
        if key in b_by_key:
            if b_by_key[key]["label"] != label:
                cross_conflicts.add(key)
                b_by_key.pop(key, None)
            else:
                cross_dups += 1
            continue
        if key in l_by_key:
            if l_by_key[key]["label"] != label:
                l_conflicts.add(key)
            else:
                l_internal_dups += 1
            continue
        l_order.append(key)
        l_by_key[key] = {**dict(row), "block": block, "left_id": left_id, "right_id": right_id, "label": label}
    for key in l_conflicts:
        l_by_key.pop(key, None)

    b_clean = [b_by_key[key] for key in b_order if key in b_by_key]
    l_clean = [l_by_key[key] for key in l_order if key in l_by_key]
    stats = {
        "b_internal_duplicates_dropped": b_internal_dups,
        "b_internal_conflicts_dropped": len(b_conflicts),
        "l_internal_duplicates_dropped": l_internal_dups,
        "l_internal_conflicts_dropped": len(l_conflicts),
        "cross_source_duplicates_dropped": cross_dups,
        "cross_source_conflicts_dropped": len(cross_conflicts),
    }
    return b_clean, l_clean, stats


def given_name_relation(
    first_a: str,
    first_b: str,
    *,
    aliases: AbstractSet[tuple[str, str]],
) -> str:
    """Classify the compatibility between two canonicalized given names."""
    if not first_a or not first_b:
        return "missing"
    tokens_a, tokens_b = first_a.split(), first_b.split()
    if min(len(tokens_a[0]), len(tokens_b[0])) <= 1:
        return "initial"
    if first_a == first_b:
        return "exact"
    if (first_a, first_b) in aliases or (first_b, first_a) in aliases:
        return "alias"
    if not all(
        left.startswith(right) or right.startswith(left) for left, right in zip(tokens_a, tokens_b, strict=False)
    ):
        return "incompatible"
    if tokens_a[0] == tokens_b[0]:
        return "token_extension"
    return "prefix_short" if min(len(tokens_a[0]), len(tokens_b[0])) <= 3 else "prefix_long"


def _read_arrow_table(
    path: Path,
    *,
    columns: Sequence[str] | None = None,
    key_column: str | None = None,
    allowed_values: AbstractSet[str] | None = None,
) -> pa.Table:
    with pa.memory_map(str(path), "r") as handle:
        table = ipc.open_file(handle).read_all()
    if columns is not None:
        table = table.select(list(columns))
    if key_column is not None and allowed_values is not None:
        value_set = pa.array(sorted(allowed_values), type=table.schema.field(key_column).type)
        table = table.filter(cast(Any, pc).is_in(table[key_column], value_set=value_set))
    return table


def _canonical_parts(row: Mapping[str, Any]) -> tuple[str, str, str]:
    parsed = canonicalize_name_parts(row.get("author_first"), row.get("author_middle"), row.get("author_last"))
    return parsed.first or "", parsed.middle or "", parsed.last or ""


def _label_stats(labels: Sequence[int] | np.ndarray) -> dict[str, Any]:
    total = int(len(labels))
    positives = int(np.sum(np.asarray(labels, dtype=np.int64) == 1))
    return {
        "rows": total,
        "positives": positives,
        "negatives": total - positives,
        "positive_rate": (positives / total) if total else 0.0,
    }


def sample_sparse_gold_pairs(
    block_dirs: Mapping[str, Path],
    *,
    allowed_blocks: AbstractSet[str],
    scored_orcids_by_block: Mapping[str, Mapping[str, str]],
    origin_by_block: Mapping[str, str],
    forbidden_orcids: AbstractSet[str],
    aliases: AbstractSet[tuple[str, str]],
    seed: int = DEFAULT_SPARSE_VIEW_SEED,
    max_per_identity_pair: int = DEFAULT_MAX_PER_IDENTITY_PAIR,
    max_per_orcid: int = DEFAULT_MAX_PER_ORCID,
    max_per_origin_cell: int = DEFAULT_MAX_PER_ORIGIN_CELL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample exact-first ``B`` Gold ORCID pairs from ``pairwise_fit`` blocks under shared A+B caps.

    Compatible non-exact given-name pairs (``A``, e.g., aliases/prefixes) consume per-identity-pair
    and per-ORCID caps ahead of exact-name ``B`` pairs before being filtered out, preserving the
    rehearsed shared A+B sampling budget.
    """
    permitted_blocks = {normalize_block_key(block) for block in allowed_blocks}
    normalized_scored = {
        normalize_block_key(block): {str(sid): _normalize_orcid_strict(oid) for sid, oid in mapping.items()}
        for block, mapping in scored_orcids_by_block.items()
    }
    outside = set(normalized_scored) - permitted_blocks
    if outside:
        raise ValueError(f"Sparse Gold sampling received blocks outside allowed fit blocks: {sorted(outside)[:5]}")
    normalized_forbidden = {_normalize_orcid_strict(oid) for oid in forbidden_orcids} | set(EXCLUDED_ORCID_GROUPS)
    allowed_orcids: set[str] = set().union(*(mapping.values() for mapping in normalized_scored.values()))
    leaked_orcids = allowed_orcids & normalized_forbidden
    if leaked_orcids:
        raise ValueError(f"Sparse Gold sampling detected {len(leaked_orcids)} forbidden ORCID(s)")

    tops: dict[tuple[str, tuple[str, str]], list[tuple[tuple[int, bytes], dict[str, Any]]]] = defaultdict(list)

    for block in sorted(normalized_scored):
        scored_map = normalized_scored[block]
        if not scored_map:
            continue
        if block not in origin_by_block:
            raise ValueError(f"Missing surname origin for allowed block {block!r}")
        if block not in block_dirs:
            raise ValueError(f"Block {block!r} missing from authoritative block_dirs")
        origin = origin_by_block[block]
        block_dir = block_dirs[block]
        sig_rows = _read_arrow_table(
            block_dir / "signatures.arrow",
            key_column="signature_id",
            allowed_values=set(scored_map),
        ).to_pylist()
        if len(sig_rows) != len(scored_map):
            raise ValueError(
                f"Block {block!r} signature lookup mismatch: expected {len(scored_map)}, found {len(sig_rows)}"
            )
        paper_langs = _read_arrow_table(
            block_dir / "papers.arrow",
            columns=("paper_id", "predicted_language"),
        ).to_pylist()
        languages = {row["paper_id"]: row["predicted_language"] for row in paper_langs}
        by_name: dict[tuple[str, str], list[tuple[str, str, bool]]] = defaultdict(list)
        for sig in sig_rows:
            sid = str(sig["signature_id"])
            orcid = scored_map[sid]
            first, _, last = _canonical_parts(sig)
            if not last or given_name_relation(first, first, aliases=aliases) != "exact":
                continue
            lang = languages.get(sig["paper_id"])
            by_name[(last, first)].append((sid, orcid, bool(lang and lang not in ("en", "un"))))

        for (last_a, first_a), (last_b, first_b) in combinations_with_replacement(sorted(by_name), 2):
            if last_a != last_b:
                continue
            rel = given_name_relation(first_a, first_b, aliases=aliases)
            if rel == "incompatible":
                continue
            kind = "B" if rel == "exact" else "A"
            pair_iter = (
                combinations(by_name[(last_a, first_a)], 2)
                if first_a == first_b
                else product(by_name[(last_a, first_a)], by_name[(last_b, first_b)])
            )
            for (sid_i, orcid_i, non_en_i), (sid_j, orcid_j, non_en_j) in pair_iter:
                label = int(orcid_i == orcid_j)
                left_id, right_id = (sid_i, sid_j) if sid_i < sid_j else (sid_j, sid_i)
                native_non_english = non_en_i or non_en_j
                rank = (
                    int(kind == "B" and not native_non_english),
                    _seeded_digest(seed, kind, block, left_id, right_id),
                )
                ident = (orcid_i, orcid_j) if orcid_i <= orcid_j else (orcid_j, orcid_i)
                bucket = tops[(kind, ident)]
                if len(bucket) == max_per_identity_pair and rank >= bucket[-1][0]:
                    continue
                row = {
                    "dataset": kind,
                    "name_class": rel,
                    "origin": origin,
                    "block": block,
                    "left_id": left_id,
                    "right_id": right_id,
                    "label": label,
                    "non_english": native_non_english,
                }
                bucket.append((rank, row))
                bucket.sort(key=lambda item: item[0])
                del bucket[max_per_identity_pair:]

    ordered_pool: list[tuple[tuple[int, bytes], tuple[str, str], dict[str, Any]]] = []
    for kind in ("A", "B"):
        pool = [
            (rank, ident, row)
            for (bucket_kind, ident), items in tops.items()
            if bucket_kind == kind
            for rank, row in items
        ]
        pool.sort(key=lambda item: (-item[2]["label"] if kind == "A" else 0, item[0]))
        ordered_pool.extend(pool)

    identity_pair_counts: Counter[tuple[str, str]] = Counter()
    orcid_counts: Counter[str] = Counter()
    cell_counts: Counter[tuple[str, str]] = Counter()
    selected: list[dict[str, Any]] = []
    for _, ident, row in ordered_pool:
        cell = (row["origin"], row["name_class"])
        if (
            identity_pair_counts[ident] >= max_per_identity_pair
            or any(orcid_counts[oid] >= max_per_orcid for oid in ident)
            or cell_counts[cell] >= max_per_origin_cell
        ):
            continue
        selected.append(row)
        cell_counts[cell] += 1
        identity_pair_counts[ident] += 1
        orcid_counts.update(set(ident))

    selected.sort(key=lambda r: (r["dataset"], r["block"], _seeded_digest(seed, "order", r["left_id"], r["right_id"])))
    b_rows = [row for row in selected if row["dataset"] == "B"]
    summary = {
        "seed": int(seed),
        "blocks_used": len({row["block"] for row in b_rows}),
        "non_english_rows": sum(1 for row in b_rows if row["non_english"]),
        "caps": {
            "max_per_identity_pair": max_per_identity_pair,
            "max_per_orcid": max_per_orcid,
            "max_per_origin_cell": max_per_origin_cell,
        },
        **_label_stats([row["label"] for row in b_rows]),
    }
    return b_rows, summary


def filter_judged_direct_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    allowed_blocks: AbstractSet[str],
    allowed_sources: AbstractSet[str] | None = None,
    excluded_strata: AbstractSet[str] = frozenset(),
    allowed_tracks: AbstractSet[str] | None = None,
    track_filtered_sources: AbstractSet[str] | None = None,
    forbidden_blocks: AbstractSet[str] = frozenset(),
    eligible_signatures_by_block: Mapping[str, AbstractSet[str]] | None = None,
    conflicting_keys_out: set[tuple[str, str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter direct judged pairs (``L``) to leakage-free ``pairwise_fit`` blocks and eligible signatures."""
    permitted_blocks = {normalize_block_key(block) for block in allowed_blocks}
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    conflicts: set[tuple[str, str, str]] = set()
    skipped: Counter[str] = Counter()

    for record in records:
        if record.get("study") == "anchor_v1":
            skipped["anchor_v1"] += 1
            continue
        if record.get("kind", "direct") != "direct":
            skipped["non_direct"] += 1
            continue
        source = record.get("source")
        if allowed_sources is not None and source not in allowed_sources:
            skipped["excluded_source"] += 1
            continue
        if allowed_tracks is not None and (track_filtered_sources is None or source in track_filtered_sources):
            if record.get("track") not in allowed_tracks:
                skipped["excluded_track"] += 1
                continue
        answer = record.get("answer")
        if answer not in ("same", "different"):
            skipped["non_decisive_answer"] += 1
            continue
        block = normalize_block_key(str(record["block"]))
        if block in forbidden_blocks:
            skipped["forbidden_block"] += 1
            continue
        if block not in permitted_blocks:
            skipped["outside_allowed_blocks"] += 1
            continue
        if excluded_strata:
            stratum = record.get("stratum")
            if stratum is None or not str(stratum).strip():
                raise ValueError(
                    "Cannot apply excluded_strata filter to record with missing stratum "
                    f"(block={block!r}, source={source!r}, reference={record.get('reference')!r})"
                )
            if stratum in excluded_strata:
                skipped["excluded_stratum"] += 1
                continue
        if "ids" in record and record["ids"] is not None:
            raw_ids = list(record["ids"])
            if len(raw_ids) != 2:
                skipped["invalid_pair"] += 1
                continue
            sid_a, sid_b = str(raw_ids[0]), str(raw_ids[1])
        else:
            sid_a, sid_b = str(record["left_id"]), str(record["right_id"])
        if not sid_a or not sid_b or sid_a == sid_b:
            skipped["invalid_pair"] += 1
            continue
        if eligible_signatures_by_block is not None:
            eligible_in_block = eligible_signatures_by_block.get(block)
            if eligible_in_block is None or sid_a not in eligible_in_block or sid_b not in eligible_in_block:
                skipped["ineligible_or_unknown_signature"] += 1
                continue

        left_id, right_id = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
        key = (block, left_id, right_id)
        label = int(answer == "same")
        if key in deduped:
            if deduped[key]["label"] != label:
                conflicts.add(key)
            continue
        deduped[key] = {
            "block": block,
            "left_id": left_id,
            "right_id": right_id,
            "label": label,
            "source": source,
            "stratum": record.get("stratum"),
            "track": record.get("track"),
        }

    for key in conflicts:
        deduped.pop(key, None)
    if conflicting_keys_out is not None:
        conflicting_keys_out.update(conflicts)

    clean_rows = [deduped[key] for key in sorted(deduped)]
    summary = {
        "blocks_used": len({row["block"] for row in clean_rows}),
        "conflicts_dropped": len(conflicts),
        "skipped": dict(sorted(skipped.items())),
        **_label_stats([row["label"] for row in clean_rows]),
    }
    return clean_rows, summary


def write_sparse_gold_arrow_view(
    source_dir: Path,
    target_dir: Path,
    signature_ids: AbstractSet[str],
    *,
    name_counts_index: Path,
    seed: int = DEFAULT_SPARSE_VIEW_SEED,
    solo_fraction: float = DEFAULT_SOLO_FRACTION,
) -> tuple[Path, int]:
    """Write a Contract-4 sparse Arrow view for ``signature_ids`` in one block."""
    sig_table = _read_arrow_table(
        source_dir / "signatures.arrow",
        key_column="signature_id",
        allowed_values=signature_ids,
    )
    sigs = sig_table.to_pylist()
    if len(sigs) != len(signature_ids):
        raise ValueError(
            f"Sparse view signature lookup mismatch in {source_dir}: expected {len(signature_ids)}, found {len(sigs)}"
        )
    paper_ids = {str(row["paper_id"]) for row in sigs}
    papers_table = _read_arrow_table(source_dir / "papers.arrow", key_column="paper_id", allowed_values=paper_ids)
    authors_table = _read_arrow_table(
        source_dir / "paper_authors.arrow", key_column="paper_id", allowed_values=paper_ids
    )
    specter_table = _read_arrow_table(source_dir / "specter.arrow", key_column="paper_id", allowed_values=paper_ids)

    papers_by_id: dict[str, dict[str, Any]] = {str(row["paper_id"]): row for row in papers_table.to_pylist()}
    authors_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in authors_table.to_pylist():
        authors_by_paper[str(row["paper_id"])].append(row)
    specter_index = {str(pid): idx for idx, pid in enumerate(specter_table["paper_id"].to_pylist())}

    has_source_author_ids = "source_author_ids" in sig_table.schema.names
    unique_papers = len(paper_ids) == len(sigs)

    masked_sigs: list[dict[str, Any]] = []
    masked_papers: list[dict[str, Any]] = []
    masked_authors: list[dict[str, Any]] = []
    specter_take_indices: list[int] = []
    specter_new_paper_ids: list[str] = []
    solo_count = 0

    for sig in sigs:
        sid = str(sig["signature_id"])
        pid = str(sig["paper_id"])
        pos = int(sig["author_position"])
        view_pid = pid if unique_papers else f"view_{sid}"

        new_sig = dict(sig)
        new_sig["author_affiliations"] = []
        new_sig["author_orcid"] = None
        new_sig["author_email"] = None
        if has_source_author_ids:
            new_sig["source_author_ids"] = None
        new_sig["paper_id"] = view_pid

        paper_row = dict(papers_by_id[pid])
        paper_row["paper_id"] = view_pid
        paper_row["venue"] = None
        paper_row["journal_name"] = None
        masked_papers.append(paper_row)

        drop_coauthors = should_strip_coauthors(sid, seed=seed, solo_fraction=solo_fraction)
        paper_author_rows = [
            dict(author_row, paper_id=view_pid)
            for author_row in authors_by_paper[pid]
            if not drop_coauthors or int(author_row["position"]) == pos
        ]
        if drop_coauthors:
            if len(paper_author_rows) != 1:
                raise ValueError(f"Expected exactly 1 author row at position {pos} for {sid} in {source_dir}")
            paper_author_rows[0]["position"] = 0
            new_sig["author_position"] = 0
            solo_count += 1
        elif not any(int(author_row["position"]) == pos for author_row in paper_author_rows):
            raise ValueError(f"Missing author position {pos} in paper_authors for {sid} in {source_dir}")

        masked_sigs.append(new_sig)
        masked_authors.extend(paper_author_rows)
        if pid in specter_index:
            specter_take_indices.append(specter_index[pid])
            specter_new_paper_ids.append(view_pid)

    masked_specter = specter_table.take(pa.array(specter_take_indices, type=pa.int64()))
    paper_id_col = specter_table.schema.get_field_index("paper_id")
    masked_specter = masked_specter.set_column(
        paper_id_col,
        specter_table.schema.field(paper_id_col),
        pa.array(specter_new_paper_ids, type=pa.string()),
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "signatures": pa.Table.from_pylist(masked_sigs, schema=sig_table.schema),
        "papers": pa.Table.from_pylist(masked_papers, schema=papers_table.schema),
        "paper_authors": pa.Table.from_pylist(masked_authors, schema=authors_table.schema),
        "specter": masked_specter,
    }
    paths = {
        name: write_arrow_ipc_table(
            table,
            target_dir / f"{name}.arrow",
            max_record_batch_rows=RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS[name],
        )
        for name, table in tables.items()
    }
    paths, _ = write_raw_arrow_batch_lookup_indexes(paths, target_dir, durable=False)
    paths["name_counts_index"] = str(name_counts_index.resolve())
    write_arrow_artifact_manifest(build_arrow_artifact_manifest(paths, target_dir), target_dir)
    return target_dir, solo_count


def featurize_main_pairs(
    dataset_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    authority: ProductionArtifactAuthority,
    n_jobs: int,
    total_ram_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize ``(left_id, right_id, label)`` pairs for the Contract-4 main head only."""
    featurizer_info = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
    if not rows:
        return np.empty((0, len(featurizer_info.get_feature_names())), dtype=np.float32), np.empty(0, dtype=np.int8)
    pairs = [(str(row["left_id"]), str(row["right_id"]), int(row["label"])) for row in rows]
    signature_ids = {sid for left, right, _ in pairs for sid in (left, right)}
    with ArrowDataset.open(dataset_dir, require_specter=True, require_name_counts_index=True) as arrow_dataset:
        selected = SimpleNamespace(
            name=dataset_dir.name,
            signatures=signature_ids,
            arrow_dataset=arrow_dataset,
            name_tuples=authority.name_tuples.pairs,
            use_orcid_id=False,
        )
        rust_featurizer = build_verified_rust_featurizer(
            cast(Any, selected),
            arrow_dataset,
            signature_ids=signature_ids,
            name_counts_manifest_sha256=authority.hashes["name_counts_manifest_sha256"],
            num_threads=n_jobs,
        )
        features, labels, _ = featurize_pairs_with_rust(
            rust_featurizer,
            pairs,
            featurizer_info,
            nameless_featurizer_info=None,
            n_jobs=n_jobs,
            total_ram_bytes=total_ram_bytes,
        )
    return np.asarray(features), np.asarray(labels)


def _staging_parent(name_counts_index: Path, temp_dir: Path | None) -> Path | None:
    """Choose a staging parent on the index's drive; ``None`` keeps the system temp directory.

    A sparse view's manifest names the index by a relative path, which cannot cross Windows drives.
    """
    index = name_counts_index.resolve()
    if temp_dir is not None and temp_dir.resolve().drive.lower() == index.drive.lower():
        temp_dir.resolve().mkdir(parents=True, exist_ok=True)
        return temp_dir.resolve()
    if Path(tempfile.gettempdir()).resolve().drive.lower() != index.drive.lower():
        return index.parent
    return None


def featurize_block_pairs(
    block_dirs: Mapping[str, Path],
    rows: Sequence[Mapping[str, Any]],
    *,
    authority: ProductionArtifactAuthority,
    name_counts_index: Path,
    n_jobs: int,
    sparse_view: bool,
    seed: int = DEFAULT_SPARSE_VIEW_SEED,
    solo_fraction: float = DEFAULT_SOLO_FRACTION,
    total_ram_bytes: int | None = None,
    temp_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Featurize per-block pairs (either sparse-view ``B`` or real-paper ``L``) for ``main``."""
    featurizer_info = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
    if not rows:
        empty_x = np.empty((0, len(featurizer_info.get_feature_names())), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.int8)
        return empty_x, empty_y, {"rows": 0, "positives": 0, "negatives": 0, "positive_rate": 0.0}

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["block"])].append(row)

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    block_manifest_digests: dict[str, str] = {}
    total_unique_sigs = 0
    total_solo_sigs = 0

    with tempfile.TemporaryDirectory(
        prefix="s2and_prod_sup_", dir=_staging_parent(name_counts_index, temp_dir)
    ) as tmp_raw:
        tmp_root = Path(tmp_raw)
        for block, block_rows in grouped.items():
            if block not in block_dirs:
                raise ValueError(f"Block {block!r} is missing from authoritative block_dirs")
            src_dir = block_dirs[block]
            manifest_file = src_dir / "manifest.json"
            if manifest_file.is_file():
                block_manifest_digests[block] = sha256_file(manifest_file)
            if sparse_view:
                sig_ids = {str(row[col]) for row in block_rows for col in ("left_id", "right_id")}
                view_dir, solo_count = write_sparse_gold_arrow_view(
                    src_dir,
                    tmp_root / block.replace(" ", "_"),
                    sig_ids,
                    name_counts_index=name_counts_index,
                    seed=seed,
                    solo_fraction=solo_fraction,
                )
                total_unique_sigs += len(sig_ids)
                total_solo_sigs += solo_count
                eval_dir = view_dir
            else:
                eval_dir = src_dir
            bx, by = featurize_main_pairs(
                eval_dir,
                block_rows,
                authority=authority,
                n_jobs=n_jobs,
                total_ram_bytes=total_ram_bytes,
            )
            x_parts.append(bx)
            y_parts.append(by)

    features = np.concatenate(x_parts, axis=0)
    labels = np.concatenate(y_parts, axis=0)
    specter_idx = featurizer_info.get_feature_names().index("specter_cosine_sim")
    specter_nan = int(np.isnan(features[:, specter_idx]).sum())
    summary: dict[str, Any] = {
        **_label_stats(labels),
        "blocks": len(grouped),
        "sparse_view": sparse_view,
        "specter_nan_count": specter_nan,
        "specter_nan_share": specter_nan / len(labels),
        "input_manifests_sha256": canonical_json_digest(block_manifest_digests),
    }
    if sparse_view:
        summary.update(
            {
                "unique_signatures": total_unique_sigs,
                "solo_signatures": total_solo_sigs,
                "solo_fraction_actual": total_solo_sigs / total_unique_sigs if total_unique_sigs else 0.0,
            }
        )
    return features, labels, summary


def _validate_extra_arrays(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    expected_cols: int,
    expected_rows: int | None = None,
) -> None:
    if features.ndim != 2 or features.shape[1] != expected_cols:
        raise ValueError(f"Expected 2D main feature matrix with {expected_cols} columns, got shape {features.shape}")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError(f"Label shape {labels.shape} does not match feature rows {features.shape[0]}")
    if features.shape[0] <= 0:
        raise ValueError("Extra main training matrix must contain at least one row")
    if expected_rows is not None and features.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} extra rows, found {features.shape[0]}")
    if features.dtype.hasobject or labels.dtype.hasobject:
        raise TypeError("Extra main training arrays cannot have object dtype")
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError("Extra main training labels must be binary (0 or 1)")


def write_extra_main_train_bundle(
    output_dir: Path,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    name_counts_manifest_sha256: str,
    sources: Mapping[str, Any],
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write a digest-bound ``extra_main_train.npz`` + ``extra_main_train.json`` pair."""
    featurizer_info = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
    feature_names = featurizer_info.get_feature_names()
    _validate_extra_arrays(features, labels, expected_cols=len(feature_names))

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "extra_main_train.json"
    npz_name = "extra_main_train.npz"
    npz_path = output_dir / npz_name
    for target in (manifest_path, npz_path):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing extra main training output: {target}")
    np.savez(npz_path, X=np.asarray(features), y=np.asarray(labels))
    npz_digest = sha256_file(npz_path)

    specter_idx = feature_names.index("specter_cosine_sim")
    specter_nan = int(np.isnan(features[:, specter_idx]).sum())
    stats = _label_stats(labels)
    manifest: dict[str, Any] = {
        "format_version": MAIN_EXTRA_FORMAT_VERSION,
        "feature_contract_version": PAIRWISE_FEATURE_CONTRACT_VERSION,
        "head": "main",
        "nameless_untouched": True,
        "feature_names": list(feature_names),
        "name_counts_manifest_sha256": str(name_counts_manifest_sha256),
        "npz_path": npz_name,
        "npz_sha256": npz_digest,
        "specter_nan_count": specter_nan,
        "specter_nan_share": specter_nan / stats["rows"],
        **stats,
        "sources": dict(sources),
    }
    if provenance:
        manifest["provenance"] = dict(provenance)
    write_fresh_json(manifest_path, manifest)
    return manifest_path


def load_extra_main_train_bundle(
    manifest_path: Path,
    *,
    expected_feature_names: Sequence[str] | None = None,
    expected_name_counts_manifest_sha256: str | None = None,
) -> LoadedExtraMainTrain:
    """Validate an extra main-head training manifest and its NPZ digest."""
    resolved = Path(manifest_path).resolve()
    if not resolved.is_file():
        raise ValueError(f"Extra main training manifest not found: {resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Extra main training manifest must be a JSON object: {resolved}")
    if payload.get("format_version") != MAIN_EXTRA_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported extra main training format_version={payload.get('format_version')!r} in {resolved}"
        )
    if payload.get("feature_contract_version") != PAIRWISE_FEATURE_CONTRACT_VERSION:
        raise ValueError(
            f"Extra main training feature_contract_version={payload.get('feature_contract_version')!r} "
            f"does not match Contract {PAIRWISE_FEATURE_CONTRACT_VERSION}"
        )
    if payload.get("head") != "main" or payload.get("nameless_untouched") is not True:
        raise ValueError(f"Extra training bundle must target main only with nameless_untouched=true: {resolved}")

    feature_names = tuple(str(name) for name in payload.get("feature_names", ()))
    expected_names = tuple(
        expected_feature_names
        if expected_feature_names is not None
        else FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS)).get_feature_names()
    )
    if feature_names != expected_names:
        raise ValueError(f"Extra main training feature names do not match main head contract: {resolved}")

    index_digest = str(payload.get("name_counts_manifest_sha256", ""))
    if not index_digest:
        raise ValueError(f"Extra main training manifest lacks name_counts_manifest_sha256: {resolved}")
    if expected_name_counts_manifest_sha256 is not None and index_digest != expected_name_counts_manifest_sha256:
        raise ValueError(
            f"Extra main training name_counts_manifest_sha256 {index_digest!r} does not match "
            f"training index {expected_name_counts_manifest_sha256!r}"
        )

    npz_rel = payload.get("npz_path")
    npz_sha = str(payload.get("npz_sha256", ""))
    if not isinstance(npz_rel, str) or not npz_rel or not npz_sha:
        raise ValueError(f"Extra main training manifest lacks npz_path or npz_sha256: {resolved}")
    npz_path = (resolved.parent / npz_rel).resolve()
    if not npz_path.is_file() or sha256_file(npz_path) != npz_sha:
        raise ValueError(f"Extra main training NPZ missing or digest mismatch: {npz_path}")

    rows = int(payload["rows"])
    positives = int(payload["positives"])
    negatives = int(payload["negatives"])
    if rows <= 0 or positives < 0 or negatives < 0 or positives + negatives != rows:
        raise ValueError(f"Invalid row/label counts in extra main training manifest: {resolved}")

    return LoadedExtraMainTrain(
        manifest_path=resolved,
        manifest_sha256=sha256_file(resolved),
        npz_path=npz_path,
        npz_sha256=npz_sha,
        feature_names=feature_names,
        name_counts_manifest_sha256=index_digest,
        rows=rows,
        positives=positives,
        negatives=negatives,
        sources=dict(payload.get("sources", {})),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--block-role-assignments",
        "--block-roles-json",
        dest="block_roles_json",
        type=Path,
        required=True,
        help="Frozen BlockRoles assignments.json (reads only the first-class pairwise_fit role).",
    )
    parser.add_argument(
        "--identity-evidence",
        type=Path,
        required=True,
        help="Frozen identity evidence manifest.json (resolves dataset dirs, scored ORCIDs, and fit_ok eligibility).",
    )
    parser.add_argument("--name-counts-index-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-links-parquet", type=Path, default=None)
    parser.add_argument("--cases-parquet", type=Path, default=None)
    parser.add_argument(
        "--allowed-source",
        action="append",
        dest="allowed_sources",
        default=None,
        help="Allowed case source(s) for judged L pairs (repeatable; required when --cases-parquet is provided).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SPARSE_VIEW_SEED,
        help="Deterministic seed for B sampling and sparse-view masking.",
    )
    parser.add_argument("--n-jobs", type=int, required=True)
    parser.add_argument("--total-ram-bytes", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.n_jobs <= 0:
        raise SystemExit("--n-jobs must be positive")
    has_cases = args.cases_parquet is not None
    has_links = args.case_links_parquet is not None
    if has_cases != has_links:
        raise SystemExit("Pass both --case-links-parquet and --cases-parquet together to include L pairs")
    build_l = has_cases and has_links
    if build_l and not args.allowed_sources:
        raise SystemExit("Pass at least one --allowed-source when including --cases-parquet")

    planned_outputs = [
        args.output_dir / "extra_main_train.json",
        args.output_dir / "extra_main_train.npz",
        args.output_dir / "B.parquet",
        args.output_dir / "L.parquet",
    ]
    existing_outputs = [path.name for path in planned_outputs if path.exists()]
    if existing_outputs:
        raise SystemExit(f"Refusing to overwrite existing output(s) in {args.output_dir}: {existing_outputs}")

    ctx = load_pairwise_fit_context(args.block_roles_json, args.identity_evidence)
    provenance = dict(ctx.provenance)

    authority = load_packaged_artifact_authority(name_counts_index_root=args.name_counts_index_root)
    aliases: set[tuple[str, str]] = set()
    for left, right in authority.name_tuples.pairs:
        aliases.add((left, right))
        aliases.add((right, left))

    b_rows, sample_summary = sample_sparse_gold_pairs(
        ctx.block_dirs,
        allowed_blocks=ctx.allowed_blocks,
        scored_orcids_by_block=ctx.scored_by_block,
        origin_by_block=ctx.origin_by_block,
        forbidden_orcids=ctx.forbidden_orcids,
        aliases=aliases,
        seed=int(args.seed),
    )
    b_build_meta: dict[str, Any] = {"sampling": sample_summary}

    l_rows: list[dict[str, Any]] = []
    l_build_meta: dict[str, Any] = {}
    l_internal_conflicts: set[tuple[str, str, str]] = set()
    if build_l:
        assert args.case_links_parquet is not None and args.cases_parquet is not None
        allowed_sources = set(args.allowed_sources)
        raw_records, link_stats = load_direct_case_records(
            args.case_links_parquet,
            args.cases_parquet,
            allowed_blocks=ctx.allowed_blocks,
            allowed_sources=allowed_sources,
        )
        l_rows, filter_summary = filter_judged_direct_pairs(
            raw_records,
            allowed_blocks=ctx.allowed_blocks,
            allowed_sources=allowed_sources,
            forbidden_blocks=ctx.forbidden_blocks,
            eligible_signatures_by_block=ctx.eligible_by_block,
            conflicting_keys_out=l_internal_conflicts,
        )
        l_build_meta = {
            "direct_records": link_stats,
            "filtering": filter_summary,
            "filter_args": {"allowed_sources": sorted(allowed_sources)},
            "case_links_sha256": sha256_file(args.case_links_parquet),
            "cases_sha256": sha256_file(args.cases_parquet),
        }

    b_rows, l_rows, dedup_stats = deduplicate_b_and_l_pairs(b_rows, l_rows, excluded_keys=l_internal_conflicts)
    provenance["deduplication"] = dedup_stats

    if not b_rows:
        raise SystemExit(f"B source produced 0 surviving rows: {b_build_meta}")
    if build_l and not l_rows:
        raise SystemExit(f"L source produced 0 surviving rows: {l_build_meta}")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    sources: dict[str, Any] = {}

    bx, by, b_summary = featurize_block_pairs(
        ctx.block_dirs,
        b_rows,
        authority=authority,
        name_counts_index=args.name_counts_index_root,
        n_jobs=args.n_jobs,
        sparse_view=True,
        seed=int(args.seed),
        solo_fraction=DEFAULT_SOLO_FRACTION,
        total_ram_bytes=args.total_ram_bytes,
        temp_dir=args.output_dir.resolve().parent,
    )
    x_parts.append(bx)
    y_parts.append(by)
    sources["B_sparse_gold"] = {
        **b_summary,
        **b_build_meta,
        "sparse_seed": int(args.seed),
        "solo_fraction": float(DEFAULT_SOLO_FRACTION),
    }

    if l_rows:
        lx, ly, l_summary = featurize_block_pairs(
            ctx.block_dirs,
            l_rows,
            authority=authority,
            name_counts_index=args.name_counts_index_root,
            n_jobs=args.n_jobs,
            sparse_view=False,
            total_ram_bytes=args.total_ram_bytes,
            temp_dir=args.output_dir.resolve().parent,
        )
        x_parts.append(lx)
        y_parts.append(ly)
        sources["L_judged_direct"] = {**l_summary, **l_build_meta}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    b_out = args.output_dir / "B.parquet"
    pq.write_table(pa.Table.from_pylist(b_rows), b_out)
    sources["B_sparse_gold"]["written_pairs_sha256"] = sha256_file(b_out)
    if l_rows:
        l_out = args.output_dir / "L.parquet"
        pq.write_table(pa.Table.from_pylist(l_rows), l_out)
        sources["L_judged_direct"]["written_pairs_sha256"] = sha256_file(l_out)

    manifest_path = write_extra_main_train_bundle(
        args.output_dir,
        np.concatenate(x_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        name_counts_manifest_sha256=authority.hashes["name_counts_manifest_sha256"],
        sources=sources,
        provenance=provenance,
    )
    print(
        json.dumps(
            {"manifest_path": str(manifest_path), "rows": int(sum(len(y) for y in y_parts)), "sources": sources},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
