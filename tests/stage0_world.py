"""Generate one tiny frozen stage-0 handoff: roles, identity evidence, and seed assignments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from s2and._sha256 import sha256_file
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, ROLE_SHA256_FIELD, BlockRoles, load_block_roles
from scripts.common.identity_ledger import IdentityLedger, load_identity_ledger
from scripts.intake.assign_block_roles import freeze_identity_roles
from scripts.intake.build_freeze_input import build_freeze_input
from scripts.intake.build_identity_evidence import build_identity_evidence
from scripts.intake.requests_to_datasets import convert_requests
from tests.helpers import request_bundle
from tests.pairwise_release_helpers import write_pairwise_artifacts


@dataclass(frozen=True)
class BlockInput:
    """One block's Arrow dataset and frozen seed assignments."""

    arrow_dir: Path
    assignments: Path


@dataclass(frozen=True)
class Stage0World:
    roles_path: Path
    evidence_path: Path
    name_counts: Path
    inputs: dict[str, BlockInput]
    roles: BlockRoles
    ledger: IdentityLedger


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def build_stage0_world(root: Path, *, name_counts_index: Path | None = None) -> Stage0World:
    """Build a real intake and frozen assignments."""
    if name_counts_index is None:
        _, name_counts, _ = write_pairwise_artifacts(root)
    else:
        name_counts = name_counts_index
    snapshot = root / ("snapshot" if name_counts_index is None else "requests")
    papers = {"a ross": [10, 11, 12, 13, 14], "b crane": [20, 21], "c lane": [30]}
    clusters = {"a ross": ["x", "y", "x", "z", "x"], "b crane": ["x", "x"]}
    convert_requests(
        [request_bundle(root / "raw", block, [(str(paper), None) for paper in ids]) for block, ids in papers.items()],
        snapshot,
        name_counts,
        allowed_papers=frozenset(str(paper) for ids in papers.values() for paper in ids),
        abstract_allowed_papers=frozenset(),
    )
    first, second, gate = "0000-0002-1694-233X", "0000-0001-5109-3700", "0000-0002-9079-593X"
    gold_rows = [
        {
            "cluster_block_key": block,
            "corpus_paper_id": paper,
            "position": 0,
            "orcid": orcid,
            "scored": True,
            "split": "development",
        }
        for block, labels in {
            "a ross": {10: first, 11: first, 12: second, 13: second},
            "b crane": {20: first, 21: first},
            "c lane": {30: gate},
        }.items()
        for paper, orcid in labels.items()
    ]
    source = root / "source.parquet"
    pq.write_table(pa.table({"cluster_block_key": list(papers), "split": ["development"] * len(papers)}), source)
    roles_path = root / "roles.json"

    def freeze(directory: Path) -> tuple[Path, BlockRoles]:
        gold = root / "gold.parquet"
        pq.write_table(pa.Table.from_pylist(gold_rows), gold)
        evidence = directory / "manifest.json"
        build_identity_evidence(snapshot, gold, directory)
        freeze_input = directory / "freeze.parquet"
        build_freeze_input(evidence, source, freeze_input)
        frozen = freeze_identity_roles(
            freeze_input, evidence, {"fit_pool": len(clusters), "gate_thresh": 1}, extra_pins={"c lane": "gate_thresh"}
        )
        frozen["pairwise_validation_blocks"] = ["b crane"]
        _write_json(roles_path, frozen)
        return evidence, load_block_roles(roles_path)

    evidence, roles = freeze(root / "evidence")
    index = sha256_file(name_counts / "manifest.json")
    model_digest = "a" * 64
    inputs = {}
    for block, cluster_ids in clusters.items():
        name = block.replace(" ", "_")
        assignments = root / name / "seeds.parquet"
        assignments.parent.mkdir()
        assignments.with_name("queries.json").write_text(json.dumps([]), encoding="utf-8")
        rows = [(f"{paper}-0", cid) for paper, cid in zip(papers[block], cluster_ids, strict=True)]
        pq.write_table(
            pa.table({"signature_id": [sid for sid, _ in rows], "component_key": [cid for _, cid in rows]}),
            assignments,
        )
        inputs[block] = BlockInput(snapshot / "datasets" / name, assignments)

    for block, spec in inputs.items():
        binding = {
            ROLE_SHA256_FIELD: roles.sha256,
            BLOCK_BINDINGS_FIELD: roles.bindings_for({block}),
            "model_sha256": model_digest,
            "index_sha256": index,
        }
        _write_json(
            spec.assignments.parent / "manifest.json",
            {
                "binding": binding,
                "files": {
                    path.name: sha256_file(path)
                    for path in (spec.assignments, spec.assignments.with_name("queries.json"))
                },
            },
        )
    ledger = load_identity_ledger(evidence, roles)
    return Stage0World(roles_path, evidence, name_counts, inputs, roles, ledger)
