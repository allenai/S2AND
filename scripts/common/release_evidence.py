"""Verify frozen replay inputs and decisions before the next release stage reads their outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import read_json_object
from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256
from scripts.common.identity_ledger import IdentityLedger

Row = dict[str, Any]


def owner_disposition(record: Row, card_sha256: str) -> str:
    """Validate the owner's explicit decision on a specific increase in author loss."""
    if record.get("card_sha256") != card_sha256:
        raise ValueError("The release owner must review this exact card")
    for field in ("owner", "approval_reference"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing {field} in the release owner's decision")
    disposition = record.get("disposition")
    if disposition not in ("accept_tradeoff", "reject"):
        raise ValueError("The owner must explicitly accept or reject the increase in author unhappiness")
    return disposition


def require_clear(path: Path | None, role: str, model_sha: str | None, bindings: dict[str, str]) -> Row:
    """Check stage, model and ledger. Only the separate shipped-reference replay has no candidate model."""
    if path is None:
        raise ValueError(f"A clear {role} decision is required")
    decision = read_json_object(path)
    if (
        decision["role"] != role
        or decision["status"] != "CLEAR"
        or "reviewed_profiles" not in decision  # Earlier decisions could clear fragment-only reviews.
        or (role == "final_test" and decision.get("linker_supported") is not True)
        or (model_sha is None and role != "dev_test")
        or (model_sha is not None and decision["model_manifest_sha256"] != model_sha)
        or any(decision[k] != v for k, v in bindings.items())
    ):
        raise ValueError(f"Use a clear {role} decision for this exact model and frozen population")
    # Earlier decisions allowed a routine case review to clear worse author loss.
    delta = decision.get("delta_u_pts")
    if delta is None:
        raise ValueError("A release decision requires measured pooled author unhappiness")
    if delta > 0:
        owner = decision.get("owner_decision")
        if not owner or owner_disposition(owner, decision["card_sha256"]) != "accept_tradeoff":
            raise ValueError("Worse author unhappiness requires explicit release owner acceptance")
    return decision


def _require_replay(data: Row, ledger: IdentityLedger, role: str, kind: str) -> None:
    if (
        data.get("role") != role
        or not data.get("orcid_hidden")
        or data.get("kind") != kind
        or any(data.get(k) != v for k, v in ledger.bindings.items())
        or data["blocks"].keys() != set(ledger.role_blocks(role))
    ):
        raise ValueError(f"Use a complete, frozen {role} {kind} replay of this ledger")


def read_replay(path: Path, ledger: IdentityLedger, role: str, kind: str) -> Row:
    """Require the complete frozen role before reading any per-block predictions."""
    data = read_json_object(path)
    _require_replay(data, ledger, role, kind)
    return data


def paired_replays(
    ledger: IdentityLedger, role: str, candidate: Path, incumbent: Path, *, diagnostic: bool = False
) -> tuple[Row, Row, Row]:
    """Bind both studies to the same replays. Bare development partitions cannot supply release evidence."""
    left, right = ({} if path.is_dir() else read_json_object(path) for path in (candidate, incumbent))
    if diagnostic and role == "dev_test" and any("kind" not in data for data in (left, right)):
        return left, right, {}
    for data in (left, right):
        _require_replay(data, ledger, role, "natural")
        # A borrowed EPS or unreviewed cutoffs describe a model that will never ship as replayed.
        if not diagnostic and (data.get("calibration_sha256") or data.get("provisional_cutoffs")):
            raise ValueError("Release evidence needs each reviewed model replayed at its own EPS")
    if role == "final_test" and (
        not left.get("development_sha256")
        or left["development_sha256"] != right.get("development_sha256")
        or right["model_manifest_sha256"] != SHIPPED_MANIFEST_SHA256
        or left["model_manifest_sha256"] == SHIPPED_MANIFEST_SHA256
    ):
        raise ValueError("The sealed comparison requires the candidate and the shipped 1.5 reference")
    fields = ("since", "until", "requests_per_block", "arrivals_sha256", "batching_threshold")
    if any(left[key] != right[key] for key in fields):
        raise ValueError("The incremental request windows and batching thresholds must match")
    for block in left["blocks"]:
        a, b = (data["blocks"][block] for data in (left, right))
        if (
            a["queries"] != b["queries"]
            or a["seed_sha256"] != b["seed_sha256"]
            or a["binding"]["request_sha256"] != b["binding"]["request_sha256"]
        ):
            raise ValueError(f"Different natural queries or production seeds for {block!r}")
    arms = {}
    for arm, path, replay in (("candidate", candidate, left), ("incumbent", incumbent, right)):
        arms[arm] = {
            "model_manifest_sha256": replay["model_manifest_sha256"],
            "eps": replay["eps"],
            "replay_sha256": sha256_file(path),
        }
    return left, right, arms
