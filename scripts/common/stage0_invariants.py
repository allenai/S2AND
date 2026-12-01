"""Check invariants shared by stage-0 producers and consumers."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping, Set
from pathlib import Path
from typing import Any, Literal, cast

from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_bundle_contract import CLOSE_PAIR_FIELDS, PAIRWISE_FEATURE_CONTRACT_VERSION
from scripts.common.block_roles import ROLE_SHA256_FIELD, BlockRoles
from scripts.common.distance_policy import DISTANCE_POLICY_VERSION

PairId = tuple[str, str]
Fold = Literal["train", "val"]
FitStratum = Literal["false_merge", "missed_link", "random"]
PairStratum = Literal[FitStratum, "merged_unlabeled"]
JUDGE_ONLY_STRATUM = "merged_unlabeled"
PAIR_STRATA: tuple[PairStratum, ...] = ("false_merge", "missed_link", "random", JUDGE_ONLY_STRATUM)


def require_fit_pool_coverage(roles: BlockRoles, blocks: Collection[str]) -> None:
    """Require exactly the frozen fit pool, including blocks with no sampled pairs."""
    required = {block for block, role in roles.block_to_role.items() if role == "fit_pool"}
    if not required:
        raise ValueError("Expected at least one frozen fit_pool block")
    observed = set(blocks)
    if observed != required:
        raise ValueError(
            f"Expected all fit_pool blocks: missing={sorted(required - observed)}, "
            f"outside fit_pool={sorted(observed - required)}"
        )


def read_fit_pool_queries(path: Path, block: str, receipt: Mapping[str, object]) -> set[str]:
    """Read the query IDs bound to the assignment receipt."""
    files = receipt.get("files")
    if not isinstance(files, dict) or not path.is_file() or files.get(path.name) != sha256_file(path):
        raise ValueError(f"Query file missing or digest mismatch for {block!r}: {path}")
    queries = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(queries, list)
        or any(not isinstance(sid, str) or not sid for sid in queries)
        or len(set(queries)) != len(queries)
    ):
        raise ValueError(f"Expected unique query signature IDs for {block!r}: {path}")
    return set(cast(list[str], queries))


def require_assignment_coverage(block: str, assigned: Set[str], eligible: Set[str], queries: Set[str]) -> None:
    """Require one assignment for each eligible non-query signature."""
    if overlap := assigned & queries:
        raise ValueError(
            f"Query signatures in assignments for {block!r}: {sorted(overlap)[:5]}. Rebuild linker inputs."
        )
    if assigned != eligible - queries:
        raise ValueError(f"Expected assignments for every eligible non-query signature in {block!r}")


def require_intake_index(intake_sha256: str, index_sha256: object, *, context: str) -> None:
    """Require a name-counts index digest to match the intake index."""
    if not is_lowercase_sha256(index_sha256) or index_sha256 != intake_sha256:
        raise ValueError(f"{context} name-counts index does not match intake")


def require_assignment_receipts(roles: BlockRoles, bindings: Mapping[str, object], *, intake_index_sha256: str) -> str:
    """Require the frozen assignment receipts to agree on the model and index."""
    model = None
    for block, binding in sorted(bindings.items()):
        context = f"{block!r} pairwise assignments"
        if not isinstance(binding, dict):
            raise ValueError(f"Missing assignment receipt for {block!r}")
        receipt = cast(Mapping[str, object], binding)
        roles.require_assignment(receipt, context=context)
        roles.require_bindings(receipt, {block}, context=context)
        require_intake_index(intake_index_sha256, receipt.get("index_sha256"), context=context)
        digest = receipt.get("model_sha256")
        if not is_lowercase_sha256(digest) or (model is not None and digest != model):
            raise ValueError(f"{context} lack a shared model_sha256")
        model = digest
    assert model is not None  # Coverage requires a nonempty fit pool.
    return model


def require_linker_input_binding(
    roles: BlockRoles, binding: object, *, index_sha256: str | None = None
) -> dict[str, str]:
    """Check the model, index, and role binding shared by linker inputs."""
    if not isinstance(binding, dict):
        raise ValueError("Missing linker_input_binding. Rebuild frozen linker tasks.")
    roles.require_assignment(cast(Mapping[str, object], binding), context="Linker inputs")
    index = binding.get("index_sha256")
    if not is_lowercase_sha256(index) or (index_sha256 is not None and index != index_sha256):
        raise ValueError("Linker inputs use a different name-counts index")
    model = binding.get("model_sha256")
    if not is_lowercase_sha256(model):
        raise ValueError("Linker inputs lack a valid model_sha256")
    return {ROLE_SHA256_FIELD: roles.sha256, "index_sha256": index, "model_sha256": model}


def require_linker_task_binding(
    manifest: Mapping[str, Any],
    *,
    index_sha256: str,
    pairwise_bundle_binding_digest: str | None = None,
) -> dict[str, Any]:
    """Check public task compatibility and return the binding and seeding provenance."""
    require_intake_index(index_sha256, manifest.get("name_counts_index_sha256"), context="Linker tasks")
    binding = manifest.get("pairwise_bundle_binding_digest")
    if not is_lowercase_sha256(binding) or (
        pairwise_bundle_binding_digest is not None and binding != pairwise_bundle_binding_digest
    ):
        raise ValueError("Linker tasks require a matching pairwise_bundle_binding_digest")
    for field, expected in (
        ("distance_policy_version", DISTANCE_POLICY_VERSION),
        ("feature_contract_version", PAIRWISE_FEATURE_CONTRACT_VERSION),
    ):
        value = manifest.get(field)
        if type(value) is not int or value != expected:
            raise ValueError(f"Linker tasks require {field}={expected}, got {value!r}")
    required_fields = (
        "name_counts_index_sha256",
        "pairwise_bundle_binding_digest",
        "distance_policy_version",
        "feature_contract_version",
        "seeding_eps",
        "use_default_constraints_as_supervision",
        "s2and_version",
    )
    if missing := sorted(set(required_fields) - manifest.keys()):
        raise ValueError(f"Linker tasks lack seeding provenance: {missing}")
    eps = manifest["seeding_eps"]
    if type(eps) is not float or not math.isfinite(eps) or not 0 <= eps <= 1:
        raise ValueError("Linker tasks require finite float seeding_eps in [0, 1]")
    if type(manifest["use_default_constraints_as_supervision"]) is not bool:
        raise ValueError("Linker tasks require boolean use_default_constraints_as_supervision")
    version = manifest["s2and_version"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Linker tasks require nonempty s2and_version")
    if "seeding_close_pair" in manifest:
        close_pair = manifest["seeding_close_pair"]
        if (
            not isinstance(close_pair, dict)
            or close_pair.keys() != set(CLOSE_PAIR_FIELDS)
            or any(type(value) is not float or not math.isfinite(value) for value in close_pair.values())
        ):
            raise ValueError("Linker tasks require finite float seeding_close_pair values")
    if "seeding_batching_threshold" in manifest:
        threshold = manifest["seeding_batching_threshold"]
        if type(threshold) is not int or threshold <= 0:
            raise ValueError("Linker tasks require positive integer seeding_batching_threshold")
    return {
        **{key: manifest[key] for key in required_fields},
        **{key: manifest[key] for key in ("seeding_close_pair", "seeding_batching_threshold") if key in manifest},
    }


def fit_pool_task_content_digest(manifest: Mapping[str, Any], *, manifest_dir: Path) -> str:
    """Hash the verified fit table, seeds, and bindings shared by both task layouts."""
    binding = require_linker_task_binding(manifest, index_sha256=manifest.get("name_counts_index_sha256", ""))
    table = manifest["tables"]["fit_pool"]
    table_path = manifest_dir / table["path"]
    table_digest = sha256_file(table_path)
    if table_digest != table["sha256"]:
        raise ValueError(f"Frozen linker table changed: {table_path}")
    blocks = {}
    for block, spec in table["blocks"].items():
        seed_path = manifest_dir / spec["seeds"]
        seeds_digest = sha256_file(seed_path)
        if seeds_digest != spec["seeds_sha256"]:
            raise ValueError(f"Frozen linker seed assignments changed: {seed_path}")
        blocks[block] = {
            "arrow_generation_id": spec["arrow_generation_id"],
            "seeds_sha256": seeds_digest,
            "rows": spec["counts"]["rows"],
        }
    return canonical_json_digest(
        {
            "fit_pool_table_sha256": table_digest,
            **binding,
            "blocks": blocks,
        }
    )


def require_linker_input_receipt(
    roles: BlockRoles,
    block: str,
    receipt: Mapping[str, object],
    common: Mapping[str, object],
    files: Mapping[Path, str],
) -> None:
    """Match a block's input receipt to the frozen binding and files in use."""
    binding = receipt.get("binding")
    if not isinstance(binding, dict):
        raise ValueError(f"Missing linker input receipt binding for {block!r}")
    roles.require_bindings(cast(Mapping[str, object], binding), {block}, context="Linker inputs")
    if any(binding.get(key) != value for key, value in common.items()):
        raise ValueError(f"Input model, index, or role digest mismatch for {block!r}")
    digests = receipt.get("files")
    for path, digest in files.items():
        if not isinstance(digests, dict) or digests.get(path.name) != digest:
            raise ValueError(f"Linker input digest mismatch: {path}")


def pairwise_fold(roles: BlockRoles, block: str) -> Fold:
    """Return the fold chosen by the master assignment."""
    return "val" if block in roles.pairwise_validation_blocks else "train"
