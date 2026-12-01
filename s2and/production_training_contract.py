"""Shared authorities for production training inputs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.name_counts_index import NameCountsIndex
from s2and.name_tuple_artifact import NameTupleArtifact, load_packaged_name_tuple_artifact
from s2and.orcid_prefix_counts import (
    DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256,
    ORCID_PREFIX_COUNTS_DATA_SHA256_FIELD,
    LoadedOrcidPrefixCounts,
    load_packaged_orcid_prefix_counts,
)

REQUIRED_LINKER_TABLE_KEYS = (
    "train_path",
    "classic_gate_source_path",
    "s2and_eval_path",
    "hwang_eval_path",
)
INTEGER_OFFICIAL_METRIC_KEYS = frozenset(
    {
        "training_rows",
        "training_positive_rows",
        "stratified_test_queries",
        "stratified_test_errors",
        "stratified_test_false_abstain",
        "stratified_test_false_link",
        "stratified_test_wrong_candidate_link",
    }
)
FLOAT_OFFICIAL_METRIC_KEYS = frozenset(
    {
        "stratified_test_accuracy",
        "stratified_test_balanced_accuracy",
        "stratified_test_error_rate",
        "false_abstain_error_rate",
        "false_link_error_rate",
        "wrong_link_error_rate",
        "weighted_average_error",
    }
)
SUPPORTED_OFFICIAL_METRIC_KEYS = (
    INTEGER_OFFICIAL_METRIC_KEYS | FLOAT_OFFICIAL_METRIC_KEYS | {"weighted_average_error_weights"}
)
_COMMON_MODEL_ROLES = frozenset({"papers", "signatures", "specter_embeddings"})
_RANDOM_BLOCK_ROLES = _COMMON_MODEL_ROLES | {"clusters"}
_FIXED_PAIR_ROLES = _COMMON_MODEL_ROLES | {"train_pairs", "val_pairs"}
# Arrow plans train from the published dataset alone. A random-block dataset names its
# full benchmark Arrow manifest; held-out blocks and any excluded signatures never enter
# development, and the frozen held-out pairs score the outer test. The plan also binds the
# unknown-signature list beside the labels, so a changed list cannot alter scores silently.
ARROW_RANDOM_BLOCK_ROLES = frozenset({"arrow", "clusters", "heldout_blocks", "heldout_pairs"})
ARROW_FIXED_PAIR_ROLES = frozenset({"arrow", "train_pairs", "val_pairs", "heldout_pairs"})
UNKNOWN_SIGNATURES_ROLE = "unknown_signatures"
EXCLUDED_SIGNATURES_ROLE = "excluded_signatures"
DEV_SPLITS_ROLE = "dev_splits"
BENCHMARK_PERMISSIONS_NAME = "permissions.json"
_MODEL_PLAN_FIELDS = {"release_version", "datasets", "eps"}
_OPTIONAL_RANDOM_BLOCK_ROLES = frozenset({UNKNOWN_SIGNATURES_ROLE, EXCLUDED_SIGNATURES_ROLE, DEV_SPLITS_ROLE})
_OPTIONAL_FIXED_PAIR_ROLES = frozenset({UNKNOWN_SIGNATURES_ROLE})


def _split_mode_for_roles(roles: frozenset[str]) -> str | None:
    """Return the pair-selection mode for one declared role set, or None if it is invalid."""

    if roles == _RANDOM_BLOCK_ROLES or (
        ARROW_RANDOM_BLOCK_ROLES <= roles <= ARROW_RANDOM_BLOCK_ROLES | _OPTIONAL_RANDOM_BLOCK_ROLES
    ):
        return "random_blocks"
    if roles == _FIXED_PAIR_ROLES or (
        ARROW_FIXED_PAIR_ROLES <= roles <= ARROW_FIXED_PAIR_ROLES | _OPTIONAL_FIXED_PAIR_ROLES
    ):
        return "fixed_pairs"
    return None


def load_development_splits(path: Path) -> tuple[list[str], list[str], list[str]]:
    """Read ordered train, validation, and unused test block keys from a plan role.

    Each fold lists block keys or maps them to member signatures. The Arrow
    population supplies the current member signatures in either form.
    """
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict) or payload.keys() != {"train", "val", "unused_internal_test"}:
        raise ValueError(f"Invalid development split folds: {path}")

    def fold_blocks(fold: str) -> list[str]:
        value = payload[fold]
        if isinstance(value, dict) and all(
            isinstance(ids, list) and ids and all(isinstance(sid, str) and sid for sid in ids) for ids in value.values()
        ):
            value = list(value)
        if not isinstance(value, list) or any(not isinstance(block, str) or not block for block in value):
            raise ValueError(f"Development fold {fold!r} must list nonempty block keys: {path}")
        return cast(list[str], value)

    train, val, test = (fold_blocks(fold) for fold in ("train", "val", "unused_internal_test"))
    if len(set(train) | set(val) | set(test)) != len(train) + len(val) + len(test):
        raise ValueError(f"Development splits repeat block keys: {path}")
    return train, val, test


def block_membership_sha256(blocks: Mapping[str, Sequence[str]]) -> str:
    """Hash block membership independently of row order with bounded scratch space.

    Only the block keys and one block's sorted members are materialized. Length
    prefixes distinguish IDs containing arbitrary separators without building a
    serialized copy of the complete population.
    """
    digest = hashlib.sha256()
    for block_id in sorted(blocks):
        members = blocks[block_id]
        encoded = block_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(members).to_bytes(8, "big"))
        for signature_id in sorted(members):
            encoded = signature_id.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def require_recorded_population(record: Any, blocks: Mapping[str, Sequence[str]], *, name: str) -> None:
    """Reject development blocks that differ from a model's recorded training population.

    Each production model records the block membership of every random-block
    population that it trained on. The check therefore binds a model to its data
    for any plan layout that rebuilds the same blocks.
    """
    if not isinstance(record, Mapping) or not is_lowercase_sha256(record.get("block_membership_sha256")):
        raise ValueError(f"Model records no training population for dataset {name!r}")
    if block_membership_sha256(blocks) != record["block_membership_sha256"]:
        raise ValueError(f"Development blocks differ from the model's training population for {name!r}")


@dataclass(frozen=True, slots=True)
class EpsPolicy:
    """EPS candidates, minimum accepted calibration scores, and the precision lean.

    ``precision_f1_tolerance`` is the F1 that selection may give up to gain precision:
    the most precise setting wins among those within it of the best F1. Zero selects the
    best F1. A plan may omit the field; it then reads as zero.
    """

    grid: tuple[float, ...]
    minimum_dataset_f1: float
    minimum_signature_weighted_f1: float
    precision_f1_tolerance: float = 0.0


@dataclass(frozen=True, slots=True)
class ModelDataset:
    """Verified files for one model-development dataset.

    ``sha256`` holds the verified digest of each role's file, so derived inputs
    such as Arrow conversions can be bound to the exact frozen sources.
    """

    files: Mapping[str, Path]
    sha256: Mapping[str, str]

    @property
    def split_mode(self) -> str:
        """Infer how pairs are selected from the declared file roles."""

        mode = _split_mode_for_roles(frozenset(self.files))
        if mode is None:
            raise ValueError("invalid model dataset roles")
        return mode

    @property
    def uses_arrow(self) -> bool:
        """Report whether the dataset selects pairs from its published Arrow data."""

        return "arrow" in self.files


@dataclass(frozen=True, slots=True)
class ModelPlan:
    """One verified model-development plan and its byte and content identities.

    ``sha256`` binds the exact plan bytes, including file locations.
    ``content_sha256`` binds dataset names, file roles, file digests, the release
    version, and the EPS policy, so a relocated copy of the same plan matches.
    """

    release_version: str
    datasets: Mapping[str, ModelDataset]
    eps: EpsPolicy
    sha256: str
    content_sha256: str
    permissions_sha256: str | None = None


def model_plan_content_sha256(payload: Any) -> str:
    """Return the location-independent identity of one model-plan payload.

    The file specs keep only their digests. This function does not read the
    declared files, so it also identifies a plan whose original paths are gone.

    Args:
        payload: Parsed ``model_plan.json`` contents.

    Returns:
        The canonical JSON SHA-256 of the projected plan.

    Raises:
        ValueError: If the payload does not have the model-plan structure.
    """

    if not isinstance(payload, Mapping) or set(payload) - {"permissions_sha256"} != _MODEL_PLAN_FIELDS:
        raise ValueError("invalid model plan")
    permissions = {}
    if "permissions_sha256" in payload:
        digest = payload["permissions_sha256"]
        if not is_lowercase_sha256(digest):
            raise ValueError("invalid model plan permissions_sha256")
        permissions["permissions_sha256"] = digest
    raw_datasets = payload["datasets"]
    if not isinstance(raw_datasets, Mapping) or not raw_datasets:
        raise ValueError("invalid model datasets")
    datasets: dict[str, dict[str, str]] = {}
    for name, raw_files in raw_datasets.items():
        if not isinstance(name, str) or not isinstance(raw_files, Mapping) or not raw_files:
            raise ValueError("invalid model dataset")
        datasets[name] = {}
        for role, raw_spec in raw_files.items():
            if not isinstance(raw_spec, Mapping) or set(raw_spec) != {"path", "sha256"}:
                raise ValueError("invalid model file")
            if not isinstance(raw_spec["path"], str) or not raw_spec["path"]:
                raise ValueError("invalid model file")
            if not is_lowercase_sha256(raw_spec["sha256"]):
                raise ValueError("invalid model file")
            datasets[name][str(role)] = raw_spec["sha256"]
    return canonical_json_digest(
        {"release_version": payload["release_version"], "datasets": datasets, "eps": payload["eps"], **permissions}
    )


def _unit_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("expected a number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("expected a number in [0, 1]")
    return result


def parse_eps_policy(raw_eps: Any) -> EpsPolicy:
    """Validate the EPS policy that a model plan declares."""
    # precision_f1_tolerance is optional, so plans written before it existed keep their bytes and identity.
    if not isinstance(raw_eps, dict) or set(raw_eps) - {"precision_f1_tolerance"} != {
        "grid",
        "minimum_dataset_f1",
        "minimum_signature_weighted_f1",
    }:
        raise ValueError("invalid EPS policy")
    raw_grid = raw_eps["grid"]
    if not isinstance(raw_grid, list) or not raw_grid:
        raise ValueError("invalid EPS grid")
    grid = tuple(sorted(_unit_float(value) for value in raw_grid))
    if len(grid) != len(set(grid)):
        raise ValueError("duplicate EPS")
    return EpsPolicy(
        grid=grid,
        minimum_dataset_f1=_unit_float(raw_eps["minimum_dataset_f1"]),
        minimum_signature_weighted_f1=_unit_float(raw_eps["minimum_signature_weighted_f1"]),
        precision_f1_tolerance=_unit_float(raw_eps.get("precision_f1_tolerance", 0.0)),
    )


def load_model_plan(path: Path) -> ModelPlan:
    """Load and verify one unversioned model-development plan."""

    contents = Path(path).read_bytes()
    payload = json.loads(contents)
    content_sha256 = model_plan_content_sha256(payload)
    permissions_sha256 = payload.get("permissions_sha256")
    if permissions_sha256 is not None and permissions_sha256 != sha256_file(path.parent / BENCHMARK_PERMISSIONS_NAME):
        raise ValueError("model plan permissions.json digest mismatch")
    release_version = payload["release_version"]
    if not isinstance(release_version, str) or not release_version or release_version.strip() != release_version:
        raise ValueError("invalid release version")
    eps = parse_eps_policy(payload["eps"])

    raw_datasets = payload["datasets"]
    if not isinstance(raw_datasets, dict) or not raw_datasets:
        raise ValueError("invalid model datasets")
    observed_digests: dict[Path, str] = {}
    datasets: dict[str, ModelDataset] = {}
    for name, raw_files in raw_datasets.items():
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in {".", ".."}
            or any(separator in name for separator in ("/", "\\", ":"))
            or not isinstance(raw_files, dict)
        ):
            raise ValueError("invalid model dataset")
        if _split_mode_for_roles(frozenset(str(role) for role in raw_files)) is None:
            raise ValueError("invalid model dataset roles")
        files: dict[str, Path] = {}
        for role, raw_spec in raw_files.items():
            if not isinstance(raw_spec, dict) or set(raw_spec) != {"path", "sha256"}:
                raise ValueError("invalid model file")
            raw_path = raw_spec["path"]
            expected_digest = raw_spec["sha256"]
            if not isinstance(raw_path, str) or not raw_path or not is_lowercase_sha256(expected_digest):
                raise ValueError("invalid model file")
            file_path = Path(raw_path)
            if not file_path.is_absolute():
                file_path = Path(path).resolve().parent / file_path
            file_path = file_path.resolve()
            if file_path not in observed_digests:
                observed_digests[file_path] = sha256_file(file_path)
            if observed_digests[file_path] != expected_digest:
                raise ValueError("model file digest mismatch")
            files[role] = file_path
        datasets[name] = ModelDataset(
            files=files,
            sha256={role: observed_digests[path] for role, path in files.items()},
        )
        if DEV_SPLITS_ROLE in files:
            load_development_splits(files[DEV_SPLITS_ROLE])
    return ModelPlan(
        release_version=release_version,
        datasets=datasets,
        eps=eps,
        sha256=hashlib.sha256(contents).hexdigest(),
        content_sha256=content_sha256,
        permissions_sha256=permissions_sha256,
    )


@dataclass(frozen=True, slots=True)
class ProductionArtifactAuthority:
    """The external name counts and packaged runtime artifacts used for training."""

    name_counts_index: NameCountsIndex
    name_tuples: NameTupleArtifact
    orcid_prefix_counts: LoadedOrcidPrefixCounts

    @property
    def hashes(self) -> dict[str, str]:
        """Return immutable artifact identities for model and report bindings."""

        return {
            "name_counts_manifest_sha256": self.name_counts_index.manifest_sha256,
            "name_tuples_data_sha256": self.name_tuples.data_sha256,
            ORCID_PREFIX_COUNTS_DATA_SHA256_FIELD: self.orcid_prefix_counts.data_sha256,
        }


def load_packaged_artifact_authority(
    *,
    name_counts_index_root: Path,
) -> ProductionArtifactAuthority:
    """Load the external name counts and the package's runtime artifacts."""

    authority = ProductionArtifactAuthority(
        name_counts_index=NameCountsIndex.open(name_counts_index_root),
        name_tuples=load_packaged_name_tuple_artifact(),
        orcid_prefix_counts=load_packaged_orcid_prefix_counts(DEFAULT_ORCID_PREFIX_COUNTS_DATA_SHA256),
    )
    if authority.orcid_prefix_counts.name_tuples_sha256 != authority.name_tuples.data_sha256:
        raise ValueError("ORCID prefix counts were generated from a different name-tuple artifact")
    return authority
