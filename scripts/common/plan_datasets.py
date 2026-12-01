"""Load model-plan datasets from the published Arrow data.

A random-block dataset names one complete benchmark Arrow dataset. Its frozen
held-out blocks and any excluded signatures never enter development, so the
trainer, EPS calibration, and outer-test evaluation all select from one source.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pandas as pd

from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_provenance import PROVENANCE_FILENAME, verify_conversion_provenance
from s2and.arrow_training import build_training_anddata_from_arrow
from s2and.data import ANDData, _map_fixed_pair_labels
from s2and.production_training_contract import (
    DEV_SPLITS_ROLE,
    EXCLUDED_SIGNATURES_ROLE,
    UNKNOWN_SIGNATURES_ROLE,
    ModelDataset,
    load_development_splits,
)
from scripts.common.arrow_roots import read_json_object
from scripts.common.unknown_signatures import UnknownSignatures, load_declared_unknown_signatures

# ANDData defaults; pair counts matter only where pairs are sampled for training.
_DEFAULT_TRAIN_PAIRS_SIZE = 30_000
_DEFAULT_VAL_PAIRS_SIZE = 5_000
POPULATION_CORRECTIONS_NAME = "population_corrections.json"
_POPULATION_CORRECTION_FIELDS = {"original_block_membership_sha256", "corrected_block_membership_sha256"}
_CONVERSION_SOURCE_ROLES = {"signatures", "papers", "specter_embeddings"}


def benchmark_source_digests(source: Path, heldout_pairs: Path) -> dict[str, str]:
    """Hash the gated Arrow inputs and fixed-pair sources for one dataset."""
    paths = {
        "signatures": source / f"{source.name}_signatures.json",
        "papers": source / f"{source.name}_papers.json",
        "specter_embeddings": source / f"{source.name}_specter2.pkl",
        "heldout_pairs": heldout_pairs,
    }
    for role, path in (
        ("clusters", source / f"{source.name}_clusters.json"),
        *((role, source / f"{role}.csv") for role in ("train_pairs", "val_pairs", "test_pairs")),
    ):
        if path.is_file():
            paths[role] = path
    return {role: sha256_file(path) for role, path in paths.items()}


def permission_digests(path: Path) -> dict[str, str]:
    """Check the permissions shared by benchmark and request intake."""
    digests = read_json_object(path).get("permission_sha256")
    if (
        not isinstance(digests, dict)
        or digests.keys() != {"s2ag", "abstracts"}
        or not all(map(is_lowercase_sha256, digests.values()))
    ):
        raise ValueError(f"Invalid permission digests: {path}")
    return digests


def benchmark_permission_sources(path: Path) -> dict[str, dict[str, str]]:
    """Read the gated dataset source hashes declared in a permission receipt."""
    payload = read_json_object(path)
    sources = payload.get("dataset_source_sha256")
    if (
        payload.keys() != {"permission_sha256", "dataset_source_sha256"}
        or not isinstance(sources, dict)
        or any(
            not isinstance(roles, dict) or not all(map(is_lowercase_sha256, roles.values()))
            for roles in sources.values()
        )
    ):
        raise ValueError(f"Invalid dataset source digests in {path}")
    return sources


def require_gated_conversion(
    directory: Path, source_hashes: Mapping[str, str], *, fixed_pairs: bool, heldout_sha256: str
) -> None:
    """Verify the conversion and held-out pairs against the permission receipt."""
    required = _CONVERSION_SOURCE_ROLES | {"heldout_pairs"}
    optional: set[str] = set()
    if fixed_pairs:
        required |= {"train_pairs", "val_pairs"}
        optional.add("test_pairs")
    else:
        required.add("clusters")
    if not required <= source_hashes.keys() <= required | optional:
        raise ValueError(f"Unexpected gated source roles for {directory.name!r}")
    if source_hashes["heldout_pairs"] != heldout_sha256:
        raise ValueError(f"Held-out pairs differ from the gated source for {directory.name!r}")
    expected = {role: digest for role, digest in source_hashes.items() if role != "heldout_pairs"}
    verify_conversion_provenance(directory, expected_source_sha256=expected)
    if read_json_object(directory / PROVENANCE_FILENAME)["sources"].keys() != expected.keys():
        raise ValueError(f"Unexpected conversion source roles for {directory.name!r}")


def load_population_corrections(directory: Path) -> dict[str, dict[str, str]]:
    """Read the optional mapping from original to published development populations."""
    path = directory / POPULATION_CORRECTIONS_NAME
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or any(
        not isinstance(entry, dict)
        or set(entry) != _POPULATION_CORRECTION_FIELDS
        or not all(is_lowercase_sha256(value) for value in entry.values())
        for entry in payload.values()
    ):
        raise ValueError(f"Invalid population corrections: {path}")
    return payload


def require_arrow_plan(datasets: Mapping[str, ModelDataset]) -> None:
    """Reject a plan whose datasets do not select pairs from published Arrow data."""

    json_sources = sorted(name for name, dataset in datasets.items() if not dataset.uses_arrow)
    if json_sources:
        raise ValueError(f"Model plan datasets must name published Arrow data: {json_sources}")


def heldout_blocks(dataset: ModelDataset) -> dict[str, list[str]]:
    """Read the frozen outer test blocks of one random-block dataset."""

    path = dataset.files["heldout_blocks"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Held-out blocks must form a nonempty object: {path}")
    blocks: dict[str, list[str]] = {}
    seen: set[str] = set()
    for block_id, members in payload.items():
        if not isinstance(members, list) or not members:
            raise ValueError(f"Held-out block {block_id!r} must list signatures: {path}")
        blocks[str(block_id)] = []
        for member in members:
            signature_id = str(member)
            if signature_id in seen:
                raise ValueError(f"Held-out blocks repeat signature {signature_id!r}: {path}")
            seen.add(signature_id)
            blocks[str(block_id)].append(signature_id)
    return blocks


def heldout_signature_ids(dataset: ModelDataset) -> frozenset[str]:
    """Return every signature in the frozen outer test blocks."""

    return frozenset(signature_id for members in heldout_blocks(dataset).values() for signature_id in members)


def excluded_signature_ids(dataset: ModelDataset) -> frozenset[str]:
    """Return signatures reserved outside both development and the outer test."""

    if EXCLUDED_SIGNATURES_ROLE not in dataset.files:
        return frozenset()
    path = dataset.files[EXCLUDED_SIGNATURES_ROLE]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(not isinstance(value, str) or not value for value in payload):
        raise ValueError(f"Excluded signatures must form a list of nonempty strings: {path}")
    return frozenset(str(value) for value in payload)


def plan_unknown_signatures(dataset: ModelDataset) -> UnknownSignatures:
    """Read the unknown-signature list that the plan declares beside the labels.

    A plan without the role declares that no list exists, so an added list fails.
    """

    return load_declared_unknown_signatures(
        dataset.files,
        dataset.files.get(UNKNOWN_SIGNATURES_ROLE),
        expected_sha256=dataset.sha256.get(UNKNOWN_SIGNATURES_ROLE),
    )


@contextmanager
def open_plan_arrow(dataset: ModelDataset) -> Iterator[ArrowDataset]:
    """Open the Arrow dataset that the plan binds by manifest digest.

    The manifest is checked again at open time, so a swap after plan verification
    fails here. ``ArrowDataset.open`` then checks every file against the manifest.
    """

    manifest = dataset.files["arrow"]
    if sha256_file(manifest) != dataset.sha256["arrow"]:
        raise ValueError(f"Arrow dataset changed after model-plan verification: {manifest}")
    with ArrowDataset.open(
        dataset.files["arrow"].parent,
        require_specter=True,
        require_name_counts_index=True,
    ) as arrow_dataset:
        yield arrow_dataset


def load_development_dataset(
    name: str,
    dataset: ModelDataset,
    arrow_dataset: ArrowDataset,
    *,
    name_tuples: frozenset[tuple[str, str]],
    random_seed: int,
    n_jobs: int,
    train_pairs_size: int = _DEFAULT_TRAIN_PAIRS_SIZE,
    val_pairs_size: int = _DEFAULT_VAL_PAIRS_SIZE,
) -> ANDData:
    """Build the population that selects training and validation pairs.

    Args:
        name: Dataset name from the model plan.
        dataset: Verified plan entry with an ``arrow`` role.
        arrow_dataset: The open dataset that ``open_plan_arrow`` returned.
        name_tuples: Canonical name tuples.
        random_seed: Seed for the block split and pair sampling.
        n_jobs: Worker count for dataset construction.
        train_pairs_size: Training pairs sampled per random-block dataset.
        val_pairs_size: Validation pairs sampled per random-block dataset.

    Returns:
        A train-mode dataset that excludes held-out and excluded signatures.
    """

    files = dataset.files
    if dataset.split_mode == "fixed_pairs":
        return build_training_anddata_from_arrow(
            arrow_dataset,
            name,
            train_pairs=str(files["train_pairs"]),
            val_pairs=str(files["val_pairs"]),
            train_pairs_size=train_pairs_size,
            val_pairs_size=val_pairs_size,
            random_seed=random_seed,
            n_jobs=n_jobs,
            name_tuples=name_tuples,
        )
    withheld = heldout_signature_ids(dataset) | excluded_signature_ids(dataset)
    split_path = files.get(DEV_SPLITS_ROLE)
    train, val, test = load_development_splits(split_path) if split_path is not None else (None, None, None)
    return build_training_anddata_from_arrow(
        arrow_dataset,
        name,
        clusters=str(files["clusters"]),
        train_blocks=train,
        val_blocks=val,
        test_blocks=test,
        train_pairs_size=train_pairs_size,
        val_pairs_size=val_pairs_size,
        random_seed=random_seed,
        n_jobs=n_jobs,
        name_tuples=name_tuples,
        keep_signature=lambda signature_id: signature_id not in withheld,
    )


def load_heldout_dataset(
    name: str,
    dataset: ModelDataset,
    arrow_dataset: ArrowDataset,
    *,
    name_tuples: frozenset[tuple[str, str]],
    n_jobs: int,
) -> ANDData:
    """Build the outer test population of one random-block dataset."""

    heldout = heldout_signature_ids(dataset)
    return build_training_anddata_from_arrow(
        arrow_dataset,
        name,
        clusters=str(dataset.files["clusters"]),
        n_jobs=n_jobs,
        name_tuples=name_tuples,
        keep_signature=heldout.__contains__,
    )


def development_split_members(name: str, dataset: ModelDataset, *, random_seed: int) -> tuple[set[str], set[str]]:
    """Return the training and validation signatures of one development population.

    The trainer runs this check for every augmented source before any featurization,
    so a leaked copy fails before the expensive stages start.

    Args:
        name: Dataset name from the model plan.
        dataset: Verified plan entry with an ``arrow`` role.
        random_seed: Seed that the trainer uses for the block split.

    Returns:
        Signature IDs in the training split and in the validation split.
    """

    if dataset.split_mode == "fixed_pairs":
        members: list[set[str]] = []
        for role in ("train_pairs", "val_pairs"):
            # Read IDs as text like the trainer, so "001" and "NA" keep their identity.
            frame = cast(pd.DataFrame, ANDData.maybe_load_dataframe(str(dataset.files[role])))
            pairs = _map_fixed_pair_labels(frame, f"{name} {role}")
            members.append(
                {str(value) for pair in pairs.iloc[:, :2].itertuples(index=False, name=None) for value in pair}
            )
        return members[0], members[1]
    with open_plan_arrow(dataset) as arrow_dataset:
        # Block splits do not depend on name tuples, so the check runs before artifact loading.
        development = load_development_dataset(
            name, dataset, arrow_dataset, name_tuples=frozenset(), random_seed=random_seed, n_jobs=1
        )
        train, validation, _ = development.split_cluster_signatures()
    return (
        {signature_id for members in train.values() for signature_id in members},
        {signature_id for members in validation.values() for signature_id in members},
    )
