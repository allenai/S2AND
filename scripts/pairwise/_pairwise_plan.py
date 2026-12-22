"""Bind gated benchmark populations to the Arrow datasets used for fitting."""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import pandas as pd
import pyarrow.ipc as ipc

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_schema import validate_arrow_schema
from s2and.data import ANDData, _map_fixed_pair_labels
from s2and.feature_port import read_arrow_signature_ids
from s2and.production_training_contract import (
    BENCHMARK_PERMISSIONS_NAME,
    DEV_SPLITS_ROLE,
    EXCLUDED_SIGNATURES_ROLE,
    UNKNOWN_SIGNATURES_ROLE,
    block_membership_sha256,
    load_development_splits,
)
from scripts.common.plan_datasets import (
    POPULATION_CORRECTIONS_NAME,
    benchmark_permission_sources,
    benchmark_source_digests,
    load_population_corrections,
    permission_digests,
    require_gated_conversion,
)
from scripts.common.unknown_signatures import load_unknown_signatures, resolve_unknown_signature_sidecar
from scripts.pairwise._pairwise_augmentation import validate_augmented_sources
from scripts.pairwise.prepare_pairwise_inputs import DATASETS, Blocks, development_splits, members, read


def _signature_blocks(arrow: ArrowDataset) -> dict[str, str]:
    """Read block membership and check the metadata that training requires."""
    columns = ("signature_id", "author_block", "paper_id", "author_position")
    blocks: dict[str, str] = {}
    with arrow.use() as lease, lease.open_file("signatures") as source:
        schema = ipc.open_file(source).schema
        validate_arrow_schema(schema, table_name="signatures", columns=columns)
        indices = sorted(schema.get_field_index(column) for column in columns)
        reader = ipc.open_file(source, options=ipc.IpcReadOptions(included_fields=indices))
        for index in range(reader.num_record_batches):
            batch = reader.get_batch(index)
            for column in columns:
                values = batch.column(column)
                if values.null_count or (column != "author_position" and values.index("").as_py() >= 0):
                    raise ValueError(f"{arrow.root}: empty or null {column} in signatures batch {index}")
            for sid, block in zip(
                batch.column("signature_id").to_pylist(), batch.column("author_block").to_pylist(), strict=True
            ):
                if sid in blocks:
                    raise ValueError(f"{arrow.root}: duplicate Arrow signature {sid!r}")
                blocks[sid] = block
    return blocks


def _random_block_sidecars(
    name: str,
    gated: Path,
    blocks: dict[str, str],
    correction: dict[str, str] | None,
) -> dict[str, Path]:
    """Check that the frozen populations partition the Arrow signatures."""
    populations: dict[str, Blocks] = read(gated / "populations" / "identities" / f"{name}.json")
    required_roles = {"train", "validation", "unused_internal_test", "external_test"}
    if populations.keys() - {"reserved_incremental"} != required_roles:
        raise ValueError(f"{name}: invalid prepared population roles")
    dev = gated / "dev_splits" / f"{name}.json"
    folds = load_development_splits(dev)
    if not all(folds[:2]):
        raise ValueError(f"{name}: train and validation development folds must be nonempty")
    if folds != tuple(development_splits(populations).values()):
        raise ValueError(f"{name}: development splits differ from the prepared identities")
    development = populations["train"] | populations["validation"] | populations["unused_internal_test"]
    heldout = gated / "heldout" / name / "test_blocks.json"
    outer = populations["external_test"]
    if not outer or read(heldout) != outer or development.keys() & outer.keys():
        raise ValueError(f"{name}: invalid or overlapping held-out blocks")
    excluded = gated / "excluded" / f"{name}.json"
    reserved = sorted(sid for ids in populations.get("reserved_incremental", {}).values() for sid in ids)
    if reserved != (read(excluded) if excluded.is_file() else []):
        raise ValueError(f"{name}: excluded signatures differ from the reserved incremental identities")
    expected: dict[str, str] = {}
    for population in populations.values():
        for block, ids in population.items():
            for sid in ids:
                if sid in expected:
                    raise ValueError(f"{name}: prepared populations overlap at signature {sid!r}")
                expected[sid] = block
    if not blocks or expected != blocks:
        raise ValueError(f"{name}: prepared populations differ from Arrow signature/block membership")
    if correction is not None and correction["corrected_block_membership_sha256"] != block_membership_sha256(
        development
    ):
        raise ValueError(f"{name}: recorded population correction differs from the Arrow development population")

    roles = {DEV_SPLITS_ROLE: dev, "heldout_blocks": heldout}
    if reserved:
        roles[EXCLUDED_SIGNATURES_ROLE] = excluded
    return roles


def _check_heldout_pairs(path: Path, eligible: Collection[str]) -> None:
    """Require unique, labeled pairs whose endpoints belong to the outer test."""
    rows = read(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Held-out pairs must form a nonempty list: {path}")
    seen: set[tuple[str, str]] = set()
    for row in rows:
        left, right = row["signature_id_1"], row["signature_id_2"]
        if left not in eligible or right not in eligible:
            raise ValueError(f"Held-out pair uses signatures outside the held-out population: {path}")
        identity = (min(left, right), max(left, right))
        if left == right or identity in seen or type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError(f"Invalid or duplicate held-out pair: {path}")
        seen.add(identity)


def _fixed_pair_rows(path: Path) -> list[tuple[str, str, int]]:
    """Read pair IDs and labels using the trainer's CSV contract."""
    frame = cast(pd.DataFrame, ANDData.maybe_load_dataframe(str(path)))
    pairs = _map_fixed_pair_labels(frame, str(path))
    return [(left, right, int(label)) for left, right, label in pairs.itertuples(index=False, name=None)]


def _check_fixed_pairs(source: Path, roles: dict[str, Path], heldout: Path, signatures: Collection[str]) -> None:
    """Check the converted training labels and both representations of the held-out pairs."""
    for role in ("train_pairs", "val_pairs"):
        rows = _fixed_pair_rows(roles[role])
        if rows != _fixed_pair_rows(source / roles[role].name):
            raise ValueError(f"{source.name}: converted {role}.csv differs from the gated source")
        if any(left not in signatures or right not in signatures for left, right, _ in rows):
            raise ValueError(f"{source.name}: {role} contains a signature absent from Arrow")
    csv_path = source / "test_pairs.csv"
    if csv_path.is_file():
        csv_rows = sorted(
            (min(left, right), max(left, right), label) for left, right, label in _fixed_pair_rows(csv_path)
        )
        json_rows = sorted(
            (min(left, right), max(left, right), label)
            for left, right, label in (
                (row["signature_id_1"], row["signature_id_2"], row["label"]) for row in read(heldout)
            )
        )
        if csv_rows != json_rows:
            raise ValueError(f"{source.name}: gated test_pairs.csv differs from test_pairs.json")


def _signature_origins(manifest: Path) -> Iterator[tuple[str, str, int]]:
    """Read the paper and author position actually used by the featurizer."""
    with ArrowDataset.open(manifest.parent) as arrow, arrow.use() as lease, lease.open_file("signatures") as source:
        reader = ipc.open_file(source)
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            yield from zip(
                batch.column("signature_id").to_pylist(),
                batch.column("paper_id").to_pylist(),
                batch.column("author_position").to_pylist(),
                strict=True,
            )


def _check_augmentation_origins(roles: dict[str, dict[str, Path]]) -> None:
    """A reused omission or translation may not move a signature to another paper or author."""
    variants: dict[str, dict[str, tuple[str, int]]] = {}
    for key, paper, position in _signature_origins(roles["augmented"]["arrow"]):
        name, _, sid = key.partition("___")
        prefix = f"{key}___"
        if not sid or not paper.startswith(prefix) or not paper.removeprefix(prefix):
            raise ValueError(f"Invalid augmentation paper owner: {key}")
        # Augmentation-only MEDLINE supplies fixed pairs but no converted benchmark.
        if name == "medline" and name not in roles:
            continue
        if name == "augmented" or name not in roles:
            raise ValueError(f"Undeclared augmentation source: {name}")
        variants.setdefault(name, {})[sid] = (paper.removeprefix(prefix), position)
    for name, expected in variants.items():
        for sid, paper, position in _signature_origins(roles[name]["arrow"]):
            if sid in expected and expected.pop(sid) != (paper, position):
                raise ValueError(f"Stale augmentation paper or author position: {name} {sid}")
        if expected:
            raise ValueError(f"Augmentation source signature missing: {name} {next(iter(expected))}")


def _dataset_roles(
    name: str,
    *,
    gated: Path,
    work: Path,
    correction: dict[str, str] | None,
    source_hashes: dict[str, str],
    copies: dict[Path, Path],
) -> tuple[dict[str, Path], int]:
    """Verify one conversion and collect its small sidecars and plan roles."""
    pairwise = work / "pairwise"
    source = gated / ("augmented" if name == "augmented" else f"benchmark_source/{name}")
    directory = pairwise / name if name == "augmented" else work / "benchmarks" / name
    manifest = directory / "manifest.json"
    index_path = Path(os.path.relpath(work / "name_counts_index", directory)).as_posix()
    if read(manifest)["paths"].get("name_counts_index") != index_path:
        raise ValueError(f"{name}: Arrow manifest must reference the work root's name_counts_index")
    cluster_name = f"{name}_clusters.json"
    random_blocks = (source / cluster_name).is_file()
    heldout_path = (source if name == "augmented" else gated / "heldout" / name) / "test_pairs.json"
    observed = benchmark_source_digests(source, heldout_path)
    if source_hashes != observed:
        raise ValueError(f"{name}: dataset source digests differ from the gated permission receipt")
    require_gated_conversion(
        directory, source_hashes, fixed_pairs=not random_blocks, heldout_sha256=observed["heldout_pairs"]
    )
    sidecars = {"heldout_pairs": heldout_path}
    roles = {"arrow": manifest}
    with ArrowDataset.open(directory, require_specter=True, require_name_counts_index=True) as arrow:
        if random_blocks:
            blocks = _signature_blocks(arrow)
            sidecars.update(_random_block_sidecars(name, gated, blocks, correction))
            complete = blocks.keys()
            outer = read(sidecars["heldout_blocks"])
            pair_members = {sid for ids in outer.values() for sid in ids}
            roles["clusters"] = clusters = directory / cluster_name
            if sha256_file(clusters) != source_hashes["clusters"] or members(read(clusters)).keys() != complete:
                raise ValueError(f"{name}: Arrow benchmark clusters differ from the gated labels or signatures")
        else:
            complete = pair_members = read_arrow_signature_ids(arrow)
            roles.update({role: directory / f"{role}.csv" for role in ("train_pairs", "val_pairs")})
    _check_heldout_pairs(heldout_path, pair_members)
    if not random_blocks:
        _check_fixed_pairs(source, roles, heldout_path, complete)

    label_role = "clusters" if random_blocks else "train_pairs"
    unknown = load_unknown_signatures({label_role: source / roles[label_role].name})
    existing = resolve_unknown_signature_sidecar(directory)
    if not unknown.ids <= complete or (
        existing is not None and (unknown.path is None or existing.name != unknown.path.name)
    ):
        raise ValueError(f"{name}: unknown-signature list differs from the gated Arrow population")
    if unknown.path is not None:
        roles[UNKNOWN_SIGNATURES_ROLE] = target = directory / unknown.path.name
        copies[target] = unknown.path
    for role, path in sidecars.items():
        if role == "heldout_pairs":
            target = (directory if name == "augmented" else pairwise / "heldout" / name) / path.name
        else:
            target = pairwise / path.relative_to(gated)
        roles[role] = target
        copies[target] = path
    return roles, len(complete)


def _place_sidecar(source: Path, target: Path) -> None:
    """Publish exact sidecar bytes and accept an identical copy on retry."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, prefix=".sidecar-", delete=False) as stream:
            staged = Path(stream.name)
        try:
            shutil.copyfile(source, staged)
            os.link(staged, target)
        except FileExistsError:
            # A concurrent writer may have already placed the same bytes.
            pass
        finally:
            staged.unlink()
    if sha256_file(source) != sha256_file(target):
        raise FileExistsError(f"Sidecar differs from the existing file: {target}")


def write_model_plan(
    *,
    work_root: Path,
    prepared_root: Path | None = None,
    fixed_pair_root: Path | None = None,
    release_version: str,
    datasets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write a model plan against converted, permission-gated datasets in place."""
    work = work_root.resolve()
    gated = (prepared_root or work_root).resolve()
    pairwise = work / "pairwise"
    plan = pairwise / "model_plan.json"
    if plan.exists():
        raise FileExistsError(plan)
    if not release_version or release_version.strip() != release_version:
        raise ValueError("invalid release version")
    # Keep the published model-plan contract and its historical defaults. Only the
    # private calibration grid on eps_cal selects the deployment cut.
    eps = {
        "grid": [step / 100 for step in range(101)],
        "minimum_dataset_f1": 0.0,
        "minimum_signature_weighted_f1": 0.0,
        "precision_f1_tolerance": 0.001,
    }
    summary = read(gated / "population_summary.json")
    available = summary["datasets"]
    selected = tuple(available if datasets is None else datasets)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(DATASETS) & available.keys():
        raise ValueError(f"Expected unique gated benchmark datasets: {selected}")
    if (gated / "augmented").is_dir() or (pairwise / "augmented").is_dir():
        selected += ("augmented",)

    permission_path = gated / BENCHMARK_PERMISSIONS_NAME
    permission_digest = sha256_file(permission_path)
    permissions = permission_digests(permission_path)
    sources = benchmark_permission_sources(permission_path)
    corrections = load_population_corrections(gated)
    copies = {pairwise / BENCHMARK_PERMISSIONS_NAME: permission_path}
    if corrections:
        copies[pairwise / POPULATION_CORRECTIONS_NAME] = gated / POPULATION_CORRECTIONS_NAME
    roles: dict[str, dict[str, Path]] = {}
    counts = {}
    for name in selected:
        if name not in sources:
            raise ValueError(f"{name}: missing dataset source digests in {permission_path}")
        roles[name], counts[name] = _dataset_roles(
            name, gated=gated, work=work, correction=corrections.get(name), source_hashes=sources[name], copies=copies
        )
    if "augmented" in roles:
        # The converted copies can agree with each other even when the accepted
        # augmentation predates a correction to the source labels or folds.
        pairs = {split: _fixed_pair_rows(roles["augmented"][f"{split}_pairs"]) for split in ("train", "val")}
        pairs["test"] = [
            (row["signature_id_1"], row["signature_id_2"], row["label"])
            for row in read(gated / "augmented/test_pairs.json")
        ]
        validate_augmented_sources(
            pairs,
            gated,
            tuple(name for name in selected if name != "augmented"),
            seed=summary["seed"],
            fixed_pair_root=fixed_pair_root,
        )
        _check_augmentation_origins(roles)
    for target, source in copies.items():
        _place_sidecar(source, target)
    payload = {
        "release_version": release_version,
        "permissions_sha256": permission_digest,
        "eps": eps,
        "datasets": {
            name: {
                role: {"path": Path(os.path.relpath(path, pairwise)).as_posix(), "sha256": sha256_file(path)}
                for role, path in files.items()
            }
            for name, files in roles.items()
        },
    }
    write_fresh_json(plan, payload, sort_keys=False)
    return {"model_plan": str(plan), "signatures_by_dataset": counts, "permission_sha256": permissions}
