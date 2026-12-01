"""Bind gated benchmark populations to the Arrow datasets used for fitting."""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pyarrow.ipc as ipc

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_provenance import verify_conversion_provenance
from s2and.arrow_schema import validate_arrow_schema
from s2and.feature_port import read_arrow_signature_ids
from s2and.production_training_contract import (
    DEV_SPLITS_ROLE,
    EXCLUDED_SIGNATURES_ROLE,
    UNKNOWN_SIGNATURES_ROLE,
    block_membership_sha256,
    load_development_splits,
    parse_eps_policy,
)
from scripts.common.plan_datasets import (
    BENCHMARK_PERMISSIONS_NAME,
    POPULATION_CORRECTIONS_NAME,
    load_population_corrections,
)
from scripts.common.unknown_signatures import load_unknown_signatures, resolve_unknown_signature_sidecar
from scripts.pairwise.prepare_pairwise_inputs import DATASETS, Blocks, development_splits, members, read

DEFAULT_EPS_GRID = tuple(step / 100 for step in range(101))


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
    if load_development_splits(dev) != tuple(development_splits(populations).values()):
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


def _dataset_roles(
    name: str,
    *,
    gated: Path,
    work: Path,
    correction: dict[str, str] | None,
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
    source_hashes = {
        role: sha256_file(source / f"{name}_{suffix}")
        for role, suffix in (
            ("signatures", "signatures.json"),
            ("papers", "papers.json"),
            ("specter_embeddings", "specter2.pkl"),
        )
    }
    cluster_name = f"{name}_clusters.json"
    random_blocks = (source / cluster_name).is_file()
    if random_blocks:
        source_hashes["clusters"] = sha256_file(source / cluster_name)
    verify_conversion_provenance(directory, expected_source_sha256=source_hashes)

    heldout_path = (source if name == "augmented" else gated / "heldout" / name) / "test_pairs.json"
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
        # Augmented held-out pairs use the same layout as benchmark held-out pairs.
        target = (
            pairwise / "heldout" / name / path.name if role == "heldout_pairs" else pairwise / path.relative_to(gated)
        )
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
    release_version: str,
    datasets: Sequence[str] | None = None,
    eps_grid: Sequence[float] = DEFAULT_EPS_GRID,
    minimum_dataset_f1: float = 0.0,
    minimum_signature_weighted_f1: float = 0.0,
    precision_f1_tolerance: float = 0.001,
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
    eps = {
        "grid": list(eps_grid),
        "minimum_dataset_f1": minimum_dataset_f1,
        "minimum_signature_weighted_f1": minimum_signature_weighted_f1,
        "precision_f1_tolerance": precision_f1_tolerance,
    }
    parse_eps_policy(eps)
    available = read(gated / "population_summary.json")["datasets"]
    selected = tuple(available if datasets is None else datasets)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(DATASETS) & available.keys():
        raise ValueError(f"Expected unique gated benchmark datasets: {selected}")
    if (gated / "augmented").is_dir() or (pairwise / "augmented").is_dir():
        selected += ("augmented",)

    permission_path = gated / BENCHMARK_PERMISSIONS_NAME
    permissions = read(permission_path)["permission_sha256"]
    if permissions.keys() != {"s2ag", "abstracts"} or not all(map(is_lowercase_sha256, permissions.values())):
        raise ValueError(f"Invalid benchmark permission digests: {permission_path}")
    corrections = load_population_corrections(gated)
    copies = {pairwise / BENCHMARK_PERMISSIONS_NAME: permission_path}
    if corrections:
        copies[pairwise / POPULATION_CORRECTIONS_NAME] = gated / POPULATION_CORRECTIONS_NAME
    roles: dict[str, dict[str, Path]] = {}
    counts = {}
    for name in selected:
        roles[name], counts[name] = _dataset_roles(
            name, gated=gated, work=work, correction=corrections.get(name), copies=copies
        )
    for target, source in copies.items():
        _place_sidecar(source, target)
    payload = {
        "release_version": release_version,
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
