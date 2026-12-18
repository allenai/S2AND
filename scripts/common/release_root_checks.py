"""Validate a merged Arrow release root without network access."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import RAW_PLANNER_ARROW_BATCH_INDEX_KEYS, ArrowDataset, read_arrow_collection_root
from s2and.arrow_provenance import PROVENANCE_FILENAME
from s2and.name_counts_index import NameCountsIndex
from s2and.production_bundle_contract import PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES
from s2and.production_model import load_production_model
from s2and.production_training_contract import ModelPlan, load_model_plan, load_packaged_artifact_authority
from scripts.common.arrow_roots import read_json_object, resolved_manifest_artifact_path
from scripts.common.block_roles import load_block_roles
from scripts.common.stage0_invariants import (
    fit_pool_table,
    fit_pool_task_content_digest,
    require_linker_task_binding,
)
from scripts.common.unknown_signatures import resolve_unknown_signature_sidecar

INDEX_FILES = {"manifest.json", "first.bin", "last.bin", "first_last.bin", "last_first_initial.bin"}
TRAINING_CONFIG = PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES["pairwise_training_config"]
# Main-head supplement: numeric features, binary labels and aggregate counts only.
# Its private pair lists (B.parquet, L.parquet) are never published.
EXTRA_MAIN_TRAIN_DIR = "pairwise/extra_main_train"
EXTRA_MAIN_TRAIN_MANIFEST = "extra_main_train.json"
EXTRA_MAIN_TRAIN_NPZ = "extra_main_train.npz"
# Drive, UNC, rooted and home-relative paths.
_LOCAL_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/]|~[\\/])")


def release_name(name: str) -> str:
    """Require a portable, visible basename."""
    if (
        not name
        or name.startswith(".")
        or name.endswith((" ", "."))
        or any(ord(c) < 32 or c in '\\/:*?"<>|' for c in name)
    ):
        raise ValueError(f"Invalid release artifact name: {name!r}")
    return name


def public_fit_pool_block(
    block: str, *, arrow_generation_id: object, seeds_sha256: object, rows: object
) -> dict[str, Any]:
    """Return the published spec of one fit_pool block."""
    name = release_name(block.replace(" ", "_"))
    return {
        "arrow_dir": f"../requests/datasets/{name}",
        "arrow_generation_id": arrow_generation_id,
        "seeds": f"seeds/{name}.parquet",
        "seeds_sha256": seeds_sha256,
        "counts": {"rows": rows},
    }


def check_name_counts_path(manifest: Path, paths: Mapping[str, Any], index: Path) -> None:
    """Check that the recorded relative path reaches the shared index."""
    actual = resolved_manifest_artifact_path(manifest, paths.get("name_counts_index"), key="name_counts_index")
    if actual != index.resolve():
        raise ValueError(f"{manifest}: paths.name_counts_index must resolve to the publication root index {index}")


def arrow_release_files(directory: Path, index: Path, *, sidecars: Collection[str] = ()) -> set[str]:
    """Return the exact files allowed in a published Arrow dataset."""
    manifest = directory / "manifest.json"
    paths = read_json_object(manifest)["paths"]
    check_name_counts_path(manifest, paths, index)
    expected = {"name_counts_index": paths["name_counts_index"]}
    for table, index_key in RAW_PLANNER_ARROW_BATCH_INDEX_KEYS.items():
        stem = "specter2" if table == "specter" and paths.get(table) == "specter2.arrow" else table
        expected[table] = f"{stem}.arrow"
        expected[index_key] = f"{stem}.{index_key}.bin"
    # Converter manifests can also name the cluster labels and fixed pair files.
    for role, filename in (
        ("clusters", f"{directory.name}_clusters.json"),
        *((role, f"{role}.csv") for role in ("train_pairs", "val_pairs", "test_pairs")),
    ):
        if role in paths and filename in sidecars:
            expected[role] = filename
    if paths != expected:
        raise ValueError(f"Unexpected Arrow manifest paths: {manifest}")
    return {"manifest.json", *sidecars, *(path for key, path in paths.items() if key != "name_counts_index")}


def pairwise_release_files(root: Path, plan: ModelPlan) -> set[Path]:
    """Resolve the public paths a frozen model plan may use without rebinding it."""
    files = {Path("pairwise/model_plan.json"), Path("pairwise/permissions.json")}
    corrections = Path("pairwise/population_corrections.json")
    if (root / corrections).exists():
        files.add(corrections)
    for name, dataset in plan.datasets.items():
        release_name(name)
        augmented = name == "augmented"
        directory = Path("pairwise/augmented") if augmented else Path("benchmarks") / name
        heldout = Path("pairwise/heldout") / name
        roles = {
            "arrow": directory / "manifest.json",
            "heldout_pairs": (directory if augmented else heldout) / "test_pairs.json",
        }
        if dataset.split_mode == "fixed_pairs":
            sidecars = {"train_pairs.csv", "val_pairs.csv"}
            if "test_pairs" in read_json_object(root / roles["arrow"])["paths"]:
                sidecars.add("test_pairs.csv")
            roles.update({key: directory / f"{key}.csv" for key in ("train_pairs", "val_pairs")})
        else:
            sidecars = {f"{name}_clusters.json"}
            roles.update(
                clusters=directory / f"{name}_clusters.json",
                heldout_blocks=heldout / "test_blocks.json",
                dev_splits=Path("pairwise/dev_splits") / f"{name}.json",
            )
            if "excluded_signatures" in dataset.files:
                roles["excluded_signatures"] = Path("pairwise/excluded") / f"{name}.json"
        unknown = resolve_unknown_signature_sidecar(root / directory)
        if unknown is not None:
            roles["unknown_signatures"] = directory / unknown.name
            sidecars.add(unknown.name)
        if dataset.files != {role: root / path for role, path in roles.items()}:
            raise ValueError(f"Unexpected public model plan paths for {name!r}")
        files.update(roles.values())
        sidecars.add(PROVENANCE_FILENAME)
        files.update(
            directory / file
            for file in arrow_release_files(root / directory, root / "name_counts_index", sidecars=sidecars)
        )
    return files


def _json_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, nested in value.items():
            yield str(key)
            yield from _json_strings(nested)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item)


def check_extra_main_train(manifest: Path, binding: Any, index_digest: str) -> None:
    """Check an extra_main_train pair against the model's training-config binding.

    The trainer validated the format before recording its digests, so matching digests
    prove the published pair is the one the model was fitted on.

    Args:
        manifest: The ``extra_main_train.json`` to check; its NPZ sits beside it.
        binding: ``extra_main_train`` from the model's pairwise training configuration.
        index_digest: SHA-256 of the release's shared ``name_counts_index/manifest.json``.
    """
    if not isinstance(binding, Mapping):
        raise ValueError("Model training configuration has a malformed extra_main_train binding")
    if not manifest.is_file():
        raise ValueError(f"Missing {EXTRA_MAIN_TRAIN_MANIFEST}: {manifest}")
    if sha256_file(manifest) != binding.get("manifest_sha256"):
        raise ValueError(f"{EXTRA_MAIN_TRAIN_MANIFEST} differs from the model's extra_main_train.manifest_sha256")
    payload = read_json_object(manifest)
    if payload.get("npz_path") != EXTRA_MAIN_TRAIN_NPZ:
        raise ValueError(f"{EXTRA_MAIN_TRAIN_MANIFEST} npz_path must be {EXTRA_MAIN_TRAIN_NPZ!r}")
    npz = manifest.parent / EXTRA_MAIN_TRAIN_NPZ
    if (
        not npz.is_file()
        or sha256_file(npz) != binding.get("npz_sha256")
        or payload.get("npz_sha256") != binding.get("npz_sha256")
    ):
        raise ValueError(f"{EXTRA_MAIN_TRAIN_NPZ} is missing or differs from the model's extra_main_train.npz_sha256")
    if payload.get("name_counts_manifest_sha256") != index_digest:
        raise ValueError(f"{EXTRA_MAIN_TRAIN_MANIFEST} binds a different name_counts_index")
    if any(_LOCAL_PATH.match(value) for value in _json_strings(payload)):
        raise ValueError(f"{EXTRA_MAIN_TRAIN_MANIFEST} contains a local filesystem path")
    try:
        with np.load(npz, allow_pickle=False) as archive:
            if set(archive.files) != {"X", "y"}:
                raise ValueError(f"{EXTRA_MAIN_TRAIN_NPZ} must contain only numeric X and y arrays")
            for key in ("X", "y"):
                dtype = archive[key].dtype
                if not (np.issubdtype(dtype, np.number) or dtype == np.bool_):
                    raise ValueError(f"{EXTRA_MAIN_TRAIN_NPZ} array {key!r} must be numeric, got {dtype}")
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Cannot read {EXTRA_MAIN_TRAIN_NPZ} without pickle: {error}") from error


def _validate_extra_main_train(root: Path, binding: Any, index_digest: str) -> None:
    directory = root / EXTRA_MAIN_TRAIN_DIR
    if binding is None:
        if directory.exists():
            raise ValueError(f"{EXTRA_MAIN_TRAIN_DIR}/ requires a model trained with extra_main_train")
        return
    names = {path.name for path in directory.iterdir()} if directory.is_dir() else set()
    if names != {EXTRA_MAIN_TRAIN_MANIFEST, EXTRA_MAIN_TRAIN_NPZ}:
        raise ValueError(
            f"A model trained with extra_main_train requires exactly {EXTRA_MAIN_TRAIN_MANIFEST} and "
            f"{EXTRA_MAIN_TRAIN_NPZ} in {EXTRA_MAIN_TRAIN_DIR}/"
        )
    check_extra_main_train(directory / EXTRA_MAIN_TRAIN_MANIFEST, binding, index_digest)


def _open_arrow(directory: Path) -> str:
    try:
        with ArrowDataset.open(directory, require_specter=True, require_name_counts_index=True) as dataset:
            return dataset.generation_id
    except OSError as error:
        raise ValueError(f"Cannot open release Arrow dataset {directory}: {error}") from error


def _arrow_layout(root: Path) -> tuple[dict[str, Path], str, NameCountsIndex]:
    benchmarks, _, release_version = read_arrow_collection_root(root / "manifest.json")
    if release_version is None:
        raise ValueError("Expected an s2and_public_data root manifest")
    index_path = root / "name_counts_index"
    index = NameCountsIndex.open(index_path, verify=True)
    for manifest in benchmarks.values():
        check_name_counts_path(manifest, read_json_object(manifest)["paths"], index_path)
        _open_arrow(manifest.parent)
    return benchmarks, release_version, index


def _validate_linker(root: Path, index_digest: str) -> tuple[dict[str, Any], str]:
    linker = root / "linker"
    tasks = linker / "tasks"
    manifest = read_json_object(tasks / "manifest.json")
    binding = require_linker_task_binding(manifest, index_sha256=index_digest)
    roles = load_block_roles(linker / "freeze/assignments.json", allow_fit_pool_projection=True)
    if not roles.projected:
        raise ValueError("Published linker tasks require a fit_pool role projection")
    table = fit_pool_table(manifest, roles)
    for block, spec in table["blocks"].items():
        if _open_arrow(tasks / spec["arrow_dir"]) != spec["arrow_generation_id"]:
            raise ValueError(f"Frozen linker Arrow generation changed for {block!r}")
    # The content digest hashes the fit table and every seed file against the manifest.
    return binding, fit_pool_task_content_digest(manifest, manifest_dir=tasks)


def _validate_model(
    model: Path,
    plan: ModelPlan,
    index_digest: str,
    task_binding: Mapping[str, Any],
    content_digest: str,
) -> None:
    manifest = read_json_object(model / "manifest.json")
    if manifest["release_version"] != plan.release_version:
        raise ValueError("Model release_version differs from the model plan")
    config = read_json_object(model / TRAINING_CONFIG)
    if "mined_pairs" in config:
        raise ValueError("Cannot publish a model trained with mined_pairs")
    if config.get("model_plan_content_sha256") != plan.content_sha256:
        raise ValueError("Model training configuration binds a different model plan")
    if config.get("source_dataset_names") != list(plan.datasets):
        raise ValueError("Model training configuration binds a different model plan dataset order")
    _validate_extra_main_train(model.parent, config.get("extra_main_train"), index_digest)
    authority = load_packaged_artifact_authority(name_counts_index_root=model.parent / "name_counts_index")
    clusterer = load_production_model(model, n_jobs=1, expected_artifact_hashes=authority.hashes)
    if clusterer.feature_contract.get("name_counts_manifest_sha256") != index_digest:
        raise ValueError("Model name_counts_manifest_sha256 differs from the packaged index")
    artifact = clusterer.incremental_linker_artifact
    assert artifact is not None  # Loading a complete bundle requires a linker.
    expected = {
        "pairwise_bundle_binding_digest": artifact.pairwise_bundle_binding_digest,
        "use_default_constraints_as_supervision": clusterer.use_default_constraints_as_supervision,
    }
    if any(task_binding[key] != value for key, value in expected.items()):
        raise ValueError("Published linker task binding differs from the production model")
    # A smoke fit records no content digest, so it fails here even without its marker.
    if artifact.fit_pool_task_content_sha256 != content_digest:
        raise ValueError("Published linker fit_pool_task_content_sha256 does not match the production model")


def _validate_files(root: Path, model: Path) -> None:
    checksums = read_json_object(root / "checksums.json")
    for path, digest in checksums.items():
        if sha256_file(root / path) != digest:
            raise ValueError(f"Dataset checksum mismatch: {path}")
    # An upload prefix can keep objects from an earlier attempt, so the listing must be exact.
    expected = {"manifest.json", "checksums.json", *checksums, *(f"name_counts_index/{name}" for name in INDEX_FILES)}
    if model.exists():
        hashes = read_json_object(model / "manifest.json")["sha256"]
        expected.update(f"{model.name}/{name}" for name in ("manifest.json", *hashes))
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError(f"Unexpected or missing release files: {sorted(actual ^ expected)[:5]}")


def validate_release_root(release_root: Path) -> dict[str, Any]:
    """Check a merged 1.5+ release root, including the shared index.

    The check opens every Arrow dataset against the shared index, verifies the plan's file
    digests, binds the model to the plan, the index, the published fit pool, and any
    ``extra_main_train`` supplement, verifies ``checksums.json``, and rejects files that no
    manifest lists. Validate releases before 1.5 with the s2and revision that published them.
    """
    root = release_root.resolve()
    benchmarks, version, index = _arrow_layout(root)
    plan = load_model_plan(root / "pairwise/model_plan.json")
    if plan.permissions_sha256 is None:
        raise ValueError("Published release requires a model plan that binds pairwise/permissions.json")
    if plan.release_version != version:
        raise ValueError("Model plan release_version differs from the dataset root")
    if "augmented" in plan.datasets:
        manifest = plan.datasets["augmented"].files["arrow"]
        check_name_counts_path(manifest, read_json_object(manifest)["paths"], root / "name_counts_index")
        _open_arrow(manifest.parent)

    model = root / f"production_model_v{version}"
    has_linker = (root / "linker").exists()
    if has_linker and not model.is_dir():
        raise ValueError("Published linker tasks require the complete production model")
    if model.exists():
        if not has_linker:
            raise ValueError("A complete release model requires linker/ artifacts")
        binding, content_digest = _validate_linker(root, index.manifest_sha256)
        _validate_model(model, plan, index.manifest_sha256, binding, content_digest)
    else:
        _validate_extra_main_train(root, None, index.manifest_sha256)
    _validate_files(root, model)
    return {"release_root": str(root), "dataset_manifest_count": len(benchmarks)}
