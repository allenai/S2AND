"""Validate a merged Arrow release root without network access."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from packaging.version import Version

from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.arrow_inputs import RAW_PLANNER_ARROW_BATCH_INDEX_KEYS, ArrowDataset, read_arrow_collection_root
from s2and.arrow_provenance import PROVENANCE_FILENAME
from s2and.arrow_schema import _contract_tables
from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K
from s2and.name_counts_index import NameCountsIndex
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES, PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES
from s2and.production_model import load_production_model
from s2and.production_training_contract import ModelPlan, load_model_plan, load_packaged_artifact_authority
from scripts.common.arrow_roots import read_json_object, resolved_manifest_artifact_path
from scripts.common.block_roles import load_block_roles
from scripts.common.plan_datasets import (
    benchmark_permission_sources,
    load_population_corrections,
    permission_digests,
    require_arrow_plan,
    require_gated_conversion,
)
from scripts.common.stage0_invariants import (
    fit_pool_task_content_digest,
    require_fit_pool_coverage,
    require_linker_task_binding,
)
from scripts.common.unknown_signatures import resolve_unknown_signature_sidecar
from scripts.linker.build_linker_task_tables import TASK_COLUMNS

DATASET_ROOT_FILES = {"manifest.json", "checksums.json", "LICENSE.txt"}
INDEX_FILES = {"manifest.json", "first.bin", "last.bin", "first_last.bin", "last_first_initial.bin"}
TRAINING_CONFIG = PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES["pairwise_training_config"]
LINKER_BOOSTER = COMPLETE_MANIFEST_FILES["incremental_linker_booster"]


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
        roles = {"arrow": directory / "manifest.json"}
        heldout = Path("pairwise/heldout") / name
        if dataset.split_mode == "fixed_pairs":
            sidecars = {"train_pairs.csv", "val_pairs.csv"}
            if "test_pairs" in read_json_object(root / roles["arrow"])["paths"]:
                sidecars.add("test_pairs.csv")
            roles.update({key: directory / f"{key}.csv" for key in ("train_pairs", "val_pairs")})
            # Preserve the plan produced before test pairs moved alongside the augmented tables.
            heldout_pairs = heldout / "test_pairs.json"
            roles["heldout_pairs"] = (
                directory / "test_pairs.json"
                if augmented and dataset.files["heldout_pairs"] != root / heldout_pairs
                else heldout_pairs
            )
        else:
            sidecars = {f"{name}_clusters.json"}
            roles.update(
                clusters=directory / f"{name}_clusters.json",
                heldout_blocks=heldout / "test_blocks.json",
                heldout_pairs=heldout / "test_pairs.json",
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
        # Include the augmented test pairs beside its Arrow tables in every publication.
        if augmented and (root / directory / "test_pairs.json").exists():
            sidecars.add("test_pairs.json")
        sidecars.add(PROVENANCE_FILENAME)
        files.update(
            directory / file
            for file in arrow_release_files(root / directory, root / "name_counts_index", sidecars=sidecars)
        )
    return files


def require_directory_inventory(directory: Path, files: Collection[str], *, source_only: Collection[str] = ()) -> None:
    """Require the declared regular files and their parent directories."""
    required = {Path(name) for name in files}
    allowed = required | {Path(name) for name in source_only}
    directories = {parent for path in allowed for parent in path.parents} - {Path(".")}
    children = {path.relative_to(directory): path for path in directory.rglob("*")}
    unexpected = children.keys() - allowed - directories
    if directory.is_symlink() or unexpected:
        raise ValueError(f"Unexpected release files in {directory}: {sorted(path.as_posix() for path in unexpected)}")
    if missing := required - children.keys():
        raise ValueError(f"Missing release files in {directory}: {sorted(path.as_posix() for path in missing)}")
    if any(
        path.is_symlink() or not (path.is_dir() if name in directories else path.is_file())
        for name, path in children.items()
    ):
        raise ValueError(f"Expected regular release files in {directory}")


def _require_columns(path: Path, columns: list[str], allowed: set[str], *, exact: bool = False) -> None:
    extra = set(columns) - allowed
    if extra or len(columns) != len(set(columns)):
        raise ValueError(f"Unexpected columns in {path.name}: {sorted(extra)}")
    if exact and set(columns) != allowed:
        raise ValueError(f"Missing columns in {path.name}: {sorted(allowed - set(columns))}")


def _require_arrow_columns(manifest: Path) -> None:
    paths = read_json_object(manifest)["paths"]
    contract = _contract_tables()
    for table in RAW_PLANNER_ARROW_BATCH_INDEX_KEYS:
        path = manifest.parent / paths[table]
        with pa.memory_map(str(path), "r") as source:
            _require_columns(
                path, pa.ipc.open_file(source).schema.names, {column["name"] for column in contract[table]}
            )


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
    if not (root / "LICENSE.txt").is_file():
        raise ValueError(f"Missing release license: {root / 'LICENSE.txt'}")
    index_path = root / "name_counts_index"
    index = NameCountsIndex.open(index_path, verify=True)
    for manifest in benchmarks.values():
        check_name_counts_path(manifest, read_json_object(manifest)["paths"], index_path)
        _open_arrow(manifest.parent)
    return benchmarks, release_version, index


def _metrics(root: Path, benchmarks: Mapping[str, Path]) -> dict[str, Any]:
    return {
        "release_root": str(root),
        "dataset_manifest_count": len(benchmarks),
        "name_counts_index": str(root / "name_counts_index"),
        "network_access": False,
    }


def validate_arrow_layout(release_root: Path) -> dict[str, Any]:
    """Check the root manifest, benchmark Arrow datasets, and shared index."""
    root = release_root.resolve()
    benchmarks, _, _ = _arrow_layout(root)
    return _metrics(root, benchmarks)


def _validate_linker(root: Path, index_digest: str) -> tuple[set[Path], dict[str, Any], str]:
    linker = root / "linker"
    tasks = linker / "tasks"
    manifest = read_json_object(tasks / "manifest.json")
    binding = require_linker_task_binding(manifest, index_sha256=index_digest)
    if (
        manifest.keys() != {"tables", "retrieval_top_k", *binding}
        or manifest["tables"].keys() != {"fit_pool"}
        or manifest["retrieval_top_k"] != DEFAULT_RETRIEVAL_TOP_K
    ):
        raise ValueError("Published linker tasks must contain only the fit_pool table and its public binding")
    table = manifest["tables"]["fit_pool"]
    if table.keys() != {"path", "sha256", "blocks"} or table["path"] != "fit_pool.parquet":
        raise ValueError("Unexpected published fit_pool table")
    roles_path = linker / "freeze/assignments.json"
    roles = load_block_roles(roles_path, allow_fit_pool_projection=True)
    if not roles.projected:
        raise ValueError("Published linker tasks require a fit_pool role projection")
    require_fit_pool_coverage(roles, table["blocks"])

    files = {roles_path, tasks / "manifest.json", tasks / "fit_pool.parquet"}
    counts = {}
    for block, spec in table["blocks"].items():
        name = release_name(block.replace(" ", "_"))
        request = linker / "requests/datasets" / name
        seed = tasks / "seeds" / f"{name}.parquet"
        if (
            spec.keys() != {"arrow_dir", "arrow_generation_id", "seeds", "seeds_sha256", "counts"}
            or spec["arrow_dir"] != f"../requests/datasets/{name}"
            or spec["seeds"] != f"seeds/{name}.parquet"
            or spec["counts"].keys() != {"rows"}
        ):
            raise ValueError(f"Unexpected published fit_pool paths or fields for {block!r}")
        request_files = arrow_release_files(request, root / "name_counts_index")
        files.update(request / filename for filename in request_files)
        files.add(seed)
        _require_arrow_columns(request / "manifest.json")
        _require_columns(seed, pq.read_schema(seed).names, {"signature_id", "component_key"}, exact=True)
        if _open_arrow(request) != spec["arrow_generation_id"]:
            raise ValueError(f"Frozen linker Arrow generation changed for {block!r}")
        rows = spec["counts"]["rows"]
        if type(rows) is not int or rows < 0:
            raise ValueError(f"Invalid fit_pool row count for {block!r}")
        if rows:
            counts[block] = rows

    table_path = tasks / "fit_pool.parquet"
    actual: Counter[str] = Counter()
    with pq.ParquetFile(table_path) as parquet:
        _require_columns(table_path, parquet.schema_arrow.names, set(TASK_COLUMNS), exact=True)
        for batch in parquet.iter_batches(columns=["dataset"], use_threads=False):
            actual.update({row["values"]: row["counts"] for row in batch.column("dataset").value_counts().to_pylist()})
    if not actual or actual != counts:
        raise ValueError("Rows in fit_pool.parquet do not match the frozen fit_pool block counts")
    return (
        {path.relative_to(root) for path in files},
        binding,
        fit_pool_task_content_digest(manifest, manifest_dir=tasks),
    )


def _validate_model(
    model: Path,
    plan: ModelPlan,
    index_digest: str,
    task_binding: Mapping[str, Any],
    content_digest: str | None,
    training_report: Path | None,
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
    if task_binding and any(task_binding[key] != value for key, value in expected.items()):
        raise ValueError("Published linker task binding differs from the production model")
    if content_digest is not None:
        recorded_content_digest = artifact.fit_pool_task_content_sha256
        require_v15 = Version(manifest["release_version"]).release >= (1, 5)
        if (require_v15 and recorded_content_digest != content_digest) or (
            recorded_content_digest is not None and recorded_content_digest != content_digest
        ):
            raise ValueError("Published linker fit_pool_task_content_sha256 does not match the production model")
    if training_report is not None:
        report = read_json_object(training_report)
        if report.get("smoke_mode") is not False or report.get("max_query_groups_per_table") is not None:
            raise ValueError("Cannot publish a model with a smoke-mode or query-limited linker training report")
        for key, value in {
            **expected,
            "ranker_booster_sha256": manifest["sha256"][LINKER_BOOSTER],
            "target_spec_digest": artifact.target_spec_digest,
        }.items():
            if report.get(key) is None or report[key] != value:
                raise ValueError(f"Linker training report {key} does not match the published tasks and model")


def _validate_checksums(root: Path, files: set[Path], model_name: str) -> None:
    dirs = {parent for path in files for parent in path.parents} - {Path(".")}
    actual = set()
    for child in root.iterdir():
        if child.name in {"name_counts_index", model_name}:
            continue
        for path in (child, *child.rglob("*")) if child.is_dir() else (child,):
            relative = path.relative_to(root)
            if path.is_symlink() or relative not in (dirs if path.is_dir() else files) or not path.exists():
                raise ValueError(f"Unexpected public dataset artifact: {relative}")
            if path.is_file():
                actual.add(relative)
    if actual != files:
        raise ValueError(f"Missing public dataset artifacts: {sorted(files - actual)}")
    checksums = read_json_object(root / "checksums.json")
    if checksums.keys() != {path.as_posix() for path in files} - {"manifest.json", "checksums.json"}:
        raise ValueError("Dataset checksum inventory does not match the public files")
    for path, digest in checksums.items():
        if not is_lowercase_sha256(digest) or sha256_file(root / path) != digest:
            raise ValueError(f"Dataset checksum mismatch: {path}")


def validate_release_root(release_root: Path, *, linker_training_report: Path | None = None) -> dict[str, Any]:
    """Check a merged release and optionally verify the private publication receipt."""
    root = release_root.resolve()
    benchmarks, version, index = _arrow_layout(root)
    model = root / f"production_model_v{version}"
    plan_path = root / "pairwise/model_plan.json"
    checksums = root / "checksums.json"
    require_v15 = Version(version).release >= (1, 5)
    if require_v15 and not checksums.is_file():
        raise ValueError("Published release requires dataset/checksums.json")
    index_path = root / "name_counts_index"
    index_files = read_json_object(index_path / "manifest.json")["files"]
    require_directory_inventory(index_path, {"manifest.json", *(f"{release_name(name)}.bin" for name in index_files)})
    plan = load_model_plan(plan_path) if plan_path.is_file() else None
    files = {Path(name) for name in DATASET_ROOT_FILES}
    if checksums.is_file():
        if plan is None or (require_v15 and plan.permissions_sha256 is None):
            raise ValueError("Published release requires a model plan that binds pairwise/permissions.json")
        files.update(pairwise_release_files(root, plan))
        permissions_path = root / "pairwise/permissions.json"
        permission_digests(permissions_path)
        source_hashes = benchmark_permission_sources(permissions_path)
        for name, dataset in plan.datasets.items():
            if name not in source_hashes:
                raise ValueError(f"{name}: missing dataset source digests in {permissions_path}")
            require_gated_conversion(
                dataset.files["arrow"].parent,
                source_hashes[name],
                fixed_pairs=dataset.split_mode == "fixed_pairs",
                heldout_sha256=dataset.sha256["heldout_pairs"],
            )
        load_population_corrections(root / "pairwise")

    for manifest in benchmarks.values():
        _require_arrow_columns(manifest)
    if plan is not None:
        require_arrow_plan(plan.datasets)
        if plan.release_version != version:
            raise ValueError("Model plan release_version differs from the dataset root")
        expected = {name: data.files["arrow"] for name, data in plan.datasets.items() if name != "augmented"}
        if expected != benchmarks:
            raise ValueError("Published benchmarks do not match the model plan")
        if "augmented" in plan.datasets:
            augmented = plan.datasets["augmented"]
            manifest = augmented.files["arrow"]
            check_name_counts_path(manifest, read_json_object(manifest)["paths"], root / "name_counts_index")
            _open_arrow(manifest.parent)
            _require_arrow_columns(manifest)
            public_pairs = manifest.parent / "test_pairs.json"
            if checksums.is_file() and public_pairs != augmented.files["heldout_pairs"]:
                if not public_pairs.is_file() or sha256_file(public_pairs) != augmented.sha256["heldout_pairs"]:
                    raise ValueError("Augmented test_pairs.json differs from the frozen held-out pairs")

    binding: dict[str, Any] = {}
    content_digest = None
    if (root / "linker").exists():
        linker_files, binding, content_digest = _validate_linker(root, index.manifest_sha256)
        files.update(linker_files)
        if not model.is_dir():
            raise ValueError("Published linker tasks require the complete production model")
    if model.exists():
        if require_v15 and not (root / "linker").is_dir():
            raise ValueError("A complete 1.5+ release model requires linker/ artifacts")
        if plan is None:
            raise ValueError("Complete production model requires a published model plan")
        hashes = read_json_object(model / "manifest.json")["sha256"]
        require_directory_inventory(model, {"manifest.json", *hashes})
        _validate_model(model, plan, index.manifest_sha256, binding, content_digest, linker_training_report)
    if checksums.is_file():
        _validate_checksums(root, files, model.name)
    return _metrics(root, benchmarks)
