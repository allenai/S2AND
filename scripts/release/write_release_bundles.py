"""Publish inference and Minimal dataset bundles from the merged release work root."""

from __future__ import annotations

import argparse
import errno
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and._atomic_io import write_fresh_json  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_provenance import PROVENANCE_FILENAME  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_BUNDLE_KIND, infer_bundle_kind  # noqa: E402
from s2and.production_training_contract import ModelPlan, load_model_plan  # noqa: E402
from scripts.common.arrow_roots import read_json_object, write_root_manifest  # noqa: E402
from scripts.common.block_roles import (  # noqa: E402
    BLOCK_BINDINGS_FIELD,
    FIT_POOL_PROJECTION_VERSION,
    load_block_roles,
)
from scripts.common.email_redaction import redact_source_tree, scan_tree_for_plaintext_emails  # noqa: E402
from scripts.common.identity_ledger import INTAKE_SOURCE_RECORD  # noqa: E402
from scripts.common.plan_datasets import permission_digests  # noqa: E402
from scripts.common.release_root_checks import (  # noqa: E402
    INDEX_FILES,
    arrow_release_files,
    pairwise_release_files,
    release_name,
    require_directory_inventory,
    validate_release_root,
)
from scripts.common.stage0_invariants import require_fit_pool_coverage, require_linker_task_binding  # noqa: E402

_WINDOWS_NOT_SAME_DEVICE = 17
_LOCAL_PATH = re.compile(
    # Consume URLs whole so their scheme and absolute URL paths do not match.
    r"(?i)(?<![\w./\\])(?:"
    r"(?P<local>file:/|[a-z]:[\\/]|~[\w.-]*[\\/]|[\\/]{2}(?=[\w?.])"
    r"|/[\w.-]+/[\w.-]|\\[\w.-]+\\[\w.-])"
    r"|[a-z][a-z0-9+.-]+://[^\s<>\"'`,;]+)"
)
_TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".lgb", ".log", ".md", ".toml", ".txt", ".tsv", ".yaml", ".yml"}


def _place(source: Path, target: Path) -> None:
    """Hardlink an immutable file, or copy it across volumes."""
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Expected a regular release file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != _WINDOWS_NOT_SAME_DEVICE:
            raise
        shutil.copy2(source, target)


def _local_path_in(value: Any) -> bool:
    if isinstance(value, str):
        return any(match["local"] is not None for match in _LOCAL_PATH.finditer(value))
    if isinstance(value, dict):
        return any(_local_path_in(key) or _local_path_in(item) for key, item in value.items())
    return isinstance(value, list) and any(map(_local_path_in, value))


def _metadata_has_local_path(metadata: Mapping[bytes, bytes] | None) -> bool:
    return bool(metadata) and any(
        _local_path_in(value.decode("utf-8", errors="replace")) for value in metadata.values()
    )


def _field_has_local_path(field: pa.Field) -> bool:
    return _metadata_has_local_path(field.metadata) or any(
        _field_has_local_path(field.type.field(index)) for index in range(field.type.num_fields)
    )


def _check_artifact_paths(path: Path) -> None:
    raw_suffix = path.suffix.lower()
    if raw_suffix in {".arrow", ".parquet"}:
        footer_metadata = None
        if raw_suffix == ".arrow":
            with pa.memory_map(str(path), "r") as source:
                schema = pa.ipc.open_file(source).schema
        else:
            schema = pq.read_schema(path)
            raw_footer = pq.read_metadata(path).metadata
            if raw_footer:
                footer_metadata = {key: value for key, value in raw_footer.items() if key != b"ARROW:schema"}
        if _metadata_has_local_path(schema.metadata) or any(map(_field_has_local_path, schema)):
            raise ValueError(f"Machine-local path in {path.name} schema metadata")
        if _metadata_has_local_path(footer_metadata):
            raise ValueError(f"Machine-local path in {path.name} file metadata")
        return
    compressed = path.suffix.lower() == ".gz"
    suffix = (path.with_suffix("") if compressed else path).suffix.lower()
    if suffix not in _TEXT_SUFFIXES:
        return
    open_text = gzip.open if compressed else Path.open
    with open_text(path, "rt", encoding="utf-8") as stream:
        if suffix == ".json":
            found = _local_path_in(json.load(stream))
        elif suffix == ".jsonl":
            found = any(_local_path_in(json.loads(line)) for line in stream if line.strip())
        else:
            found = any(map(_local_path_in, stream))
    if found:
        raise ValueError(f"Machine-local path in {path.name}")


def _place_pairwise(data: Path, dataset: Path, plan: ModelPlan) -> None:
    files = pairwise_release_files(data, plan)
    # Allow private working artifacts elsewhere in the work root.
    selected = {path.parent for path in files if path.name in {"test_blocks.json", PROVENANCE_FILENAME}}
    for directory in selected:
        require_directory_inventory(data / directory, {path.name for path in files if path.parent == directory})
    for relative in sorted(files):
        source, target = data / relative, dataset / relative
        if relative.name == PROVENANCE_FILENAME:
            record = read_json_object(source)
            for entry in record["sources"].values():
                entry.pop("path", None)
            write_fresh_json(target, record)
        else:
            _place(source, target)
    legacy_test = dataset / "pairwise/heldout/augmented/test_pairs.json"
    augmented_test = dataset / "pairwise/augmented/test_pairs.json"
    if legacy_test.is_file() and not augmented_test.exists():
        _place(legacy_test, augmented_test)


def _place_model(source: Path, target: Path) -> None:
    if (source / "SMOKE_MODE_DO_NOT_SHIP.json").exists():
        raise ValueError("Cannot publish a model marked SMOKE_MODE_DO_NOT_SHIP")
    if (source / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").exists():
        raise ValueError("Cannot publish a model marked PROVISIONAL_CUTOFFS_DO_NOT_SHIP")
    manifest = source / "manifest.json"
    hashes = read_json_object(manifest)["sha256"]
    if infer_bundle_kind(hashes) != COMPLETE_BUNDLE_KIND:
        raise ValueError("Release requires a complete production model")
    for name in hashes:
        _place(source / name, target / name)
    _place(manifest, target / "manifest.json")


def _place_linker(
    data: Path,
    dataset: Path,
    tasks_path: Path,
    assignments: Path,
    requests_root: Path | None,
) -> None:
    manifest = read_json_object(tasks_path)
    roles = load_block_roles(assignments)
    table = manifest["tables"]["fit_pool"]
    blocks = table["blocks"]
    require_fit_pool_coverage(roles, blocks)
    if roles.evidence_sha256 is None:
        raise ValueError("Publishing linker tasks requires ledger-backed block roles")
    roles.require_assignment(manifest, context="Frozen linker tasks")
    bindings = manifest.get(BLOCK_BINDINGS_FIELD)
    selected_bindings = {block: bindings.get(block) for block in blocks} if isinstance(bindings, dict) else None
    roles.require_bindings({BLOCK_BINDINGS_FIELD: selected_bindings}, blocks, context="Frozen linker tasks")
    index = data / "name_counts_index"
    index_digest = sha256_file(index / "manifest.json")
    binding = require_linker_task_binding(manifest, index_sha256=index_digest)
    permissions = permission_digests(data / "pairwise/permissions.json")
    linker = dataset / "linker"
    tasks = linker / "tasks"
    _place(tasks_path.parent / table["path"], tasks / "fit_pool.parquet")
    public_blocks = {}
    for block, spec in blocks.items():
        name = release_name(block.replace(" ", "_"))
        source = tasks_path.parent / spec["arrow_dir"]
        if (
            source.is_symlink()
            or source.name != name
            or source.parent.name != "datasets"
            or (requests_root is not None and source.resolve() != requests_root / "datasets" / name)
        ):
            raise ValueError(f"Unexpected request dataset for fit_pool block {block!r}: {source}")
        files = arrow_release_files(source, index)
        require_directory_inventory(source, files, source_only={INTAKE_SOURCE_RECORD})
        receipt = source / INTAKE_SOURCE_RECORD
        if permission_digests(receipt) != permissions:
            raise ValueError(f"Request permission digests differ from pairwise/permissions.json for {block!r}")
        if read_json_object(receipt).get("dataset_manifest_sha256") != sha256_file(source / "manifest.json"):
            raise ValueError(f"Request receipt does not bind the Arrow manifest for {block!r}")
        request = linker / "requests/datasets" / name
        for file in sorted(files):
            _place(source / file, request / file)
        seed = f"seeds/{name}.parquet"
        _place(tasks_path.parent / spec["seeds"], tasks / seed)
        public_blocks[block] = {
            "arrow_dir": f"../requests/datasets/{name}",
            "arrow_generation_id": spec["arrow_generation_id"],
            "seeds": seed,
            "seeds_sha256": spec["seeds_sha256"],
            "counts": {"rows": spec["counts"]["rows"]},
        }
    write_fresh_json(
        tasks / "manifest.json",
        {
            **binding,
            "retrieval_top_k": manifest["retrieval_top_k"],
            "tables": {"fit_pool": {"path": "fit_pool.parquet", "sha256": table["sha256"], "blocks": public_blocks}},
        },
    )
    freeze = linker / "freeze"
    freeze.mkdir()
    write_fresh_json(
        freeze / "assignments.json",
        {
            "format_version": FIT_POOL_PROJECTION_VERSION,
            "roles": {"fit_pool": sorted(blocks)},
            "block_to_role": dict.fromkeys(blocks, "fit_pool"),
            "pairwise_validation_blocks": sorted(roles.pairwise_validation_blocks),
            "verification": {"cross_role_orcid_overlap": 0},
        },
    )


def _verify_privacy(output: Path, *, verify_plaintext: bool) -> None:
    for directory in ("benchmarks", "pairwise", "linker"):
        tree = output / "dataset" / directory
        if tree.is_dir():
            pending = redact_source_tree(tree, check_only=True)
            if any(pending.values()):
                raise ValueError(f"{directory}/ contains emails intake did not redact: {pending}")
    for path in output.rglob("*"):
        if path.is_file():
            _check_artifact_paths(path)
    if verify_plaintext and (findings := scan_tree_for_plaintext_emails(output, strict=True)):
        sample = ", ".join(f"{item['path']} ({item['location']})" for item in findings[:5])
        raise ValueError(f"Plaintext email scan found {len(findings)} match(es) or unreadable files: {sample}")


def _verify_user_root(output: Path, *, linker_training_report: Path | None) -> None:
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f"{output.name}.verify-") as temporary:
        view = Path(temporary)
        for bundle in ("inference", "dataset"):
            tree = output / bundle
            for path in tree.rglob("*"):
                if path.is_file() and not (bundle == "inference" and path.name == "LICENSE.txt"):
                    _place(path, view / path.relative_to(tree))
        validate_release_root(view, linker_training_report=linker_training_report)


def write_release_bundles(
    data_root: Path,
    output_root: Path,
    *,
    model: Path | None = None,
    linker_tasks: Path | None = None,
    requests_root: Path | None = None,
    block_role_assignments: Path | None = None,
    linker_training_report: Path | None = None,
    verify_no_plaintext_emails: bool = True,
) -> dict[str, Any]:
    """Stage immutable release inputs, verify the merged view, and publish atomically.

    Args:
        data_root: Work root with the frozen pairwise plan and shared index.
        output_root: New directory for the inference and dataset bundles.
        model: Complete production model directory.
        linker_tasks: Private manifest whose fit pool is projected into the release.
        requests_root: Optional request collection root to check against task paths.
        block_role_assignments: Full frozen assignments used to build the tasks.
        linker_training_report: Private receipt binding the fit tasks to the model.
        verify_no_plaintext_emails: Scan all staged files. Always scan when publishing a model.
    """
    if linker_tasks is not None and (model is None or block_role_assignments is None or linker_training_report is None):
        raise ValueError("--linker-tasks requires --model, --block-role-assignments, and --linker-training-report")
    if linker_tasks is None and any(
        value is not None for value in (requests_root, block_role_assignments, linker_training_report)
    ):
        raise ValueError(
            "--requests-root, --block-role-assignments, and --linker-training-report require --linker-tasks"
        )
    data = data_root.resolve()
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(output_root)
    final = output_root.resolve()
    final.parent.mkdir(parents=True, exist_ok=True)
    plan = load_model_plan(data / "pairwise/model_plan.json")
    version = plan.release_version
    if model is not None and Version(version).release >= (1, 5) and linker_tasks is None:
        raise ValueError(
            "Publishing a complete 1.5+ model requires --linker-tasks, --block-role-assignments, "
            "and --linker-training-report"
        )
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=f".{final.name}.staging-") as temporary:
        staging = Path(temporary) / "release"
        dataset, inference = staging / "dataset", staging / "inference"
        index = data / "name_counts_index"
        require_directory_inventory(index, INDEX_FILES)
        for name in sorted(INDEX_FILES):
            _place(index / name, inference / "name_counts_index" / name)
        license_path = data / "LICENSE.txt"
        if not license_path.exists():
            license_path = REPO_ROOT / "LICENSE-DATA"
        for tree in (inference, dataset):
            _place(license_path, tree / "LICENSE.txt")
        _place_pairwise(data, dataset, plan)
        if model is not None:
            _place_model(model, inference / f"production_model_v{version}")
        if linker_tasks is not None:
            assert block_role_assignments is not None
            _place_linker(
                data,
                dataset,
                linker_tasks,
                block_role_assignments,
                requests_root.resolve() if requests_root is not None else None,
            )
        write_root_manifest(
            dataset,
            dataset_manifests={
                name: f"benchmarks/{name}/manifest.json" for name in plan.datasets if name != "augmented"
            },
            release_version=version,
        )
        write_fresh_json(
            dataset / "checksums.json",
            {
                path.relative_to(dataset).as_posix(): sha256_file(path)
                for path in dataset.rglob("*")
                if path.is_file() and path != dataset / "manifest.json"
            },
        )
        _verify_privacy(staging, verify_plaintext=verify_no_plaintext_emails or model is not None)
        _verify_user_root(staging, linker_training_report=linker_training_report)
        bundle_files = {
            tree.name: [path for path in tree.rglob("*") if path.is_file()] for tree in (dataset, inference)
        }
        result = {
            "output_root": str(final),
            "files": {name: len(paths) for name, paths in bundle_files.items()},
            "bytes": {name: sum(path.stat().st_size for path in paths) for name, paths in bundle_files.items()},
            "model_plan_sha256": sha256_file(dataset / "pairwise/model_plan.json"),
        }
        if final.exists() or final.is_symlink():
            raise FileExistsError(final)
        staging.rename(final)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Work root with benchmarks, pairwise, and name_counts_index."
    )
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for the two release bundles.")
    parser.add_argument("--model", type=Path, help="Complete production model directory.")
    parser.add_argument("--linker-tasks", type=Path, help="Private linker_tasks.json to project to its fit pool.")
    parser.add_argument(
        "--requests-root", type=Path, help="Check that the tasks reference this private request collection."
    )
    parser.add_argument("--block-role-assignments", type=Path, help="Full frozen assignments used to build the tasks.")
    parser.add_argument(
        "--linker-training-report", type=Path, help="Private report binding the fit pool to the ranker."
    )
    parser.add_argument(
        "--no-verify-no-plaintext-emails",
        dest="verify_no_plaintext_emails",
        action="store_false",
        help="Skip the strict plaintext-email scan when staging data without a model.",
    )
    args = parser.parse_args(argv)
    try:
        result = write_release_bundles(**vars(args))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
