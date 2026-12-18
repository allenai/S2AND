"""Publish inference and Minimal dataset bundles from the merged release work root."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and._atomic_io import rename_with_retry, write_fresh_json  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_inputs import RAW_PLANNER_ARROW_BATCH_INDEX_KEYS  # noqa: E402
from s2and.arrow_provenance import PROVENANCE_FILENAME  # noqa: E402
from s2and.arrow_schema import _contract_tables  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_BUNDLE_KIND, infer_bundle_kind  # noqa: E402
from s2and.production_training_contract import ModelPlan, load_model_plan  # noqa: E402
from scripts.common.arrow_roots import read_json_object, write_root_manifest  # noqa: E402
from scripts.common.block_roles import (  # noqa: E402
    FIT_POOL_PROJECTION_VERSION,
    ROLE_SHA256_FIELD,
    assignment_digest,
    load_block_roles,
)
from scripts.common.email_redaction import scan_tree_for_plaintext_emails  # noqa: E402
from scripts.common.identity_ledger import INTAKE_SOURCE_RECORD  # noqa: E402
from scripts.common.plan_datasets import permission_digests  # noqa: E402
from scripts.common.release_evidence import require_clear  # noqa: E402
from scripts.common.release_root_checks import (  # noqa: E402
    EXTRA_MAIN_TRAIN_DIR,
    EXTRA_MAIN_TRAIN_MANIFEST,
    EXTRA_MAIN_TRAIN_NPZ,
    INDEX_FILES,
    TRAINING_CONFIG,
    arrow_release_files,
    check_extra_main_train,
    pairwise_release_files,
    public_fit_pool_block,
    release_name,
    validate_release_root,
)
from scripts.common.stage0_invariants import (  # noqa: E402
    PROVISIONAL_CUTOFFS_MARKER,
    fit_pool_table,
    require_linker_task_binding,
)

_WINDOWS_NOT_SAME_DEVICE = 17


def _place(source: Path, target: Path) -> None:
    """Hardlink an immutable file, or copy it across volumes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != _WINDOWS_NOT_SAME_DEVICE:
            raise
        shutil.copy2(source, target)


def _place_pairwise(data: Path, dataset: Path, plan: ModelPlan) -> None:
    for relative in sorted(pairwise_release_files(data, plan)):
        source, target = data / relative, dataset / relative
        if relative.name == PROVENANCE_FILENAME:
            record = read_json_object(source)
            for entry in record["sources"].values():
                entry.pop("path", None)
            write_fresh_json(target, record)
        else:
            _place(source, target)


def _place_model(source: Path, target: Path) -> None:
    manifest = source / "manifest.json"
    hashes = read_json_object(manifest)["sha256"]
    if infer_bundle_kind(hashes) != COMPLETE_BUNDLE_KIND:
        raise ValueError("Release requires a complete production model")
    for name in hashes:
        _place(source / name, target / name)
    _place(manifest, target / "manifest.json")


def _place_extra_main_train(source: Path | None, dataset: Path, model: Path, index_digest: str) -> None:
    """Stage the model's bound main-head supplement, never the private pair lists beside it."""
    binding = read_json_object(model / TRAINING_CONFIG).get("extra_main_train")
    if binding is None:
        if source is not None:
            raise ValueError("--extra-main-train was given, but the model was trained without extra_main_train")
        return
    if source is None:
        raise ValueError("The model was trained with extra_main_train; pass its --extra-main-train")
    manifest = source / EXTRA_MAIN_TRAIN_MANIFEST if source.is_dir() else source
    check_extra_main_train(manifest, binding, index_digest)
    target = dataset / EXTRA_MAIN_TRAIN_DIR
    _place(manifest, target / EXTRA_MAIN_TRAIN_MANIFEST)
    _place(manifest.parent / EXTRA_MAIN_TRAIN_NPZ, target / EXTRA_MAIN_TRAIN_NPZ)


def _require_contract_columns(manifest: Path) -> None:
    """Reject request columns outside the Arrow contract; the email scan cannot see a numeric extra."""
    paths = read_json_object(manifest)["paths"]
    contract = _contract_tables()
    for table in RAW_PLANNER_ARROW_BATCH_INDEX_KEYS:
        path = manifest.parent / paths[table]
        with pa.memory_map(str(path), "r") as source:
            extra = set(pa.ipc.open_file(source).schema.names) - {column["name"] for column in contract[table]}
        if extra:
            raise ValueError(f"Unexpected columns in {path.name}: {sorted(extra)}")


def _place_linker(
    data: Path,
    dataset: Path,
    tasks_path: Path,
    assignments: Path,
) -> None:
    manifest = read_json_object(tasks_path)
    roles = load_block_roles(assignments)
    table = fit_pool_table(manifest, roles)
    blocks = table["blocks"]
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
        if source.name != name or source.parent.name != "datasets":
            raise ValueError(f"Unexpected request dataset for fit_pool block {block!r}: {source}")
        files = arrow_release_files(source, index)
        _require_contract_columns(source / "manifest.json")
        receipt = source / INTAKE_SOURCE_RECORD
        if permission_digests(receipt) != permissions:
            raise ValueError(f"Request permission digests differ from pairwise/permissions.json for {block!r}")
        if read_json_object(receipt).get("dataset_manifest_sha256") != sha256_file(source / "manifest.json"):
            raise ValueError(f"Request receipt does not bind the Arrow manifest for {block!r}")
        request = linker / "requests/datasets" / name
        for file in sorted(files):
            _place(source / file, request / file)
        public_blocks[block] = public_fit_pool_block(
            block,
            arrow_generation_id=spec["arrow_generation_id"],
            seeds_sha256=spec["seeds_sha256"],
            rows=spec["counts"]["rows"],
        )
        _place(tasks_path.parent / spec["seeds"], tasks / public_blocks[block]["seeds"])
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
        },
    )


def _verify_no_plaintext_emails(output: Path) -> None:
    if findings := scan_tree_for_plaintext_emails(output, strict=True):
        sample = ", ".join(f"{item['path']} ({item['location']})" for item in findings[:5])
        raise ValueError(f"Plaintext email scan found {len(findings)} match(es) or unreadable files: {sample}")


def _verify_user_root(output: Path) -> None:
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f"{output.name}.verify-") as temporary:
        view = Path(temporary)
        for bundle in ("inference", "dataset"):
            tree = output / bundle
            for path in tree.rglob("*"):
                if path.is_file() and not (bundle == "inference" and path.name == "LICENSE.txt"):
                    _place(path, view / path.relative_to(tree))
        validate_release_root(view)


def write_release_bundles(
    data_root: Path,
    output_root: Path,
    *,
    model: Path | None = None,
    linker_tasks: Path | None = None,
    block_role_assignments: Path | None = None,
    decision: Path | None = None,
    extra_main_train: Path | None = None,
) -> dict[str, Any]:
    """Stage immutable release inputs, verify the merged view, and publish atomically.

    Args:
        data_root: Work root with the frozen pairwise plan and shared index.
        output_root: New directory for the inference and dataset bundles.
        model: Complete production model directory.
        linker_tasks: Private manifest whose fit pool is projected into the release.
        block_role_assignments: Full frozen assignments used to build the tasks.
        decision: Private final approval for a complete 1.5 model, never included in either bundle.
        extra_main_train: ``extra_main_train.json`` (or its directory) that the model's training
            configuration binds. Only it and its NPZ are published, never the private pair lists.
    """
    if linker_tasks is not None and (model is None or block_role_assignments is None):
        raise ValueError("--linker-tasks requires --model and --block-role-assignments")
    if linker_tasks is None and block_role_assignments is not None:
        raise ValueError("--block-role-assignments requires --linker-tasks")
    if model is not None and linker_tasks is None:
        raise ValueError("Publishing a complete model requires --linker-tasks and --block-role-assignments")
    if decision is not None and model is None:
        raise ValueError("--decision requires --model")
    if extra_main_train is not None and model is None:
        raise ValueError("--extra-main-train requires --model")
    data = data_root.resolve()
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(output_root)
    final = output_root.resolve()
    final.parent.mkdir(parents=True, exist_ok=True)
    plan = load_model_plan(data / "pairwise/model_plan.json")
    version = plan.release_version
    if model is not None:
        if (model / "SMOKE_MODE_DO_NOT_SHIP.json").exists():
            raise ValueError("Cannot publish a model marked SMOKE_MODE_DO_NOT_SHIP")
        if (model / PROVISIONAL_CUTOFFS_MARKER).exists():
            raise ValueError("Cannot publish a model marked PROVISIONAL_CUTOFFS_DO_NOT_SHIP")
        if version == "1.5" or decision is not None:
            assert block_role_assignments is not None
            require_clear(
                decision,
                "final_test",
                sha256_file(model / "manifest.json"),
                {ROLE_SHA256_FIELD: assignment_digest(block_role_assignments)},
            )
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=f".{final.name}.staging-") as temporary:
        staging = Path(temporary) / "release"
        dataset, inference = staging / "dataset", staging / "inference"
        index = data / "name_counts_index"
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
            _place_extra_main_train(extra_main_train, dataset, model, sha256_file(index / "manifest.json"))
        if linker_tasks is not None:
            assert block_role_assignments is not None
            _place_linker(data, dataset, linker_tasks, block_role_assignments)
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
        _verify_no_plaintext_emails(staging)
        _verify_user_root(staging)
        bundle_files = {
            tree.name: [path for path in tree.rglob("*") if path.is_file()] for tree in (dataset, inference)
        }
        result = {
            "output_root": str(final),
            "files": {name: len(paths) for name, paths in bundle_files.items()},
            "bytes": {name: sum(path.stat().st_size for path in paths) for name, paths in bundle_files.items()},
            "model_plan_sha256": sha256_file(dataset / "pairwise/model_plan.json"),
        }
        rename_with_retry(staging, final)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Work root with benchmarks, pairwise, and name_counts_index."
    )
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for the two release bundles.")
    parser.add_argument("--decision", type=Path, help="Private final decision for the 1.5 candidate.")
    parser.add_argument("--model", type=Path, help="Complete production model directory.")
    parser.add_argument("--linker-tasks", type=Path, help="Private linker_tasks.json to project to its fit pool.")
    parser.add_argument("--block-role-assignments", type=Path, help="Full frozen assignments used to build the tasks.")
    parser.add_argument(
        "--extra-main-train",
        type=Path,
        help="extra_main_train.json (or its directory) bound by the model; required when the model binds one.",
    )
    args = parser.parse_args(argv)
    try:
        result = write_release_bundles(**vars(args))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
