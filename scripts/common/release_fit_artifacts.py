"""Publish the allowlisted fit inputs and verify their release binding."""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from packaging.version import Version

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.arrow_inputs import FIT_ARTIFACTS_FIELD
from s2and.arrow_schema import _contract_tables
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_bundle_contract import (
    PAIRWISE_ONLY_BUNDLE_KIND,
    PAIRWISE_ONLY_MANIFEST_FILES,
    PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES,
    infer_bundle_kind,
)
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.arrow_roots import generic_dataset_manifests, read_json_object
from scripts.common.block_roles import load_block_roles
from scripts.common.identity_ledger import FREEZE_SHA256_FIELD, INTAKE_SOURCE_RECORD, SNAPSHOT_BINDING
from scripts.eps.sweep_eps_on_linking_gold import _hash_directory
from scripts.intake.build_identity_evidence import EVIDENCE_SCHEMA
from scripts.intake.requests_to_datasets import DATASET_TABLES
from scripts.linker.build_linker_task_tables import TASK_COLUMNS, TASK_ROLES
from scripts.pairwise.mine_pairwise_pairs import PAIR_COLUMNS

FIT_DIRECTORY = "fit"
PAIRWISE_HEADS = tuple(PAIRWISE_ONLY_MANIFEST_FILES[f"pairwise_{head}_model"] for head in ("main", "nameless"))
_INPUT_FILES = {"input_manifest": "manifest.json", "seeds": "seeds.parquet", "queries": "queries.json"}
_REQUEST_FILES = {table: f"{table}.arrow" for table in DATASET_TABLES} | {
    f"{table}_batch_index": f"{table}.{table}_batch_index.bin" for table in DATASET_TABLES
}
_LOCAL_PATH = re.compile(
    r"(?i)(?<![\w./:\\])(?:file:/|[a-z]:[\w./\\-]|~[\w.-]*[\\/]|"
    r"[\\/]{2}(?=[\w?.])|[/\\](?=[\w.]))"
)
_TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".lgb", ".log", ".md", ".toml", ".txt", ".tsv", ".yaml", ".yml"}


def requires_fit(version: str) -> bool:
    """Require fit inputs from the 1.5 release series onward."""
    return Version(version).release >= (1, 5)


def check_digest(path: Path, digest: str) -> None:
    """Compare an artifact with its recorded digest."""
    if sha256_file(path) != digest:
        raise ValueError(f"Fit artifact digest mismatch: {path.name}")


def _local_path_in(value: Any) -> bool:
    if isinstance(value, str):
        return _LOCAL_PATH.search(value) is not None
    if isinstance(value, dict):
        return any(_local_path_in(key) or _local_path_in(item) for key, item in value.items())
    return isinstance(value, list) and any(map(_local_path_in, value))


def _check_text(path: Path) -> None:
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
            found = any(_LOCAL_PATH.search(line) for line in stream)
    if found:
        raise ValueError(f"Machine-local path in {path.name}")


def _check_columns(path: Path, columns: list[str], allowed: set[str]) -> None:
    if set(columns) - allowed or len(columns) != len(set(columns)):
        raise ValueError(f"Unexpected columns in {path.name}: {sorted(set(columns) - allowed)}")


def _check_csv(path: Path, allowed: set[str]) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader, [])
        _check_columns(path, columns, allowed)
        if not columns or any(len(row) != len(columns) for row in reader):
            raise ValueError(f"Inconsistent columns in {path.name}")


def _check_request_metadata(path: Path, digest_fields: set[str]) -> None:
    data = read_json_object(path)
    hashes = digest_fields | {"name_counts_index_sha256"}
    permissions = data.get("permission_sha256")
    if (
        data.keys() - {"snapshot_id", "permission_sha256", *hashes}
        or not re.fullmatch(r"[0-9a-f]{32}", str(data.get("snapshot_id")))
        or not isinstance(permissions, dict)
        or permissions.keys() != {"s2ag", "abstracts"}
        or not all(is_lowercase_sha256(value) for value in permissions.values())
        or not all(is_lowercase_sha256(data[key]) for key in hashes & data.keys())
    ):
        raise ValueError(f"Unexpected fit request metadata in {path.name}")


def _check_tasks(path: Path, role: str, blocks: set[str]) -> None:
    table = pq.ParquetFile(path)
    try:
        names = table.schema_arrow.names
        gate = role == "gate_thresh"
        extras = {"candidate_gold_mixed", "candidate_has_vetoed_identity"} if gate else set()
        _check_columns(path, names, set(TASK_COLUMNS) | extras)
        flags = ("query_gold_scored", "candidate_gold_scored", "gold_safe_target", "whole_author_holdout")
        columns = ["dataset", "label", *(flags if gate else ())]
        if set(columns) - set(names):
            raise ValueError(f"Missing required columns in {path.name}")
        for batch in table.iter_batches(columns=columns, use_threads=False):
            if set(pc.unique(batch.column("dataset")).to_pylist()) - blocks:
                raise ValueError(f"Rows in {path.name} do not match the frozen block roles")
            if gate and (
                batch.column("label").null_count != len(batch)
                or any(not pc.unique(batch.column(name)).equals(pa.array([False])) for name in flags)
            ):
                raise ValueError("Published gate table contains judged labels")
    finally:
        table.close()


def _fit_files(fit: Path) -> dict[str, Path]:
    if not fit.is_dir() or fit.is_symlink():
        raise ValueError("Expected a regular fit directory")
    files = {}
    for path in fit.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(fit):
            raise ValueError(f"Fit artifact escapes the fit directory: {path.name}")
        if path.is_file():
            files[path.relative_to(fit).as_posix()] = path
    return files


def _require_inventory(files: dict[str, Path], expected: set[str]) -> None:
    if files.keys() != expected:
        missing, extra = sorted(expected - files.keys()), sorted(files.keys() - expected)
        raise ValueError(f"Fit manifest inventory mismatch: missing={missing}, extra={extra}")


def _check_fit_layout(fit: Path, files: dict[str, Path]) -> None:
    allowed = {
        "requests/manifest.json",
        f"requests/{SNAPSHOT_BINDING}",
        "evidence/manifest.json",
        "freeze/assignments.json",
        "freeze/assignments.csv",
        "mined/pairs.csv",
        "mined/pairs.csv.manifest.json",
        "linker-tasks/linker_tasks.json",
        "linker-target.json",
        "pairwise-model/manifest.json",
    }
    allowed.update(
        f"pairwise-model/{name}"
        for name in (*PAIRWISE_ONLY_MANIFEST_FILES.values(), *PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES.values())
    )
    evidence = read_json_object(fit / "evidence/manifest.json")
    requests = generic_dataset_manifests(fit / "requests")
    dataset_evidence = {row["dataset"]: row for row in evidence["blocks"].values()}
    if evidence["snapshot_root"] != "../requests" or dataset_evidence.keys() != requests.keys():
        raise ValueError("Fit requests must match the accepted identity evidence")
    check_digest(fit / "requests/manifest.json", evidence["snapshot_sha256"])
    _check_request_metadata(fit / "requests" / SNAPSHOT_BINDING, {FREEZE_SHA256_FIELD})
    for name, path in requests.items():
        base = f"requests/datasets/{name}"
        if path.relative_to(fit).as_posix() != f"{base}/manifest.json":
            raise ValueError("Unexpected fit request path")
        manifest = read_json_object(path)
        if manifest["paths"] != {**_REQUEST_FILES, "name_counts_index": "../../../../name_counts_index"}:
            raise ValueError("Unexpected fit request artifacts or name-counts index path")
        allowed.update(f"{base}/{filename}" for filename in (*_REQUEST_FILES.values(), path.name, INTAKE_SOURCE_RECORD))
        _check_request_metadata(
            path.parent / INTAKE_SOURCE_RECORD,
            {"dataset_manifest_sha256", "source_bundle_sha256", "permission_filtered_papers_sha256"},
        )
        accepted = dataset_evidence[name]
        check_digest(path, accepted["dataset_manifest_sha256"])
        check_digest(path.parent / INTAKE_SOURCE_RECORD, accepted["request_source_sha256"])
        for key, filename in _REQUEST_FILES.items():
            check_digest(path.parent / filename, manifest["files"][key]["sha256"])
        for table in DATASET_TABLES:
            with pa.memory_map(str(path.parent / _REQUEST_FILES[table]), "r") as stream:
                _check_columns(
                    path, pa.ipc.open_file(stream).schema.names, {col["name"] for col in _contract_tables()[table]}
                )
    for entry in evidence["blocks"].values():
        if not re.fullmatch(r"block-\d{6}\.parquet", entry["path"]):
            raise ValueError("Unexpected evidence partition path")
        path = fit / "evidence" / entry["path"]
        allowed.add(path.relative_to(fit).as_posix())
        schema = pq.read_schema(path)
        _check_columns(path, schema.names, set(EVIDENCE_SCHEMA.names))
        for key in {"gold", "rejected_gold"} & set(schema.names):
            _check_columns(
                path, schema.field(key).type.value_type.names, set(EVIDENCE_SCHEMA.field(key).type.value_type.names)
            )
    input_entries = {
        directory: read_json_object(fit / directory / "inputs.json") for directory in ("mining-inputs", "linker-inputs")
    }
    for directory, entries in input_entries.items():
        allowed.update({f"{directory}/inputs.json", f"{directory}/inputs_binding.json"})
        for block, entry in entries.items():
            name = block.replace(" ", "_")
            if (
                not re.fullmatch(r"[^/\\:]+", name)
                or name in {".", ".."}
                or entry != {key: f"{name}/{filename}" for key, filename in _INPUT_FILES.items()}
            ):
                raise ValueError("Unexpected fit seed or query path")
            allowed.update(f"{directory}/{path}" for path in entry.values())
            seed = fit / directory / entry["seeds"]
            _check_columns(seed, pq.read_schema(seed).names, {"signature_id", "component_key"})
    tables = read_json_object(fit / "linker-tasks/linker_tasks.json")["tables"]
    roles = load_block_roles(fit / "freeze/assignments.json").block_to_role
    expected = {role: {block for block, assigned in roles.items() if assigned == role} for role in TASK_ROLES}
    for role, table in tables.items():
        if role not in TASK_ROLES or table["path"] != f"{role}.parquet":
            raise ValueError("Unexpected linker task table")
        path = fit / "linker-tasks" / table["path"]
        allowed.add(path.relative_to(fit).as_posix())
        for block, spec in table["blocks"].items():
            dataset = evidence["blocks"][block]["dataset"]
            if spec["arrow_dir"] != f"../requests/datasets/{dataset}" or any(
                spec[key] != f"../linker-inputs/{input_entries['linker-inputs'][block][key]}"
                for key in ("input_manifest", "seeds")
            ):
                raise ValueError("Linker task paths must match fit requests and linker inputs")
        _check_tasks(path, role, expected[role])
    _require_inventory(files, allowed)
    _check_csv(fit / "freeze/assignments.csv", {"block_key", "role"})
    _check_csv(fit / "mined/pairs.csv", set(PAIR_COLUMNS))


def publish_fit_inputs(source: Path, root: Path, *, place: Callable[[Path, Path], None]) -> None:
    """Copy the allowlisted fit tree without changing its bytes."""
    files = _fit_files(source)
    _check_fit_layout(source, files)
    for relative, path in files.items():
        place(path, root / FIT_DIRECTORY / relative)
    bind_fit_manifest(root)


def bind_fit_manifest(root: Path) -> None:
    """Bind every staged fit file to the public root."""
    fit = root / FIT_DIRECTORY
    receipt = fit / "manifest.json"
    write_fresh_json(
        receipt, {path.relative_to(fit).as_posix(): sha256_file(path) for path in fit.rglob("*") if path.is_file()}
    )
    path = root / "manifest.json"
    replace_json(
        path,
        {
            **read_json_object(path),
            FIT_ARTIFACTS_FIELD: {"path": "fit/manifest.json", "sha256": sha256_file(receipt)},
        },
    )


def _check_model_binding(root: Path, inference: Path, version: str) -> None:
    from s2and.production_model import load_production_model

    fit = root / FIT_DIRECTORY
    calibrated = fit / "pairwise-model"
    manifests = [read_json_object(path / "manifest.json") for path in (calibrated, inference)]
    if any(manifest["release_version"] != version for manifest in manifests):
        raise ValueError("Fit and inference models must match the dataset release version")
    hashes = manifests[0]["sha256"]
    if infer_bundle_kind(hashes) != PAIRWISE_ONLY_BUNDLE_KIND:
        raise ValueError("Fit must contain a pairwise-only model")
    for name, digest in hashes.items():
        check_digest(calibrated / name, digest)
    if any(hashes[head] != manifests[1]["sha256"][head] for head in PAIRWISE_HEADS):
        raise ValueError("Fit and inference use different pairwise heads")
    plan = load_model_plan(root / "pairwise/model_plan.json")
    if plan.release_version != version:
        raise ValueError("Model plan must match the dataset release version")
    config_name = PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES["pairwise_training_config"]
    for model, manifest in zip((calibrated, inference), manifests, strict=True):
        if config_name not in manifest["sha256"] or (
            read_json_object(model / config_name).get("model_plan_content_sha256") != plan.content_sha256
        ):
            raise ValueError("Model training configuration binds a different model plan")
    if read_json_object(fit / "linker-inputs/inputs_binding.json")["model_sha256"] != _hash_directory(calibrated)[2]:
        raise ValueError("Frozen seeds use a different calibrated pairwise model")
    authority = load_packaged_artifact_authority(name_counts_index_root=root / "name_counts_index")
    if read_json_object(fit / "evidence/manifest.json")["name_counts_index_sha256"] != (
        authority.name_counts_index.manifest_sha256
    ):
        raise ValueError("Fit request intake uses a different name-counts index")
    linker = load_production_model(
        inference, n_jobs=1, expected_artifact_hashes=authority.hashes
    ).incremental_linker_artifact
    assert linker is not None
    if canonical_json_digest(read_json_object(fit / "linker-target.json")) != linker.target_spec_digest:
        raise ValueError("Published fit uses a different linker target")
    config, final_config = (read_json_object(path / "clusterer.json") for path in (calibrated, inference))
    if any(
        config[key] != final_config[key] for key in ("feature_contract", "featurizer_info", "nameless_featurizer_info")
    ):
        raise ValueError("Published fit uses a different pairwise feature contract")


def validate_fit_artifacts(root: Path, version: str, binding: Any) -> None:
    """Verify the fit inventory, portability, gate privacy and inference binding."""
    fit = root / FIT_DIRECTORY
    if not isinstance(binding, dict) or binding.keys() != {"path", "sha256"} or binding["path"] != "fit/manifest.json":
        raise ValueError("Release root must bind fit/manifest.json")
    files = _fit_files(fit)
    receipt = files.pop("manifest.json", fit / "manifest.json")
    check_digest(receipt, binding["sha256"])
    manifest = read_json_object(receipt)
    _require_inventory(files, set(manifest))
    for name, path in files.items():
        check_digest(path, manifest[name])
    _check_fit_layout(fit, files)
    for path in root.rglob("*"):
        if path.is_file():
            _check_text(path)
    inference = root / f"production_model_v{version}"
    if inference.is_dir() or requires_fit(version):
        _check_model_binding(root, inference, version)
