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
import pyarrow.parquet as pq
from packaging.version import Version

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import FIT_ARTIFACTS_FIELD
from s2and.arrow_schema import _contract_tables
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_bundle_contract import PAIRWISE_ONLY_MANIFEST_FILES, infer_bundle_kind
from s2and.production_training_contract import load_packaged_artifact_authority
from scripts.common.arrow_roots import (
    read_json_object,
    relative_artifact_path,
    resolved_manifest_artifact_path,
    write_root_manifest,
)
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, ROLE_SHA256_FIELD, BlockRoles, load_block_roles
from scripts.common.identity_ledger import (
    EVIDENCE_SHA256_FIELD,
    FREEZE_SHA256_FIELD,
    INTAKE_SOURCE_RECORD,
    SNAPSHOT_BINDING,
    IdentityLedger,
    load_identity_ledger,
)
from scripts.common.stage0_invariants import require_linker_input_binding, require_linker_input_receipt
from scripts.intake.build_identity_evidence import EVIDENCE_SCHEMA
from scripts.intake.requests_to_datasets import DATASET_TABLES, _permission_digest, require_request_permissions
from scripts.linker.build_linker_task_tables import TASK_COLUMNS, TASK_ROLES
from scripts.pairwise.mine_pairwise_pairs import PAIR_COLUMNS

FIT_DIRECTORY = "fit"
PAIRWISE_HEADS = tuple(PAIRWISE_ONLY_MANIFEST_FILES[f"pairwise_{head}_model"] for head in ("main", "nameless"))
_INPUT_FILES = {"input_manifest": "manifest.json", "seeds": "seeds.parquet", "queries": "queries.json"}
_LOCAL_PATH = re.compile(
    r"(?i)(?<![\w./:\\])(?:file:/|[a-z]:[\w./\\-]|~[\w.-]*[\\/]|"
    r"[\\/]{2}(?=[\w?.])|[/\\](?=[\w.]))"
)
_TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".lgb", ".log", ".md", ".toml", ".txt", ".tsv", ".yaml", ".yml"}


def requires_fit(version: str) -> bool:
    """Require fit inputs from the 1.5 release series onward."""
    return Version(version).release >= (1, 5)


def check_digest(path: Path, digest: str) -> None:
    """Check a source binding before copying or changing its metadata."""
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


def _check_gate(path: Path) -> None:
    table = pq.ParquetFile(path)
    try:
        names = table.schema_arrow.names
        _check_columns(path, names, {*TASK_COLUMNS, "candidate_gold_mixed", "candidate_has_vetoed_identity"})
        if "label" in names:
            for batch in table.iter_batches(columns=["label"], use_threads=False):
                if batch.column(0).null_count != len(batch):
                    raise ValueError("Published gate table contains judged labels")
    finally:
        table.close()


def _child(parent: Path, name: str) -> Path:
    path = parent / name
    if path.name != name or path.resolve().parent != parent.resolve():
        raise ValueError("Unexpected fit directory name")
    return path


def _save(source: Path, target: Path, payload: dict[str, Any], place: Callable[[Path, Path], None]) -> None:
    if source.is_file() and read_json_object(source) == payload:
        place(source, target)
    else:
        write_fresh_json(target, payload)


def _rebind(payload: dict[str, Any], roles: BlockRoles, blocks: set[str]) -> None:
    payload[ROLE_SHA256_FIELD] = roles.sha256
    payload[BLOCK_BINDINGS_FIELD] = roles.bindings_for(blocks)


def mining_binding(fit: Path, sampling: dict[str, Any]) -> dict[str, Any]:
    """Return the mining recipe's identity for the original or published inputs."""
    mining = fit / "mining-inputs"
    roles = load_block_roles(fit / "freeze/assignments.json")
    return {
        ROLE_SHA256_FIELD: roles.sha256,
        EVIDENCE_SHA256_FIELD: roles.evidence_sha256,
        "inputs_sha256": sha256_file(mining / "inputs.json"),
        "model_sha256": read_json_object(mining / "inputs_binding.json")["model_sha256"],
        "receipt_sha256_by_block": {
            block: canonical_json_digest(read_json_object(mining / entry["input_manifest"]))
            for block, entry in read_json_object(mining / "inputs.json").items()
        },
        "sampling": sampling,
        "pairwise_validation_blocks": sorted(roles.pairwise_validation_blocks),
    }


def _publish_requests(
    ledger: IdentityLedger, fit: Path, index_digest: str, place: Callable[[Path, Path], None]
) -> dict[str, Any]:
    evidence = ledger.evidence
    payload = read_json_object(evidence.path)
    incoming = evidence.snapshot_root
    requests = fit / "requests"
    intake = read_json_object(incoming / SNAPSHOT_BINDING)
    permissions = {key: frozenset(ids) for key, ids in intake.pop("permission_papers").items()}
    if {key: _permission_digest(ids) for key, ids in permissions.items()} != intake["permission_sha256"]:
        raise ValueError("Request permission inputs differ from the intake receipt")
    if evidence.name_counts_index_sha256 != index_digest:
        raise ValueError("Request intake uses a different name-counts index")

    names = {}
    for block, directory in evidence.dataset_dirs(evidence.blocks).items():
        entry = payload["blocks"][block]
        manifest_path = directory / "manifest.json"
        receipt_path = directory / INTAKE_SOURCE_RECORD
        check_digest(manifest_path, entry["dataset_manifest_sha256"])
        check_digest(receipt_path, entry["request_source_sha256"])
        manifest = read_json_object(manifest_path)
        receipt = read_json_object(receipt_path)
        target = _child(requests / "datasets", entry["dataset"])
        index = (directory / manifest["paths"]["name_counts_index"]).resolve()
        check_digest(index / "manifest.json", index_digest)
        paths = {}
        for table in DATASET_TABLES:
            for key in (table, f"{table}_batch_index"):
                path = resolved_manifest_artifact_path(manifest_path, manifest["paths"][key], key=key)
                check_digest(path, manifest["files"][key]["sha256"])
                place(path, target / path.relative_to(directory))
                paths[key] = path
            with pa.memory_map(str(paths[table]), "r") as stream:
                _check_columns(
                    paths[table],
                    pa.ipc.open_file(stream).schema.names,
                    {column["name"] for column in _contract_tables()[table]},
                )
        require_request_permissions(
            {key: paths[key] for key in DATASET_TABLES}, permissions["s2ag"], permissions["abstracts"]
        )
        manifest["paths"] = {key: path.relative_to(directory).as_posix() for key, path in paths.items()}
        manifest["paths"]["name_counts_index"] = relative_artifact_path(fit.parent / "name_counts_index", target)
        written = target / "manifest.json"
        _save(manifest_path, written, manifest, place)
        del receipt["permission_filtered_papers"]
        entry["dataset_manifest_sha256"] = receipt["dataset_manifest_sha256"] = sha256_file(written)
        _save(receipt_path, target / INTAKE_SOURCE_RECORD, receipt, place)
        entry["request_source_sha256"] = sha256_file(target / INTAKE_SOURCE_RECORD)
        names[entry["dataset"]] = written.relative_to(requests).as_posix()

        partition = evidence.path.parent / entry["path"]
        if partition.resolve().parent != evidence.path.parent or not re.fullmatch(
            r"block-\d+\.parquet", partition.name
        ):
            raise ValueError("Unexpected evidence partition path")
        check_digest(partition, entry["sha256"])
        schema = pq.read_schema(partition)
        _check_columns(partition, schema.names, set(EVIDENCE_SCHEMA.names))
        for key in ("gold", "rejected_gold"):
            if key in schema.names:
                _check_columns(
                    partition,
                    schema.field(key).type.value_type.names,
                    set(EVIDENCE_SCHEMA.field(key).type.value_type.names),
                )
        place(partition, fit / "evidence" / partition.name)
    write_root_manifest(requests, dataset_manifests=names)
    payload["snapshot_root"] = "../requests"
    payload["snapshot_sha256"] = sha256_file(requests / "manifest.json")
    _save(evidence.path, fit / "evidence/manifest.json", payload, place)
    return intake


def _publish_inputs(
    source: Path,
    target: Path,
    old_roles: BlockRoles,
    roles: BlockRoles,
    place: Callable[[Path, Path], None],
    *,
    model_digests: tuple[str, str] | None = None,
) -> None:
    binding_path = source / "inputs_binding.json"
    common = require_linker_input_binding(old_roles, read_json_object(binding_path))
    new_common = {**common, ROLE_SHA256_FIELD: roles.sha256}
    if model_digests is not None:
        if common["model_sha256"] != model_digests[0]:
            raise ValueError("Frozen seeds use a different calibrated pairwise model")
        new_common["model_sha256"] = model_digests[1]
    entries_path = source / "inputs.json"
    published = {}
    for block, entry in read_json_object(entries_path).items():
        paths = {key: (source / entry[key]).resolve() for key in _INPUT_FILES}
        record = read_json_object(paths["input_manifest"])
        seeds, queries = paths["seeds"], paths["queries"]
        require_linker_input_receipt(old_roles, block, record, common, {p: sha256_file(p) for p in (seeds, queries)})
        _check_columns(seeds, pq.read_schema(seeds).names, {"signature_id", "component_key"})
        record["binding"].update(new_common)
        _rebind(record["binding"], roles, {block})
        part = _child(target, block.replace(" ", "_"))
        record["files"] = {_INPUT_FILES[key]: record["files"][paths[key].name] for key in ("seeds", "queries")}
        place(seeds, part / _INPUT_FILES["seeds"])
        place(queries, part / _INPUT_FILES["queries"])
        _save(paths["input_manifest"], part / _INPUT_FILES["input_manifest"], record, place)
        published[block] = {key: f"{part.name}/{name}" for key, name in _INPUT_FILES.items()}
    _save(entries_path, target / "inputs.json", published, place)
    _save(binding_path, target / binding_path.name, new_common, place)


def _publish_mined(
    source: Path, fit: Path, old_roles: BlockRoles, roles: BlockRoles, place: Callable[[Path, Path], None]
) -> None:
    path = source / "mined/pairs.csv"
    receipt_path = path.with_suffix(".csv.manifest.json")
    receipt = read_json_object(receipt_path)
    old_roles.require_assignment(receipt, context="Mined pairs")
    old_roles.require_bindings(receipt, set(receipt["blocks"]), context="Mined pairs")
    check_digest(path, receipt["output_sha256"])
    _check_csv(path, set(PAIR_COLUMNS))
    old = source / "mining-inputs"
    new = fit / "mining-inputs"
    originals, entries = (read_json_object(directory / "inputs.json") for directory in (old, new))
    _rebind(receipt, roles, set(receipt["blocks"]))
    for block, record in receipt["blocks"].items():
        seeds = (old / originals[block]["seeds"]).resolve()
        original_receipt = read_json_object(old / originals[block]["input_manifest"])
        if (path.parent / record["assignments_path"]).resolve() != seeds or (
            record["assignment_binding"] != original_receipt["binding"]
        ):
            raise ValueError(f"Mined pairs bind different seeds for {block!r}")
        check_digest(seeds, record["assignments_sha256"])
        record["assignments_path"] = f"../mining-inputs/{entries[block]['seeds']}"
        record["assignment_binding"] = read_json_object(new / entries[block]["input_manifest"])["binding"]
    place(path, fit / "mined" / path.name)
    _save(receipt_path, fit / "mined" / receipt_path.name, receipt, place)


def _publish_tasks(
    source: Path, fit: Path, ledger: IdentityLedger, roles: BlockRoles, place: Callable[[Path, Path], None]
) -> None:
    path = source / "linker-tasks/linker_tasks.json"
    payload = read_json_object(path)
    tables = payload["tables"]
    if tables.keys() - set(TASK_ROLES):
        raise ValueError("Unexpected linker task table")
    blocks = {block for table in tables.values() for block in table["blocks"]}
    ledger.roles.require_assignment(payload, context="Frozen linker tasks")
    ledger.roles.require_bindings(payload, blocks, context="Frozen linker tasks")
    old, new = source / "linker-inputs", fit / "linker-inputs"
    if payload["linker_input_binding"] != read_json_object(old / "inputs_binding.json"):
        raise ValueError("Frozen linker tasks use different linker inputs")
    payload["linker_input_binding"] = read_json_object(new / "inputs_binding.json")
    _rebind(payload, roles, blocks)
    originals, entries = (read_json_object(directory / "inputs.json") for directory in (old, new))
    directories = ledger.evidence.dataset_dirs(blocks)
    for role, table in tables.items():
        artifact = path.parent / table["path"]
        check_digest(artifact, table["sha256"])
        if role == "fit_pool":
            _check_columns(artifact, pq.read_schema(artifact).names, set(TASK_COLUMNS))
        table["path"] = f"{role}.parquet"
        place(artifact, fit / "linker-tasks" / table["path"])
        for block, spec in table["blocks"].items():
            for key in ("input_manifest", "seeds"):
                if (path.parent / spec[key]).resolve() != (old / originals[block][key]).resolve():
                    raise ValueError(f"Frozen task {key} differs from its inputs for {block!r}")
                spec[key] = f"../linker-inputs/{entries[block][key]}"
            if (path.parent / spec["arrow_dir"]).resolve() != directories[block]:
                raise ValueError(f"Frozen task Arrow dataset differs from the intake for {block!r}")
            spec["arrow_dir"] = f"../requests/datasets/{ledger.evidence.blocks[block]['dataset']}"
    _save(path, fit / "linker-tasks" / path.name, payload, place)


def publish_fit_inputs(
    source: Path,
    root: Path,
    *,
    place: Callable[[Path, Path], None],
    index_digest: str,
    place_model: Callable[[], tuple[str, str]],
) -> None:
    """Copy verified fit data and adapt only metadata whose bindings move."""
    fit = root / FIT_DIRECTORY
    roles_path = source / "freeze/assignments.json"
    old_roles = load_block_roles(roles_path)
    ledger = load_identity_ledger(source / "evidence/manifest.json", old_roles)
    intake = _publish_requests(ledger, fit, index_digest, place)
    evidence = fit / "evidence/manifest.json"
    payload = read_json_object(roles_path)
    evidence_record = read_json_object(evidence)
    payload.update(
        {
            "snapshot_sha256": evidence_record["snapshot_sha256"],
            EVIDENCE_SHA256_FIELD: sha256_file(evidence),
            "evidence_blocks": {
                block: canonical_json_digest(entry) for block, entry in evidence_record["blocks"].items()
            },
        }
    )
    public_roles = fit / "freeze/assignments.json"
    _save(roles_path, public_roles, payload, place)
    _check_csv(roles_path.with_suffix(".csv"), {"block_key", "role"})
    place(roles_path.with_suffix(".csv"), public_roles.with_suffix(".csv"))
    roles = load_block_roles(public_roles)
    write_fresh_json(fit / "requests" / SNAPSHOT_BINDING, {**intake, FREEZE_SHA256_FIELD: roles.sha256})
    _publish_inputs(source / "mining-inputs", fit / "mining-inputs", old_roles, roles, place)
    _publish_mined(source, fit, old_roles, roles, place)
    _publish_inputs(
        source / "linker-inputs", fit / "linker-inputs", old_roles, roles, place, model_digests=place_model()
    )
    _publish_tasks(source, fit, ledger, roles, place)
    place(source / "linker-target.json", fit / "linker-target.json")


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
    infer_bundle_kind(hashes)
    for name in hashes:
        path = calibrated / name
        check_digest(inference / name if name in PAIRWISE_HEADS and not path.is_file() else path, hashes[name])
    authority = load_packaged_artifact_authority(name_counts_index_root=root / "name_counts_index")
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
    receipt = fit / "manifest.json"
    check_digest(receipt, binding["sha256"])
    manifest = read_json_object(receipt)
    files = {path.relative_to(fit).as_posix(): path for path in fit.rglob("*") if path.is_file() and path != receipt}
    if files.keys() != manifest.keys():
        missing = sorted(manifest.keys() - files.keys())
        extra = sorted(files.keys() - manifest.keys())
        raise ValueError(f"Fit manifest inventory mismatch: missing={missing}, extra={extra}")
    for name, path in files.items():
        if not path.resolve().is_relative_to(fit) or path.is_symlink():
            raise ValueError(f"Fit artifact escapes the fit directory: {name}")
        check_digest(path, manifest[name])
    for path in root.rglob("*"):
        if path.is_file():
            _check_text(path)
    if (gate := fit / "linker-tasks/gate_thresh.parquet").is_file():
        _check_gate(gate)
    inference = root / f"production_model_v{version}"
    if inference.is_dir() or requires_fit(version):
        _check_model_binding(root, inference, version)
