"""Publish and validate the frozen inputs to a release fit."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from s2and._atomic_io import replace_json, write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import FIT_ARTIFACTS_FIELD, ArrowDataset
from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_training_contract import load_packaged_artifact_authority
from scripts.common.arrow_roots import generic_dataset_manifests, read_json_object, write_root_manifest
from scripts.common.block_roles import BLOCK_BINDINGS_FIELD, ROLE_SHA256_FIELD, BlockRoles, load_block_roles
from scripts.common.identity_ledger import (
    EVIDENCE_SHA256_FIELD,
    FREEZE_SHA256_FIELD,
    INTAKE_SOURCE_RECORD,
    SNAPSHOT_BINDING,
    IdentityLedger,
    load_identity_ledger,
)
from scripts.common.linker_seeds import read_seed_components
from scripts.common.stage0_invariants import (
    read_fit_pool_queries,
    require_fit_pool_coverage,
    require_linker_input_binding,
    require_linker_input_receipt,
)

FIT_DIRECTORY = "fit"
_INPUT_FIELDS = ("input_manifest", "queries", "seeds")
_TASK_ROLES = ("fit_pool", "gate_thresh")
_FIT_MANIFESTS = (
    "evidence/manifest.json",
    "freeze/assignments.json",
    "freeze/assignments.csv",
    "requests/manifest.json",
    f"requests/{SNAPSHOT_BINDING}",
    "mining-inputs/inputs.json",
    "mining-inputs/inputs_binding.json",
    "mined/pairs.csv.manifest.json",
    "linker-inputs/inputs.json",
    "linker-inputs/inputs_binding.json",
    "linker-tasks/linker_tasks.json",
    "linker-target.json",
    "pairwise-model/manifest.json",
)


class FrozenBlockInputs(NamedTuple):
    """Verified paths, query IDs, and component keys for a block."""

    paths: dict[str, Path]
    queries: set[str]
    components: set[str]


def _relative(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def _contained(root: Path, base: Path, value: str) -> Path:
    """Resolve a public reference without allowing an external dependency."""
    path = Path(value)
    if path.is_absolute() or PureWindowsPath(value).anchor:
        raise ValueError(f"Fit artifact path in {base.name} must be relative")
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Fit artifact path in {base.name} escapes the release root")
    return resolved


def _check_digest(path: Path, digest: str) -> None:
    if sha256_file(path) != digest:
        raise ValueError(f"Fit artifact digest mismatch: {path.name}")


def require_portable_metadata(root: Path) -> None:
    """Reject machine-local values in fit and model JSON metadata."""
    hostname = (os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME", "")).casefold()

    def portable(value: Any) -> bool:
        if isinstance(value, dict):
            return all(
                key.casefold() not in {"hostname", "machine_name", "computer_name"}
                and portable(key)
                and portable(nested)
                for key, nested in value.items()
            )
        if isinstance(value, list):
            return all(map(portable, value))
        if isinstance(value, str):
            return not (PureWindowsPath(value).anchor or (hostname and value.casefold() == hostname))
        return True

    for path in root.rglob("*.json"):
        if not portable(json.loads(path.read_bytes())):
            raise ValueError(f"Machine-local metadata in {path.relative_to(root).as_posix()}")


def _rebind(payload: dict[str, Any], roles: BlockRoles, blocks: set[str] | None = None) -> None:
    payload[ROLE_SHA256_FIELD] = roles.sha256
    if blocks is not None:
        payload[BLOCK_BINDINGS_FIELD] = roles.bindings_for(blocks)


def mining_binding(fit: Path, sampling: dict[str, Any]) -> dict[str, Any]:
    """Bind a pairwise training recipe to the mining receipts it consumed."""
    mining = fit / "mining-inputs"
    entries = read_json_object(mining / "inputs.json")
    roles = load_block_roles(fit / "freeze" / "assignments.json")
    return {
        ROLE_SHA256_FIELD: roles.sha256,
        EVIDENCE_SHA256_FIELD: roles.evidence_sha256,
        "inputs_sha256": sha256_file(mining / "inputs.json"),
        "model_sha256": read_json_object(mining / "inputs_binding.json")["model_sha256"],
        "receipt_sha256_by_block": {
            block: canonical_json_digest(read_json_object(mining / entry["input_manifest"]))
            for block, entry in entries.items()
        },
        "sampling": sampling,
        "pairwise_validation_blocks": sorted(roles.pairwise_validation_blocks),
    }


def _publish_requests(
    ledger: IdentityLedger, fit: Path, index: Path, index_digest: str, place: Callable[[Path, Path], None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    from scripts.common.arrow_roots import resolved_manifest_artifact_path
    from scripts.intake.requests_to_datasets import DATASET_TABLES, _permission_digest, require_request_permissions

    evidence = read_json_object(ledger.evidence.path)
    incoming = ledger.evidence.snapshot_root
    requests = fit / "requests"
    intake = read_json_object(incoming / SNAPSHOT_BINDING)
    permissions = {key: frozenset(values) for key, values in intake["permission_papers"].items()}
    if {key: _permission_digest(ids) for key, ids in permissions.items()} != intake["permission_sha256"]:
        raise ValueError("Request permission inputs differ from the intake receipt")
    intake.pop("permission_papers")
    if ledger.evidence.name_counts_index_sha256 != index_digest:
        raise ValueError("Request intake uses a different name-counts index")
    directories = ledger.evidence.dataset_dirs(ledger.evidence.blocks)
    names = {}
    for block, directory in sorted(directories.items()):
        entry = evidence["blocks"][block]
        # Check the source bindings before issuing new ones for the relocated manifests.
        ledger.evidence.read_block(block, dataset_dir=directory)
        manifest_path = directory / "manifest.json"
        manifest = read_json_object(manifest_path)
        receipt = read_json_object(directory / INTAKE_SOURCE_RECORD)
        paths = {
            key: resolved_manifest_artifact_path(manifest_path, value, key=key)
            for key, value in manifest["paths"].items()
            if key != "name_counts_index"
        }
        require_request_permissions(
            {key: paths[key] for key in DATASET_TABLES}, permissions["s2ag"], permissions["abstracts"]
        )
        name = entry["dataset"]
        target = requests / "datasets" / name
        for path in paths.values():
            place(path, target / path.relative_to(directory))
        manifest["paths"]["name_counts_index"] = _relative(index, target)
        written_manifest = target / "manifest.json"
        write_fresh_json(written_manifest, manifest)
        receipt.pop("permission_filtered_papers")
        receipt["dataset_manifest_sha256"] = sha256_file(written_manifest)
        written_receipt = target / INTAKE_SOURCE_RECORD
        write_fresh_json(written_receipt, receipt)
        entry["dataset_manifest_sha256"] = receipt["dataset_manifest_sha256"]
        entry["request_source_sha256"] = sha256_file(written_receipt)
        names[name] = written_manifest.relative_to(requests).as_posix()
        place(ledger.evidence.path.parent / entry["path"], fit / "evidence" / entry["path"])
    write_root_manifest(requests, dataset_manifests=names)
    evidence["snapshot_root"] = "../requests"
    evidence["snapshot_sha256"] = sha256_file(requests / "manifest.json")
    write_fresh_json(fit / "evidence" / "manifest.json", evidence)
    return evidence, intake


def _publish_inputs(
    source: Path,
    target: Path,
    old_roles: BlockRoles,
    roles: BlockRoles,
    index_digest: str,
    place: Callable[[Path, Path], None],
    *,
    model_digests: tuple[str, str] | None = None,
) -> None:
    common = require_linker_input_binding(
        old_roles, read_json_object(source / "inputs_binding.json"), index_sha256=index_digest
    )
    new_common = {**common, ROLE_SHA256_FIELD: roles.sha256}
    if model_digests is not None:
        expected, observed = model_digests
        if common["model_sha256"] != expected:
            raise ValueError("Frozen seeds use a different calibrated pairwise model")
        new_common["model_sha256"] = observed
    entries = read_json_object(source / "inputs.json")
    published = {}
    for block, entry in sorted(entries.items()):
        paths = {key: (source / entry[key]).resolve() for key in _INPUT_FIELDS}
        record = read_json_object(paths["input_manifest"])
        seeds, queries = paths["seeds"], paths["queries"]
        require_linker_input_receipt(
            old_roles, block, record, common, {seeds: sha256_file(seeds), queries: sha256_file(queries)}
        )
        record["binding"].update(new_common)
        _rebind(record["binding"], roles, {block})
        part = target / block.replace(" ", "_")
        place(seeds, part / "seeds.parquet")
        query_path = part / "queries.json"
        write_fresh_json(query_path, json.loads(queries.read_bytes()))
        record["files"] = {"seeds.parquet": sha256_file(seeds), "queries.json": sha256_file(query_path)}
        write_fresh_json(part / "manifest.json", record)
        published[block] = {
            "input_manifest": f"{part.name}/manifest.json",
            "queries": f"{part.name}/queries.json",
            "seeds": f"{part.name}/seeds.parquet",
        }
    write_fresh_json(target / "inputs.json", published)
    write_fresh_json(target / "inputs_binding.json", new_common)


def publish_fit_artifacts(
    source: Path,
    root: Path,
    *,
    place: Callable[[Path, Path], None],
    place_model: Callable[[Path, Path], None],
    index_digest: str,
) -> None:
    """Rebind fit metadata to unchanged published data and model payloads."""
    from scripts.eps.sweep_eps_on_linking_gold import _hash_directory

    fit = root / FIT_DIRECTORY
    roles_path = source / "freeze" / "assignments.json"
    old_roles = load_block_roles(roles_path)
    ledger = load_identity_ledger(source / "evidence" / "manifest.json", old_roles)
    evidence, intake = _publish_requests(ledger, fit, root / "name_counts_index", index_digest, place)
    payload = read_json_object(roles_path)
    payload["snapshot_sha256"] = evidence["snapshot_sha256"]
    payload[EVIDENCE_SHA256_FIELD] = sha256_file(fit / "evidence" / "manifest.json")
    payload["evidence_blocks"] = {block: canonical_json_digest(entry) for block, entry in evidence["blocks"].items()}
    public_roles = fit / "freeze" / "assignments.json"
    write_fresh_json(public_roles, payload)
    place(roles_path.with_suffix(".csv"), public_roles.with_suffix(".csv"))
    roles = load_block_roles(public_roles)
    write_fresh_json(fit / "requests" / SNAPSHOT_BINDING, {**intake, FREEZE_SHA256_FIELD: roles.sha256})
    _publish_inputs(source / "mining-inputs", fit / "mining-inputs", old_roles, roles, index_digest, place)
    _publish_mined(source, fit, old_roles, roles, place)
    old_model, model = source / "pairwise-model", fit / "pairwise-model"
    place_model(old_model, model)
    _publish_inputs(
        source / "linker-inputs",
        fit / "linker-inputs",
        old_roles,
        roles,
        index_digest,
        place,
        model_digests=(_hash_directory(old_model)[2], _hash_directory(model)[2]),
    )
    _publish_tasks(source, fit, ledger, roles, place)
    write_fresh_json(fit / "linker-target.json", read_json_object(source / "linker-target.json"))
    receipt = fit / "manifest.json"
    paths = _fit_manifests(root, fit)
    write_fresh_json(receipt, {name: sha256_file(fit / name) for name in paths})
    manifest = read_json_object(root / "manifest.json")
    manifest[FIT_ARTIFACTS_FIELD] = {"path": receipt.relative_to(root).as_posix(), "sha256": sha256_file(receipt)}
    replace_json(root / "manifest.json", manifest)


def _fit_manifests(root: Path, fit: Path) -> set[str]:
    paths = set(_FIT_MANIFESTS)
    for name in ("mining-inputs", "linker-inputs"):
        directory = fit / name
        entries = read_json_object(directory / "inputs.json")
        for entry in entries.values():
            part = _contained(root, directory, entry["input_manifest"])
            if not part.is_relative_to(directory):
                raise ValueError(f"Frozen input receipt escapes {name}")
            paths.add(part.relative_to(fit).as_posix())
    return paths


def _publish_mined(
    source: Path, fit: Path, old_roles: BlockRoles, roles: BlockRoles, place: Callable[[Path, Path], None]
) -> None:
    path = source / "mined" / "pairs.csv"
    receipt = read_json_object(path.with_suffix(".csv.manifest.json"))
    old_roles.require_assignment(receipt, context="Mined pairs")
    old_roles.require_bindings(receipt, set(receipt["blocks"]), context="Mined pairs")
    _check_digest(path, receipt["output_sha256"])
    _rebind(receipt, roles, set(receipt["blocks"]))
    inputs = read_json_object(fit / "mining-inputs" / "inputs.json")
    source_inputs = read_json_object(source / "mining-inputs" / "inputs.json")
    for block, record in receipt["blocks"].items():
        original = source_inputs[block]
        old = source / "mining-inputs"
        if (path.parent / record["assignments_path"]).resolve() != (old / original["seeds"]).resolve() or record[
            "assignment_binding"
        ] != read_json_object(old / original["input_manifest"])["binding"]:
            raise ValueError(f"Mined pairs bind a different assignment receipt for {block!r}")
        seeds = inputs[block]["seeds"]
        record["assignments_path"] = f"../mining-inputs/{seeds}"
        record["assignment_binding"] = read_json_object(fit / "mining-inputs" / inputs[block]["input_manifest"])[
            "binding"
        ]
    output = fit / "mined" / path.name
    place(path, output)
    write_fresh_json(output.with_suffix(".csv.manifest.json"), receipt)


def _publish_tasks(
    source: Path, fit: Path, ledger: IdentityLedger, roles: BlockRoles, place: Callable[[Path, Path], None]
) -> None:
    path = source / "linker-tasks" / "linker_tasks.json"
    payload = read_json_object(path)
    ledger.roles.require_assignment(payload, context="Frozen linker tasks")
    blocks = {block for table in payload["tables"].values() for block in table["blocks"]}
    ledger.roles.require_bindings(payload, blocks, context="Frozen linker tasks")
    old_common = read_json_object(source / "linker-inputs" / "inputs_binding.json")
    if payload["linker_input_binding"] != old_common:
        raise ValueError("Frozen linker tasks use different linker inputs")
    _rebind(payload, roles, blocks)
    payload["linker_input_binding"] = read_json_object(fit / "linker-inputs" / "inputs_binding.json")
    inputs = read_json_object(fit / "linker-inputs" / "inputs.json")
    originals = read_json_object(source / "linker-inputs" / "inputs.json")
    directories = ledger.evidence.dataset_dirs(blocks)
    for role, table in payload["tables"].items():
        artifact = path.parent / table["path"]
        _check_digest(artifact, table["sha256"])
        place(artifact, fit / "linker-tasks" / f"{role}.parquet")
        table["path"] = f"{role}.parquet"
        for block, spec in table["blocks"].items():
            original = originals[block]
            for key in ("input_manifest", "seeds"):
                if (path.parent / spec[key]).resolve() != (source / "linker-inputs" / original[key]).resolve():
                    raise ValueError(f"Frozen task {key} differs from its inputs for {block!r}")
                spec[key] = f"../linker-inputs/{inputs[block][key]}"
            if (path.parent / spec["arrow_dir"]).resolve() != directories[block]:
                raise ValueError(f"Frozen task Arrow dataset differs from the intake for {block!r}")
            name = ledger.evidence.blocks[block]["dataset"]
            spec["arrow_dir"] = f"../requests/datasets/{name}"
    write_fresh_json(fit / "linker-tasks" / path.name, payload)


def _request_signatures(directory: Path) -> tuple[dict[str, str], str]:
    with (
        ArrowDataset.open(directory, require_specter=True, require_name_counts_index=True) as arrow,
        arrow.use() as lease,
    ):
        with lease.open_file("papers") as source:
            papers = pa.ipc.open_file(source).read_all().column("paper_id")
            paper_ids = set(papers.to_pylist())
        with lease.open_file("signatures") as source:
            table = pa.ipc.open_file(source).read_all().select(["signature_id", "paper_id"])
            signatures = {row["signature_id"]: row["paper_id"] for row in table.to_pylist()}
        if len(signatures) != table.num_rows or len(paper_ids) != len(papers) or set(signatures.values()) - paper_ids:
            raise ValueError(f"Request dataset {directory.name} has duplicate IDs or signatures without papers")
        return signatures, arrow.generation_id


def _validate_inputs(
    root: Path, name: str, ledger: IdentityLedger, signatures: dict[str, dict[str, str]], generations: dict[str, str]
) -> tuple[dict[str, str], dict[str, FrozenBlockInputs]]:
    inputs = root / FIT_DIRECTORY / name
    roles = ledger.roles
    common = require_linker_input_binding(
        roles, read_json_object(inputs / "inputs_binding.json"), index_sha256=ledger.evidence.name_counts_index_sha256
    )
    entries = read_json_object(inputs / "inputs.json")
    if name == "mining-inputs":
        require_fit_pool_coverage(roles, set(entries))
    elif set(entries) != {block for block, role in roles.block_to_role.items() if role in _TASK_ROLES}:
        raise ValueError("Frozen linker inputs do not cover the assigned fit and gate blocks")
    result = {}
    for block, entry in entries.items():
        paths = {key: _contained(root, inputs, entry[key]) for key in _INPUT_FIELDS}
        record = read_json_object(paths["input_manifest"])
        require_linker_input_receipt(
            roles, block, record, common, {paths[key]: sha256_file(paths[key]) for key in ("queries", "seeds")}
        )
        seeds = read_seed_components(paths["seeds"])
        queries = read_fit_pool_queries(paths["queries"], block, record)
        missing = (seeds.keys() | queries) - signatures[block].keys()
        if missing or not queries.isdisjoint(seeds) or record["binding"]["generation"] != generations[block]:
            raise ValueError(f"Invalid frozen {name} for {block!r}: {len(missing)} unpublished signatures")
        result[block] = FrozenBlockInputs(paths, queries, set(seeds.values()))
    return common, result


def validate_fit_artifacts(root: Path, binding: dict[str, str]) -> dict[str, Any]:
    """Verify portable bindings and signature coverage in a published fit."""
    from s2and.production_model import pairwise_bundle_binding
    from scripts.eps.sweep_eps_on_linking_gold import _hash_directory

    fit = root / FIT_DIRECTORY
    require_portable_metadata(fit)
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("fit_artifacts must contain path and sha256")
    receipt = _contained(root, root, binding["path"])
    if receipt != fit / "manifest.json":
        raise ValueError("Release root must bind fit/manifest.json")
    _check_digest(receipt, binding["sha256"])
    manifests = read_json_object(receipt)
    if manifests.keys() != _fit_manifests(root, fit):
        raise ValueError("Fit manifest does not cover its required inputs")
    for name, digest in manifests.items():
        _check_digest(fit / name, digest)
    evidence = fit / "evidence" / "manifest.json"
    evidence_record = read_json_object(evidence)
    requests = _contained(root, evidence.parent, evidence_record["snapshot_root"])
    if requests != fit / "requests":
        raise ValueError("Fit evidence must bind the published requests")
    roles = load_block_roles(fit / "freeze" / "assignments.json")
    ledger = load_identity_ledger(evidence, roles)
    with (fit / "freeze" / "assignments.csv").open(encoding="utf-8", newline="") as stream:
        pairs = [(row["block_key"], row["role"]) for row in csv.DictReader(stream)]
    if len(pairs) != len(roles.block_to_role) or dict(pairs) != roles.block_to_role:
        raise ValueError("Frozen role CSV differs from the JSON assignments")
    intake = read_json_object(requests / SNAPSHOT_BINDING)
    index = ledger.evidence.name_counts_index_sha256
    _check_digest(root / "name_counts_index" / "manifest.json", index)
    if (
        intake.get(FREEZE_SHA256_FIELD) != roles.sha256
        or intake["name_counts_index_sha256"] != index
        or canonical_json_digest([intake["snapshot_id"], index]) != ledger.evidence.intake_sha256
    ):
        raise ValueError("Published request intake binding does not match the freeze")
    directories = ledger.evidence.dataset_dirs(ledger.evidence.blocks)
    if set(generic_dataset_manifests(requests)) != {entry["dataset"] for entry in ledger.evidence.blocks.values()}:
        raise ValueError("Published request datasets differ from the evidence blocks")
    signatures, generations, coverage = {}, {}, {}
    for block, directory in directories.items():
        if directory != requests / "datasets" / ledger.evidence.blocks[block]["dataset"]:
            raise ValueError(f"Unexpected request dataset directory for {block!r}")
        record = read_json_object(directory / "manifest.json")
        if _contained(root, directory, record["paths"]["name_counts_index"]) != root / "name_counts_index":
            raise ValueError(f"Request dataset {block!r} does not use the release name-counts index")
        signatures[block], generations[block] = _request_signatures(directory)
        rows = ledger.evidence.read_block(block, dataset_dir=directory)
        missing = sum(signatures[block].get(sid) != row["corpus_paper_id"] for sid, row in rows.items())
        if missing or rows.keys() != signatures[block].keys():
            raise ValueError(
                f"Evidence coverage for {block!r}: {missing} rows refer to unpublished signatures or papers"
            )
        coverage[block] = {"ledger_rows": len(rows), "unpublished_ledger_rows": missing}
    mining, partitions = _validate_inputs(root, "mining-inputs", ledger, signatures, generations)
    _validate_mined(root, roles, mining, partitions, signatures)
    linker, inputs = _validate_inputs(root, "linker-inputs", ledger, signatures, generations)
    model = fit / "pairwise-model"
    authority = load_packaged_artifact_authority(name_counts_index_root=root / "name_counts_index")
    pairwise_bundle_binding(model, expected_artifact_hashes=authority.hashes)
    if _hash_directory(model)[2] != linker["model_sha256"]:
        raise ValueError("Frozen seeds use a different calibrated pairwise model")
    config = read_json_object(model / "reproducibility" / "pairwise_training_config.json")
    if (recipe := config.get("mined_pairs")) is not None and recipe != mining_binding(fit, recipe["sampling"]):
        raise ValueError("The pairwise model does not bind the published mining inputs")
    from scripts.linker.train_linker_and_finalize import _load_target

    _load_target(fit / "linker-target.json")
    _validate_tasks(root, roles, linker, inputs, directories, generations, coverage)
    return coverage


def _validate_mined(
    root: Path,
    roles: BlockRoles,
    common: dict[str, str],
    partitions: dict[str, FrozenBlockInputs],
    signatures: dict[str, dict[str, str]],
) -> None:
    path = root / FIT_DIRECTORY / "mined" / "pairs.csv"
    record = read_json_object(path.with_suffix(".csv.manifest.json"))
    require_fit_pool_coverage(roles, set(record["blocks"]))
    roles.require_bindings(record, set(partitions), context="Mined pairs")
    if any(record[key] != value for key, value in common.items()):
        raise ValueError("Mined pairs do not match the mining inputs")
    _check_digest(path, record["output_sha256"])
    for block, spec in record["blocks"].items():
        paths = partitions[block].paths
        if _contained(root, path.parent, spec["assignments_path"]) != paths["seeds"]:
            raise ValueError(f"Mined pairs bind different assignments for {block!r}")
        _check_digest(paths["seeds"], spec["assignments_sha256"])
        if spec["assignment_binding"] != read_json_object(paths["input_manifest"])["binding"]:
            raise ValueError(f"Mined pairs bind a different receipt for {block!r}")
    counts: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    seen: set[tuple[str, str, str]] = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            block = row["block_key"]
            left, right = sorted((row["signature_id_1"], row["signature_id_2"]))
            key = (block, left, right)
            counts[block] += 1
            if key in seen or left == right:
                raise ValueError(f"Duplicate or self-paired signatures in mined block {block!r}")
            seen.add(key)
            if block not in partitions or {left, right} - signatures[block].keys():
                invalid[block] += 1
    if invalid:
        raise ValueError(f"Mined pairs refer to unpublished signatures: {dict(invalid)}")
    expected = Counter(
        {
            block: sum(stratum["sampled_pairs"] for stratum in spec["strata"].values())
            for block, spec in record["blocks"].items()
        }
    )
    if counts != expected:
        raise ValueError("Mined pair counts differ from the manifest")


def _validate_tasks(
    root: Path,
    roles: BlockRoles,
    common: dict[str, str],
    inputs: dict[str, FrozenBlockInputs],
    directories: dict[str, Path],
    generations: dict[str, str],
    coverage: dict[str, Any],
) -> None:
    from s2and import __version__
    from s2and.incremental_linking.contracts import DEFAULT_RETRIEVAL_TOP_K
    from scripts.common.distance_policy import DISTANCE_POLICY_VERSION
    from scripts.linker.build_linker_task_tables import _TASK_COLUMNS, TASK_MANIFEST
    from scripts.linker.train_linker_and_finalize import _validate_frozen_task_bindings

    path = root / FIT_DIRECTORY / "linker-tasks" / TASK_MANIFEST
    manifest = read_json_object(path)
    if set(manifest["tables"]) != set(_TASK_ROLES) or manifest["linker_input_binding"] != common:
        raise ValueError("Frozen linker tables must cover fit and gate with their matching inputs")
    if (
        manifest["distance_policy_version"] != DISTANCE_POLICY_VERSION
        or manifest["s2and_version"] != __version__
        or manifest["retrieval_top_k"] != DEFAULT_RETRIEVAL_TOP_K
    ):
        raise ValueError("Frozen linker tables use a different package, distance policy, or retrieval limit")
    for table in manifest["tables"].values():
        for block, spec in table["blocks"].items():
            paths = inputs[block].paths
            if (
                any(_contained(root, path.parent, spec[key]) != paths[key] for key in ("seeds", "input_manifest"))
                or _contained(root, path.parent, spec["arrow_dir"]) != directories[block]
                or spec["arrow_generation_id"] != generations[block]
            ):
                raise ValueError(f"Frozen task inputs differ for {block!r}")
        table_path = _contained(root, path.parent, table["path"])
        _check_digest(table_path, table["sha256"])
        parquet = pq.ParquetFile(table_path)
        if set(_TASK_COLUMNS) - set(parquet.schema_arrow.names):
            raise ValueError(f"Frozen linker table has missing feature inputs: {table_path.name}")
        rows = parquet.read(columns=["dataset", "query_signature_id", "candidate_component_key"])
        counts: Counter[str] = Counter()
        missing: Counter[str] = Counter()
        seen: set[tuple[str, str, str]] = set()
        for row in rows.to_pylist():
            block, query, component = row["dataset"], row["query_signature_id"], row["candidate_component_key"]
            key = (block, query, component)
            if key in seen:
                raise ValueError(f"Duplicate linker candidate row in {block!r}")
            seen.add(key)
            counts[block] += 1
            if (
                block not in table["blocks"]
                or query not in inputs[block].queries
                or component not in inputs[block].components
            ):
                missing[block] += 1
        if missing:
            raise ValueError(f"Frozen tasks refer to unpublished or unbound signatures: {dict(missing)}")
        expected = Counter({block: spec["counts"]["rows"] for block, spec in table["blocks"].items()})
        if counts != expected:
            raise ValueError("Frozen linker task row counts differ from the manifest")
        for block in expected:
            coverage[block].update(task_rows=counts[block], unpublished_task_rows=0)
    _validate_frozen_task_bindings(manifest, roles, manifest_dir=path.parent)
