"""Write the published inference, dataset, and source bundles from one prepared snapshot.

The snapshot is the output of ``package_corrected_datasets.py``. The dataset bundle
trains and evaluates models from published Arrow data alone: one complete benchmark
Arrow dataset per source with its held-out blocks and frozen test pairs, augmented
Arrow data with fixed pairs, and the incremental linker tasks. The source bundle
holds the editable records that regenerate the Arrow data. The inference bundle
holds the common count index and, when supplied, the complete model.

Each bundle mirrors one S3 prefix. Users sync bundles into one local root.
Files are hardlinked when the output shares the snapshot's volume, otherwise copied.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and._atomic_io import replace_json, write_fresh_json  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_inputs import ArrowDataset, read_arrow_collection_root  # noqa: E402
from s2and.arrow_provenance import PROVENANCE_FILENAME, verify_conversion_provenance  # noqa: E402
from s2and.arrow_schema import validate_arrow_schema  # noqa: E402
from s2and.feature_port import read_arrow_signature_ids  # noqa: E402
from s2and.incremental_linking.policy import NAME_COUNTS_MANIFEST_SHA256_FIELD  # noqa: E402
from s2and.name_counts_index import NameCountsIndex  # noqa: E402
from s2and.production_bundle_contract import infer_bundle_kind  # noqa: E402
from s2and.production_training_contract import ModelPlan, load_model_plan  # noqa: E402
from scripts.common.email_redaction import (  # noqa: E402
    redact_source_tree,
    scan_tree_for_plaintext_emails,
)
from scripts.common.plan_datasets import require_arrow_plan  # noqa: E402
from scripts.common.release_fit_artifacts import (  # noqa: E402
    FIT_DIRECTORY,
    PAIRWISE_HEADS,
    bind_fit_manifest,
    check_digest,
    mining_binding,
    publish_fit_inputs,
    requires_fit,
)
from scripts.common.release_root_checks import validate_arrow_layout, validate_release_root  # noqa: E402
from scripts.common.unknown_signatures import load_unknown_signatures  # noqa: E402
from scripts.eps.sweep_eps_on_linking_gold import _hash_directory  # noqa: E402

# The giant-block ORCID B3 sweep reads the ORCID-error list from the data root.
DATASET_FILES = (
    "LICENSE.txt",
    "manifest.json",
    "replay_manifest.json",
    "bundle.json",
    "orcid_error_query_signatures.json",
)
DATASET_DIRS = ("benchmarks", "datasets", "labels", "components", "splits")
DATASET_OPTIONAL_DIRS = ("evaluation_inputs", "incremental_patent_tasks")
SOURCE_FILES = ("LICENSE.txt",)
SOURCE_OPTIONAL_FILES = ("excluded_query_views.json",)
SOURCE_DIRS = ("corrected_sources",)
SOURCE_OPTIONAL_DIRS = ("corrected_replay",)
# Windows reports a cross-volume hardlink as ERROR_NOT_SAME_DEVICE.
_WINDOWS_NOT_SAME_DEVICE = 17
# Folders an interrupted conversion leaves behind (".<dataset>.staging-*", ".<dataset>.previous-*").
# A staging leftover can hold unredacted tables, so a release refuses to copy either kind.
_STAGING_LEFTOVER = re.compile(r"\..+\.(?:staging|previous)-")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _place(source: Path, target: Path) -> None:
    """Hardlink one immutable file, or copy it across volumes."""

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV and getattr(error, "winerror", None) != _WINDOWS_NOT_SAME_DEVICE:
            raise
        shutil.copy2(source, target)


def _place_tree(source: Path, target: Path) -> int:
    count = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(_STAGING_LEFTOVER.match(part) for part in relative.parts):
            raise ValueError(
                f"{source.name}/{relative.as_posix()} is left over from an interrupted conversion; delete it, "
                "then write the release again"
            )
        if path.is_file() and path.suffix != ".lock":
            _place(path, target / path.relative_to(source))
            count += 1
    return count


def _place_model(source: Path, target: Path, dataset: Path, plan: ModelPlan, fit_root: Path | None) -> None:
    """Copy the model allowlist and relocate a verified legacy training configuration."""
    manifest_path = source / "manifest.json"
    manifest = _read_json(manifest_path)
    hashes = manifest["sha256"]
    infer_bundle_kind(hashes)
    for name, digest in hashes.items():
        check_digest(source / name, digest)
        _place(source / name, target / name)
    relative = "reproducibility/pairwise_training_config.json"
    _place(manifest_path, target / manifest_path.name)
    if fit_root is None:
        return
    _require(relative in hashes, "Fit model is missing its recorded training configuration")
    config_path = target / relative
    original = _read_json(config_path)
    _require(
        original.get("model_plan_content_sha256") == plan.content_sha256,
        "Model training configuration binds a different model plan",
    )

    def published_path(original_path: str, actual: Path) -> str:
        relative_path = actual.relative_to(dataset).as_posix()
        if not (Path(original_path).is_absolute() or PureWindowsPath(original_path).drive):
            _require(Path(original_path).as_posix() == relative_path, "Model training path differs from its plan")
        return relative_path

    config = _read_json(config_path)
    for name, spec in config.get("dataset_inputs", {}).items():
        roles = plan.datasets[name].files
        spec["arrow_dir"] = published_path(spec["arrow_dir"], roles["arrow"].parent)
        spec["files"] = {role: published_path(path, roles[role]) for role, path in spec["files"].items()}
    for name, spec in config.get("unknown_signature_inputs", {}).items():
        if spec["path"] is not None:
            path = plan.datasets[name].files["unknown_signatures"]
            _require(sha256_file(path) == spec["sha256"], f"Model unknown-signature list differs for {name}")
            spec["path"] = published_path(spec["path"], path)
    if (recipe := config.get("mined_pairs")) is not None:
        _require(mining_binding(fit_root, recipe["sampling"]) == recipe, "Model used different mining inputs")
        config["mined_pairs"] = mining_binding(dataset / FIT_DIRECTORY, recipe["sampling"])
    if config != original:
        replace_json(config_path, config)
        hashes[relative] = sha256_file(config_path)
        replace_json(target / manifest_path.name, manifest)


def _place_fit(
    source: Path, dataset: Path, inference: Path, model: Path | None, plan: ModelPlan, index_digest: str
) -> None:
    fit_model = dataset / FIT_DIRECTORY / "pairwise-model"
    calibrated = source / "pairwise-model"
    complete = inference / f"production_model_v{plan.release_version}"

    def place_model() -> tuple[str, str]:
        _place_model(calibrated, fit_model, dataset, plan, source)
        digests = (_hash_directory(calibrated)[2], _hash_directory(fit_model)[2])
        if model is not None:
            _place_model(model.resolve(), complete, dataset, plan, source)
            for head in PAIRWISE_HEADS:
                if sha256_file(fit_model / head) == sha256_file(complete / head):
                    (fit_model / head).unlink()
        return digests

    publish_fit_inputs(source, dataset, place=_place, index_digest=index_digest, place_model=place_model)
    bind_fit_manifest(dataset)


def _validate_benchmark_training_metadata(arrow_dataset: ArrowDataset) -> None:
    """Require the paper, position, and block metadata used to build training data."""
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    names = ("paper_id", "author_position", "author_block")
    context = f"{arrow_dataset.root}: benchmark training signatures"
    with arrow_dataset.use() as lease, lease.open_file("signatures") as source:
        schema = ipc.open_file(source).schema
        validate_arrow_schema(schema, table_name="signatures", columns=names)
        columns = [schema.get_field_index(name) for name in names]
        reader = ipc.open_file(source, options=ipc.IpcReadOptions(included_fields=columns))
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            for name in names:
                values = batch.column(name)
                if values.null_count:
                    raise ValueError(f"{context} contain null {name} in batch {batch_index}")
                if name != "author_position" and pc.any(pc.equal(values, "")).as_py():
                    raise ValueError(f"{context} contain empty {name} in batch {batch_index}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _random_block_roles(
    name: str,
    model: Mapping[str, Path],
    evaluation: Mapping[str, Path],
    *,
    snapshot_benchmark: Path,
    benchmark: Path,
    pairwise: Path,
) -> dict[str, Path]:
    """Prove that the benchmark Arrow rebuilds the prepared populations, then declare them.

    Reads use the snapshot copy, whose manifest still resolves the shared count index.
    """

    model_ids = set(_read_json(model["signatures"]))
    evaluation_ids = set(_read_json(evaluation["signatures"]))
    blocks = _read_json(evaluation["blocks"])
    block_ids = {str(member) for members in blocks.values() for member in members}
    with ArrowDataset.open(snapshot_benchmark) as arrow_dataset:
        complete = read_arrow_signature_ids(arrow_dataset)
        _require(bool(complete), f"{name}: benchmark Arrow signatures table has no rows")
        _validate_benchmark_training_metadata(arrow_dataset)
    _require(not model_ids & evaluation_ids, f"{name}: development and outer-test signatures overlap")
    _require(block_ids == evaluation_ids, f"{name}: held-out blocks differ from the outer-test signatures")
    _require(model_ids | evaluation_ids <= complete, f"{name}: prepared signatures are missing from the benchmark")
    clusters = _read_json(snapshot_benchmark / f"{name}_clusters.json")
    selected: dict[str, Any] = {}
    for cluster_id, cluster in clusters.items():
        members = [member for member in cluster["signature_ids"] if str(member) in model_ids]
        if members:
            selected[cluster_id] = {**cluster, "signature_ids": members}
    _require(selected == _read_json(model["clusters"]), f"{name}: benchmark clusters do not rebuild the model labels")
    pair_ids = {
        str(row[key]) for row in _read_json(evaluation["pairs"]) for key in ("signature_id_1", "signature_id_2")
    }
    _require(pair_ids <= block_ids, f"{name}: held-out pairs use signatures outside the held-out blocks")
    unknown = load_unknown_signatures({"clusters": snapshot_benchmark / f"{name}_clusters.json"})
    for population, files, ids in (("development", model, model_ids), ("outer-test", evaluation, evaluation_ids)):
        declared = load_unknown_signatures(files).ids
        _require(declared == unknown.ids & ids, f"{name}: the {population} unknown list is not the benchmark list")

    heldout = pairwise / "heldout" / name
    _place(evaluation["blocks"], heldout / "test_blocks.json")
    _place(evaluation["pairs"], heldout / "test_pairs.json")
    roles = {
        "arrow": benchmark / "manifest.json",
        "clusters": benchmark / f"{name}_clusters.json",
        "heldout_blocks": heldout / "test_blocks.json",
        "heldout_pairs": heldout / "test_pairs.json",
    }
    if unknown.path is not None:
        roles["unknown_signatures"] = benchmark / unknown.path.name
    excluded = complete - model_ids - evaluation_ids
    if excluded:
        # Producers can reserve signatures outside both development and the outer test.
        roles["excluded_signatures"] = pairwise / "excluded" / f"{name}.json"
        roles["excluded_signatures"].parent.mkdir(parents=True, exist_ok=True)
        write_fresh_json(roles["excluded_signatures"], sorted(excluded))
    return roles


def _fixed_pair_roles(
    name: str,
    model: Mapping[str, Path],
    evaluation: Mapping[str, Path],
    *,
    arrow_source: Path,
    dataset: Path,
    source: Path | None,
) -> dict[str, Path]:
    """Publish one Arrow copy with its fixed pairs, and optionally its editable records as source."""

    target = dataset / "pairwise" / name
    for path in sorted(arrow_source.iterdir()):
        if path.is_file() and path.name != "manifest.json" and path.suffix != ".lock":
            _place(path, target / path.name)
    manifest = _read_json(arrow_source / "manifest.json")
    # The dataset moves, so only its relative path to the shared count index changes.
    index = Path(os.path.relpath(dataset / "name_counts_index", target)).as_posix()
    manifest["paths"]["name_counts_index"] = index
    write_fresh_json(target / "manifest.json", manifest)
    _place(model["train_pairs"], target / "train_pairs.csv")
    _place(model["val_pairs"], target / "val_pairs.csv")
    _place(evaluation["pairs"], target / "test_pairs.json")
    if source is not None:
        for role in ("signatures", "papers", "specter_embeddings"):
            _place(model[role], source / name / model[role].name)
    return {
        "arrow": target / "manifest.json",
        "train_pairs": target / "train_pairs.csv",
        "val_pairs": target / "val_pairs.csv",
        "heldout_pairs": target / "test_pairs.json",
    }


def _resolve_inputs(snapshot: Path) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Path]]]]:
    pairwise = snapshot / "pairwise"
    inputs = _read_json(pairwise / "inputs.json")
    files = {
        mode: {
            name: {role: (pairwise / spec["path"]).resolve() for role, spec in roles.items()}
            for name, roles in sources.items()
        }
        for mode, sources in inputs["sources"].items()
    }
    return inputs, files


def write_release_bundles(
    snapshot: Path,
    output_root: Path,
    *,
    model: Path | None = None,
    fit_root: Path | None = None,
    skip_source_bundle: bool = False,
    scrub_free_text_emails: bool = True,
    verify_no_plaintext_emails: bool = True,
) -> dict[str, Any]:
    """Write ``inference``, ``dataset``, and optionally ``source`` under ``output_root``.

    Args:
        snapshot: Prepared snapshot from ``package_corrected_datasets.py``.
        output_root: New directory for the bundles.
        model: Optional complete model directory for the inference bundle.
        fit_root: Frozen 1.5 fit artifacts and calibrated pairwise model to publish.
        skip_source_bundle: Omit the ``source`` bundle (recommended for 1.5+).
        scrub_free_text_emails: Scrub plaintext emails from free-text fields in addition
            to hashing structured email columns (default on).
        verify_no_plaintext_emails: Scan every staged file with both email detectors, reject
            file types, text encodings and Arrow column types the scan cannot read, and fail if any
            plaintext email remains (default on).

    Returns:
        File counts, byte counts, the dataset model-plan digest, and email redaction counts per tree.

    Raises:
        FileExistsError: If ``output_root`` exists.
        ValueError: If the model is bound to another name-count index, the Arrow data
            does not rebuild the prepared populations, a replay, benchmark or pairwise dataset
            still needs redaction, an input holds a leftover conversion folder, the staged
            dataset root fails the normal release-root reader or its conversion provenance, or
            plaintext emails remain when ``verify_no_plaintext_emails`` is enabled.
    """

    snapshot = snapshot.resolve()
    final_root = output_root.resolve()
    if final_root.exists():
        raise FileExistsError(final_root)
    # Assemble and verify in a private sibling directory; only a finished, verified release is
    # renamed to output_root, and any failure removes the staging tree.
    final_root.parent.mkdir(parents=True, exist_ok=True)
    output_root = Path(tempfile.mkdtemp(dir=final_root.parent, prefix=f".{final_root.name}.staging-"))
    try:
        result = _assemble_release(
            snapshot,
            output_root,
            model=model,
            fit_root=fit_root.resolve() if fit_root is not None else None,
            skip_source_bundle=skip_source_bundle,
            scrub_free_text_emails=scrub_free_text_emails,
            verify_no_plaintext_emails=verify_no_plaintext_emails,
        )
        _verify_user_root(output_root, publishing=model is not None or fit_root is not None)
        if final_root.exists():
            raise FileExistsError(final_root)
        output_root.replace(final_root)
    except BaseException:
        shutil.rmtree(output_root, ignore_errors=True)
        raise
    return {**result, "output_root": str(final_root)}


def _verify_user_root(output_root: Path, *, publishing: bool) -> None:
    """Open the staged bundles as a user does after syncing ``inference`` and ``dataset`` into one root.

    Every dataset that the root and replay manifests bind must pass the normal release-root reader,
    every conversion provenance record must still describe its tables, and every benchmark must
    carry one. So a release cannot publish a bundle that the normal reader rejects.
    """
    view = Path(tempfile.mkdtemp(dir=output_root.parent, prefix=f"{output_root.name}.verify-"))
    try:
        # Links, not copies: the view costs no disk space and is removed afterwards.
        _place_tree(output_root / "dataset", view)
        inference = output_root / "inference"
        _place_tree(inference / "name_counts_index", view / "name_counts_index")
        for model in inference.iterdir():
            if model.is_dir() and model.name != "name_counts_index":
                for name in ("manifest.json", *_read_json(model / "manifest.json")["sha256"]):
                    _place(model / name, view / model.name / name)
        if publishing:
            validate_release_root(view)
        else:
            validate_arrow_layout(view)
        for record in sorted(view.rglob(PROVENANCE_FILENAME)):
            verify_conversion_provenance(record.parent, expected_source_sha256={})
        benchmarks, _, _ = read_arrow_collection_root(view / "manifest.json")
        missing = sorted(name for name, path in benchmarks.items() if not (path.parent / PROVENANCE_FILENAME).is_file())
        _require(not missing, f"Benchmark datasets have no conversion provenance: {missing}")
    finally:
        shutil.rmtree(view, ignore_errors=True)


def _assemble_release(
    snapshot: Path,
    output_root: Path,
    *,
    model: Path | None,
    fit_root: Path | None,
    skip_source_bundle: bool,
    scrub_free_text_emails: bool,
    verify_no_plaintext_emails: bool,
) -> dict[str, Any]:
    old_plan = _read_json(snapshot / "pairwise" / "model_plan.json")
    version = old_plan["release_version"]
    if model is not None and fit_root is None and requires_fit(version):
        raise ValueError("Publishing a complete 1.5 or later model requires --fit-root")
    if fit_root is not None and model is None and requires_fit(version):
        raise ValueError("Publishing 1.5 or later fit inputs requires --model")
    inputs, files = _resolve_inputs(snapshot)
    inference, dataset, source = (output_root / name for name in ("inference", "dataset", "source"))

    # Runtime opens skip the full digest and record checks, so check the index before publishing it.
    index = NameCountsIndex.open(snapshot / "name_counts_index", verify=True)
    if model is not None:
        # A model bound to another index fails at its first prediction; refuse it before writing.
        contract = _read_json(model.resolve() / "clusterer.json")["feature_contract"]
        bound = contract.get(NAME_COUNTS_MANIFEST_SHA256_FIELD)
        # A model that uses no name counts declares no binding.
        if bound is not None and bound != index.manifest_sha256:
            raise ValueError(
                f"Model {model} is bound to name-count index {bound}, not the packaged {index.manifest_sha256}; "
                "rebind it with scripts/release/rebind_name_counts_index.py"
            )
    _place_tree(snapshot / "name_counts_index", inference / "name_counts_index")
    _place(snapshot / "LICENSE.txt", inference / "LICENSE.txt")

    for name in DATASET_FILES:
        _place(snapshot / name, dataset / name)
    for name in DATASET_DIRS:
        _place_tree(snapshot / name, dataset / name)
    for name in DATASET_OPTIONAL_DIRS:
        if (snapshot / name).is_dir():
            _place_tree(snapshot / name, dataset / name)
    if not skip_source_bundle:
        for name in SOURCE_FILES:
            _place(snapshot / name, source / name)
        for name in SOURCE_OPTIONAL_FILES:
            if (snapshot / name).is_file():
                _place(snapshot / name, source / name)
        for name in SOURCE_DIRS:
            _place_tree(snapshot / name, source / name)
        for name in SOURCE_OPTIONAL_DIRS:
            if (snapshot / name).is_dir():
                _place_tree(snapshot / name, source / name)

    pairwise = dataset / "pairwise"
    plan_roles: dict[str, dict[str, Path]] = {}
    for name in old_plan["datasets"]:
        model_files, evaluation_files = files["model"][name], files["evaluation"][name]
        if "clusters" in model_files:
            plan_roles[name] = _random_block_roles(
                name,
                model_files,
                evaluation_files,
                snapshot_benchmark=snapshot / "benchmarks" / name,
                benchmark=dataset / "benchmarks" / name,
                pairwise=pairwise,
            )
        else:
            plan_roles[name] = _fixed_pair_roles(
                name,
                model_files,
                evaluation_files,
                arrow_source=(snapshot / "pairwise" / inputs["arrow"]["model"] / name).resolve(),
                dataset=dataset,
                source=None if skip_source_bundle else source,
            )
    plan = {
        "release_version": old_plan["release_version"],
        "datasets": {
            name: {
                role: {"path": Path(os.path.relpath(path, pairwise)).as_posix(), "sha256": sha256_file(path)}
                for role, path in roles.items()
            }
            for name, roles in plan_roles.items()
        },
        "eps": old_plan["eps"],
    }
    plan_path = pairwise / "model_plan.json"
    write_fresh_json(plan_path, plan, sort_keys=False)
    published_plan = load_model_plan(plan_path)
    require_arrow_plan(published_plan.datasets)
    for record in sorted(dataset.rglob(PROVENANCE_FILENAME)):
        provenance = _read_json(record)
        for entry in provenance["sources"].values():
            entry.pop("path", None)
        replace_json(record, provenance)
    if fit_root is not None:
        _place_fit(fit_root, dataset, inference, model, published_plan, index.manifest_sha256)
    elif model is not None:
        _place_model(model.resolve(), inference / model.name, dataset, published_plan, None)
    # Replay datasets, benchmarks and pairwise data were redacted at intake and are pinned by root
    # manifests and conversion provenance, so here they are only verified: a value redaction would
    # still change means intake must be re-run. The source JSON is redacted before any hash below is
    # computed; rewrites replace files, so the snapshot files placed by link stay unchanged.
    email_redaction: dict[str, Any] = {}
    for tree in (dataset / "datasets", dataset / "benchmarks", pairwise, dataset / FIT_DIRECTORY):
        if not tree.is_dir():
            continue
        pending = redact_source_tree(tree, scrub_free_text=scrub_free_text_emails, check_only=True)
        if any(pending.values()):
            raise ValueError(
                f"{tree.name}/ holds emails intake did not redact ({pending}); re-run intake "
                "(scripts/intake/convert_to_arrow.py), then repackage the snapshot"
            )
        email_redaction[tree.name] = pending
    if source.is_dir():
        email_redaction[source.name] = redact_source_tree(source, scrub_free_text=scrub_free_text_emails)
    if verify_no_plaintext_emails:
        findings = scan_tree_for_plaintext_emails(output_root, strict=True)
        if findings:
            # Paths and locations are masked by the scanner; the matched text is never printed.
            sample = ", ".join(f"{item['path']} ({item['location']})" for item in findings[:5])
            raise ValueError(f"Plaintext email scan found {len(findings)} match(es) or unreadable files: {sample}")
    bundles = (inference, dataset) if skip_source_bundle else (inference, dataset, source)
    bundle_files = {bundle.name: [path for path in bundle.rglob("*") if path.is_file()] for bundle in bundles}
    return {
        "output_root": str(output_root),
        "files": {name: len(paths) for name, paths in bundle_files.items()},
        "bytes": {name: sum(path.stat().st_size for path in paths) for name, paths in bundle_files.items()},
        "model_plan_sha256": sha256_file(plan_path),
        "email_redaction": email_redaction,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Prepared snapshot root.")
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for the bundles.")
    parser.add_argument("--model", type=Path, help="Complete model directory for the inference bundle.")
    parser.add_argument("--fit-root", type=Path, help="Frozen fit inputs and calibrated pairwise model for 1.5.")
    parser.add_argument("--skip-source-bundle", action="store_true", help="Omit the redundant source bundle.")
    parser.add_argument(
        "--no-scrub-free-text-emails",
        dest="scrub_free_text_emails",
        action="store_false",
        default=True,
        help="Only hash email fields; leave free-text email mentions (not for public releases).",
    )
    parser.add_argument(
        "--no-verify-no-plaintext-emails",
        dest="verify_no_plaintext_emails",
        action="store_false",
        default=True,
        help="Skip the default plaintext-email scan on staged bundles (not recommended for public releases).",
    )
    args = parser.parse_args(argv)
    print(
        json.dumps(
            write_release_bundles(
                args.snapshot,
                args.output_root,
                model=args.model,
                fit_root=args.fit_root,
                skip_source_bundle=args.skip_source_bundle,
                scrub_free_text_emails=args.scrub_free_text_emails,
                verify_no_plaintext_emails=args.verify_no_plaintext_emails,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
