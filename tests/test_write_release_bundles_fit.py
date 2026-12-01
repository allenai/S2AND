"""Fit inputs remain portable and bound to the published release models."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from s2and._sha256 import sha256_file
from s2and.production_bundle import finalize_production_bundle, write_pairwise_production_bundle
from s2and.production_bundle_contract import PAIRWISE_ONLY_MANIFEST_FILES, PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES
from s2and.production_training_contract import load_model_plan, load_packaged_artifact_authority
from scripts.common.release_fit_artifacts import bind_fit_manifest, publish_fit_inputs
from scripts.common.release_root_checks import validate_release_root
from scripts.eps.sweep_eps_on_linking_gold import _hash_directory
from scripts.intake.requests_to_datasets import convert_requests
from scripts.release.write_release_bundles import write_release_bundles
from tests.fixture_templates import copy_template
from tests.helpers import request_bundle
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.test_production_model import _write_synthetic_linker
from tests.test_write_release_bundles import _assert_nothing_published, _user_root, _write, _write_snapshot

pytestmark = pytest.mark.tooling


@pytest.fixture(scope="module")
def _fit_view_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Stage allowlisted files for validator probes on the pre-1.5 test snapshot."""
    tmp_path = tmp_path_factory.mktemp("release_bundles_fit")
    template_inputs = tmp_path / "inputs"
    template_inputs.mkdir()
    snapshot = _write_snapshot(template_inputs)
    output = tmp_path / "bundles"
    write_release_bundles(snapshot, output, skip_source_bundle=True)
    root = _user_root(output, tmp_path / "synced")
    stage = template_inputs / "producer"
    fit = stage / "fit"
    shutil.copytree(root / "name_counts_index", stage / "name_counts_index")
    archives = [
        request_bundle(tmp_path / "raw", "a lovelace", [("1", None), ("2", None)]),
        request_bundle(tmp_path / "raw", "b lovelace", [("1", None)]),
    ]
    convert_requests(
        archives,
        fit / "requests",
        stage / "name_counts_index",
        allowed_papers=frozenset({"1"}),
        abstract_allowed_papers=frozenset(),
    )
    assert "permission_papers" not in json.loads((fit / "requests/intake_manifest.json").read_bytes())
    request = fit / "requests/datasets/a_lovelace"
    assert "permission_filtered_papers" not in json.loads((request / "request_source.json").read_bytes())
    with pa.ipc.open_file(request / "signatures.arrow") as stream:
        assert stream.read_all()["paper_id"].to_pylist() == ["1"]
    roles = {"fit_pool": ["b lovelace"], "gate_thresh": ["a lovelace"]}
    blocks = {block: block.replace(" ", "_") for members in roles.values() for block in members}
    (fit / "evidence").mkdir()
    evidence = {}
    for index, (block, name) in enumerate(blocks.items()):
        filename = f"block-{index:06d}.parquet"
        pq.write_table(pa.table({"signature_id": ["1-0"]}), fit / "evidence" / filename)
        dataset = fit / "requests/datasets" / name
        evidence[block] = {
            "dataset": name,
            "path": filename,
            "dataset_manifest_sha256": sha256_file(dataset / "manifest.json"),
            "request_source_sha256": sha256_file(dataset / "request_source.json"),
        }
    _write(
        fit / "evidence/manifest.json",
        {
            "snapshot_root": "../requests",
            "snapshot_sha256": sha256_file(fit / "requests/manifest.json"),
            "blocks": evidence,
        },
    )
    for directory in ("mining-inputs", "linker-inputs"):
        for name in ("inputs.json", "inputs_binding.json"):
            _write(fit / directory / name, {})
    for name in (
        "mined/pairs.csv.manifest.json",
        "pairwise-model/manifest.json",
        *(f"pairwise-model/{path}" for path in PAIRWISE_ONLY_MANIFEST_FILES.values()),
        *(f"pairwise-model/{path}" for path in PAIRWISE_REPRODUCIBILITY_MANIFEST_FILES.values()),
    ):
        _write(fit / name, {})
    _write(fit / "linker-target.json", {"note": "https://example.org/fit"})
    _write(
        fit / "freeze/assignments.json",
        {
            "roles": roles,
            "block_orcids": {block: [] for block in blocks},
            "verification": {"cross_role_orcid_overlap": 0},
            "pairwise_validation_blocks": [],
        },
    )
    inputs = {}
    tables = {}
    for role, (block,) in roles.items():
        name = blocks[block]
        entry = {
            "input_manifest": f"{name}/manifest.json",
            "seeds": f"{name}/seeds.parquet",
            "queries": f"{name}/queries.json",
        }
        inputs[block] = entry
        _write(fit / "linker-inputs" / entry["input_manifest"], {})
        _write(fit / "linker-inputs" / entry["queries"], [])
        pq.write_table(
            pa.table({"signature_id": ["1-0"], "component_key": ["seed"]}), fit / "linker-inputs" / entry["seeds"]
        )
        tables[role] = {
            "path": f"{role}.parquet",
            "blocks": {
                block: {
                    "arrow_dir": f"../requests/datasets/{name}",
                    **{key: f"../linker-inputs/{entry[key]}" for key in ("input_manifest", "seeds")},
                }
            },
        }
        (fit / "linker-tasks").mkdir(exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "dataset": [block],
                    "label": pa.array([None if role == "gate_thresh" else 1], type=pa.int8()),
                    **dict.fromkeys(
                        ("query_gold_scored", "candidate_gold_scored", "gold_safe_target", "whole_author_holdout"),
                        [False],
                    ),
                }
            ),
            fit / "linker-tasks" / f"{role}.parquet",
        )
    _write(fit / "linker-inputs/inputs.json", inputs)
    _write(fit / "linker-tasks/linker_tasks.json", {"tables": tables})
    (fit / "freeze/assignments.csv").write_text("block_key,role\n", encoding="utf-8")
    (fit / "mined/pairs.csv").write_text("block_key\n", encoding="utf-8")
    publish_fit_inputs(fit, root, place=_copy_fit_file)
    assert {path.relative_to(fit): sha256_file(path) for path in fit.rglob("*") if path.is_file()} == {
        path.relative_to(root / "fit"): sha256_file(path)
        for path in (root / "fit").rglob("*")
        if path.is_file() and path != root / "fit/manifest.json"
    }
    root.rename(tmp_path / "relocated")
    return tmp_path


@pytest.fixture
def fit_view(_fit_view_template: Path, tmp_path: Path) -> Path:
    root = tmp_path / "relocated"
    copy_template(_fit_view_template / "relocated", root)
    return root


def _copy_fit_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def test_fit_manifest_checks_inventory_and_paths(fit_view: Path) -> None:
    root = fit_view
    table = root / "fit/linker-target.json"
    validate_release_root(root)

    extra = _write(root / "fit/private-judgments.json", {})
    with pytest.raises(ValueError, match="Fit manifest inventory mismatch"):
        validate_release_root(root)
    receipt = root / "fit/manifest.json"
    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Fit manifest inventory mismatch"):
        validate_release_root(root)
    extra.unlink()
    receipt.unlink()
    bind_fit_manifest(root)
    _write(table, {"note": r"Trained from D:\Users\example\fit"})
    with pytest.raises(ValueError, match="Fit artifact digest mismatch"):
        validate_release_root(root)

    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Machine-local path"):
        validate_release_root(root)

    _write(table, {"note": "published fit"})
    with gzip.open(root / "note.txt.gz", "wt", encoding="utf-8") as stream:
        stream.write("Trained from /var/run/fit.")
    receipt.unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Machine-local path in note.txt.gz"):
        validate_release_root(root)


@pytest.mark.parametrize(
    "column", ["label", "judge_notes", "query_gold_scored", "gold_safe_target", "whole_author_holdout"]
)
def test_fit_manifest_rejects_private_gate_columns(fit_view: Path, column: str) -> None:
    root = fit_view
    gate = root / "fit/linker-tasks/gate_thresh.parquet"
    values = pq.read_table(gate).to_pydict()
    pq.write_table(pa.table({**values, column: [True]}), gate)
    (root / "fit/manifest.json").unlink()
    bind_fit_manifest(root)
    with pytest.raises(ValueError, match="Unexpected columns" if column == "judge_notes" else "judged labels"):
        validate_release_root(root)


@pytest.mark.parametrize("change", ["intake", "source", "permission", "row_role", "gate_only", "wrong_blocks"])
def test_fit_manifest_checks_public_metadata_and_frozen_roles(fit_view: Path, change: str) -> None:
    fit = fit_view / "fit"
    if change in {"intake", "source", "permission"}:
        path = (
            fit
            / "requests"
            / ("datasets/a_lovelace/request_source.json" if change == "source" else "intake_manifest.json")
        )
        payload = json.loads(path.read_bytes())
        target = payload["permission_sha256"] if change == "permission" else payload
        target["judge_notes"] = "private notes"
        _write(path, payload)
        message = "Unexpected fit request metadata"
    elif change == "row_role":
        pq.write_table(pa.table({"dataset": ["a lovelace"], "label": [1]}), fit / "linker-tasks/fit_pool.parquet")
        message = "Rows .* do not match the frozen block roles"
    else:
        path = fit / "linker-tasks/linker_tasks.json"
        manifest = json.loads(path.read_bytes())
        if change == "gate_only":
            del manifest["tables"]["fit_pool"]
            (path.parent / "fit_pool.parquet").unlink()
            message = "Linker task tables do not match the frozen block roles"
        else:
            manifest["tables"]["fit_pool"]["blocks"] = {}
            message = "Unexpected linker task table"
        _write(path, manifest)
    (fit / "manifest.json").unlink()
    bind_fit_manifest(fit_view)
    with pytest.raises(ValueError, match=message):
        validate_release_root(fit_view)


@pytest.fixture(scope="module")
def _complete_fit_template(_fit_view_template: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_path = tmp_path_factory.mktemp("release_bundles_complete_fit")
    inputs = tmp_path / "inputs"
    # Keep the snapshot and its sibling sources under the same rebase root.
    copy_template(_fit_view_template / "inputs", inputs)
    root = tmp_path / "relocated"
    copy_template(_fit_view_template / "relocated", root)
    snapshot = inputs / "snapshot"
    plan_path = root / "pairwise/model_plan.json"
    for path in (snapshot / "manifest.json", snapshot / "pairwise/model_plan.json", plan_path):
        _write(path, {**json.loads(path.read_bytes()), "release_version": "1.5"})
    fit = inputs / "producer/fit"
    pairwise = fit / "pairwise-model"
    shutil.rmtree(pairwise)
    authority = load_packaged_artifact_authority(name_counts_index_root=snapshot / "name_counts_index")
    plan = load_model_plan(plan_path)
    clusterer = write_synthetic_pairwise_bundle(
        tmp_path / "temporary-pairwise", artifact_hashes=authority.hashes, release_version="1.5"
    )
    write_pairwise_production_bundle(
        clusterer,
        pairwise,
        release_version="1.5",
        eps_calibration="calibrated",
        pairwise_training_config={
            "input_artifact_hashes": authority.hashes,
            "source_dataset_names": list(plan.datasets),
            "model_plan_content_sha256": plan.content_sha256,
        },
        pairwise_training_summary={"training_scope": "synthetic"},
    )
    linker = tmp_path / "linker"
    target = _write_synthetic_linker(pairwise, linker, expected_artifact_hashes=authority.hashes)
    shutil.copyfile(target, fit / "linker-target.json")
    complete = inputs / "complete"
    finalize_production_bundle(
        pairwise_bundle_dir=pairwise,
        incremental_linker_artifact_dir=linker,
        target_json=target,
        output_bundle_dir=complete,
    )
    _write(fit / "linker-inputs/inputs_binding.json", {"model_sha256": _hash_directory(pairwise)[2]})
    evidence = fit / "evidence/manifest.json"
    _write(
        evidence,
        {**json.loads(evidence.read_bytes()), "name_counts_index_sha256": authority.name_counts_index.manifest_sha256},
    )
    return inputs


@pytest.fixture
def complete_fit(_complete_fit_template: Path, tmp_path: Path) -> tuple[Path, Path, Path]:
    copy_template(_complete_fit_template, tmp_path)
    return tmp_path / "snapshot", tmp_path / "complete", tmp_path / "producer/fit"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("clean", ""),
        ("pending", "lifecycle mismatch"),
        ("stale_table", "Fit artifact digest mismatch: papers.arrow"),
        ("rewritten_manifest", "Fit artifact digest mismatch: manifest.json"),
        ("rewritten_source", "Fit artifact digest mismatch: request_source.json"),
        ("private_file", "Unexpected files in evaluation_inputs"),
        ("email", "Plaintext email scan found"),
        ("smoke", "SMOKE_MODE_DO_NOT_SHIP"),
        ("dataset_order", "different model plan dataset order"),
    ],
)
def test_publish_complete_fit(complete_fit: tuple[Path, Path, Path], tmp_path: Path, change: str, message: str) -> None:
    snapshot, model, fit = complete_fit
    output = tmp_path / "release"
    if change in {"clean", "dataset_order"}:
        write_release_bundles(snapshot, output, model=model, fit_root=fit, skip_source_bundle=True)
        root = _user_root(output, tmp_path / "synced-final")
        if change == "dataset_order":
            path = root / "pairwise/model_plan.json"
            plan = json.loads(path.read_bytes())
            plan["datasets"] = dict(reversed(list(plan["datasets"].items())))
            _write(path, plan)
            with pytest.raises(ValueError, match=message):
                validate_release_root(root)
        else:
            assert validate_release_root(root)["dataset_manifest_count"] == 1
        return
    if change == "pending":
        calibrated = fit / "pairwise-model"
        manifest = calibrated / "manifest.json"
        _write(manifest, {**json.loads(manifest.read_bytes()), "eps_calibration": "pending"})
        _write(fit / "linker-inputs/inputs_binding.json", {"model_sha256": _hash_directory(calibrated)[2]})
    elif change in {"stale_table", "rewritten_manifest"}:
        path = fit / "requests/datasets/a_lovelace/papers.arrow"
        with pa.ipc.open_file(path) as reader:
            table = reader.read_all()
        table = table.set_column(table.schema.get_field_index("title"), "title", pa.array(["Revised fixture title"]))
        with pa.OSFile(str(path), "wb") as stream, pa.ipc.new_file(stream, table.schema) as writer:
            writer.write_table(table)
        if change == "rewritten_manifest":
            manifest = path.parent / "manifest.json"
            payload = json.loads(manifest.read_bytes())
            payload["files"]["papers"] = {"sha256": sha256_file(path), "byte_count": path.stat().st_size}
            _write(manifest, payload)
            collection = fit / "requests/manifest.json"
            payload = json.loads(collection.read_bytes())
            payload["dataset_manifests"]["a_lovelace"]["sha256"] = sha256_file(manifest)
            _write(collection, payload)
            evidence = fit / "evidence/manifest.json"
            _write(evidence, {**json.loads(evidence.read_bytes()), "snapshot_sha256": sha256_file(collection)})
    elif change == "rewritten_source":
        path = fit / "requests/datasets/a_lovelace/request_source.json"
        _write(path, {**json.loads(path.read_bytes()), "source_bundle_sha256": "0" * 64})
    elif change == "private_file":
        _write(snapshot / "evaluation_inputs/private-judgments.json", {"verdict": "same"})
    elif change == "email":
        _write(fit / "mined/pairs.csv.manifest.json", {"note": "Contact someone@example.org"})
    else:
        model = model.rename(tmp_path / "smoke_model_DO_NOT_SHIP")
        _write(model / "SMOKE_MODE_DO_NOT_SHIP.json", {"smoke_mode": True})
    with pytest.raises(ValueError, match=message):
        write_release_bundles(
            snapshot,
            output,
            model=model,
            fit_root=fit,
            skip_source_bundle=True,
            verify_no_plaintext_emails=change != "email",
        )
    _assert_nothing_published(output)
