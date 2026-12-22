from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from s2and._atomic_io import replace_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.metrics import author_b3_metrics, b3_precision_recall_fscore
from s2and.production_bundle import finalize_production_bundle
from s2and.production_model import canonical_artifact_hashes, load_production_model
from s2and.rust_calls import get_constraint_labels_index_arrays_rust
from scripts.common.block_roles import ROLE_SHA256_FIELD, assignment_digest
from scripts.eps import apply_reviewed_eps as apply_reviewed_eps_module
from scripts.eps import sweep_eps_on_linking_gold
from scripts.eps.apply_reviewed_eps import apply_reviewed_eps
from scripts.eps.clustering_metrics import block_score
from tests.helpers import write_arrow_tables_bundle, write_test_arrow_artifact_manifest
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.raw_arrow_helpers import base_arrow_paths
from tests.test_production_model import _write_synthetic_linker

pytestmark = pytest.mark.tooling


def _complete_model(tmp_path: Path, *, name_counts_index_root: Path | None = None) -> Path:
    from s2and.production_training_contract import load_packaged_artifact_authority

    hashes = (
        canonical_artifact_hashes()
        if name_counts_index_root is None
        else load_packaged_artifact_authority(name_counts_index_root=name_counts_index_root).hashes
    )
    pairwise = tmp_path / "pairwise"
    write_synthetic_pairwise_bundle(pairwise, artifact_hashes=hashes, release_version="9.9")
    linker = tmp_path / "linker"
    target = _write_synthetic_linker(pairwise, linker)
    return finalize_production_bundle(
        pairwise_bundle_dir=pairwise,
        output_bundle_dir=tmp_path / "source",
        incremental_linker_artifact_dir=linker,
        target_json=target,
    ).bundle_dir


@pytest.fixture(scope="module")
def complete_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _complete_model(tmp_path_factory.mktemp("eps-model"))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def synthetic_final_decision(model: Path, roles: Path) -> Path:
    """Provide a private approval fixture for testing bundle projection in isolation."""
    path = model.parent / "synthetic-final-decision.json"
    replace_json(
        path,
        {
            "status": "CLEAR",
            "role": "final_test",
            "linker_supported": True,
            "reviewed_profiles": 0,
            "delta_u_pts": 0.0,
            "model_manifest_sha256": sha256_file(model / "manifest.json"),
            ROLE_SHA256_FIELD: assignment_digest(roles),
        },
    )
    return path


def stamp_test_model(source: Path, output: Path, eps: float, cutoffs: tuple[float, float]) -> None:
    """Simulate two independent review receipts for the downstream packaging fixtures."""
    directory = output.with_name(output.name + "-review")
    directory.mkdir(parents=True)
    gated = directory / source.name
    result = directory / "cutoffs.json"
    replace_json(
        result,
        {
            "study": "cutoff",
            "role": "gate_thresh",
            "eps": eps,
            "status": "ready",
            "model_manifest_sha256": sha256_file(source / "manifest.json"),
            "cutoffs": {"full": cutoffs[0], "initial_only": cutoffs[1]},
        },
    )
    apply_reviewed_eps(source, gated, cutoff_study=result)
    assert (gated / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").exists()
    selection = {"role": "eps_cal", "screen": False, "selected_eps": eps}
    reselected = directory / "selection.json"
    # An EPS selected for any other model cannot finish this one.
    replace_json(reselected, {**selection, "model_manifest_sha256": "0" * 64})
    with pytest.raises(ValueError):
        apply_reviewed_eps(gated, output, calibration=reselected)
    replace_json(reselected, {**selection, "model_manifest_sha256": sha256_file(gated / "manifest.json")})
    apply_reviewed_eps_module.main(
        ["--source-model", str(gated), "--output-model", str(output), "--calibration", str(reselected)]
    )


def test_orcid_b3_matches_standard_metric_and_retains_boundary_splits() -> None:
    reference = {"a": "one", "b": "one", "c": "two", "d": "two"}
    assignments = {"a": "left", "b": "right", "c": "left", "d": "left", "unknown": "left"}
    result = author_b3_metrics(block_score(reference, assignments, {}))
    expected = b3_precision_recall_fscore(
        {"one": ["a", "b"], "two": ["c", "d"]}, {"left": ["a", "c", "d"], "right": ["b"]}
    )[3]
    precision = np.mean([row[0] for row in expected.values()])
    recall = np.mean([row[1] for row in expected.values()])
    assert result["b3_precision"] == pytest.approx(precision)
    assert result["b3_recall"] == pytest.approx(recall)
    assert result["b3_f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert result["mentions"] == len(reference)


def _raw_signatures(root: Path) -> tuple[dict[str, str], pa.Table]:
    paths = base_arrow_paths(root)
    with pa.OSFile(paths["signatures"], "rb") as source:
        return paths, pa.ipc.open_file(source).read_all()


def _write_raw_signatures(root: Path, paths: dict[str, str], table: pa.Table) -> None:
    changed = write_arrow_tables_bundle(root, {"signatures": table})
    write_test_arrow_artifact_manifest(root, paths | changed)


def test_native_eps_featurizer_hides_orcid_ids(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    raw, table = _raw_signatures(root)
    rows = table.to_pylist()
    for row in rows[:2]:
        row["author_orcid"] = "0000-0002-1694-233X"
    _write_raw_signatures(root, raw, pa.Table.from_pylist(rows, schema=table.schema))
    with ArrowDataset.open(root) as dataset:
        featurizer = sweep_eps_on_linking_gold._build_arrow_featurizer(SimpleNamespace(n_jobs=1), dataset, ["q1", "s1"])
        # Even a consumer requesting ORCID constraints cannot recover the deposited identity.
        label = get_constraint_labels_index_arrays_rust(
            np.array([0], dtype=np.uint32),
            np.array([1], dtype=np.uint32),
            featurizer=featurizer,
            suppress_orcid=False,
        )[0]
    assert np.isnan(label)


def _changed_files(source: Path, output: Path) -> set[str]:
    before = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    after = {path.relative_to(output).as_posix(): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    assert before.keys() == after.keys()
    return {path for path in before if before[path] != after[path]}


def test_owner_review_can_set_the_close_pair_bonus_and_release_version(tmp_path: Path, complete_model: Path) -> None:
    output = tmp_path / "output"
    report = apply_reviewed_eps(
        complete_model,
        output,
        0.41,
        close_pair=(8.0, 0.05),
        release_version="9.9.1",
    )
    assert _changed_files(complete_model, output) == {"clusterer.json", "manifest.json"}
    model = load_production_model(output)
    assert (model.cluster_model.eps, model.cluster_model.close_pair_bonus, model.cluster_model.close_pair_distance) == (
        0.41,
        8.0,
        0.05,
    )
    assert model.production_model_release_version == "9.9.1" == report["release_version"]
    assert load_production_model(complete_model).cluster_model.close_pair_bonus == 0.0


def test_internal_review_stamps_gate_cutoffs_and_keeps_the_ranker(
    tmp_path: Path, complete_model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "output"
    (complete_model / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        apply_reviewed_eps(complete_model, output, 0.38)
    stamp_test_model(complete_model, output, 0.38, (0.702, 0.792))
    assert not (output / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").exists()
    (complete_model / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").unlink()
    assert _changed_files(complete_model, output) == {
        "clusterer.json",
        "incremental_linker/metadata.json",
        "manifest.json",
    }
    gate = _read_json(output / "incremental_linker/metadata.json")["gate_config"]
    assert gate["training_summary"] == {"t_full": 0.702, "t_init": 0.792}
    reviewed = load_production_model(output)
    assert reviewed.cluster_model.eps == 0.38
    assert sweep_eps_on_linking_gold._distance_model_digest(
        complete_model, load_production_model(complete_model)
    ) == sweep_eps_on_linking_gold._distance_model_digest(output, reviewed)
    summary = json.loads(capsys.readouterr().out)
    assert summary["cleared_provisional_cutoffs_marker"] is True


@pytest.mark.parametrize("eps", [-0.01, 1.01, float("nan")])
def test_review_rejects_eps_outside_unit_interval(tmp_path: Path, complete_model: Path, eps: float) -> None:
    with pytest.raises(ValueError, match="EPS must be finite and within"):
        apply_reviewed_eps(complete_model, tmp_path / "output", eps)
    assert not (tmp_path / "output").exists()


def test_review_requires_calibrated_complete_source(tmp_path: Path) -> None:
    source = tmp_path / "pending"
    write_synthetic_pairwise_bundle(
        source, artifact_hashes=canonical_artifact_hashes(), release_version="9.9", eps_calibration="pending"
    )
    with pytest.raises(ValueError, match="complete.*calibrated"):
        apply_reviewed_eps(source, tmp_path / "output", 0.65)
    assert not (tmp_path / "output").exists()


def test_review_rejects_a_source_edited_after_training(tmp_path: Path, complete_model: Path) -> None:
    source = tmp_path / "source"
    shutil.copytree(complete_model, source)
    config = _read_json(source / "clusterer.json")
    config["cluster_model"]["linkage"] = "single"
    (source / "clusterer.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        apply_reviewed_eps(source, tmp_path / "output", 0.65)
    assert not (tmp_path / "output").exists()
