from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.metrics import b3_precision_recall_fscore
from s2and.production_bundle import finalize_production_bundle
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES
from s2and.production_model import canonical_artifact_hashes, load_production_model
from s2and.rust_calls import get_constraint_labels_index_arrays_rust
from scripts.eps import apply_reviewed_eps as apply_reviewed_eps_module
from scripts.eps import orcid_b3, plot_b3_eps_sweeps, sweep_eps_on_linking_gold
from scripts.eps.apply_reviewed_eps import apply_reviewed_eps
from scripts.eps.sweep_curves import (
    DISTANCE_POLICY_VERSION,
    SINGLETON_INCLUSIVE_CURVE,
    read_sweep_curve,
    write_json,
)
from tests.helpers import write_arrow_tables_bundle, write_test_arrow_artifact_manifest
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.raw_arrow_helpers import base_arrow_paths
from tests.test_production_model import _write_synthetic_linker

pytestmark = pytest.mark.tooling

_SCORES = "eps_b3.tsv"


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


def _review_args(tmp_path: Path, source: Path, *extra: str, eps: str = "0.65") -> list[str]:
    return [
        f"--source-model={source}",
        f"--output-model={tmp_path / 'output'}",
        f"--eps={eps}",
        *extra,
    ]


def _sweep_args(root: Path, output: Path, *extra: str, model: str = "model") -> list[str]:
    return [
        "--dataset=unit",
        "--block-role-assignments=roles.json",
        f"--arrow-root={root}",
        f"--model-path={model}",
        "--batching-threshold=15000",
        f"--output-dir={output}",
        *extra,
    ]


def _write_scores(path: Path, *, precision: list[float], recall: list[float], f1: list[float]) -> None:
    pd.DataFrame(
        {
            "eps": [0.55, 0.65],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "reference_coverage": 1,
            "reference_signatures": 2,
            "scored_signatures": 2,
        }
    ).to_csv(path, sep="\t", index=False)


def _update_summary(dataset: Path, field: str, filename: str) -> None:
    path = dataset / "summary.json"
    summary = _read_json(path) if path.exists() else {}
    write_json(path, summary | {field: sha256_file(dataset / filename)})


def _update_curve_plan(dataset: Path, plan: dict[str, Any]) -> None:
    write_json(dataset / "plan.json", plan)
    _update_summary(dataset, "plan_sha256", "plan.json")


def test_orcid_b3_matches_standard_metric_and_retains_boundary_splits() -> None:
    reference = {"a": "one", "b": "one", "c": "two", "d": "two"}
    assignments = {"a": "left", "b": "right", "c": "left", "d": "left", "unknown": "left"}
    result = orcid_b3.score_assignments(reference, assignments, 0.65)
    expected = b3_precision_recall_fscore(
        {"one": ["a", "b"], "two": ["c", "d"]}, {"left": ["a", "c", "d"], "right": ["b"]}
    )[3]
    precision = np.mean([row[0] for row in expected.values()])
    recall = np.mean([row[1] for row in expected.values()])
    assert result["precision"] == pytest.approx(precision)
    assert result["recall"] == pytest.approx(recall)
    assert result["f1"] == pytest.approx(2 * precision * recall / (precision + recall))
    assert result["reference_coverage"] == 1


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
        labels = []
        for suppress in (False, True):
            featurizer = sweep_eps_on_linking_gold._build_arrow_featurizer(
                SimpleNamespace(n_jobs=1, suppress_orcid=suppress), dataset, ["q1", "s1"]
            )
            labels.append(
                get_constraint_labels_index_arrays_rust(
                    np.array([0], dtype=np.uint32),
                    np.array([1], dtype=np.uint32),
                    featurizer=featurizer,
                    suppress_orcid=False,
                )[0]
            )
    assert np.isfinite(labels[0])
    assert np.isnan(labels[1])


@pytest.fixture
def curve(tmp_path: Path) -> Path:
    dataset = tmp_path / "curves" / "unit"
    dataset.mkdir(parents=True)
    _update_curve_plan(
        dataset,
        {
            "dataset": "unit",
            "score_mode": "orcid-b3",
            "distance_policy_version": DISTANCE_POLICY_VERSION,
            "eps_values": [0.55, 0.65],
        },
    )
    _write_scores(dataset / _SCORES, precision=[1, 0.8], recall=[0.8, 1], f1=[8 / 9, 8 / 9])
    _write_scores(dataset / SINGLETON_INCLUSIVE_CURVE, precision=[0.9, 0.7], recall=[0.8, 1], f1=[0.85, 0.82])
    _update_summary(dataset, "score_sha256", _SCORES)
    _update_summary(dataset, "singleton_inclusive_score_sha256", SINGLETON_INCLUSIVE_CURVE)
    return dataset


def test_completed_curve_rejects_stale_scores(curve: Path) -> None:
    path = curve / _SCORES
    pd.read_csv(path, sep="\t").iloc[:1].to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="^The EPS scores change after completion: unit$"):
        read_sweep_curve(curve.parent, "unit")
    _update_summary(curve, "score_sha256", _SCORES)
    with pytest.raises(ValueError, match="^Incomplete EPS curve: unit$"):
        plot_b3_eps_sweeps.plot(curve.parent, ["unit"], curve.parent / "plot.png")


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


def test_completed_output_cannot_be_rebound_by_dry_run(curve: Path) -> None:
    plan = curve / "plan.json"
    before = plan.read_bytes()
    args = sweep_eps_on_linking_gold.parse_args(_sweep_args(Path("absent"), curve, "--dry-run", model="absent"))
    with pytest.raises(
        FileExistsError, match="^Use a fresh sweep output; reuse --distance-cache-dir for unchanged distances$"
    ):
        sweep_eps_on_linking_gold.run(args)
    assert plan.read_bytes() == before


def test_manual_curve_reader_rejects_hash_valid_old_distance_policy(curve: Path) -> None:
    plan = _read_json(curve / "plan.json")
    _update_curve_plan(curve, plan | {"distance_policy_version": DISTANCE_POLICY_VERSION - 1})
    with pytest.raises(ValueError, match="^The EPS sweep for 'unit' uses another distance policy$"):
        read_sweep_curve(curve.parent, "unit")


def test_internal_review_stamps_gate_cutoffs_and_keeps_the_ranker(
    tmp_path: Path, complete_model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "output"
    # Reviewed cutoffs replace provisional ones, so the stamped bundle must drop the do-not-ship marker.
    (complete_model / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").write_text("{}", encoding="utf-8")
    apply_reviewed_eps_module.main(
        _review_args(tmp_path, complete_model, "--gate-cutoffs", "0.702", "0.792", eps="0.38")
    )
    assert not (output / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").exists()
    (complete_model / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json").unlink()
    assert _changed_files(complete_model, output) == {
        "clusterer.json",
        "incremental_linker/metadata.json",
        "manifest.json",
    }
    gate = _read_json(output / "incremental_linker/metadata.json")["gate_config"]
    assert gate["training_summary"] == {"t_full": 0.702, "t_init": 0.792}
    assert load_production_model(output).cluster_model.eps == 0.38
    summary = json.loads(capsys.readouterr().out)
    assert summary["gate_cutoffs"] == [0.702, 0.792]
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


def test_review_rejects_corrupted_staged_booster(
    tmp_path: Path, complete_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_copy = shutil.copytree
    booster = COMPLETE_MANIFEST_FILES["incremental_linker_booster"]

    def corrupt_copy(source: Path, staging: Path, *args: Any, **kwargs: Any) -> Path:
        result = original_copy(source, staging, *args, **kwargs)
        if source == complete_model:
            (staging / booster).write_bytes(b"changed")
        return result

    monkeypatch.setattr(apply_reviewed_eps_module.shutil, "copytree", corrupt_copy)
    with pytest.raises(ValueError, match="checksum mismatch"):
        apply_reviewed_eps(complete_model, tmp_path / "output", 0.65)
    assert not (tmp_path / "output").exists()
