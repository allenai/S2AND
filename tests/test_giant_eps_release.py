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
from s2and.production_model import canonical_artifact_hashes, load_production_model
from s2and.rust_calls import get_constraint_labels_index_arrays_rust
from scripts.common.block_roles import load_block_roles
from scripts.common.initial_query_sources import MAP_SHA256_FIELD, InitialQuerySources, derived_query_id
from scripts.eps import apply_reviewed_eps as apply_reviewed_eps_module
from scripts.eps import orcid_b3, plot_b3_eps_sweeps, sweep_eps_on_linking_gold
from scripts.eps.apply_reviewed_eps import apply_reviewed_eps
from scripts.eps.sweep_curves import (
    CLUSTERING_SOURCE,
    DISTANCE_POLICY_VERSION,
    RELEASE_ROUTE,
    SINGLETON_INCLUSIVE_CURVE,
    arrow_dataset_dir,
    read_sweep_curve,
    write_json,
)
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from tests.fixture_templates import copy_template
from tests.helpers import write_arrow_tables_bundle, write_test_arrow_artifact_manifest
from tests.promoted_linking_helpers import write_synthetic_pairwise_bundle
from tests.raw_arrow_helpers import base_arrow_paths, write_ipc
from tests.test_production_model import _write_synthetic_linker

pytestmark = pytest.mark.tooling

_SOURCE_MAP = Path("incremental_patent_tasks/initial_query_source_map.jsonl")
_SCORES = "eps_b3.tsv"

_REVIEW_SWEEP_ARGS = ("--sweep-root", "curves", "--datasets", "unit")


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


@pytest.fixture
def source_manifest(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    write_json(source / "manifest.json", {})
    return source


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _review_args(tmp_path: Path, source: Path, *extra: str, eps: str = "0.65") -> list[str]:
    return [
        f"--source-model={source}",
        f"--output-model={tmp_path / 'output'}",
        f"--output-report={tmp_path / 'review.json'}",
        f"--eps={eps}",
        "--review-note=Fixture review",
        *extra,
    ]


def _sweep_args(root: Path, output: Path, *extra: str, model: str = "model") -> list[str]:
    return [
        "--dataset=unit",
        f"--arrow-root={root}",
        f"--model-path={model}",
        "--batching-threshold=15000",
        f"--output-dir={output}",
        *extra,
    ]


def _apply(
    tmp_path: Path, source: Path, *, datasets: tuple[str, ...] = ("unit",), eps: float = 0.65, **options: Any
) -> dict[str, Any]:
    return apply_reviewed_eps(
        source,
        tmp_path / "output",
        tmp_path / "curves",
        datasets,
        eps,
        "Fixture review",
        tmp_path / "review.json",
        expected_batching_threshold=15000,
        **options,
    )


def _assert_no_review(tmp_path: Path) -> None:
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "review.json").exists()


def _source_snapshot(root: Path, *, source: str = "q1", with_clone: bool = False) -> Path:
    dataset = root / "datasets" / "unit"
    ids, papers = [source, "other"], ["source-paper", "other-paper"]
    if with_clone:
        ids.append(derived_query_id("visibleq:", source, "source-paper"))
        papers.append(derived_query_id("visiblep:", source, "source-paper"))
    write_ipc(dataset / "signatures.arrow", pa.table({"signature_id": ids, "paper_id": papers}))
    write_json(dataset / "manifest.json", {"paths": {"signatures": "signatures.arrow"}})
    path = root / _SOURCE_MAP
    if with_clone:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"dataset": "unit", "source_query_signature_id": source, "initial_query_signature_id": ids[-1]})
            + "\n",
            encoding="utf-8",
        )
    return path


def _write_sweep_assignments(
    root: Path, calibration_datasets: tuple[str, ...] = ("unit",), *, test_signature: str = "q1"
) -> None:
    assignments = root / "splits" / "assignments.csv"
    assignments.parent.mkdir(parents=True, exist_ok=True)
    extra_datasets = (*calibration_datasets, "held_out")
    rows = [
        (dataset, "fit" if index == 0 else "check", f"{dataset}_eval")
        for index, dataset in enumerate(calibration_datasets)
    ]
    rows.extend([("s2and", "fit", "s2and_eval"), ("held_out", "test", "held_out_eval"), ("unit", "test", "unit_eval")])
    frame = pd.DataFrame(rows, columns=pd.Index(["dataset", "split", "source_key"]))
    frame["query_group_id"] = frame["dataset"] + ":" + frame["split"]
    frame["base_group_id"] = frame["query_group_id"]
    frame.to_csv(assignments, index=False)
    candidates = frame.drop(columns=["source_key", "split"]).assign(
        query_signature_id="calibration",
        candidate_component_key="candidate",
        retrieval_rank=1,
        label=1,
    )
    candidates.loc[frame["split"].eq("test"), "query_signature_id"] = test_signature
    for dataset, dataset_rows in candidates.groupby("dataset"):
        dataset_rows.to_parquet(root / f"{dataset}.parquet", index=False)
    candidates.iloc[:1].assign(query_group_id="unassigned").to_parquet(root / "calibration.parquet", index=False)
    write_json(
        root / "bundle.json",
        {
            "bundle_name": "snapshot",
            "assets": {},
            "expected_metrics": {},
            "models": {
                "classic": {
                    "classic_gate_source_path": "calibration.parquet",
                    "s2and_eval_path": "s2and.parquet",
                    "hwang_eval_path": "hwang.parquet",
                    "extra_eval_paths": {dataset: f"{dataset}.parquet" for dataset in extra_datasets},
                    "promoted_stratified_gate": {"calibration_splits": ["fit", "check"]},
                    "stratified_eval_test_split": {"assignments_path": "splits/assignments.csv", "test_split": "test"},
                }
            },
        },
    )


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


@pytest.fixture(scope="module")
def curve_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("eps-curve")
    dataset, snapshot = root / "unit", root / "snapshot"
    dataset.mkdir()
    reference = dataset / "orcid_reference.parquet"
    pd.DataFrame({"signature_id": ["r1", "r2"], "orcid": "o", "repeated": True}).to_parquet(reference, index=False)
    _source_snapshot(snapshot)
    _write_sweep_assignments(snapshot)
    _update_curve_plan(
        dataset,
        {
            "dataset": "unit",
            "model_manifest_sha256": "a" * 64,
            "score_mode": "orcid-b3",
            "limited_run": False,
            "clustering_source": CLUSTERING_SOURCE,
            "route": RELEASE_ROUTE,
            "distance_policy_version": DISTANCE_POLICY_VERSION,
            "batching_threshold": 15000,
            "eps_values": [0.55, 0.65],
            "use_orcid_subblocking": False,
            "suppress_orcid_constraints": True,
            "arrow_root": str(snapshot),
            MAP_SHA256_FIELD: None,
            "reference": {
                "reference_policy": orcid_b3.REFERENCE_POLICY,
                "sha256": sha256_file(reference),
                MAP_SHA256_FIELD: None,
            },
        },
    )
    _write_scores(dataset / _SCORES, precision=[1, 0.8], recall=[0.8, 1], f1=[8 / 9, 8 / 9])
    _write_scores(dataset / SINGLETON_INCLUSIVE_CURVE, precision=[0.9, 0.7], recall=[0.8, 1], f1=[0.85, 0.82])
    _update_summary(dataset, "score_sha256", _SCORES)
    _update_summary(dataset, "singleton_inclusive_score_sha256", SINGLETON_INCLUSIVE_CURVE)
    return root


@pytest.fixture
def curve(tmp_path: Path, curve_template: Path) -> Path:
    root = tmp_path / "curves"
    copy_template(curve_template, root)
    dataset = root / "unit"
    # Copying rebases the plan's snapshot path. Bind the resulting bytes.
    _update_summary(dataset, "plan_sha256", "plan.json")
    return dataset


def _bind_model(curve: Path, source: Path) -> None:
    plan = _read_json(curve / "plan.json")
    _update_curve_plan(curve, plan | {"model_manifest_sha256": sha256_file(source / "manifest.json")})


def _bind_source_map(curve: Path, signature: str = "q1") -> Path:
    snapshot = curve.parent / "snapshot"
    path = _source_snapshot(snapshot, source=signature, with_clone=True)
    _write_sweep_assignments(snapshot, test_signature=derived_query_id("visibleq:", signature, "source-paper"))
    plan = _read_json(curve / "plan.json")
    plan[MAP_SHA256_FIELD] = plan["reference"][MAP_SHA256_FIELD] = sha256_file(path)
    _update_curve_plan(curve, plan)
    return path


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (("0.01",), None),
        (("0.005",), 0.005),
        (("0.01", "--allow-wide-tolerance"), 0.01),
    ],
    ids=["wide-without-override", "at-limit", "wide-with-override"],
)
def test_reviewed_eps_cli_tolerance_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: tuple[str, ...],
    expected: float | None,
) -> None:
    received = []

    def apply(*args: object, precision_f1_tolerance: float, **kwargs: object) -> dict[str, Any]:
        received.append(precision_f1_tolerance)
        return {}

    monkeypatch.setattr(apply_reviewed_eps_module, "apply_reviewed_eps", apply)
    args = _review_args(tmp_path, tmp_path / "source", "--precision-f1-tolerance", *options, eps="0.38")
    if expected is None:
        with pytest.raises(SystemExit) as exc:
            apply_reviewed_eps_module.main(args)
        assert exc.value.code == 2
        assert "--precision-f1-tolerance above 0.005 requires --allow-wide-tolerance" in capsys.readouterr().err
        assert not received
    else:
        apply_reviewed_eps_module.main(args)
        assert received == [expected]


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


def test_orcid_reference_normalizes_ids_and_excludes_copies(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    raw, table = _raw_signatures(root)
    rows = table.to_pylist()
    clone = derived_query_id("visibleq:", "q1", "p_q")
    clone_paper = derived_query_id("visiblep:", "q1", "p_q")
    valid = "0000-0002-1694-233X"
    rows[0]["author_orcid"] = "https://orcid.org/" + valid
    rows[1]["author_orcid"] = "000000021694233X"
    rows[2]["author_orcid"] = "https://orcid.org/0000-0002-1825-0097"
    rows.append({**rows[2], "signature_id": "bad_copy"})
    rows.append({**rows[0], "signature_id": clone, "paper_id": clone_paper})
    rows.append({**rows[0], "signature_id": "lonely", "author_orcid": "0000-0001-5000-0007"})
    _write_raw_signatures(root, raw, pa.Table.from_pylist(rows, schema=table.schema))
    map_path = tmp_path / "incremental_patent_tasks" / "initial_query_source_map.jsonl"
    map_path.parent.mkdir()
    map_path.write_text(
        json.dumps({"dataset": "unit", "source_query_signature_id": "q1", "initial_query_signature_id": clone}) + "\n",
        encoding="utf-8",
    )
    other = "0000-0001-5000-0007"
    with ArrowDataset.open(root) as dataset:
        reference = orcid_b3.read_reference(
            dataset, tmp_path, "unit", test_identities=frozenset(), error_records=frozenset()
        )
        assert reference.repeated == {"q1": valid, "s1": valid}
        assert reference.with_singletons == {"q1": valid, "s1": valid, "lonely": other}
        assert reference.excluded_copies == {clone}
        assert reference.stats[MAP_SHA256_FIELD] == sha256_file(map_path)
        assert reference.stats["excluded_mixed_orcid_rows"] == 2
        assert reference.stats["reference_policy"] == orcid_b3.REFERENCE_POLICY
        # A final-test record removes its complete ORCID group, not only its own row.
        separated = orcid_b3.read_reference(
            dataset, tmp_path, "unit", test_identities=frozenset({"lonely"}), error_records=frozenset()
        )
        assert separated.with_singletons == {"q1": valid, "s1": valid}
        assert separated.stats["excluded_final_test_orcid_groups"] == 1
        assert separated.stats["excluded_final_test_group_signatures"] == 1
        with pytest.raises(ValueError, match="^No repeated ORCID references for dataset=unit$"):
            orcid_b3.read_reference(
                dataset, tmp_path, "unit", test_identities=frozenset({"q1"}), error_records=frozenset()
            )
        # A reviewed wrong ORCID removes only that record.
        corrected = orcid_b3.read_reference(
            dataset, tmp_path, "unit", test_identities=frozenset(), error_records=frozenset({"lonely"})
        )
        assert corrected.with_singletons == {"q1": valid, "s1": valid}
        assert corrected.stats["excluded_reviewed_error_records"] == 1
        map_path.write_text(
            json.dumps({"dataset": "unit", "source_query_signature_id": "s1", "initial_query_signature_id": clone})
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="^Derived query IDs differ from the source-map origin: unit/"):
            orcid_b3.read_reference(dataset, tmp_path, "unit", test_identities=frozenset(), error_records=frozenset())


def test_final_test_identities_use_label_dataset_when_assignment_is_stale(tmp_path: Path) -> None:
    _source_snapshot(tmp_path, source="origin", with_clone=True)
    _write_sweep_assignments(tmp_path, test_signature=derived_query_id("visibleq:", "origin", "source-paper"))
    assignments_path = tmp_path / "splits" / "assignments.csv"
    assignments = pd.read_csv(assignments_path)
    assignments.loc[assignments["query_group_id"].eq("unit:test"), "dataset"] = "stale_dataset"
    assignments.to_csv(assignments_path, index=False)

    assert orcid_b3.final_test_query_identities(tmp_path, "unit") == frozenset({"origin"})


def test_final_test_identities_use_promoted_gate_test_split(tmp_path: Path) -> None:
    _source_snapshot(tmp_path)
    _write_sweep_assignments(tmp_path)
    bundle_path = tmp_path / "bundle.json"
    bundle = _read_json(bundle_path)
    bundle["models"]["classic"]["promoted_stratified_gate"]["test_split"] = "final"
    write_json(bundle_path, bundle)
    assignments_path = tmp_path / "splits" / "assignments.csv"
    assignments = pd.read_csv(assignments_path)
    final = assignments.loc[assignments["query_group_id"].eq("unit:test")].assign(
        split="final", query_group_id="unit:final", base_group_id="unit:final"
    )
    pd.concat([assignments, final]).to_csv(assignments_path, index=False)
    labels_path = tmp_path / "unit.parquet"
    rows = pd.read_parquet(labels_path)
    final_rows = rows.loc[rows["query_group_id"].eq("unit:test")].assign(
        query_group_id="unit:final", base_group_id="unit:final", query_signature_id="held-record"
    )
    pd.concat([rows, final_rows]).to_parquet(labels_path, index=False)

    assert orcid_b3.final_test_query_identities(tmp_path, "unit") == frozenset({"held-record"})


def test_final_test_identities_reject_groups_only_in_calibration_source(tmp_path: Path) -> None:
    _source_snapshot(tmp_path)
    _write_sweep_assignments(tmp_path)
    assignments_path = tmp_path / "splits" / "assignments.csv"
    assignments = pd.read_csv(assignments_path)
    assignments.loc[assignments["query_group_id"].eq("unit:test"), "source_key"] = "s2and_eval"
    assignments.to_csv(assignments_path, index=False)
    rows = pd.read_parquet(tmp_path / "unit.parquet")
    rows.loc[rows["query_group_id"].eq("unit:test")].to_parquet(tmp_path / "calibration.parquet", index=False)

    with pytest.raises(ValueError, match="did not all match source rows.*unit:test"):
        orcid_b3.final_test_query_identities(tmp_path, "unit")


def test_final_test_identities_resolve_copies_and_reject_unmapped_copies() -> None:
    rows = pd.DataFrame(
        {
            "dataset": ["unit", "unit", "unit", "other"],
            "query_group_id": ["g1", "g1", "g2", "g3"],
            "query_signature_id": ["s1", "s1", "visibleq:c", "s9"],
        }
    )
    assert orcid_b3.resolve_test_query_identities(rows, {"visibleq:c": "s2"}, "unit") == {"s1", "s2"}
    with pytest.raises(ValueError, match=r"^Final-test query copies have no source record: unit \['visibleq:c'\]$"):
        orcid_b3.resolve_test_query_identities(rows, {}, "unit")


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


@pytest.mark.parametrize(
    ("filename", "bind_truncated_scores", "error"),
    [
        ("plan.json", False, "The completed sweep does not match its plan: unit"),
        (_SCORES, False, "The EPS scores change after completion: unit"),
        (_SCORES, True, "Incomplete EPS curve: unit"),
    ],
    ids=["stale-plan", "stale-scores", "hash-valid-incomplete-scores"],
)
def test_completed_curve_rejects_stale_or_incomplete_files(
    curve: Path, filename: str, bind_truncated_scores: bool, error: str
) -> None:
    path = curve / filename
    if filename == _SCORES:
        pd.read_csv(path, sep="\t").iloc[:1].to_csv(path, sep="\t", index=False)
    else:
        path.write_bytes(path.read_bytes() + b"\n")

    if bind_truncated_scores:
        _update_summary(curve, "score_sha256", _SCORES)
        with pytest.raises(ValueError, match=f"^{error}$"):
            plot_b3_eps_sweeps.plot(curve.parent, ["unit"], curve.parent / "plot.png")
    else:
        with pytest.raises(ValueError, match=f"^{error}$"):
            read_sweep_curve(curve.parent, "unit")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("limited_run", True, "A bounded smoke curve cannot select release EPS: unit"),
        ("score_mode", "safe-action-proxy", "The EPS sweep for 'unit' must use ORCID B3"),
        ("clustering_source", None, "The EPS sweep did not cluster with production block clustering; rerun it: unit"),
        (
            "route",
            "bulk",
            "The EPS sweep skipped the production attachment passes; rerun with --route production: unit",
        ),
        ("distance_policy_version", 11, "The EPS sweep for 'unit' uses another distance policy"),
        ("batching_threshold", 5000, "The EPS sweep used batching_threshold=5000, expected 15000; rerun it: unit"),
        ("batching_threshold", None, "The EPS sweep used batching_threshold=None, expected 15000; rerun it: unit"),
        ("reference_policy", "old", "The EPS reference does not exclude final-test identities: unit"),
    ],
    ids=[
        "bounded",
        "proxy",
        "missing-clustering-source",
        "bulk-route",
        "old-distance-policy",
        "different-batching-threshold",
        "missing-batching-threshold",
        "old-reference-policy",
    ],
)
def test_review_rejects_ineligible_sweep_plans(
    tmp_path: Path, source_manifest: Path, curve: Path, field: str, value: Any, error: str
) -> None:
    _bind_model(curve, source_manifest)
    plan = _read_json(curve / "plan.json")
    if field == "reference_policy":
        plan["reference"][field] = value
    elif value is None:
        del plan[field]
    else:
        plan[field] = value
    _update_curve_plan(curve, plan)

    with pytest.raises(ValueError, match=f"^{error}$"):
        _apply(tmp_path, source_manifest)
    _assert_no_review(tmp_path)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("duplicate-datasets", "EPS review datasets must be unique"),
        ("final-test-overlap", r"The EPS reference contains final-test records: unit \['r2'\]"),
        ("stale-diagnostic", "The singleton-inclusive EPS scores change after completion: unit"),
        ("changed-source-map", "Initial-query source-map SHA-256 differs from the expected digest"),
    ],
    ids=["duplicate-datasets", "final-test-overlap", "stale-diagnostic", "changed-source-map"],
)
def test_review_requires_frozen_test_separated_curves(
    tmp_path: Path, source_manifest: Path, curve: Path, case: str, error: str
) -> None:
    _bind_model(curve, source_manifest)
    datasets = ("unit",)
    if case == "duplicate-datasets":
        datasets = ("unit", "Unit")
    elif case == "final-test-overlap":
        _bind_source_map(curve, "r2")
    elif case == "stale-diagnostic":
        diagnostic = curve / SINGLETON_INCLUSIVE_CURVE
        diagnostic.write_bytes(diagnostic.read_bytes() + b"\n")
    else:
        path = _bind_source_map(curve)
        path.write_bytes(b" " + path.read_bytes())

    with pytest.raises(ValueError, match=f"^{error}$"):
        _apply(tmp_path, source_manifest, datasets=datasets)
    _assert_no_review(tmp_path)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (_REVIEW_SWEEP_ARGS, "A sweep review needs a positive --expected-batching-threshold"),
        (
            (*_REVIEW_SWEEP_ARGS, "--expected-batching-threshold", "0"),
            "A sweep review needs a positive --expected-batching-threshold",
        ),
        (
            (*_REVIEW_SWEEP_ARGS, "--expected-batching-threshold", "-1"),
            "A sweep review needs a positive --expected-batching-threshold",
        ),
        (("--expected-batching-threshold", "15000"), "--expected-batching-threshold requires --sweep-root"),
    ],
    ids=["missing", "zero", "negative", "internal-review"],
)
def test_review_cli_rejects_invalid_batching_threshold(
    tmp_path: Path, source_manifest: Path, options: tuple[str, ...], error: str
) -> None:
    with pytest.raises(ValueError, match=f"^{error}$"):
        apply_reviewed_eps_module.main(_review_args(tmp_path, source_manifest, *options))
    _assert_no_review(tmp_path)


@pytest.mark.parametrize("with_source_map", [False, True], ids=["missing-map", "wrong-digest"])
def test_eps_sweep_rejects_an_unmatched_expected_source_map(tmp_path: Path, with_source_map: bool) -> None:
    _source_snapshot(tmp_path, with_clone=with_source_map)
    output = tmp_path / "output"
    args = sweep_eps_on_linking_gold.parse_args(
        _sweep_args(tmp_path, output, "--expected-initial-query-map-sha256", "0" * 64)
    )
    with pytest.raises(ValueError, match="^Initial-query source-map SHA-256 differs from the expected digest$"):
        sweep_eps_on_linking_gold.run(args)
    assert not output.exists()


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing-calibration-dataset", r"calibration assignments outside s2and_eval: expected \['other', 'unit'\]"),
        ("assignment-dataset-mismatch", r"Calibration assignment dataset does not match its eval source: .*'other'"),
        ("copied-curve", "The EPS sweep for 'other' records dataset='unit'"),
        ("different-snapshot", "Release EPS sweep plans must use one snapshot: other uses "),
    ],
    ids=["missing-calibration-dataset", "assignment-dataset-mismatch", "copied-curve", "different-snapshot"],
)
def test_release_review_rejects_inconsistent_snapshot(
    tmp_path: Path, complete_model: Path, curve: Path, case: str, error: str
) -> None:
    _bind_model(curve, complete_model)
    root = curve.parent
    snapshot = root / "snapshot"
    _write_sweep_assignments(snapshot, ("unit", "other"))
    datasets = ("unit",)
    if case == "assignment-dataset-mismatch":
        path = snapshot / "splits" / "assignments.csv"
        assignments = pd.read_csv(path)
        assignments.loc[assignments["source_key"].eq("other_eval"), "dataset"] = "unit"
        assignments.to_csv(path, index=False)
    elif case in {"copied-curve", "different-snapshot"}:
        datasets = ("unit", "other")
        other = root / "other"
        shutil.copytree(curve, other)
        shutil.copytree(snapshot / "datasets" / "unit", snapshot / "datasets" / "other")
        if case == "different-snapshot":
            other_snapshot = tmp_path / "other_snapshot"
            shutil.copytree(snapshot, other_snapshot)
            _update_curve_plan(
                other, _read_json(other / "plan.json") | {"dataset": "other", "arrow_root": str(other_snapshot)}
            )

    with pytest.raises(ValueError, match=error):
        _apply(tmp_path, complete_model, datasets=datasets)
    _assert_no_review(tmp_path)


def test_release_review_reports_and_ignores_an_extra_sweep_folder(
    tmp_path: Path, complete_model: Path, curve: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _bind_model(curve, complete_model)
    shutil.copytree(curve, curve.parent / "unit_archived")

    report = _apply(tmp_path, complete_model)

    assert report["sweep_plans"].keys() == {"unit"}
    assert "unit_archived" in capsys.readouterr().err


def test_plot_rejects_a_completed_curve_copied_under_another_name(curve: Path) -> None:
    shutil.copytree(curve, curve.parent / "other")

    with pytest.raises(ValueError, match="^The EPS sweep for 'other' records dataset='unit'$"):
        plot_b3_eps_sweeps.plot(curve.parent, ["other"], curve.parent / "plot.png")


def _changed_files(source: Path, output: Path) -> set[str]:
    before = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    after = {path.relative_to(output).as_posix(): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    assert before.keys() == after.keys()
    return {path for path in before if before[path] != after[path]}


def test_eps_only_update_accepts_an_explicit_dataset_list_and_preserves_artifacts(
    tmp_path: Path, complete_model: Path, curve: Path
) -> None:
    _bind_model(curve, complete_model)
    _bind_source_map(curve)
    output = tmp_path / "output"
    report = _apply(tmp_path, complete_model)
    assert report["sweep_plans"]["unit"]["reference"]["reference_policy"] == orcid_b3.REFERENCE_POLICY
    assert _changed_files(complete_model, output) == {"clusterer.json", "manifest.json"}
    assert load_production_model(output).cluster_model.eps == 0.65
    assert load_production_model(complete_model).cluster_model.eps == 0.5


@pytest.mark.parametrize(
    ("bind_roles", "labels", "error"),
    [
        (
            False,
            {"s1": "local", "s2": "local"},
            "unit EPS sweep reference does not match the master block role assignment",
        ),
        (
            True,
            {"s1": "local", "s2": "local", "q1": "shared"},
            "The EPS reference contains an ORCID outside its home role: unit",
        ),
        (True, {}, "Expected a nonempty scored EPS reference: unit"),
        (True, {"s1": "local", "s2": "local"}, None),
    ],
    ids=["unbound-roles", "shared-orcid-unmasked", "empty-reference", "shared-orcid-masked"],
)
def test_eps_release_accepts_shared_orcid_only_when_sweep_masks_it(
    tmp_path: Path,
    complete_model: Path,
    curve: Path,
    bind_roles: bool,
    labels: dict[str, str],
    error: str | None,
) -> None:
    shared, local = "0000-0002-1694-233X", "0000-0001-5000-0007"
    role_path = tmp_path / "assignments.json"
    result = assign_block_roles(
        [
            BlockSpec("unit", 3, frozenset({shared, local}), source_split="development"),
            BlockSpec("sealed", 2, frozenset({shared}), source_split="holdout"),
        ],
        {"eps_cal": 1, "final_test": 1},
        enforce_source_splits=True,
    )
    write_json(role_path, result)
    assert result["verification"]["raw_cross_role_orcid_overlap"] == 1
    assert result["verification"]["cross_role_orcid_overlap"] == 0
    block_roles = load_block_roles(role_path)
    _bind_model(curve, complete_model)
    plan = _read_json(curve / "plan.json")
    root = tmp_path / "raw"
    raw, table = _raw_signatures(root)
    table = table.set_column(
        table.schema.get_field_index("author_orcid"), "author_orcid", pa.array([shared, local, local])
    )
    table = table.append_column("author_block", pa.array(["unit"] * 3))
    _write_raw_signatures(root, raw, table)
    with ArrowDataset.open(root) as arrow:
        reference = orcid_b3.read_reference(
            arrow,
            Path(plan["arrow_root"]),
            "unit",
            test_identities=frozenset(),
            error_records=frozenset(),
            allow_all_identities=True,
            block_roles=block_roles,
        )
    assert reference.with_singletons == {"s1": local, "s2": local}
    assert reference.stats["excluded_non_home_role_records"] == 1

    orcids = {"local": local, "shared": shared}
    path = curve / "orcid_reference.parquet"
    pd.DataFrame(
        {
            "signature_id": list(labels),
            "orcid": [orcids[label] for label in labels.values()],
            "repeated": pd.Series([True] * len(labels), dtype=bool),
        }
    ).to_parquet(path)
    stats = reference.stats | {"sha256": sha256_file(path)}
    if not bind_roles:
        del stats[orcid_b3.BLOCK_ROLE_SHA256_FIELD]
    _update_curve_plan(curve, plan | {"reference": stats})

    if error is not None:
        with pytest.raises(ValueError, match=f"^{error}$"):
            _apply(tmp_path, complete_model, block_role_assignments=role_path)
        _assert_no_review(tmp_path)
    else:
        report = _apply(tmp_path, complete_model, block_role_assignments=role_path)
        assert report["sweep_plans"]["unit"]["reference"][orcid_b3.BLOCK_ROLE_SHA256_FIELD] == block_roles.sha256
        assert load_production_model(tmp_path / "output").cluster_model.eps == 0.65


def test_owner_review_can_set_the_close_pair_bonus_and_release_version(tmp_path: Path, complete_model: Path) -> None:
    output = tmp_path / "output"
    report = apply_reviewed_eps(
        complete_model,
        output,
        None,
        [],
        0.41,
        "Internal review",
        tmp_path / "review.json",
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
    assert report["sweep_plans"] is None
    assert model.production_model_release_version == "9.9.1" == report["release_version"]
    assert load_production_model(complete_model).cluster_model.close_pair_bonus == 0.0


@pytest.mark.parametrize(
    ("sweep", "options", "error"),
    [
        (
            True,
            {"close_pair": (8.0, 0.05)},
            "Snapshot sweeps review EPS only; set the close-pair bonus before the sweep",
        ),
        (False, {"precision_f1_tolerance": 0.001}, "The giant-block F1 tolerance needs a snapshot sweep"),
        (True, {}, "Pass the sweep root and the dataset list together, or neither"),
    ],
    ids=["sweep-changes-bonus", "tolerance-without-sweep", "sweep-without-datasets"],
)
def test_review_rejects_incompatible_options(
    tmp_path: Path, source_manifest: Path, sweep: bool, options: dict[str, Any], error: str
) -> None:
    datasets = ["unit"] if "close_pair" in options else []
    with pytest.raises(ValueError, match=f"^{error}$"):
        apply_reviewed_eps(
            source_manifest,
            tmp_path / "output",
            tmp_path / "curves" if sweep else None,
            datasets,
            0.53,
            "Fixture review",
            tmp_path / "review.json",
            **options,
        )
    _assert_no_review(tmp_path)


@pytest.fixture(scope="module")
def bonus_model(tmp_path_factory: pytest.TempPathFactory, complete_model: Path) -> Path:
    root = tmp_path_factory.mktemp("eps-bonus")
    bonus = root / "bonus"
    apply_reviewed_eps(
        complete_model, bonus, None, [], 0.65, "Internal review", root / "review.json", close_pair=(8.0, 0.05)
    )
    return bonus


@pytest.mark.parametrize(
    ("tolerance", "eps", "error"),
    [
        (None, 0.65, "A sweep review of a close-pair bonus bundle needs --precision-f1-tolerance"),
        (0.01, 0.55, r"Giant-block F1 .* at EPS 0\.55 is more than 0\.01 below the best swept F1 .* at EPS 0\.65"),
        (0.01, 0.65, None),
    ],
    ids=["no-tolerance", "outside-tolerance", "within-tolerance"],
)
def test_sweep_review_of_a_bonus_bundle_requires_the_f1_tolerance(
    tmp_path: Path,
    bonus_model: Path,
    curve: Path,
    tolerance: float | None,
    eps: float,
    error: str | None,
) -> None:
    _bind_model(curve, bonus_model)
    _write_scores(curve / _SCORES, precision=[1, 0.8], recall=[0.5, 1], f1=[2 / 3, 8 / 9])
    _update_summary(curve, "score_sha256", _SCORES)
    options: dict[str, Any] = {"test_identities": lambda *_: frozenset(), "precision_f1_tolerance": tolerance}
    if error is not None:
        with pytest.raises(ValueError, match=f"^{error}$"):
            _apply(tmp_path, bonus_model, eps=eps, **options)
        _assert_no_review(tmp_path)
    else:
        record = _apply(tmp_path, bonus_model, eps=eps, **options)["giant_f1_tolerance"]
        assert (record["best_eps"], record["tolerance"]) == (0.65, 0.01)
        assert record["selected_f1"] == pytest.approx(8 / 9)


def _second_block(tmp_path: Path, *, eps: list[float], recall: list[float], references: int) -> None:
    """Add block "other" to the fixture sweep, with its own EPS grid, recall and reference count."""
    source, dataset = tmp_path / "curves" / "unit", tmp_path / "curves" / "other"
    shutil.copytree(source, dataset)
    pd.DataFrame({"signature_id": [f"r{i}" for i in range(references)], "orcid": "o", "repeated": True}).to_parquet(
        dataset / "orcid_reference.parquet", index=False
    )
    rows = {"eps": eps, "precision": [1.0] * len(eps), "recall": recall, "f1": [0.5] * len(eps)}
    pd.DataFrame(rows | {"reference_coverage": 1}).to_csv(dataset / "eps_b3.tsv", sep="\t", index=False)
    plan = _read_json(dataset / "plan.json")
    plan["dataset"] = "other"
    plan["eps_values"] = eps
    plan["reference"]["sha256"] = sha256_file(dataset / "orcid_reference.parquet")
    _update_curve_plan(dataset, plan)
    _update_summary(dataset, "score_sha256", _SCORES)


def test_pooled_curve_weights_each_scored_reference_equally(tmp_path: Path, curve: Path) -> None:
    # "unit" has 2 references with recall 0.8 and 1.0; "other" has 6 with recall 0.4 and 0.6.
    _second_block(tmp_path, eps=[0.55, 0.65], recall=[0.4, 0.6], references=6)

    pooled = apply_reviewed_eps_module._pooled_curve(tmp_path / "curves", ["unit", "other"])

    assert pooled["recall"].tolist() == pytest.approx([(2 * 0.8 + 6 * 0.4) / 8, (2 * 1.0 + 6 * 0.6) / 8])
    assert pooled["precision"].tolist() == pytest.approx([1.0, (2 * 0.8 + 6 * 1.0) / 8])
    duplicate = apply_reviewed_eps_module._pooled_curve(tmp_path / "curves", ["unit", "unit", "other"])
    pd.testing.assert_frame_equal(pooled, duplicate)

    shutil.rmtree(tmp_path / "curves" / "other")
    _second_block(tmp_path, eps=[0.65, 0.75], recall=[0.4, 0.6], references=6)

    with pytest.raises(ValueError, match="^The giant-block sweeps cover different EPS values:"):
        apply_reviewed_eps_module._pooled_curve(tmp_path / "curves", ["unit", "other"])


def test_completed_output_cannot_be_rebound_by_dry_run(curve: Path) -> None:
    plan = curve / "plan.json"
    before = plan.read_bytes()
    args = sweep_eps_on_linking_gold.parse_args(_sweep_args(Path("absent"), curve, "--dry-run", model="absent"))
    with pytest.raises(
        FileExistsError, match="^Use a fresh sweep output; reuse --distance-cache-dir for unchanged distances$"
    ):
        sweep_eps_on_linking_gold.run(args)
    assert plan.read_bytes() == before


def test_eps_resolves_hash_bound_replay_data_in_combined_snapshot(tmp_path: Path) -> None:
    dataset_manifest = tmp_path / "datasets" / "giant" / "manifest.json"
    write_json(dataset_manifest, {})
    replay = tmp_path / "replay_manifest.json"
    benchmark = tmp_path / "benchmarks" / "unit" / "manifest.json"
    write_json(benchmark, {})
    write_json(
        replay,
        {
            "kind": "s2and_arrow_collection",
            "format_version": 1,
            "dataset_manifests": {
                "giant": {"path": "datasets/giant/manifest.json", "sha256": sha256_file(dataset_manifest)}
            },
        },
    )
    write_json(
        tmp_path / "manifest.json",
        {
            "kind": "s2and_public_data",
            "format_version": 1,
            "release_version": "1.3",
            "dataset_manifests": {"giant": {"path": "benchmarks/unit/manifest.json", "sha256": sha256_file(benchmark)}},
            "replay_bundles": {"incremental": {"path": "replay_manifest.json", "sha256": sha256_file(replay)}},
        },
    )
    assert arrow_dataset_dir(tmp_path, "giant", replay_bundle="incremental") == dataset_manifest.parent
    assert arrow_dataset_dir(tmp_path, "giant") == benchmark.parent
    replay.write_bytes(replay.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=r"replay_bundles\.incremental\.sha256 mismatch:"):
        arrow_dataset_dir(tmp_path, "giant")


def test_manual_curve_reader_rejects_hash_valid_old_distance_policy(curve: Path) -> None:
    plan = _read_json(curve / "plan.json")
    _update_curve_plan(curve, plan | {"distance_policy_version": DISTANCE_POLICY_VERSION - 1})
    with pytest.raises(ValueError, match="^The EPS sweep for 'unit' uses another distance policy$"):
        read_sweep_curve(curve.parent, "unit")


def test_eps_release_rejects_nonmember_without_shared_orcids(tmp_path: Path) -> None:
    block = "a ross"
    home, sealed = "0000-0001-5000-0007", "0000-0002-1694-233X"
    role_path = tmp_path / "roles.json"
    write_json(
        role_path,
        assign_block_roles(
            [BlockSpec(block, 2, frozenset({home})), BlockSpec("b ross", 2, frozenset({sealed}))],
            {"eps_cal": 1, "final_test": 1},
            pinned_roles={block: "eps_cal", "b ross": "final_test"},
        ),
    )
    roles = load_block_roles(role_path)
    ref = tmp_path / block / "orcid_reference.parquet"
    ref.parent.mkdir()
    pd.DataFrame({"signature_id": ["one", "two"], "orcid": [sealed, sealed]}).to_parquet(ref, index=False)
    digest = "a" * 64
    report = {
        "arrow_root": str(tmp_path),
        MAP_SHA256_FIELD: digest,
        "reference": {
            "reference_policy": orcid_b3.REFERENCE_POLICY_ALL_IDENTITIES,
            "sha256": sha256_file(ref),
            MAP_SHA256_FIELD: digest,
            orcid_b3.BLOCK_ROLE_SHA256_FIELD: roles.sha256,
        },
    }
    with pytest.raises(ValueError, match=f"^ORCID '{sealed}' is absent from frozen block '{block}'$"):
        apply_reviewed_eps_module._require_test_separated_reference(
            tmp_path,
            block,
            report,
            lambda *_: frozenset(),
            InitialQuerySources(datasets={}, sha256=digest),
            verified_eps_cal_blocks=frozenset({block}),
            block_roles=roles,
        )


def test_internal_review_stamps_gate_cutoffs_and_keeps_the_ranker(tmp_path: Path, complete_model: Path) -> None:
    output = tmp_path / "output"
    apply_reviewed_eps_module.main(
        _review_args(tmp_path, complete_model, "--gate-cutoffs", "0.702", "0.792", eps="0.38")
    )
    assert _changed_files(complete_model, output) == {
        "clusterer.json",
        "incremental_linker/metadata.json",
        "manifest.json",
    }
    gate = _read_json(output / "incremental_linker/metadata.json")["gate_config"]
    assert gate["training_summary"] == {"t_full": 0.702, "t_init": 0.792}
    assert load_production_model(output).cluster_model.eps == 0.38
    assert _read_json(tmp_path / "review.json")["gate_cutoffs"] == [0.702, 0.792]
