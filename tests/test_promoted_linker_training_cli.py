from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast
from unittest.mock import Mock

import pandas as pd
import pytest

from s2and.arrow_inputs import ArrowDataset
from s2and.incremental_linking.contracts import INCREMENTAL_LINKER_FEATURE_CONTRACT_VERSION
from s2and.incremental_linking_training import classic as classic_training
from scripts.intake.assign_block_roles import BlockSpec, assign_block_roles
from scripts.linker import train_linker_and_finalize as promoted_train
from tests.fixture_templates import copy_template
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset, write_minimal_arrow_prediction_bundle
from tests.test_linker_source_bundle import _write_arrow_root, _write_linker_inputs, _write_singleton_orcid_views

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize("filename", ["featureization_summary.json", "SMOKE_MODE_DO_NOT_SHIP.json"])
def test_linker_json_replacement_uses_lf(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    path.write_bytes(b"old\r\n")
    promoted_train._write_json(path, {"z": 0, "a": "é"})
    actual = path.read_bytes()
    assert b"\r" not in actual
    assert actual == b'{\n  "a": "\\u00e9",\n  "z": 0\n}\n'


TRAINING_OPTIONS = {
    "source_bundle_root": "source-bundle",
    "output_dir": "linker-run",
    "pairwise_model_path": "pairwise-stage",
    "target_json": "target.json",
    "name_counts_index_root": "name-counts-index",
    "n_jobs": "1",
}
GATE_CUTOFFS = {"t_full": 0.7, "t_init": 0.72}
PAIRWISE_BINDING = {"test": "binding"}
EVALUATION_TABLE_KEYS = {"classic_gate_source_path", "s2and_eval_path", "hwang_eval_path"}


def _training_args(**overrides: Path | str | None) -> list[str]:
    args = ["--gate-cutoffs", *(str(value) for value in GATE_CUTOFFS.values())]
    for name, value in (TRAINING_OPTIONS | overrides).items():
        if value is not None:
            args.extend((f"--{name.replace('_', '-')}", str(value)))
    return args


def _target(n_estimators: int = 1) -> dict[str, Any]:
    return dict(
        features=["f0"], feature_count=1, params={"n_estimators": n_estimators}, metrics={"stratified_test_errors": 0}
    )


def _stub_training(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    hashes = {
        "name_counts_manifest_sha256": "a" * 64,
        "name_tuples_data_sha256": "b" * 64,
        "orcid_prefix_counts_data_sha256": "c" * 64,
    }
    stubs = {
        "_load_target": lambda _path: _target(),
        "load_packaged_artifact_authority": lambda **_kwargs: SimpleNamespace(
            hashes=hashes.copy(),
            name_tuples=SimpleNamespace(pairs=frozenset()),
        ),
        "pairwise_bundle_binding": lambda _path, **_kwargs: PAIRWISE_BINDING.copy(),
        "load_clusterer": lambda *_args, **_kwargs: SimpleNamespace(production_model_release_version="9.9"),
        "require_arrow_name_counts_index_for_clusterer": lambda *_args, **_kwargs: None,
    }
    for name, stub in (stubs | overrides).items():
        monkeypatch.setattr(promoted_train, name, stub)


@pytest.mark.parametrize("option", ["name_counts_index_root", "n_jobs"], ids=["name-counts-root", "n-jobs"])
def test_linker_commands_require_training_options(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        promoted_train.build_parser().parse_args(_training_args(**{option: None}))

    assert exc.value.code == 2
    assert f"the following arguments are required: --{option.replace('_', '-')}" in capsys.readouterr().err


def test_output_paths_cannot_be_nested_under_input_bundles(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    pairwise_root = tmp_path / "pairwise"

    with pytest.raises(SystemExit, match=r"^linker outputs must be outside immutable input bundles:"):
        promoted_train._assert_output_paths_outside_inputs(  # noqa: SLF001
            output_dir=pairwise_root / "linker-run",
            complete_model_dir=pairwise_root / "linker-run" / "production_model_v9.9",
            source_bundle_root=source_root,
            pairwise_model_path=pairwise_root,
        )


def test_release_table_plan_keeps_frozen_test_queries_out_of_training(tmp_path: Path) -> None:
    paths = {
        "train_path": "rows/train.parquet",
        "classic_gate_source_path": "rows/gate.parquet",
        "s2and_eval_path": "rows/s2and.parquet",
        "hwang_eval_path": "rows/hwang.parquet",
    }
    (tmp_path / "rows").mkdir()
    for relative_path in paths.values():
        (tmp_path / relative_path).touch()
    assignments_path = tmp_path / "splits" / "assignments.csv"
    assignments_path.parent.mkdir()
    pd.DataFrame(
        {
            "query_group_id": ["calibration-query", "frozen-test-query"],
            "source_key": ["hwang_eval", "s2and_eval"],
            "split": ["calibration_fit", "test"],
            "base_group_id": ["calibration-base", "test-base"],
        }
    ).to_csv(assignments_path, index=False)
    classic = paths | {
        "stratified_eval_test_split": {"assignments_path": "splits/assignments.csv"},
        "promoted_stratified_gate": {"calibration_splits": ["calibration_fit"], "test_split": "test"},
    }
    bundle = promoted_train.OfficialBundle(
        tmp_path.resolve(), "lifecycle", {"featureless_rows": {"files": paths}}, {"classic": classic}, {}
    )

    training_keys, query_ids, evaluation_keys = promoted_train._release_table_plan(bundle)  # noqa: SLF001

    assert training_keys == ("train_path", "classic_gate_source_path", "hwang_eval_path")
    assert query_ids == {"hwang_eval_path": {"calibration-query"}}
    assert evaluation_keys == ("s2and_eval_path", "hwang_eval_path")


def test_run_rejects_name_count_binding_before_materialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = promoted_train.OfficialBundle(tmp_path / "source", "preflight", {}, {}, {})
    dataset_root = tmp_path / "arrow"
    write_minimal_arrow_prediction_bundle(dataset_root)
    clusterer = SimpleNamespace()
    output_dir = tmp_path / "output"

    def reject_binding(actual_clusterer: Any, actual_dataset: ArrowDataset, *, context: str) -> None:
        assert actual_clusterer is clusterer
        assert actual_dataset is arrow_dataset
        assert context.endswith("dataset 'toy'")
        raise ValueError("name-count generation mismatch")

    with ArrowDataset.open(dataset_root) as arrow_dataset:
        _stub_training(
            monkeypatch,
            load_bundle=lambda _path: bundle,
            read_classic_holdout_identities=lambda _bundle: classic_training.ClassicHoldoutIdentities(
                frozenset(), frozenset(), ()
            ),
            preflight_source_rows=lambda *_args, **_kwargs: (1, {"toy": arrow_dataset}),
            validate_source_bundle_support_files=lambda _bundle: ["test-support"],
            load_clusterer=lambda *_args, **_kwargs: clusterer,
            require_arrow_name_counts_index_for_clusterer=reject_binding,
            _materialize_arrow_rust_feature_bundle=lambda **_kwargs: pytest.fail(
                "binding mismatch reached materialization"
            ),
        )
        with pytest.raises(ValueError, match="^name-count generation mismatch$"):
            promoted_train.run(promoted_train.build_parser().parse_args(_training_args(output_dir=output_dir)))

    assert not output_dir.exists()


def test_arrow_rust_materialization_passes_dataset_handle_to_native_planner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_dataset = build_dummy_dataset("native_planner_boundary", mode="train")
    training_dataset = build_arrow_training_dataset(source_dataset, tmp_path / "arrow")
    arrow_dataset = training_dataset.arrow_dataset
    assert isinstance(arrow_dataset, ArrowDataset)
    real_rust_module = promoted_train.feature_port._require_rust_runtime()  # noqa: SLF001
    captured: dict[str, Any] = {}

    class CapturingPlanner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured["native_dataset"] = args[0]
            self.planner = real_rust_module.RawArrowLabeledCandidatePlanner(*args, **kwargs)

        def plan(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            plan = self.planner.plan(*args, **kwargs)
            captured["reused_name_counts_index"] = plan["telemetry"]["reused_name_counts_index"]
            return plan

    runtime = SimpleNamespace(RawArrowLabeledCandidatePlanner=CapturingPlanner)
    monkeypatch.setattr(promoted_train.feature_port, "_require_rust_runtime", lambda: runtime)

    def stop_after_native_plan(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("native planner accepted the retained Arrow dataset")

    monkeypatch.setattr(
        promoted_train.feature_port,
        "build_rust_featurizer_from_arrow_dataset",
        stop_after_native_plan,
    )
    context = promoted_train.ArrowRustDatasetContext(
        dataset_name="native_planner_boundary",
        row_component_scope="block-local",
        pairwise_component_scope="block-local",
        runtime_context=SimpleNamespace(),
        arrow_dataset=arrow_dataset,
        component_members={"candidate": ("1",)},
        cluster_seeds_require={},
        cluster_seeds_disallow=frozenset(),
        max_block_component_size=1,
    )
    rows = pd.DataFrame(
        dict(
            query_signature_id=["0"],
            query_view="full",
            query_group_id="group",
            candidate_component_key="candidate",
            retrieval_rank=1,
            label=0,
        )
    )

    try:
        with pytest.raises(RuntimeError, match="^native planner accepted the retained Arrow dataset$"):
            promoted_train._materialize_arrow_rust_dataset_rows(  # noqa: SLF001
                context=context,
                rows=rows,
                target_features=[],
                name_tuples=frozenset(),
                clusterer=SimpleNamespace(),
                n_jobs=1,
                total_ram_bytes=1,
                max_exemplars=1,
            )

        assert captured["native_dataset"] is arrow_dataset.native
        assert captured["reused_name_counts_index"] is True
    finally:
        arrow_dataset.close()


def test_finalized_arrow_materialization_bundle_loads_all_optional_eval_paths(tmp_path: Path) -> None:
    retrieval_top_k = 7
    source_models = {"classic": {"retrieval_top_k": retrieval_top_k}}
    source_root = tmp_path / "source"
    output_root = tmp_path / "output"
    source_files = {
        "train_path": "labels/train.parquet",
        "s_park_eval_path": "labels/s_park.parquet",
        "s_lee_eval_path": "labels/s_lee.parquet",
        "extra_eval_paths.j_smith": "labels/j_smith.parquet",
    }
    (source_root / "labels").mkdir(parents=True)
    (output_root / "features_corrected").mkdir(parents=True)
    for index, relpath in enumerate(source_files.values()):
        pd.DataFrame([{"query_group_id": f"q{index}", "retrieval_rank": 1, "label": 1}]).to_parquet(
            source_root / relpath,
            index=False,
        )
        filename = Path(relpath).name
        pd.DataFrame([{"query_group_id": Path(relpath).stem}]).to_parquet(
            output_root / "features_corrected" / filename,
            index=False,
        )
    payload = {
        "bundle_name": "arrow_source",
        "assets": {"featureless_rows": {"root": "labels", "files": source_files}},
        "models": source_models,
        "expected_metrics": {},
    }
    manifest = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    for root in (source_root, output_root):
        (root / "bundle.json").write_bytes(manifest)
    source_bytes = {
        path.relative_to(source_root): path.read_bytes() for path in source_root.rglob("*") if path.is_file()
    }
    source_bundle = promoted_train.load_bundle(source_root)
    assert source_bundle.root == source_root.resolve()
    assert source_bundle.bundle_name == "arrow_source"
    assert source_bundle.models == source_models
    assert source_bundle.expected_metrics == {}

    bundle = promoted_train._finalize_arrow_rust_bundle_metadata(  # noqa: SLF001
        source_bundle=source_bundle,
        output_bundle_root=output_root,
        target=_target(n_estimators=10) | {"metrics": {}},
        selected_keys=list(source_files),
        retrieval_top_k=retrieval_top_k,
    )

    assert bundle.models["classic"]["retrieval_top_k"] == retrieval_top_k
    assert bundle.models["classic"]["feature_columns"] == ["f0"]
    assert bundle.models["classic"]["best_params"] == {"n_estimators": 10}
    bundle_bytes = (output_root / "bundle.json").read_bytes()
    persisted = json.loads(bundle_bytes)
    assert b"\r" not in bundle_bytes
    assert bundle_bytes == (json.dumps(persisted, indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert persisted["models"]["classic"]["retrieval_top_k"] == retrieval_top_k
    assert source_bundle.models == source_models
    assert {path: (source_root / path).read_bytes() for path in source_bytes} == source_bytes
    assert bundle.assets["corrected_feature_rows"]["root"] == "features_corrected"
    assert bundle.models["classic"]["s_park_eval_path"] == "features_corrected/s_park.parquet"
    assert bundle.models["classic"]["s_lee_eval_path"] == "features_corrected/s_lee.parquet"
    assert bundle.models["classic"]["extra_eval_paths"] == {
        "j_smith": "features_corrected/j_smith.parquet",
    }
    optional_paths = classic_training._iter_extra_eval_paths(bundle.models["classic"])  # noqa: SLF001

    assert [dataset for dataset, _path in optional_paths] == ["s_park", "s_lee", "j_smith"]
    assert classic_training._summary_key_for_eval_dataset("j_smith") == "overall_j_smith_eval"
    for _dataset, path in optional_paths:
        assert len(pd.read_parquet(classic_training._resolve_path(bundle, path))) == 1  # noqa: SLF001


def _evaluation_summary(rows: int, positive_rows: int, **test_metrics: int | float) -> dict[str, Any]:
    return {
        "training_summary": {"rows": rows, "positive_rows": positive_rows},
        "stratified_eval_test_split": {"overall": {"test": test_metrics}},
    }


@pytest.fixture
def observed_metrics() -> dict[str, Any]:
    summary = _evaluation_summary(
        10,
        3,
        n_queries=100,
        accuracy=0.9,
        balanced_accuracy=0.9,
        error_rate=0.1,
        errors=10,
        false_abstain=4,
        false_link=3,
        wrong_candidate_link=3,
    )
    summary["abstain_rule"] = {"promoted_logistic_gate": {"mode": "promoted_logistic_topk_multiclass_l2"}}
    return promoted_train._observed_official_metrics(summary)  # noqa: SLF001


def test_observed_official_metrics_validate_weighted_error_and_counts(observed_metrics: dict[str, Any]) -> None:
    promoted_train._validate_observed_official_metrics(observed_metrics)  # noqa: SLF001

    assert observed_metrics["false_abstain_error_rate"] == pytest.approx(0.04)
    assert observed_metrics["false_link_error_rate"] == pytest.approx(0.03)
    assert observed_metrics["wrong_link_error_rate"] == pytest.approx(0.03)
    assert observed_metrics["weighted_average_error"] == pytest.approx(((0.25 * 0.04) + 0.03 + (1.5 * 0.03)) / 2.75)


def test_observed_official_metrics_require_complete_set(observed_metrics: dict[str, Any]) -> None:
    del observed_metrics["weighted_average_error"]
    with pytest.raises(ValueError, match=r"complete official metric set: missing=\['weighted_average_error'\]"):
        promoted_train._validate_observed_official_metrics(observed_metrics)  # noqa: SLF001


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("stratified_test_accuracy", float("nan"), "'stratified_test_accuracy' must be finite"),
        ("stratified_test_accuracy", 1.1, "'stratified_test_accuracy' must be in [0, 1]"),
        ("stratified_test_errors", -1, "'stratified_test_errors' must be a nonnegative integer"),
        ("training_rows", 0, "observed training counts are inconsistent"),
        ("stratified_test_errors", 101, "observed test counts are inconsistent"),
    ],
    ids=[
        "nonfinite-accuracy",
        "out-of-range-accuracy",
        "negative-errors",
        "zero-training-rows",
        "errors-exceed-queries",
    ],
)
def test_observed_official_metrics_reject_invalid_values(
    observed_metrics: dict[str, Any],
    field: str,
    value: int | float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=re.escape(message) + "$"):
        promoted_train._validate_observed_official_metrics(observed_metrics | {field: value})  # noqa: SLF001


@pytest.mark.parametrize(
    ("value", "message"),
    [(0.0, "must be positive"), (2.0, "must equal the official value 1.0")],
    ids=["zero-weight", "nonofficial-weight"],
)
def test_observed_official_metrics_reject_invalid_error_weights(
    observed_metrics: dict[str, Any],
    value: float,
    message: str,
) -> None:
    observed_metrics["weighted_average_error_weights"]["false_link_error_rate"] = value
    with pytest.raises(ValueError, match=re.escape(f"weight 'false_link_error_rate' {message}") + "$"):
        promoted_train._validate_observed_official_metrics(observed_metrics)  # noqa: SLF001


def test_query_prediction_export_is_deterministic(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        {
            "base_group_id": ["base-2", "base-1"],
            "chosen_candidate_component_key": ["candidate-2", "candidate-1"],
            "chosen_probability": [0.25, 0.75],
            "correct": [0, 1],
            "predicted_action": ["abstain", "link_candidate"],
            "query_case_id": ["query-2", "query-1"],
            "query_safe_target": [1, 1],
            "query_safe_target_source": ["retrieved_window", "manual_override"],
            "source_key": ["source", "source"],
            "split": ["test", "test"],
        }
    )
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"

    first = classic_training._write_query_predictions(rows, first_path)  # noqa: SLF001
    second = classic_training._write_query_predictions(rows.iloc[::-1], second_path)  # noqa: SLF001

    assert first["sha256"] == second["sha256"]
    assert first_path.read_bytes() == second_path.read_bytes()
    assert first["columns"][:5] == ["source_key", "query_case_id", "base_group_id", "split", "label"]
    written = pd.read_csv(first_path)
    assert written["query_safe_target"].tolist() == [1, 1]
    assert written["query_safe_target_source"].tolist() == ["manual_override", "retrieved_window"]


@pytest.fixture(scope="module")
def release_source_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("linker_release") / "source"
    _write_arrow_root(root, dataset="replay_demo", replay=True)
    _write_linker_inputs(root, leak=False)
    _write_singleton_orcid_views(root, view_count=10, positive_view_count=1)
    map_path = root / "incremental_patent_tasks" / "initial_query_source_map.jsonl"
    map_path.parent.mkdir()
    map_path.write_bytes(b"")
    return root


@pytest.fixture
def release_source(tmp_path: Path, release_source_template: Path) -> Path:
    source = tmp_path / "source"
    copy_template(release_source_template, source)
    return source


def _release_args(source: Path, output: Path) -> list[str]:
    return _training_args(
        source_bundle_root=source, output_dir=output, name_counts_index_root=source / "name_counts_index"
    )


@pytest.fixture
def release_summary() -> dict[str, Any]:
    summary = _evaluation_summary(
        3,
        1,
        n_queries=1,
        accuracy=0.0,
        balanced_accuracy=0.0,
        error_rate=1.0,
        errors=1,
        false_abstain=1,
        false_link=0,
        wrong_candidate_link=0,
    )
    return summary | {
        "abstain_rule": {"calibration_metrics": {"accuracy": 0.75}},
        "overall_s2and_eval": {"w25": {"overall": {"accuracy": 0.5}}},
    }


@pytest.fixture
def release_steps(monkeypatch: pytest.MonkeyPatch, release_summary: dict[str, Any]) -> Mock:
    steps = Mock()
    model, artifact = object(), object()
    calibrated = classic_training.CalibratedClassicModel(
        cast(Any, model), {"model_type": "test"}, 25, release_summary["training_summary"], {}
    )
    predictions = b"query_case_id\nquery-1\n"
    prediction_report = {
        "sha256": hashlib.sha256(predictions).hexdigest(),
        "bytes": len(predictions),
        "rows": 1,
        "columns": ["query_case_id"],
    }

    def serialize(actual_model: object, directory: Path, **kwargs: Any) -> dict[str, Any]:
        assert actual_model is model
        assert kwargs["target_spec"] == _target()
        directory.mkdir()
        (directory / "booster.lgb").write_bytes(b"calibrated-booster\n")
        return dict(
            booster_sha256="a" * 64,
            pairwise_bundle_binding_digest="b" * 64,
            target_spec_digest="c" * 64,
            retrieval_top_k=25,
        )

    def finalize(*, output_bundle_dir: Path, **_kwargs: Any) -> SimpleNamespace:
        output_bundle_dir.mkdir()
        manifest = output_bundle_dir / "manifest.json"
        manifest.write_bytes(b"{}\n")
        return SimpleNamespace(manifest_path=manifest)

    def reload(path: Path, **_kwargs: Any) -> SimpleNamespace:
        assert path.is_dir()
        return SimpleNamespace(incremental_linker_artifact=artifact)

    def evaluate(_bundle: Any, **kwargs: Any) -> classic_training.ClassicEvaluation:
        assert kwargs["artifact"] is artifact
        return classic_training.ClassicEvaluation(summary=release_summary, query_predictions=prediction_report)

    steps.fit.return_value = calibrated
    steps.serialize.side_effect = serialize
    steps.finalize.side_effect = finalize
    steps.reload.side_effect = reload
    steps.evaluate.side_effect = evaluate
    steps.validate.side_effect = promoted_train._validate_observed_official_metrics  # noqa: SLF001
    _stub_training(
        monkeypatch,
        fit_linker=steps.fit,
        save_incremental_linking_artifact=steps.serialize,
        finalize_production_bundle=steps.finalize,
        load_production_model=steps.reload,
        evaluate_linker=steps.evaluate,
        _validate_observed_official_metrics=steps.validate,
    )
    return steps


def test_release_serializes_complete_bundle_before_evaluation(
    release_source: Path,
    release_summary: dict[str, Any],
    release_steps: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = promoted_train.load_bundle(release_source)
    bundle.models["classic"]["best_params"] = _target()["params"]
    summaries = {
        stage: [
            {"table_key": key, "rows": 1, "label_filtering": {"train_holdout": {"rows_removed": 0}}, "stage": stage}
            for key in promoted_train.REQUIRED_TABLE_KEYS
        ]
        for stage in ("training", "evaluation")
    }
    release_steps.materialize.side_effect = [(bundle, summaries[stage]) for stage in summaries]
    monkeypatch.setattr(promoted_train, "_materialize_arrow_rust_feature_bundle", release_steps.materialize)
    output = release_source.parent / "out"
    promoted_train.main(_release_args(release_source, output))

    expected_order = ["materialize", "fit", "serialize", "finalize", "reload", "materialize", "evaluate", "validate"]
    assert [name for name, _, _ in release_steps.mock_calls] == expected_order
    train, evaluate = (call.kwargs for call in release_steps.materialize.call_args_list)
    assert train["table_keys"] == ("train_path",)
    assert set(evaluate["table_keys"]) == EVALUATION_TABLE_KEYS
    assert "holdout_identities" not in evaluate
    fit = release_steps.fit.call_args.kwargs
    assert fit["holdout_identities"] is train["holdout_identities"]
    assert fit["pre_materialization_holdout_summary"] == {"rows_removed": 0}
    assert fit["gate_config"]["training_summary"] == GATE_CUTOFFS
    result = json.loads(capsys.readouterr().out)
    assert result["pairwise_bundle_binding"] == PAIRWISE_BINDING
    assert result["initial_query_sources_sha256"] == hashlib.sha256(b"").hexdigest()
    assert result["complete_model_path"] == str(output / "pairwise-stage")
    assert result["query_predictions"]["rows"] == 1
    assert result["evaluation_summary"] == release_summary
    assert result["feature_materialization_summaries"] == summaries
    report = output / "linker_evaluation_report.json"
    assert set(output.iterdir()) == {output / "pairwise-stage", report}
    assert json.loads(report.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize(
    ("filename", "column", "value", "message"),
    [
        ("s2and_eval.parquet", "label", 0, "0/10 marked negative_singleton_orcid views with a positive label"),
        (
            "hwang_eval.parquet",
            "query_group_id",
            "hwang:other",
            "Stratified split assignments did not all match source rows:.*hwang:q1",
        ),
    ],
    ids=["unreviewed-singletons", "missing-test-group"],
)
def test_release_rejects_invalid_source_before_materialization(
    release_source: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    column: str,
    value: str | int,
    message: str,
) -> None:
    path = release_source / "labels" / filename
    rows = pd.read_parquet(path)
    rows.loc[0, column] = value
    rows.to_parquet(path, index=False)
    materialize = Mock(side_effect=AssertionError("invalid source reached materialization"))
    _stub_training(monkeypatch, _materialize_arrow_rust_feature_bundle=materialize)
    output = release_source.parent / "out"
    with pytest.raises(ValueError, match=message):
        promoted_train.main(_release_args(release_source, output))

    materialize.assert_not_called()
    assert not output.exists()


def test_frozen_release_serializes_without_legacy_inputs_or_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    release_summary: dict[str, Any],
    release_steps: Mock,
) -> None:
    manifest, roles, output = (tmp_path / name for name in ("tasks.json", "roles.json", "out"))
    manifest.write_bytes(b"{}")
    blocks = [BlockSpec("test 0", 2), BlockSpec("test 1", 2)]
    roles.write_text(json.dumps(assign_block_roles(blocks, {"fit_pool": 1, "gate_thresh": 1})), encoding="utf-8")

    def reject_legacy_step(*_args: Any, **_kwargs: Any) -> Never:
        pytest.fail("Frozen fit accessed legacy inputs or evaluation")

    for name in ("load_bundle", "preflight_source_rows", "evaluate_linker"):
        monkeypatch.setattr(promoted_train, name, reject_legacy_step)
    release_steps.materialize.return_value = {"fit_pool": pd.DataFrame()}, []
    monkeypatch.setattr(promoted_train, "_materialize_frozen_linker_tasks", release_steps.materialize)
    promoted_train.main(_training_args(output_dir=output, linker_task_manifest=manifest, block_role_assignments=roles))

    assert [name for name, _, _ in release_steps.mock_calls] == [
        "materialize",
        "fit",
        "serialize",
        "finalize",
        "reload",
    ]
    assert release_steps.materialize.call_args.args[0] == manifest
    fit = release_steps.fit.call_args
    assert set(fit.kwargs["frozen_task_rows"]) == {"fit_pool"}
    assert "holdout_identities" not in fit.kwargs
    assert not fit.args[0].assets
    assert fit.kwargs["gate_config"]["training_summary"] == GATE_CUTOFFS
    result = json.loads(capsys.readouterr().out)
    assert result["training_summary"] == release_summary["training_summary"]
    assert result["feature_materialization_summaries"]["evaluation"] == []
    assert json.loads((output / "linker_training_report.json").read_text(encoding="utf-8")) == result


def _fixed_ranker_fixture(tmp_path: Path, *, counts_hash: str | None = None) -> tuple[Path, Path, str]:
    from s2and._sha256 import sha256_file
    from s2and.incremental_linking.artifact import save_incremental_linking_artifact
    from s2and.production_bundle import finalize_production_bundle
    from s2and.production_model import canonical_artifact_hashes, pairwise_bundle_binding
    from tests.promoted_linking_helpers import (
        build_tiny_promoted_booster,
        tiny_logistic_gate_config,
        write_synthetic_pairwise_bundle,
    )

    pairwise = tmp_path / "pairwise"
    hashes = canonical_artifact_hashes()
    if counts_hash is not None:
        hashes["name_counts_manifest_sha256"] = counts_hash
    write_synthetic_pairwise_bundle(pairwise, artifact_hashes=hashes, release_version="1.5")
    target = tmp_path / "target.json"
    target_payload = {
        "features": list(promoted_train.promoted_linker_feature_columns()),
        "feature_count": len(promoted_train.promoted_linker_feature_columns()),
        "params": {"n_estimators": 6},
        "metrics": {},
    }
    target.write_text(json.dumps(target_payload), encoding="utf-8")
    booster, _ = build_tiny_promoted_booster()
    artifact = tmp_path / "artifact"
    save_incremental_linking_artifact(
        booster,
        artifact,
        gate_config=tiny_logistic_gate_config(),
        target_spec=target_payload,
        pairwise_bundle_binding=pairwise_bundle_binding(pairwise),
    )
    complete = tmp_path / "fixed"
    finalize_production_bundle(
        pairwise_bundle_dir=pairwise,
        output_bundle_dir=complete,
        incremental_linker_artifact_dir=artifact,
        target_json=target,
    )
    return pairwise, complete, sha256_file(complete / "incremental_linker" / "booster.lgb")


def _fixed_ranker_source_fixture(tmp_path: Path) -> Path:
    from tests.test_build_linker_task_tables import _ORCIDS, _block_inputs

    source = tmp_path / "source"
    _write_linker_inputs(source, leak=False)
    dataset = "replay_demo"
    block = _block_inputs(tmp_path / "replay", "a ross", _ORCIDS[0], query_year=1800, recent_seed_year=1820)
    shutil.copytree(block["arrow_dir"], source / "datasets" / dataset)
    components = source / "components" / f"{dataset}_members.parquet"
    pd.read_parquet(components).assign(signature_id="s00").to_parquet(components, index=False)
    for name, sid, label in [
        ("train", "q_full", 1),
        ("calibration", "q_initial", 1),
        ("s2and_eval", "q_full", 0),
        ("hwang_eval", "q_outside_home", 0),
    ]:
        path = source / "labels" / f"{name}.parquet"
        pd.read_parquet(path).assign(query_signature_id=sid, label=label, first_name_bucket="full").to_parquet(
            path, index=False
        )
    map_path = source / "incremental_patent_tasks" / "initial_query_source_map.jsonl"
    map_path.parent.mkdir()
    map_path.write_bytes(b"")
    return source


@pytest.fixture(scope="module")
def fixed_ranker_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    from s2and._sha256 import sha256_file

    root = tmp_path_factory.mktemp("fixed_ranker")
    source = _fixed_ranker_source_fixture(root)
    counts_hash = sha256_file(source / "datasets/replay_demo/name_counts_index/name_counts_index/manifest.json")
    _, _, digest = _fixed_ranker_fixture(root, counts_hash=counts_hash)
    return root, digest


@pytest.fixture
def fixed_ranker(tmp_path: Path, fixed_ranker_template: tuple[Path, str]) -> tuple[Path, str]:
    template, digest = fixed_ranker_template
    copy_template(template, tmp_path)
    return tmp_path / "fixed", digest


def _fixed_ranker_args(root: Path, fixed: Path, digest: str) -> list[str]:
    source = root / "source"
    return _training_args(
        source_bundle_root=source,
        output_dir=root / "out",
        pairwise_model_path=root / "pairwise",
        target_json=root / "target.json",
        fixed_ranker_bundle=fixed,
        expected_ranker_sha256=digest,
        name_counts_index_root=source / "datasets/replay_demo/name_counts_index/name_counts_index",
    )


@pytest.mark.parametrize(
    ("directory", "override", "message"),
    [
        ("fixed", {"format_version": 999}, "Production model bundle format_version must equal supported version"),
        ("pairwise", {"feature_contract_version": 2}, "Unsupported production model bundle feature_contract_version"),
    ],
    ids=["ranker-manifest-version", "pairwise-feature-contract"],
)
def test_fixed_ranker_rejects_incompatible_manifest(
    tmp_path: Path,
    fixed_ranker: tuple[Path, str],
    directory: str,
    override: dict[str, int],
    message: str,
) -> None:
    path = tmp_path / directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(manifest | override), encoding="utf-8")
    fixed, digest = fixed_ranker
    with pytest.raises(ValueError, match="^" + message):
        if directory == "fixed":
            promoted_train._load_fixed_ranker(fixed, digest)
        else:
            promoted_train.run(promoted_train.build_parser().parse_args(_fixed_ranker_args(tmp_path, fixed, digest)))
    assert not (tmp_path / "out").exists()


def test_fixed_ranker_run_preserves_booster_with_cutoff_gate(tmp_path: Path, fixed_ranker: tuple[Path, str]) -> None:
    from s2and.production_model import load_production_model

    fixed, digest = fixed_ranker
    target_path = tmp_path / "target.json"
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target["params"]["n_estimators"] = 999
    target_path.write_text(json.dumps(target), encoding="utf-8")
    args = promoted_train.build_parser().parse_args(_fixed_ranker_args(tmp_path, fixed, digest))
    report = promoted_train.run(args)

    assert not report["feature_materialization_summaries"]["training"]
    complete = Path(report["complete_model_path"])
    assert report["evaluation_summary"]["training_summary"]["ranker_refit"] is False
    fixed_booster, _ = promoted_train._load_fixed_ranker(fixed, digest)
    assert report["n_estimators"] == report["model_params"]["n_estimators"] == fixed_booster.num_trees()
    assert "training_rows" not in report["observed_metrics"]
    assert report["observed_metrics"]["stratified_test_queries"] == 1
    assert report["query_predictions"]["rows"] == 1
    booster = Path("incremental_linker/booster.lgb")
    assert (complete / booster).read_bytes() == (fixed / booster).read_bytes()
    reloaded = load_production_model(complete).incremental_linker_artifact
    assert reloaded is not None and reloaded.feature_contract_version == INCREMENTAL_LINKER_FEATURE_CONTRACT_VERSION
    assert report["artifact_summary"]["gate_config"]["training_summary"] == GATE_CUTOFFS
    assert report["evaluation_summary"]["abstain_rule"]["internal_eval_metrics"]["n_queries"] == 1


@pytest.mark.parametrize("corrupt", ["digest", "staged_copy"])
def test_fixed_ranker_publication_rechecks_booster_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: str, fixed_ranker: tuple[Path, str]
) -> None:
    from s2and._sha256 import sha256_file
    from s2and.incremental_linking import artifact as artifact_module
    from s2and.incremental_linking.artifact import save_incremental_linking_artifact
    from tests.promoted_linking_helpers import tiny_logistic_gate_config

    fixed, digest = fixed_ranker
    source = fixed / "incremental_linker/booster.lgb"
    assert sha256_file(source) == digest
    output = tmp_path / "new-artifact"
    if corrupt == "digest":
        digest = digest[::-1]
    else:
        # Keep the source digest valid and alter only the staged copy, so a check that hashes the source passes.
        real_copyfile = shutil.copyfile

        def copy_then_alter(src: Path, dst: Path) -> None:
            real_copyfile(src, dst)
            with Path(dst).open("ab") as staged:
                staged.write(b"x")

        monkeypatch.setattr(artifact_module.shutil, "copyfile", copy_then_alter)
    with pytest.raises(ValueError, match="^Fixed ranker SHA-256 changed before publication$"):
        save_incremental_linking_artifact(
            None,
            output,
            fixed_booster=(source, digest),
            gate_config=tiny_logistic_gate_config(),
            target_spec={},
            pairwise_bundle_binding={"source": "fixture"},
        )
    assert not output.exists()
