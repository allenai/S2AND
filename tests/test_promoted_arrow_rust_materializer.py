"""Tests for promoted Arrow/Rust feature materialization."""

from __future__ import annotations

import json
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from s2and.arrow_inputs import ArrowDataset
from s2and.featurizer import FeaturizationInfo
from s2and.incremental_linking.linker_pairwise import LinkerCandidateBatch
from s2and.incremental_linking_training.classic import OfficialBundle
from scripts.linker import train_linker_and_finalize as promoted_train
from scripts.linker.train_linker_and_finalize import (
    _arrow_row_seed_bypass_mask,
    _clean_arrow_rust_structural_rows,
    _load_target,
    _resolve_arrow_rust_pair_labels,
)
from tests.fixture_templates import copy_template
from tests.helpers import build_arrow_training_dataset, build_dummy_dataset, write_minimal_arrow_prediction_bundle
from tests.model_helpers import constant_distance_classifier

pytestmark = pytest.mark.tooling


@pytest.fixture
def target_payload() -> dict[str, Any]:
    """Return the smallest valid promoted training target."""
    features = list(promoted_train.promoted_linker_feature_columns())
    return {"feature_count": len(features), "features": features, "params": {"n_estimators": 10}, "metrics": {}}


def test_load_target_accepts_canonical_features(tmp_path: Path, target_payload: dict[str, Any]) -> None:
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(target_payload), encoding="utf-8")
    assert _load_target(target_path)["features"] == target_payload["features"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {}, r"features must exactly match promoted_linker_feature_columns\(\) in canonical order", id="out-of-order"
        ),
        pytest.param(
            {"features": ["not_a_promoted_feature"]},
            r"contains unknown features: \['not_a_promoted_feature'\]",
            id="unknown-feature",
        ),
        pytest.param(
            {"features": ["min_distance", "min_distance"]}, "contains duplicate features", id="duplicate-feature"
        ),
        pytest.param({"params": {}}, "params must be a nonempty object", id="empty-params"),
        pytest.param(
            {"params": {"n_estimators": True}},
            r"params\.n_estimators must be a positive integer",
            id="boolean-estimators",
        ),
        pytest.param(
            {"metrics": {"score": float("nan")}}, r"metric metrics\.score must be finite", id="nonfinite-score"
        ),
        pytest.param({"metrics": {"score": 1.0}}, r"contains unknown metric keys: \['score'\]", id="unknown-metric"),
        pytest.param(
            {"metrics": {"stratified_test_accuracy": True}},
            r"metric metrics\.stratified_test_accuracy must be numeric",
            id="boolean-accuracy",
        ),
        pytest.param(
            {"metrics": {"stratified_test_errors": 1.5}},
            r"metric metrics\.stratified_test_errors must be a nonnegative integer",
            id="fractional-errors",
        ),
        pytest.param(
            {"metrics": {"weighted_average_error_weights": {"wrong": 1.0}}},
            r"metric metrics\.weighted_average_error_weights must equal",
            id="wrong-weight-fields",
        ),
        pytest.param(
            {"metrics": {"stratified_test_accuracy": 1.0}},
            "metrics must be empty or contain the complete official metric set",
            id="incomplete-metrics",
        ),
    ],
)
def test_load_target_rejects_invalid_payload(
    tmp_path: Path, target_payload: dict[str, Any], overrides: dict[str, Any], message: str
) -> None:
    payload = target_payload | overrides
    if not overrides:
        first, second, *rest = payload["features"]
        payload["features"] = [second, first, *rest]
    payload["feature_count"] = len(payload["features"])
    path = tmp_path / "target.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="^Promoted target " + message):
        _load_target(path)


def test_arrow_rust_partial_batches_replace_label_columns_and_keep_every_shard_row(tmp_path: Path) -> None:
    rows = pd.DataFrame({"retrieval_rank": [2.0, 1.0, 3.0], "query_group_id": ["q1", "q1", "q2"], "label": [1, 0, 1]})
    plan = cast(promoted_train.ArrowRustTablePlan, SimpleNamespace(partial_paths=[]))
    batches = promoted_train._PartialBatches({"table": plan})  # noqa: SLF001
    features = {
        "retrieval_rank": np.asarray([1.0, 2.0, 5.0], dtype=np.float32),
        "title_overlap": np.asarray([0.4, 0.1, 0.7], dtype=np.float32),
    }
    for name, positions in (("first", [0, 1]), ("second", [2])):
        shard = promoted_train.ArrowRustPendingShard(
            table_key="table",
            dataset_name="toy",
            rows=rows.iloc[positions].reset_index(drop=True),
            row_positions=np.asarray(positions, dtype=np.int64) + 7,
            partial_path=tmp_path / f"{name}.parquet",
        )
        written_to = batches.add(
            shard=shard,
            dataset_features={key: values[positions] for key, values in features.items()},
            target_features=("retrieval_rank", "title_overlap"),
            selected_row_positions=np.arange(len(positions)),
        )
        # Both shards share the first shard's partial file.
        assert written_to == tmp_path / "first.parquet"
    assert plan.partial_paths == []
    batches.flush()

    assert plan.partial_paths == [tmp_path / "first.parquet"]
    out = pd.read_parquet(plan.partial_paths[0])
    assert out.columns.tolist() == ["_row_position", "retrieval_rank", "query_group_id", "label", "title_overlap"]
    assert out["_row_position"].tolist() == [7, 8, 9]
    assert out["retrieval_rank"].tolist() == [1.0, 2.0, 5.0]
    assert out["title_overlap"].tolist() == pytest.approx([0.4, 0.1, 0.7])


def test_current_retrieval_window_uses_native_ranks_instead_of_source_ranks() -> None:
    rows = pd.DataFrame({"candidate_component_key": ["old-top", "current-top"], "retrieval_rank": [1, 30]})

    selected, source_positions = promoted_train._rows_in_current_retrieval_window(  # noqa: SLF001
        rows,
        {"retrieval_ranks": np.asarray([2, 1], dtype=np.uint16)},
        retrieval_top_k=1,
        context="test",
    )

    assert source_positions.tolist() == [1]
    assert selected["candidate_component_key"].tolist() == ["current-top"]
    assert selected["retrieval_rank"].tolist() == [1]


def _source_bundle(
    root: Path,
    name: str,
    *,
    classic: dict[str, Any],
    labels: pd.DataFrame | None = None,
    members: pd.DataFrame | None = None,
) -> OfficialBundle:
    (root / "splits").mkdir(parents=True)
    assets: dict[str, Any] = {}
    if labels is not None:
        (root / "labels").mkdir()
        labels.to_parquet(root / "labels/train.parquet", index=False)
        assets["featureless_rows"] = {"files": {"train_path": "labels/train.parquet"}}
    if members is not None:
        members.to_parquet(root / "members.parquet", index=False)
        assets["candidate_members"] = {"datasets": {"toy": "members.parquet"}}

    models = {"classic": classic}
    payload = dict(bundle_name=name, assets=assets, models=models, expected_metrics={})
    (root / "bundle.json").write_text(json.dumps(payload), encoding="utf-8")
    return OfficialBundle(root.resolve(), name, assets, models, {})


@pytest.fixture(scope="module")
def prediction_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("materializer_prediction")
    write_minimal_arrow_prediction_bundle(root)
    return root


@pytest.fixture(scope="module")
def training_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("materializer_training")
    dataset = build_arrow_training_dataset(build_dummy_dataset("toy", mode="train"), root)
    assert isinstance(dataset.arrow_dataset, ArrowDataset)
    dataset.arrow_dataset.close()
    return root


def test_fresh_materialization_writes_one_bundle_without_identity_sidecars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prediction_template: Path,
) -> None:
    source_root, output_root = tmp_path / "source", tmp_path / "output"
    labels = pd.DataFrame(
        {"candidate_component_key": ["candidate", "unreachable"], "retrieval_rank": [1, 30], "label": [0, 1]}
    ).assign(dataset="toy", query_group_id="q1", query_signature_id="q1", query_view="full")
    bundle = _source_bundle(
        source_root,
        "fresh_source",
        labels=labels,
        classic={"feature_columns": [], "best_params": {}, "retrieval_top_k": 1},
    )

    def keep_rows(*, rows: pd.DataFrame, **_kwargs: Any) -> tuple[pd.DataFrame, dict[str, int]]:
        return rows, {"rows_before": len(rows), "rows_after": len(rows), "rows_removed": 0}

    feature_values = {"retrieval_rank": 1.0, "min_distance": 0.7}
    target = dict(feature_count=2, features=list(feature_values), params={"n_estimators": 1}, metrics={})

    def fake_materialize(
        *, rows: pd.DataFrame, **_kwargs: Any
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray]:
        assert rows["candidate_component_key"].tolist() == ["candidate", "unreachable"]
        features = {name: np.array([value], dtype=np.float32) for name, value in feature_values.items()}
        summary = {"dataset": "toy", "rows": 1, "seconds": 0.0, "mode": "arrow-rust"}
        return features, summary, np.array([1], dtype=np.int64)

    monkeypatch.setattr(promoted_train, "_clean_arrow_rust_structural_rows", keep_rows)
    monkeypatch.setattr(promoted_train, "_build_arrow_rust_dataset_context", lambda **_kwargs: SimpleNamespace())
    monkeypatch.setattr(promoted_train, "_release_arrow_rust_dataset_context", lambda _context: None)
    monkeypatch.setattr(promoted_train, "_materialize_arrow_rust_dataset_rows", fake_materialize)
    dataset_root = source_root / "datasets/toy"
    copy_template(prediction_template, dataset_root)
    with ArrowDataset.open(dataset_root) as arrow_dataset:
        bundle, summaries = promoted_train._materialize_arrow_rust_feature_bundle(  # noqa: SLF001
            source_bundle=bundle,
            output_bundle_root=output_root,
            target=target,
            name_tuples=frozenset(),
            clusterer=SimpleNamespace(),
            n_jobs=1,
            total_ram_bytes=1,
            table_keys=("train_path",),
            max_exemplars=4,
            arrow_datasets={"toy": arrow_dataset},
        )

    output_path = output_root / "features_corrected" / "train.parquet"
    output = pd.read_parquet(output_path)
    assert bundle.root == output_root.resolve()
    assert output["candidate_component_key"].tolist() == ["unreachable"]
    assert output["retrieval_rank"].tolist() == [1]
    assert output["min_distance"].tolist() == pytest.approx([0.7])
    assert summaries[0]["rows"] == 1
    assert summaries[0]["label_filtering"]["retrieval_window"] == {
        "retrieval_top_k": 1,
        "rows_before": 2,
        "rows_after": 1,
        "rows_removed": 1,
    }
    assert list(output_root.rglob("*.materialization.json")) == []


def test_fresh_materialization_rejects_an_existing_output_directory(tmp_path: Path) -> None:
    source_bundle = _source_bundle(tmp_path / "source", "source", classic={})
    output_root = tmp_path / "output"
    output_root.mkdir()
    marker = output_root / "keep.txt"
    marker.write_text("existing output", encoding="utf-8")

    message = re.escape(f"Fresh feature bundle output already exists: {output_root}")
    with pytest.raises(ValueError, match=f"^{message}$"):
        promoted_train._copy_bundle_support_files(source_bundle, output_root)  # noqa: SLF001

    assert marker.read_text(encoding="utf-8") == "existing output"


@pytest.mark.parametrize(
    ("invalid_group", "group_id"),
    [(None, None), ("query_view", "q:full"), ("query_signature_id", "q:initial_only")],
    ids=["valid", "mixed_group_views", "mixed_group_signatures"],
)
def test_materialization_preserves_mixed_query_views_and_source_row_order(
    tmp_path: Path,
    target_payload: dict[str, Any],
    training_template: Path,
    invalid_group: str | None,
    group_id: str | None,
) -> None:
    """Compare interleaved views with separate calls and reject inconsistent query groups."""
    rows = pd.DataFrame(
        [
            ("full", "other", 2),
            ("initial_only", "candidate", 1),
            ("auto", "candidate", 1),
            ("full", "candidate", 1),
            ("auto", "other", 2),
            ("initial_only", "other", 2),
        ],
        columns=pd.Index(["query_view", "candidate_component_key", "retrieval_rank"]),
    )
    rows = rows.assign(
        dataset="toy",
        query_signature_id="0",
        base_group_id="q",
        query_group_id="q:" + rows["query_view"],
        label=rows["candidate_component_key"].eq("candidate").astype(int),
    )
    if invalid_group == "query_view":
        rows.loc[rows["query_view"] == "initial_only", "query_group_id"] = "q:full"
    elif invalid_group == "query_signature_id":
        rows.loc[1, "query_signature_id"] = "3"
    members = pd.DataFrame(
        {"candidate_component_key": ["candidate", "other"], "member_index": [0, 0], "signature_id": ["1", "2"]}
    )
    source = _source_bundle(
        tmp_path / "source", "mixed_views", classic={"retrieval_top_k": 2}, labels=rows, members=members
    )
    source = promoted_train.load_bundle(source.root)
    dataset_root = source.root / "datasets/toy"
    copy_template(training_template, dataset_root)
    clusterer = SimpleNamespace(
        classifier=constant_distance_classifier(0.2, features=1),
        featurizer_info=FeaturizationInfo(["year_diff"]),
        nameless_classifier=None,
        nameless_featurizer_info=None,
        use_default_constraints_as_supervision=True,
    )
    options = dict(name_tuples=frozenset(), clusterer=clusterer, n_jobs=1, total_ram_bytes=100_000_000, max_exemplars=1)
    output_root = tmp_path / "output"
    feature_columns = target_payload["features"]
    materialize_rows = partial(
        promoted_train._materialize_arrow_rust_dataset_rows,  # noqa: SLF001
        target_features=feature_columns,
        retrieval_top_k=2,
        **options,
    )
    with ArrowDataset.open(dataset_root) as arrow_dataset:
        materialize = partial(
            promoted_train._materialize_arrow_rust_feature_bundle,  # noqa: SLF001
            source_bundle=source,
            output_bundle_root=output_root,
            target=target_payload,
            table_keys=("train_path",),
            arrow_datasets={"toy": arrow_dataset},
            **options,
        )
        if group_id is not None:
            with pytest.raises(
                ValueError, match=f"^train_path toy: query group {group_id!r} is not a single query/view$"
            ):
                materialize()
            return
        context = promoted_train._build_arrow_rust_dataset_context(  # noqa: SLF001
            source_bundle=source, dataset_name="toy", arrow_dataset=arrow_dataset
        )
        expected = pd.DataFrame(index=rows.index, columns=feature_columns, dtype=np.float32)
        try:
            for _view, view_rows in rows.groupby("query_view", sort=False):
                features, _summary, selected = materialize_rows(context=context, rows=view_rows)
                assert selected.tolist() == list(range(len(view_rows)))
                expected.loc[view_rows.index] = np.column_stack([features[column] for column in feature_columns])
        finally:
            promoted_train._release_arrow_rust_dataset_context(context)  # noqa: SLF001
        _bundle, summaries = materialize()

    output = pd.read_parquet(output_root / "features_corrected" / "train.parquet")
    identity_columns = ["query_signature_id", "query_group_id", "query_view", "candidate_component_key", "label"]
    pd.testing.assert_frame_equal(output[identity_columns], rows[identity_columns])
    np.testing.assert_array_equal(output[feature_columns].to_numpy(), expected.to_numpy())
    assert summaries[0]["rows"] == len(rows)
    assert sum(summary["rows"] for summary in summaries[0]["datasets"]) == len(rows)


def test_arrow_rust_structural_cleaning_preserves_only_nonself_local_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prediction_template: Path,
) -> None:
    """One real membership table covers self-only, duplicated self, mixed, unrelated, and foreign components."""
    members = {
        "toy block::self": ["q1"],
        "toy block::with_neighbor": ["q1", "n1", "f1"],
        "toy block::other": ["n2"],
        "plain_self": ["q3"],
        "toy block::foreign": ["f1", "f2"],
        "toy block::duplicate_self": ["q5", "q5"],
    }

    member_rows = pd.DataFrame(
        [(component, index, sid) for component, ids in members.items() for index, sid in enumerate(ids)],
        columns=pd.Index(["candidate_component_key", "member_index", "signature_id"]),
    )
    bundle = _source_bundle(tmp_path / "source", "toy", classic={}, members=member_rows)
    rows = pd.DataFrame(
        [
            ("q1", "toy block::self", 1),
            ("q1", "toy block::with_neighbor", 0),
            ("q2", "toy block::other", 1),
            ("q3", "plain_self", 0),
            ("q4", "toy block::foreign", 1),
            ("q5", "toy block::duplicate_self", 0),
        ],
        columns=pd.Index(["query_signature_id", "candidate_component_key", "label"]),
    )
    rows = rows.assign(dataset="toy", query_group_id=rows["query_signature_id"] + ":full")
    monkeypatch.setattr(
        promoted_train,
        "_load_arrow_signature_blocks",
        lambda *_args, **_kwargs: (
            dict.fromkeys(["q1", "q2", "q3", "q4", "q5", "n1", "n2"], "toy block") | {"f1": "foreign", "f2": "foreign"}
        ),
    )
    dataset_root = tmp_path / "datasets" / "toy"
    copy_template(prediction_template, dataset_root)
    with ArrowDataset.open(dataset_root) as arrow_dataset:
        cleaned, summary = _clean_arrow_rust_structural_rows(
            source_bundle=bundle,
            table_key="train_path",
            rows=rows,
            component_membership_cache={},
            arrow_datasets={"toy": arrow_dataset},
        )
    assert cleaned["candidate_component_key"].tolist() == ["toy block::with_neighbor", "toy block::other"]
    expected_summary = {
        "rows_removed": 4,
        "positive_rows_removed": 2,
        "negative_rows_removed": 2,
        "queries_removed": 3,
        "positive_queries_changed_or_removed": 2,
    }
    assert {key: summary[key] for key in expected_summary} == expected_summary


def test_arrow_rust_row_seed_bypass_requires_manifest_seed_membership() -> None:
    rows = pd.DataFrame(
        {
            "query_signature_id": ["q", "q", "unseeded"],
            "candidate_component_key": ["match", "other", "other"],
            "split": ["train", "loo", "loo"],
            "query_in_seed_before_holdout": [0, 1, 1],
            "label": [0, 1, 1],
        }
    )
    mask = _arrow_row_seed_bypass_mask(rows, cluster_seeds_require={"q": "seed", "neighbor": "other_seed"})
    np.testing.assert_array_equal(mask, np.asarray([True, True, False]))


def test_arrow_rust_pair_label_resolution_applies_seed_bypass_without_erasing_disallows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[int], list[int], bool]] = []

    def fake_constraints(
        left: np.ndarray,
        right: np.ndarray,
        *,
        dont_merge_cluster_seeds: bool,
        incremental_dont_use_cluster_seeds: bool,
        num_threads: int,
        featurizer: Any,
        suppress_orcid: bool,
    ) -> np.ndarray:
        assert dont_merge_cluster_seeds is True
        assert num_threads == 2
        assert featurizer == "featurizer"
        assert suppress_orcid is True
        calls.append((left.tolist(), right.tolist(), bool(incremental_dont_use_cluster_seeds)))
        if incremental_dont_use_cluster_seeds:
            return np.asarray([-90_000.0, -90_000.0], dtype=np.float64)
        return np.asarray([np.nan, -100_000.0, -90_000.0], dtype=np.float64)

    monkeypatch.setattr(promoted_train, "get_constraint_labels_index_arrays_rust", fake_constraints)
    batch = LinkerCandidateBatch(
        row_count=3,
        left_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
        right_signature_indices=np.asarray([1, 2, 3], dtype=np.uint32),
        pair_row_indices=np.asarray([0, 1, 2], dtype=np.uint32),
        row_query_signature_indices=np.asarray([0, 0, 0], dtype=np.uint32),
    )

    labels, summary = _resolve_arrow_rust_pair_labels(
        clusterer=SimpleNamespace(use_default_constraints_as_supervision=True),
        batch=batch,
        featurizer="featurizer",
        n_jobs=2,
        pair_seed_bypass=np.asarray([False, True, True]),
    )

    assert calls == [([0, 0, 0], [1, 2, 3], False), ([0, 0], [2, 3], True)]
    np.testing.assert_allclose(labels, [np.nan, -90_000.0, -90_000.0])
    assert summary["constraint_seed_bypass_pair_count"] == 2
    assert summary["constraint_seed_bypass_batch_calls"] == 1
