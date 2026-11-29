from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import s2and.feature_port as feature_port
from s2and.consts import LARGE_INTEGER
from s2and.data import ANDData
from s2and.featurizer import (
    NUM_FEATURES,
    FeaturizationInfo,
    featurize,
    many_pairs_featurize,
    resolve_selection_pairs,
)
from tests.helpers import build_arrow_training_dataset, tiny_name_counts_index

_FULL_FEATURES = [
    "name_similarity",
    "affiliation_similarity",
    "email_similarity",
    "coauthor_similarity",
    "venue_similarity",
    "year_diff",
    "title_similarity",
    "misc_features",
    "name_counts",
    "journal_similarity",
    "advanced_name_similarity",
]


def _dummy_dataset(
    name: str,
    *,
    load_name_counts: bool = True,
    specter_embeddings: Any = None,
) -> ANDData:
    return ANDData(
        "tests/dummy/signatures.json",
        "tests/dummy/papers.json",
        clusters="tests/dummy/clusters.json",
        name=name,
        name_counts_index=tiny_name_counts_index() if load_name_counts else None,
        specter_embeddings=specter_embeddings,
    )


def _arrow_dummy_dataset(tmp_path: Path, name: str, **kwargs: Any) -> ANDData:
    return build_arrow_training_dataset(_dummy_dataset(name, **kwargs), tmp_path)


def test_default_features_are_instance_isolated() -> None:
    first = FeaturizationInfo()
    first.features_to_use.remove("name_similarity")

    second = FeaturizationInfo()
    assert "name_similarity" in second.features_to_use
    assert first.features_to_use is not second.features_to_use


def test_resolve_selection_pairs_never_samples_test_pairs() -> None:
    train_signatures = {"train": ["s1", "s2"]}
    val_signatures = {"val": ["s3", "s4"]}
    test_signatures = {"test": ["s5", "s6"]}
    seen_test_signatures: list[dict[str, list[str]]] = []

    def split_pairs(train, val, test):
        assert train is train_signatures
        assert val is val_signatures
        seen_test_signatures.append(test)
        return [("s1", "s2", 1)], [("s3", "s4", 0)], []

    dataset = SimpleNamespace(
        mode="train",
        train_pairs=None,
        train_blocks=None,
        train_signatures=None,
        split_cluster_signatures=lambda: (train_signatures, val_signatures, test_signatures),
        split_pairs=split_pairs,
    )

    assert resolve_selection_pairs(cast(ANDData, dataset)) == (
        [("s1", "s2", 1)],
        [("s3", "s4", 0)],
    )
    assert seen_test_signatures == [{}]


def test_featurization_info_rejects_unknown_feature_groups() -> None:
    with pytest.raises(ValueError, match="Unknown feature group"):
        FeaturizationInfo(features_to_use=["year_diff", "reference_features"])


def test_json_built_dataset_is_rejected() -> None:
    dataset = _dummy_dataset("dummy_json_rejected", load_name_counts=False)
    featurizer = FeaturizationInfo(features_to_use=["year_diff"])

    with pytest.raises(ValueError, match="Arrow-backed dataset"):
        many_pairs_featurize([("0", "1", 0)], dataset, featurizer, n_jobs=1)
    with pytest.raises(ValueError, match="Arrow-backed dataset"):
        featurize(dataset, featurizer)


def test_malformed_emails_produce_only_missing_features(tmp_path: Path) -> None:
    dataset = _dummy_dataset("dummy_malformed_emails", load_name_counts=False)
    dataset.signatures["0"] = dataset.signatures["0"]._replace(author_info_email="a@b@c")
    dataset.signatures["1"] = dataset.signatures["1"]._replace(author_info_email="ab@c")
    arrow_dataset = build_arrow_training_dataset(dataset, tmp_path)
    featurizer = FeaturizationInfo(features_to_use=["email_similarity"])

    features, _labels, _ = many_pairs_featurize(
        [("0", "1", 0)],
        arrow_dataset,
        featurizer,
        n_jobs=1,
        nan_value=np.nan,
    )

    assert features.shape == (1, 2)
    assert np.isnan(features).all()


def test_concurrent_featurization_uses_each_request_dataset(tmp_path: Path) -> None:
    datasets = []
    for name, year_difference in (("concurrent_first", 5), ("concurrent_second", 20)):
        dataset = _dummy_dataset(name, load_name_counts=False)
        first_paper_id = str(dataset.signatures["0"].paper_id)
        second_paper_id = str(dataset.signatures["1"].paper_id)
        dataset.papers[first_paper_id] = dataset.papers[first_paper_id]._replace(year=2000)
        dataset.papers[second_paper_id] = dataset.papers[second_paper_id]._replace(year=2000 + year_difference)
        datasets.append(build_arrow_training_dataset(dataset, tmp_path / name))
    featurizer = FeaturizationInfo(features_to_use=["year_diff"])

    def featurize_one(dataset: ANDData) -> float:
        features, _labels, _nameless = many_pairs_featurize(
            [("0", "1", 0)],
            dataset,
            featurizer,
            n_jobs=1,
            nan_value=np.nan,
        )
        return float(features[0, 0])

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(featurize_one, datasets[0])
        second_future = executor.submit(featurize_one, datasets[1])

    assert first_future.result() == 5.0
    assert second_future.result() == 20.0


def test_pair_featurization_reads_specter_embeddings(tmp_path: Path) -> None:
    embeddings = (np.asarray([[1.0, 0.0], [1.0, 0.0]]), [53235312, 27077319])
    arrow_dataset = _arrow_dummy_dataset(
        tmp_path, "dummy_numeric_specter_keys", load_name_counts=False, specter_embeddings=embeddings
    )
    featurizer = FeaturizationInfo(features_to_use=["embedding_similarity"])

    features, _labels, _ = many_pairs_featurize(
        [("0", "1", 0)],
        arrow_dataset,
        featurizer,
        n_jobs=1,
        nan_value=np.nan,
    )

    np.testing.assert_array_equal(features, np.asarray([[2.0]]))


def test_delete_training_data_uses_global_coauthor_similarity_index(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = cast(ANDData, SimpleNamespace(name="delete_training_data", mode="train", arrow_dataset=object()))
    featurizer_info = FeaturizationInfo(features_to_use=["coauthor_similarity"])
    coauthor_index = featurizer_info.feature_group_to_index["coauthor_similarity"][1]

    class FakeRustFeaturizer:
        def signature_ids(self) -> list[str]:
            return ["a", "b", "c", "d"]

        def featurize_pairs_matrix_indexed(
            self, pairs: object, selected_indices: object, num_threads: object, nan_value: object
        ) -> np.ndarray:
            del selected_indices, num_threads, nan_value
            rows = np.zeros((len(cast(Any, pairs)), NUM_FEATURES), dtype=np.float64)
            rows[:, coauthor_index] = 1.0
            return rows

    monkeypatch.setattr(feature_port, "_get_rust_feature_data", lambda _dataset: FakeRustFeaturizer())

    features, labels, _nameless = many_pairs_featurize(
        [("a", "b", 0), ("c", "d", 1)],
        dataset,
        featurizer_info,
        n_jobs=1,
        delete_training_data=True,
    )

    assert features.shape == (1, 3)
    np.testing.assert_array_equal(labels, np.asarray([1.0]))


def test_partial_supervision_rows_are_not_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = cast(ANDData, SimpleNamespace(name="partial_only", mode="train", arrow_dataset=object()))

    def unexpected(_dataset: object) -> object:
        raise AssertionError("no pair needs the featurizer")

    monkeypatch.setattr(feature_port, "_get_rust_feature_data", unexpected)
    features, labels, _ = many_pairs_featurize(
        [("a", "b", -1)], dataset, FeaturizationInfo(features_to_use=["year_diff"]), n_jobs=1
    )

    np.testing.assert_array_equal(features, np.asarray([[-float(LARGE_INTEGER)]]))
    np.testing.assert_array_equal(labels, np.asarray([-1.0]))


def test_threaded_featurization_consistency(tmp_path: Path) -> None:
    dataset = _arrow_dummy_dataset(tmp_path, "dummy_thread_consistency")
    featurizer = FeaturizationInfo(features_to_use=_FULL_FEATURES)
    test_pairs = [
        ("3", "0", 0),
        ("3", "1", 0),
        ("3", "2", 0),
        ("0", "1", 1),
        ("3", "2", -1),
    ]

    features_single, labels_single, _ = many_pairs_featurize(test_pairs, dataset, featurizer, n_jobs=1, nan_value=-1)
    features_multi, labels_multi, _ = many_pairs_featurize(test_pairs, dataset, featurizer, n_jobs=2, nan_value=-1)

    assert features_single.shape == (5, len(featurizer.get_feature_names()))
    assert np.any(features_single != -LARGE_INTEGER)
    np.testing.assert_array_equal(features_single[4], np.full(features_single.shape[1], -float(LARGE_INTEGER)))
    np.testing.assert_array_equal(labels_single, [0, 0, 0, 1, -1])
    np.testing.assert_array_equal(features_single, features_multi)
    np.testing.assert_array_equal(labels_single, labels_multi)


def test_many_pairs_featurize_surfaces_rust_initialization_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = cast(ANDData, SimpleNamespace(name="dummy", arrow_dataset=object()))

    def fail_build(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("native init failed")

    monkeypatch.setattr(feature_port, "_get_rust_feature_data", fail_build)

    with pytest.raises(RuntimeError, match="native init failed"):
        many_pairs_featurize([("a", "b", 0)], dataset, FeaturizationInfo(features_to_use=["year_diff"]), n_jobs=1)
