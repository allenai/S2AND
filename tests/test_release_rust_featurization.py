"""Release featurization on provenance-bound Arrow keeps the selected pairs, features and clusters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lightgbm import LGBMClassifier

from s2and.arrow_inputs import ArrowDataset
from s2and.arrow_provenance import ArrowProvenanceError, verify_conversion_provenance
from s2and.arrow_training import build_training_anddata_from_arrow
from s2and.data import ANDData
from s2and.feature_port import (
    build_rust_featurizer_from_arrow_dataset,
    build_verified_rust_featurizer,
    featurize_pairs_with_rust,
)
from s2and.featurizer import (
    DEFAULT_FEATURE_GROUPS,
    DEFAULT_NAMELESS_FEATURE_GROUPS,
    FeaturizationInfo,
    many_pairs_featurize,
    resolve_selection_pairs,
)
from s2and.model import Clusterer, FastCluster
from s2and.name_counts_index import NameCountsIndex
from s2and.name_tuple_artifact import load_name_tuple_artifact
from s2and.production_model import NativeLightGBMBinaryClassifier
from scripts.pairwise import release_pairwise, train_pairwise
from tests.pairwise_release_helpers import (
    convert_release_arrow,
    source_sha256,
    write_pairwise_artifacts,
    write_pairwise_dataset,
)

pytestmark = pytest.mark.tooling

MAIN_INFO = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
NAMELESS_INFO = FeaturizationInfo(features_to_use=list(DEFAULT_NAMELESS_FEATURE_GROUPS))
EPS_GRID = (0.05, 0.5, 0.95)


def _build_release_inputs(tmp_path: Path) -> dict[str, Any]:
    data_dir = tmp_path / "data"
    files = write_pairwise_dataset(data_dir)
    tuple_path, name_counts_path, _orcid = write_pairwise_artifacts(tmp_path)
    arrow_root = tmp_path / "arrow"
    convert_release_arrow(data_dir, "qian", arrow_root, name_counts_path)
    return {
        "data_dir": data_dir,
        "files": files,
        "arrow_root": arrow_root,
        "name_counts_path": name_counts_path,
        "name_tuples": load_name_tuple_artifact(tuple_path).pairs,
    }


@pytest.fixture(scope="module")
def release_inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build the inputs once. A test that changes an input file must use fresh_release_inputs."""
    return _build_release_inputs(tmp_path_factory.mktemp("release"))


@pytest.fixture
def fresh_release_inputs(tmp_path: Path) -> dict[str, Any]:
    return _build_release_inputs(tmp_path)


def _json_dataset(inputs: dict[str, Any], *, selection_only: bool = False, **selection: Any) -> ANDData:
    """Load the fixture as the Python featurizer needs it, or as release selection loads it."""

    files = inputs["files"]
    if not selection:
        selection = {"clusters": str(files["clusters"]), "train_pairs_size": 24, "val_pairs_size": 6}
    features: dict[str, Any] = {
        "specter_embeddings": str(files["specter_embeddings"]),
        "name_counts_index": NameCountsIndex.open(inputs["name_counts_path"]),
        "preprocess": True,
    }
    if selection_only:
        features = {"name_counts_index": None, "preprocess": False}
    return ANDData(
        signatures=str(files["signatures"]),
        papers=str(files["papers"]),
        name="qian",
        mode="train",
        random_seed=1111,
        n_jobs=1,
        name_tuples=inputs["name_tuples"],
        **selection,
        **features,
    )


def _pair_rows(pairs: list[Any]) -> list[tuple[str, str, float]]:
    return [(str(pair[0]), str(pair[1]), float(pair[2])) for pair in pairs]


def _selections(inputs: dict[str, Any], **selection: Any) -> tuple[ANDData, ANDData, list[Any], list[Any]]:
    """Return (reference, selection-only) datasets and their identical train and validation pairs."""

    reference = _json_dataset(inputs, **selection)
    selection_only = _json_dataset(inputs, selection_only=True, **selection)
    train_pairs, val_pairs = resolve_selection_pairs(selection_only)
    expected_train, expected_val = resolve_selection_pairs(reference)
    assert _pair_rows(train_pairs) == _pair_rows(expected_train)
    assert _pair_rows(val_pairs) == _pair_rows(expected_val)
    return reference, selection_only, train_pairs, val_pairs


def _featurizer(
    inputs: dict[str, Any],
    dataset: ANDData,
    arrow_dataset: ArrowDataset,
    signature_ids: set[str],
) -> Any:
    return build_verified_rust_featurizer(
        dataset,
        arrow_dataset,
        signature_ids=signature_ids,
        name_counts_manifest_sha256=NameCountsIndex.open(inputs["name_counts_path"]).manifest_sha256,
        num_threads=1,
    )


def _pair_members(*pair_lists: list[Any]) -> set[str]:
    return {str(pair[index]) for pairs in pair_lists for pair in pairs for index in (0, 1)}


def _block_members(blocks: dict[str, list[str]]) -> set[str]:
    return {signature for signatures in blocks.values() for signature in signatures}


def _open(inputs: dict[str, Any]) -> ArrowDataset:
    return ArrowDataset.open(inputs["arrow_root"] / "qian", require_specter=True, require_name_counts_index=True)


def _arrow_reference(inputs: dict[str, Any], arrow_dataset: ArrowDataset) -> ANDData:
    """The generic Arrow training dataset over the whole conversion, as ``featurize`` callers build it."""
    return build_training_anddata_from_arrow(
        arrow_dataset,
        "qian_reference",
        clusters=str(inputs["files"]["clusters"]),
        train_pairs_size=24,
        val_pairs_size=6,
        random_seed=1111,
        n_jobs=1,
        name_tuples=inputs["name_tuples"],
    )


def _reference_features(pairs: list[Any], dataset: ANDData) -> tuple[Any, ...]:
    """Features from ``many_pairs_featurize`` over the full Arrow featurizer."""
    return many_pairs_featurize(
        pairs,
        dataset,
        MAIN_INFO,
        n_jobs=1,
        nameless_featurizer_info=NAMELESS_INFO,
    )


def _rust_features(pairs: list[Any], featurizer: Any) -> tuple[Any, ...]:
    return featurize_pairs_with_rust(
        featurizer,
        pairs,
        MAIN_INFO,
        nameless_featurizer_info=NAMELESS_INFO,
        n_jobs=1,
        total_ram_bytes=1_000_000_000,
    )


def _assert_features_match(reference: tuple[Any, ...], rust: tuple[Any, ...]) -> None:
    for expected, observed in ((reference[0], rust[0]), (reference[2], rust[2])):
        assert observed.shape == expected.shape
        assert np.array_equal(np.isnan(observed), np.isnan(expected))
        np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(rust[1], reference[1])


def _canonical_partition(clusters: dict[str, list[str]]) -> list[list[str]]:
    return sorted(sorted(str(member) for member in members) for members in clusters.values())


@pytest.mark.parametrize("include_validation", [True, False], ids=["benchmark", "training-only"])
def test_fixed_pair_datasets_featurize_like_the_generic_route(
    release_inputs: dict[str, Any], tmp_path: Path, include_validation: bool
) -> None:
    """Fixed pairs keep identical training features when augmentation skips validation."""

    signature_ids = sorted(json.loads(release_inputs["files"]["signatures"].read_text(encoding="utf-8")))
    split_files = {}
    for split, offset in (("train", 0), ("val", 20)):
        rows = ["signature_id_1,signature_id_2,label"] + [
            f"{signature_ids[offset + index]},{signature_ids[offset + index + 1]},{index % 2}"
            for index in range(0, 18, 2)
        ]
        path = tmp_path / f"{split}_pairs.csv"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        split_files[split] = str(path)
    reference, dataset, train_pairs, val_pairs = _selections(
        release_inputs, clusters=None, train_pairs=split_files["train"], val_pairs=split_files["val"]
    )
    assert isinstance(train_pairs[0], np.record)
    index_digest = reference.name_counts_manifest_sha256
    assert index_digest is not None

    with _open(release_inputs) as arrow_dataset:
        train, val = train_pairwise._featurize_selection(
            dataset,
            arrow_dataset,
            MAIN_INFO,
            name_counts_manifest_sha256=index_digest,
            n_jobs=1,
            nameless_featurizer_info=NAMELESS_INFO,
            total_ram_bytes=None,
            include_validation=include_validation,
        )
        arrow_reference = _arrow_reference(release_inputs, arrow_dataset)
        _assert_features_match(_reference_features(train_pairs, arrow_reference), train)
        if include_validation:
            assert val is not None
            _assert_features_match(_reference_features(val_pairs, arrow_reference), val)
        else:
            assert val is None


def test_unknowns_leave_supervised_pairs_but_retain_dataset_and_features(
    release_inputs: dict[str, Any],
) -> None:
    reference, dataset, train_pairs, val_pairs = _selections(release_inputs)
    unknown = frozenset({str(train_pairs[0][0]), str(val_pairs[0][1])})
    expected = [
        [pair for pair in pairs if str(pair[0]) not in unknown and str(pair[1]) not in unknown]
        for pairs in (train_pairs, val_pairs)
    ]
    original_blocks = dataset.get_blocks()
    index_digest = reference.name_counts_manifest_sha256
    assert index_digest is not None
    with _open(release_inputs) as arrow_dataset:

        def featurize(excluded: frozenset[str]):
            return train_pairwise._featurize_selection(
                dataset,
                arrow_dataset,
                MAIN_INFO,
                name_counts_manifest_sha256=index_digest,
                n_jobs=1,
                nameless_featurizer_info=NAMELESS_INFO,
                total_ram_bytes=None,
                unknown_signature_ids=excluded,
            )

        observed = featurize(unknown)
        arrow_reference = _arrow_reference(release_inputs, arrow_dataset)
        empty = _reference_features([], arrow_reference)
        for arrays in featurize(frozenset(dataset.signatures)):
            _assert_features_match(empty, arrays)
        for pairs, arrays in zip(expected, observed, strict=True):
            _assert_features_match(_reference_features(pairs, arrow_reference), arrays)
    assert dataset.get_blocks() == original_blocks
    assert unknown <= set(dataset.signatures)


def test_unknown_signature_retains_its_effect_on_cluster_predictions(release_inputs: dict[str, Any]) -> None:
    dataset = _json_dataset(release_inputs, selection_only=True)
    first, unknown, second = next(iter(dataset.get_blocks().values()))[:3]
    classifier = LGBMClassifier(n_estimators=1, n_jobs=1, verbosity=-1).fit(
        np.zeros((2, len(MAIN_INFO.selected_feature_indices()))),
        [0, 1],
    )
    clusterer = Clusterer(
        MAIN_INFO,
        classifier,
        cluster_model=FastCluster(linkage="average", eps=0.5),
        n_jobs=1,
        use_default_constraints_as_supervision=False,
    )
    predictions, _ = clusterer.predict(
        {"block": [first, unknown, second]},
        dataset,
        dists={"block": np.array([0.1, 0.8, 0.1])},
    )
    assert _canonical_partition(predictions) == [sorted([first, unknown, second])]
    score = release_pairwise._b3_report(
        {"a": [first, unknown], "b": [second]},
        predictions,
        frozenset({unknown}),
    )
    assert score == {"precision": 0.5, "recall": 1.0, "f1": pytest.approx(2 / 3, abs=1e-12), "signature_count": 2}
    without_unknown, _ = clusterer.predict(
        {"block": [first, second]},
        dataset,
        dists={"block": np.array([0.8])},
    )
    assert len(without_unknown) == 2


def test_rust_training_features_and_cluster_partitions_match_the_generic_route(
    release_inputs: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Release clustering (selection-only dataset, subset featurizer) partitions like the generic Arrow route."""

    reference, dataset, train_pairs, val_pairs = _selections(release_inputs)
    assert len(train_pairs) == 24 and len(val_pairs) == 6
    index_digest = reference.name_counts_manifest_sha256
    assert index_digest is not None
    with _open(release_inputs) as arrow_dataset:
        arrow_reference = _arrow_reference(release_inputs, arrow_dataset)
        reference_train = _reference_features(train_pairs, arrow_reference)
        features, labels, nameless_features = reference_train
        classifiers = []
        for index, matrix in enumerate((features, nameless_features)):
            model = LGBMClassifier(
                n_estimators=25, num_leaves=5, min_child_samples=2, random_state=0, n_jobs=1, verbose=-1
            ).fit(matrix, labels)
            path = tmp_path / f"model_{index}.txt"
            model.booster_.save_model(str(path))
            classifiers.append(NativeLightGBMBinaryClassifier(path, n_jobs=1))
        clusterer = Clusterer(
            MAIN_INFO,
            classifiers[0],
            cluster_model=FastCluster(linkage="average", eps=0.5),
            n_jobs=1,
            nameless_classifier=classifiers[1],
            nameless_featurizer_info=NAMELESS_INFO,
            use_default_constraints_as_supervision=True,
            dont_merge_cluster_seeds=True,
        )
        clusterer.feature_contract = {
            "name_counts_manifest_sha256": index_digest,
            "name_counts_last_first_initial_semantics": "initial_char",
        }
        blocks = clusterer.filter_blocks(dataset.get_blocks())
        assert blocks == clusterer.filter_blocks(reference.get_blocks())
        assert dataset.split_cluster_signatures() == reference.split_cluster_signatures()

        reference_distances = clusterer.make_distance_matrices(blocks, arrow_reference)
        featurizer = _featurizer(release_inputs, dataset, arrow_dataset, _pair_members(train_pairs, val_pairs))
        assert len(featurizer.signature_ids()) < len(dataset.signatures)
        _assert_features_match(reference_train, _rust_features(train_pairs, featurizer))
        _assert_features_match(_reference_features(val_pairs, arrow_reference), _rust_features(val_pairs, featurizer))
        # Missing features reach LightGBM as NaN; nothing replaces them.
        assert np.isnan(_rust_features(train_pairs, featurizer)[0]).any()

        features, labels, nameless = _rust_features([], featurizer)
        assert features.shape == (0, len(MAIN_INFO.selected_feature_indices()))
        assert labels.shape == (0,)
        assert nameless is not None and nameless.shape == (0, len(NAMELESS_INFO.selected_feature_indices()))
        with pytest.raises(ValueError, match="partial-supervision"):
            _rust_features([(train_pairs[0][0], train_pairs[0][1], -1)], featurizer)

        seeded = _featurizer(release_inputs, dataset, arrow_dataset, _block_members(blocks)).with_cluster_seeds(
            dataset.cluster_seeds_require, dataset.cluster_seeds_disallow
        )
        rust_distances = clusterer.make_distance_matrices_from_rust_featurizer(blocks, seeded)
        for block_key in blocks:
            np.testing.assert_allclose(rust_distances[block_key], reference_distances[block_key], rtol=0.0, atol=1e-12)

        for eps in EPS_GRID:
            clusterer.cluster_model.eps = eps
            fused, _ = clusterer.predict(blocks, arrow_reference)
            from_reference, _ = clusterer.predict(blocks, arrow_reference, dists=reference_distances)
            from_rust, _ = clusterer.predict(blocks, dataset, dists=rust_distances)
            assert (
                _canonical_partition(from_rust) == _canonical_partition(from_reference) == _canonical_partition(fused)
            ), eps


def test_subset_featurizer_matches_a_full_build_bit_for_bit(release_inputs: dict[str, Any], tmp_path: Path) -> None:
    dataset = _json_dataset(release_inputs)
    index_digest = dataset.name_counts_manifest_sha256
    assert index_digest is not None
    blocks = dict(sorted(dataset.get_blocks().items()))
    first_key, second_key = list(blocks)[:2]
    block = {first_key: blocks[first_key]}
    inside, outside = blocks[first_key], blocks[second_key]
    # Seeds that also name signatures the subset featurizer never builds.
    require = {inside[0]: 0, inside[1]: 0, outside[0]: 0, outside[1]: 1}
    disallow = {(inside[2], inside[3]), (inside[0], outside[2])}
    pairs = [(inside[0], inside[1], 1), (inside[0], inside[2], 0), (inside[2], inside[3], 0)]

    with _open(release_inputs) as arrow_dataset:
        full = build_rust_featurizer_from_arrow_dataset(arrow_dataset, name_tuples=dataset.name_tuples, num_threads=1)
        model = LGBMClassifier(
            n_estimators=5, num_leaves=3, min_child_samples=1, random_state=0, n_jobs=1, verbose=-1
        ).fit(np.nan_to_num(_rust_features(pairs, full)[0]), [1, 0, 0])
        path = tmp_path / "model.txt"
        model.booster_.save_model(str(path))
        clusterer = Clusterer(
            MAIN_INFO,
            NativeLightGBMBinaryClassifier(path, n_jobs=1),
            cluster_model=FastCluster(linkage="average", eps=0.5),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
            dont_merge_cluster_seeds=True,
        )
        clusterer.feature_contract = {
            "name_counts_manifest_sha256": index_digest,
            "name_counts_last_first_initial_semantics": "initial_char",
        }
        subset = _featurizer(release_inputs, dataset, arrow_dataset, set(inside))
        assert len(subset.signature_ids()) == len(inside) < len(full.signature_ids())
        for expected, observed in zip(_rust_features(pairs, full), _rust_features(pairs, subset), strict=True):
            np.testing.assert_array_equal(np.asarray(observed).view(np.uint64), np.asarray(expected).view(np.uint64))
        distances = [
            clusterer.make_distance_matrices_from_rust_featurizer(
                block, featurizer.with_cluster_seeds(require, disallow)
            )[first_key]
            for featurizer in (full, subset)
        ]
    np.testing.assert_array_equal(distances[1].view(np.uint64), distances[0].view(np.uint64))


def test_provenance_rejects_other_sources_and_tables_that_differ_from_the_recorded_conversion(
    fresh_release_inputs: dict[str, Any],
) -> None:
    dataset_dir = fresh_release_inputs["arrow_root"] / "qian"
    expected = source_sha256(fresh_release_inputs["files"])
    verify_conversion_provenance(dataset_dir, expected_source_sha256=expected)
    with pytest.raises(ArrowProvenanceError, match="converted from a different signatures source"):
        verify_conversion_provenance(dataset_dir, expected_source_sha256={**expected, "signatures": "f" * 64})

    record_path = dataset_dir / "conversion_provenance.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["arrow_files"]["papers"] = "0" * 64
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ArrowProvenanceError, match="tables differ from the conversion"):
        verify_conversion_provenance(dataset_dir, expected_source_sha256=expected)

    record_path.unlink()
    with pytest.raises(ArrowProvenanceError, match="has no conversion provenance record"):
        verify_conversion_provenance(dataset_dir, expected_source_sha256=expected)


def test_verified_featurizer_rejects_mismatched_counts_and_signatures(release_inputs: dict[str, Any]) -> None:
    dataset = _json_dataset(release_inputs, selection_only=True)
    with _open(release_inputs) as arrow_dataset:
        members = set(list(dataset.signatures)[:4])
        with pytest.raises(ValueError, match="'qian' uses the wrong name-count index"):
            build_verified_rust_featurizer(
                dataset, arrow_dataset, signature_ids=members, name_counts_manifest_sha256="0" * 64, num_threads=1
            )
        extra = next(iter(dataset.signatures.values()))
        dataset.signatures["not-in-arrow"] = extra._replace(signature_id="not-in-arrow")
        # The full-set check still runs when only a subset is built.
        with pytest.raises(ValueError, match="Arrow signatures for 'qian' differ from its JSON signatures"):
            _featurizer(release_inputs, dataset, arrow_dataset, members)
