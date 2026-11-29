"""Rust pair features and hard constraints reproduce the frozen Python reference values.

The retired Python featurizer computed ``tests/fixtures/python_reference/expected.npz`` on public
benchmark records plus hand-built name-rule edge cases. This test converts the same records with
the production converter and requires the Rust featurizer to match: floats within 1e-6, exact NaN
masks, exact constraint values.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from s2and.arrow_inputs import ArrowDataset
from s2and.consts import CLUSTER_SEEDS_LOOKUP
from s2and.feature_port import build_rust_featurizer_from_arrow_dataset, featurize_pairs_with_rust
from s2and.featurizer import DEFAULT_FEATURE_GROUPS, DEFAULT_NAMELESS_FEATURE_GROUPS, FeaturizationInfo
from tests.python_reference_helpers import (
    CONSTRAINT_FLAGS,
    HIGH,
    LOW,
    REFERENCE_DIR,
    VARIANTS,
    convert_reference_arrow,
    read_reference_source,
    seed_constraints,
    write_reference_name_counts,
)


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    work = tmp_path_factory.mktemp("python_reference")
    index_path = write_reference_name_counts(REFERENCE_DIR, work / "counts")
    source = read_reference_source()
    return {
        "arrow_dir": convert_reference_arrow(REFERENCE_DIR, work, index_path),
        "pairs": source["pairs"],
        "seeds": seed_constraints(source["seeds"]),
        "expected": dict(np.load(REFERENCE_DIR / "expected.npz")),
    }


def _infos(legacy_years: bool) -> tuple[FeaturizationInfo, FeaturizationInfo]:
    main = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
    nameless = FeaturizationInfo(features_to_use=list(DEFAULT_NAMELESS_FEATURE_GROUPS))
    main.legacy_paper_years = legacy_years
    nameless.legacy_paper_years = legacy_years
    return main, nameless


def _assert_matches(label: str, expected: np.ndarray, observed: np.ndarray, *, atol: float) -> None:
    assert observed.shape == expected.shape, label
    np.testing.assert_array_equal(np.isnan(observed), np.isnan(expected), err_msg=f"{label}: NaN mask")
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=atol, equal_nan=True, err_msg=label)


def test_reference_columns_match_current_schema(reference: dict[str, Any]) -> None:
    main, nameless = _infos(False)
    assert reference["expected"]["main_columns"].tolist() == main.get_feature_names()
    assert reference["expected"]["nameless_columns"].tolist() == nameless.get_feature_names()


@pytest.mark.parametrize(("tag", "use_orcid_id", "legacy_years"), VARIANTS)
def test_rust_reproduces_python_reference(
    reference: dict[str, Any], tag: str, use_orcid_id: bool, legacy_years: bool
) -> None:
    expected = reference["expected"]
    pairs = reference["pairs"]
    require, disallow = reference["seeds"]
    main, nameless = _infos(legacy_years)
    with ArrowDataset.open(reference["arrow_dir"], require_specter=True, require_name_counts_index=True) as arrow:
        featurizer = build_rust_featurizer_from_arrow_dataset(
            arrow,
            name_tuples=None,
            cluster_seed_require_value=float(CLUSTER_SEEDS_LOOKUP["require"]),
            cluster_seed_disallow_value=float(CLUSTER_SEEDS_LOOKUP["disallow"]),
            num_threads=2,
            use_orcid_id=use_orcid_id,
        )
        features, _labels, nameless_features = featurize_pairs_with_rust(
            featurizer,
            [(left, right, 0) for left, right in pairs],
            main,
            nameless_featurizer_info=nameless,
            n_jobs=2,
            nan_value=np.nan,
            total_ram_bytes=1_000_000_000,
        )
        _assert_matches(f"{tag} main", expected[f"{tag}__main"], features, atol=1e-6)
        assert nameless_features is not None
        _assert_matches(f"{tag} nameless", expected[f"{tag}__nameless"], nameless_features, atol=1e-6)

        seeded = featurizer.with_cluster_seeds(require, disallow)
        index = {str(signature_id): position for position, signature_id in enumerate(seeded.signature_ids())}
        indexed = [(index[left], index[right]) for left, right in pairs]
        for flags in CONSTRAINT_FLAGS:
            values = seeded.get_constraints_matrix_indexed(
                indexed,
                LOW,
                HIGH,
                flags["dont_merge_cluster_seeds"],
                flags["incremental_dont_use_cluster_seeds"],
                2,
                suppress_orcid=flags["suppress_orcid"],
            )
            observed = np.asarray([np.nan if value is None else value for value in values], dtype=np.float64)
            key = json.dumps(flags, sort_keys=True)
            _assert_matches(f"{tag} constraints {key}", expected[f"{tag}__constraints__{key}"], observed, atol=0.0)
        featurizer.release()


def test_many_pairs_featurize_keeps_rows_aligned_around_partial_supervision(reference: dict[str, Any]) -> None:
    """The public wrapper skips negative-label rows without shifting the computed rows."""

    from s2and.arrow_training import build_training_anddata_from_arrow
    from s2and.consts import LARGE_INTEGER
    from s2and.featurizer import many_pairs_featurize

    rows: list[tuple[str, str, float]] = []
    source_index: dict[int, int] = {}
    for pair_index, (left, right) in enumerate(reference["pairs"][:300]):
        if pair_index % 7 == 3:
            rows.append((left, right, -1.0))
        source_index[len(rows)] = pair_index
        rows.append((left, right, float(pair_index % 2)))
    main, nameless = _infos(False)
    with ArrowDataset.open(reference["arrow_dir"], require_specter=True, require_name_counts_index=True) as arrow:
        # Training datasets need clusters; one per signature is enough for featurization.
        signature_ids = read_reference_source()["signatures"]
        clusters = {
            f"c-{sid}": {"cluster_id": f"c-{sid}", "signature_ids": [sid], "model_version": -1} for sid in signature_ids
        }
        dataset = build_training_anddata_from_arrow(arrow, "python_reference", clusters=clusters, n_jobs=1)
        features, labels, nameless_features = many_pairs_featurize(
            rows, dataset, main, n_jobs=2, nameless_featurizer_info=nameless, nan_value=np.nan
        )
    np.testing.assert_array_equal(labels, [row[2] for row in rows])
    computed = sorted(source_index)
    skipped = [position for position, row in enumerate(rows) if row[2] < 0]
    expected_rows = [source_index[position] for position in computed]
    _assert_matches("wrapper main", reference["expected"]["orcid__main"][expected_rows], features[computed], atol=1e-6)
    assert nameless_features is not None
    _assert_matches(
        "wrapper nameless",
        reference["expected"]["orcid__nameless"][expected_rows],
        nameless_features[computed],
        atol=1e-6,
    )
    assert skipped and np.all(features[skipped] == -float(LARGE_INTEGER))


def test_reference_fixture_exercises_every_column_and_seed_rule(reference: dict[str, Any]) -> None:
    """Guard the fixture's coverage so a regenerated fixture cannot silently thin out."""

    main = reference["expected"]["orcid__main"]
    for column, name in enumerate(reference["expected"]["main_columns"].tolist()):
        present = main[:, column][~np.isnan(main[:, column])]
        assert len(np.unique(present)) >= 2, name
    seeded = reference["expected"][f"orcid__constraints__{json.dumps(CONSTRAINT_FLAGS[0], sort_keys=True)}"]
    assert (seeded == float(CLUSTER_SEEDS_LOOKUP["require"])).sum() >= 20
    assert (seeded == float(CLUSTER_SEEDS_LOOKUP["disallow"])).sum() >= 20
    assert (seeded == HIGH).sum() >= 100
