"""Fixed-pair ingestion preserves named identities through featurization."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from s2and.data import ANDData
from s2and.featurizer import FeaturizationInfo, many_pairs_featurize, resolve_selection_pairs
from tests.helpers import build_arrow_training_dataset


def test_reordered_fixed_pair_csv_preserves_splits_features_and_labels(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    train_path.write_text("label,signature_id_1,signature_id_2\nYES,2,0\n", encoding="utf-8")
    val_path = tmp_path / "val.csv"
    val_path.write_text("signature_id_2,label,signature_id_1\n4,NO,3\n", encoding="utf-8")
    test_path = tmp_path / "test.csv"
    test_path.write_text("signature_id_1,label,signature_id_2\n5,YES,6\n", encoding="utf-8")
    dataset = ANDData(
        signatures="tests/dummy/signatures.json",
        papers="tests/dummy/papers.json",
        name="fixed_pair_csv_order",
        mode="train",
        train_pairs=str(train_path),
        val_pairs=str(val_path),
        test_pairs=str(test_path),
        name_counts_index=None,
        name_tuples=set(),
        n_jobs=1,
    )

    train, val = resolve_selection_pairs(dataset)
    all_splits = dataset.fixed_pairs()
    assert train == all_splits[0]
    assert val == all_splits[1]
    assert [[(str(left), str(right), int(label)) for left, right, label in split] for split in all_splits] == [
        [("2", "0", 1)],
        [("3", "4", 0)],
        [("5", "6", 1)],
    ]

    info = FeaturizationInfo()
    arrow_backed = build_arrow_training_dataset(dataset, tmp_path / "arrow", name_counts="empty")
    observed_features, observed_labels, _ = many_pairs_featurize(train, arrow_backed, info, n_jobs=1)
    expected_features, expected_labels, _ = many_pairs_featurize([("2", "0", 1)], arrow_backed, info, n_jobs=1)
    np.testing.assert_array_equal(observed_features, expected_features)
    np.testing.assert_array_equal(observed_labels, expected_labels)
    assert observed_labels.tolist() == [1.0]
    assert observed_features[0, info.get_feature_names().index("year_diff")] == 2.0


def test_legacy_fixed_pair_headers_preserve_automatic_validation_split() -> None:
    left_column = "pairs1"
    rows = [(f"left-{index}", f"right-{index}", index % 2) for index in range(20)]
    frame = pd.DataFrame(rows, columns=pd.Index([left_column, "pair2", "label"]))
    frame["dataset_name"] = "fixture"
    dataset = ANDData(
        signatures={},
        papers={},
        name="legacy_fixed_pair_headers",
        mode="train",
        train_pairs=frame[["label", "dataset_name", "pair2", left_column]],
        test_pairs=pd.DataFrame([("YES", "test-left", "test-right")], columns=pd.Index(["label", "pair1", "pair2"])),
        name_counts_index=None,
        name_tuples=set(),
        preprocess=False,
        random_seed=1111,
    )

    train, val = dataset.fixed_train_val_pairs()
    assert train and val
    assert {tuple(pair) for pair in train + val} == set(rows)
    full_train, full_val, test = dataset.fixed_pairs()
    assert train == full_train
    assert val == full_val
    assert [tuple(pair) for pair in test] == [("test-left", "test-right", 1)]


@pytest.mark.parametrize(
    "columns",
    [
        ["left", "right", "label"],
        ["signature_id_1", "signature_id_2", "pair1", "pair2", "label"],
        ["signature_id_1", "signature_id_2", "label", "label"],
    ],
    ids=["unnamed-identities", "ambiguous-identities", "duplicate-label"],
)
def test_fixed_pairs_reject_ambiguous_or_missing_named_columns(columns: list[str]) -> None:
    dataset = ANDData(
        signatures={},
        papers={},
        name="invalid_fixed_pair_columns",
        mode="train",
        train_pairs=pd.DataFrame([["YES"] * len(columns)], columns=pd.Index(columns)),
        name_counts_index=None,
        name_tuples=set(),
        preprocess=False,
    )

    with pytest.raises(ValueError, match="fixed-pair columns in train"):
        dataset.fixed_train_val_pairs()


def test_split_membership_check_reads_text_identifiers(tmp_path: Path) -> None:
    """The split guard reads the IDs that training reads: "001" stays text and "NA" stays present."""
    from s2and.production_training_contract import ModelDataset
    from scripts.common.plan_datasets import development_split_members

    header = "signature_id_1,signature_id_2,label\n"
    (tmp_path / "train_pairs.csv").write_text(header + "001,NA,1\n002,003,0\n", encoding="utf-8")
    (tmp_path / "val_pairs.csv").write_text(header + "004,None,1\n", encoding="utf-8")
    dataset = ModelDataset(
        files={role: tmp_path / f"{role}.csv" for role in ("train_pairs", "val_pairs", "heldout_pairs")}
        | {"arrow": tmp_path},
        sha256={},
    )

    training, validation = development_split_members("source", dataset, random_seed=0)

    assert training == {"001", "NA", "002", "003"}
    assert validation == {"004", "None"}


def test_medline_pair_splits_read_text_identifiers_and_split_by_seed(tmp_path: Path) -> None:
    """Preparation and finalization share one seeded Medline split over text IDs."""
    from scripts.pairwise._pairwise_augmentation import medline_pair_splits

    header = "signature_id_1,signature_id_2,label\n"
    train_rows = "001,NA,1\n002,003,0\n006,NULL,1\n"
    (tmp_path / "train_pairs.csv").write_text(header + train_rows, encoding="utf-8")
    (tmp_path / "test_pairs.csv").write_text(header + "005,nan,0\n", encoding="utf-8")

    # Seed 4 draws the mask [False, True, False], so train and validation are both nonempty.
    splits = medline_pair_splits(tmp_path, seed=4)

    rows = {split: [tuple(row) for row in frame.itertuples(index=False, name=None)] for split, frame in splits.items()}
    assert rows == {
        "train": [("002", "003", 0)],
        "val": [("001", "NA", 1), ("006", "NULL", 1)],
        "test": [("005", "nan", 0)],
    }
