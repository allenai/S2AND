"""Check the close-pair bonus of average linkage: heights, cuts, hard negatives, and input ownership."""

import numpy as np
import pytest
from fastcluster import linkage

from s2and import model_pairwise
from s2and.consts import HARD_LINKAGE_DISTANCE, LARGE_DISTANCE
from s2and.model_pairwise import FastCluster, constrained_linkage, cut_linkage
from s2and.runtime import load_s2and_rust_extension
from tests.helpers import condensed_from_square

BONUS, CLOSE = 8.0, 0.05


def _two_groups(cross: list[float]) -> np.ndarray:
    """Condensed distances of two tight groups of three, with the given nine cross distances."""
    square = np.full((6, 6), 0.01)
    square[:3, 3:] = np.asarray(cross).reshape(3, 3)
    square[3:, :3] = square[:3, 3:].T
    np.fill_diagonal(square, 0.0)
    return condensed_from_square(square)


def test_bonus_merges_clusters_that_few_close_pairs_link() -> None:
    # Two of nine cross pairs are near certain; the plain average 0.547 stays above EPS 0.53.
    distances = _two_groups([0.01, 0.01, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])

    original = distances.copy()
    plain = FastCluster(eps=0.53).fit(distances).labels_
    with_bonus = (
        FastCluster(eps=0.41, preserve_input=True, close_pair_bonus=BONUS, close_pair_distance=CLOSE)
        .fit(distances)
        .labels_
    )

    assert len(set(plain)) == 2
    assert len(set(with_bonus)) == 1
    np.testing.assert_array_equal(distances, original)


def test_lower_eps_with_bonus_keeps_clusters_without_close_pairs_apart() -> None:
    # No cross pair is close; the plain average 0.45 merges at 0.53 but not at the lower EPS.
    distances = _two_groups([0.45] * 9)

    plain = FastCluster(eps=0.53).fit(distances).labels_
    with_bonus = FastCluster(eps=0.41, close_pair_bonus=BONUS, close_pair_distance=CLOSE).fit(distances).labels_

    assert len(set(plain)) == 1
    assert len(set(with_bonus)) == 2


def test_tree_heights_are_average_minus_bonus_times_close_share() -> None:
    rng = np.random.default_rng(0)
    # A bimodal mix, as the pair model gives: some near-certain pairs, the rest spread out.
    distances = np.where(rng.random(40 * 39 // 2) < 0.2, rng.uniform(0, 0.04, 780), rng.uniform(0.2, 1.0, 780))

    tree = constrained_linkage(
        distances, "average", preserve_input=True, close_pair_bonus=BONUS, close_pair_distance=CLOSE
    )
    reference = linkage(distances + BONUS * (distances >= CLOSE), "average")

    assert np.array_equal(tree[:, :2], reference[:, :2])
    assert np.allclose(tree[:, 2], np.maximum(reference[:, 2] - BONUS, 0.0), atol=1e-12)
    for eps in (0.0, 0.41, 0.9):
        cut = cut_linkage(tree, eps)
        expected = cut_linkage(reference, eps + BONUS)
        assert np.array_equal(cut, expected)


def test_hard_negative_still_separates_clusters_that_close_pairs_link() -> None:
    cross = [0.01] * 8 + [LARGE_DISTANCE]
    distances = _two_groups(cross)

    labels = FastCluster(eps=0.41, close_pair_bonus=BONUS, close_pair_distance=CLOSE).fit(distances).labels_

    assert len(set(labels)) == 2


def test_soft_sentinel_above_one_is_not_treated_as_close() -> None:
    # Points 0 and 1 are close; point 2 sits at a soft distance between 1 and the bonus.
    distances = np.asarray([0.01, 5.0, 5.0])

    tree = constrained_linkage(
        distances, "average", preserve_input=True, close_pair_bonus=BONUS, close_pair_distance=CLOSE
    )

    # Without the shift of sentinels, this height would fall to zero and merge at every EPS.
    assert tree[-1, 2] == pytest.approx(5.0)
    assert len(set(cut_linkage(tree, 0.9))) == 2


def test_read_only_input_is_copied() -> None:
    distances = _two_groups([0.01, 0.01, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    distances.setflags(write=False)

    model = FastCluster(eps=0.41, preserve_input=False, close_pair_bonus=BONUS, close_pair_distance=CLOSE)

    assert len(set(model.fit(distances).labels_)) == 1


@pytest.mark.parametrize("bonus", [0.0, BONUS])
def test_native_transform_produces_the_same_linkage_bits(monkeypatch: pytest.MonkeyPatch, bonus: float) -> None:
    transform = load_s2and_rust_extension().RustFeaturizer._transform_linkage_distances
    monkeypatch.setattr(model_pairwise, "_HARD_NEGATIVE_SCAN_CHUNK", 8)
    distances = _two_groups(
        [
            np.nextafter(CLOSE, 0),
            CLOSE,
            np.nextafter(CLOSE, 1),
            LARGE_DISTANCE,
            np.nextafter(LARGE_DISTANCE, 0),
            np.nextafter(LARGE_DISTANCE, np.inf),
            HARD_LINKAGE_DISTANCE,
            0.6,
            0.3,
        ]
    )
    expected = constrained_linkage(
        distances, "average", preserve_input=True, close_pair_bonus=bonus, close_pair_distance=CLOSE
    )
    expected_distances = distances.copy()
    if bonus > 0:
        expected_distances[distances >= CLOSE] += bonus
    expected_distances[distances == LARGE_DISTANCE] = HARD_LINKAGE_DISTANCE

    native_calls = 0

    def native(values: np.ndarray, sentinel: float, barrier: float, amount: float, cutoff: float) -> None:
        nonlocal native_calls
        native_calls += 1
        transform(values, sentinel, barrier, amount, cutoff)
        np.testing.assert_array_equal(values.view(np.uint64), expected_distances.view(np.uint64))

    token = model_pairwise._NATIVE_LINKAGE_TRANSFORM.set(native)
    try:
        actual = constrained_linkage(
            distances.copy(), "average", preserve_input=False, close_pair_bonus=bonus, close_pair_distance=CLOSE
        )
    finally:
        model_pairwise._NATIVE_LINKAGE_TRANSFORM.reset(token)
    assert native_calls == 1
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"linkage": "single", "close_pair_bonus": 1.0, "close_pair_distance": 0.05}, "requires average linkage"),
        ({"close_pair_bonus": 1.0, "close_pair_distance": 1.5}, "must be within"),
        # A bonus near the hard-negative barrier would cancel it, so the bonus has a cap.
        ({"close_pair_bonus": 1e12, "close_pair_distance": 0.05}, "must be within"),
        ({"close_pair_bonus": 1.0, "close_pair_distance": 0.0}, "positive with a bonus"),
    ],
)
def test_invalid_settings_are_rejected(params: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FastCluster(**params).fit(_two_groups([0.5] * 9))


def _fake_sig(first: str, middle: str = "", last: str = "Yu", *, first_normalized: str | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(
        author_info_first=first,
        author_info_middle=middle,
        author_info_last=last,
        author_info_first_normalized=first_normalized,
    )


def _fake_dataset(signatures: dict):
    from types import SimpleNamespace

    return SimpleNamespace(
        signatures=signatures,
        cluster_seeds_require={},
        cluster_seeds_disallow=set(),
        altered_cluster_signatures=[],
        mode="inference",
    )


def _bonus_clusterer(*, corrections: bool = True, features_to_use: list[str] | None = None):
    from s2and.featurizer import FeaturizationInfo
    from s2and.model import Clusterer

    info = FeaturizationInfo() if features_to_use is None else FeaturizationInfo(features_to_use=features_to_use)
    clusterer = Clusterer(
        featurizer_info=info,
        classifier=None,
        cluster_model=FastCluster(
            linkage="average",
            eps=0.41,
            preserve_input=True,
            close_pair_bonus=BONUS,
            close_pair_distance=CLOSE,
        ),
        use_default_constraints_as_supervision=False,
    )
    if not corrections:
        clusterer.name_conflict_repair_max_distance = None
        clusterer.year_gap_split = False
        clusterer.orcid_spelling_split = False
    return clusterer


def test_empty_first_block_disables_close_pair_bonus_in_predict_and_eps_grid() -> None:
    distances = _two_groups([0.01, 0.01, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    sig_ids = [f"s{i}" for i in range(6)]
    clusterer = _bonus_clusterer(corrections=False)

    # Empty and punctuation-only raw first names canonicalize to "".
    empty_ds = _fake_dataset({sid: _fake_sig("†" if i == 0 else "") for i, sid in enumerate(sig_ids)})
    normal_ds = _fake_dataset(
        {sid: _fake_sig("J" if i % 2 == 0 else "John", last="Smith") for i, sid in enumerate(sig_ids)}
    )

    empty_labels = clusterer._cluster_one_block(sig_ids, distances.copy(), None, empty_ds, {})
    normal_labels = clusterer._cluster_one_block(sig_ids, distances.copy(), None, normal_ds, {})
    override_labels = clusterer._cluster_one_block(
        sig_ids,
        distances.copy(),
        {"close_pair_bonus": BONUS, "close_pair_distance": CLOSE},
        empty_ds,
        {},
    )
    assert len(set(empty_labels)) == 2
    assert len(set(normal_labels)) == 1
    assert len(set(override_labels)) == 1

    _, empty_grid = clusterer.predict_eps_grid({"yu": sig_ids}, empty_ds, {"yu": distances.copy()}, [0.41])
    _, normal_grid = clusterer.predict_eps_grid({"j smith": sig_ids}, normal_ds, {"j smith": distances.copy()}, [0.41])
    assert len(set(empty_grid[0.41])) == 2
    assert len(set(normal_grid[0.41])) == 1


def test_empty_first_block_threshold_boundary() -> None:
    from s2and.model.bulk import _is_empty_first_block

    sig_ids = [f"s{i}" for i in range(10)]
    # 9/10 empty (including a '§' -> 'ss' outlier like real 'lee' data) disables bonus; 8/10 keeps it.
    nine_empty = _fake_dataset({sid: _fake_sig("§" if i == 0 else "", last="Lee") for i, sid in enumerate(sig_ids)})
    eight_empty = _fake_dataset({sid: _fake_sig("J" if i < 2 else "", last="Lee") for i, sid in enumerate(sig_ids)})
    assert _is_empty_first_block(sig_ids, nine_empty) is True
    assert _is_empty_first_block(sig_ids, eight_empty) is False


def test_predict_from_arrow_disables_close_pair_bonus_on_empty_first_block(tmp_path) -> None:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    from s2and.arrow_inputs import ArrowDataset

    yu_ids = [f"yu_{i}" for i in range(6)]
    smith_ids = [f"sm_{i}" for i in range(6)]
    all_ids = yu_ids + smith_ids

    firsts = ["†", "", "", "", "", ""] + ["J", "John", "J.", "John", "J", "John"]
    sig_table = pa.table(
        {
            "signature_id": pa.array(all_ids, type=pa.string()),
            "paper_id": pa.array([str(i) for i in range(len(all_ids))], type=pa.string()),
            "author_first": pa.array(firsts, type=pa.string()),
            "author_middle": pa.array([""] * len(all_ids), type=pa.string()),
            "author_last": pa.array(["Yu"] * 6 + ["Smith"] * 6, type=pa.string()),
            "author_suffix": pa.array([""] * len(all_ids), type=pa.string()),
            "author_affiliations": pa.array([[] for _ in all_ids], type=pa.list_(pa.string())),
            "author_orcid": pa.array([None] * len(all_ids), type=pa.string()),
            "author_position": pa.array([0] * len(all_ids), type=pa.int64()),
            "author_block": pa.array(["yu"] * 6 + ["j smith"] * 6, type=pa.string()),
            "author_email": pa.array([None] * len(all_ids), type=pa.string()),
        }
    )
    papers_table = pa.table(
        {
            "paper_id": pa.array([str(i) for i in range(len(all_ids))], type=pa.string()),
            "title": pa.array([f"Paper {i}" for i in range(len(all_ids))], type=pa.string()),
            "abstract": pa.array([None] * len(all_ids), type=pa.string()),
            "venue": pa.array([None] * len(all_ids), type=pa.string()),
            "journal_name": pa.array([None] * len(all_ids), type=pa.string()),
            "year": pa.array([2020] * len(all_ids), type=pa.int64()),
        }
    )
    pa_table = pa.table(
        {
            "paper_id": pa.array([str(i) for i in range(len(all_ids))], type=pa.string()),
            "position": pa.array([0] * len(all_ids), type=pa.int64()),
            "author_name": pa.array(["Yu"] * 6 + ["John Smith"] * 6, type=pa.string()),
        }
    )

    tables = [
        ("signatures.arrow", sig_table),
        ("papers.arrow", papers_table),
        ("paper_authors.arrow", pa_table),
    ]
    for name, tbl in tables:
        with ipc.new_file(tmp_path / name, tbl.schema) as writer:
            writer.write_table(tbl)

    distances = _two_groups([0.01, 0.01, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7])
    clusterer = _bonus_clusterer(features_to_use=["name_similarity"])
    ds = ArrowDataset.open_trusted(
        {
            "signatures": tmp_path / "signatures.arrow",
            "papers": tmp_path / "papers.arrow",
            "paper_authors": tmp_path / "paper_authors.arrow",
        },
        allow_in_memory_batch_indexes=True,
    )
    try:
        clusters, _ = clusterer.predict_from_arrow(
            {"yu": yu_ids, "j smith": smith_ids},
            ds,
            dists={"yu": distances.copy(), "j smith": distances.copy()},
            load_name_counts=False,
        )
    finally:
        ds.close()

    yu_clusters = [k for k in clusters if k.startswith("yu_")]
    smith_clusters = [k for k in clusters if k.startswith("j smith_")]
    assert len(yu_clusters) == 2
    assert len(smith_clusters) == 1
