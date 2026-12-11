"""Check the author-weighted B3 diagnostic against hand-computed cases."""

import math

import pytest

from s2and.metrics import author_b3_metrics, author_b3_sums, b3_precision_recall_fscore


def _clusters(assignment: dict[str, str]) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {}
    for signature, cluster in assignment.items():
        clusters.setdefault(cluster, []).append(signature)
    return clusters


def test_swallowed_one_paper_author_costs_author_precision_but_barely_moves_b3() -> None:
    gold = {f"big{i}": "professor" for i in range(200)} | {"small0": "student"}
    predicted = dict.fromkeys(gold, "c1")
    metrics = author_b3_metrics(author_b3_sums(gold, predicted))
    assert metrics["b3_precision"] == pytest.approx((200 * 200 / 201 + 1 / 201) / 201)
    assert metrics["b3_precision"] > 0.98
    assert metrics["author_precision"] == pytest.approx(0.5)
    # Recall covers only the 200-paper author, who stayed whole.
    assert (metrics["multi_authors"], metrics["author_recall"]) == (1, 1.0)
    assert metrics["swallowed_author_rate"] == 0.5
    assert metrics["clean_author_rate"] == 0.5
    assert metrics["clusters"] == 1
    # The false join adds 1.0 of mixed in total: 1/201 for the professor, 200/201 for the student.
    assert metrics["author_mixed"] == pytest.approx(0.5)
    assert metrics["author_split"] == 0.0
    assert metrics["author_unhappiness"] == pytest.approx(1.0)
    assert author_b3_metrics(author_b3_sums(gold, predicted), mixed_weight=4)["author_unhappiness"] == pytest.approx(
        2.0
    )


def test_all_singletons_keep_precision_but_fail_recall() -> None:
    gold = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "b1": "b"}
    predicted = {signature: signature for signature in gold}
    metrics = author_b3_metrics(author_b3_sums(gold, predicted))
    assert metrics["author_precision"] == 1.0
    assert metrics["author_recall"] == pytest.approx(0.25)
    assert metrics["clean_author_rate"] == 0.5
    assert metrics["swallowed_author_rate"] == 0.0


def test_split_author_counts_once_whatever_its_size() -> None:
    for papers in (4, 400):
        gold = {f"a{i}": "a" for i in range(papers)} | {"b0": "b"}
        predicted = {signature: "half1" if index < papers // 2 else "half2" for index, signature in enumerate(gold)}
        predicted["b0"] = "own"
        metrics = author_b3_metrics(author_b3_sums(gold, predicted))
        # One of two authors lost half its papers; the other is whole.
        assert (metrics["author_mixed"], metrics["author_split"]) == (0.0, 0.25)
        assert metrics["author_unhappiness"] == 0.25


def test_merging_two_mixed_profiles_raises_mixed_and_removes_split() -> None:
    gold = {f"a{i}": "a" for i in range(8)} | {f"b{i}": "b" for i in range(6)}
    apart = {f"a{i}": "p" if i < 5 else "q" for i in range(8)} | {f"b{i}": "p" if i < 2 else "q" for i in range(6)}
    before = author_b3_metrics(author_b3_sums(gold, apart))
    after = author_b3_metrics(author_b3_sums(gold, dict.fromkeys(gold, "p")))
    assert before["author_mixed"] == pytest.approx((2 / 7 + 3 / 7) / 2)
    assert before["author_split"] == pytest.approx((3 / 8 + 2 / 6) / 2)
    assert (after["author_mixed"], after["author_split"]) == (pytest.approx(0.5), 0.0)


def test_block_sums_pool_exactly_and_mention_weighting_matches_standard_b3() -> None:
    block_1 = ({"x1": "x", "x2": "x", "x3": "x", "y1": "y"}, {"x1": "p", "x2": "p", "x3": "q", "y1": "q"})
    block_2 = ({"z1": "z", "z2": "z", "w1": "w"}, {"z1": "r", "z2": "r", "w1": "r"})
    pooled: dict[str, float] = {}
    for gold, predicted in (block_1, block_2):
        for key, value in author_b3_sums(gold, predicted).items():
            pooled[key] = pooled.get(key, 0.0) + value
    joint_gold = {**block_1[0], **block_2[0]}
    joint_predicted = {**block_1[1], **block_2[1]}
    joint = author_b3_sums(joint_gold, joint_predicted)
    count_keys = (
        "mentions",
        "authors",
        "multi_authors",
        "singleton_authors",
        "singleton_swallowed_authors",
        "clusters",
        "clean_authors",
        "swallowed_authors",
    )
    for key in count_keys:
        assert pooled[key] == joint[key]
    assert pooled == pytest.approx(joint)
    metrics = author_b3_metrics(pooled)
    precision, recall, f1, *_ = b3_precision_recall_fscore(_clusters(joint_gold), _clusters(joint_predicted))
    assert metrics["b3_precision"] == pytest.approx(precision, abs=5e-4)
    assert metrics["b3_recall"] == pytest.approx(recall, abs=5e-4)
    assert metrics["b3_f1"] == pytest.approx(f1, abs=5e-4)
    assert metrics["clusters"] == 3


def test_unlabeled_predictions_are_ignored_and_missing_gold_is_rejected() -> None:
    gold = {"a1": "a", "a2": "a"}
    with_extra = author_b3_sums(gold, {"a1": "c", "a2": "c", "unlabeled": "c"})
    assert with_extra == author_b3_sums(gold, {"a1": "c", "a2": "c"})
    with pytest.raises(ValueError, match="do not cover 1 gold"):
        author_b3_sums(gold, {"a1": "c"})
    with pytest.raises(ValueError, match="No gold-labeled"):
        author_b3_metrics(author_b3_sums({}, {}))
    stale = author_b3_sums(gold, {"a1": "c", "a2": "c"})
    stale.pop("log1p_weight")
    with pytest.raises(KeyError):
        author_b3_metrics(stale)


def test_log1p_author_unhappiness_weights_by_log1p_and_tracks_swallowed_singletons() -> None:
    # Author A (4 papers): 3 in c1 with singleton B (swallowed), 1 split into c2. Singleton C is clean.
    gold = {"a0": "A", "a1": "A", "a2": "A", "a3": "A", "b0": "B", "c0": "C"}
    predicted = {"a0": "c1", "a1": "c1", "a2": "c1", "a3": "c2", "b0": "c1", "c0": "c3"}
    sums = author_b3_sums(gold, predicted)
    metrics = author_b3_metrics(sums)
    w_a, w_b, w_c = math.log1p(4), math.log1p(1), math.log1p(1)
    w_tot = w_a + w_b + w_c
    exp_mixed = (w_a * (1 / 4) + w_b * (3 / 4)) / w_tot
    exp_split = (w_a * (1 / 4)) / w_tot
    assert metrics["log1p_author_mixed"] == pytest.approx(exp_mixed)
    assert metrics["log1p_author_split"] == pytest.approx(exp_split)
    assert metrics["log1p_author_unhappiness"] == pytest.approx(1.5 * exp_mixed + exp_split)
    assert author_b3_metrics(sums, log1p_mixed_weight=2.0)["log1p_author_unhappiness"] == pytest.approx(
        2.0 * exp_mixed + exp_split
    )
    assert metrics["singleton_authors"] == 2
    assert metrics["singleton_swallowed_rate"] == pytest.approx(0.5)
