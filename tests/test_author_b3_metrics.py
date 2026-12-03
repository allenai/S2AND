"""Check the author-weighted B3 diagnostic against hand-computed cases."""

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


def test_all_singletons_keep_precision_but_fail_recall() -> None:
    gold = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "b1": "b"}
    predicted = {signature: signature for signature in gold}
    metrics = author_b3_metrics(author_b3_sums(gold, predicted))
    assert metrics["author_precision"] == 1.0
    assert metrics["author_recall"] == pytest.approx(0.25)
    assert metrics["clean_author_rate"] == 0.5
    assert metrics["swallowed_author_rate"] == 0.0


def test_block_sums_pool_exactly_and_mention_weighting_matches_standard_b3() -> None:
    block_1 = ({"x1": "x", "x2": "x", "x3": "x", "y1": "y"}, {"x1": "p", "x2": "p", "x3": "q", "y1": "q"})
    block_2 = ({"z1": "z", "z2": "z", "w1": "w"}, {"z1": "r", "z2": "r", "w1": "r"})
    pooled: dict[str, float] = {}
    for gold, predicted in (block_1, block_2):
        for key, value in author_b3_sums(gold, predicted).items():
            pooled[key] = pooled.get(key, 0.0) + value
    joint_gold = {**block_1[0], **block_2[0]}
    joint_predicted = {**block_1[1], **block_2[1]}
    assert pooled == author_b3_sums(joint_gold, joint_predicted)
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
