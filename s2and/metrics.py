"""Pure clustering metrics shared by training and evaluation."""

import itertools
import math
from collections import Counter
from collections.abc import Hashable, Mapping
from typing import TypeVar

import numpy as np

_SignatureId = TypeVar("_SignatureId", bound=Hashable)


def f1_score(precision: float, recall: float) -> float:
    if precision == 0 or recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)


def _validated_cluster_partition_members(clusters: dict, *, label: str) -> set:
    """Return partition members after rejecting repeated signature assignments."""

    counts = Counter(itertools.chain.from_iterable(clusters.values()))
    duplicates = sorted((signature_id for signature_id, count in counts.items() if count > 1), key=str)
    if duplicates:
        raise ValueError(f"{label} clustering must be a partition; duplicate signatures: {duplicates}")
    return set(counts)


def _validated_cluster_partition_coverage(true_clus: dict, pred_clus: dict) -> tuple[set, set]:
    """Validate two partitions and return their equally covered signature sets."""

    true_members = _validated_cluster_partition_members(true_clus, label="Ground-truth")
    predicted_members = _validated_cluster_partition_members(pred_clus, label="Predicted")
    if true_members != predicted_members:
        raise ValueError("Predictions do not cover all the signatures!")
    return true_members, predicted_members


def b3_precision_recall_fscore(true_clus, pred_clus, skip_signatures=None):
    """
    Compute the B^3 variant of precision, recall and F-score.
    Modified from: https://github.com/glouppe/beard/blob/master/beard/metrics/clustering.py

    Parameters
    ----------
    true_clus: Dict
        dictionary with cluster id as keys and 1d array containing
        the ground-truth signature id assignments as values.
    pred_clus: Dict
        dictionary with cluster id as keys and 1d array containing
        the predicted signature id assignments as values.
    skip_signatures: List[string]
        in the incremental setting blocks can be partially supervised,
        hence those instances are not used for evaluation.

    Returns
    -------
    float: calculated precision
    float: calculated recall
    float: calculated F1
    Dict: P/R/F1 per signature

    Reference
    ---------
    Amigo, Enrique, et al. "A comparison of extrinsic clustering evaluation
    metrics based on formal constraints." Information retrieval 12.4
    (2009): 461-486.
    """

    true_clusters = true_clus.copy()
    pred_clusters = pred_clus.copy()

    tcset, _pcset = _validated_cluster_partition_coverage(true_clusters, pred_clusters)

    # incremental evaluation contains partially observed signatures
    # skip_signatures are observed signatures, which we skip for b3 calc.
    if skip_signatures is not None:
        tcset = tcset.difference(skip_signatures)

    for cluster_id, cluster in true_clusters.items():
        true_clusters[cluster_id] = frozenset(cluster)
    for cluster_id, cluster in pred_clusters.items():
        pred_clusters[cluster_id] = frozenset(cluster)

    precision = 0.0
    recall = 0.0

    rev_true_clusters = {}
    for k, v in true_clusters.items():
        for vi in v:
            rev_true_clusters[vi] = k

    rev_pred_clusters = {}
    for k, v in pred_clusters.items():
        for vi in v:
            rev_pred_clusters[vi] = k

    intersections = {}
    per_signature_metrics = {}
    n_samples = len(tcset)
    if n_samples == 0:
        return (
            np.round(0.0, 3),
            np.round(0.0, 3),
            np.round(0.0, 3),
            per_signature_metrics,
            [],
            [],
        )

    true_bigger_ratios, pred_bigger_ratios = [], []
    for item in list(tcset):
        pred_cluster_id = rev_pred_clusters[item]
        true_cluster_id = rev_true_clusters[item]
        pred_cluster_i = pred_clusters[pred_cluster_id]
        true_cluster_i = true_clusters[true_cluster_id]

        if len(pred_cluster_i) >= len(true_cluster_i):
            pred_bigger_ratios.append(len(pred_cluster_i) / len(true_cluster_i))
        else:
            true_bigger_ratios.append(len(true_cluster_i) / len(pred_cluster_i))

        memo_key = (pred_cluster_id, true_cluster_id)
        if memo_key in intersections:
            intersection = intersections[memo_key]
        else:
            intersection = pred_cluster_i.intersection(true_cluster_i)
            intersections[memo_key] = intersection
        _precision = len(intersection) / len(pred_cluster_i)
        _recall = len(intersection) / len(true_cluster_i)
        precision += _precision
        recall += _recall
        per_signature_metrics[item] = (
            _precision,
            _recall,
            f1_score(_precision, _recall),
        )

    precision /= n_samples
    recall /= n_samples

    f_score = f1_score(precision, recall)

    return (
        np.round(precision, 3),
        np.round(recall, 3),
        np.round(f_score, 3),
        per_signature_metrics,
        pred_bigger_ratios,
        true_bigger_ratios,
    )


def cluster_precision_recall_fscore(
    true_clus: dict[str, list[str]], pred_clus: dict[str, list[str]]
) -> tuple[float, float, float]:
    """
    Compute cluster-wise pair-wise precision, recall and F-score.

    The function also contains the fix proposed in
    https://arxiv.org/pdf/1808.04216.pdf to handle singleton clusters.

    Parameters
    ----------
    true_clus: Dict
        dictionary with cluster id as keys and 1d array
        containing the ground-truth signature id assignments as values.
    pred_clus: Dict
        dictionary with cluster id as keys and 1d array
        containing the predicted signature id assignments as values.

    Returns
    -------
    float: calculated precision
    float: calculated recall
    float: calculated F1

    Reference
    ---------
    Levin, Michael, et al. "Citation‐based bootstrapping for
    large‐scale author disambiguation." Journal of the American Society for Information
    Science and Technology (2012): 1030-1047.
    """

    _validated_cluster_partition_coverage(true_clus, pred_clus)

    goldpairs = set()
    syspairs = set()

    for _, signatures in true_clus.items():
        if len(signatures) == 1:
            goldpairs.add((signatures[0], signatures[0]))
            continue

        sort_sign = sorted(signatures)

        for i in range(len(sort_sign) - 1):
            for j in range(i + 1, len(sort_sign)):
                goldpairs.add((sort_sign[i], sort_sign[j]))

    for _, signatures in pred_clus.items():
        if len(signatures) == 1:
            syspairs.add((signatures[0], signatures[0]))
            continue

        sort_sign = sorted(signatures)

        for i in range(len(sort_sign) - 1):
            for j in range(i + 1, len(sort_sign)):
                syspairs.add((sort_sign[i], sort_sign[j]))

    overlap = len(goldpairs.intersection(syspairs))
    precision = overlap / len(syspairs) if len(syspairs) > 0 else 0.0
    recall = overlap / len(goldpairs) if len(goldpairs) > 0 else 0.0

    return precision, recall, f1_score(precision, recall)


def pairwise_precision_recall_fscore(true_clus, pred_clus, test_block, strategy="cmacro"):
    """
    Compute the Pairwise precision, recall and F-score.

    Parameters
    ----------
    true_clusters: Dict
        dictionary with cluster id as keys and
        1d array containing the ground-truth signature id assignments as values.
    pred_clusters: Dict
        dictionary with cluster id as keys and
        1d array containing the predicted signature id assignments as values.
    test_block: Dict
        dictionary with block id as keys and 1d array
        containing signature ids as values (block assignment).
    strategy: string
        'clusters' is cluster-wise pairwise precision, recall
        and f1 scores. It is computed over all possible pairs in true and predicted
        clusters. 'cmacro' is computed over each block, and averaged finally.

    Returns
    -------
    float: calculated precision
    float: calculated recall
    float: calculated F1
    """

    true_clusters = true_clus.copy()
    pred_clusters = pred_clus.copy()

    _validated_cluster_partition_coverage(true_clusters, pred_clusters)

    if strategy == "clusters":
        precision, recall, f1 = cluster_precision_recall_fscore(true_clus, pred_clus)
        return np.round(precision, 3), np.round(recall, 3), np.round(f1, 3)

    elif strategy == "cmacro":
        rev_true_clusters = {}
        for k, v in true_clusters.items():
            for vi in v:
                rev_true_clusters[vi] = k

        rev_pred_clusters = {}
        for k, v in pred_clusters.items():
            for vi in v:
                rev_pred_clusters[vi] = k

        if len(test_block) == 0:
            return np.round(0.0, 3), np.round(0.0, 3), np.round(0.0, 3)
        mprecision = 0
        mrecall = 0
        mf1 = 0

        for _, signatures in test_block.items():
            gtruth_block = {}
            prediction_block = {}

            for sign in signatures:
                tclus = rev_true_clusters[sign]
                pclus = rev_pred_clusters[sign]
                if tclus not in gtruth_block:
                    gtruth_block[tclus] = list()
                gtruth_block[tclus].append(sign)
                if pclus not in prediction_block:
                    prediction_block[pclus] = list()
                prediction_block[pclus].append(sign)

            _mprecision, _mrecall, _mf1 = cluster_precision_recall_fscore(gtruth_block, prediction_block)

            mprecision += _mprecision
            mrecall += _mrecall
            mf1 += _mf1

        mprecision = mprecision / len(test_block)
        mrecall = mrecall / len(test_block)
        mf1 = mf1 / len(test_block)

        return np.round(mprecision, 3), np.round(mrecall, 3), np.round(mf1, 3)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")


def author_b3_sums(
    gold: Mapping[_SignatureId, Hashable], predicted: Mapping[_SignatureId, Hashable]
) -> dict[str, float]:
    """Return additive per-author B3 sums for one block.

    Standard B3 weights each author by mention count, so one 200-paper author can outweigh
    dozens of small profiles. These sums give each true author one vote instead. They add
    across blocks when each true author lives in a single block; combine mappings across
    blocks before scoring if true authors span blocks. Pass the pooled sums to
    ``author_b3_metrics``.

    Only gold-labeled signatures count, including when sizing predicted clusters. Precision
    covers every author, so absorbing a one-paper author costs precision. Recall covers only
    authors with two or more signatures, so all-singleton output cannot inflate it.

    The sums also score each author's main profile, the predicted cluster that holds most of
    the author's signatures. ``author_mixed`` adds the share of that profile that belongs to
    other authors. ``author_split`` adds the share of the author's signatures outside it.
    Merging two whole authors adds 1.0 of mixed in total, mostly to the smaller author.
    The ``log1p_*`` keys accumulate the same quantities weighted by ``ln(1 + n_author)`` for
    ``U_log1p`` (``log1p_author_unhappiness`` in ``author_b3_metrics``), and
    ``singleton_*`` tracks ``n = 1`` authors and how many are swallowed (``purity < 0.5``).

    A single-number score at a fixed EPS confuses better ranking with a shifted score scale.
    Compare models at matched cluster count or matched split, or read both parts with the cluster count.

    Args:
        gold: Signature ID to true author ID.
        predicted: Signature ID to predicted cluster ID; must cover every gold signature.

    Returns:
        Additive sums keyed by name.

    Raises:
        ValueError: If a gold signature has no predicted cluster.
    """
    missing = [signature for signature in gold if signature not in predicted]
    if missing:
        raise ValueError(f"Predictions do not cover {len(missing)} gold signatures, e.g. {missing[:3]}")
    pred_sizes = Counter(predicted[signature] for signature in gold)
    by_author: dict[Hashable, Counter] = {}
    for signature, author in gold.items():
        by_author.setdefault(author, Counter())[predicted[signature]] += 1
    sums = dict.fromkeys(
        (
            "mentions",
            "mention_precision",
            "mention_recall",
            "authors",
            "author_precision",
            "multi_authors",
            "author_recall",
            "author_mixed",
            "author_split",
            "log1p_weight",
            "log1p_mixed",
            "log1p_split",
            "clean_authors",
            "swallowed_authors",
            "singleton_authors",
            "singleton_swallowed_authors",
        ),
        0.0,
    )
    sums["clusters"] = float(len(pred_sizes))
    for counts in by_author.values():
        size = sum(counts.values())
        precision = sum(count * count / pred_sizes[cluster] for cluster, count in counts.items()) / size
        recall = sum(count * count for count in counts.values()) / (size * size)
        # The author's main cluster is where most of its signatures land; ties go to the purer cluster.
        main_cluster, main_count = max(counts.items(), key=lambda item: (item[1], -pred_sizes[item[0]]))
        purity = main_count / pred_sizes[main_cluster]
        mixed = (pred_sizes[main_cluster] - main_count) / pred_sizes[main_cluster]
        split = (size - main_count) / size
        log1p_weight = math.log1p(size)
        sums["mentions"] += size
        sums["mention_precision"] += size * precision
        sums["mention_recall"] += size * recall
        sums["authors"] += 1
        sums["author_precision"] += precision
        if size >= 2:
            sums["multi_authors"] += 1
            sums["author_recall"] += recall
        else:
            sums["singleton_authors"] += 1
            sums["singleton_swallowed_authors"] += purity < 0.5
        sums["author_mixed"] += mixed
        sums["author_split"] += split
        sums["log1p_weight"] += log1p_weight
        sums["log1p_mixed"] += log1p_weight * mixed
        sums["log1p_split"] += log1p_weight * split
        sums["clean_authors"] += purity >= 0.9 and main_count / size >= 0.8
        sums["swallowed_authors"] += purity < 0.5
    return sums


def author_b3_metrics(
    sums: Mapping[str, float],
    *,
    mixed_weight: float = 2.0,
    log1p_mixed_weight: float = 1.5,
) -> dict[str, float]:
    """Turn pooled ``author_b3_sums`` into rates.

    Args:
        sums: Output of ``author_b3_sums``, summed key by key across blocks.
        mixed_weight: How much worse a mixed profile is than a split one for one author in
            unweighted ``author_unhappiness``. A false join mixes two authors and a missed join
            splits one, so the default 2 charges a false join about four times a missed join.
        log1p_mixed_weight: Weight ``λ`` on ``mixed`` in ``log1p_author_unhappiness`` (``U_log1p``),
            where each author with ``n`` gold signatures gets weight ``ln(1 + n)``. The default
            ``1.5`` targets roughly 2:1 merge-to-split aversion on typical author sizes.

    Returns:
        Mention-weighted B3, author-weighted B3, ``log1p``-weighted unhappiness (``U_log1p``),
        clean and swallowed author rates, and counts. ``clean_author_rate`` counts authors whose
        main cluster is at least 90% theirs and holds at least 80% of their signatures.
        ``swallowed_author_rate`` counts authors whose main cluster is mostly someone else's, and
        ``singleton_swallowed_rate`` tracks that rate over ``n = 1`` authors. ``author_mixed`` and
        ``author_split`` average the main profile's foreign share and the author's share outside it,
        one vote per author. ``author_unhappiness`` is ``mixed_weight * author_mixed + author_split``
        and ``log1p_author_unhappiness`` is
        ``log1p_mixed_weight * log1p_author_mixed + log1p_author_split``; lower is better.
    """
    if not sums.get("authors"):
        raise ValueError("No gold-labeled signatures to score")
    mention_p = sums["mention_precision"] / sums["mentions"]
    mention_r = sums["mention_recall"] / sums["mentions"]
    author_p = sums["author_precision"] / sums["authors"]
    author_r = sums["author_recall"] / sums["multi_authors"] if sums["multi_authors"] else 1.0
    author_mixed = sums["author_mixed"] / sums["authors"]
    author_split = sums["author_split"] / sums["authors"]
    log1p_weight = sums.get("log1p_weight", 0.0)
    log1p_mixed = sums["log1p_mixed"] / log1p_weight if log1p_weight else 0.0
    log1p_split = sums["log1p_split"] / log1p_weight if log1p_weight else 0.0
    singleton_authors = sums.get("singleton_authors", 0.0)
    singleton_swallowed_rate = (
        sums["singleton_swallowed_authors"] / singleton_authors if singleton_authors else 0.0
    )
    return {
        "mentions": sums["mentions"],
        "authors": sums["authors"],
        "multi_authors": sums["multi_authors"],
        "singleton_authors": singleton_authors,
        "clusters": sums["clusters"],
        "b3_precision": mention_p,
        "b3_recall": mention_r,
        "b3_f1": f1_score(mention_p, mention_r),
        "author_precision": author_p,
        "author_recall": author_r,
        "author_f1": f1_score(author_p, author_r),
        "author_mixed": author_mixed,
        "author_split": author_split,
        "author_unhappiness": mixed_weight * author_mixed + author_split,
        "log1p_author_mixed": log1p_mixed,
        "log1p_author_split": log1p_split,
        "log1p_author_unhappiness": log1p_mixed_weight * log1p_mixed + log1p_split,
        "clean_author_rate": sums["clean_authors"] / sums["authors"],
        "swallowed_author_rate": sums["swallowed_authors"] / sums["authors"],
        "singleton_swallowed_rate": singleton_swallowed_rate,
    }
