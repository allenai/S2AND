from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
from _fastcluster import linkage_wrap as _fastcluster_linkage_wrap

from s2and.consts import HARD_LINKAGE_DISTANCE, LARGE_DISTANCE, MAX_FAST_PLAN_LEAVES, MAX_QUICKSCORER_LEAVES

# Default upper bound on num_leaves in the pairwise hyperopt search space.
DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES = 64
# Empirical small-batch (<128 rows) per-tree slowdown when crossing from QuickScorer (<=32 leaves)
# to Lockstep (>32 leaves) in the native Rust scorer.
LOCKSTEP_TREE_COST_MULTIPLIER = 1.6
# Structural threshold limits for native FastPlan / AVX2 BatchPlan dispatch in s2and_rust.
MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE = 255
MAX_BATCH_PLAN_TOTAL_THRESHOLDS = 8192
# Minimum paired validation ROC AUC gain (0.01 pp) required to replace an incumbent.
DEFAULT_MIN_INCUMBENT_AUC_DELTA = 1e-4

# Prediction needs none of scikit-learn, LightGBM, or pandas. Training code imports them where it uses
# them, because together they add about 1.5 s to every new prediction process.
if TYPE_CHECKING:
    from hyperopt import Trials
    from lightgbm import Booster, LGBMClassifier

# The bonus is subtracted from every merge height, the hard-negative barrier included.
# Under this cap the barrier keeps two clusters apart up to about ten billion cross pairs.
MAX_CLOSE_PAIR_BONUS = 100.0

# Giant blocks can hold hard negatives in most pairs; scan in bounded chunks so
# the temporary mask stays small, not one byte or index per pair.
_HARD_NEGATIVE_SCAN_CHUNK = 1 << 22
# fastcluster.mthidx. Importing fastcluster's Python module loads SciPy, which prediction never needs.
_FASTCLUSTER_METHOD_INDEX = {
    "single": 0,
    "complete": 1,
    "average": 2,
    "weighted": 3,
    "ward": 4,
    "centroid": 5,
    "median": 6,
}
_NATIVE_LINKAGE_TRANSFORM: ContextVar[Callable[[np.ndarray, float, float, float, float], None] | None] = ContextVar(
    "_NATIVE_LINKAGE_TRANSFORM", default=None
)


def _hard_negative_chunks(distances: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield each condensed chunk with its exact hard-negative sentinel mask."""
    for start in range(0, len(distances), _HARD_NEGATIVE_SCAN_CHUNK):
        chunk = distances[start : start + _HARD_NEGATIVE_SCAN_CHUNK]
        yield chunk, chunk == LARGE_DISTANCE


def _linkage_in_place(condensed: np.ndarray, method: str) -> np.ndarray:
    """Build a fastcluster linkage tree with ``condensed`` as its working memory.

    ``fastcluster.linkage`` copies a condensed matrix under NumPy 2 even with
    ``preserve_input=False``, so a block peaked at two matrices. This runs the same
    C routine on the array itself and returns the same tree.

    Args:
        condensed: Writable, aligned, C-contiguous float64 condensed distances. The
            routine overwrites it.
        method: fastcluster linkage method.

    Returns:
        The fastcluster linkage matrix.
    """
    pair_count = len(condensed)
    count = int(np.ceil(np.sqrt(pair_count * 2)))
    if count * (count - 1) // 2 != pair_count:
        raise ValueError(r"The length of the condensed distance matrix must be (k \choose 2) for k data points!")
    tree = np.empty((count - 1, 4))
    if count > 1:
        _fastcluster_linkage_wrap(count, condensed, tree, _FASTCLUSTER_METHOD_INDEX[method])
    return tree


def cut_linkage(tree: np.ndarray, eps: float) -> np.ndarray:
    """Number the flat clusters of a linkage tree cut at EPS.

    Numbers match SciPy's ``fcluster(tree, eps, criterion="distance")``.

    Args:
        tree: Linkage matrix with at least one merge.
        eps: Highest merge height inside a cluster.

    Returns:
        One int32 cluster number per observation, starting at 1.
    """
    from s2and.runtime import load_s2and_rust_extension

    return load_s2and_rust_extension().cut_linkage_at_distance(np.ascontiguousarray(tree, dtype=np.float64), float(eps))


def euclidean_condensed(observations: np.ndarray) -> np.ndarray:
    """Return condensed Euclidean distances between observation rows.

    The extension sums squares one feature at a time, as SciPy's ``pdist`` does on
    x86-64. It never fuses a multiply and an add, so every platform gets the same values.

    Args:
        observations: Two-dimensional array of real numbers with one row per observation.

    Returns:
        The condensed float64 distance matrix.

    Raises:
        ValueError: If the observations are not real numbers.
    """
    from s2and.runtime import load_s2and_rust_extension

    rows = np.asarray(observations)
    # SciPy rejected complex, text, object, and time values; casting them would hide that.
    if rows.dtype.kind not in "biuf":
        raise ValueError(f"Observations must be real numbers, not {rows.dtype}")
    rows = np.ascontiguousarray(rows, dtype=np.float64)
    return load_s2and_rust_extension().euclidean_condensed_distances(rows)


def constrained_linkage(
    distances: np.ndarray,
    method: str,
    *,
    preserve_input: bool,
    close_pair_bonus: float = 0.0,
    close_pair_distance: float = 0.0,
) -> np.ndarray:
    """Build a linkage tree in which hard negatives never share a cluster below EPS.

    Every pair at exactly ``LARGE_DISTANCE`` is a hard negative. Linkage gets
    ``HARD_LINKAGE_DISTANCE`` for these pairs, because average linkage can
    dilute a finite sentinel below EPS inside a large merge. Other distances,
    including soft distances above ``LARGE_DISTANCE``, pass through unchanged.

    With a positive ``close_pair_bonus``, a merge height is the average model
    distance of the two clusters minus the bonus times their share of close
    pairs, floored at zero. A close pair is a model distance under
    ``close_pair_distance``. Heights stay comparable with EPS, so every cut of
    the returned tree works unchanged. The model scores a pair with shared
    evidence near zero and a pair without evidence above EPS; a plain average
    lets the many pairs without evidence outvote the few near-certain ones.

    Args:
        distances: Condensed distance matrix.
        method: fastcluster linkage method.
        preserve_input: Keep the caller's array unchanged. When False, the
            caller gives up the array: linkage overwrites a writable, aligned,
            C-contiguous float64 array, so the block needs no second matrix.
        close_pair_bonus: Amount a close pair lowers the average. Zero turns
            the bonus off.
        close_pair_distance: Model distances under this value are close pairs.

    Returns:
        The fastcluster linkage matrix.
    """
    # The C routine reads the buffer directly, so it must be aligned C-contiguous float64.
    condensed = np.require(distances, dtype=np.float64, requirements=["C", "A"])
    shared = isinstance(distances, np.ndarray) and np.may_share_memory(condensed, distances)
    if (shared and preserve_input) or not condensed.flags.writeable:
        condensed = condensed.copy()
    native_transform = _NATIVE_LINKAGE_TRANSFORM.get()
    if (
        native_transform is not None
        and not preserve_input
        and condensed.ndim == 1
        and len(condensed) >= _HARD_NEGATIVE_SCAN_CHUNK
        and 0.0 <= close_pair_bonus <= MAX_CLOSE_PAIR_BONUS
    ):
        native_transform(condensed, LARGE_DISTANCE, HARD_LINKAGE_DISTANCE, close_pair_bonus, close_pair_distance)
    else:
        for chunk, mask in _hard_negative_chunks(condensed):
            if close_pair_bonus > 0:
                # Raise other distances so the shift of merge heights lowers only close pairs.
                chunk[chunk >= close_pair_distance] += close_pair_bonus
            chunk[mask] = HARD_LINKAGE_DISTANCE
    # condensed is now owned by this call, or released by the caller.
    tree = _linkage_in_place(condensed, method)
    if close_pair_bonus > 0:
        heights = tree[:, 2]
        heights -= close_pair_bonus
        # A height under zero means close pairs dominate; such clusters merge at every EPS.
        np.maximum(heights, 0.0, out=heights)
    return tree


def lightgbm_booster(model: Any) -> Booster:
    """Return the fitted booster behind an S2AND or LightGBM model wrapper."""

    from lightgbm import Booster

    if isinstance(model, Booster):
        return model
    inner = getattr(model, "classifier", None)
    if inner is not None and inner is not model:
        return lightgbm_booster(inner)
    for attribute in ("booster_", "_Booster"):
        booster = getattr(model, attribute, None)
        if isinstance(booster, Booster):
            return booster
    raise TypeError(f"Expected a fitted LightGBM model, got {type(model)!r}")


def _validate_native_lightgbm_model(model: Any, role: str) -> None:
    """Validate the fitted booster before it enters the native scoring path."""
    from s2and.runtime import load_s2and_rust_extension

    model_text = lightgbm_booster(model).model_to_string()
    load_s2and_rust_extension().RustLightGBMBooster._validate_model_text(model_text, role)


def _validated_classifier_features(
    classifier: Any,
    features: Any,
    *,
    feature_names: Sequence[str] | None = None,
) -> Any:
    """Return classifier input after validating its fitted feature schema."""

    values = np.asarray(features)
    if values.ndim != 2:
        raise ValueError(f"Classifier features must be 2D, got shape={values.shape}")

    expected_count = getattr(classifier, "n_features_in_", None)
    if expected_count is not None and int(expected_count) != values.shape[1]:
        raise ValueError(
            f"Classifier feature count does not match fitted schema: {values.shape[1]} != {int(expected_count)}"
        )

    supplied_names = tuple(str(name) for name in feature_names) if feature_names is not None else None
    if supplied_names is not None and len(supplied_names) != values.shape[1]:
        raise ValueError(
            f"Classifier feature names do not match matrix width: {len(supplied_names)} != {values.shape[1]}"
        )

    fitted_names_raw = getattr(classifier, "feature_names_in_", None)
    if fitted_names_raw is None:
        return values
    fitted_names = tuple(str(name) for name in fitted_names_raw)
    actual_names = supplied_names
    if actual_names is None:
        columns = getattr(features, "columns", None)
        if columns is not None:
            actual_names = tuple(str(name) for name in columns)
    if actual_names is not None and actual_names != fitted_names:
        raise ValueError(f"Classifier feature names do not match fitted schema: {actual_names!r} != {fitted_names!r}")
    if getattr(features, "columns", None) is not None:
        return features

    import pandas as pd

    return pd.DataFrame(values, columns=pd.Index(fitted_names), copy=False)


def _native_pairwise_scorer(classifier: Any, role: str) -> Any:
    if str(getattr(classifier, "prediction_backend", "python")) != "rust_lightgbm":
        raise TypeError(
            f"Clustering scores pairs in Rust, so the {role} classifier must be a native LightGBM model, "
            f"got {type(classifier).__name__}. Save the fitted booster with `booster_.save_model(path)` "
            "and pass `NativeLightGBMBinaryClassifier(path)`."
        )
    return classifier._rust_scorer


def native_pairwise_scorers(classifier: Any, nameless_classifier: Any | None) -> tuple[Any, Any | None]:
    """Return the Rust boosters that score pairs inside the native feature pass.

    Raises:
        TypeError: A classifier is not a native LightGBM model.
    """

    main_scorer = _native_pairwise_scorer(classifier, "pairwise")
    if nameless_classifier is None:
        return main_scorer, None
    return main_scorer, _native_pairwise_scorer(nameless_classifier, "nameless")


_TREE_STRUCTURE_RE = re.compile(
    r"^num_leaves=(\d+)\nnum_cat=\d+\nsplit_feature=([^\n]*)\nsplit_gain=[^\n]*\nthreshold=([^\n]*)$",
    re.MULTILINE,
)


def _fitted_forest_stats(
    estimator: Any, *, num_iteration: int = -1
) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    """Return trees, total leaves, max leaves, total distinct thresholds, and max distinct thresholds per feature."""
    try:
        booster = lightgbm_booster(estimator)
    except TypeError:
        return None, None, None, None, None

    num_trees = int(booster.num_trees())
    if num_iteration > 0:
        num_trees = min(num_trees, num_iteration)
    trees = _TREE_STRUCTURE_RE.findall(booster.model_to_string(num_iteration=num_iteration))
    if len(trees) != num_trees:
        return num_trees, None, None, None, None
    leaf_counts = [int(leaves) for leaves, _, _ in trees]
    thresholds: dict[int, set[float]] = {}
    for _, features, values in trees:
        for feature, threshold in zip(features.split(), values.split(), strict=True):
            # Float equality merges signed zeros, matching the native scoring plan.
            thresholds.setdefault(int(feature), set()).add(float(threshold))
    per_feature_counts = [len(values) for values in thresholds.values()]
    return (
        num_trees,
        sum(leaf_counts),
        max(leaf_counts, default=0),
        sum(per_feature_counts),
        max(per_feature_counts, default=0),
    )


def _fitted_forest_size(estimator: Any) -> tuple[int | None, int | None]:
    """Return ``(num_trees, total_leaves)`` for a fitted LightGBM estimator, or ``(None, None)``."""
    num_trees, total_leaves, _, _, _ = _fitted_forest_stats(estimator)
    return num_trees, total_leaves


def validation_roc_auc_scores(
    y_true: np.ndarray, y_score: np.ndarray, groups: np.ndarray | None
) -> tuple[float, dict[str, float]]:
    """Return mean and per-group ROC AUCs, or pooled ROC AUC without groups."""
    from sklearn.metrics import roc_auc_score

    if groups is None:
        if np.unique(y_true).size < 2:
            raise ValueError("Validation labels must contain both classes for ROC AUC")
        return float(roc_auc_score(y_true, y_score)), {}
    if groups.shape != y_true.shape or not groups.size:
        raise ValueError("validation_groups must contain one name per validation row and cannot be empty")
    aucs = {}
    for name in np.unique(groups):
        mask = groups == name
        labels = y_true[mask]
        if np.unique(labels).size < 2:
            raise ValueError(f"Validation group {str(name)!r} must contain both classes for ROC AUC")
        aucs[str(name)] = float(roc_auc_score(labels, y_score[mask]))
    return sum(aucs.values()) / len(aucs), aucs


def validation_macro_log_loss(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray | None,
    *,
    eps: float = 1e-15,
) -> tuple[float, dict[str, float]]:
    """Return mean and per-group binary log loss, or pooled log loss without groups."""
    labels = np.asarray(y_true, dtype=np.float64)
    raw_probs = np.asarray(y_score, dtype=np.float64)
    if raw_probs.shape != labels.shape or not labels.size:
        raise ValueError("y_score must match y_true shape and cannot be empty")
    if not (np.isfinite(labels).all() and np.isin(labels, (0.0, 1.0)).all()):
        raise ValueError("y_true must contain only binary 0/1 labels")
    if not (np.isfinite(raw_probs).all() and ((raw_probs >= 0.0) & (raw_probs <= 1.0)).all()):
        raise ValueError("y_score must contain finite probabilities in [0, 1]")
    probs = np.clip(raw_probs, eps, 1.0 - eps)
    row_losses = -(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs))
    if groups is None:
        return float(np.mean(row_losses)), {}
    if groups.shape != labels.shape or not groups.size:
        raise ValueError("validation_groups must contain one name per validation row and cannot be empty")
    losses = {str(name): float(np.mean(row_losses[groups == name])) for name in np.unique(groups)}
    return math.fsum(losses.values()) / len(losses), losses


def _median_optional_int(values: Sequence[int | None]) -> float | None:
    if not values or any(value is None for value in values):
        return None
    return float(np.median([int(value) for value in values if value is not None]))


def _effective_small_batch_trees(trees: float | None, max_leaves: float | None) -> float | None:
    if trees is None or max_leaves is None:
        return None
    multiplier = LOCKSTEP_TREE_COST_MULTIPLIER if max_leaves > MAX_QUICKSCORER_LEAVES else 1.0
    return trees * multiplier


def _fast_plan_thresholds_eligible(
    max_leaves: int | None,
    distinct_thresholds: int | None,
    max_thresholds_per_feature: int | None,
) -> bool:
    if max_leaves is None or distinct_thresholds is None or max_thresholds_per_feature is None:
        return False
    return (
        max_leaves <= MAX_FAST_PLAN_LEAVES
        and max_thresholds_per_feature <= MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE
        and distinct_thresholds <= MAX_BATCH_PLAN_TOTAL_THRESHOLDS
    )


def _paired_auc_guard(
    cand_aucs: Sequence[float],
    ref_aucs: Sequence[float],
    *,
    min_delta: float = DEFAULT_MIN_INCUMBENT_AUC_DELTA,
) -> dict[str, Any]:
    deltas = [cand - ref for cand, ref in zip(cand_aucs, ref_aucs, strict=True)]
    count = len(deltas)
    mean_delta = math.fsum(deltas) / count
    wins = sum(delta > 0.0 for delta in deltas)
    required_wins = math.ceil(0.8 * count)
    if count >= 2:
        variance = math.fsum((delta - mean_delta) ** 2 for delta in deltas) / (count - 1)
        paired_se = math.sqrt(variance / count)
    else:
        paired_se = 0.0
    # Keep the minimum gain at every seed count so one noisy seed cannot replace the incumbent.
    effective_min_delta = min_delta
    eligible = (
        mean_delta > 0.0
        and mean_delta >= effective_min_delta - 1e-12
        and wins >= required_wins
        and (count < 3 or mean_delta > paired_se)
    )
    return {
        "mean_delta": mean_delta,
        "paired_se": paired_se,
        "wins": wins,
        "required_wins": required_wins,
        "min_delta": effective_min_delta,
        "eligible": eligible,
    }


def _speed_guard_vs_incumbent(
    *,
    median_trees: float | None,
    median_max_leaves: float | None,
    median_distinct_thresholds: float | None,
    median_max_thresholds_per_feature: float | None,
    effective_small_batch_trees: float | None,
    primary_trees: int | None,
    primary_max_leaves: int | None,
    primary_distinct_thresholds: int | None,
    primary_max_thresholds_per_feature: int | None,
    inc_median_trees: float | None,
    inc_effective_small_batch_trees: float | None,
    inc_primary_trees: int | None,
    inc_primary_max_leaves: int | None,
) -> tuple[bool, bool, bool]:
    """Fail-closed native forest-size and threshold-budget speed guard.

    Returns ``(median_ok, primary_ok, thresholds_ok)``.
    """
    primary_thresholds_ok = _fast_plan_thresholds_eligible(
        primary_max_leaves,
        primary_distinct_thresholds,
        primary_max_thresholds_per_feature,
    )
    median_thresholds_ok = (
        median_max_leaves is not None
        and median_distinct_thresholds is not None
        and median_max_thresholds_per_feature is not None
        and median_max_leaves <= MAX_FAST_PLAN_LEAVES
        and median_max_thresholds_per_feature <= MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE
        and median_distinct_thresholds <= MAX_BATCH_PLAN_TOTAL_THRESHOLDS
    )
    thresholds_ok = primary_thresholds_ok and median_thresholds_ok
    if (
        median_trees is None
        or effective_small_batch_trees is None
        or inc_median_trees is None
        or inc_effective_small_batch_trees is None
    ):
        median_ok = False
    else:
        median_ok = median_trees <= inc_median_trees and effective_small_batch_trees <= inc_effective_small_batch_trees

    cand_primary_eff = _effective_small_batch_trees(
        None if primary_trees is None else float(primary_trees),
        None if primary_max_leaves is None else float(primary_max_leaves),
    )
    inc_primary_eff = _effective_small_batch_trees(
        None if inc_primary_trees is None else float(inc_primary_trees),
        None if inc_primary_max_leaves is None else float(inc_primary_max_leaves),
    )
    if primary_trees is None or inc_primary_trees is None or cand_primary_eff is None or inc_primary_eff is None:
        primary_ok = False
    else:
        primary_ok = primary_trees <= inc_primary_trees and cand_primary_eff <= inc_primary_eff

    return median_ok, primary_ok, thresholds_ok


def _prefix_probabilities(
    booster: Booster, X_val: np.ndarray, *, checkpoints: int, n_jobs: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield positive-class probabilities at evenly spaced realized tree prefixes."""
    num_trees = int(booster.num_trees())
    count = min(checkpoints, num_trees)
    raw = np.zeros(len(X_val), dtype=np.float64)
    sigmoid = float(booster.params.get("sigmoid", 1.0))
    start = 0
    for step in range(1, count + 1):
        end = (step * num_trees + count - 1) // count
        raw += np.asarray(
            booster.predict(X_val, start_iteration=start, num_iteration=end - start, raw_score=True, num_threads=n_jobs)
        )
        # Match LightGBM's sigmoid rounding, including probabilities saturated to 0 or 1.
        with np.errstate(over="ignore"):
            probabilities = 1.0 / (1.0 + np.exp(-sigmoid * raw))
        yield end, probabilities
        start = end


def _fit_classifier(
    classifier: Any, X_train: np.ndarray, y_train: np.ndarray, feature_names: Sequence[str] | None
) -> Any:
    """Fit on training rows and retain feature names for LightGBM serialization."""
    from lightgbm import LGBMClassifier

    if feature_names is None or not isinstance(classifier, LGBMClassifier):
        return classifier.fit(X_train, y_train)
    return classifier.fit(X_train, y_train, feature_name=[str(name) for name in feature_names])


def confirm_pairwise_candidates(
    estimator: LGBMClassifier,
    candidates: Mapping[str, dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seeds: Sequence[int],
    n_jobs: int,
    feature_names: Sequence[str] | None = None,
    validation_groups: np.ndarray | None = None,
    guard_incumbent: bool = True,
    enforce_speed_guard: bool = True,
) -> tuple[LGBMClassifier, dict[str, Any]]:
    """Return the winning primary-seed fit and diagnostics across all candidates and seeds.

    Rank eligible candidates by the mean of their per-seed validation AUCs. Within a seed,
    weight validation groups equally. When ``"incumbent"`` is present and ``guard_incumbent``
    is enabled, a challenger must beat the incumbent on at least ``ceil(0.8 * len(seeds))``
    paired seeds, gain at least the minimum AUC delta, exceed one paired standard error when
    at least three seeds are evaluated,
    and satisfy the native forest-size speed guard when ``enforce_speed_guard`` is enabled.
    Resolve exact ties in favor of the incumbent when present, then by candidate order.
    """
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    results: dict[str, Any] = {}
    primary_classifiers: dict[str, LGBMClassifier] = {}
    for name, params in candidates.items():
        # Let LightGBM derive its subordinate seeds from the confirmation seed.
        recipe: dict[str, Any] = {
            key: value
            for key, value in (estimator.get_params() | params).items()
            if key not in {"seed", "random_state", "n_jobs"} and not key.endswith("_seed")
        }
        seed_results: list[dict[str, Any]] = []
        primary = None
        for seed in seeds:
            fitted = _fit_classifier(
                LGBMClassifier(**recipe, random_state=seed, n_jobs=n_jobs), X_train, y_train, feature_names
            )
            features = _validated_classifier_features(fitted, X_val)
            probabilities = np.asarray(fitted.predict_proba(features), dtype=np.float64)[:, 1]
            mean_auc, by_dataset = validation_roc_auc_scores(y_val, probabilities, validation_groups)
            pooled_auc = mean_auc if validation_groups is None else float(roc_auc_score(y_val, probabilities))
            mean_log_loss, log_loss_by_dataset = validation_macro_log_loss(y_val, probabilities, validation_groups)
            trees, leaves, max_leaves, thresholds, max_thresholds_per_feature = _fitted_forest_stats(fitted)
            seed_results.append(
                {
                    "seed": seed,
                    "validation_dataset_mean_roc_auc": mean_auc,
                    "validation_roc_auc_by_dataset": by_dataset,
                    "validation_roc_auc": pooled_auc,
                    "validation_dataset_mean_log_loss": mean_log_loss,
                    "validation_log_loss_by_dataset": log_loss_by_dataset,
                    "num_trees": trees,
                    "total_leaves": leaves,
                    "max_leaves": max_leaves,
                    "distinct_thresholds": thresholds,
                    "max_thresholds_per_feature": max_thresholds_per_feature,
                }
            )
            if primary is None:
                primary = fitted
        assert primary is not None
        primary_classifiers[name] = primary
        aucs = [row["validation_dataset_mean_roc_auc"] for row in seed_results]
        log_losses = [row["validation_dataset_mean_log_loss"] for row in seed_results]
        median_trees = _median_optional_int([row["num_trees"] for row in seed_results])
        median_max_leaves = _median_optional_int([row["max_leaves"] for row in seed_results])
        median_distinct_thresholds = _median_optional_int([row["distinct_thresholds"] for row in seed_results])
        median_max_thresholds_per_feature = _median_optional_int(
            [row["max_thresholds_per_feature"] for row in seed_results]
        )
        results[name] = {
            "params": params,
            "mean_auc": math.fsum(aucs) / len(aucs),
            "min_auc": min(aucs),
            "max_auc": max(aucs),
            "mean_log_loss": math.fsum(log_losses) / len(log_losses),
            "median_trees": median_trees,
            "median_max_leaves": median_max_leaves,
            "median_distinct_thresholds": median_distinct_thresholds,
            "median_max_thresholds_per_feature": median_max_thresholds_per_feature,
            "effective_small_batch_trees": _effective_small_batch_trees(median_trees, median_max_leaves),
            "seeds": seed_results,
        }

    if "incumbent" in results:
        incumbent = results["incumbent"]
        inc_aucs = [row["validation_dataset_mean_roc_auc"] for row in incumbent["seeds"]]
        inc_median_trees = incumbent["median_trees"]
        inc_eff_trees = incumbent["effective_small_batch_trees"]
        inc_primary = incumbent["seeds"][0]
        incumbent.update(
            auc_eligible_vs_incumbent=True,
            median_speed_eligible_vs_incumbent=True,
            primary_speed_eligible_vs_incumbent=True,
            fast_plan_thresholds_eligible=_fast_plan_thresholds_eligible(
                inc_primary["max_leaves"],
                inc_primary["distinct_thresholds"],
                inc_primary["max_thresholds_per_feature"],
            ),
            speed_eligible_vs_incumbent=True,
            eligible_vs_incumbent=True,
        )
        for name, candidate in results.items():
            if name == "incumbent":
                continue
            cand_aucs = [row["validation_dataset_mean_roc_auc"] for row in candidate["seeds"]]
            auc_guard = _paired_auc_guard(cand_aucs, inc_aucs)
            cand_primary = candidate["seeds"][0]
            median_ok, primary_ok, thresholds_ok = _speed_guard_vs_incumbent(
                median_trees=candidate["median_trees"],
                median_max_leaves=candidate["median_max_leaves"],
                median_distinct_thresholds=candidate["median_distinct_thresholds"],
                median_max_thresholds_per_feature=candidate["median_max_thresholds_per_feature"],
                effective_small_batch_trees=candidate["effective_small_batch_trees"],
                primary_trees=cand_primary["num_trees"],
                primary_max_leaves=cand_primary["max_leaves"],
                primary_distinct_thresholds=cand_primary["distinct_thresholds"],
                primary_max_thresholds_per_feature=cand_primary["max_thresholds_per_feature"],
                inc_median_trees=inc_median_trees,
                inc_effective_small_batch_trees=inc_eff_trees,
                inc_primary_trees=inc_primary["num_trees"],
                inc_primary_max_leaves=inc_primary["max_leaves"],
            )
            speed_ok = (median_ok and primary_ok and thresholds_ok) if enforce_speed_guard else True
            candidate.update(
                paired_auc_delta_vs_incumbent=auc_guard["mean_delta"],
                paired_auc_se_vs_incumbent=auc_guard["paired_se"],
                paired_auc_wins_vs_incumbent=auc_guard["wins"],
                required_auc_wins_vs_incumbent=auc_guard["required_wins"],
                min_auc_delta_vs_incumbent=auc_guard["min_delta"],
                auc_eligible_vs_incumbent=auc_guard["eligible"],
                median_speed_eligible_vs_incumbent=median_ok,
                primary_speed_eligible_vs_incumbent=primary_ok,
                fast_plan_thresholds_eligible=thresholds_ok,
                speed_eligible_vs_incumbent=speed_ok,
                eligible_vs_incumbent=(auc_guard["eligible"] and speed_ok) if guard_incumbent else True,
            )

    eligible_names = (
        [name for name in candidates if results[name]["eligible_vs_incumbent"]]
        if guard_incumbent and "incumbent" in results
        else list(candidates)
    )
    winner = ""
    winner_auc = -math.inf
    for name in eligible_names:
        mean_auc = results[name]["mean_auc"]
        if mean_auc > winner_auc or (mean_auc == winner_auc and name == "incumbent"):
            winner, winner_auc = name, mean_auc
    return primary_classifiers[winner], {
        "selected_candidate": winner,
        "confirm_seeds": list(seeds),
        "guard_incumbent": guard_incumbent,
        "enforce_speed_guard": enforce_speed_guard,
        "candidates": results,
    }


_LGBM_ITERATION_ALIASES = frozenset(
    {
        "n_estimators",
        "num_iterations",
        "num_iteration",
        "n_iter",
        "max_iter",
        "num_tree",
        "num_trees",
        "num_round",
        "num_rounds",
        "nrounds",
        "num_boost_round",
    }
)
_LGBM_BOOSTING_KEYS = frozenset({"boosting_type", "boosting", "boost"})
_LGBM_ADDITIVE_BOOSTING_TYPES = frozenset({"gbdt", "goss"})


def _supports_prefix_selection(estimator: Any, search_space: Mapping[str, Any]) -> bool:
    """Return True when LightGBM prefix scoring matches a standalone refit at each checkpoint."""
    if _LGBM_ITERATION_ALIASES & search_space.keys():
        return False
    if _LGBM_BOOSTING_KEYS & search_space.keys():
        return False
    base_params = estimator.get_params()
    if (_LGBM_ITERATION_ALIASES - {"n_estimators"}) & base_params.keys():
        return False
    if (_LGBM_BOOSTING_KEYS - {"boosting_type"}) & base_params.keys():
        return False
    boosting_type = str(base_params.get("boosting_type", "gbdt")).lower()
    return boosting_type in _LGBM_ADDITIVE_BOOSTING_TYPES


class PairwiseModeler:
    """
    Wrapper to learn the pairwise model + hyperparameter optimization

    Parameters
    ----------
    estimator: sklearn compatible classifier
        A binary classifier with fit/predict interface.
        Defaults to LGBMClassifier if not specified. Will be cloned.
    search_space: Dict:
            A hyperopt search space for hyperparam optimization.
            Defaults to an appropriate LGBMClassifier space if not specified.
    monotone_constraints: string
            Monotonic constraints for lightbm only.
            Defaults to None and is not used.
    n_iter: int
        Number of iterations for hyperparam optimization.
    n_jobs: int
        Parallelization for the classifier.
        Note: the hyperopt is serial, but can be made semi-parallel with batch search.
    random_state: int
        Classifier seed during search and the default Hyperopt seed.
    max_leaves: int
        Upper bound on ``num_leaves`` in the default hyperopt search space.
        Defaults to ``DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES`` (64); pass
        ``MAX_QUICKSCORER_LEAVES`` (32) to stay inside QuickScorer or
        ``MAX_FAST_PLAN_LEAVES`` (256) to search the full native fast-plan range.
    max_trees: int
        Training ceiling for each LightGBM prefix search trial.
    prefix_checkpoints: int
        Maximum number of evenly spaced prefixes to score per trial.
    search_seed: int or None
        Hyperopt seed, defaulting to random_state.
    confirm_seeds: sequence of int or None
        Refit finalists at these distinct seeds when more than one is supplied.
        Keep the winning candidate's fit at the first seed.
    confirm_top_k: int
        Maximum number of distinct search candidates to confirm.
    """

    def __init__(
        self,
        estimator: Any | None = None,
        search_space: dict[str, Any] | None = None,
        monotone_constraints: str | None = None,
        n_iter: int = 50,
        n_jobs: int = 16,  # for the model, not the hyperopt
        random_state: int = 42,
        *,
        max_leaves: int = DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES,
        max_trees: int = 500,
        prefix_checkpoints: int = 40,
        search_seed: int | None = None,
        confirm_seeds: Sequence[int] | None = None,
        confirm_top_k: int = 8,
    ):
        from hyperopt import hp
        from hyperopt.pyll import scope
        from lightgbm import LGBMClassifier
        from sklearn.base import clone

        if (
            isinstance(max_leaves, bool)
            or not isinstance(max_leaves, int)
            or not 2 <= max_leaves <= MAX_FAST_PLAN_LEAVES
        ):
            raise ValueError(f"max_leaves must be an int in [2, {MAX_FAST_PLAN_LEAVES}], got {max_leaves!r}")
        for name, value in (
            ("max_trees", max_trees),
            ("prefix_checkpoints", prefix_checkpoints),
            ("confirm_top_k", confirm_top_k),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if search_seed is not None and (
            isinstance(search_seed, bool) or not isinstance(search_seed, int) or search_seed < 0
        ):
            raise ValueError(f"search_seed must be a non-negative int, got {search_seed!r}")
        seeds = tuple(confirm_seeds) if confirm_seeds is not None else ()
        if confirm_seeds is not None and (
            not seeds
            or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("confirm_seeds must contain one or more distinct ints")
        self.max_leaves = max_leaves
        self.max_trees = max_trees
        self.prefix_checkpoints = prefix_checkpoints
        self.search_seed = random_state if search_seed is None else search_seed
        self.confirm_seeds = seeds
        self.confirm_top_k = confirm_top_k

        if estimator is None:
            self.estimator = LGBMClassifier(
                objective="binary",
                metric="auc",  # lightgbm doesn't do F1 directly
                n_jobs=n_jobs,
                verbose=-1,
                tree_learner="data",
                random_state=random_state,
            )
        else:
            self.estimator = clone(estimator)

        self.monotone_constraints = monotone_constraints
        if monotone_constraints is not None and isinstance(self.estimator, LGBMClassifier):
            self.estimator.set_params(monotone_constraints=monotone_constraints, monotone_constraints_method="advanced")

        if search_space is None and isinstance(self.estimator, LGBMClassifier):
            self.estimator.set_params(max_depth=-1)
            num_leaves_space = (
                hp.choice("num_leaves", [max_leaves])
                if max_leaves <= 8
                else scope.int(hp.qloguniform("num_leaves", float(np.log(8)), float(np.log(max_leaves)), 1))
            )
            self.search_space = {
                "learning_rate": hp.loguniform("learning_rate", float(np.log(0.02)), float(np.log(0.25))),
                "num_leaves": num_leaves_space,
                "colsample_bytree": hp.uniform("colsample_bytree", 0.2, 1.0),
                "min_child_samples": scope.int(hp.qloguniform("min_child_samples", float(np.log(10)), 9, 1)),
                "min_child_weight": hp.loguniform("min_child_weight", float(np.log(1e-3)), float(np.log(150.0))),
                "reg_alpha": hp.loguniform("reg_alpha", float(np.log(1e-6)), float(np.log(30.0))),
                "reg_lambda": hp.loguniform("reg_lambda", float(np.log(1e-6)), float(np.log(30.0))),
                "min_split_gain": hp.uniform("min_split_gain", 0.0, 2.0),
            }
            if monotone_constraints is not None:
                self.search_space["monotone_penalty"] = hp.uniform("monotone_penalty", 0.0, 5.0)
        else:
            self.search_space = {} if search_space is None else search_space

        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.best_params: dict[str, Any] | None = None
        self.fitted_num_trees: int | None = None
        self.fitted_total_leaves: int | None = None
        self.fitted_max_leaves: int | None = None
        self.fitted_distinct_thresholds: int | None = None
        self.fitted_max_thresholds_per_feature: int | None = None
        self.confirmation_summary: dict[str, Any] | None = None
        self.hyperopt_trials_store: Trials | dict[Any, Any] | None = None
        self.classifier: Any | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        *,
        feature_names: Sequence[str] | None = None,
        validation_groups: np.ndarray | None = None,
        extra_candidates: Mapping[str, dict[str, Any]] | None = None,
    ) -> Trials | dict[Any, Any]:
        """
        Fits the classifier

        Parameters
        ----------
        X_train: np.ndarray
            feature matrix for the training set
        y_train: np.ndarray
            labels for the training set
        X_val: np.ndarray
            feature matrix for the validation set
        y_val: np.ndarray
            labels for the validation set
        feature_names: optional sequence of str
            column names for the final fit of a LightGBM estimator. Its saved
            booster then names features instead of using Column_N; the trees
            are unchanged.
        validation_groups: optional one-dimensional array of str
            one name per validation row, with both classes per group. Search maximizes
            the unweighted mean of group ROC AUCs, or pooled AUC when omitted.
        extra_candidates: optional mapping from name to LightGBM parameters
            additional recipes to compare against the search finalists.

        Returns
        -------
        Trials: the Trials object from hyperparameter optimization
        """
        from lightgbm import LGBMClassifier
        from sklearn.base import clone

        self.confirmation_summary = None
        classifier = self.estimator
        if self.search_space:
            from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe

            is_lightgbm = isinstance(self.estimator, LGBMClassifier)
            select_prefix = is_lightgbm and _supports_prefix_selection(self.estimator, self.search_space)
            # Route any explicit confirmation seeds or extra candidates through confirmation.
            confirm = is_lightgbm and (bool(self.confirm_seeds) or bool(extra_candidates))
            prefix_fit_params = {
                "n_estimators": self.max_trees,
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
            }

            def obj(params: dict[str, Any]) -> dict[str, Any]:
                params = {k: intify(v) for k, v in params.items()}
                trial = clone(self.estimator)
                if select_prefix:
                    trial.set_params(**(params | prefix_fit_params))
                    iteration_for_tree: dict[int, int] = {}

                    def _record_tree_iteration(env: Any) -> None:
                        trees = int(env.model.num_trees())
                        if trees > 0:
                            iteration_for_tree.setdefault(trees, int(env.iteration) + 1)

                    trial.fit(X_train, y_train, callbacks=[_record_tree_iteration])
                    booster = trial.booster_
                    aucs = [
                        (trees, validation_roc_auc_scores(y_val, probabilities, validation_groups)[0])
                        for trees, probabilities in _prefix_probabilities(
                            booster, X_val, checkpoints=self.prefix_checkpoints, n_jobs=self.n_jobs
                        )
                    ]
                    peak_trees, peak_auc = max(aucs, key=lambda item: item[1])
                    selected_trees, selected_auc = peak_trees, peak_auc
                    selected_iteration = iteration_for_tree.get(selected_trees, selected_trees)
                    _, leaves, max_leaves, thresholds, max_thresholds_per_feature = _fitted_forest_stats(
                        booster, num_iteration=selected_trees
                    )
                    fitted_trees, full_auc = aucs[-1]
                    prefix_curve = [(trees, iteration_for_tree.get(trees, trees), auc) for trees, auc in aucs]
                    return {
                        "loss": -selected_auc,
                        "status": STATUS_OK,
                        "selected_n_estimators": selected_iteration,
                        "selected_num_trees": selected_trees,
                        "fitted_num_trees": fitted_trees,
                        "num_trees": selected_trees,
                        "total_leaves": leaves,
                        "max_leaves": max_leaves,
                        "distinct_thresholds": thresholds,
                        "max_thresholds_per_feature": max_thresholds_per_feature,
                        "selected_auc": selected_auc,
                        "peak_prefix_auc": peak_auc,
                        "full_length_auc": full_auc,
                        "selected_at_last_checkpoint": selected_trees == fitted_trees,
                        "peak_at_last_checkpoint": peak_trees == fitted_trees,
                        "full_fit_saturated_trees": fitted_trees >= self.max_trees,
                        "hit_tree_ceiling": selected_iteration >= self.max_trees,
                        "prefix_curve": prefix_curve,
                        "params": params | {"n_estimators": selected_iteration},
                    }
                trial.set_params(**params)
                trial.fit(X_train, y_train)
                y_pred_proba = np.asarray(trial.predict_proba(X_val), dtype=np.float64)[:, 1]
                num_trees, total_leaves = _fitted_forest_size(trial)
                result = {
                    "loss": -validation_roc_auc_scores(y_val, y_pred_proba, validation_groups)[0],
                    "status": STATUS_OK,
                    "num_trees": num_trees,
                    "total_leaves": total_leaves,
                }
                if confirm:
                    result["params"] = params
                return result

            self.hyperopt_trials_store = Trials()
            chosen_vals = fmin(
                fn=obj,
                space=self.search_space,
                algo=tpe.suggest,
                max_evals=self.n_iter,
                trials=self.hyperopt_trials_store,
                rstate=np.random.default_rng(self.search_seed),
            )
            assert isinstance(self.hyperopt_trials_store, Trials)
            if confirm:
                finalists: dict[str, dict[str, Any]] = {}
                finalist_ceiling: dict[str, dict[str, bool]] = {}
                for result in sorted(self.hyperopt_trials_store.results, key=lambda result: result["loss"]):
                    params = result["params"]
                    if params in finalists.values():
                        continue
                    name = f"search_{len(finalists) + 1}"
                    finalists[name] = params
                    finalist_ceiling[name] = {
                        "hit_tree_ceiling": bool(result.get("hit_tree_ceiling", False)),
                        "selected_at_last_checkpoint": bool(result.get("selected_at_last_checkpoint", False)),
                        "peak_at_last_checkpoint": bool(result.get("peak_at_last_checkpoint", False)),
                        "full_fit_saturated_trees": bool(result.get("full_fit_saturated_trees", False)),
                    }
                    if len(finalists) == self.confirm_top_k:
                        break
                extras = dict(extra_candidates or {})
                if finalists.keys() & extras.keys():
                    raise ValueError("Extra candidate names must be distinct from search finalist names")
                confirmed_candidates = finalists | extras
                effective_seeds = tuple(self.confirm_seeds or (self.random_state,))
                classifier, summary = confirm_pairwise_candidates(
                    classifier,
                    confirmed_candidates,
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    seeds=effective_seeds,
                    n_jobs=self.n_jobs,
                    feature_names=feature_names,
                    validation_groups=validation_groups,
                )
                trial_results = self.hyperopt_trials_store.results
                summary["trial_ceiling_stats"] = {
                    "total_trials": len(trial_results),
                    "hit_tree_ceiling_count": sum(bool(r.get("hit_tree_ceiling", False)) for r in trial_results),
                    "selected_at_last_checkpoint_count": sum(
                        bool(r.get("selected_at_last_checkpoint", False)) for r in trial_results
                    ),
                    "peak_at_last_checkpoint_count": sum(
                        bool(r.get("peak_at_last_checkpoint", False)) for r in trial_results
                    ),
                    "full_fit_saturated_trees_count": sum(
                        bool(r.get("full_fit_saturated_trees", False)) for r in trial_results
                    ),
                }
                summary["any_search_finalist_hit_tree_ceiling"] = any(
                    flags["hit_tree_ceiling"] for flags in finalist_ceiling.values()
                )
                for name, flags in finalist_ceiling.items():
                    summary["candidates"][name].update(flags)
                self.confirmation_summary = summary
                selected = summary["selected_candidate"]
                self.best_params = confirmed_candidates[selected] | {"random_state": effective_seeds[0]}
            elif select_prefix:
                self.best_params = self.hyperopt_trials_store.best_trial["result"]["params"] | {
                    "random_state": self.random_state
                }
                classifier = clone(self.estimator).set_params(
                    **(
                        self.best_params
                        | prefix_fit_params
                        | {"n_estimators": self.best_params["n_estimators"], "random_state": self.random_state}
                    )
                )
            else:
                best_params = space_eval(self.search_space, chosen_vals)
                self.best_params = {k: intify(v) for k, v in best_params.items()}
                classifier.set_params(**self.best_params)
        else:
            self.best_params = {}
            self.hyperopt_trials_store = {}

        # Confirmation already fit the winner on training rows with the shipped feature names.
        self.classifier = (
            _fit_classifier(classifier, X_train, y_train, feature_names)
            if self.confirmation_summary is None
            else classifier
        )
        self.estimator = self.classifier
        (
            self.fitted_num_trees,
            self.fitted_total_leaves,
            self.fitted_max_leaves,
            self.fitted_distinct_thresholds,
            self.fitted_max_thresholds_per_feature,
        ) = _fitted_forest_stats(self.classifier)

        assert self.hyperopt_trials_store is not None
        return self.hyperopt_trials_store

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.classifier is not None, "You need to call fit first"
        return self.classifier.predict_proba(_validated_classifier_features(self.classifier, X))


def intify(x):
    """Hyperopt is bad at ints..."""
    if hasattr(x, "is_integer") and x.is_integer():
        return int(x)
    else:
        return x


class FastCluster:
    """
    A scikit-learn compatible wrapper for fastcluster.

    It implements the parameter API that ``sklearn.base.clone`` uses, without
    importing scikit-learn, so prediction processes start faster.
    Inputs:
        linkage: string (default="average")
            Agglomerative linkage method. Defaults to "average".
            Must be one of "'complete', 'average', 'single,
            'weighted', 'ward', 'centroid', 'median'."
        eps: float (default=0.5)
            Cutoff used to determine number of clusters.
        preserve_input: bool (default=True)
            Whether to preserve the X input or modify in place.
        close_pair_bonus: float (default=0.0)
            Amount each close pair lowers the average distance of two clusters.
            Zero keeps plain linkage. Requires average linkage over condensed
            distances. See ``constrained_linkage``.
        close_pair_distance: float (default=0.0)
            Model distances under this value are close pairs.
        input_as_observation_matrix: bool (default=False)
            If True, the input to fit/transform must be a 2-D array
            of observation vectors (N by d). If False input to fit/transform
            must be a 1-D condensed distance matrix, then it must be a
            (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix, and
            d is the dimensionality of the vector space.

    Note: FastCluster does *not* support two-dimensional distance matrices
    as input. They *must* be flattened. For more details, please see:
    https://cran.r-project.org/web/packages/fastcluster/vignettes/fastcluster.pdf
    """

    # Class defaults keep objects pickled before these parameters existed usable.
    close_pair_bonus: float = 0.0
    close_pair_distance: float = 0.0

    def __init__(
        self,
        linkage: str = "average",
        eps: float = 0.5,
        preserve_input: bool = True,
        input_as_observation_matrix: bool = False,
        close_pair_bonus: float = 0.0,
        close_pair_distance: float = 0.0,
    ):
        if linkage not in {
            "complete",
            "average",
            "weighted",
            "ward",
            "centroid",
            "median",
            "single",
        }:
            raise ValueError(
                "The 'linkage' parameter has to be one of: "
                + "'single', complete', 'average', 'weighted', 'ward', 'centroid', 'median'."
            )

        self.linkage = linkage
        self.eps = eps
        self.preserve_input = preserve_input
        self.input_as_observation_matrix = input_as_observation_matrix
        self.close_pair_bonus = close_pair_bonus
        self.close_pair_distance = close_pair_distance
        self.labels_ = None

    @classmethod
    def _get_param_names(cls) -> list[str]:
        """Return the constructor parameter names, sorted as scikit-learn sorts them."""
        parameters = inspect.signature(cls.__init__).parameters.values()
        return sorted(parameter.name for parameter in parameters if parameter.name != "self")

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the constructor parameters, as ``sklearn.base.BaseEstimator.get_params`` does.

        Args:
            deep: Accepted for scikit-learn compatibility; no parameter is an estimator.
        """
        del deep
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> FastCluster:
        """Set constructor parameters, as ``sklearn.base.BaseEstimator.set_params`` does.

        Raises:
            ValueError: A name is not a constructor parameter.
        """
        valid = self._get_param_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"Invalid parameter {name!r} for estimator {self}. Valid parameters are: {valid!r}.")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = {
            parameter.name: parameter.default
            for parameter in inspect.signature(type(self).__init__).parameters.values()
            if parameter.name != "self"
        }
        changed = ", ".join(
            f"{name}={value!r}" for name, value in self.get_params().items() if value != defaults.get(name)
        )
        return f"{type(self).__name__}({changed})"

    def fit(self, X: np.ndarray) -> FastCluster:
        """
        Fit the estimator on input data. The results are stored in self.labels_.
        Parameters
        ----------
        X: np.array
            The input may be either a 1-D condensed distance matrix
            or a 2-D array of observation vectors. If X is a 1-D condensed distance
            matrix, then it must be (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix. If X is 2-D
            then the flag `input_as_observation_matrix` must be set to True in init.
        Returns
        -------
        self
        """
        self.labels_ = cut_linkage(self.linkage_matrix(X), self.eps)
        return self

    def linkage_matrix(self, X: np.ndarray) -> np.ndarray:
        """Return the linkage of `X` that `fit` cuts at `eps`.

        Parameters
        ----------
        X: np.array
            The input that `fit` takes.

        Returns
        -------
        np.ndarray: the SciPy linkage matrix
        """
        X = np.asarray(X)
        if len(X.shape) == 1 and self.input_as_observation_matrix:
            raise ValueError(
                "Input to fit is one-dimensional, but input_as_observation_matrix flag is set to True. "
                "If you intended to pass in an observation matrix, it must be 2-D (N x feature_dimension)."
            )
        elif len(X.shape) == 2 and not self.input_as_observation_matrix:
            raise ValueError(
                "Input to fit is two-dimensional, but input_as_observation_matrix flag is set to False. "
                "If you intended to pass in a distance matrix, it must be flattened (1-D)."
            )
        elif len(X.shape) > 2:
            raise ValueError("The input to fit can only be one-dimensional or two-dimensional.")
        bonus, close = float(self.close_pair_bonus), float(self.close_pair_distance)
        if not 0.0 <= bonus <= MAX_CLOSE_PAIR_BONUS or not 0.0 <= close <= 1.0 or (bonus > 0 and close <= 0):
            raise ValueError(
                f"close_pair_bonus must be within [0, {MAX_CLOSE_PAIR_BONUS:g}] and close_pair_distance within "
                f"[0, 1], and positive with a bonus; got {bonus!r}, {close!r}"
            )
        if bonus > 0 and (self.linkage != "average" or self.input_as_observation_matrix):
            # The bonus is defined on an average of pair distances.
            raise ValueError("close_pair_bonus requires average linkage over condensed distances")
        if self.input_as_observation_matrix:
            # The pairwise distances are this call's own array, so linkage works in them.
            # fastcluster.linkage derives the same Euclidean distances and then copies them.
            return _linkage_in_place(euclidean_condensed(X), self.linkage)
        return constrained_linkage(
            X,
            self.linkage,
            preserve_input=self.preserve_input,
            close_pair_bonus=bonus,
            close_pair_distance=close,
        )

    def fit_transform(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        **fit_params: Any,
    ) -> np.ndarray:
        """
        Fit the estimator on input data, and returns results.
        Parameters
        ----------
        X: np.array
            The input may be either a 1-D condensed distance matrix
            or a 2-D array of observation vectors. If X is a 1-D condensed distance
            matrix, then it must be (N choose 2) sized vector, where N is the number
            of original observations paired in the distance matrix.
        Returns
        -------
        np.array: A N-length array of clustering labels.
        """
        del y, fit_params
        self.fit(X)
        return self.labels_  # type: ignore

    def transform(self, X: np.ndarray):
        raise NotImplementedError("FastCluster has no inductive mode. Use 'fit' or 'fit_transform' instead.")


def clone_cluster_model(cluster_model: FastCluster) -> FastCluster:
    """Return an unfitted FastCluster with the same parameters, without importing scikit-learn."""
    return type(cluster_model)(**cluster_model.get_params())
