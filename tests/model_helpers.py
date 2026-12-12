"""Deterministic native pair scorers for clustering policy tests."""

import itertools
import math
import tempfile
from pathlib import Path

from s2and.featurizer import FeaturizationInfo
from s2and.production_model import NativeLightGBMBinaryClassifier

# Native classifiers load their booster from a file; these live until the process exits.
_MODEL_DIRECTORY = tempfile.TemporaryDirectory(prefix="s2and_test_models_")
_MODEL_NUMBERS = itertools.count()

_HEADER = (
    "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx={max_index}\nobjective=binary sigmoid:1\n"
)


def _feature_count(features: FeaturizationInfo | int) -> int:
    return features if isinstance(features, int) else len(features.selected_feature_indices())


def _leaf_value(distance: float) -> float:
    """Return the raw score whose sigmoid is the same-author probability `1 - distance`."""
    if distance <= 0.0:
        return 1000.0
    if distance >= 1.0:
        return -1000.0
    return math.log((1.0 - distance) / distance)


def native_classifier(trees: str, features: FeaturizationInfo | int) -> NativeLightGBMBinaryClassifier:
    """Return a native classifier over LightGBM tree text for a model of `features` columns."""
    model_path = Path(_MODEL_DIRECTORY.name) / f"model_{next(_MODEL_NUMBERS)}.txt"
    header = _HEADER.format(max_index=_feature_count(features) - 1)
    model_path.write_text(f"{header}{trees}end of trees\n", encoding="utf-8", newline="\n")
    return NativeLightGBMBinaryClassifier(model_path, n_jobs=1)


def constant_distance_classifier(
    distance: float = 0.3, *, features: FeaturizationInfo | int
) -> NativeLightGBMBinaryClassifier:
    """Return a native classifier that scores every pair at `distance`, to float rounding."""
    return native_classifier(f"Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value={_leaf_value(distance)!r}\n", features)


def threshold_distance_classifier(
    feature: int,
    threshold: float,
    *,
    at_most: float,
    above: float,
    features: FeaturizationInfo | int,
) -> NativeLightGBMBinaryClassifier:
    """Return a native classifier that splits one model column at `threshold`.

    A pair scores `at_most` when its value is at most `threshold` or missing, else `above`.
    """
    trees = (
        "Tree=0\nnum_leaves=2\nnum_cat=0\n"
        f"split_feature={feature}\nthreshold={threshold!r}\ndecision_type=10\n"
        "left_child=-1\nright_child=-2\n"
        f"leaf_value={_leaf_value(at_most)!r} {_leaf_value(above)!r}\n"
    )
    return native_classifier(trees, features)
