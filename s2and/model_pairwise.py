from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterator, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
from _fastcluster import linkage_wrap as _fastcluster_linkage_wrap

from s2and.consts import HARD_LINKAGE_DISTANCE, LARGE_DISTANCE, MAX_FAST_PLAN_LEAVES

# Prediction needs none of scikit-learn, LightGBM, or pandas. Training code imports them where it uses
# them, because together they add about 1.5 s to every new prediction process.
if TYPE_CHECKING:
    from hyperopt import Trials
    from lightgbm import Booster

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


_NUM_LEAVES_RE = re.compile(r"^num_leaves=(\d+)$", re.MULTILINE)


def _fitted_forest_size(estimator: Any) -> tuple[int | None, int | None]:
    """Return ``(num_trees, total_leaves)`` for a fitted LightGBM estimator, or ``(None, None)``."""
    try:
        booster = lightgbm_booster(estimator)
    except TypeError:
        return None, None
    num_trees = int(booster.num_trees())
    leaf_counts = [int(match) for match in _NUM_LEAVES_RE.findall(booster.model_to_string())]
    total_leaves = sum(leaf_counts) if len(leaf_counts) == num_trees else None
    return num_trees, total_leaves


def _select_best_hyperopt_trial(
    trials: Any,
    *,
    auc_tie_break_tolerance: float,
) -> tuple[dict[str, Any], float]:
    """Select the winning hyperopt trial, preferring smaller forests within ``auc_tie_break_tolerance``."""
    from hyperopt import STATUS_OK

    ok_trials = [
        trial
        for trial in trials.trials
        if trial.get("result", {}).get("status") == STATUS_OK
        and trial["result"].get("loss") is not None
        and np.isfinite(float(trial["result"]["loss"]))
    ]
    if not ok_trials:
        raise RuntimeError("Hyperopt finished with no successful trials")
    best_loss = min(float(trial["result"]["loss"]) for trial in ok_trials)
    best_raw_auc = -best_loss
    if auc_tie_break_tolerance <= 0.0:
        winner = min(ok_trials, key=lambda trial: (float(trial["result"]["loss"]), int(trial["tid"])))
        return winner, best_raw_auc
    cutoff = best_loss + auc_tie_break_tolerance
    near_best = [trial for trial in ok_trials if float(trial["result"]["loss"]) <= cutoff]

    def _rank(trial: dict[str, Any]) -> tuple[int, int, int, float, int]:
        result = trial["result"]
        total_leaves = result.get("total_leaves")
        num_trees = result.get("num_trees")
        has_size = 0 if (total_leaves is not None and num_trees is not None) else 1
        return (
            has_size,
            int(total_leaves) if total_leaves is not None else 0,
            int(num_trees) if num_trees is not None else 0,
            float(result["loss"]),
            int(trial["tid"]),
        )

    return min(near_best, key=_rank), best_raw_auc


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
        Random state for classifier and hyperopt.
    max_leaves: int
        Upper bound on ``num_leaves`` in the default hyperopt search space.
        Defaults to ``MAX_FAST_PLAN_LEAVES``; pass ``MAX_QUICKSCORER_LEAVES`` to
        keep every fitted tree inside the QuickScorer kernel.
    auc_tie_break_tolerance: float
        When positive, prefer the trial with the fewest fitted leaves (then trees)
        among all hyperopt trials within this validation ROC-AUC of the best trial.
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
        max_leaves: int = MAX_FAST_PLAN_LEAVES,
        auc_tie_break_tolerance: float = 0.0,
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
        if (
            isinstance(auc_tie_break_tolerance, bool)
            or not isinstance(auc_tie_break_tolerance, (int, float))
            or not np.isfinite(float(auc_tie_break_tolerance))
            or float(auc_tie_break_tolerance) < 0.0
        ):
            raise ValueError(
                f"auc_tie_break_tolerance must be a finite non-negative float, got {auc_tie_break_tolerance!r}"
            )
        self.max_leaves = max_leaves
        self.auc_tie_break_tolerance = float(auc_tie_break_tolerance)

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

        if search_space is None:
            log_upper = float(np.log(max_leaves))
            log_lower = min(2.0, log_upper)
            self.search_space = {
                "learning_rate": hp.loguniform("learning_rate", -7, 0),
                "num_leaves": scope.int(hp.qloguniform("num_leaves", log_lower, log_upper, 1)),
                "colsample_bytree": hp.uniform("colsample_bytree", 0.5, 1),
                "subsample": hp.uniform("subsample", 0.5, 1),
                "min_child_samples": scope.int(hp.qloguniform("min_child_samples", 3, 9, 1)),
                "min_child_weight": hp.loguniform("min_child_weight", -16, 5),
                "reg_alpha": hp.loguniform("reg_alpha", -16, 2),
                "reg_lambda": hp.loguniform("reg_lambda", -16, 2),
                "n_estimators": scope.int(hp.quniform("n_estimators", 1000, 2500, 1)),
                "max_depth": scope.int(hp.quniform("max_depth", 1, 100, 1)),
                "min_split_gain": hp.uniform("min_split_gain", 0, 2),
            }
        else:
            self.search_space = search_space

        self.monotone_constraints = monotone_constraints
        if self.monotone_constraints is not None and isinstance(self.estimator, LGBMClassifier):
            self.estimator.set_params(
                monotone_constraints=self.monotone_constraints, monotone_constraints_method="advanced"
            )
            self.search_space["monotone_penalty"] = hp.uniform("monotone_penalty", 0, 5)

        self.n_iter = n_iter
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.best_params: dict | None = None
        self.best_raw_validation_roc_auc: float | None = None
        self.fitted_num_trees: int | None = None
        self.fitted_total_leaves: int | None = None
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

        Returns
        -------
        Trials: the Trials object from hyperparameter optimization
        """
        if len(self.search_space) > 0:
            from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe
            from sklearn.metrics import roc_auc_score

            def obj(params):
                params = {k: intify(v) for k, v in params.items()}
                self.estimator.set_params(**params)
                self.estimator.fit(X_train, y_train)
                y_pred_proba = np.asarray(self.estimator.predict_proba(X_val), dtype=np.float64)[:, 1]
                num_trees, total_leaves = _fitted_forest_size(self.estimator)
                return {
                    "loss": -float(roc_auc_score(y_val, y_pred_proba)),
                    "status": STATUS_OK,
                    "num_trees": num_trees,
                    "total_leaves": total_leaves,
                }

            self.hyperopt_trials_store = Trials()
            _ = fmin(
                fn=obj,
                space=self.search_space,
                algo=tpe.suggest,
                max_evals=self.n_iter,
                trials=self.hyperopt_trials_store,
                rstate=np.random.default_rng(self.random_state),
            )
            assert isinstance(self.hyperopt_trials_store, Trials)
            winner, self.best_raw_validation_roc_auc = _select_best_hyperopt_trial(
                self.hyperopt_trials_store,
                auc_tie_break_tolerance=self.auc_tie_break_tolerance,
            )
            if self.auc_tie_break_tolerance == 0.0:
                chosen_vals = self.hyperopt_trials_store.argmin
            else:
                chosen_vals = {key: vals[0] for key, vals in winner["misc"]["vals"].items() if vals}
            best_params = space_eval(self.search_space, chosen_vals)
            self.best_params = {k: intify(v) for k, v in best_params.items()}
            self.estimator.set_params(**self.best_params)
        else:
            self.best_params = {}
            self.best_raw_validation_roc_auc = None
            self.hyperopt_trials_store = {}

        # refitting but only on training data so as not to leak anything
        # Only this fit is kept, so only it needs names; the trials score unnamed arrays.
        if feature_names is None:
            self.classifier = self.estimator.fit(X_train, y_train)
        else:
            self.classifier = self.estimator.fit(X_train, y_train, feature_name=[str(name) for name in feature_names])
        self.fitted_num_trees, self.fitted_total_leaves = _fitted_forest_size(self.classifier)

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
