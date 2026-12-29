"""Train the pairwise half of a native production model bundle.

Search independently by mean benchmark validation AUC or replay fixed
parameters. Both routes save a pairwise-only bundle with pending EPS.
Stamp the training linkage before constructing linker tasks.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and import model_pairwise  # noqa: E402
from s2and.arrow_inputs import ArrowDataset  # noqa: E402
from s2and.consts import MAX_FAST_PLAN_LEAVES  # noqa: E402
from s2and.data import ANDData, _map_fixed_pair_labels  # noqa: E402
from s2and.feature_port import (  # noqa: E402
    build_verified_rust_featurizer,
    featurize_pairs_with_rust,
)
from s2and.featurizer import (  # noqa: E402
    DEFAULT_FEATURE_GROUPS,
    DEFAULT_NAMELESS_FEATURE_GROUPS,
    FeaturizationInfo,
    TupleOfArrays,
    resolve_selection_pairs,
)
from s2and.model import Clusterer, FastCluster, PairwiseModeler  # noqa: E402
from s2and.model_pairwise import _validate_native_lightgbm_model  # noqa: E402
from s2and.production_bundle import write_pairwise_production_bundle  # noqa: E402
from s2and.production_bundle_contract import PENDING_EPS_CALIBRATION, PENDING_PAIRWISE_EPS  # noqa: E402
from s2and.production_training_contract import (  # noqa: E402
    ModelDataset,
    ProductionArtifactAuthority,
    block_membership_sha256,
    load_model_plan,
    load_packaged_artifact_authority,
)
from scripts.common.arrow_roots import relative_artifact_path  # noqa: E402
from scripts.common.plan_datasets import (  # noqa: E402
    development_split_members,
    load_development_dataset,
    open_plan_arrow,
    plan_unknown_signatures,
    require_arrow_plan,
)
from scripts.common.unknown_signatures import (  # noqa: E402
    LabeledPair,
    augmented_unknown_ids,
    exclude_unknown_pairs,
)
from scripts.pairwise.augmented_leakage import (  # noqa: E402
    require_declared_sources,
    require_training_members,
    require_validation_members,
    source_members,
)
from scripts.pairwise.production_supervision import (  # noqa: E402
    LoadedExtraMainTrain,
    load_extra_main_train_bundle,
)

logger = logging.getLogger("s2and")

DEFAULT_TRAIN_PAIRS_SIZE = 100_000
DEFAULT_VALIDATION_PAIRS_SIZE = 10_000
DEFAULT_RANDOM_SEED = 1111
# Fit seed for a fixed-parameter file that pins no ``random_state``.
DEFAULT_SEARCH_FIT_SEED = 42


@dataclass(frozen=True, slots=True)
class PairwisePreflightPlan:
    """Validated, read-only launch plan created before artifact or dataset loading."""

    output_dir: Path
    release_version: str
    dataset_names: tuple[str, ...]
    datasets: Mapping[str, ModelDataset]
    release_root: Path
    model_plan_content_sha256: str
    arrow_dirs: Mapping[str, Path]
    matrix_work_dir: Path
    matrix_work_free_bytes: int
    total_ram_bytes: int | None
    extra_main_train: LoadedExtraMainTrain | None = None
    extra_main_train_repeat: int = 1


def _canonical_training_artifact_hashes(authority: ProductionArtifactAuthority) -> dict[str, str]:
    """Validate canonical count artifacts and return their immutable bindings."""

    orcid_counts = authority.orcid_prefix_counts
    if orcid_counts.name_tuples_sha256 != authority.name_tuples.data_sha256:
        raise RuntimeError("ORCID prefix counts were generated from a different canonical name-tuple artifact")
    return authority.hashes


def _positive_int_arg(args: argparse.Namespace, name: str) -> int:
    value = int(getattr(args, name))
    if value <= 0:
        option = name.replace("_", "-")
        raise SystemExit(f"--{option} must be positive, got {value}")
    return value


def _preflight_matrix_work_dir(path: Path) -> int:
    """Verify the scratch directory and return its measured free capacity."""

    if not path.is_dir():
        raise SystemExit(f"--matrix-work-dir must name an existing directory: {path}")
    if next(path.iterdir(), None) is not None:
        raise SystemExit(f"--matrix-work-dir must be empty: {path}")

    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".s2and_preflight_", dir=path) as probe:
            probe.write(b"s2and matrix-work preflight\n")
            probe.flush()
            os.fsync(probe.fileno())
    except OSError as exc:
        raise SystemExit(f"--matrix-work-dir is not writable: {path}: {exc}") from exc
    return int(shutil.disk_usage(path).free)


def _preflight_pairwise(args: argparse.Namespace) -> PairwisePreflightPlan:
    """Resolve every launch input without loading artifacts or ANDData."""

    for numeric_arg in (
        "n_jobs",
        "train_pairs_size",
        "validation_pairs_size",
    ):
        _positive_int_arg(args, numeric_arg)
    if int(args.random_seed) < 0:
        raise SystemExit(f"--random-seed must be non-negative, got {args.random_seed}")
    if not bool(args.run_full):
        raise SystemExit("production training requires --run-full")
    model_seed = getattr(args, "model_seed", None)
    if model_seed is not None and model_seed < 0:
        raise SystemExit("--model-seed must be a non-negative integer")
    output_dir = Path(args.output_dir).resolve()
    if getattr(args, "search_dir", None) is not None:
        search_dir = args.search_dir.resolve()
        if search_dir.exists() or search_dir.is_relative_to(output_dir) or output_dir.is_relative_to(search_dir):
            raise SystemExit("--search-dir must name a new directory separate from --output-dir")
        _positive_int_arg(args, "trials_per_head")
        _positive_int_arg(args, "trees")
        _positive_int_arg(args, "top_k_candidates")
        if not 8 <= args.max_leaves <= MAX_FAST_PLAN_LEAVES:
            raise SystemExit(f"Use --max-leaves in [8, {MAX_FAST_PLAN_LEAVES}]")
    else:
        _load_fixed_parameters(args.fixed_parameters, model_seed=model_seed)
    if output_dir.exists():
        raise SystemExit(f"--output-dir must name a new directory: {output_dir}")
    if output_dir.parent.exists() and not output_dir.parent.is_dir():
        raise SystemExit(f"--output-dir parent must be a directory: {output_dir.parent}")
    matrix_work_dir = Path(args.matrix_work_dir).resolve()
    matrix_work_free_bytes = _preflight_matrix_work_dir(matrix_work_dir)

    requested_total_ram = args.total_ram_bytes
    if requested_total_ram is not None and int(requested_total_ram) <= 0:
        raise SystemExit(f"--total-ram-bytes must be positive, got {requested_total_ram}")

    if args.model_plan is None:
        raise SystemExit("production training requires --model-plan")
    model_plan_path = Path(args.model_plan).resolve()
    model_plan = load_model_plan(model_plan_path)
    try:
        require_arrow_plan(model_plan.datasets)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    dataset_names = tuple(model_plan.datasets)
    if "augmented" in model_plan.datasets and model_plan.datasets["augmented"].split_mode != "fixed_pairs":
        raise SystemExit("model plan augmented dataset requires fixed train and validation pairs")
    if not any(dataset.split_mode == "random_blocks" for dataset in model_plan.datasets.values()):
        raise SystemExit("model plan requires a random-block benchmark for validation")

    # The plan binds each Arrow manifest by digest, and ArrowDataset.open verifies the files.
    arrow_dirs = {name: model_plan.datasets[name].files["arrow"].parent for name in dataset_names}

    extra_main_train_arg = getattr(args, "extra_main_train", None)
    extra_main_train_repeat = int(getattr(args, "extra_main_train_repeat", 1))
    if extra_main_train_repeat <= 0:
        raise SystemExit(f"--extra-main-train-repeat must be positive, got {extra_main_train_repeat}")
    if extra_main_train_arg is None and extra_main_train_repeat != 1:
        raise SystemExit("--extra-main-train-repeat requires --extra-main-train")
    extra_main_train: LoadedExtraMainTrain | None = None
    if extra_main_train_arg is not None:
        try:
            extra_main_train = load_extra_main_train_bundle(Path(extra_main_train_arg))
        except (OSError, TypeError, ValueError) as error:
            raise SystemExit(str(error)) from error

    return PairwisePreflightPlan(
        output_dir=output_dir,
        release_version=model_plan.release_version,
        dataset_names=dataset_names,
        datasets=model_plan.datasets,
        release_root=model_plan_path.parent.parent,
        model_plan_content_sha256=model_plan.content_sha256,
        arrow_dirs=arrow_dirs,
        matrix_work_dir=matrix_work_dir,
        matrix_work_free_bytes=matrix_work_free_bytes,
        total_ram_bytes=None if requested_total_ram is None else int(requested_total_ram),
        extra_main_train=extra_main_train,
        extra_main_train_repeat=extra_main_train_repeat,
    )


def _training_config(
    args: argparse.Namespace,
    plan: PairwisePreflightPlan,
    *,
    artifact_hashes: Mapping[str, str],
    fixed_parameters: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    model_seed_by_head = {
        head: parameters.get("random_state", DEFAULT_SEARCH_FIT_SEED) for head, parameters in fixed_parameters.items()
    }
    config = {
        "dataset_inputs": {
            name: {
                "arrow_dir": relative_artifact_path(plan.arrow_dirs[name], plan.release_root),
                "files": {
                    role: relative_artifact_path(path, plan.release_root)
                    for role, path in plan.datasets[name].files.items()
                },
                "split_mode": plan.datasets[name].split_mode,
            }
            for name in plan.dataset_names
        },
        "featurization_backend": "rust_from_model_plan_arrow",
        "features_to_use": list(DEFAULT_FEATURE_GROUPS),
        "training_scope": "production_full",
        "input_artifact_hashes": {str(key): str(value) for key, value in artifact_hashes.items()},
        "n_jobs": int(args.n_jobs),
        "nan_policy": "preserve_nan",
        "nameless_features_to_use": list(DEFAULT_NAMELESS_FEATURE_GROUPS),
        "model_plan_content_sha256": plan.model_plan_content_sha256,
        "data_random_seed": int(args.random_seed),
        "model_random_seed": model_seed_by_head["main"],
        "model_random_seeds_by_head": model_seed_by_head,
        "source_dataset_names": list(plan.dataset_names),
        "train_pairs_size": int(args.train_pairs_size),
        "uses_monotone_constraints": True,
        "validation_pairs_size": int(args.validation_pairs_size),
    }
    if plan.extra_main_train is not None:
        config["extra_main_train"] = {
            "manifest_sha256": plan.extra_main_train.manifest_sha256,
            "npz_sha256": plan.extra_main_train.npz_sha256,
            "name_counts_manifest_sha256": plan.extra_main_train.name_counts_manifest_sha256,
            "rows": plan.extra_main_train.rows,
            "repeat": int(plan.extra_main_train_repeat),
            "effective_rows": int(plan.extra_main_train.rows * plan.extra_main_train_repeat),
            "positives": plan.extra_main_train.positives,
            "negatives": plan.extra_main_train.negatives,
            "nameless_untouched": True,
            "sources": plan.extra_main_train.sources,
        }
    return config


def _require_disk_for_write(path: Path, payload_bytes: int) -> None:
    """Fail immediately when the next concrete matrix write cannot fit."""

    required_bytes = int(payload_bytes) + 4096
    free_bytes = int(shutil.disk_usage(path.parent).free)
    if free_bytes < required_bytes:
        raise OSError(
            f"Insufficient disk for matrix write {path}: required_bytes={required_bytes} free_bytes={free_bytes}"
        )


def _stage_array(path: Path, values: np.ndarray) -> Path:
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise TypeError(f"Cannot stage object array at {path}")
    _require_disk_for_write(path, int(array.nbytes))
    np.save(path, array, allow_pickle=False)
    return path


def _stage_dataset_features(
    root: Path,
    dataset_name: str,
    *,
    train: TupleOfArrays,
    val: TupleOfArrays | None,
) -> dict[str, Path]:
    dataset_root = root / dataset_name
    dataset_root.mkdir()
    arrays: dict[str, Path] = {}
    for split_name, split in (("train", train), ("val", val)):
        if split is None:
            continue
        features, labels, nameless_features = split
        if nameless_features is None:
            raise RuntimeError(f"Expected nameless {split_name} features for dataset {dataset_name!r}")
        for role, values in (
            (f"X_{split_name}", features),
            (f"y_{split_name}", labels),
            (f"nameless_X_{split_name}", nameless_features),
        ):
            arrays[role] = _stage_array(dataset_root / f"{role}.npy", values)
    return arrays


def _featurize_selection(
    dataset: ANDData,
    arrow_dataset: ArrowDataset,
    featurizer_info: FeaturizationInfo,
    *,
    name_counts_manifest_sha256: str,
    n_jobs: int,
    nameless_featurizer_info: FeaturizationInfo,
    total_ram_bytes: int | None,
    unknown_signature_ids: frozenset[str] = frozenset(),
    include_validation: bool = True,
) -> tuple[TupleOfArrays, TupleOfArrays | None]:
    """Featurize release train/validation pairs and never resolve a test split.

    The Arrow-backed dataset selects the pairs. A Rust featurizer built only for the
    selected pairs' signatures computes their features.
    """

    # Check split disjointness even for augmentation. Only benchmarks need a validation matrix.
    train_pairs, val_pairs = resolve_selection_pairs(dataset)
    if not include_validation:
        val_pairs = []
    selected_counts = (len(train_pairs), len(val_pairs))
    train_pairs = exclude_unknown_pairs(train_pairs, unknown_signature_ids)
    val_pairs = exclude_unknown_pairs(val_pairs, unknown_signature_ids)
    logger.info(
        "unknown pair exclusions dataset=%s train=%d validation=%d",
        dataset.name,
        selected_counts[0] - len(train_pairs),
        selected_counts[1] - len(val_pairs),
    )
    rust_featurizer = build_verified_rust_featurizer(
        dataset,
        arrow_dataset,
        signature_ids={sid for pairs in (train_pairs, val_pairs) for left, right, _ in pairs for sid in (left, right)},
        name_counts_manifest_sha256=name_counts_manifest_sha256,
        num_threads=n_jobs,
    )

    def features(pairs: list[LabeledPair]) -> TupleOfArrays:
        return featurize_pairs_with_rust(
            rust_featurizer,
            pairs,
            featurizer_info,
            nameless_featurizer_info=nameless_featurizer_info,
            n_jobs=n_jobs,
            total_ram_bytes=total_ram_bytes,
        )

    return features(train_pairs), features(val_pairs) if include_validation else None


def _load_staged_array(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False, mmap_mode="r")


def _finite_validation_roc_auc(value: Any) -> float:
    metric = float(value)
    if not np.isfinite(metric):
        raise RuntimeError("selected validation ROC AUC must be finite")
    return metric


def _concatenate_staged_arrays(
    output_path: Path,
    arrays: list[Path],
) -> Path:
    if not arrays:
        raise ValueError(f"Cannot assemble empty union array at {output_path}")
    sources = [_load_staged_array(path) for path in arrays]
    trailing_shape = sources[0].shape[1:]
    if any(source.shape[1:] != trailing_shape for source in sources[1:]):
        raise ValueError("Cannot concatenate arrays with different shapes")
    shape = (sum(source.shape[0] for source in sources), *trailing_shape)
    if shape[0] <= 0:
        raise ValueError(f"Union array must contain at least one row: {output_path}")

    dtype = np.result_type(*(source.dtype for source in sources))
    _require_disk_for_write(output_path, int(np.prod(shape, dtype=np.int64) * dtype.itemsize))
    union = np.lib.format.open_memmap(output_path, mode="w+", dtype=dtype, shape=shape)
    offset = 0
    for source in sources:
        next_offset = offset + source.shape[0]
        union[offset:next_offset] = source
        offset = next_offset
    union.flush()
    return output_path


def _is_seed_parameter(key: str) -> bool:
    """Name LightGBM's seed and its aliases and derived component seeds."""
    return key in {"seed", "random_state"} or key.endswith("_seed")


def _load_fixed_parameters(path: Path, *, model_seed: int | None = None) -> dict[str, dict[str, Any]]:
    """Read the parameters both heads fit with.

    Args:
        path: JSON mapping ``main`` and ``nameless`` to LightGBM parameters.
        model_seed: When given, drop every seed the file pins and fit both heads at this seed, so
            LightGBM derives all component seeds from it. When omitted, the file is used verbatim.

    Returns:
        The parameters each head fits with.

    Raises:
        SystemExit: The file does not map both heads to parameters inside the native fast plan.
    """

    parameters = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(parameters, dict)
        or set(parameters) != {"main", "nameless"}
        or any(not isinstance(values, dict) or not values for values in parameters.values())
    ):
        raise SystemExit("--fixed-parameters must map both 'main' and 'nameless' to LightGBM parameters")
    for head, values in parameters.items():
        num_leaves = values.get("num_leaves")
        if (
            isinstance(num_leaves, bool)
            or not isinstance(num_leaves, int)
            or not 2 <= num_leaves <= MAX_FAST_PLAN_LEAVES
        ):
            raise SystemExit(
                f"--fixed-parameters {head}.num_leaves must be an integer from 2 to {MAX_FAST_PLAN_LEAVES} "
                "so native scoring keeps a fast plan"
            )
    if model_seed is None:
        return parameters
    return {
        head: {key: value for key, value in values.items() if not _is_seed_parameter(key)}
        | {"random_state": int(model_seed)}
        for head, values in parameters.items()
    }


def _applied_parameters(fixed: Mapping[str, Any], n_jobs: int, constraints: str | None) -> dict[str, Any]:
    applied = {**fixed, "n_jobs": n_jobs}
    if constraints is not None:
        applied["monotone_constraints"] = constraints
    return applied


def _write_search(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _rank_trials(model: PairwiseModeler, seed: int) -> list[dict[str, Any]]:
    from hyperopt import Trials, space_eval

    trials = model.hyperopt_trials_store
    assert isinstance(trials, Trials)
    rows = []
    for trial in trials.trials:
        values = {key: val[0] for key, val in trial["misc"]["vals"].items()}
        params = space_eval(model.search_space, values)
        rows.append(
            {
                "trial": trial["tid"],
                "macro_auc": -trial["result"]["loss"],
                "parameters": {key: model_pairwise.intify(value) for key, value in params.items()}
                | {"random_state": seed},
            }
        )
    return sorted(rows, key=lambda row: (-row["macro_auc"], row["trial"]))


def diverse_shortlist(ranked: Sequence[Mapping[str, Any]], k: int, *, tolerance: float = 0.1) -> list[dict[str, Any]]:
    """Take the parameters of up to ``k`` ranked trials, skipping near-duplicates of an earlier pick.

    A trial duplicates a pick when it sets the same parameters and every non-seed value is equal or,
    for numbers, within ``tolerance`` relative difference.
    """

    def close(a: Any, b: Any) -> bool:
        numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (a, b))
        return abs(a - b) <= tolerance * max(abs(a), abs(b)) if numbers else a == b

    picked: list[dict[str, Any]] = []
    for row in ranked:
        params = row["parameters"]
        if not any(
            params.keys() == pick.keys()
            and all(close(params[key], pick[key]) for key in params if not _is_seed_parameter(key))
            for pick in picked
        ):
            picked.append(params)
        if len(picked) == k:
            break
    return picked


def _fit_pairwise_model(
    args: argparse.Namespace,
    arrays: Mapping[str, Path],
    *,
    feature_prefix: str,
    monotone_constraints: Any,
    feature_names: list[str],
    validation_groups: np.ndarray,
    fixed: Mapping[str, Any] | None,
) -> tuple[PairwiseModeler, float, dict[str, Any]]:
    from sklearn.metrics import roc_auc_score

    head = "nameless" if feature_prefix else "main"
    role = f"{head} pairwise head"
    if fixed is None:
        model = PairwiseModeler(
            n_jobs=args.n_jobs,
            n_iter=args.trials_per_head,
            max_leaves=args.max_leaves,
            random_state=args.model_seed + (1000 if feature_prefix else 0),
            monotone_constraints=monotone_constraints,
        )
        # Independent proposal streams, paired LightGBM seeds.
        model.estimator.set_params(random_state=args.model_seed)
        model.search_space["n_estimators"] = args.trees
    else:
        model = PairwiseModeler(
            search_space={},
            n_jobs=args.n_jobs,
            monotone_constraints=monotone_constraints,
            random_state=int(fixed.get("random_state", DEFAULT_SEARCH_FIT_SEED)),
        )
        model.estimator.set_params(**_applied_parameters(fixed, args.n_jobs, monotone_constraints))
    X_train = _load_staged_array(arrays[f"{feature_prefix}X_train"])
    y_train = _load_staged_array(arrays.get(f"{feature_prefix}y_train", arrays["y_train"]))
    X_val = _load_staged_array(arrays[f"{feature_prefix}X_val"])
    y_val = _load_staged_array(arrays["y_val"])
    model.fit(X_train, y_train, X_val, y_val, feature_names=feature_names, validation_groups=validation_groups)
    _validate_native_lightgbm_model(model, role)
    probabilities = model.predict_proba(X_val)[:, 1]
    mean_auc, aucs_by_dataset = model_pairwise.validation_roc_auc_scores(y_val, probabilities, validation_groups)
    pooled_auc = roc_auc_score(y_val, probabilities)
    if fixed is None:
        ranks = _rank_trials(model, args.model_seed)
        # Keep the whole search even if the refit check below fails. The estimator settings are
        # left unchanged (no deterministic/force_col_wise): they are part of the recorded recipe,
        # and the refit already runs in the same process with the same seed and thread count.
        _write_search(args.search_dir / f"{head}_trials.json", ranks)
        fixed = ranks[0]["parameters"]
        if fixed != {**(model.best_params or {}), "random_state": args.model_seed} or not np.isclose(
            ranks[0]["macro_auc"], mean_auc, rtol=0, atol=1e-12
        ):
            raise ValueError(f"The retained {head} model did not reproduce the winning validation score")
    model.best_params = _applied_parameters(fixed, args.n_jobs, monotone_constraints)
    gc.collect()
    selection: dict[str, Any] = {
        "selected_source": "search" if model.search_space else "fixed",
        "validation_dataset_mean_roc_auc": mean_auc,
        "validation_roc_auc_by_dataset": aucs_by_dataset,
    }
    if not model.search_space:
        selection["fixed_validation_dataset_mean_roc_auc"] = mean_auc
    return model, _finite_validation_roc_auc(pooled_auc), selection


def _validation_group_counts(validation_labels: Sequence[tuple[str, Path]]) -> dict[str, dict[str, int]]:
    """Count rows and labels across all partitions of each validation group."""
    counts: dict[str, dict[str, int]] = {}
    for name, path in validation_labels:
        labels = _load_staged_array(path)
        group = counts.setdefault(name, {"rows": 0, "positives": 0, "negatives": 0})
        group["rows"] += len(labels)
        group["positives"] += int(np.count_nonzero(labels == 1))
        group["negatives"] += int(np.count_nonzero(labels == 0))
    return counts


def _publish_result(
    plan: PairwisePreflightPlan,
    clusterer: Clusterer,
    training_config: Mapping[str, Any],
    training_summary: Mapping[str, Any],
) -> dict[str, Any]:
    bundle = write_pairwise_production_bundle(
        clusterer,
        plan.output_dir,
        release_version=plan.release_version,
        eps_calibration=PENDING_EPS_CALIBRATION,
        pairwise_training_config=training_config,
        pairwise_training_summary=training_summary,
    )
    return {
        "bundle_dir": str(bundle.bundle_dir),
        "release_version": bundle.release_version,
        "eps_calibration": bundle.eps_calibration,
        "manifest_path": str(bundle.manifest_path),
        "training_summary": training_summary,
    }


@dataclass(frozen=True, slots=True)
class _PairwiseInputs:
    arrays: dict[str, Path]
    validation_groups: np.ndarray
    validation_group_counts: dict[str, dict[str, int]]
    main: FeaturizationInfo
    nameless: FeaturizationInfo
    artifact_hashes: dict[str, str]
    unknown_signatures: dict[str, dict[str, Any]]
    cluster_test_splits: dict[str, dict[str, Any]]


@contextmanager
def _stage_pairwise_inputs(args: argparse.Namespace, plan: PairwisePreflightPlan) -> Iterator[_PairwiseInputs]:
    """Use identical folds, leakage checks and validation weights for fresh search and fixed refits."""
    unknown_inputs = {name: plan_unknown_signatures(plan.datasets[name]) for name in plan.dataset_names}
    unknown_ids = {name: source.ids for name, source in unknown_inputs.items()}
    augmented_members: dict[str, set[str]] = {}
    augmented_validation_members: dict[str, set[str]] = {}
    if "augmented" in plan.datasets:
        unknown_ids["augmented"] = augmented_unknown_ids(unknown_ids)
        for role, population, members in (
            ("train_pairs", "training", augmented_members),
            ("val_pairs", "validation", augmented_validation_members),
        ):
            if role not in plan.datasets["augmented"].files:
                continue
            # Read IDs as text like the trainer, so the guard checks the IDs that train.
            pair_frame = _map_fixed_pair_labels(
                cast(pd.DataFrame, ANDData.maybe_load_dataframe(str(plan.datasets["augmented"].files[role]))),
                f"augmented {population}",
            )
            members.update(
                source_members(
                    (str(left), str(right))
                    for left, right in pair_frame.iloc[:, :2].itertuples(index=False, name=None)
                    if str(left) not in unknown_ids["augmented"] and str(right) not in unknown_ids["augmented"]
                )
            )
            require_declared_sources(members, plan.dataset_names, context=f"Augmented {population}")
            del pair_frame
    # Copies outside each source fit population must not enter the fit, and validation
    # copies outside the source validation population must not select the model. Every
    # source is checked before artifacts load and before any dataset is featurized.
    for dataset_name in plan.dataset_names:
        if dataset_name in augmented_members or dataset_name in augmented_validation_members:
            training, validation = development_split_members(
                dataset_name, plan.datasets[dataset_name], random_seed=int(args.random_seed)
            )
            require_training_members(augmented_members, dataset_name, training)
            require_validation_members(augmented_validation_members, dataset_name, validation)
    artifact_authority = load_packaged_artifact_authority(
        name_counts_index_root=Path(args.name_counts_index_root),
    )
    canonical_name_tuples = artifact_authority.name_tuples
    artifact_hashes = _canonical_training_artifact_hashes(artifact_authority)
    if plan.extra_main_train is not None:
        expected_index = artifact_hashes["name_counts_manifest_sha256"]
        if plan.extra_main_train.name_counts_manifest_sha256 != expected_index:
            raise ValueError(
                "Extra main training bundle was featurized with a different name_counts_index "
                f"({plan.extra_main_train.name_counts_manifest_sha256} != {expected_index})"
            )
    unknown_signatures = {
        name: {
            **source.binding(),
            "path": relative_artifact_path(source.path, plan.release_root) if source.path else None,
        }
        for name, source in unknown_inputs.items()
    }
    os.environ["OMP_NUM_THREADS"] = str(int(args.n_jobs))
    logger.info(
        "pairwise resources n_jobs=%d matrix_work_dir=%s free_bytes=%d total_ram_bytes=%s",
        int(args.n_jobs),
        plan.matrix_work_dir,
        plan.matrix_work_free_bytes,
        plan.total_ram_bytes,
    )

    featurizer_info = FeaturizationInfo(features_to_use=list(DEFAULT_FEATURE_GROUPS))
    nameless_featurizer_info = FeaturizationInfo(features_to_use=list(DEFAULT_NAMELESS_FEATURE_GROUPS))
    cluster_test_splits: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(
        prefix=f".pairwise_v{plan.release_version}_",
        dir=plan.matrix_work_dir,
    ) as matrix_work_dir_raw:
        matrix_work_dir = Path(matrix_work_dir_raw)
        staged_datasets: dict[str, dict[str, Path]] = {}
        validation_dataset_names = tuple(name for name in plan.dataset_names if name != "augmented")
        for dataset_name in tqdm(plan.dataset_names, desc="Loading and featurizing datasets"):
            logger.info("processing dataset %s", dataset_name)
            dataset_input = plan.datasets[dataset_name]
            with open_plan_arrow(dataset_input) as arrow_dataset:
                # The same Arrow dataset selects pairs and computes their features.
                anddata = load_development_dataset(
                    dataset_name,
                    dataset_input,
                    arrow_dataset,
                    name_tuples=canonical_name_tuples.pairs,
                    random_seed=int(args.random_seed),
                    n_jobs=int(args.n_jobs),
                    train_pairs_size=int(args.train_pairs_size),
                    val_pairs_size=int(args.validation_pairs_size),
                )
                if anddata.name_tuples != canonical_name_tuples.pairs:
                    raise ValueError(
                        f"Production training dataset {dataset_name!r} does not use the canonical name tuples"
                    )

                if dataset_input.split_mode == "random_blocks":
                    # Resolve the same split as pair selection, before allocating feature matrices.
                    train_blocks, val_blocks, test_blocks = anddata.split_cluster_signatures()
                    require_training_members(
                        augmented_members,
                        dataset_name,
                        {signature_id for members in train_blocks.values() for signature_id in members},
                    )
                    require_validation_members(
                        augmented_validation_members,
                        dataset_name,
                        {signature_id for members in val_blocks.values() for signature_id in members},
                    )
                    cluster_test_splits[dataset_name] = {
                        "block_membership_sha256": block_membership_sha256(anddata.get_blocks()),
                        "test_block_ids": list(test_blocks),
                    }
                    del train_blocks, val_blocks, test_blocks

                train, val = _featurize_selection(
                    anddata,
                    arrow_dataset,
                    featurizer_info,
                    name_counts_manifest_sha256=artifact_hashes["name_counts_manifest_sha256"],
                    n_jobs=int(args.n_jobs),
                    nameless_featurizer_info=nameless_featurizer_info,
                    total_ram_bytes=plan.total_ram_bytes,
                    unknown_signature_ids=unknown_ids[dataset_name],
                    include_validation=dataset_name in validation_dataset_names,
                )
            staged = _stage_dataset_features(
                matrix_work_dir,
                dataset_name,
                train=train,
                val=val,
            )
            del train, val
            staged_datasets[dataset_name] = staged
            del staged
            del anddata
            gc.collect()

        union_members = {
            role: [(name, staged_datasets[name][role]) for name in names]
            for split, names in (("train", plan.dataset_names), ("val", validation_dataset_names))
            for role in (f"X_{split}", f"y_{split}", f"nameless_X_{split}")
        }
        nameless_y_train_sources = list(union_members["y_train"])
        if plan.extra_main_train is not None:
            extra_features, extra_labels = plan.extra_main_train.load_arrays()
            extra_dir = matrix_work_dir / "_extra_main_train"
            extra_dir.mkdir()
            extra_x_path = _stage_array(extra_dir / "X_train.npy", extra_features)
            extra_y_path = _stage_array(extra_dir / "y_train.npy", extra_labels)
            for _ in range(plan.extra_main_train_repeat):
                union_members["X_train"].append(("_extra_main_train", extra_x_path))
                union_members["y_train"].append(("_extra_main_train", extra_y_path))
            del extra_features, extra_labels
        union_arrays: dict[str, Path] = {
            role: _concatenate_staged_arrays(matrix_work_dir / f"union_{role}.npy", [path for _, path in sources])
            for role, sources in union_members.items()
        }
        if plan.extra_main_train is not None:
            union_arrays["nameless_y_train"] = _concatenate_staged_arrays(
                matrix_work_dir / "union_nameless_y_train.npy",
                [path for _, path in nameless_y_train_sources],
            )
        else:
            union_arrays["nameless_y_train"] = union_arrays["y_train"]
        validation_labels = union_members["y_val"]
        validation_groups = np.repeat(
            [name for name, _ in validation_labels],
            [_load_staged_array(path).shape[0] for _, path in validation_labels],
        )
        yield _PairwiseInputs(
            arrays=union_arrays,
            validation_groups=validation_groups,
            validation_group_counts=_validation_group_counts(validation_labels),
            main=featurizer_info,
            nameless=nameless_featurizer_info,
            artifact_hashes=artifact_hashes,
            unknown_signatures=unknown_signatures,
            cluster_test_splits=cluster_test_splits,
        )


def train_pairwise_bundle(args: argparse.Namespace) -> dict[str, Any]:
    """Train pairwise models and write the pairwise production bundle stage."""
    plan = _preflight_pairwise(args)
    search_dir = getattr(args, "search_dir", None)
    if search_dir is None:
        fixed_parameters = _load_fixed_parameters(args.fixed_parameters, model_seed=getattr(args, "model_seed", None))
    else:
        if args.model_seed is None:
            args.model_seed = DEFAULT_SEARCH_FIT_SEED
        fixed_parameters = {}
        search_dir.mkdir(parents=True)
    started = time.perf_counter()
    with _stage_pairwise_inputs(args, plan) as inputs:
        training_summary: dict[str, Any] = {
            "cluster_test_splits": inputs.cluster_test_splits,
            "validation_group_counts": inputs.validation_group_counts,
        }
        classifiers = {}
        for head, prefix, features in (("main", "", inputs.main), ("nameless", "nameless_", inputs.nameless)):
            logger.info("fitting %s pairwise model", head)
            model, auc, selection = _fit_pairwise_model(
                args,
                inputs.arrays,
                feature_prefix=prefix,
                monotone_constraints=features.lightgbm_monotone_constraints,
                feature_names=features.get_feature_names(),
                validation_groups=inputs.validation_groups,
                fixed=fixed_parameters.get(head),
            )
            classifiers[head] = model.classifier
            if search_dir is not None:
                fixed_parameters[head] = {
                    k: v for k, v in (model.best_params or {}).items() if k not in {"n_jobs", "monotone_constraints"}
                }
            training_summary.update(
                {
                    f"{head}_pairwise_best_params": model.best_params,
                    f"{head}_train_rows": int(_load_staged_array(inputs.arrays[f"{prefix}X_train"]).shape[0]),
                    f"{head}_val_rows": int(_load_staged_array(inputs.arrays[f"{prefix}X_val"]).shape[0]),
                    f"{head}_validation_roc_auc": auc,
                    **{f"{head}_{key}": value for key, value in selection.items()},
                }
            )
        training_config = _training_config(
            args, plan, artifact_hashes=inputs.artifact_hashes, fixed_parameters=fixed_parameters
        )
        training_config["unknown_signature_inputs"] = inputs.unknown_signatures
        training_config["unknown_signature_policy"] = (
            "exclude_pair_endpoints; retain_eps_inputs; score_known_members_only"
        )
        training_config["fixed_parameters"] = fixed_parameters
        training_config["fixed_parameters_model_seed"] = getattr(args, "model_seed", None)

        if search_dir is not None:
            _write_search(
                search_dir / "inputs.json",
                {
                    **training_config,
                    "validation_group_counts": inputs.validation_group_counts,
                    "trials_per_head": args.trials_per_head,
                    "max_leaves": args.max_leaves,
                    "trees": args.trees,
                },
            )
            _write_search(search_dir / "base.json", fixed_parameters)
            # Heads search independently, so candidate i pairs each head's i-th distinct recipe.
            shortlists = {
                head: diverse_shortlist(
                    json.loads((search_dir / f"{head}_trials.json").read_bytes()), args.top_k_candidates
                )
                for head in fixed_parameters
            }
            for index in range(min(map(len, shortlists.values()))):
                _write_search(search_dir / f"cand_{index}.json", {head: s[index] for head, s in shortlists.items()})
        logger.info("building uncalibrated pairwise bundle")
        union_clusterer = Clusterer(
            inputs.main,
            classifiers["main"],
            cluster_model=FastCluster(linkage="average", eps=PENDING_PAIRWISE_EPS),
            n_jobs=int(args.n_jobs),
            nameless_classifier=classifiers["nameless"],
            nameless_featurizer_info=inputs.nameless,
        )
        union_clusterer.feature_contract.update(inputs.artifact_hashes)

        logger.info("pairwise training completed in %.3f seconds", time.perf_counter() - started)
    result = _publish_result(
        plan,
        union_clusterer,
        training_config,
        training_summary,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def _add_training_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--name-counts-index-root",
        type=Path,
        required=True,
        help="Explicit manifest-backed name-count index directory.",
    )
    # Require an explicit allocation; a fixed default can exceed the shared CPU budget.
    parser.add_argument("--n-jobs", type=int, required=True)
    parser.add_argument("--train-pairs-size", type=int, default=DEFAULT_TRAIN_PAIRS_SIZE)
    parser.add_argument(
        "--validation-pairs-size",
        type=int,
        default=DEFAULT_VALIDATION_PAIRS_SIZE,
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--matrix-work-dir", type=Path, required=True)
    parser.add_argument(
        "--model-plan",
        type=Path,
        required=True,
        help="Arrow datasets, labels, development folds and held-out blocks for this fit.",
    )
    parser.add_argument(
        "--total-ram-bytes",
        type=int,
        default=None,
        help="Optional explicit RAM budget; autodetected RAM is safety-capped when omitted.",
    )
    parser.add_argument(
        "--extra-main-train",
        type=Path,
        default=None,
        help=(
            "Optional validated extra_main_train.json manifest (e.g., B sparse Gold + L judged pairs) "
            "appended to the main head's training split only; nameless and validation splits stay unchanged."
        ),
    )
    parser.add_argument(
        "--extra-main-train-repeat",
        type=int,
        default=1,
        help=(
            "Positive integer number of times to replicate --extra-main-train rows in the main training matrix "
            "(exact row replication, not LightGBM sample_weight; requires --extra-main-train when > 1)."
        ),
    )
    parser.add_argument(
        "--run-full",
        action="store_true",
        required=True,
        help="Acknowledge the full production training cost.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    _add_training_inputs(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--search-dir", type=Path, help="Search from scratch and write private trial records here.")
    parser.add_argument("--trials-per-head", type=int, default=25)
    parser.add_argument("--trees", type=int, default=400)
    parser.add_argument("--max-leaves", type=int, default=64)
    parser.add_argument(
        "--top-k-candidates",
        type=int,
        default=1,
        help="With --search-dir, write up to this many distinct top-AUC recipes as search/cand_<i>.json.",
    )
    mode.add_argument(
        "--fixed-parameters",
        type=Path,
        help="JSON of LightGBM parameters for both heads.",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=None,
        help=(
            "With --fixed-parameters, drop every seed the file pins and fit both heads at this seed. "
            "Omit it to use the file verbatim and repeat its recorded seeds."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.DEBUG)
    parser = build_parser()
    train_pairwise_bundle(parser.parse_args(argv))


if __name__ == "__main__":
    main()
