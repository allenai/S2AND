"""Train the pairwise half of a native production model bundle.

The output directory is a pairwise-only ``production_model_vX.Y`` bundle with
pending placeholder EPS. Validation-only calibration writes the calibrated
pairwise sibling consumed by ``train_linker_and_finalize.py``.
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and import model_pairwise  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.arrow_inputs import ArrowDataset  # noqa: E402
from s2and.consts import MAX_FAST_PLAN_LEAVES  # noqa: E402
from s2and.data import ANDData, _map_fixed_pair_labels  # noqa: E402
from s2and.feature_port import (  # noqa: E402
    build_rust_featurizer_from_arrow_dataset,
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
from scripts.common.block_roles import load_block_roles  # noqa: E402
from scripts.common.identity_ledger import load_identity_ledger  # noqa: E402
from scripts.common.plan_datasets import (  # noqa: E402
    development_split_members,
    load_development_dataset,
    open_plan_arrow,
    plan_unknown_signatures,
    require_arrow_plan,
)
from scripts.common.unknown_signatures import (  # noqa: E402
    augmented_unknown_ids,
    exclude_unknown_pairs,
)
from scripts.pairwise.augmented_leakage import (  # noqa: E402
    require_declared_sources,
    require_training_members,
    require_validation_members,
    source_members,
)
from scripts.pairwise.mine_pairwise_pairs import (  # noqa: E402
    DEFAULT_MIN_MINED_VALIDATION_PAIRS,
    SamplingPolicy,
    TrainingBlock,
    add_sampling_arguments,
    training_pairs,
)

logger = logging.getLogger("s2and")

# Historical plan examples use these names; each model plan declares its actual datasets.
DEFAULT_SOURCE_DATASET_NAMES = ("aminer", "arnetminer", "inspire", "kisti", "pubmed", "qian", "zbmath")
DEFAULT_TRAIN_PAIRS_SIZE = 100_000
DEFAULT_VALIDATION_PAIRS_SIZE = 10_000
DEFAULT_N_ITER = 50
DEFAULT_RANDOM_SEED = 1111
DEFAULT_SEARCH_SEED = 42
DEFAULT_SEARCH_FIT_SEED = 42
NAMELESS_SEARCH_SEED_OFFSET = 1000
# Fresh confirmation seeds disjoint from DEFAULT_SEARCH_FIT_SEED so search finalists
# do not reuse their selection seed when competing against the incumbent.
# One fresh seed: saved searches showed extra seeds did not change which finalist won.
DEFAULT_CONFIRM_SEEDS = (101,)
DEFAULT_CONFIRM_TOP_K = 8
DEFAULT_MAX_TREES = 500
DEFAULT_SEARCH_MAX_LEAVES = model_pairwise.DEFAULT_PAIRWISE_SEARCH_MAX_LEAVES
INCUMBENT_ALLOWED_PARAMS = frozenset(
    {
        "boosting_type",
        "class_weight",
        "colsample_bytree",
        "colsample_bynode",
        "extra_trees",
        "learning_rate",
        "max_bin",
        "max_depth",
        "min_child_samples",
        "min_child_weight",
        "min_data_in_bin",
        "min_split_gain",
        "monotone_constraints_method",
        "monotone_penalty",
        "n_estimators",
        "num_leaves",
        "path_smooth",
        "reg_alpha",
        "reg_lambda",
        "subsample",
        "subsample_for_bin",
        "subsample_freq",
    }
)
INCUMBENT_IGNORED_RUNTIME_KEYS = frozenset(
    {
        "bagging_seed",
        "data_random_seed",
        "deterministic",
        "drop_seed",
        "extra_seed",
        "feature_fraction_seed",
        "force_col_wise",
        "force_row_wise",
        "importance_type",
        "metric",
        "monotone_constraints",
        "n_jobs",
        "nthread",
        "num_threads",
        "objective",
        "objective_seed",
        "random_state",
        "seed",
        "tree_learner",
        "verbose",
        "verbosity",
    }
)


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
        "n_iter",
        "n_jobs",
        "train_pairs_size",
        "validation_pairs_size",
    ):
        _positive_int_arg(args, numeric_arg)
    if int(args.random_seed) < 0:
        raise SystemExit(f"--random-seed must be non-negative, got {args.random_seed}")
    for name, default in (("max_trees", DEFAULT_MAX_TREES), ("confirm_top_k", DEFAULT_CONFIRM_TOP_K)):
        if getattr(args, name, default) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    max_leaves = getattr(args, "max_leaves", DEFAULT_SEARCH_MAX_LEAVES)
    if isinstance(max_leaves, bool) or not isinstance(max_leaves, int) or not 2 <= max_leaves <= MAX_FAST_PLAN_LEAVES:
        raise SystemExit(f"--max-leaves must be an integer in [2, {MAX_FAST_PLAN_LEAVES}], got {max_leaves!r}")
    if getattr(args, "search_seed", DEFAULT_SEARCH_SEED) < 0:
        raise SystemExit("--search-seed must be non-negative")
    confirm_seeds = getattr(args, "confirm_seeds", DEFAULT_CONFIRM_SEEDS)
    if not confirm_seeds or len(set(confirm_seeds)) != len(confirm_seeds):
        raise SystemExit("--confirm-seeds must specify one or more distinct integers")

    if not bool(args.run_full):
        raise SystemExit("production training requires --run-full")
    if getattr(args, "fixed_parameters", None) is not None:
        if getattr(args, "incumbent_parameters", None) is not None:
            raise SystemExit("--fixed-parameters replaces the search; do not combine it with --incumbent-parameters")
        _load_fixed_parameters(args.fixed_parameters)
    output_dir = Path(args.output_dir).resolve()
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
        raise SystemExit("model plan requires a random-block dataset for EPS calibration")

    # The plan binds each Arrow manifest by digest, and ArrowDataset.open verifies the files.
    arrow_dirs = {name: model_plan.datasets[name].files["arrow"].parent for name in dataset_names}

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
    )


def _search_seeds(args: argparse.Namespace) -> dict[str, int]:
    main = getattr(args, "search_seed", DEFAULT_SEARCH_SEED)
    return {"main": main, "nameless": main + NAMELESS_SEARCH_SEED_OFFSET}


def _training_config(
    args: argparse.Namespace,
    plan: PairwisePreflightPlan,
    *,
    artifact_hashes: Mapping[str, str],
    fixed_parameters: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    confirm_seeds = getattr(args, "confirm_seeds", DEFAULT_CONFIRM_SEEDS)
    model_seed = confirm_seeds[0]
    model_seed_by_head = {}
    if fixed_parameters:
        model_seed_by_head = {
            head: parameters.get("random_state", DEFAULT_SEARCH_FIT_SEED)
            for head, parameters in fixed_parameters.items()
        }
        model_seed = model_seed_by_head["main"]
    return {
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
        "n_iter": int(args.n_iter),
        "n_jobs": int(args.n_jobs),
        "nan_policy": "preserve_nan",
        "nameless_features_to_use": list(DEFAULT_NAMELESS_FEATURE_GROUPS),
        "model_plan_content_sha256": plan.model_plan_content_sha256,
        "data_random_seed": int(args.random_seed),
        "model_random_seed": model_seed,
        **({"model_random_seeds_by_head": model_seed_by_head} if model_seed_by_head else {}),
        "search_seeds": _search_seeds(args),
        "confirm_seeds": list(confirm_seeds),
        "confirm_top_k": getattr(args, "confirm_top_k", DEFAULT_CONFIRM_TOP_K),
        "max_trees": getattr(args, "max_trees", DEFAULT_MAX_TREES),
        "search_max_leaves": getattr(args, "max_leaves", DEFAULT_SEARCH_MAX_LEAVES),
        "source_dataset_names": list(plan.dataset_names),
        "train_pairs_size": int(args.train_pairs_size),
        "uses_monotone_constraints": True,
        "validation_pairs_size": int(args.validation_pairs_size),
    }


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
    train: TupleOfArrays | None = None,
    val: TupleOfArrays | None = None,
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


def _featurize_mined_block(
    block: TrainingBlock,
    featurizer_info: FeaturizationInfo,
    nameless_featurizer_info: FeaturizationInfo,
    *,
    name_tuples: frozenset[tuple[str, str]],
    name_counts_sha256: str,
    n_jobs: int,
    total_ram_bytes: int | None,
) -> TupleOfArrays:
    if sha256_file(block.arrow_dir / "manifest.json") != block.arrow_manifest_sha256:
        raise ValueError(f"Mined pair Arrow dataset changed after verification: {block.arrow_dir}")
    with ArrowDataset.open(block.arrow_dir, require_specter=True, require_name_counts_index=True) as arrow:
        if arrow.name_counts_index is None or arrow.name_counts_index.manifest_sha256 != name_counts_sha256:
            raise ValueError(f"Wrong name-counts index for mined pairs in {block.arrow_dir}")
        rust = build_rust_featurizer_from_arrow_dataset(
            arrow,
            signature_ids=sorted({sid for pair in block.fit for sid in (pair.left, pair.right)}),
            name_tuples=name_tuples,
            num_threads=n_jobs,
            use_orcid_id=False,
        )
        return featurize_pairs_with_rust(
            rust,
            [(pair.left, pair.right, pair.label) for pair in block.fit],
            featurizer_info,
            nameless_featurizer_info=nameless_featurizer_info,
            n_jobs=n_jobs,
            total_ram_bytes=total_ram_bytes,
        )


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
) -> tuple[TupleOfArrays, TupleOfArrays]:
    """Featurize release train/validation pairs and never resolve a test split.

    The Arrow-backed dataset selects the pairs. A Rust featurizer built only for the
    selected pairs' signatures computes their features.
    """

    train_pairs, val_pairs = resolve_selection_pairs(dataset)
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
        signature_ids={str(pair[index]) for pair in (*train_pairs, *val_pairs) for index in (0, 1)},
        name_counts_manifest_sha256=name_counts_manifest_sha256,
        num_threads=n_jobs,
    )
    train, val = (
        featurize_pairs_with_rust(
            rust_featurizer,
            pairs,
            featurizer_info,
            nameless_featurizer_info=nameless_featurizer_info,
            n_jobs=n_jobs,
            total_ram_bytes=total_ram_bytes,
        )
        for pairs in (train_pairs, val_pairs)
    )
    return train, val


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


def _load_head_parameters(path: Path | None, *, option: str, require_both: bool) -> dict[str, dict[str, Any]]:
    """Read per-head LightGBM parameters and keep every tree inside the native fast plan."""

    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    heads = {"main", "nameless"}
    if (
        not isinstance(payload, dict)
        or not payload
        or not (set(payload) == heads if require_both else set(payload) <= heads)
        or any(not isinstance(parameters, dict) or not parameters for parameters in payload.values())
    ):
        scope = "both 'main' and 'nameless'" if require_both else "'main' and/or 'nameless'"
        raise SystemExit(f"{option} must map {scope} to LightGBM parameters")
    for head, parameters in payload.items():
        num_leaves = parameters.get("num_leaves")
        if (
            isinstance(num_leaves, bool)
            or not isinstance(num_leaves, int)
            or not 2 <= num_leaves <= MAX_FAST_PLAN_LEAVES
        ):
            raise SystemExit(
                f"{option} {head}.num_leaves must be an integer from 2 to {MAX_FAST_PLAN_LEAVES} "
                "so native scoring keeps a fast plan"
            )
    return payload


def _load_incumbent_parameters(path: Path | None) -> dict[str, dict[str, Any]]:
    """Read optional incumbent recipes using only model hyperparameters."""
    payload = _load_head_parameters(path, option="--incumbent-parameters", require_both=False)
    for head, parameters in payload.items():
        unknown = parameters.keys() - INCUMBENT_ALLOWED_PARAMS - INCUMBENT_IGNORED_RUNTIME_KEYS
        if unknown:
            raise SystemExit(
                f"--incumbent-parameters {head} in {path} contains unrecognized LightGBM keys: "
                f"{', '.join(sorted(unknown))}"
            )
        ignored = parameters.keys() & INCUMBENT_IGNORED_RUNTIME_KEYS
        if ignored:
            logger.info("Ignoring --incumbent-parameters keys for %s in %s: %s", head, path, ", ".join(sorted(ignored)))
        payload[head] = {key: value for key, value in parameters.items() if key in INCUMBENT_ALLOWED_PARAMS}
    return payload


def _load_fixed_parameters(path: Path | None) -> dict[str, dict[str, Any]]:
    """Read the parameters that replace the search for both heads."""

    return _load_head_parameters(path, option="--fixed-parameters", require_both=True)


def _selection_from_confirmation(
    model: PairwiseModeler,
    summary: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Build per-head selection diagnostics from a confirmation summary."""
    candidates = summary["candidates"]
    winner = summary["selected_candidate"]
    winner_candidate = candidates[winner]
    primary = winner_candidate["seeds"][0]
    best_search_candidate = max(
        (candidate for name, candidate in candidates.items() if name != "incumbent"),
        key=lambda candidate: candidate["mean_auc"],
    )
    best_search = best_search_candidate["seeds"][0]
    mean_auc = primary["validation_dataset_mean_roc_auc"]
    aucs_by_dataset = primary["validation_roc_auc_by_dataset"]
    pooled_auc = primary["validation_roc_auc"]
    selection: dict[str, Any] = {
        "selected_source": "incumbent" if winner == "incumbent" else "search",
        "selected_confirmation_mean_roc_auc": winner_candidate["mean_auc"],
        "confirmation_summary": summary,
        "search_confirmation_mean_roc_auc": best_search_candidate["mean_auc"],
        "search_validation_dataset_mean_roc_auc": best_search["validation_dataset_mean_roc_auc"],
        "search_num_trees": best_search["num_trees"],
        "search_total_leaves": best_search["total_leaves"],
        "selected_num_trees": model.fitted_num_trees,
        "selected_total_leaves": model.fitted_total_leaves,
        "selected_max_leaves": model.fitted_max_leaves,
        "selected_distinct_thresholds": model.fitted_distinct_thresholds,
        "selected_max_thresholds_per_feature": model.fitted_max_thresholds_per_feature,
        "validation_dataset_mean_roc_auc": mean_auc,
        "validation_roc_auc_by_dataset": aucs_by_dataset,
    }
    if "incumbent" in candidates:
        selection["incumbent_confirmation_mean_roc_auc"] = candidates["incumbent"]["mean_auc"]
        selection["incumbent_validation_dataset_mean_roc_auc"] = candidates["incumbent"]["seeds"][0][
            "validation_dataset_mean_roc_auc"
        ]
    return _finite_validation_roc_auc(pooled_auc), selection


def _fit_pairwise_model(
    args: argparse.Namespace,
    arrays: Mapping[str, Path],
    *,
    feature_prefix: str,
    monotone_constraints: Any,
    feature_names: list[str],
    validation_groups: np.ndarray,
    incumbent: Mapping[str, Any] | None = None,
    fixed: Mapping[str, Any] | None = None,
) -> tuple[PairwiseModeler, float, dict[str, Any]]:
    head = "nameless" if feature_prefix else "main"
    role = f"{head} pairwise head"
    confirm_seeds = getattr(args, "confirm_seeds", DEFAULT_CONFIRM_SEEDS)
    fixed_seed = (
        int(fixed["random_state"])
        if fixed is not None and fixed.get("random_state") is not None
        else DEFAULT_SEARCH_FIT_SEED
    )
    model = PairwiseModeler(
        search_space={} if fixed is not None else None,
        n_iter=int(args.n_iter),
        n_jobs=int(args.n_jobs),
        monotone_constraints=monotone_constraints,
        random_state=DEFAULT_SEARCH_FIT_SEED if fixed is None else fixed_seed,
        max_leaves=getattr(args, "max_leaves", DEFAULT_SEARCH_MAX_LEAVES),
        max_trees=getattr(args, "max_trees", DEFAULT_MAX_TREES),
        search_seed=_search_seeds(args)[head],
        confirm_seeds=confirm_seeds,
        confirm_top_k=getattr(args, "confirm_top_k", DEFAULT_CONFIRM_TOP_K),
    )
    X_train = _load_staged_array(arrays[f"{feature_prefix}X_train"])
    y_train = _load_staged_array(arrays["y_train"])
    X_val = _load_staged_array(arrays[f"{feature_prefix}X_val"])
    y_val = _load_staged_array(arrays["y_val"])
    applied = {}
    if fixed is not None:
        # Fit the search's own estimator with known parameters and skip the search, so a
        # refit on corrected data repeats the chosen recipe exactly.
        # The run's thread budget and the featurizer's constraint string override the file.
        applied = {**fixed, "n_jobs": int(args.n_jobs)}
        if monotone_constraints is not None:
            applied["monotone_constraints"] = monotone_constraints
        model.estimator.set_params(**applied)
    # Named fits write feature names into the saved boosters, as in the released 1.3 model.
    model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        feature_names=feature_names,
        validation_groups=validation_groups,
        extra_candidates={"incumbent": dict(incumbent)} if incumbent is not None and fixed is None else None,
    )
    _validate_native_lightgbm_model(model, role)
    summary = model.confirmation_summary
    if summary is not None:
        pooled_auc, selection = _selection_from_confirmation(model, summary)
        gc.collect()
        return model, pooled_auc, selection
    selection: dict[str, Any] = {}
    probabilities = model.predict_proba(X_val)[:, 1]
    mean_auc, aucs_by_dataset = model_pairwise.validation_roc_auc_scores(y_val, probabilities, validation_groups)
    pooled_auc = roc_auc_score(y_val, probabilities)
    if fixed is None:
        selection.update(
            selected_source="search",
            search_validation_dataset_mean_roc_auc=mean_auc,
            search_num_trees=model.fitted_num_trees,
            search_total_leaves=model.fitted_total_leaves,
        )
    else:
        # Record the applied parameters so the summary can seed a later refit.
        model.best_params = applied
        selection.update(selected_source="fixed", fixed_validation_dataset_mean_roc_auc=mean_auc)
    gc.collect()
    selection.update(validation_dataset_mean_roc_auc=mean_auc, validation_roc_auc_by_dataset=aucs_by_dataset)
    return model, _finite_validation_roc_auc(pooled_auc), selection


def _require_mined_validation_classes(mined_blocks: Mapping[str, TrainingBlock]) -> None:
    """Check the pooled mined validation labels before any pairs are featurized."""
    labels = {pair.label for spec in mined_blocks.values() if spec.fold == "val" for pair in spec.fit}
    if labels != {0, 1}:
        raise ValueError("Mined validation pairs must contain both classes for ROC AUC")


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


def train_pairwise_bundle(args: argparse.Namespace) -> dict[str, Any]:
    """Train pairwise models and write the pairwise production bundle stage."""

    plan = _preflight_pairwise(args)
    block_inputs = getattr(args, "block_inputs", None)
    assignments = getattr(args, "block_role_assignments", None)
    evidence = getattr(args, "identity_evidence", None)
    mined_args = (block_inputs, assignments, evidence)
    if any(value is None for value in mined_args) and any(value is not None for value in mined_args):
        raise ValueError("Use --block-inputs, --identity-evidence and --block-role-assignments together")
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
    incumbents = _load_incumbent_parameters(getattr(args, "incumbent_parameters", None))
    fixed_parameters = _load_fixed_parameters(getattr(args, "fixed_parameters", None))
    artifact_authority = load_packaged_artifact_authority(
        name_counts_index_root=Path(args.name_counts_index_root),
    )
    canonical_name_tuples = artifact_authority.name_tuples
    artifact_hashes = _canonical_training_artifact_hashes(artifact_authority)
    mined = None
    if block_inputs is not None:
        roles = load_block_roles(cast(Path, assignments))
        ledger = load_identity_ledger(cast(Path, evidence), roles)
        mined = training_pairs(
            ledger,
            block_inputs,
            policy=SamplingPolicy.from_args(args),
            name_counts_sha256=artifact_hashes["name_counts_manifest_sha256"],
            min_mined_validation_pairs=getattr(args, "min_mined_validation_pairs", DEFAULT_MIN_MINED_VALIDATION_PAIRS),
        )
        _require_mined_validation_classes(mined.blocks)
    mined_blocks = mined.blocks if mined is not None else {}
    training_config = _training_config(
        args,
        plan,
        artifact_hashes=artifact_hashes,
        fixed_parameters=fixed_parameters,
    )
    training_config["unknown_signature_inputs"] = {
        name: {
            **source.binding(),
            "path": relative_artifact_path(source.path, plan.release_root) if source.path else None,
        }
        for name, source in unknown_inputs.items()
    }
    training_config["unknown_signature_policy"] = "exclude_pair_endpoints; retain_eps_inputs; score_known_members_only"
    training_config["incumbent_parameters"] = incumbents
    training_config["fixed_parameters"] = fixed_parameters
    if mined is not None:
        training_config["mined_pairs"] = mined.binding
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
    monotone_constraints = featurizer_info.lightgbm_monotone_constraints
    nameless_monotone_constraints = nameless_featurizer_info.lightgbm_monotone_constraints

    cluster_test_splits: dict[str, dict[str, Any]] = {}
    mined_summary = {
        block: {"split": spec.fold, "labeled_pairs": len(spec.fit), "unscored_pairs": spec.judge_count}
        for block, spec in mined_blocks.items()
    }
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix=f".pairwise_v{plan.release_version}_",
        dir=plan.matrix_work_dir,
    ) as matrix_work_dir_raw:
        matrix_work_dir = Path(matrix_work_dir_raw)
        staged_datasets: dict[str, dict[str, Path]] = {}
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

        mined_arrays: list[dict[str, Path]] = []
        if mined_blocks:
            mined_root = Path(tempfile.mkdtemp(dir=matrix_work_dir, prefix=".mined_pairs_"))
            for index, (block, spec) in enumerate(mined_blocks.items()):
                logger.info(
                    "mined pairs block=%s split=%s labeled=%d unscored=%d",
                    block,
                    spec.fold,
                    len(spec.fit),
                    spec.judge_count,
                )
                if not spec.fit:
                    continue
                features = _featurize_mined_block(
                    spec,
                    featurizer_info,
                    nameless_featurizer_info,
                    name_tuples=canonical_name_tuples.pairs,
                    name_counts_sha256=artifact_hashes["name_counts_manifest_sha256"],
                    n_jobs=int(args.n_jobs),
                    total_ram_bytes=plan.total_ram_bytes,
                )
                mined_arrays.append(_stage_dataset_features(mined_root, str(index), **{spec.fold: features}))
                del features

        validation_dataset_names = tuple(name for name in plan.dataset_names if name != "augmented")
        union_members = {
            role: [(name, staged_datasets[name][role]) for name in names]
            + [("mined", paths[role]) for paths in mined_arrays if role in paths]
            for split, names in (("train", plan.dataset_names), ("val", validation_dataset_names))
            for role in (f"X_{split}", f"y_{split}", f"nameless_X_{split}")
        }
        union_arrays: dict[str, Path] = {
            role: _concatenate_staged_arrays(matrix_work_dir / f"union_{role}.npy", [path for _, path in sources])
            for role, sources in union_members.items()
        }
        validation_labels = union_members["y_val"]
        if "mined" in validation_dataset_names and len(validation_labels) > len(validation_dataset_names):
            raise ValueError("The validation group name 'mined' is reserved for mined pairs")
        validation_groups = np.repeat(
            [name for name, _ in validation_labels],
            [_load_staged_array(path).shape[0] for _, path in validation_labels],
        )

        logger.info("fitting pairwise model")
        union_classifier, main_validation_roc_auc, main_selection = _fit_pairwise_model(
            args,
            union_arrays,
            feature_prefix="",
            monotone_constraints=monotone_constraints,
            feature_names=featurizer_info.get_feature_names(),
            validation_groups=validation_groups,
            incumbent=incumbents.get("main"),
            fixed=fixed_parameters.get("main"),
        )

        logger.info("fitting nameless pairwise model")
        nameless_union_classifier, nameless_validation_roc_auc, nameless_selection = _fit_pairwise_model(
            args,
            union_arrays,
            feature_prefix="nameless_",
            monotone_constraints=nameless_monotone_constraints,
            feature_names=nameless_featurizer_info.get_feature_names(),
            validation_groups=validation_groups,
            incumbent=incumbents.get("nameless"),
            fixed=fixed_parameters.get("nameless"),
        )

        logger.info("building uncalibrated pairwise bundle")
        union_clusterer = Clusterer(
            featurizer_info,
            union_classifier.classifier,
            cluster_model=FastCluster(linkage="average", eps=PENDING_PAIRWISE_EPS),
            n_jobs=int(args.n_jobs),
            nameless_classifier=nameless_union_classifier.classifier,
            nameless_featurizer_info=nameless_featurizer_info,
        )
        union_clusterer.feature_contract.update(artifact_hashes)

        training_summary: dict[str, Any] = {
            "cluster_test_splits": cluster_test_splits,
            "main_pairwise_best_params": dict(union_classifier.best_params or {}),
            "main_train_rows": int(_load_staged_array(union_arrays["X_train"]).shape[0]),
            "main_val_rows": int(_load_staged_array(union_arrays["X_val"]).shape[0]),
            "main_validation_roc_auc": main_validation_roc_auc,
            "nameless_pairwise_best_params": dict(nameless_union_classifier.best_params or {}),
            "nameless_train_rows": int(_load_staged_array(union_arrays["nameless_X_train"]).shape[0]),
            "nameless_val_rows": int(_load_staged_array(union_arrays["nameless_X_val"]).shape[0]),
            "nameless_validation_roc_auc": nameless_validation_roc_auc,
            "validation_group_counts": _validation_group_counts(validation_labels),
            **{f"main_{key}": value for key, value in main_selection.items()},
            **{f"nameless_{key}": value for key, value in nameless_selection.items()},
        }
        if mined is not None:
            training_summary["mined_pairs_by_block"] = mined_summary
        logger.info("pairwise training completed in %.3f seconds", time.perf_counter() - started)
    result = _publish_result(
        plan,
        union_clusterer,
        training_config,
        training_summary,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--name-counts-index-root",
        type=Path,
        required=True,
        help="Explicit manifest-backed name-count index directory.",
    )
    parser.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    parser.add_argument(
        "--search-seed", type=int, default=DEFAULT_SEARCH_SEED, help="Main Hyperopt seed. Add 1000 for nameless."
    )
    parser.add_argument(
        "--max-leaves",
        type=int,
        default=DEFAULT_SEARCH_MAX_LEAVES,
        help=f"Upper bound on num_leaves in the search space (2..{MAX_FAST_PLAN_LEAVES}).",
    )
    parser.add_argument("--max-trees", type=int, default=DEFAULT_MAX_TREES, help="Tree ceiling for each search trial.")
    parser.add_argument(
        "--confirm-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_CONFIRM_SEEDS,
        help="Distinct finalist fit seeds. The first seed is used for the shipped fit.",
    )
    parser.add_argument(
        "--confirm-top-k",
        type=int,
        default=DEFAULT_CONFIRM_TOP_K,
        help="Maximum number of distinct search finalists to confirm per head.",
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
    parser.add_argument(
        "--incumbent-parameters",
        type=Path,
        default=None,
        help="Optional JSON of LightGBM parameters per head that compete in the finalist confirmation round.",
    )
    parser.add_argument(
        "--fixed-parameters",
        type=Path,
        default=None,
        help="Optional JSON of LightGBM parameters for both heads; fits them directly instead of searching.",
    )
    parser.add_argument("--matrix-work-dir", type=Path, required=True)
    parser.add_argument("--block-inputs", type=Path, help="Linker inputs.json for mining training pairs.")
    add_sampling_arguments(parser)
    parser.add_argument(
        "--min-mined-validation-pairs",
        type=int,
        default=DEFAULT_MIN_MINED_VALIDATION_PAIRS,
        help="Require at least this many fitted mined pairs in the frozen validation fold.",
    )
    parser.add_argument("--identity-evidence", type=Path, help="Identity ledger used to label mined pairs.")
    parser.add_argument("--block-role-assignments", type=Path, help="Master assignment that defines the mined fold.")
    parser.add_argument(
        "--model-plan",
        type=Path,
        required=True,
        help="Arrow datasets, labels, held-out blocks, and EPS policy for this release run.",
    )
    parser.add_argument(
        "--total-ram-bytes",
        type=int,
        default=None,
        help="Optional explicit RAM budget; autodetected RAM is safety-capped when omitted.",
    )
    parser.add_argument(
        "--run-full",
        action="store_true",
        required=True,
        help="Acknowledge the full production training cost.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.DEBUG)
    parser = build_parser()
    train_pairwise_bundle(parser.parse_args(argv))


if __name__ == "__main__":
    main()
