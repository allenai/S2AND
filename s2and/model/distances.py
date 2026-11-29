"""Score pairs and build distance matrices for clustering."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from s2and import memory_budget
from s2and.consts import LARGE_DISTANCE, LARGE_INTEGER
from s2and.corrections.block_corrections import corrections_copy_codes
from s2and.data import ANDData
from s2and.feature_port import _get_rust_featurizer
from s2and.featurizer import FeaturizationInfo
from s2and.incremental_linking.attach_reuse import ResidualModelDistances, attachment_dataset_key
from s2and.incremental_linking.policy import (
    require_arrow_name_counts_index_for_clusterer as _require_arrow_name_counts_index_for_clusterer,
)
from s2and.incremental_linking.policy import (
    require_dataset_name_counts_binding_for_clusterer,
    require_rust_featurizer_name_counts_binding_for_clusterer,
)
from s2and.model_pairwise import native_pairwise_scorers
from s2and.prediction_state import PredictionState
from s2and.runtime import RuntimeContext, build_runtime_context, require_arrow_backed_dataset
from s2and.rust_calls import _get_constraint_labels_block_upper_triangle_indexed_rust
from s2and.supervision import normalize_partial_supervision
from s2and.thread_config import resolve_n_jobs

from ._shared import logger
from .constraints import (
    _build_signature_index_by_id,
    _orcid_name_waiver_setting,
)
from .incremental import _estimator_cache_fingerprint

if TYPE_CHECKING:
    from .clusterer import Clusterer
    from .incremental import _AttachmentBlockState

# Blocks up to this size fill their distance matrices concurrently; larger
# ones have enough tiles to use the pool alone.
_CONCURRENT_DISTANCE_BLOCK_MAX_SIZE = 512


_CONCURRENT_DISTANCE_BLOCKS = 8


def _count_selected_features(featurizer_info: FeaturizationInfo) -> int:
    """Count the number of feature indices selected by features_to_use."""
    return len(_selected_feature_indices(featurizer_info))


def _selected_feature_indices(featurizer_info: FeaturizationInfo) -> list[int]:
    return featurizer_info.selected_feature_indices()


def _condensed_pair_index(block_size: int, left: int, right: int) -> int:
    if left >= right:
        raise ValueError(f"Expected left < right; got left={left} right={right}")
    return int(block_size * left - (left * (left + 1) // 2) + (right - left - 1))


def _build_partial_supervision_offset_maps_for_block(
    signatures: list[str],
    partial_supervision: dict[tuple[str, str], int | float],
) -> tuple[dict[int, float], dict[int, float]]:
    if not partial_supervision:
        return {}, {}
    signature_to_local_idx = {signature: idx for idx, signature in enumerate(signatures)}
    block_size = len(signatures)
    direct_overrides: dict[int, float] = {}
    reverse_overrides: dict[int, float] = {}
    for (sig_id_1, sig_id_2), value in partial_supervision.items():
        left = signature_to_local_idx.get(sig_id_1)
        right = signature_to_local_idx.get(sig_id_2)
        if left is None or right is None or left == right:
            continue
        adjusted = float(value - LARGE_INTEGER)
        if left < right:
            offset = _condensed_pair_index(block_size, left, right)
            direct_overrides[offset] = adjusted
        else:
            offset = _condensed_pair_index(block_size, right, left)
            reverse_overrides[offset] = adjusted
    return direct_overrides, reverse_overrides


def _partial_supervision_label_overrides_for_block(
    signatures: list[str],
    partial_supervision: dict[tuple[str, str], int | float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted condensed pair offsets and their supervision labels for one block.

    A pair given in block order wins over the same pair given in reverse order.
    """
    direct_overrides, reverse_overrides = _build_partial_supervision_offset_maps_for_block(
        signatures,
        partial_supervision,
    )
    overrides = {**reverse_overrides, **direct_overrides}
    offsets = sorted(overrides)
    return (
        np.asarray(offsets, dtype=np.int64),
        np.asarray([overrides[pair_offset] for pair_offset in offsets], dtype=np.float64),
    )


def _compute_predict_batch_chunk_plan(
    num_features: int,
    *,
    selected_feature_count: int | None = None,
    nameless_feature_count: int = 0,
    total_pairs: int,
    total_ram_bytes: int | None = None,
) -> memory_budget.RustBatchChunkPlan | None:
    """Compute a bounded pair-batch plan for exact/non-incremental prediction."""
    if total_ram_bytes is None:
        return None
    return memory_budget.compute_rust_batch_chunk_plan(
        num_features=num_features,
        total_pairs=max(1, int(total_pairs)),
        total_rows=max(1, int(total_pairs)),
        selected_feature_count=selected_feature_count,
        nameless_feature_count=nameless_feature_count,
        total_ram_bytes=total_ram_bytes,
        detect_cgroup_fn=memory_budget.detect_cgroup_total_ram_bytes_best_effort,
        detect_total_fn=memory_budget.detect_total_ram_bytes_best_effort,
        current_rss_fn=memory_budget.current_rss_bytes_best_effort,
    )


def _predict_pair_chunk_plan(
    self: Clusterer,
    *,
    total_pairs: int,
    total_ram_bytes: int | None,
) -> tuple[int, memory_budget.RustBatchChunkPlan | None]:
    """Return the pair chunk size for exact prediction and the RAM plan that bounds it.

    The chunk size is ``self.batch_size``, lowered to the plan's ``chunk_pairs`` when a RAM
    budget is given, and at least one.
    """
    selected_count = _count_selected_features(self.featurizer_info)
    nameless_count = (
        _count_selected_features(self.nameless_featurizer_info) if self.nameless_featurizer_info is not None else 0
    )
    batch_chunk_plan = _compute_predict_batch_chunk_plan(
        self.featurizer_info.number_of_features,
        selected_feature_count=selected_count,
        nameless_feature_count=nameless_count,
        total_pairs=total_pairs,
        total_ram_bytes=total_ram_bytes,
    )
    pair_chunk_size = max(
        1,
        min(
            int(self.batch_size),
            int(batch_chunk_plan.chunk_pairs) if batch_chunk_plan is not None else int(self.batch_size),
        ),
    )
    return pair_chunk_size, batch_chunk_plan


def _predict_distance_matrix_bytes(block_size: int) -> int:
    """Return the bytes of one block's condensed float64 distance matrix."""
    if block_size <= 1:
        return 0
    return int(block_size * (block_size - 1) // 2 * np.dtype(np.float64).itemsize)


def _guard_predict_block_matrix_allocation(
    *,
    block_key: str,
    block_size: int,
    total_ram_bytes: int | None,
    copies_codes: bool = False,
    extra_bytes: int = 0,
) -> None:
    """Fail fast before exact prediction allocates a block matrix above the RAM budget.

    Linkage works in the matrix, so the matrix is the block's peak. The post-linkage
    corrections add their one-byte-per-pair copy. A block with profile exclusions also keeps a
    second matrix for relinking, which this guard does not count. Callers can supply extra
    allocations through `extra_bytes`.
    """
    if total_ram_bytes is None or block_size <= 1:
        return
    snapshot = memory_budget.memory_snapshot_for_stage(
        total_ram_bytes=total_ram_bytes,
        detect_cgroup_fn=memory_budget.detect_cgroup_total_ram_bytes_best_effort,
        detect_total_fn=memory_budget.detect_total_ram_bytes_best_effort,
        current_rss_fn=memory_budget.current_rss_bytes_best_effort,
    )
    matrix_bytes = _predict_distance_matrix_bytes(block_size)
    if copies_codes:
        matrix_bytes += int(block_size * (block_size - 1) // 2)
    matrix_bytes += extra_bytes
    if matrix_bytes <= int(snapshot.available_bytes):
        return
    raise MemoryError(
        "Predict exact block exceeds memory budget before matrix allocation: "
        f"block={block_key} block_size={block_size} matrix_bytes={matrix_bytes} "
        f"available_bytes={int(snapshot.available_bytes)} total_ram_bytes={int(snapshot.total_ram_bytes)} "
        f"current_rss_bytes={int(snapshot.current_rss_bytes)} total_ram_source={snapshot.total_ram_source} "
        f"current_rss_source={snapshot.current_rss_source}"
    )


# Tests shrink the one-pass tiles to cross tile edges in small blocks.
_one_pass_tile_overrides: dict[str, int] = {}


def _request_rust_featurizer(
    self: Clusterer,
    dataset: ANDData,
    prediction_state: PredictionState | None = None,
) -> Any:
    """Return the dataset's Rust featurizer with request seeds and the model's paper-year rule.

    Seeds come from ``prediction_state`` when given, else from ``dataset``.
    """
    rust_featurizer = _get_rust_featurizer(dataset, prediction_state=prediction_state)
    if self.featurizer_info.legacy_paper_years:
        rust_featurizer = rust_featurizer.with_legacy_paper_years()
    return rust_featurizer


def make_distance_matrices(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    dataset: ANDData,
    partial_supervision: dict[tuple[str, str], int | float] | None = None,
    disable_tqdm: bool = False,
    incremental_dont_use_cluster_seeds: bool = False,
    total_ram_bytes: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Creates the distance matrices for the input blocks.
    Note: This function is much more complicated than it needs to be in an
    effort to reduce its memory footprint

    Parameters
    ----------
    block_dict: Dict
        the block dictionary to make distances for
    dataset: ANDData
        the dataset
    partial_supervision: Dict
        the dictionary of partial supervision provided with this dataset/these blocks
    disable_tqdm: bool
        whether to turn off the tqdm progress bars in this function
    incremental_dont_use_cluster_seeds: bool
        whether to ignore dataset cluster seeds while resolving constraints in incremental flows
    total_ram_bytes: int | None
        Optional RAM allowance for matrix allocation, pair-feature batches, and native scoring.

    Returns
    -------
    Dict: the distance matrix dictionary, keyed by block key. FastCluster
        condensed matrices use float64, matching streaming prediction.
    """
    partial_supervision = normalize_partial_supervision(partial_supervision)
    require_dataset_name_counts_binding_for_clusterer(
        self,
        dataset,
        context="Clusterer.make_distance_matrices",
    )
    arrow_dataset = require_arrow_backed_dataset(dataset, "Clusterer.make_distance_matrices")
    _require_arrow_name_counts_index_for_clusterer(
        self,
        arrow_dataset,
        context="Clusterer.make_distance_matrices Arrow featurizer",
    )
    # One path builds Rust matrices for every caller, so training and inference agree.
    return self._make_distance_matrices_from_verified_rust_featurizer(
        block_dict,
        _request_rust_featurizer(self, dataset),
        partial_supervision=partial_supervision,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=dataset.runtime_context,
        total_ram_bytes=total_ram_bytes,
    )


def make_distance_matrices_from_rust_featurizer(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    rust_featurizer: object,
    partial_supervision: dict[tuple[str, str], int | float] | None = None,
    incremental_dont_use_cluster_seeds: bool = False,
    runtime_context: RuntimeContext | None = None,
    pair_chunk_size: int | None = None,
    total_ram_bytes: int | None = None,
) -> dict[str, np.ndarray]:
    """Build full-predict distance matrices from an existing Rust featurizer.

    This is the ANDData-free full-predict bridge for Arrow/native Rust
    inputs. It reuses the same Rust block upper-triangle feature and
    constraint APIs as `make_distance_matrices`, but takes the already-built
    featurizer directly instead of looking it up through an `ANDData`.
    """

    partial_supervision = normalize_partial_supervision(partial_supervision)
    require_rust_featurizer_name_counts_binding_for_clusterer(
        self,
        rust_featurizer,
        context="Clusterer.make_distance_matrices_from_rust_featurizer",
    )
    if self.featurizer_info.legacy_paper_years:
        rust_featurizer = cast(Any, rust_featurizer).with_legacy_paper_years()
    return self._make_distance_matrices_from_verified_rust_featurizer(
        block_dict,
        rust_featurizer,
        partial_supervision=partial_supervision,
        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
        runtime_context=runtime_context,
        pair_chunk_size=pair_chunk_size,
        total_ram_bytes=total_ram_bytes,
    )


def _fill_cached_residual_model_distances(
    self: Clusterer,
    state: _AttachmentBlockState,
    signatures: list[str],
    output: np.ndarray,
    *,
    rust_featurizer: Any,
    block_signature_indices: list[int],
    block_scorers: tuple[Any, Any | None],
    selected_indices: list[int],
    nameless_selected_indices: list[int] | None,
    total_ram_bytes: int | None,
) -> bool:
    """Fill model scores only, leaving constraints and caller distances to this request."""
    reuse = state.attach_reuse
    group = state.residual_group
    if reuse is None or group is None or not self.suppress_orcid or not reuse.residuals.limit:
        return False

    key = (
        attachment_dataset_key(state.arrow_dataset),
        group,
        state.name_tuples,
        _estimator_cache_fingerprint(self.classifier),
        _estimator_cache_fingerprint(self.nameless_classifier),
        tuple(selected_indices),
        None if nameless_selected_indices is None else tuple(nameless_selected_indices),
        self.featurizer_info.legacy_paper_years,
    )
    with reuse.residual_lock:
        cached = reuse.residuals.get(key)
        new_entry = cached is None
        size = len(group)
        pair_count = size * (size - 1) // 2
        retained_bytes = pair_count * output.itemsize + size * 128 if new_entry else 0
        if new_entry and not reuse.residuals.fits(retained_bytes):
            return False
        # Budget the gathered labels, cache indices, and native override offsets.
        index_bytes = output.size * (np.dtype(np.intp).itemsize + np.dtype(np.int64).itemsize)
        try:
            _guard_predict_block_matrix_allocation(
                block_key="attachment queries",
                block_size=len(signatures),
                total_ram_bytes=total_ram_bytes,
                extra_bytes=retained_bytes + index_bytes,
            )
        except MemoryError as exc:
            logger.info("Attachment reuse residual matrix bypassed: %s", exc)
            return False
        if cached is None:
            cached = ResidualModelDistances(
                {sid: i for i, sid in enumerate(group)}, np.full(pair_count, np.nan, dtype=output.dtype)
            )
        cache_offsets = cached.subset_offsets(signatures)
        if cache_offsets is None:
            return False
        # NaNs ask the native fill to score a pair. Known scores pass through unchanged.
        rust_featurizer.fill_block_distances_indexed(
            block_signature_indices,
            output,
            0.0,
            np.arange(output.size, dtype=np.int64),
            cached.values[cache_offsets],
            selected_indices,
            block_scorers[0],
            nameless_selected_indices,
            block_scorers[1],
            use_constraints=False,
            suppress_orcid=True,
            num_threads=resolve_n_jobs(self.n_jobs),
            **_one_pass_tile_overrides,
        )
        cached.values[cache_offsets] = output
        if new_entry:
            reuse.residuals.store(key, cached, retained_bytes)
        return True


def _make_distance_matrices_from_verified_rust_featurizer(
    self: Clusterer,
    block_dict: dict[str, list[str]],
    rust_featurizer: object,
    partial_supervision: dict[tuple[str, str], int | float] | None = None,
    incremental_dont_use_cluster_seeds: bool = False,
    runtime_context: RuntimeContext | None = None,
    pair_chunk_size: int | None = None,
    total_ram_bytes: int | None = None,
    signature_index_by_id: Mapping[str, int] | None = None,
    prediction_state: PredictionState | None = None,
    residual_reuse: _AttachmentBlockState | None = None,
) -> dict[str, np.ndarray]:
    """Build matrices after the request boundary verified the featurizer binding."""

    if prediction_state is None:
        prediction_state = PredictionState()

    if runtime_context is None:
        runtime_context = build_runtime_context("cluster_predict_rust_featurizer")
    if partial_supervision is None:
        partial_supervision = {}

    if signature_index_by_id is None:
        signature_index_by_id = _build_signature_index_by_id(rust_featurizer)
    selected_indices = _selected_feature_indices(self.featurizer_info)
    nameless_selected_indices = (
        _selected_feature_indices(self.nameless_featurizer_info)
        if self.nameless_classifier is not None and self.nameless_featurizer_info is not None
        else None
    )
    total_pairs = sum(len(signatures) * (len(signatures) - 1) // 2 for signatures in block_dict.values())
    resolved_pair_chunk_size, _ = _predict_pair_chunk_plan(
        self, total_pairs=total_pairs, total_ram_bytes=total_ram_bytes
    )
    if pair_chunk_size is not None:
        resolved_pair_chunk_size = min(resolved_pair_chunk_size, max(1, int(pair_chunk_size)))

    # Load the boosters before the allocation guard reads resident memory.
    # A request without pairs needs no classifier.
    block_scorers: tuple[Any, Any | None] = (
        native_pairwise_scorers(self.classifier, self.nameless_classifier) if total_pairs else (None, None)
    )
    pairwise_probas: dict[str, np.ndarray] = {}
    model_predict_seconds = 0.0
    constraint_seconds = 0.0
    chunk_count = 0
    total_start = time.perf_counter()
    for block_key, signatures in block_dict.items():
        block_size = int(len(signatures))
        block_pair_count = int(block_size * (block_size - 1) // 2)
        _guard_predict_block_matrix_allocation(
            block_key=block_key,
            block_size=block_size,
            total_ram_bytes=total_ram_bytes,
            copies_codes=corrections_copy_codes(self),
        )
        pairwise_proba = np.zeros(block_pair_count, dtype=np.float64)
        pairwise_probas[block_key] = pairwise_proba
        if block_size <= 1:
            continue

        block_signature_indices = [int(signature_index_by_id[str(signature_id)]) for signature_id in signatures]
        override_offsets, override_labels = _partial_supervision_label_overrides_for_block(
            signatures,
            partial_supervision,
        )
        main_booster, nameless_booster = block_scorers
        stage_start = time.perf_counter()
        # A NaN override clears a native label and needs the original model score.
        if (
            residual_reuse is not None
            and not np.isnan(override_labels).any()
            and _fill_cached_residual_model_distances(
                self,
                residual_reuse,
                signatures,
                pairwise_proba,
                rust_featurizer=rust_featurizer,
                block_signature_indices=block_signature_indices,
                block_scorers=block_scorers,
                selected_indices=selected_indices,
                nameless_selected_indices=nameless_selected_indices,
                total_ram_bytes=total_ram_bytes,
            )
        ):
            model_predict_seconds += time.perf_counter() - stage_start
            stage_start = time.perf_counter()
            if self.use_default_constraints_as_supervision:
                for offset in range(0, block_pair_count, resolved_pair_chunk_size):
                    count = min(resolved_pair_chunk_size, block_pair_count - offset)
                    labels = _get_constraint_labels_block_upper_triangle_indexed_rust(
                        block_signature_indices,
                        large_integer=LARGE_INTEGER,
                        start_offset=offset,
                        max_pairs=count,
                        dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                        incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
                        num_threads=self.n_jobs,
                        featurizer=rust_featurizer,
                        suppress_orcid=True,
                    )
                    constrained = ~np.isnan(labels)
                    pairwise_proba[offset : offset + count][constrained] = labels[constrained] + LARGE_INTEGER
            # Caller distances take precedence over the native constraint.
            pairwise_proba[override_offsets] = override_labels + LARGE_INTEGER
            constraint_seconds += time.perf_counter() - stage_start
        else:
            # One native pass labels, scores and writes every pair; no pair
            # features cross into Python.
            cast(Any, rust_featurizer).fill_block_distances_indexed(
                block_signature_indices,
                pairwise_proba,
                LARGE_INTEGER,
                override_offsets,
                override_labels,
                selected_indices,
                main_booster,
                nameless_selected_indices,
                nameless_booster,
                use_constraints=bool(self.use_default_constraints_as_supervision),
                low_value=0.0,
                high_value=LARGE_DISTANCE,
                dont_merge_cluster_seeds=self.dont_merge_cluster_seeds,
                incremental_dont_use_cluster_seeds=incremental_dont_use_cluster_seeds,
                suppress_orcid=bool(getattr(self, "suppress_orcid", False)),
                num_threads=resolve_n_jobs(self.n_jobs),
                orcid_name_waiver=_orcid_name_waiver_setting(self),
                **_one_pass_tile_overrides,
            )
            model_predict_seconds += time.perf_counter() - stage_start
        chunk_count += 1

    logger.info(
        "Telemetry stage: stage=model_predict_rust_featurizer_total seconds=%.3f blocks=%d",
        model_predict_seconds,
        len(block_dict),
    )
    telemetry = {
        "total_seconds": float(time.perf_counter() - total_start),
        "constraint_seconds": float(constraint_seconds),
        "model_predict_seconds": float(model_predict_seconds),
        "block_count": int(len(block_dict)),
        "pair_count": int(total_pairs),
        "chunk_count": int(chunk_count),
        "resolved_pair_chunk_size": int(resolved_pair_chunk_size),
    }
    prediction_state.telemetry["rust_featurizer_make_dists"] = telemetry
    logger.info(
        "Telemetry stage: stage=rust_featurizer_make_dists total_seconds=%.3f "
        "constraint_seconds=%.3f model_predict_seconds=%.3f "
        "blocks=%d pairs=%d chunks=%d pair_chunk_size=%d",
        telemetry["total_seconds"],
        telemetry["constraint_seconds"],
        telemetry["model_predict_seconds"],
        telemetry["block_count"],
        telemetry["pair_count"],
        telemetry["chunk_count"],
        telemetry["resolved_pair_chunk_size"],
    )
    return pairwise_probas
