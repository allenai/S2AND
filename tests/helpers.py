from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import tempfile
import threading
from argparse import Namespace
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from s2and.data import ANDData
from s2and.model import _IncrementalSeedSetup
from s2and.name_counts_index import NameCountsIndex


def incremental_seed_setup(
    required_assignments: dict[str, Any],
    recluster_map: dict[Any, Any],
    original_members: dict[Any, list[str]],
    split_members: dict[Any, list[str]],
) -> _IncrementalSeedSetup:
    """Build the private seed-setup record for tests that fake seed setup."""
    return _IncrementalSeedSetup(
        required_assignments=required_assignments,
        recluster_map=recluster_map,
        original_members=original_members,
        split_members=split_members,
    )


def pairwise_training_args(
    tmp_path: Path,
    *,
    output_dir: Path | None = None,
    **overrides: Any,
) -> Namespace:
    """Build pairwise release-training arguments for focused tests."""

    matrix_work_dir = tmp_path / "matrix_work"
    matrix_work_dir.mkdir(exist_ok=True)
    fixed_parameters = tmp_path / "fixed_parameters.json"
    recipe = {"num_leaves": 4, "n_estimators": 5, "min_child_samples": 1}
    fixed_parameters.write_text(json.dumps({"main": recipe, "nameless": recipe}), encoding="utf-8")
    values = {
        "run_full": True,
        "output_dir": output_dir or tmp_path / "production_model_v9.9",
        "fixed_parameters": fixed_parameters,
        "n_jobs": 1,
        "chunk_size": 8,
        "train_pairs_size": 4,
        "validation_pairs_size": 2,
        "random_seed": 1111,
        "matrix_work_dir": matrix_work_dir,
        "total_ram_bytes": 1_000_000_000_000,
        "model_plan": None,
        "name_counts_index_root": tmp_path / "name_counts_index",
    }
    values.update(overrides)
    return Namespace(**values)


def write_test_arrow_artifact_manifest(bundle_dir: Any, paths: dict[str, str]) -> Path:
    """Write the canonical manifest required by production Arrow boundaries."""

    from s2and.arrow_inputs import build_arrow_artifact_manifest, write_arrow_artifact_manifest

    manifest = build_arrow_artifact_manifest(paths, bundle_dir)
    return write_arrow_artifact_manifest(manifest, bundle_dir)


def write_minimal_arrow_prediction_bundle(
    bundle_dir: Any,
    *,
    include_specter: bool = False,
) -> dict[str, str]:
    """Write tiny valid Arrow tables, batch indexes, and a bound manifest."""

    import pyarrow as pa

    signature_ids = [str(index) for index in range(10)] + ["q1", "q2", "seed1"]
    tables = {
        "signatures": pa.table(
            {
                "signature_id": pa.array(signature_ids, type=pa.string()),
                "paper_id": pa.array(["p0"] * len(signature_ids), type=pa.string()),
                "author_first": pa.array(["Ada"] * len(signature_ids), type=pa.string()),
                "author_middle": pa.array([""] * len(signature_ids), type=pa.string()),
                "author_last": pa.array(["Lovelace"] * len(signature_ids), type=pa.string()),
                "author_suffix": pa.array([""] * len(signature_ids), type=pa.string()),
                "author_affiliations": pa.array([[]] * len(signature_ids), type=pa.list_(pa.string())),
                "author_position": pa.array([0] * len(signature_ids), type=pa.int64()),
                "author_block": pa.array(["a lovelace"] * len(signature_ids), type=pa.string()),
            }
        ),
        "papers": pa.table(
            {
                "paper_id": pa.array(["p0"], type=pa.string()),
                "title": pa.array(["Notes"], type=pa.string()),
                "venue": pa.array([""], type=pa.string()),
                "journal_name": pa.array([""], type=pa.string()),
            }
        ),
        "paper_authors": pa.table(
            {
                "paper_id": pa.array(["p0"], type=pa.string()),
                "position": pa.array([0], type=pa.int64()),
                "author_name": pa.array(["Ada Lovelace"], type=pa.string()),
            }
        ),
    }
    if include_specter:
        tables["specter"] = pa.table(
            {
                "paper_id": pa.array(["p0"], type=pa.string()),
                "embedding": pa.array([[1.0, 0.0]], type=pa.list_(pa.float32(), 2)),
            }
        )

    return write_arrow_tables_bundle(bundle_dir, tables)


def write_arrow_tables_bundle(bundle_dir: Any, tables: dict[str, Any]) -> dict[str, str]:
    """Write Arrow tables with their batch indexes and a bound manifest.

    Args:
        bundle_dir: Bundle directory, created if missing.
        tables: PyArrow tables keyed by bundle table name (``signatures``, ``papers``, ...).

    Returns:
        Bundle file paths keyed by manifest key.
    """

    from s2and.arrow_inputs import RAW_PLANNER_ARROW_BATCH_INDEX_KEYS, RAW_PLANNER_ARROW_KEY_COLUMNS
    from s2and.incremental_linking.feature_block import write_arrow_batch_lookup_index, write_arrow_ipc_table

    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for table_name, table in tables.items():
        arrow_path = root / f"{table_name}.arrow"
        paths[table_name] = write_arrow_ipc_table(table, arrow_path)
        index_key = RAW_PLANNER_ARROW_BATCH_INDEX_KEYS[table_name]
        index_path = root / f"{table_name}.{index_key}.bin"
        paths[index_key], _metrics = write_arrow_batch_lookup_index(
            arrow_path,
            index_path,
            key_column=RAW_PLANNER_ARROW_KEY_COLUMNS[table_name],
            table_name=table_name,
        )
    write_test_arrow_artifact_manifest(root, paths)
    return paths


def tiny_name_counts() -> dict[str, Any]:
    """Return a small deterministic name-count artifact for dummy tests."""

    return {
        "first_dict": {
            "abdul": 10,
            "alexander": 20,
            "dr": 30,
        },
        "last_dict": {
            "sattar": 40,
            "konovalov": 50,
        },
        "first_last_dict": {
            "abdul sattar": 60,
            "alexander konovalov": 70,
            "dr sattar": 80,
        },
        "last_first_initial_dict": {
            "sattar a": 90,
            "sattar d": 100,
            "konovalov a": 110,
        },
    }


def tiny_name_counts_tuple() -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Return tiny mappings for offline index-writer tests."""

    counts = tiny_name_counts()
    return (
        counts["first_dict"],
        counts["last_dict"],
        counts["first_last_dict"],
        counts["last_first_initial_dict"],
    )


_TINY_NAME_COUNTS_ROOT = Path(tempfile.mkdtemp(prefix="s2and-test-name-counts-"))
_TINY_NAME_COUNTS_LOCK = threading.Lock()
_TINY_NAME_COUNTS_PATH: str | None = None


def _cleanup_tiny_name_counts() -> None:
    shutil.rmtree(_TINY_NAME_COUNTS_ROOT, ignore_errors=True)


atexit.register(_cleanup_tiny_name_counts)


def tiny_name_counts_index_path() -> str:
    """Build and share one manifest-backed tiny index for Python tests."""

    global _TINY_NAME_COUNTS_PATH
    if _TINY_NAME_COUNTS_PATH is not None:
        return _TINY_NAME_COUNTS_PATH
    with _TINY_NAME_COUNTS_LOCK:
        if _TINY_NAME_COUNTS_PATH is None:
            from s2and.incremental_linking.feature_block_arrow import write_name_counts_index

            _TINY_NAME_COUNTS_PATH, _metrics = write_name_counts_index(
                _TINY_NAME_COUNTS_ROOT,
                tiny_name_counts_tuple(),
            )
    return _TINY_NAME_COUNTS_PATH


def tiny_name_counts_index() -> NameCountsIndex:
    """Return the shared verified native handle used by Python tests."""

    return NameCountsIndex.open(tiny_name_counts_index_path())


def equalish(a: float, b: float, rel_tol: float = 0.0, abs_tol: float = 1e-6) -> bool:
    if math.isnan(float(a)) and math.isnan(float(b)):
        return True
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)


def build_arrow_training_dataset(
    dataset: ANDData,
    bundle_dir: Any,
    *,
    name_counts: str | tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]] = "tiny",
) -> ANDData:
    """Round-trip an ``ANDData`` through the fixed Rust-training constructor.

    Rust featurizers are built from a retained ``ArrowDataset``, so
    tests that exercise the Rust featurizer on a hand-built ``ANDData`` must
    spool it to an Arrow bundle first. Writes signatures/papers/paper_authors
    (+ specter when the dataset carries embeddings) with the same writers
    production conversion uses, adds the raw-planner batch indexes and a
    ``name_counts_index`` sidecar (``"tiny"`` -> ``tiny_name_counts()``,
    ``"empty"`` -> empty lookups so every name-count query misses, or explicit
    ``(first, last, first_last, last_first_initial)`` count mappings), then
    returns a new fully initialized Rust-backed dataset.
    """

    from s2and.arrow_inputs import ArrowDataset
    from s2and.arrow_training import build_training_anddata_from_arrow
    from s2and.incremental_linking.feature_block_arrow import (
        write_name_counts_index,
        write_raw_arrow_batch_lookup_indexes,
    )
    from scripts.common.arrow_conversion_helpers import write_raw_planner_arrow_from_anddata

    if name_counts == "tiny":
        loader = tiny_name_counts_tuple
    elif name_counts == "empty":
        loader = lambda: ({}, {}, {}, {})  # noqa: E731
    elif isinstance(name_counts, tuple):
        explicit_counts = name_counts
        loader = lambda: explicit_counts  # noqa: E731
    else:
        raise ValueError(f"name_counts must be 'tiny', 'empty' or four count mappings, got {name_counts!r}")

    include_specter = bool(getattr(dataset, "specter_embeddings", None))
    arrow_paths = write_raw_planner_arrow_from_anddata(
        dataset,
        bundle_dir,
        include_specter=include_specter,
    )
    arrow_paths, _index_metrics = write_raw_arrow_batch_lookup_indexes(arrow_paths, bundle_dir)
    name_counts_index_path, _name_counts_metrics = write_name_counts_index(
        bundle_dir,
        loader(),
    )
    arrow_paths["name_counts_index"] = name_counts_index_path
    write_test_arrow_artifact_manifest(bundle_dir, arrow_paths)
    signature_to_cluster_id = getattr(dataset, "signature_to_cluster_id", None) or {}
    members_by_cluster: dict[str, list[str]] = {}
    for signature_id in dataset.signatures:
        cluster_id = str(signature_to_cluster_id.get(signature_id, f"singleton_{signature_id}"))
        members_by_cluster.setdefault(cluster_id, []).append(str(signature_id))
    clusters = {
        cluster_id: {
            "cluster_id": cluster_id,
            "signature_ids": signature_ids,
            "model_version": -1,
        }
        for cluster_id, signature_ids in members_by_cluster.items()
    }
    name_tuples = getattr(dataset, "name_tuples", None)
    if isinstance(name_tuples, frozenset):
        name_tuples = set(name_tuples)
    arrow_dataset = ArrowDataset.open(
        bundle_dir,
        require_specter=include_specter,
        require_name_counts_index=True,
    )
    return build_training_anddata_from_arrow(
        arrow_dataset,
        f"{dataset.name}_arrow",
        clusters=clusters,
        cluster_seeds=getattr(dataset, "cluster_seeds_path", None),
        altered_cluster_signatures=getattr(dataset, "altered_cluster_signatures", None),
        train_pairs_size=int(getattr(dataset, "train_pairs_size", 30_000)),
        val_pairs_size=int(getattr(dataset, "val_pairs_size", 5_000)),
        test_pairs_size=int(getattr(dataset, "test_pairs_size", 5_000)),
        random_seed=int(getattr(dataset, "random_seed", 1111)),
        n_jobs=int(getattr(dataset, "n_jobs", 1)),
        name_tuples=name_tuples,
    )


class RustConstraints:
    """Hard-constraint values for a JSON-built ``ANDData``, computed by the Rust featurizer.

    The dataset is converted once to an Arrow training dataset. Seeds and alias pairs come
    from the JSON dataset, so a test states its inputs once and asks Rust for the verdicts.
    """

    def __init__(self, dataset: ANDData, bundle_dir: Any, *, name_counts: str = "tiny") -> None:
        from s2and.feature_port import _get_rust_feature_data

        arrow_dataset = build_arrow_training_dataset(dataset, bundle_dir, name_counts=name_counts)
        self._base = _get_rust_feature_data(arrow_dataset)
        self._dataset = dataset
        self._index = {str(signature_id): index for index, signature_id in enumerate(self._base.signature_ids())}

    def values(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        cluster_seeds_require: Mapping[str, Any] | None = None,
        cluster_seeds_disallow: set[tuple[str, str]] | None = None,
        **kwargs: Any,
    ) -> list[float | None]:
        """Return one constraint value (or None) per pair; kwargs are the constraint flags and values."""
        from s2and.rust_calls import get_constraints_matrix_indexed_rust

        require = self._dataset.cluster_seeds_require if cluster_seeds_require is None else cluster_seeds_require
        disallow = self._dataset.cluster_seeds_disallow if cluster_seeds_disallow is None else cluster_seeds_disallow
        featurizer = self._base.with_cluster_seeds(dict(require), set(disallow))
        return get_constraints_matrix_indexed_rust(
            [(self._index[str(left)], self._index[str(right)]) for left, right in pairs],
            featurizer=featurizer,
            **kwargs,
        )

    def value(self, left: str, right: str, **kwargs: Any) -> float | None:
        """Return the constraint value of one pair."""
        return self.values([(left, right)], **kwargs)[0]


def build_dummy_dataset(
    name: str,
    *,
    mode: str = "train",
    name_counts_index: bool | str | os.PathLike[str] | NameCountsIndex | None = None,
    n_jobs: int = 1,
) -> ANDData:
    resolved_name_counts_index = tiny_name_counts_index() if name_counts_index is True else name_counts_index
    return ANDData(
        "tests/dummy/signatures.json",
        "tests/dummy/papers.json",
        clusters="tests/dummy/clusters.json",
        name=name,
        mode=mode,
        name_counts_index=resolved_name_counts_index,
        preprocess=True,
        n_jobs=n_jobs,
    )


def request_bundle(
    root: Path, block: str, rows: list[tuple[str, str | None]], *, first_names: Mapping[str, str] | None = None
) -> Path:
    """Write a tiny intake request from paper IDs and deposited ORCIDs."""
    import tarfile

    import pyarrow as pa

    root.mkdir(parents=True, exist_ok=True)
    name = block.replace(" ", "_")
    first, last = block.split()
    papers = [paper for paper, _ in rows]
    firsts = [(first_names or {}).get(paper, first) for paper in papers]
    directory = root / name
    write_arrow_tables_bundle(
        directory,
        {
            "signatures": pa.table(
                {
                    "signature_id": [f"{paper}-0" for paper in papers],
                    "paper_id": papers,
                    "author_position": [0] * len(papers),
                    "author_first": firsts,
                    "author_middle": [""] * len(papers),
                    "author_last": [last] * len(papers),
                    "author_suffix": [""] * len(papers),
                    "author_affiliations": pa.array([[]] * len(papers), type=pa.list_(pa.string())),
                    "author_block": [block] * len(papers),
                    "author_orcid": pa.array([orcid for _, orcid in rows], type=pa.string()),
                }
            ),
            "papers": pa.table(
                {
                    "paper_id": papers,
                    "title": ["Study"] * len(papers),
                    "venue": [""] * len(papers),
                    "journal_name": [""] * len(papers),
                }
            ),
            "paper_authors": pa.table(
                {"paper_id": papers, "position": [0] * len(papers), "author_name": [f"{f} {last}" for f in firsts]}
            ),
            "specter": pa.table(
                {"paper_id": papers, "embedding": pa.array([[1.0, 0.0]] * len(papers), type=pa.list_(pa.float32(), 2))}
            ),
        },
    )
    path = root / f"{name}.arrow.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for arrow in directory.glob("*.arrow"):
            archive.add(arrow, arcname=arrow.name)
    return path


def condensed_from_square(square: np.ndarray) -> np.ndarray:
    """Return the condensed upper triangle of a square distance matrix."""
    return np.asarray(square)[np.triu_indices(len(square), 1)]
