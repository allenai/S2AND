"""Convert S2AND runtime inputs into direct-Rust Arrow artifacts.

The runtime bundle writer emits bounded Arrow IPC file-format tables plus the
current S2AND raw-planner batch-index sidecars (S2ABI003).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from s2and._atomic_io import exclusive_file_lock  # noqa: E402
from s2and._sha256 import sha256_file as _file_sha256  # noqa: E402
from s2and.arrow_inputs import (  # noqa: E402
    ArrowDataset,
    build_arrow_artifact_manifest,
    read_arrow_collection_root,
    require_name_counts_index_artifact,
    write_arrow_artifact_manifest,
)
from s2and.arrow_provenance import PROVENANCE_FILENAME, write_conversion_provenance  # noqa: E402
from s2and.arrow_schema import validate_arrow_schema  # noqa: E402
from scripts.common.arrow_roots import write_root_manifest  # noqa: E402

logger = logging.getLogger(__name__)


BENCHMARK_DATASETS = ("aminer", "arnetminer", "inspire", "kisti", "medline", "pubmed", "qian", "zbmath")
_ROOT_MANIFEST_LOCK_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class RuntimeDatasetSources:
    """Source files for one table-shaped runtime dataset."""

    dataset: str
    source_dir: Path
    signatures_path: Path
    papers_path: Path
    clusters_path: Path | None = None
    specter_path: Path | None = None
    specter2_path: Path | None = None
    train_pairs_path: Path | None = None
    val_pairs_path: Path | None = None
    test_pairs_path: Path | None = None


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as infile:
        return json.load(infile)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolve_manifest_path(path_value: Any, base_dir: Path | None) -> Path:
    path = Path(str(path_value))
    if path.is_absolute() or base_dir is None:
        return path
    return base_dir / path


def _manifest_relative_path(path_value: Any, manifest_dir: Path) -> str:
    path = Path(str(path_value))
    try:
        return Path(os.path.relpath(str(path.resolve()), str(manifest_dir.resolve()))).as_posix()
    except ValueError:
        return path.as_posix()


def _read_generic_root_manifest(
    root_manifest_path: Path,
    *,
    ignore_dataset: str | None = None,
) -> dict[str, Path]:
    datasets, _replays, release_version = read_arrow_collection_root(
        root_manifest_path,
        ignore_dataset=ignore_dataset,
    )
    if release_version is not None:
        raise ValueError(f"Generic Arrow conversion cannot modify a published root: {root_manifest_path}")
    return datasets


def _validate_existing_root_manifest(root_manifest_path: Path) -> None:
    if root_manifest_path.exists():
        _read_generic_root_manifest(root_manifest_path)


def _root_manifest_lock(output_root: Path) -> Any:
    root_manifest_path = output_root / "manifest.json"
    lock_path = root_manifest_path.with_suffix(root_manifest_path.suffix + ".lock")
    return exclusive_file_lock(lock_path, timeout_seconds=_ROOT_MANIFEST_LOCK_TIMEOUT_SECONDS)


def _write_root_manifest_entry(output_root: Path, *, dataset_name: str, dataset_dir: Path) -> None:
    """Add or update one dataset in the root manifest; the caller holds the root lock."""
    root_manifest_path = output_root / "manifest.json"
    dataset_manifests: dict[str, str] = {}
    if root_manifest_path.exists():
        existing_datasets = _read_generic_root_manifest(
            root_manifest_path,
            ignore_dataset=dataset_name,
        )
        dataset_manifests = {
            name: _manifest_relative_path(path, output_root) for name, path in existing_datasets.items()
        }
    dataset_manifests[dataset_name] = _manifest_relative_path(
        dataset_dir / "manifest.json",
        output_root,
    )
    write_root_manifest(
        output_root,
        dataset_manifests=dataset_manifests,
    )


def _upsert_root_manifest(output_root: Path, *, dataset_name: str, dataset_dir: Path) -> None:
    with _root_manifest_lock(output_root):
        _write_root_manifest_entry(output_root, dataset_name=dataset_name, dataset_dir=dataset_dir)


def _mapping_by_id(rows: Any, *, id_key: str, label: str) -> dict[str, Mapping[str, Any]]:
    if isinstance(rows, Mapping):
        return {str(key): value for key, value in rows.items()}
    if not isinstance(rows, Sequence) or isinstance(rows, str | bytes):
        raise TypeError(f"{label} must be a JSON object or list")
    mapped: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError(f"{label} rows must be objects")
        row_id = row.get(id_key)
        if row_id is None:
            raise ValueError(f"{label} row is missing {id_key!r}")
        row_key = str(row_id)
        if row_key in mapped:
            raise ValueError(f"{label} contains duplicate {id_key}: {row_key!r}")
        mapped[row_key] = row
    return mapped


def join_canonical_benchmark_names(
    signatures: Mapping[str, Any],
    canonical_rows: Sequence[Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Replace benchmark name fields with canonical rows joined by signature ID."""

    fields = ("first", "middle", "last")
    for signature_id, signature in signatures.items():
        if signature["signature_id"] != signature_id:
            raise ValueError(f"benchmark signature key does not match signature_id: {signature_id!r}")

    canonical_by_id = _mapping_by_id(canonical_rows, id_key="signature_id", label="canonical name rows")

    missing = sorted(signatures.keys() - canonical_by_id.keys())
    extra = sorted(canonical_by_id.keys() - signatures.keys())
    if missing or extra:
        raise ValueError(
            "canonical name signature IDs must exactly match benchmark signatures: "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )

    field_divergence_counts = {field: 0 for field in fields}
    changed_signature_count = 0
    joined: dict[str, dict[str, Any]] = {}
    for signature_id in sorted(signatures):
        signature = signatures[signature_id]
        author_info = dict(signature["author_info"])
        canonical = canonical_by_id[signature_id]
        changed = False
        for field in fields:
            if author_info.get(field) != canonical[field]:
                field_divergence_counts[field] += 1
                changed = True
            author_info[field] = canonical[field]
        changed_signature_count += int(changed)
        joined[signature_id] = {**signature, "author_info": author_info}

    return joined, {
        "rows": len(joined),
        "changed_signatures": changed_signature_count,
        "field_changes": field_divergence_counts,
    }


def _altered_values(payload: Mapping[str, Any]) -> list[str]:
    values = payload.get("altered_cluster_signatures") or []
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError("altered_cluster_signatures must be a list when present")
    return [str(value) for value in values]


def _profile_exclusion_pairs(
    payload: Mapping[str, Any], signature_ids: Collection[str]
) -> list[tuple[str, str]] | None:
    """Return ``(anchor, excluded)`` pairs from the request, or None when the request has none.

    ``profile_exclusions`` is a list of ``[anchor_signature_id, excluded_signature_id]`` pairs,
    or an object that maps each anchor to its excluded signature ids.
    """
    value = payload.get("profile_exclusions")
    if value is None:
        return None
    pairs: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for anchor, excluded in value.items():
            if isinstance(excluded, str | bytes) or not isinstance(excluded, Sequence):
                raise TypeError("profile_exclusions object values must be signature-id lists")
            pairs.extend((str(anchor), str(signature_id)) for signature_id in excluded)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        for entry in value:
            if isinstance(entry, str | bytes) or not isinstance(entry, Sequence) or len(entry) != 2:
                raise TypeError("profile_exclusions list entries must be [anchor, excluded] pairs")
            pairs.append((str(entry[0]), str(entry[1])))
    else:
        raise TypeError("profile_exclusions must be an object or list")
    unknown = sorted({signature_id for pair in pairs for signature_id in pair if signature_id not in signature_ids})
    if unknown:
        raise ValueError(f"profile_exclusions references unknown signature ids: {unknown[:10]}")
    return pairs


def _require_groups_from_service_payload(value: Any) -> list[list[str]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        values = list(value.values())
        if all(
            not isinstance(item, Mapping) and (not isinstance(item, Sequence) or isinstance(item, str | bytes))
            for item in values
        ):
            groups_by_component: dict[str, list[str]] = {}
            for signature_id, component_key in value.items():
                groups_by_component.setdefault(str(component_key), []).append(str(signature_id))
            return list(groups_by_component.values())
        groups: list[list[str]] = []
        for members in values:
            if not isinstance(members, Sequence) or isinstance(members, str | bytes):
                raise TypeError("cluster_seeds.require must be either signature->cluster or cluster->signature-list")
            groups.append([str(signature_id) for signature_id in members])
        return groups
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        groups: list[list[str]] = []
        for item in value:
            if not isinstance(item, Sequence) or isinstance(item, str | bytes):
                raise TypeError("cluster_seeds.require list entries must be signature-id lists")
            groups.append([str(signature_id) for signature_id in item])
        return groups
    raise TypeError("cluster_seeds.require must be an object or list")


def _disallow_pairs_from_service_payload(value: Any) -> list[tuple[str, str]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        pairs: list[tuple[str, str]] = []
        for left, right_values in value.items():
            if isinstance(right_values, Mapping):
                iterable_values = right_values.keys()
            elif isinstance(right_values, Sequence) and not isinstance(right_values, str | bytes):
                iterable_values = right_values
            else:
                raise TypeError("cluster_seeds.disallow object values must be signature-id lists or objects")
            pairs.extend((str(left), str(right)) for right in iterable_values)
        return pairs
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        pairs = []
        for item in value:
            if not isinstance(item, Sequence) or isinstance(item, str | bytes) or len(item) != 2:
                raise TypeError("cluster_seeds.disallow list entries must be pairs")
            pairs.append((str(item[0]), str(item[1])))
        return pairs
    raise TypeError("cluster_seeds.disallow must be an object or list")


def _cluster_seeds_payload(payload: Mapping[str, Any]) -> Any:
    cluster_seeds = payload.get("cluster_seeds")
    if not isinstance(cluster_seeds, Mapping) or not ({"require", "disallow"} & set(cluster_seeds)):
        return cluster_seeds
    unexpected_keys = sorted(set(cluster_seeds).difference({"require", "disallow"}))
    if unexpected_keys:
        raise ValueError(f"service-shaped cluster_seeds contains unsupported keys: {unexpected_keys}")

    legacy_cluster_seeds: dict[str, dict[str, str]] = {}

    def add_pair(left: str, right: str, constraint: str) -> None:
        existing = legacy_cluster_seeds.setdefault(left, {}).get(right)
        if existing is not None and existing != constraint:
            raise ValueError(
                f"cluster_seeds contains conflicting constraints for pair {(left, right)!r}: "
                f"{existing!r} and {constraint!r}"
            )
        legacy_cluster_seeds[left][right] = constraint

    for group in _require_groups_from_service_payload(cluster_seeds.get("require")):
        if not group:
            raise ValueError("cluster_seeds.require cannot contain an empty group")
        root = group[0]
        if len(group) == 1:
            add_pair(root, root, "require")
        else:
            for signature_id in group[1:]:
                add_pair(root, signature_id, "require")
    for left, right in _disallow_pairs_from_service_payload(cluster_seeds.get("disallow")):
        add_pair(left, right, "disallow")
    return legacy_cluster_seeds


def _specter_mapping(payload: Any) -> dict[str, np.ndarray]:
    # Reject keys such as 7 and "7" that collide as strings instead of keeping the last vector.
    from s2and.data import _normalize_specter_keys

    if isinstance(payload, dict):
        items = ((key, np.asarray(value, dtype=np.float32)) for key, value in payload.items())
        return _normalize_specter_keys(items)
    if isinstance(payload, tuple) and len(payload) == 2:
        matrix, keys = payload
        matrix_array = np.asarray(matrix, dtype=np.float32)
        return _normalize_specter_keys(
            (key, np.asarray(matrix_array[index], dtype=np.float32)) for index, key in enumerate(keys)
        )
    raise TypeError(f"Unsupported SPECTER payload type: {type(payload).__name__}")


def _write_specter_arrow(
    *,
    source_path: Path,
    output_path: Path,
    needed_paper_ids: set[str],
    overwrite: bool,
) -> dict[str, Any]:
    import pyarrow as pa

    if output_path.exists() and not overwrite:
        return {"path": str(output_path), "reused": True}

    with source_path.open("rb") as infile:
        specter_by_paper_id = _specter_mapping(pickle.load(infile))
    selected_items: list[tuple[str, np.ndarray]] = []
    empty_vector_count = 0
    for paper_id, vector in specter_by_paper_id.items():
        if str(paper_id) not in needed_paper_ids:
            continue
        if vector.size == 0:
            empty_vector_count += 1
            continue
        selected_items.append((paper_id, vector))
    if empty_vector_count:
        logger.warning(
            "Dropped %d SPECTER embeddings with zero-size vectors from %s",
            empty_vector_count,
            source_path,
        )
    selected_items.sort(key=lambda item: item[0])
    if not selected_items:
        raise ValueError(f"No SPECTER embeddings from {source_path} matched the dataset papers")

    dimension = int(selected_items[0][1].shape[0])
    for paper_id, vector in selected_items:
        if int(vector.shape[0]) != dimension:
            raise ValueError(
                f"SPECTER dimension mismatch in {source_path}: paper_id={paper_id!r} "
                f"expected={dimension} got={vector.shape[0]}"
            )

    matrix = np.vstack([vector for _paper_id, vector in selected_items]).astype(np.float32, copy=False)
    flat = pa.array(np.ravel(matrix), type=pa.float32())
    table = pa.table(
        {
            "paper_id": pa.array([paper_id for paper_id, _vector in selected_items], type=pa.string()),
            "embedding": pa.FixedSizeListArray.from_arrays(flat, dimension),
        }
    )
    from s2and.incremental_linking.feature_block import RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS, write_arrow_ipc_table

    write_arrow_ipc_table(
        table,
        output_path,
        max_record_batch_rows=RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS["specter"],
    )
    return {
        "path": str(output_path),
        "reused": False,
        "row_count": int(table.num_rows),
        "dimension": dimension,
        "source_path": str(source_path),
        "dropped_empty_embedding_count": empty_vector_count,
    }


def _converter_identity(**options: Any) -> dict[str, Any]:
    """Record the converter and the options that shaped its output."""

    return {
        "script": "scripts/intake/convert_to_arrow.py",
        "use_orcid_id": True,
        **options,
    }


def _source_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {path}")
    return path


def _optional_source_file(path: Path) -> Path | None:
    return path if path.is_file() else None


def benchmark_dataset_sources(source_root: Path, dataset: str) -> RuntimeDatasetSources:
    source_dir = source_root / dataset
    return RuntimeDatasetSources(
        dataset=dataset,
        source_dir=source_dir,
        signatures_path=_source_file(source_dir / f"{dataset}_signatures.json"),
        papers_path=_source_file(source_dir / f"{dataset}_papers.json"),
        clusters_path=_optional_source_file(source_dir / f"{dataset}_clusters.json"),
        specter_path=_optional_source_file(source_dir / f"{dataset}_specter.pickle"),
        specter2_path=_optional_source_file(source_dir / f"{dataset}_specter2.pkl"),
        train_pairs_path=_optional_source_file(source_dir / "train_pairs.csv"),
        val_pairs_path=_optional_source_file(source_dir / "val_pairs.csv"),
        test_pairs_path=_optional_source_file(source_dir / "test_pairs.csv"),
    )


def _validated_fixed_pair_labels(
    sources: RuntimeDatasetSources, signature_ids: set[str]
) -> dict[str, list[tuple[str, str, str]]]:
    """Validate a dataset's fixed-pair label CSVs before they are published.

    Pair-only benchmarks such as MEDLINE carry their labels as ``train_pairs.csv``,
    ``test_pairs.csv`` and an optional ``val_pairs.csv`` instead of clusters. Each file
    must satisfy the ``ANDData`` fixed-pair contract, reference only signatures in the
    dataset, and share no unordered pair with another split.

    Args:
        sources: Source files for the dataset being converted.
        signature_ids: Signature IDs present in the converted dataset.

    Returns:
        Rows with canonical column order keyed by manifest path key (``train_pairs``,
        ``val_pairs``, ``test_pairs``); empty when the dataset has no pair labels.
        Raw label spellings and repeated consistent pairs are preserved.

    Raises:
        ValueError: If only some required splits are present, or a file violates the
            fixed-pair contract.
    """

    import pandas as pd

    from s2and.data import _map_fixed_pair_labels

    candidates = {
        "train_pairs": sources.train_pairs_path,
        "val_pairs": sources.val_pairs_path,
        "test_pairs": sources.test_pairs_path,
    }
    present = {key: path for key, path in candidates.items() if path is not None}
    if not present:
        return {}
    if "train_pairs" not in present or "test_pairs" not in present:
        raise ValueError(
            f"Dataset {sources.dataset!r} fixed-pair labels require train_pairs.csv and test_pairs.csv; "
            f"found {sorted(present)}"
        )
    identities: dict[str, set[tuple[str, str]]] = {}
    rows_by_split: dict[str, list[tuple[str, str, str]]] = {}
    for key, path in present.items():
        csv_text = path.read_text(encoding="utf-8")
        raw = pd.read_csv(StringIO(csv_text), sep=",", dtype=str, keep_default_na=False)
        mapped_input = raw.copy()
        # Preserve ANDData's label inference (e.g. a numeric 1.0 column), while
        # retaining exact string IDs and the published label spelling.
        if "label" in raw:
            mapped_input["label"] = pd.read_csv(StringIO(csv_text), sep=",", usecols=lambda column: column == "label")[
                "label"
            ]
        frame = _map_fixed_pair_labels(mapped_input, key)
        labels: dict[tuple[str, str], int] = {}
        rows: list[tuple[str, str, str]] = []
        for (left, right, label), original_label in zip(
            frame.itertuples(index=False, name=None), raw["label"], strict=True
        ):
            if left == right:
                raise ValueError(f"{path} contains self-pair: {left!r}")
            pair = (left, right) if left < right else (right, left)
            if pair in labels and labels[pair] != int(label):
                raise ValueError(f"{path} contains conflicting labels for unordered pair: {pair!r}")
            labels[pair] = int(label)
            rows.append((left, right, original_label))
        unknown = sorted({signature_id for pair in labels for signature_id in pair} - signature_ids)
        if unknown:
            raise ValueError(f"{path} references signatures absent from dataset {sources.dataset!r}: {unknown[:5]}")
        identities[key] = set(labels)
        rows_by_split[key] = rows
    keys = sorted(identities)
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            overlap = identities[left] & identities[right]
            if overlap:
                raise ValueError(
                    f"Dataset {sources.dataset!r} fixed-pair splits {left!r} and {right!r} share "
                    f"{len(overlap)} unordered pairs, for example {sorted(overlap)[:3]}"
                )
    return rows_by_split


def _conversion_name_counts_index(
    root: Path, index_root: Path | None, *, skip: bool, context: str
) -> tuple[str | None, float]:
    """Check the shared index before preprocessing or writing dataset artifacts."""

    if skip:
        return None, 0.0
    start = time.perf_counter()
    path = require_name_counts_index_artifact(
        root / "name_counts_index" if index_root is None else index_root,
        context=context,
        producer_hint=(
            "download the released name_counts_index or rebuild it with "
            "scripts.intake.counts.generate_author_counts_from_athena"
        ),
    )
    return path, time.perf_counter() - start


def linker_replay_dataset_sources(raw_root: Path, embeddings_root: Path, dataset: str) -> RuntimeDatasetSources:
    raw_dir = raw_root / dataset
    embeddings_dir = embeddings_root / dataset
    return RuntimeDatasetSources(
        dataset=dataset,
        source_dir=raw_dir,
        signatures_path=_source_file(raw_dir / "signatures.json"),
        papers_path=_source_file(raw_dir / "papers.json"),
        specter2_path=_source_file(embeddings_dir / "specter2.pkl"),
    )


def discover_benchmark_datasets(source_root: Path) -> list[str]:
    discovered: list[str] = []
    for dataset in BENCHMARK_DATASETS:
        source_dir = source_root / dataset
        if source_dir.exists() and (source_dir / f"{dataset}_signatures.json").exists():
            discovered.append(dataset)
    if discovered:
        return discovered
    return [
        child.name for child in sorted(source_root.iterdir()) if child.is_dir() and any(child.glob("*_signatures.json"))
    ]


def discover_linker_replay_datasets(raw_root: Path, embeddings_root: Path) -> list[str]:
    return [
        child.name
        for child in sorted(raw_root.iterdir())
        if child.is_dir()
        and (child / "signatures.json").exists()
        and (child / "papers.json").exists()
        and (embeddings_root / child.name / "specter2.pkl").exists()
    ]


def convert_service_json_to_arrow(
    *,
    input_json: Path,
    output_root: Path,
    dataset_name: str,
    name_counts_index_root: Path | None = None,
    n_jobs: int,
    overwrite: bool,
    skip_name_counts_index: bool,
    copy_source_json: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Write one service-shaped inference request as an Arrow dataset."""

    from s2and.corrections.profile_exclusions import normalize_profile_exclusions, validate_profile_exclusions
    from s2and.data import ANDData
    from s2and.incremental_linking.feature_block import (
        write_arrow_ipc_table,
        write_profile_exclusions_arrow,
        write_raw_arrow_batch_lookup_indexes,
    )
    from scripts.common.arrow_conversion_helpers import write_raw_planner_arrow_from_anddata

    output_dir = output_root / dataset_name
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output directory already contains files for dataset {dataset_name!r}: {output_dir}. "
            "Use --overwrite to regenerate it."
        )
    _validate_existing_root_manifest(output_root / "manifest.json")
    name_counts_index_path, write_name_counts_index_seconds = _conversion_name_counts_index(
        output_root, name_counts_index_root, skip=skip_name_counts_index, context="service JSON conversion"
    )

    start = time.perf_counter()
    payload = _load_json(input_json)
    if not isinstance(payload, Mapping):
        raise TypeError("input JSON must contain an object")
    load_seconds = time.perf_counter() - start

    signatures = _mapping_by_id(payload.get("signatures"), id_key="signature_id", label="signatures")
    papers = _mapping_by_id(payload.get("papers"), id_key="paper_id", label="papers")
    altered = _altered_values(payload)
    specter_embeddings = payload.get("paper_embeddings")
    if specter_embeddings is None:
        specter_embeddings = payload.get("specter_embeddings")

    start = time.perf_counter()
    dataset = ANDData(
        signatures=signatures,
        papers=papers,
        name=dataset_name,
        mode="inference",
        clusters=None,
        specter_embeddings=specter_embeddings,
        cluster_seeds=_cluster_seeds_payload(payload),
        altered_cluster_signatures=altered,
        train_pairs=None,
        val_pairs=None,
        test_pairs=None,
        train_pairs_size=1000,
        val_pairs_size=1000,
        test_pairs_size=1000,
        n_jobs=n_jobs,
        name_counts_index=None,
        # Raw text, like production requests; private inference input is not email-redacted.
        preprocess=False,
        random_seed=42,
        name_tuples=None,
        use_orcid_id=True,
    )
    anddata_seconds = time.perf_counter() - start

    start = time.perf_counter()
    paths = write_raw_planner_arrow_from_anddata(
        dataset,
        output_dir,
        signature_ids=list(dataset.signatures),
        include_specter=specter_embeddings is not None,
        include_empty_cluster_seeds=True,
        overwrite=overwrite,
        raw_papers=papers,
    )
    write_arrow_seconds = time.perf_counter() - start

    import pyarrow as pa

    altered_arrow_path = output_dir / "altered_cluster_signatures.arrow"
    if overwrite or not altered_arrow_path.exists():
        table = pa.table({"signature_id": pa.array(altered, type=pa.string())})
        write_arrow_ipc_table(table, altered_arrow_path)
    paths["altered_cluster_signatures"] = str(altered_arrow_path)

    # Written only when the request carries the key, so older requests convert to the same files as before.
    exclusion_pairs = _profile_exclusion_pairs(payload, dataset.signatures.keys())
    if exclusion_pairs is not None:
        validate_profile_exclusions(normalize_profile_exclusions(exclusion_pairs), dataset.cluster_seeds_require)
        exclusions_arrow_path = output_dir / "profile_exclusions.arrow"
        if overwrite or not exclusions_arrow_path.exists():
            write_profile_exclusions_arrow(exclusions_arrow_path, exclusion_pairs)
        paths["profile_exclusions"] = str(exclusions_arrow_path)

    if copy_source_json:
        source_paths = {
            "signatures_json": output_dir / "signatures.json",
            "papers_json": output_dir / "papers.json",
            "cluster_seeds_json": output_dir / "cluster_seeds.json",
        }
        if overwrite or not source_paths["signatures_json"].exists():
            _write_json(source_paths["signatures_json"], signatures)
        if overwrite or not source_paths["papers_json"].exists():
            _write_json(source_paths["papers_json"], papers)
        if overwrite or not source_paths["cluster_seeds_json"].exists():
            _write_json(source_paths["cluster_seeds_json"], payload.get("cluster_seeds") or {})
        paths.update({key: str(path) for key, path in source_paths.items()})

    start = time.perf_counter()
    paths, _raw_planner_index_metrics = write_raw_arrow_batch_lookup_indexes(
        paths,
        output_dir,
        overwrite=overwrite,
    )
    write_raw_planner_indexes_seconds = time.perf_counter() - start

    if name_counts_index_path is not None:
        paths["name_counts_index"] = name_counts_index_path

    manifest = build_arrow_artifact_manifest(paths, output_dir)
    validation_metrics: dict[str, Any] = {}
    if validate:
        validation_metrics = validate_arrow_dataset_manifest(
            manifest,
            require_embeddings=specter_embeddings is not None,
            require_name_counts_index=not skip_name_counts_index,
            base_dir=output_dir,
        )
    write_arrow_artifact_manifest(manifest, output_dir)
    _upsert_root_manifest(output_root, dataset_name=dataset_name, dataset_dir=output_dir)
    return {
        **manifest,
        "signature_count": len(dataset.signatures),
        "paper_count": len(dataset.papers),
        "timings_seconds": {
            "load_json_seconds": load_seconds,
            "anddata_seconds": anddata_seconds,
            "write_arrow_seconds": write_arrow_seconds,
            "write_raw_planner_indexes_seconds": write_raw_planner_indexes_seconds,
            "write_name_counts_index_seconds": write_name_counts_index_seconds,
        },
        "validation": validation_metrics,
    }


_GENERATED_TABLE_STEMS = frozenset(
    {"signatures", "papers", "paper_authors", "cluster_seeds", "cluster_seed_disallows", "specter", "specter2"}
)


# A table's lookup index: "<stem>.<key>_batch_index.bin", e.g. "specter2.specter_batch_index.bin".
_GENERATED_INDEX_SUFFIX = re.compile(r"[a-z_]+_batch_index\.bin")
# Leftovers of an interrupted conversion: ".<dataset>.staging-*" and ".<dataset>.previous-*".
STAGING_LEFTOVER = re.compile(r"\..+\.(?:staging|previous)-")


def _is_generated_dataset_file(name: str, dataset_name: str) -> bool:
    """Whether a conversion writes exactly ``name`` (so an old copy must not survive an overwrite)."""
    if name in {"manifest.json", PROVENANCE_FILENAME, f"{dataset_name}_clusters.json"}:
        return True
    if name in {"train_pairs.csv", "val_pairs.csv", "test_pairs.csv"}:
        return True
    stem, _, rest = name.partition(".")
    return stem in _GENERATED_TABLE_STEMS and (rest == "arrow" or _GENERATED_INDEX_SUFFIX.fullmatch(rest) is not None)


def _copy_retained_files(old_dir: Path, staging: Path, dataset_name: str) -> None:
    """Copy files a regeneration does not produce (operator notes, extra tables) into staging.

    They are copied before redaction and scanning, so they pass the same checks, and copied
    rather than moved, so the old output stays whole until the final swap.
    """
    for entry in old_dir.iterdir():
        if STAGING_LEFTOVER.match(entry.name) or _is_generated_dataset_file(entry.name, dataset_name):
            continue
        target = staging / entry.name
        if target.exists():
            continue
        if entry.is_dir():
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)


def _swap_into_place(staging: Path, output_dir: Path) -> Path | None:
    """Replace ``output_dir`` with ``staging`` so that a failure never loses both.

    Returns the previous output, moved aside, for the caller to delete once the root manifest
    points at the new output (or to put back with ``_restore_previous_output``); None if there was none.
    """
    if not output_dir.exists():
        staging.replace(output_dir)
        return None
    backup = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=f".{output_dir.name}.previous-"))
    backup.rmdir()
    output_dir.replace(backup)
    try:
        staging.replace(output_dir)
    except BaseException:
        backup.replace(output_dir)
        raise
    return backup


def _restore_previous_output(backup: Path | None, output_dir: Path) -> None:
    """Put the previous output back after a failed publication; the new output is discarded."""
    discard = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=f".{output_dir.name}.staging-"))
    discard.rmdir()
    if output_dir.exists():
        output_dir.replace(discard)
    if backup is not None:
        backup.replace(output_dir)
    shutil.rmtree(discard, ignore_errors=True)


def _discard_previous_output(backup: Path | None) -> None:
    if backup is None:
        return
    try:
        shutil.rmtree(backup)
    except OSError:
        # The new output is published; a reader holding an old file keeps the folder alive. The
        # release writer refuses such leftovers, so report it instead of ignoring it.
        logger.warning("Could not remove the previous conversion output %s; delete it by hand", backup.name)


def convert_runtime_dataset_to_arrow(
    *,
    sources: RuntimeDatasetSources,
    output_dir: Path,
    root_manifest_dir: Path,
    name_counts_index_root: Path | None,
    n_jobs: int,
    overwrite: bool,
    skip_name_counts_index: bool,
    include_empty_cluster_seeds: bool = False,
    selected_embedding: str = "specter2",
    validate: bool = True,
    redact_emails: bool,
) -> dict[str, Any]:
    """Write one benchmark or linker-replay dataset with one selected embedding table.

    Text is written exactly as the sources hold it. ``redact_emails`` must be chosen explicitly:
    publication intake passes True, so the only change is email obfuscation (free-text addresses
    become a letterless marker, email fields are HMAC-keyed; see
    ``scripts/common/email_redaction.py``) and the release key must be configured. Private
    conversions for local prediction pass False and need no key.
    """
    from scripts.common.email_redaction import (
        redact_source_tree,
        require_email_hmac_key,
        scan_tree_for_plaintext_emails,
    )

    if redact_emails:
        require_email_hmac_key()

    from s2and.data import ANDData
    from s2and.incremental_linking.feature_block import (
        write_raw_arrow_batch_lookup_indexes,
    )
    from scripts.common.arrow_conversion_helpers import write_raw_planner_arrow_from_anddata

    dataset_name = sources.dataset
    if selected_embedding not in {"specter", "specter2"}:
        raise ValueError(f"unsupported selected embedding: {selected_embedding!r}")
    embedding_source = sources.specter_path if selected_embedding == "specter" else sources.specter2_path
    if embedding_source is None or not embedding_source.is_file():
        raise FileNotFoundError(
            f"Dataset {dataset_name!r} has no {selected_embedding} source; "
            "canonical benchmark and production conversion requires SPECTER2"
        )
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output directory already contains files for dataset {dataset_name!r}: {output_dir}. "
            "Use --overwrite to regenerate it."
        )
    _validate_existing_root_manifest(root_manifest_dir / "manifest.json")
    name_counts_index_path, write_name_counts_index_seconds = _conversion_name_counts_index(
        root_manifest_dir, name_counts_index_root, skip=skip_name_counts_index, context="runtime dataset conversion"
    )
    converter = _converter_identity(
        selected_embedding=selected_embedding,
        include_empty_cluster_seeds=include_empty_cluster_seeds,
        name_counts_index="skipped" if skip_name_counts_index else "bound",
    )
    provenance_sources = {
        "signatures": sources.signatures_path,
        "papers": sources.papers_path,
        "specter_embeddings": embedding_source,
        **({} if sources.clusters_path is None else {"clusters": sources.clusters_path}),
    }
    source_hashes = {role: _file_sha256(path) for role, path in provenance_sources.items()}
    signatures = _load_json(sources.signatures_path)
    pair_rows = _validated_fixed_pair_labels(sources, set(signatures))
    raw_papers = {str(paper_id): record for paper_id, record in _load_json(sources.papers_path).items()}

    start = time.perf_counter()
    # preprocess=False: the dataset object only resolves signatures, clusters and seeds; every
    # text field is written from the source records as is.
    dataset = ANDData(
        signatures=signatures,
        papers=raw_papers,
        name=dataset_name,
        mode="train" if sources.clusters_path is not None else "inference",
        specter_embeddings=None,
        clusters=str(sources.clusters_path) if sources.clusters_path is not None else None,
        train_pairs=None,
        val_pairs=None,
        test_pairs=None,
        train_pairs_size=100000,
        val_pairs_size=10000,
        test_pairs_size=10000,
        n_jobs=n_jobs,
        name_counts_index=None,
        preprocess=False,
        random_seed=42,
        name_tuples=None,
        use_orcid_id=True,
    )
    anddata_seconds = time.perf_counter() - start

    # Stage, redact, scan, index, then publish with one rename, so a failed redaction or scan
    # never leaves unredacted files at the final path (the order requests_to_datasets uses).
    # A private staging directory per run, so concurrent conversions never share or delete it.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=f".{output_dir.name}.staging-"))
    try:
        start = time.perf_counter()
        paths = write_raw_planner_arrow_from_anddata(
            dataset,
            staging,
            signature_ids=list(dataset.signatures),
            include_specter=False,
            include_empty_cluster_seeds=include_empty_cluster_seeds,
            overwrite=True,
            raw_papers=raw_papers,
        )
        write_common_seconds = time.perf_counter() - start

        if sources.clusters_path is not None:
            output_clusters_path = staging / f"{dataset_name}_clusters.json"
            shutil.copy2(sources.clusters_path, output_clusters_path)
            paths["clusters"] = str(output_clusters_path)

        for pair_key, rows in pair_rows.items():
            output_pair_path = staging / f"{pair_key}.csv"
            with output_pair_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(["signature_id_1", "signature_id_2", "label"])
                writer.writerows(rows)
            paths[pair_key] = str(output_pair_path)

        needed_paper_ids = {str(signature.paper_id) for signature in dataset.signatures.values()}
        embedding_path = staging / f"{selected_embedding}.arrow"
        _write_specter_arrow(
            source_path=embedding_source,
            output_path=embedding_path,
            needed_paper_ids=needed_paper_ids,
            overwrite=True,
        )
        paths["specter"] = str(embedding_path)

        if output_dir.exists():
            # Retained files join staging before redaction and scanning.
            _copy_retained_files(output_dir, staging, dataset_name)

        email_counts: dict[str, int] = {}
        if redact_emails:
            # The strict scan of the finished output, below, checks the redaction.
            email_counts = redact_source_tree(staging, scrub_free_text=True)

        start = time.perf_counter()
        paths, _raw_planner_index_metrics = write_raw_arrow_batch_lookup_indexes(paths, staging, overwrite=True)
        write_raw_planner_indexes_seconds = time.perf_counter() - start
        if name_counts_index_path is not None:
            # Staging and the final directory share a parent, so the relative index path is the same.
            paths["name_counts_index"] = name_counts_index_path

        manifest = build_arrow_artifact_manifest(paths, staging)
        validation_metrics: dict[str, Any] = {}
        if validate:
            validation_metrics = validate_arrow_dataset_manifest(
                manifest,
                require_embeddings=True,
                require_name_counts_index=not skip_name_counts_index,
                base_dir=staging,
            )
        changed_sources = [
            role for role, path in provenance_sources.items() if _file_sha256(path) != source_hashes[role]
        ]
        if changed_sources:
            raise ValueError(f"Source files changed during conversion: {changed_sources}; rerun from stable inputs")
        write_arrow_artifact_manifest(manifest, staging)
        provenance_path = write_conversion_provenance(staging, sources=provenance_sources, converter=converter)
        recorded_sources = _load_json(provenance_path)["sources"]
        if any(recorded_sources[role]["sha256"] != digest for role, digest in source_hashes.items()):
            raise ValueError("Source files changed while writing conversion provenance; rerun from stable inputs")
        if redact_emails:
            # Everything that will be published (tables, provenance with its source paths, retained
            # files) is scanned strictly as it will appear at the final path.
            findings = scan_tree_for_plaintext_emails(staging, max_findings=5, strict=True)
            if findings:
                sample = ", ".join(f"{item['path']} ({item['location']})" for item in findings)
                raise ValueError(f"Publication scan failed for {dataset_name!r}: {sample}")
        with _root_manifest_lock(root_manifest_dir):
            # Recheck under the lock, so two conversions cannot both publish without --overwrite.
            if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
                raise FileExistsError(f"output directory was filled by another conversion: {output_dir}")
            backup = _swap_into_place(staging, output_dir)
            try:
                _write_root_manifest_entry(root_manifest_dir, dataset_name=dataset_name, dataset_dir=output_dir)
            except BaseException:
                _restore_previous_output(backup, output_dir)
                raise
        _discard_previous_output(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {
        **manifest,
        "signature_count": len(dataset.signatures),
        "paper_count": len(raw_papers),
        "email_redaction": email_counts,
        "timings_seconds": {
            "anddata_seconds": anddata_seconds,
            "write_common_seconds": write_common_seconds,
            "write_raw_planner_indexes_seconds": write_raw_planner_indexes_seconds,
            "write_name_counts_index_seconds": write_name_counts_index_seconds,
        },
        "validation": validation_metrics,
    }


def _read_arrow_table(path: str | Path) -> Any:
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as source:
        return pa.ipc.open_file(source).read_all()


def _table_values(table: Any, column: str) -> list[Any]:
    if column not in table.column_names:
        raise ValueError(f"Arrow table is missing required column {column!r}")
    return table[column].to_pylist()


def _required_string_values(
    table: Any,
    column: str,
    *,
    label: str,
    allow_empty: bool = False,
) -> list[str]:
    values = _table_values(table, column)
    out: list[str] = []
    for row_index, value in enumerate(values):
        if value is None:
            raise ValueError(f"{label} contains null value at row {row_index}")
        text = str(value)
        if not allow_empty and not text:
            raise ValueError(f"{label} contains empty value at row {row_index}")
        out.append(text)
    return out


def _duplicate_values(values: Sequence[Any]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        key = str(value)
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return sorted(duplicates)


def _ensure_unique(values: Sequence[Any], *, label: str) -> None:
    duplicates = _duplicate_values(values)
    if duplicates:
        raise ValueError(f"{label} contains duplicate ids: {duplicates[:10]}")


def _ensure_subset(values: Sequence[Any], allowed: set[str], *, label: str) -> None:
    missing = sorted({str(value) for value in values if str(value) not in allowed})
    if missing:
        raise ValueError(f"{label} contains ids missing from parent table: {missing[:10]}")


def validate_arrow_dataset_manifest(
    manifest: Mapping[str, Any],
    *,
    require_embeddings: bool,
    require_name_counts_index: bool,
    base_dir: Path | None = None,
    require_complete_embeddings: bool = False,
    verify_name_counts_index: bool = False,
) -> dict[str, Any]:
    """Validate the generated Arrow tables and return compact audit metrics.

    ``verify_name_counts_index`` also checks the index's file digests and records; conversions skip it.
    """

    if not isinstance(manifest.get("paths"), Mapping):
        raise ValueError("manifest is missing paths")
    paths = {str(key): str(_resolve_manifest_path(value, base_dir)) for key, value in manifest["paths"].items()}
    required_paths = ["signatures", "papers", "paper_authors"]
    if require_embeddings:
        required_paths.append("specter")
    if require_name_counts_index:
        required_paths.append("name_counts_index")
    missing_paths = [key for key in required_paths if key not in paths or not Path(paths[key]).exists()]
    if missing_paths:
        raise FileNotFoundError(f"manifest is missing required path keys/files: {missing_paths}")

    signatures = _read_arrow_table(paths["signatures"])
    papers = _read_arrow_table(paths["papers"])
    paper_authors = _read_arrow_table(paths["paper_authors"])
    validate_arrow_schema(signatures.schema, table_name="signatures")
    validate_arrow_schema(papers.schema, table_name="papers")
    validate_arrow_schema(paper_authors.schema, table_name="paper_authors")
    signature_ids = _required_string_values(signatures, "signature_id", label="signatures.signature_id")
    signature_paper_ids = _required_string_values(signatures, "paper_id", label="signatures.paper_id")
    signature_author_positions = _table_values(signatures, "author_position")
    if any(position is None for position in signature_author_positions):
        raise ValueError("signatures.author_position contains null value")
    paper_ids = _required_string_values(papers, "paper_id", label="papers.paper_id")
    paper_author_paper_ids = _required_string_values(paper_authors, "paper_id", label="paper_authors.paper_id")
    _required_string_values(
        paper_authors,
        "author_name",
        label="paper_authors.author_name",
        allow_empty=True,
    )
    paper_author_positions = _table_values(paper_authors, "position")
    _ensure_unique(signature_ids, label="signatures.signature_id")
    _ensure_unique(paper_ids, label="papers.paper_id")
    paper_id_set = set(paper_ids)
    signature_id_set = set(signature_ids)
    _ensure_subset(signature_paper_ids, paper_id_set, label="signatures.paper_id")
    _ensure_subset(paper_author_paper_ids, paper_id_set, label="paper_authors.paper_id")
    _ensure_unique(
        [
            f"{paper_id}\x00{position}"
            for paper_id, position in zip(paper_author_paper_ids, paper_author_positions, strict=True)
        ],
        label="paper_authors.(paper_id,position)",
    )

    metrics: dict[str, Any] = {
        "signature_count": int(signatures.num_rows),
        "paper_count": int(papers.num_rows),
        "paper_author_count": int(paper_authors.num_rows),
        "required_paths_present": True,
    }
    if require_embeddings:
        specter = _read_arrow_table(paths["specter"])
        validate_arrow_schema(specter.schema, table_name="specter")
        specter_paper_ids = _required_string_values(specter, "paper_id", label="specter.paper_id")
        _ensure_unique(specter_paper_ids, label="specter.paper_id")
        missing_embeddings = sorted(set(signature_paper_ids) - set(specter_paper_ids))
        metrics["specter_count"] = int(specter.num_rows)
        metrics["missing_specter_paper_count"] = int(len(missing_embeddings))
        metrics["missing_specter_paper_examples"] = missing_embeddings[:10]
        if require_complete_embeddings and missing_embeddings:
            raise ValueError(
                "require_complete_embeddings=True but specter Arrow is missing embeddings for referenced "
                f"paper ids: {missing_embeddings[:10]}"
            )

    cluster_seed_path = paths.get("cluster_seeds")
    if cluster_seed_path is not None and Path(cluster_seed_path).exists():
        cluster_seeds = _read_arrow_table(cluster_seed_path)
        validate_arrow_schema(cluster_seeds.schema, table_name="cluster_seeds")
        seed_signature_ids = [str(value) for value in _table_values(cluster_seeds, "signature_id")]
        seed_cluster_ids = [str(value) for value in _table_values(cluster_seeds, "cluster_id")]
        _ensure_unique(seed_signature_ids, label="cluster_seeds.signature_id")
        _ensure_subset(seed_signature_ids, signature_id_set, label="cluster_seeds.signature_id")
        empty_cluster_ids = [cluster_id for cluster_id in seed_cluster_ids if not cluster_id]
        if empty_cluster_ids:
            raise ValueError("cluster_seeds.cluster_id contains empty values")
        metrics["cluster_seed_count"] = int(cluster_seeds.num_rows)
    else:
        seed_signature_ids = []

    disallow_path = paths.get("cluster_seed_disallows")
    if disallow_path is not None and Path(disallow_path).exists():
        disallows = _read_arrow_table(disallow_path)
        validate_arrow_schema(disallows.schema, table_name="cluster_seed_disallows")
        left_ids = [str(value) for value in _table_values(disallows, "signature_id_1")]
        right_ids = [str(value) for value in _table_values(disallows, "signature_id_2")]
        _ensure_subset(left_ids, signature_id_set, label="cluster_seed_disallows.signature_id_1")
        _ensure_subset(right_ids, signature_id_set, label="cluster_seed_disallows.signature_id_2")
        normalized_pairs: set[tuple[str, str]] = set()
        for left, right in zip(left_ids, right_ids, strict=True):
            if left == right:
                raise ValueError(f"cluster_seed_disallows contains self-pair: {left!r}")
            pair = (left, right) if left < right else (right, left)
            if pair in normalized_pairs:
                raise ValueError(f"cluster_seed_disallows contains duplicate undirected pair: {pair!r}")
            normalized_pairs.add(pair)
        metrics["cluster_seed_disallow_count"] = int(disallows.num_rows)

    altered_path = paths.get("altered_cluster_signatures")
    if altered_path is not None and Path(altered_path).exists():
        altered = _read_arrow_table(altered_path)
        validate_arrow_schema(altered.schema, table_name="altered_cluster_signatures")
        altered_signature_ids = [str(value) for value in _table_values(altered, "signature_id")]
        _ensure_unique(altered_signature_ids, label="altered_cluster_signatures.signature_id")
        _ensure_subset(altered_signature_ids, signature_id_set, label="altered_cluster_signatures.signature_id")
        if altered_signature_ids:
            _ensure_subset(
                altered_signature_ids,
                set(seed_signature_ids),
                label="altered_cluster_signatures.signature_id",
            )
        metrics["altered_cluster_signature_count"] = int(altered.num_rows)

    exclusions_path = paths.get("profile_exclusions")
    if exclusions_path is not None and Path(exclusions_path).exists():
        from s2and.incremental_linking.feature_block import read_profile_exclusions_arrow

        exclusion_rows = read_profile_exclusions_arrow(Path(exclusions_path))
        _ensure_subset(
            [signature_id for row in exclusion_rows for signature_id in row],
            signature_id_set,
            label="profile_exclusions signature ids",
        )
        metrics["profile_exclusion_count"] = len(exclusion_rows)

    if require_name_counts_index:
        require_name_counts_index_artifact(
            paths["name_counts_index"],
            context="convert_to_arrow dataset validation",
            verify=verify_name_counts_index,
            producer_hint=(
                "download the released name_counts_index or rebuild it with "
                "scripts.intake.counts.generate_author_counts_from_athena"
            ),
        )
        metrics["name_counts_index_present"] = True

    from s2and.incremental_linking.feature_block import (
        RAW_PLANNER_ARROW_KEY_COLUMNS,
        raw_planner_arrow_physical_layout,
        validate_arrow_batch_lookup_index,
    )

    physical_layout = raw_planner_arrow_physical_layout(paths)
    for table_name, raw_layout in physical_layout["tables"].items():
        table_key = str(table_name)
        index_key = str(raw_layout["batch_index_path_key"])
        if not bool(raw_layout["batch_index_present"]):
            raise FileNotFoundError(f"manifest is missing required raw-planner batch index: {index_key}")
        key_column = RAW_PLANNER_ARROW_KEY_COLUMNS[table_key]
        validate_arrow_batch_lookup_index(
            paths[table_key],
            paths[index_key],
            key_column=key_column,
            expected_row_count=int(raw_layout["row_count"]),
        )
    return metrics


def validate_arrow_dataset_dir(
    dataset_dir: Path,
    *,
    require_embeddings: bool,
    require_name_counts_index: bool,
    require_complete_embeddings: bool = False,
    verify_name_counts_index: bool = False,
) -> dict[str, Any]:
    with ArrowDataset.open(
        dataset_dir,
        require_specter=require_embeddings,
        require_name_counts_index=require_name_counts_index,
    ):
        pass
    manifest = _load_json(dataset_dir / "manifest.json")
    if not isinstance(manifest, Mapping):
        raise TypeError(f"dataset manifest must contain an object: {dataset_dir / 'manifest.json'}")
    return validate_arrow_dataset_manifest(
        manifest,
        require_embeddings=require_embeddings,
        require_name_counts_index=require_name_counts_index,
        require_complete_embeddings=require_complete_embeddings,
        base_dir=dataset_dir,
        verify_name_counts_index=verify_name_counts_index,
    )


def _print_report(report: Mapping[str, Any]) -> None:
    print(
        json.dumps(
            {
                "dataset": report["dataset"],
                "signature_count": report["signature_count"],
                "paper_count": report["paper_count"],
                "paths": report["paths"],
                "timings_seconds": report.get("timings_seconds", {}),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _run_service_json(args: argparse.Namespace) -> None:
    dataset_name = str(args.dataset_name or args.input_json.stem)
    report = convert_service_json_to_arrow(
        input_json=args.input_json,
        output_root=args.output_root,
        dataset_name=dataset_name,
        name_counts_index_root=args.name_counts_index_root,
        n_jobs=int(args.n_jobs),
        overwrite=bool(args.overwrite),
        skip_name_counts_index=bool(args.skip_name_counts_index),
        copy_source_json=bool(args.copy_source_json),
        validate=not bool(args.skip_validation),
    )
    _print_report({**report, "dataset": dataset_name})


def _selected_runtime_dataset_names(
    *,
    datasets: Sequence[str] | None,
    run_full: bool,
    discover: Callable[[], Sequence[str]],
    command: str,
) -> list[str]:
    if datasets is not None:
        return [str(dataset) for dataset in datasets]
    if run_full:
        return [str(dataset) for dataset in discover()]
    raise ValueError(f"{command} requires --datasets DATASET... for a bounded run or --run-full for full discovery")


def _run_benchmark(args: argparse.Namespace) -> None:
    from scripts.common.email_redaction import configure_email_hmac_key

    configure_email_hmac_key(getattr(args, "email_hmac_key_file", None))
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_names = _selected_runtime_dataset_names(
        datasets=getattr(args, "datasets", None),
        run_full=bool(getattr(args, "run_full", False)),
        discover=lambda: discover_benchmark_datasets(args.source_root),
        command="benchmark",
    )
    if not dataset_names:
        raise ValueError(f"No benchmark datasets found under {args.source_root}")
    for dataset_name in dataset_names:
        start = time.perf_counter()
        report = convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=benchmark_dataset_sources(args.source_root, dataset_name),
            output_dir=output_root / dataset_name,
            root_manifest_dir=output_root,
            name_counts_index_root=args.name_counts_index_root,
            n_jobs=int(args.n_jobs),
            overwrite=bool(args.overwrite),
            skip_name_counts_index=bool(args.skip_name_counts_index),
            selected_embedding="specter2",
            validate=not bool(args.skip_validation),
        )
        report["total_seconds"] = time.perf_counter() - start
        print(json.dumps({"dataset": dataset_name, "total_seconds": report["total_seconds"]}, sort_keys=True))
    print(json.dumps({"datasets": list(dataset_names)}, indent=2, sort_keys=True))


def _run_linker_replay(args: argparse.Namespace) -> None:
    from scripts.common.email_redaction import configure_email_hmac_key

    configure_email_hmac_key(getattr(args, "email_hmac_key_file", None))
    output_root = args.output_root
    datasets_root = output_root / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)
    dataset_names = _selected_runtime_dataset_names(
        datasets=getattr(args, "datasets", None),
        run_full=bool(getattr(args, "run_full", False)),
        discover=lambda: discover_linker_replay_datasets(args.raw_root, args.embeddings_root),
        command="linker-replay",
    )
    if not dataset_names:
        raise ValueError(f"No linker replay datasets found under {args.raw_root}")
    for dataset_name in dataset_names:
        start = time.perf_counter()
        report = convert_runtime_dataset_to_arrow(
            redact_emails=True,
            sources=linker_replay_dataset_sources(args.raw_root, args.embeddings_root, dataset_name),
            output_dir=datasets_root / dataset_name,
            root_manifest_dir=output_root,
            name_counts_index_root=args.name_counts_index_root,
            n_jobs=int(args.n_jobs),
            overwrite=bool(args.overwrite),
            skip_name_counts_index=bool(args.skip_name_counts_index),
            selected_embedding="specter2",
            validate=not bool(args.skip_validation),
        )
        report["total_seconds"] = time.perf_counter() - start
        print(json.dumps({"dataset": dataset_name, "total_seconds": report["total_seconds"]}, sort_keys=True))
    print(json.dumps({"datasets": list(dataset_names)}, indent=2, sort_keys=True))


def _run_validate(args: argparse.Namespace) -> None:
    metrics = validate_arrow_dataset_dir(
        args.dataset_dir,
        require_embeddings=bool(args.require_embeddings),
        require_name_counts_index=bool(args.require_name_counts_index),
        require_complete_embeddings=bool(args.require_complete_embeddings),
        verify_name_counts_index=bool(args.require_name_counts_index),
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


def _add_common_runtime_args(parser: argparse.ArgumentParser, *, default_n_jobs: int) -> None:
    parser.add_argument(
        "--name-counts-index-root",
        type=Path,
        default=None,
        help="Manifest-backed name-count index directory (default: name_counts_index/ under the output root).",
    )
    parser.add_argument("--n-jobs", type=int, default=default_n_jobs)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-name-counts-index", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--email-hmac-key-file",
        type=Path,
        default=None,
        help="File holding the release email HMAC key (default: the S2AND_EMAIL_HMAC_KEY environment variable). "
        "Publication conversions (benchmark, linker-replay) refuse to run without a key.",
    )


def _add_runtime_dataset_selection_args(parser: argparse.ArgumentParser) -> None:
    dataset_selection = parser.add_mutually_exclusive_group(required=True)
    dataset_selection.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Convert only the named datasets.",
    )
    dataset_selection.add_argument(
        "--run-full",
        action="store_true",
        help="Discover and convert every eligible dataset under the configured roots.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    service = subparsers.add_parser("service-json", help="Convert one service-shaped inference JSON payload.")
    service.add_argument("--input-json", type=Path, required=True)
    service.add_argument("--output-root", type=Path, required=True)
    service.add_argument("--dataset-name", default=None)
    service.add_argument("--copy-source-json", action="store_true")
    _add_common_runtime_args(service, default_n_jobs=4)
    service.set_defaults(func=_run_service_json)

    benchmark = subparsers.add_parser("benchmark", help="Convert benchmark dataset JSON/pickle files.")
    benchmark.add_argument("--source-root", type=Path, required=True)
    benchmark.add_argument("--output-root", type=Path, required=True)
    _add_runtime_dataset_selection_args(benchmark)
    _add_common_runtime_args(benchmark, default_n_jobs=20)
    benchmark.set_defaults(func=_run_benchmark)

    linker_replay = subparsers.add_parser("linker-replay", help="Convert linker replay raw JSON plus SPECTER2 files.")
    linker_replay.add_argument("--raw-root", type=Path, required=True)
    linker_replay.add_argument("--embeddings-root", type=Path, required=True)
    linker_replay.add_argument("--output-root", type=Path, required=True)
    _add_runtime_dataset_selection_args(linker_replay)
    _add_common_runtime_args(linker_replay, default_n_jobs=20)
    linker_replay.set_defaults(func=_run_linker_replay)

    validate = subparsers.add_parser("validate", help="Validate one generated Arrow dataset manifest.")
    validate.add_argument("--dataset-dir", type=Path, required=True)
    validate.add_argument("--require-embeddings", action="store_true")
    validate.add_argument("--require-name-counts-index", action="store_true")
    validate.add_argument(
        "--require-complete-embeddings",
        action="store_true",
        help="Fail if any referenced paper is missing from the embedding table.",
    )
    validate.set_defaults(func=_run_validate)

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
