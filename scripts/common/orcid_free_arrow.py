"""Prepare Arrow datasets for ORCID-blind clustering."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc

from s2and._atomic_io import rename_with_retry
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset, arrow_block_name


def read_blocks(arrow_dataset: ArrowDataset) -> dict[str, list[str]]:
    """Keep the whole request, including subblocks without any eligible evidence."""
    with arrow_dataset.use() as lease, lease.open_file("signatures") as infile:
        with pa.PythonFile(infile, mode="r") as source:
            data = ipc.open_file(source).read_all().select(["signature_id", "author_block"]).to_pydict()
    blocks: dict[str, list[str]] = defaultdict(list)
    for sid, block in zip(data["signature_id"], data["author_block"], strict=True):
        blocks[arrow_block_name(block)].append(str(sid))
    return dict(blocks)


def write_orcid_free_dataset(source_dir: Path, target_dir: Path, *, name_counts_index: Path | None = None) -> Path:
    """Write a dataset copy whose signatures carry no ORCID; link every other table.

    Production code reads ORCIDs in several native ingest paths. Removing them from the data hides them
    from every path at once. Each runtime uses its own trained index. The copy records both digests,
    and a retry reuses it only for the same source. It is built beside the target and renamed into
    place, so a stopped build never looks complete.
    """
    from s2and.arrow_inputs import build_arrow_artifact_manifest, write_arrow_artifact_manifest
    from s2and.incremental_linking.feature_block import write_arrow_batch_lookup_index

    # The manifest does not hash the name-count index it points to, so bind that too.
    source_manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    index_dir = source_manifest.get("paths", {}).get("name_counts_index")
    index_dir = name_counts_index or index_dir
    index_manifest = (source_dir / index_dir / "manifest.json").resolve() if index_dir else None
    index_digest = sha256_file(index_manifest) if index_manifest is not None and index_manifest.is_file() else "none"
    source_digest = f"{sha256_file(source_dir / 'manifest.json')}:{index_digest}:orcid_free_v2"
    marker_name = "source_manifest.sha256"
    if target_dir.exists():
        marker = target_dir / marker_name
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == source_digest:
            return target_dir
        raise ValueError(
            f"ORCID-free dataset copy was made from another source or is incomplete: {target_dir}; "
            "remove it or use a new output directory"
        )
    final_dir = target_dir
    target_dir = final_dir.with_name(final_dir.name + ".partial")
    if target_dir.exists():
        # Only this function writes the staging directory; a leftover is an interrupted build.
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True)
    manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    paths: dict[str, Path] = {key: (source_dir / value).resolve() for key, value in manifest["paths"].items()}
    if name_counts_index is not None:
        paths["name_counts_index"] = name_counts_index.resolve()
    for key, path in list(paths.items()):
        if key in {"signatures", "signatures_batch_index", "name_counts_index"}:
            continue
        # Manifests accept only files inside their directory; a hard link avoids copying large tables.
        link = target_dir / path.name
        if not link.exists():
            try:
                os.link(path, link)
            except OSError:
                shutil.copy2(path, link)
        paths[key] = link
    signatures_path = target_dir / "signatures.arrow"
    rows = 0
    with pa.memory_map(str(paths["signatures"]), "r") as source:
        reader = ipc.open_file(source)
        schema = reader.schema
        scrub_indices = [
            idx for col in ("author_orcid", "source_author_ids") if (idx := schema.get_field_index(col)) >= 0
        ]
        with signatures_path.open("wb") as sink, ipc.new_file(sink, schema) as writer:
            # Keep the batch layout so only the stripped identifier columns differ.
            for batch_index in range(reader.num_record_batches):
                batch = reader.get_batch(batch_index)
                columns = list(batch.columns)
                for col_index in scrub_indices:
                    columns[col_index] = pa.nulls(batch.num_rows, type=schema.field(col_index).type)
                writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
                rows += batch.num_rows
    index_path = target_dir / "signatures.signatures_batch_index.bin"
    write_arrow_batch_lookup_index(signatures_path, index_path, key_column="signature_id", table_name="signatures")
    paths["signatures"] = signatures_path
    paths["signatures_batch_index"] = index_path
    write_arrow_artifact_manifest(build_arrow_artifact_manifest(paths, target_dir), target_dir)
    with pa.OSFile(str(signatures_path), "r") as written:
        table = ipc.open_file(written).read_all()
        keeps_rows_without_orcids = table.num_rows == rows and all(
            col not in table.column_names or table[col].null_count == rows
            for col in ("author_orcid", "source_author_ids")
        )
    del table
    if not keeps_rows_without_orcids:
        raise ValueError(f"ORCID-free dataset copy kept ORCID values or lost rows: {target_dir}")
    (target_dir / marker_name).write_text(source_digest + "\n", encoding="utf-8", newline="\n")
    rename_with_retry(target_dir, final_dir)
    return final_dir
