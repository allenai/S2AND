"""Build the 1.4 training inventory from private, corpus-keyed ORCID labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from s2and._atomic_io import rename_with_retry
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from scripts.common.arrow_roots import generic_dataset_manifests, read_json_object
from scripts.common.block_roles import normalize_block_key
from scripts.intake.check_v14_training_overlap import canonical_id, checked_orcid, paper_position
from scripts.intake.prepare_identity_labels import canonical_gold_block_filter

V14_LINKER_GIANTS = ("a khan", "h wang", "j smith", "s feldman", "s gupta", "s lee", "s park")
_SCHEMA = pa.schema(
    [("signature_id", pa.string()), ("orcid", pa.string()), ("paper_id", pa.string()), ("position", pa.int64())]
)


def _source_batches(path: Path, *, gold_giants: bool) -> Iterator[pa.RecordBatch]:
    source = ds.dataset(path, format="parquet")
    names = source.schema.names
    paper_column = "corpus_paper_id" if "corpus_paper_id" in names else "paper_id" if "paper_id" in names else None
    position_column = "position" if "position" in names else "author_position" if "author_position" in names else None
    signature_column = None if gold_giants or "signature_id" not in names else "signature_id"
    orcid_column = "orcid" if "orcid" in names else "author_orcid"
    if orcid_column not in names or (paper_column is None) != (position_column is None):
        raise ValueError(f"Expected ORCID evidence and complete corpus paper positions in {path}")
    if signature_column is None and paper_column is None:
        raise ValueError(f"Expected signature_id or corpus paper positions in {path}")
    predicate = canonical_gold_block_filter("cluster_block_key", V14_LINKER_GIANTS) if gold_giants else None
    columns = [field for field in (signature_column, orcid_column, paper_column, position_column) if field is not None]
    if gold_giants:
        columns.append("cluster_block_key")
    for batch in source.scanner(columns=columns, filter=predicate).to_batches():
        rows = []
        for row in batch.to_pylist():
            if gold_giants and normalize_block_key(row["cluster_block_key"]) not in V14_LINKER_GIANTS:
                continue
            orcid = checked_orcid(row[orcid_column], path)
            if gold_giants and orcid is None:
                continue
            pid, pos = (None, None)
            if paper_column is not None and position_column is not None:
                pid, pos = paper_position(row[paper_column], row[position_column], path)
            sid = canonical_id(row[signature_column], "signature_id", path) if signature_column else f"{pid}-{pos}"
            rows.append({"signature_id": sid, "orcid": orcid, "paper_id": pid, "position": pos})
        if rows:
            yield pa.RecordBatch.from_pylist(rows, schema=_SCHEMA)


def _historical_table_plan(
    root: Path, classic: Mapping[str, Any], tables: Mapping[str, str]
) -> dict[str, set[str] | None]:
    """Select the ranker training table and the gate's calibration queries."""
    plan: dict[str, set[str] | None] = {"train_path": None}
    if "classic_gate_source_path" in tables:
        plan["classic_gate_source_path"] = None
    if "stratified_eval_test_split" not in classic:
        return plan
    split = classic["stratified_eval_test_split"]
    gate = classic["promoted_stratified_gate"]
    default_splits = [split.get(f"calibration_{kind}_split", f"calibration_{kind}") for kind in ("fit", "check")]
    calibration_splits = set(gate.get("calibration_splits", default_splits))
    if gate.get("test_split", split.get("test_split", "test")) in calibration_splits:
        raise ValueError("Historical linker calibration includes the test split")
    with (root / split["assignments_path"]).open(encoding="utf-8", newline="") as source:
        queries: dict[str, set[str]] = defaultdict(set)
        for row in csv.DictReader(source):
            if row["split"] in calibration_splits:
                queries[row["source_key"]].add(row["query_group_id"])
    if not queries:
        raise ValueError("Historical linker calibration splits contain no assigned queries")
    paths = {key.removesuffix("_path"): classic[key] for key in tables if key.endswith("_eval_path") and key in classic}
    for dataset, path in (classic.get("extra_eval_paths") or {}).items():
        slug = re.sub(r"[^0-9a-z]+", "_", dataset.lower()).strip("_")
        paths[f"{slug}_eval"] = path
    table_keys = {(root / path).resolve(): key for key, path in tables.items()}
    for source, path in paths.items():
        if source in queries:
            key = table_keys[(root / path).resolve()]
            if key not in plan:
                plan[key] = set()
            if (selected := plan[key]) is not None:
                selected.update(queries[source])
    return plan


def _historical_query_origins(
    root: Path, bundle: Mapping[str, Any], manifests: Mapping[str, Path]
) -> dict[str, dict[str, str]]:
    """Read the origin IDs of synthetic initial-only training queries."""
    path = root / "incremental_patent_tasks/initial_query_source_map.jsonl"
    expected = bundle.get("initial_query_sources_sha256")
    origins: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    if expected is not None and (not path.is_file() or sha256_file(path) != expected):
        raise ValueError(f"Historical initial-query source-map SHA-256 mismatch: {path}")
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                clone, signature = row["initial_query_signature_id"], row["source_query_signature_id"]
                entries = origins[row["dataset"]]
                if (
                    not isinstance(clone, str)
                    or not clone.startswith("visibleq:")
                    or clone in entries
                    or not isinstance(signature, str)
                    or not signature
                    or signature.startswith("visibleq:")
                ):
                    raise ValueError(f"Invalid historical query origin: {path}: {clone!r}")
                entries[clone] = row
    verified: dict[str, dict[str, str]] = {}
    for name, manifest in manifests.items():
        entries = origins.get(name, {})
        needed = set(entries) | {row["source_query_signature_id"] for row in entries.values()}
        papers: dict[str, str] = {}
        signatures = manifest.parent / read_json_object(manifest)["paths"]["signatures"]
        with pa.memory_map(str(signatures), "r") as source:
            reader = pa.ipc.open_file(source)
            for index in range(reader.num_record_batches):
                batch = reader.get_batch(index).select(["signature_id", "paper_id"])
                for sid, paper in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                    if sid.startswith("visibleq:") and sid not in entries:
                        raise ValueError(f"Derived query has no source-map origin: {name}/{sid}")
                    if sid in needed:
                        if sid in papers or not isinstance(paper, str) or not paper:
                            raise ValueError(f"Source-map signature requires one nonempty paper ID: {name}/{sid}")
                        papers[sid] = paper
        if missing := needed - papers.keys():
            raise ValueError(f"Source-map records are absent from dataset {name!r}: {sorted(missing)[:5]}")
        verified[name] = {}
        for clone, row in entries.items():
            signature = row["source_query_signature_id"]
            paper, clone_paper = papers[signature], papers[clone]
            if row.get("source_paper_id", paper) != paper or row.get("initial_paper_id", clone_paper) != clone_paper:
                raise ValueError(f"Source-map paper differs from the Arrow signature: {name}/{clone}")
            payload = json.dumps(["initial-source-v1", signature, paper], ensure_ascii=False, separators=(",", ":"))
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if clone != f"visibleq:{digest}" or clone_paper != f"visiblep:{digest}":
                raise ValueError(f"Derived query IDs differ from the source-map origin: {name}/{clone}")
            verified[name][clone] = signature
    return verified


def _training_linker_mentions(root: Path) -> Iterator[tuple[pa.RecordBatch, int, int]]:
    """Resolve training and gate calibration queries and full candidate components to corpus positions."""
    bundle = read_json_object(root / "bundle.json")
    assets = bundle["assets"]
    tables = assets["featureless_rows"]["files"]
    plan = _historical_table_plan(root, bundle.get("models", {}).get("classic", {}), tables)
    member_paths = assets["candidate_members"]["datasets"]
    datasets = generic_dataset_manifests(root)
    corpus_datasets = {name for name in datasets if normalize_block_key(name) in V14_LINKER_GIANTS}
    origins = _historical_query_origins(root, bundle, {name: datasets[name] for name in sorted(corpus_datasets)})
    queries: dict[str, set[str]] = defaultdict(set)
    components: dict[str, set[str]] = defaultdict(set)
    fields = ["dataset", "query_signature_id", "candidate_component_key"]
    for key, queries_in_split in plan.items():
        source = ds.dataset(root / tables[key], format="parquet")
        predicate = ds.field("dataset").isin(sorted(corpus_datasets))
        if queries_in_split is not None:
            predicate &= ds.field("query_group_id").isin(sorted(queries_in_split))
        for batch in source.to_batches(columns=fields, filter=predicate):
            for row in batch.to_pylist():
                name = row["dataset"]
                sid = row["query_signature_id"]
                dataset_origins = origins.get(name, {})
                if sid.startswith("visibleq:") and sid not in dataset_origins:
                    raise ValueError(f"Historical query copy has no source-map origin: {name}/{sid}")
                queries[name].add(dataset_origins.get(sid, sid))
                components[name].add(row["candidate_component_key"])
    for name in sorted(queries):
        directory = datasets[name].parent
        members_path = root / member_paths[name]
        memberships = ds.dataset(members_path, format="parquet")
        member_groups: dict[str, set[str]] = defaultdict(set)
        for batch in memberships.to_batches(
            columns=["candidate_component_key", "signature_id"],
            filter=ds.field("candidate_component_key").isin(sorted(components[name])),
        ):
            for row in batch.to_pylist():
                member_groups[row["candidate_component_key"]].add(row["signature_id"])
        if missing := components[name] - member_groups.keys():
            raise ValueError(f"Missing trained component memberships in {name!r}: {sorted(missing)[:5]}")
        raw_members = set().union(*member_groups.values())
        requested = queries[name] | raw_members
        evidence = {}
        signature_blocks = {}
        with (
            ArrowDataset.open(directory) as arrow,
            arrow.use() as lease,
            lease.open_file("signatures") as stream,
            pa.PythonFile(stream, mode="r") as handle,
        ):
            reader = pa.ipc.open_file(handle)
            columns = ["signature_id", "paper_id", "author_position", "author_block"]
            if "author_orcid" in reader.schema.names:
                columns.append("author_orcid")
            for index in range(reader.num_record_batches):
                for row in reader.get_batch(index).select(columns).to_pylist():
                    sid = row["signature_id"]
                    if sid not in requested:
                        continue
                    paper, position = paper_position(row["paper_id"], row["author_position"], directory)
                    if not paper.isdecimal() or sid in evidence:
                        raise ValueError(f"Expected one corpus position for trained signature {name}/{sid}")
                    signature_blocks[sid] = row["author_block"]
                    evidence[sid] = {
                        "signature_id": canonical_id(sid, "signature_id", directory),
                        "orcid": checked_orcid(row.get("author_orcid"), directory),
                        "paper_id": paper,
                        "position": position,
                    }
        if missing := requested - evidence.keys():
            raise ValueError(
                f"Source Arrow signatures do not cover trained mentions in {name!r}: {sorted(missing)[:5]}"
            )
        members = set()
        for component, signature_ids in member_groups.items():
            block, separator, _ = component.partition("::")
            local = {sid for sid in signature_ids if not separator or signature_blocks[sid] == block}
            if not local:
                raise ValueError(f"No block-local members for trained component {name}/{component}")
            members.update(local)
        rows = [evidence[sid] for sid in sorted(queries[name] | members)]
        yield pa.RecordBatch.from_pylist(rows, schema=_SCHEMA), len(queries[name]), len(members)


def build_training_inventory(
    gold: Path, private_labels: Iterable[Path], output: Path, *, linker_sources: Sequence[Path] = ()
) -> dict[str, int]:
    """Write giant gold, actual linker training mentions, and private sources."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / output.name
        with pq.ParquetWriter(staging, _SCHEMA) as writer:
            for source in linker_sources:
                total = queries = members = 0
                for batch, query_count, member_count in _training_linker_mentions(source):
                    writer.write_batch(batch)
                    total += batch.num_rows
                    queries += query_count
                    members += member_count
                if not total:
                    raise ValueError(f"No corpus-keyed linker training mentions in {source}")
                counts[str(source)] = total
                counts[f"{source} queries"] = queries
                counts[f"{source} candidate members"] = members
            for path, gold_giants in [(gold, True), *((path, False) for path in private_labels)]:
                count = 0
                for batch in _source_batches(path, gold_giants=gold_giants):
                    writer.write_batch(batch)
                    count += batch.num_rows
                if count == 0:
                    raise ValueError(f"No training rows in {path}")
                counts[str(path)] = count
        rename_with_retry(staging, output)
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    """Build a Parquet inventory using the known 1.4 linker training giants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-parquet", type=Path, required=True)
    parser.add_argument("--linker-source-root", type=Path, action="append", required=True)
    parser.add_argument("--private-labels", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    counts = build_training_inventory(
        args.gold_parquet, args.private_labels, args.output, linker_sources=args.linker_source_root
    )
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
