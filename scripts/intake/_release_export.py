"""Read an inventory of a private production export without writing to its source."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import ijson
import pyarrow as pa
import pyarrow.parquet as pq

from s2and._sha256 import is_lowercase_sha256, sha256_file
from s2and.incremental_linking.contracts import canonical_json_digest
from scripts.common.arrow_roots import read_json_object
from scripts.intake.requests_to_datasets import REQUEST_SUFFIX, extract_request_tables, request_dataset_name

RECEIPT = "release-inputs.json"
PERMISSIONS = "permissions/paper_permissions.parquet"
ATHENA = "permissions/athena.json"
ARRIVALS = "paper_authors.parquet"
BUNDLES = "blocks_requests_arrow"
_EXPORT = re.compile(r"export_([0-9]{4}-[0-9]{2}-[0-9]{2})(?:_([1-9][0-9]*))?")
_REQUIRED = {ARRIVALS, PERMISSIONS, ATHENA, "name_counts_index/manifest.json"}


def local_path(root: Path, key: str) -> Path:
    """Reject absolute keys, parent traversal and non-portable Windows path aliases."""
    parts = key.split("/")
    if any(
        not part or part in {".", ".."} or part.endswith((" ", ".")) or "\\" in part or ":" in part for part in parts
    ):
        raise ValueError(f"Invalid data path {key!r}")
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path outside the data root {key!r}")
    return path


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("Duplicate field in production export")
    return obj


@dataclass(frozen=True)
class Export:
    """The producer's receipt, with a distinct revision for additional blocks."""

    directory: str
    receipt: dict[str, Any]

    @property
    def order(self) -> tuple[date, int]:
        match = _EXPORT.fullmatch(self.directory)
        if not match:
            raise ValueError(f"Invalid production export name {self.directory!r}")
        return date.fromisoformat(match[1]), int(match[2] or 0)

    @property
    def digest(self) -> str:
        return canonical_json_digest(self.receipt)

    @property
    def files(self) -> dict[str, str]:
        return self.receipt["files"]

    def validate(self, *, production_model: str | None = None) -> None:
        day = self.order[0]
        r = self.receipt
        if (
            r.get("snapshot") != day.isoformat()
            or not isinstance(r.get("production_model"), str)
            or not r["production_model"].strip()
            or r.get("complete") is not True
            or not all(isinstance(r.get(k), str) for k in ("since", "until"))
            or not isinstance(r.get("files"), dict)
            or not _REQUIRED <= self.files.keys()
            or len({key.casefold() for key in self.files}) != len(self.files)
        ):
            raise ValueError("Require a complete, dated production export with unique files")
        if production_model is not None and r["production_model"] != production_model:
            raise ValueError(
                f"Newest complete export {self.directory} uses {r['production_model']}, "
                f"expected production {production_model}. Check the source and intake policy."
            )
        since, until = (datetime.fromisoformat(r[key]) for key in ("since", "until"))
        if not since.tzinfo or not until.tzinfo or since >= until or until.astimezone(UTC).date() > day:
            raise ValueError("Require a bounded arrival window at or before the export")
        bundles: dict[str, set[str]] = {"full": set(), "incr": set()}
        for key, digest in self.files.items():
            if not is_lowercase_sha256(digest):
                raise ValueError(f"Invalid SHA-256 for {key!r}")
            parts = key.split("/")
            if key in _REQUIRED or (len(parts) == 2 and parts[0] == "name_counts_index" and key.endswith(".bin")):
                continue
            if len(parts) != 3 or parts[0] != BUNDLES or parts[1] not in bundles:
                raise ValueError(f"Unexpected production input {key!r}")
            name = request_dataset_name(Path(parts[2]))
            target = bundles[parts[1]]
            if name in target:
                raise ValueError(f"Duplicate {parts[1]} request for {name!r}")
            target.add(name)
        if not bundles["incr"] or not bundles["incr"] <= bundles["full"]:
            raise ValueError("Each incremental request needs a matching full request")

    def requests(self, raw: Path, mode: str) -> dict[str, Path]:
        """Return full or incremental request paths by canonical dataset name."""
        return {
            request_dataset_name(Path(key)): raw / key
            for key in self.files
            if key.startswith(f"{BUNDLES}/{mode}/") and key.endswith(REQUEST_SUFFIX)
        }


class Source:
    """List complete export receipts, then fetch only the selected files."""

    def __init__(self, location: str, *, client: Any = None) -> None:
        self.location = location
        self.client = client
        self.local = Path(location)
        self.prefix = ""
        self.bucket = ""
        if location.startswith("s3://"):
            url = urlsplit(location)
            if not url.netloc or url.query or url.fragment:
                raise ValueError("Use an S3 bucket and prefix")
            self.bucket = url.netloc
            self.prefix = url.path.strip("/")
            if self.prefix:
                self.prefix += "/"
            if self.client is None:
                import boto3
                from botocore.config import Config

                self.client = boto3.client("s3", config=Config(retries={"total_max_attempts": 3, "mode": "standard"}))

    def _directories(self) -> Iterator[str]:
        if self.bucket:
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=self.prefix + "export_", Delimiter="/"
            )
            for page in pages:
                for item in page.get("CommonPrefixes", []):
                    yield item["Prefix"].removeprefix(self.prefix).rstrip("/")
        else:
            yield from (p.name for p in self.local.glob("export_*") if p.is_dir())

    def _receipt(self, directory: str) -> bytes | None:
        key = f"{directory}/{RECEIPT}"
        if not self.bucket:
            path = self.local / key
            return path.read_bytes() if path.is_file() else None
        from botocore.exceptions import ClientError

        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.prefix + key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404"}:
                return None
            raise
        with response["Body"] as stream:
            return stream.read()

    def latest(self, not_before: date, *, production_model: str) -> Export:
        """Skip legacy and unfinished exports. Fail on a broken newest complete receipt."""
        if not production_model:
            raise ValueError("Set the expected production model in the intake policy")
        candidates = [Export(d, {}) for d in self._directories() if _EXPORT.fullmatch(d)]
        for candidate in sorted(candidates, key=lambda c: c.order, reverse=True):
            if candidate.order[0] < not_before:
                break
            raw = self._receipt(candidate.directory)
            if raw is None:
                continue
            receipt = json.loads(raw, object_pairs_hook=_unique)
            if not isinstance(receipt, dict):
                raise ValueError(f"Expected an object in {candidate.directory}/{RECEIPT}")
            if receipt.get("complete") is not True:
                continue
            export = Export(candidate.directory, receipt)
            export.validate(production_model=production_model)
            return export
        raise FileNotFoundError(f"No complete production {production_model} export with {RECEIPT} since {not_before}")

    def fetch(self, export: Export, destination: Path, *, prior_inputs: Path | None = None) -> None:
        """Keep verified downloads for retry after a partial transfer."""
        export.validate()
        for key, digest in sorted(export.files.items()):
            path = local_path(destination, key)
            if path.exists() and sha256_file(path) == digest:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / "download"
                cached = local_path(prior_inputs, key) if prior_inputs else None
                if cached and cached.is_file() and sha256_file(cached) == digest:
                    shutil.copyfile(cached, part)
                elif self.bucket:
                    obj = self.client.get_object(Bucket=self.bucket, Key=f"{self.prefix}{export.directory}/{key}")
                    with obj["Body"] as stream, part.open("xb") as out:
                        shutil.copyfileobj(stream, out, length=1 << 22)
                else:
                    shutil.copyfile(local_path(self.local / export.directory, key), part)
                if sha256_file(part) != digest:
                    raise ValueError(f"Export digest mismatch for {key!r}")
                part.replace(path)


def check_arrival_schema(path: Path) -> None:
    """Check for a real timestamped delivery without looking at role labels or outcomes."""
    schema = pq.read_schema(path)
    required = {"cluster_block_key", "corpus_paper_id", "position", "inserted", "updated", "clusterer"}
    if required - set(schema.names) or any(
        not pa.types.is_timestamp(schema.field(c).type) for c in ("inserted", "updated")
    ):
        raise ValueError(
            "Supply paper authors with a block, paper, position, insertion and update times, and clusterer"
        )


def recheck_paper_ids(policy: Path) -> set[str]:
    """Return prior denials for a new permission check, without admitting their old labels."""
    path = policy / "recheck-paper-ids.txt"
    return set(path.read_text(encoding="ascii").splitlines()) if path.is_file() else set()


def _paper_ids(labels: Path, requests: Mapping[str, Path]) -> Iterator[str]:
    for path in [
        *sorted((labels / "benchmarks").glob("*/*_papers.json")),
        labels / "augmentation/augmented_papers.json",
    ]:
        with path.open("rb") as stream:
            for paper, _ in ijson.kvitems(stream, "", use_float=True):
                if path.name == "augmented_papers.json":
                    parts = paper.split("___", 2)
                    if len(parts) != 3 or not all(parts):
                        raise ValueError(f"Expected an augmented paper with a source ID: {paper!r}")
                    paper = parts[2]
                yield paper
    for bundle in requests.values():
        with tempfile.TemporaryDirectory() as tmp:
            table = extract_request_tables(bundle, Path(tmp), ("papers",))["papers"]
            # A mapped table can outlive this block and stop Windows from deleting the temporary files.
            with pa.OSFile(table, "rb") as source:
                for batch in pa.ipc.open_file(source).read_all().select(["paper_id"]).to_batches():
                    yield from batch.column(0).to_pylist()


def checked_permissions(
    export: Export,
    raw: Path,
    labels: Path,
    *,
    minimum_snapshot: date,
    previous: Path | None = None,
    recheck: Collection[str] = (),
) -> tuple[frozenset[str], frozenset[str]]:
    """Verify a single explicit decision per source paper, including denials and variant origins."""
    receipt = read_json_object(raw / ATHENA)
    snapshot = date.fromisoformat(receipt["s2ag_snapshot"])
    if (
        receipt["export_snapshot"] != export.receipt["snapshot"]
        or not minimum_snapshot <= snapshot <= export.order[0]
        or receipt["papers_table"] != f"prod-{snapshot}-papers"
        or receipt["abstracts_table"] != f"prod-{snapshot}-abstracts"
        or not isinstance(receipt["query_execution_id"], str)
        or not receipt["query_execution_id"].strip()
        or receipt["sha256"] != export.files[PERMISSIONS]
        or receipt["scope"] != "release"
    ):
        raise ValueError("Require an Athena receipt for one release snapshot and permission table")
    seen: set[str] = set()
    allowed: set[str] = set()
    abstracts: set[str] = set()
    for batch in pq.ParquetFile(raw / PERMISSIONS).iter_batches(
        columns=["corpus_id", "in_s2ag", "abstract_shareable"], use_threads=False
    ):
        for row in batch.to_pylist():
            pid = str(row["corpus_id"])
            paper, abstract = row["in_s2ag"], row["abstract_shareable"]
            if (
                not pid.isascii()
                or not pid.isdecimal()
                or pid in seen
                or not isinstance(paper, bool)
                or (not isinstance(abstract, bool) and (paper or abstract is not None))
                or (not paper and abstract)
            ):
                raise ValueError("Invalid or repeated S2AG permission row")
            seen.add(pid)
            if paper:
                allowed.add(pid)
                if abstract:
                    abstracts.add(pid)
    if not allowed or abstracts == allowed or len(seen) != receipt["checked"]:
        raise ValueError("Expected distinct paper and abstract scopes and a complete decision table")
    if missing := set(recheck) - seen:
        raise ValueError(f"Missing S2AG decisions for {len(missing)} previously excluded papers")
    if previous:
        # A follow-up export can cover more IDs on that same S2AG release. Recheck even old denials.
        if read_json_object(previous / ATHENA)["s2ag_snapshot"] != snapshot.isoformat():
            raise ValueError("Do not combine S2AG snapshots in a revision")
        for batch in pq.ParquetFile(previous / PERMISSIONS).iter_batches(
            columns=["corpus_id", "in_s2ag", "abstract_shareable"], use_threads=False
        ):
            for row in batch.to_pylist():
                pid = str(row["corpus_id"])
                if (
                    pid not in seen
                    or row["in_s2ag"] != (pid in allowed)
                    or bool(row["abstract_shareable"]) != (pid in abstracts)
                ):
                    raise ValueError(f"Prior S2AG decision changed or was omitted for {pid!r}")
    for pid in _paper_ids(labels, export.requests(raw, "full")):
        if pid not in seen:
            raise ValueError(f"Missing S2AG decision for source paper {pid!r}")
    return frozenset(allowed), frozenset(abstracts)
