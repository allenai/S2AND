"""Prepare a private paper-ID query or inventory a confirmed local production export. No cloud writes."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from s2and._atomic_io import write_fresh_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import require_name_counts_index_artifact
from scripts.common.arrow_roots import read_json_object
from scripts.intake._release_export import (
    ARRIVALS,
    ATHENA,
    BUNDLES,
    PERMISSIONS,
    RECEIPT,
    Export,
    _paper_ids,
    check_arrival_schema,
    checked_permissions,
    recheck_paper_ids,
)
from scripts.intake.requests_to_datasets import REQUEST_SUFFIX, request_dataset_name


def _bundles(directory: Path, mode: str) -> dict[str, Path]:
    paths = sorted((directory / BUNDLES / mode).glob(f"*{REQUEST_SUFFIX}"))
    by_name = {request_dataset_name(path): path for path in paths}
    if not by_name or len(paths) != len(by_name):
        raise ValueError(f"Require unique {mode} block requests")
    return by_name


def write_paper_ids(root: Path, directory: Path, output: Path) -> int:
    """Write one distinct corpus ID per line for the release-wide Athena left join."""
    papers = set(_paper_ids(root / "labels", _bundles(directory, "full")))
    papers.update(recheck_paper_ids(root / "policy"))
    if not papers or any(not pid or not pid.isascii() or not pid.isdecimal() for pid in papers):
        raise ValueError("Expected numeric source corpus IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "paper-ids.txt"
        with pending.open("x", encoding="ascii", newline="\n") as stream:
            stream.writelines(pid + "\n" for pid in sorted(papers))
        output.hardlink_to(pending)
    return len(papers)


def write_receipt(root: Path, directory: Path, *, production_model: str, since: str, until: str) -> Export:
    """Inventory the producer's files after the owner has confirmed the model and window."""
    settings = read_json_object(root / "policy/intake.json")
    snapshot = Export(directory.name, {}).order[0]
    if snapshot < date.fromisoformat(settings["not_before"]) or production_model != settings["production_model"]:
        raise ValueError("Export date or confirmed production model differs from the intake policy")
    index = directory / "name_counts_index"
    require_name_counts_index_artifact(
        index, context="release export", producer_hint="Supply the production index", verify=True
    )
    check_arrival_schema(directory / ARRIVALS)
    files = [
        directory / ARRIVALS,
        directory / ATHENA,
        directory / PERMISSIONS,
        index / "manifest.json",
        *sorted(index.glob("*.bin")),
        *_bundles(directory, "full").values(),
        *_bundles(directory, "incr").values(),
    ]
    export = Export(
        directory.name,
        {
            "production_model": production_model,
            "snapshot": snapshot.isoformat(),
            "since": since,
            "until": until,
            "complete": True,
            "files": {f.relative_to(directory).as_posix(): sha256_file(f) for f in files},
        },
    )
    export.validate(production_model=settings["production_model"])
    checked_permissions(
        export,
        directory,
        root / "labels",
        minimum_snapshot=date.fromisoformat(settings["minimum_s2ag_snapshot"]),
        recheck=recheck_paper_ids(root / "policy"),
    )
    write_fresh_json(directory / RECEIPT, export.receipt, private=True)
    return export


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare the inputs to one refresh, without running a query or publishing data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.environ.get("S2AND_DATA_HOME", "D:/local-unsynced/s2and-data"))
    )
    parser.add_argument("directory", type=Path, help="Local export_YYYY-MM-DD directory, optionally with a revision")
    stages = parser.add_subparsers(dest="step", required=True)
    papers = stages.add_parser("paper-ids", help="List source paper IDs before requesting permissions")
    papers.add_argument("--output", type=Path, required=True)
    receipt = stages.add_parser("receipt", help="Write the private receipt after verifying the permission query")
    for key in ("production-model", "since", "until"):
        receipt.add_argument(f"--{key}", required=True)
    args = parser.parse_args(argv)
    if args.step == "paper-ids":
        count = write_paper_ids(args.root, args.directory, args.output)
        print(json.dumps({"papers": count, "sha256": sha256_file(args.output)}))
    else:
        export = write_receipt(
            args.root, args.directory, production_model=args.production_model, since=args.since, until=args.until
        )
        print(json.dumps({"export": export.directory, "files": len(export.files), "receipt_sha256": export.digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
