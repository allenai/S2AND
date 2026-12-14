"""Refresh the private S2AND data home from one production export, or verify it offline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from s2and._atomic_io import exclusive_file_lock, replace_json, write_fresh_json
from s2and._sha256 import sha256_file
from scripts.common.arrow_roots import read_json_object
from scripts.intake._release_export import ARRIVALS, ATHENA, PERMISSIONS, RECEIPT, Export, Source, local_path

CATALOG = "catalog.json"
INTAKE_MODES = {"gated_intake", "data_only"}


def inventory(directory: Path) -> dict[str, str]:
    """Bind all files below an immutable root, excluding only the root catalog itself."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path != directory / CATALOG
    }


def current(root: Path, *, verify: bool = False) -> tuple[Path, dict[str, Any]]:
    """Read a pinned current generation. Optionally re-hash all inputs and outputs."""
    pointer = read_json_object(root / "current.json")
    path = local_path(root / "snapshots", pointer["snapshot"]) / CATALOG
    if sha256_file(path) != pointer["sha256"]:
        raise ValueError("Current inventory digest mismatch")
    catalog = read_json_object(path)
    if verify:
        if inventory(root / "labels") != catalog["labels"]:
            raise ValueError("Active labels do not match the verified inventory")
        _verify_snapshot(path.parent, catalog)
    return path.parent, catalog


def _verify_snapshot(generation: Path, catalog: dict[str, Any]) -> None:
    if inventory(generation) != catalog["files"]:
        raise ValueError("Snapshot files do not match the verified inventory")
    # The historical collection reuses two separate local exports. Keep their
    # original paths and bind their bytes without copying or combining permissions.
    for key, digest in catalog.get("historical_backing", {}).items():
        if sha256_file(local_path(generation.parent.parent, key)) != digest:
            raise ValueError(f"Historical source digest mismatch for {key!r}")
    if catalog["use"] in INTAKE_MODES:
        from scripts.intake._release_intake import check_permissions

        check_permissions(generation / "work")


def activate(root: Path, generation: Path, catalog: dict[str, Any]) -> None:
    """Make the pointer replacement the only commit point. Never edit a prior snapshot."""
    if generation.parent != root / "snapshots" or not catalog["files"] or not catalog["labels"]:
        raise ValueError("Expected a verified private snapshot under this home")
    path = generation / CATALOG
    write_fresh_json(path, catalog, private=True)
    replace_json(
        root / "current.json",
        {
            "snapshot": generation.name,
            "sha256": sha256_file(path),
            "use": catalog["use"],
            "roles_frozen": catalog["use"] == "gated_intake",
            "pin_conflicts": catalog.get("pin_conflicts", []),
            "public_ready": False,
        },
        private=True,
    )


def _is_revision(prior: Path, export: Export, metadata: dict[str, Any]) -> bool:
    """Reject rollback and modifications in place, including for unfrozen intakes."""
    old = Export(metadata["export"], read_json_object(prior / "inputs" / RECEIPT))
    if export.order < old.order:
        raise ValueError("Refusing to roll back to an older production export")
    if export.order[0] != old.order[0]:
        return False
    if export.order == old.order:
        if export.digest != old.digest:
            raise ValueError("The selected export changed in place. Use a new revision.")
        return False
    if any(old.receipt[k] != export.receipt[k] for k in ("since", "until", "production_model")):
        raise ValueError("A same-snapshot extension must preserve the arrival window and production model")
    for key, digest in old.files.items():
        if key not in export.files or (key not in {ARRIVALS, PERMISSIONS, ATHENA} and export.files[key] != digest):
            raise ValueError(f"Missing or changed prior input in same-snapshot extension: {key}")
    return True


@dataclass
class _Reuse:
    """Which verified inputs, if any, can be carried into a new generation."""

    unchanged: str | None = None
    inputs: Path | None = None
    permissions: Path | None = None
    freeze: Path | None = None
    deferred: dict[str, str] | None = None


def _reuse(root: Path, export: Export, labels: dict[str, str], *, use: str, accept_label_update: bool) -> _Reuse:
    """Keep block roles only for a compatible revision of the same dated export."""
    result = _Reuse()
    if not (root / "current.json").exists():
        return result
    prior, metadata = current(root)
    _verify_snapshot(prior, metadata)
    changed_labels = labels != metadata["labels"]
    if changed_labels and not accept_label_update:
        raise ValueError("Labels changed since activation. Check the changes before using --accept-label-update.")
    if metadata["use"] not in INTAKE_MODES:
        return result
    result.inputs = prior / "inputs"
    same = export.directory == metadata["export"]
    if _is_revision(prior, export, metadata):
        result.permissions = result.inputs
    elif not same:
        return result
    before, after = inventory(prior / "policy"), inventory(root / "policy")
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if changed_labels or changed - {"targets.json", "giant-caps.json"}:
        return result
    if same and metadata["use"] == use and not changed:
        result.unchanged = prior.name
        return result
    if metadata["use"] == "gated_intake":
        if use == "data_only":
            result.deferred = {"snapshot": prior.name, "sha256": sha256_file(prior / CATALOG)}
        else:
            # Changing only quotas may fill unassigned blocks. Keep all prior decisions,
            # even if the owner has not yet supplied an additional block revision.
            result.freeze = prior
    elif parent := metadata.get("previous_freeze"):
        if use == "data_only":
            result.deferred = parent
        else:
            # A data-only update may intervene between compatible freezes.
            path = local_path(root / "snapshots", parent["snapshot"])
            if sha256_file(path / CATALOG) != parent["sha256"]:
                raise ValueError("Previous role inventory digest mismatch")
            _verify_snapshot(path, read_json_object(path / CATALOG))
            result.freeze = path
    return result


def refresh(
    root: Path,
    source: Source,
    *,
    inspect: bool = False,
    data_only: bool = False,
    accept_label_update: bool = False,
) -> dict[str, Any]:
    """Fetch only complete, dated inputs. A failed build keeps reusable downloads and the prior pointer."""
    from scripts.intake._release_intake import pin_conflicts, prepare_snapshot

    with exclusive_file_lock(root / ".refresh.lock", timeout_seconds=0):
        policy = root / "policy"
        settings = read_json_object(policy / "intake.json")
        conflicts = pin_conflicts(root / "labels", read_json_object(policy / "pins.json"))
        if conflicts and not (inspect or data_only):
            raise ValueError(
                f"Required pins conflict with the Gold split or are missing: {conflicts}. "
                "Use --data-only to update papers without assigning roles."
            )
        export = source.latest(
            date.fromisoformat(settings["not_before"]), production_model=settings["production_model"]
        )
        report = {
            "export": export.directory,
            "source": source.location,
            "production_model": export.receipt["production_model"],
            "receipt_sha256": export.digest,
            "pin_conflicts": conflicts,
            "public_ready": False,
        }
        if inspect:
            return {**report, "files": len(export.files)}
        use = "data_only" if data_only else "gated_intake"
        report.update(use=use, roles_frozen=not data_only)
        labels = inventory(root / "labels")
        reuse = _reuse(root, export, labels, use=use, accept_label_update=accept_label_update)
        if reuse.unchanged:
            return {**report, "unchanged": True, "snapshot": reuse.unchanged}
        if reuse.deferred:
            report["previous_freeze"] = reuse.deferred
        downloads = root / "staging" / export.digest
        downloads.mkdir(parents=True, exist_ok=True)
        source.fetch(export, downloads, prior_inputs=reuse.inputs)
        snapshots = root / "snapshots"
        snapshots.mkdir(exist_ok=True)
        # Windows can retain memory maps on the converted files. Never rename an open generation.
        with ExitStack() as rollback:
            generation = Path(tempfile.mkdtemp(prefix=f"{export.directory}-", dir=snapshots))
            if generation.resolve().parent != snapshots.resolve():
                raise ValueError("Expected a fresh generation in the private snapshots directory")
            rollback.callback(shutil.rmtree, generation)
            shutil.copytree(policy, generation / "policy")
            summary = prepare_snapshot(
                root / "labels",
                generation,
                export,
                reuse.freeze,
                raw=downloads,
                data_only=data_only,
                permission_parent=reuse.permissions,
            )
            raw = generation / "inputs"
            downloads.rename(raw)
            rollback.callback(raw.rename, downloads)
            files = inventory(generation)
            if {k.removeprefix("inputs/"): v for k, v in files.items() if k.startswith("inputs/")} != export.files:
                raise ValueError("Downloaded inputs do not match the production receipt")
            rollback.pop_all()
        write_fresh_json(raw / RECEIPT, export.receipt, private=True)
        files[f"inputs/{RECEIPT}"] = sha256_file(raw / RECEIPT)
        activate(root, generation, {**report, "labels": labels, "files": files, "summary": summary})
        return {**report, "snapshot": generation.name, "summary": summary}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the private refresh or an offline status check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.environ.get("S2AND_DATA_HOME", "D:/local-unsynced/s2and-data"))
    )
    parser.add_argument(
        "--source", help="Override the configured S3 prefix with another prefix or a local export parent"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Read the current receipt without accessing S3")
    mode.add_argument("--verify", action="store_true", help="Recheck every active file locally")
    mode.add_argument("--inspect", action="store_true", help="Find a complete export without downloading the datasets")
    mode.add_argument(
        "--data-only", action="store_true", help="Gate data without opening Gold outcomes or freezing roles"
    )
    parser.add_argument("--accept-label-update", action="store_true", help="Rebuild after a reviewed label change")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.status or args.verify:
        generation, catalog = current(root, verify=args.verify)
        result = {
            "snapshot": generation.name,
            "use": catalog["use"],
            "roles_frozen": catalog["use"] == "gated_intake",
            "pin_conflicts": catalog.get("pin_conflicts", catalog["summary"].get("pin_conflicts", [])),
            "verified": args.verify,
            "catalog_sha256": sha256_file(generation / CATALOG),
            "public_ready": False,
            "summary": catalog["summary"],
        }
    else:
        location = args.source or read_json_object(root / "policy/intake.json")["source"]
        result = refresh(
            root,
            Source(location),
            inspect=args.inspect,
            data_only=args.data_only,
            accept_label_update=args.accept_label_update,
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
