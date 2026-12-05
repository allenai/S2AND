"""Read, copy and rebind Arrow collection roots that several stages package."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from s2and._atomic_io import replace_json as _replace_json
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import (
    ARROW_COLLECTION_KIND,
    PUBLIC_DATA_KIND,
    read_arrow_collection_root,
)
from s2and.consts import PUBLIC_DATA_FORMAT_VERSION


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON file that must hold one object."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return payload


def relative_artifact_path(path: Path, base: Path) -> str:
    """Record an artifact path relative to its portable root."""
    return Path(os.path.relpath(path, base)).as_posix()


def fit_work_path(stage: Path) -> Path:
    """Keep preparation files beside the fit tree."""
    stage = stage.resolve()
    return stage.parent.with_name(f".{stage.parent.name}-work") / stage.name


def generic_dataset_manifests(root: Path) -> dict[str, Path]:
    """Return the dataset manifests of a generic Arrow collection without replay bundles."""
    dataset_manifests, replay_bundles, release_version = read_arrow_collection_root(root / "manifest.json")
    if release_version is not None or replay_bundles:
        raise ValueError(f"Assembly input must be a generic Arrow collection without replay bundles: {root}")
    return dataset_manifests


def resolved_manifest_artifact_path(manifest_path: Path, raw_path: Any, *, key: str) -> Path:
    """Resolve one manifest-relative artifact path and keep it inside the dataset directory."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{manifest_path} paths.{key} must be a non-empty string")
    path = Path(raw_path)
    if path.is_absolute():
        raise ValueError(f"{manifest_path} paths.{key} must be manifest-relative")
    resolved = (manifest_path.parent / path).resolve()
    if key != "name_counts_index":
        try:
            resolved.relative_to(manifest_path.parent.resolve())
        except ValueError as exc:
            raise ValueError(f"{manifest_path} paths.{key} escapes the dataset directory") from exc
    return resolved


def _root_child_manifest_path(root: Path, raw_path: Any, *, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"{label} path must be a nonempty string")
    relative_path = Path(raw_path.replace("\\", "/"))
    if relative_path.is_absolute():
        raise ValueError(f"{label} path must be relative to its root")
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} path escapes its root") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} manifest does not exist: {resolved}")
    return resolved


def _manifest_bindings(
    output_root: Path,
    paths: Mapping[str, str],
    *,
    label: str,
) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for name, path_text in sorted(paths.items()):
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} keys must be nonempty strings")
        manifest_path = _root_child_manifest_path(output_root, path_text, label=f"{label}.{name}")
        bindings[name] = {
            "path": str(path_text).replace("\\", "/"),
            "sha256": sha256_file(manifest_path),
        }
    return bindings


def write_root_manifest(
    output_root: Path,
    *,
    dataset_manifests: Mapping[str, str],
    replay_bundles: Mapping[str, str] | None = None,
    release_version: str | None = None,
) -> dict[str, Any]:
    if release_version is not None and (not release_version or release_version.strip() != release_version):
        raise ValueError("release_version must be a nonempty trimmed string")
    if not dataset_manifests:
        raise ValueError("dataset_manifests must be nonempty")
    if replay_bundles and release_version is None:
        raise ValueError("Only a published public-data root may declare replay_bundles")
    payload: dict[str, Any] = {
        "kind": PUBLIC_DATA_KIND if release_version is not None else ARROW_COLLECTION_KIND,
        "format_version": PUBLIC_DATA_FORMAT_VERSION,
        "dataset_manifests": _manifest_bindings(
            output_root,
            dataset_manifests,
            label="dataset_manifests",
        ),
    }
    if release_version is not None:
        payload["release_version"] = release_version
    if replay_bundles:
        payload["replay_bundles"] = _manifest_bindings(
            output_root,
            replay_bundles,
            label="replay_bundles",
        )
    _replace_json(output_root / "manifest.json", payload)
    return payload
