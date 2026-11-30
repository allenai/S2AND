from __future__ import annotations

import importlib
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

from s2and import __version__
from s2and.production_bundle_contract import PAIRWISE_FEATURE_CONTRACT_VERSION

if TYPE_CHECKING:
    from s2and.arrow_inputs import ArrowDataset


@dataclass(frozen=True)
class RuntimeContext:
    """Operation name and trace identifier shared by one operation."""

    operation: str
    run_id: str


_CARGO_PRERELEASE = re.compile(r"([0-9]+\.[0-9]+\.[0-9]+)-(alpha|beta|rc)\.([0-9]+)")
_PEP440_PRERELEASE_TAGS = {"alpha": "a", "beta": "b", "rc": "rc"}


def _python_version_from_cargo(version: object) -> object:
    """Map the extension's Cargo pre-release spelling to PEP 440, e.g. 1.0.0-beta.1 -> 1.0.0b1."""
    # The extension reports its Cargo version, which spells pre-releases differently from its wheel.
    match = _CARGO_PRERELEASE.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        return version
    base, tag, number = match.groups()
    return f"{base}{_PEP440_PRERELEASE_TAGS[tag]}{number}"


def load_s2and_rust_extension(*, import_module: Callable[[str], Any] | None = None) -> Any:
    """Return the Rust extension after checking package and feature compatibility."""
    if import_module is None:
        return _load_installed_rust_extension()
    return _load_rust_extension(import_module)


@cache
def _load_installed_rust_extension() -> Any:
    # Validate once because the imported binary stays loaded for the process.
    return _load_rust_extension(importlib.import_module)


def _load_rust_extension(importer: Callable[[str], Any]) -> Any:
    try:
        module = importer("s2and._s2and_rust")
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("s2and._s2and_rust"):
            raise
        raise RuntimeError(f"Rust was requested, but s2and=={__version__} native extension is not importable") from exc

    found_version = getattr(module, "__version__", None)
    if _python_version_from_cargo(found_version) != __version__:
        raise RuntimeError(
            "Rust was requested, but the installed extension version does not match the Python package: "
            f"required={__version__!r} found={found_version!r}"
        )
    found_contract = getattr(module, "PAIRWISE_FEATURE_CONTRACT_VERSION", None)
    if type(found_contract) is not int or found_contract != PAIRWISE_FEATURE_CONTRACT_VERSION:
        raise RuntimeError(
            "Rust extension pairwise feature contract mismatch: "
            f"required={PAIRWISE_FEATURE_CONTRACT_VERSION!r} found={found_contract!r}. "
            "Please rebuild the Rust extension."
        )
    return module


def build_runtime_context(
    operation: str,
    *,
    run_id: str | None = None,
) -> RuntimeContext:
    """Build a runtime context for one operation and check the native extension.

    Args:
        operation: Non-empty operation name used in the trace identifier.
        run_id: Optional trace identifier; one is generated when omitted.

    Returns:
        The runtime context.
    """

    if not operation:
        raise ValueError("operation must be a non-empty string")
    load_s2and_rust_extension()
    return RuntimeContext(
        operation=operation,
        run_id=run_id or f"{operation}-{uuid.uuid4().hex[:12]}",
    )


def require_arrow_backed_dataset(dataset: Any, operation: str) -> ArrowDataset:
    """Return the dataset's ArrowDataset, rejecting a JSON-built ``ANDData`` at a public entry point.

    Pair features and constraints are computed only in Rust, from Arrow inputs.
    """

    arrow_dataset = getattr(dataset, "arrow_dataset", None)
    if arrow_dataset is None:
        raise ValueError(
            f"{operation} needs an Arrow-backed dataset; a JSON-built ANDData no longer featurizes or predicts. "
            "Convert the data with scripts/intake/convert_to_arrow.py, then use "
            "build_training_anddata_from_arrow or the Arrow predict APIs."
        )
    return arrow_dataset
