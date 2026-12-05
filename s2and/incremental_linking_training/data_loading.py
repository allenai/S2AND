"""Training/replay data loaders for promoted incremental-linker artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from s2and.model import Clusterer
from s2and.production_model import _load_calibrated_pairwise_model


def load_clusterer(
    model_path: Path,
    *,
    n_jobs: int,
    expected_artifact_hashes: Mapping[str, Any] | None = None,
) -> Clusterer:
    """Load the calibrated pairwise heads used for linker fitting and replay."""

    clusterer = _load_calibrated_pairwise_model(
        model_path,
        expected_artifact_hashes=expected_artifact_hashes,
    )
    clusterer.n_jobs = int(n_jobs)
    return clusterer


__all__ = ["load_clusterer"]
