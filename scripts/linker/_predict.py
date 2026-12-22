"""Predict on one masked request in the candidate environment or the isolated 1.5 wheel."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from s2and import __version__
from s2and._sha256 import sha256_file
from s2and.arrow_inputs import ArrowDataset
from s2and.production_bundle_contract import PAIRWISE_FEATURE_CONTRACT_VERSION
from s2and.production_model import load_production_model

# Resolve s2and from the wheel before importing the recorder and reference digest.
if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from scripts.common.bundle_hashes import SHIPPED_MANIFEST_SHA256  # noqa: E402
from scripts.judging.decision_capture import DecisionCapture  # noqa: E402


def predict(
    model: Any,
    arrow: ArrowDataset,
    output: Path,
    *,
    block: str,
    seeds: dict[str, str],
    queries: list[str],
    threshold: int,
    full: list[str] | None,
    total_ram_bytes: int | None,
    timing_runs: int = 0,
) -> None:
    """Use the public APIs, keeping full and incremental decisions separate."""
    eps = model.cluster_model.eps
    limits = {"batching_threshold": threshold, "total_ram_bytes": total_ram_bytes}
    incremental = partial(
        model.predict_incremental_from_arrow,
        block_signatures=[*seeds, *queries],
        arrow_dataset=arrow,
        cluster_seeds_require=seeds,
        **limits,
    )
    if full is not None:
        predict_full = partial(model.predict_from_arrow, {block: full}, arrow, **limits)
        bulk = DecisionCapture(actions_only=True)
        with bulk.patched():
            clusters = predict_full()[0]
        assignments = {sid: str(key) for key, members in clusters.items() for sid in members}
        if assignments.keys() != set(full) or len(assignments) != sum(map(len, clusters.values())):
            raise ValueError(f"Expected one production assignment per signature in {block!r}")
        pq.write_table(
            pa.table({"signature_id": list(assignments), "cluster_id": list(assignments.values())}),
            output / "assignments.parquet",
        )
        bulk.write(output / "attachments", blocks={block: full}, eps=eps)
        del bulk, assignments, clusters
    natural = DecisionCapture(actions_only=full is not None)
    if queries:
        with natural.patched():
            incremental()
    natural.write(output, blocks={block: queries}, eps=eps)
    if timing_runs and full is not None:
        # The captured predictions warmed both paths. Time only unpatched production calls.
        del natural
        timings = {"full_ns": [], "incremental_ns": []}
        for _ in range(timing_runs):
            start = perf_counter_ns()
            predict_full()
            middle = perf_counter_ns()
            if queries:
                incremental()
            elapsed = perf_counter_ns() - middle if queries else 0
            timings["full_ns"].append(middle - start)
            timings["incremental_ns"].append(elapsed)
        (output / "timing.json").write_text(json.dumps(timings), encoding="utf-8")


if __name__ == "__main__":
    # The checkout can report the same package version. Require an isolated published 1.0.0b15 wheel.
    if not sys.flags.isolated or __version__ != "1.0.0b15" or PAIRWISE_FEATURE_CONTRACT_VERSION != 4:
        raise RuntimeError("Use an isolated interpreter with the published s2and==1.0.0b15 wheel")
    request = json.loads(sys.stdin.buffer.read())
    model_path = Path(request.pop("model"))
    if sha256_file(model_path / "manifest.json") != SHIPPED_MANIFEST_SHA256 or not request["full"]:
        raise ValueError("Expected the shipped 1.5 model and a complete evaluation request")
    model = load_production_model(model_path, n_jobs=request.pop("n_jobs"))
    model.suppress_orcid = True
    with ArrowDataset.open(Path(request.pop("arrow")), require_specter=True, require_name_counts_index=True) as dataset:
        predict(model, dataset, Path(request.pop("output")), **request)
