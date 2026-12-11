"""Stamp a calibrated complete model with reviewed linkage and gate settings."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from s2and._sha256 import sha256_file  # noqa: E402
from s2and.incremental_linking_training.gate import cutoff_gate_config  # noqa: E402
from s2and.production_bundle import _staged_production_bundle, _write_json  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES, LARGE_MERGE_FIELDS  # noqa: E402
from s2and.production_model import load_production_model  # noqa: E402
from scripts.common.arrow_roots import read_json_object  # noqa: E402


def apply_reviewed_eps(
    source: Path,
    output: Path,
    eps: float,
    *,
    close_pair: tuple[float, float] | None = None,
    large_merge: tuple[float, int] | None = None,
    clear_large_merge: bool = False,
    release_version: str | None = None,
    gate_cutoffs: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Write a reviewed model and return a summary of what changed."""
    source, output = source.resolve(), output.resolve()
    if not math.isfinite(eps) or not 0 <= eps <= 1:
        raise ValueError("EPS must be finite and within [0, 1]")
    if close_pair is not None:
        bonus, close = close_pair
        if not math.isfinite(bonus) or bonus <= 0 or not 0 < close <= 1:
            raise ValueError("The close-pair bonus must be positive and its distance within (0, 1]")
    if large_merge is not None and clear_large_merge:
        raise ValueError("Pass either large_merge or clear_large_merge, not both")
    if large_merge is not None:
        low_eps, min_size = large_merge
        if (
            not math.isfinite(low_eps)
            or not 0 <= low_eps < eps
            or isinstance(min_size, bool)
            or not isinstance(min_size, int)
            or min_size < 2
        ):
            raise ValueError("The large-merge cut requires low_eps in [0, eps) and an integer min_size >= 2")
    if output.exists():
        raise FileExistsError("Use a new model path")
    if source in output.parents or output in source.parents:
        raise ValueError("The model output must be separate from its source")
    # Stamping gives the rewritten files new hashes, so check the source against its own first.
    load_production_model(source)
    manifest = read_json_object(source / "manifest.json")
    config = read_json_object(source / "clusterer.json")
    gate_config = cutoff_gate_config(*gate_cutoffs) if gate_cutoffs is not None else None
    previous_eps = float(config["cluster_model"]["eps"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with _staged_production_bundle(output) as staging:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        config["cluster_model"]["eps"] = eps
        if close_pair is not None:
            config["cluster_model"]["close_pair_bonus"], config["cluster_model"]["close_pair_distance"] = close_pair
        if clear_large_merge:
            for field in LARGE_MERGE_FIELDS:
                config["cluster_model"].pop(field, None)
        elif large_merge is not None:
            config["cluster_model"]["large_merge_eps"], config["cluster_model"]["large_merge_min_size"] = large_merge
        if release_version is not None:
            manifest["release_version"] = release_version
        _write_json(staging / "clusterer.json", config)
        manifest["sha256"]["clusterer.json"] = sha256_file(staging / "clusterer.json")
        cleared_provisional_cutoffs = False
        if gate_config is not None:
            gate_path = COMPLETE_MANIFEST_FILES["incremental_linker_metadata"]
            metadata = read_json_object(staging / gate_path)
            metadata["gate_config"] = gate_config
            _write_json(staging / gate_path, metadata)
            manifest["sha256"][gate_path] = sha256_file(staging / gate_path)
            # Reviewed cutoffs replace provisional ones, so the bundle becomes publishable.
            provisional_marker = staging / "PROVISIONAL_CUTOFFS_DO_NOT_SHIP.json"
            if provisional_marker.exists():
                provisional_marker.unlink()
                cleared_provisional_cutoffs = True
        _write_json(staging / "manifest.json", manifest)
        # Loading verifies every manifest hash, so a bad copy fails here.
        load_production_model(staging)
    return {
        "source_eps": previous_eps,
        "selected_eps": eps,
        "selected_cluster_model": config["cluster_model"],
        "release_version": manifest["release_version"],
        "gate_cutoffs": list(gate_cutoffs) if gate_cutoffs is not None else None,
        "cleared_provisional_cutoffs_marker": cleared_provisional_cutoffs,
        "model_output": str(output),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Stamp a complete model with the reviewed values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument(
        "--close-pair",
        type=float,
        nargs=2,
        metavar=("BONUS", "DISTANCE"),
        help="Reviewed close-pair bonus and distance",
    )
    large_merge_group = parser.add_mutually_exclusive_group()
    large_merge_group.add_argument(
        "--large-merge",
        nargs=2,
        metavar=("LOW_EPS", "MIN_SIZE"),
        help="Reviewed Large-Merge Cut (LMC_piece) low_eps and integer min_size (e.g. 0.32 20)",
    )
    large_merge_group.add_argument(
        "--no-large-merge",
        action="store_true",
        help="Remove any Large-Merge Cut settings inherited from the source model",
    )
    parser.add_argument("--release-version", help="Version of a model that differs from its source only in linkage")
    parser.add_argument(
        "--gate-cutoffs",
        type=float,
        nargs=2,
        metavar=("T_FULL", "T_INIT"),
        help="Reviewed ranker-probability gate cutoffs for full-name and initial-only queries.",
    )
    args = parser.parse_args(argv)
    large_merge: tuple[float, int] | None = None
    if args.large_merge:
        try:
            large_merge = (float(args.large_merge[0]), int(args.large_merge[1]))
        except ValueError:
            parser.error("--large-merge expects LOW_EPS (float) and MIN_SIZE (integer)")
    report = apply_reviewed_eps(
        args.source_model,
        args.output_model,
        args.eps,
        close_pair=(args.close_pair[0], args.close_pair[1]) if args.close_pair else None,
        large_merge=large_merge,
        clear_large_merge=bool(args.no_large_merge),
        release_version=args.release_version,
        gate_cutoffs=(args.gate_cutoffs[0], args.gate_cutoffs[1]) if args.gate_cutoffs else None,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
