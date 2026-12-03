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

from s2and._atomic_io import write_fresh_json  # noqa: E402
from s2and._sha256 import sha256_file  # noqa: E402
from s2and.incremental_linking_training.gate import cutoff_gate_config  # noqa: E402
from s2and.production_bundle import _staged_production_bundle, _write_json  # noqa: E402
from s2and.production_bundle_contract import COMPLETE_MANIFEST_FILES  # noqa: E402
from s2and.production_model import load_production_model  # noqa: E402
from scripts.common.arrow_roots import read_json_object  # noqa: E402


def apply_reviewed_eps(
    source: Path,
    output: Path,
    eps: float,
    review_note: str,
    report_path: Path,
    *,
    close_pair: tuple[float, float] | None = None,
    release_version: str | None = None,
    gate_cutoffs: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Write a reviewed model and record its source, settings, and artifact provenance."""
    source, output, report_path = source.resolve(), output.resolve(), report_path.resolve()
    if not math.isfinite(eps) or not 0 <= eps <= 1:
        raise ValueError("EPS must be finite and within [0, 1]")
    if not review_note.strip():
        raise ValueError("A manual review note is required")
    if close_pair is not None:
        bonus, close = close_pair
        if not math.isfinite(bonus) or bonus <= 0 or not 0 < close <= 1:
            raise ValueError("The close-pair bonus must be positive and its distance within (0, 1]")
    if output.exists() or report_path.exists():
        raise FileExistsError("Use new model and review-report paths")
    if source in output.parents or output in source.parents:
        raise ValueError("The model output must be separate from its source")
    if report_path in {source, output} or source in report_path.parents or output in report_path.parents:
        raise ValueError("The review report must remain outside both model directories")
    load_production_model(source)
    source_hash = sha256_file(source / "manifest.json")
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
        for relative, expected in manifest["sha256"].items():
            if sha256_file(staging / relative) != expected:
                raise RuntimeError(f"EPS review changes a trained artifact: {relative}")
        load_production_model(staging)
    report = {
        "source_manifest_sha256": source_hash,
        "output_manifest_sha256": sha256_file(output / "manifest.json"),
        "source_eps": previous_eps,
        "selected_eps": eps,
        "selected_cluster_model": config["cluster_model"],
        "release_version": manifest["release_version"],
        "review_note": review_note,
        "gate_cutoffs": list(gate_cutoffs) if gate_cutoffs is not None else None,
        "cleared_provisional_cutoffs_marker": cleared_provisional_cutoffs,
        "model_output": str(output),
        "unchanged_artifacts": sorted(
            set(manifest["sha256"])
            - {"clusterer.json"}
            - ({COMPLETE_MANIFEST_FILES["incremental_linker_metadata"]} if gate_cutoffs is not None else set())
        ),
    }
    write_fresh_json(report_path, report)
    return report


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
    parser.add_argument("--release-version", help="Version of a model that differs from its source only in linkage")
    parser.add_argument(
        "--gate-cutoffs",
        type=float,
        nargs=2,
        metavar=("T_FULL", "T_INIT"),
        help="Reviewed ranker-probability gate cutoffs for full-name and initial-only queries.",
    )
    parser.add_argument("--review-note", required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args(argv)
    report = apply_reviewed_eps(
        args.source_model,
        args.output_model,
        args.eps,
        args.review_note,
        args.output_report,
        close_pair=(args.close_pair[0], args.close_pair[1]) if args.close_pair else None,
        release_version=args.release_version,
        gate_cutoffs=(args.gate_cutoffs[0], args.gate_cutoffs[1]) if args.gate_cutoffs else None,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
