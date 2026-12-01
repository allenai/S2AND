"""Gate the prepared pairwise populations without drawing new splits."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import ijson

from s2and.incremental_linking.contracts import canonical_json_digest
from s2and.production_training_contract import BENCHMARK_PERMISSIONS_NAME, block_membership_sha256
from scripts.common.plan_datasets import (
    POPULATION_CORRECTIONS_NAME,
    benchmark_source_digests,
    load_population_corrections,
)
from scripts.common.unknown_signatures import resolve_unknown_signature_sidecar
from scripts.intake.gate_public_snapshot import gate_public_dataset, load_paper_id_set
from scripts.pairwise.prepare_pairwise_inputs import DATASETS, Blocks, development_splits, read, write


def _gate_directory(
    source: Path,
    destination: Path,
    allowed: Collection[str],
    abstract_allowed: Collection[str],
) -> dict[str, Any]:
    name = source.name
    clusters = source / f"{name}_clusters.json"
    return gate_public_dataset(
        dataset_name=name,
        signatures_json=source / f"{name}_signatures.json",
        papers_json=source / f"{name}_papers.json",
        clusters_json=clusters if clusters.is_file() else None,
        specter_pickle=source / f"{name}_specter2.pkl",
        unknown_signatures_json=resolve_unknown_signature_sidecar(source),
        pair_files=sorted((*source.glob("*_pairs.csv"), *source.glob("*_pairs.json"))),
        output_dir=destination,
        allowed_paper_ids=allowed,
        abstract_allowed_paper_ids=abstract_allowed,
        write_report=False,
    )


def _filter_blocks(blocks: Blocks, signatures: set[str]) -> Blocks:
    return {block: kept for block, members in blocks.items() if (kept := [sid for sid in members if sid in signatures])}


def _development_digest(populations: dict[str, Blocks]) -> str:
    # The model plan excludes external test and reserved incremental signatures from Arrow development.
    return block_membership_sha256(
        populations["train"] | populations["validation"] | populations["unused_internal_test"]
    )


def _gate_benchmark(
    name: str,
    prepared: Path,
    output: Path,
    allowed: frozenset[str],
    abstract_allowed: frozenset[str],
    report: dict[str, Any],
    prior_correction: dict[str, str] | None,
) -> dict[str, str] | None:
    projection = Path("benchmark_source") / name
    counts = _gate_directory(prepared / projection, output / projection, allowed, abstract_allowed)
    with (output / projection / f"{name}_signatures.json").open("rb") as stream:
        signatures = {
            sid: (str(row["paper_id"]), row["author_info"].get("email") is not None)
            for sid, row in ijson.kvitems(stream, "", use_float=True)
        }
    signature_ids = set(signatures)
    canonical = Path("canonical_names") / f"{name}.json"
    names = [row for row in read(prepared / canonical) if row["signature_id"] in signature_ids]
    write(output / canonical, names)
    report["signature_count"] = counts["signatures_after"]
    report["canonical_names"]["rows"] = len(names)
    report["scalar_email_count"] = sum(has_email for _, has_email in signatures.values())
    added = projection / f"{name}_added_signatures.json"
    if (prepared / added).is_file():
        rows = read(prepared / added)
        kept = (
            {sid: row for sid, row in rows.items() if sid in signature_ids}
            if isinstance(rows, dict)
            else [row for row in rows if str(row["signature_id"] if isinstance(row, dict) else row) in signature_ids]
        )
        write(output / added, kept)

    evaluation = Path("heldout") / name
    pairs = [
        row
        for row in read(prepared / evaluation / "test_pairs.json")
        if str(row["signature_id_1"]) in signature_ids and str(row["signature_id_2"]) in signature_ids
    ]
    write(output / evaluation / "test_pairs.json", pairs)
    correction = None
    if "populations" in report:
        identity_path = Path("populations/identities") / f"{name}.json"
        original: dict[str, Blocks] = read(prepared / identity_path)
        populations = {role: _filter_blocks(blocks, signature_ids) for role, blocks in original.items()}
        write(output / identity_path, populations)
        test_blocks = read(prepared / evaluation / "test_blocks.json")
        if test_blocks != original["external_test"]:
            raise ValueError(f"Prepared test blocks differ from the external-test identities: {name}")
        write(output / evaluation / "test_blocks.json", populations["external_test"])
        write(output / "dev_splits" / f"{name}.json", development_splits(populations))
        reserved = populations.get("reserved_incremental", {})
        if reserved:
            write(output / "excluded" / f"{name}.json", sorted(sid for ids in reserved.values() for sid in ids))
        report["unknown_count"] = counts["unknown_signatures_after"]
        report["populations"] = {
            role: {"blocks": len(blocks), "signatures": sum(map(len, blocks.values()))}
            for role, blocks in populations.items()
        }
        report["external_test_pairs"] = len(pairs)
        report["external_pair_labels"] = {str(label): sum(row["label"] == label for row in pairs) for label in (0, 1)}
        if "model_exclusions" in report:
            scope = report["model_exclusions"]
            scope["reserved_paper_ids"] = [pid for pid in scope["reserved_paper_ids"] if pid in allowed]
            scope["reserved_query_paper_ids"] = [pid for pid in scope["reserved_query_paper_ids"] if pid in allowed]
            clusters = read(output / projection / f"{name}_clusters.json")
            scope["reserved_author_ids"] = [cid for cid in scope["reserved_author_ids"] if cid in clusters]
            scope["reserved_block_ids"] = [
                block
                for block in scope["reserved_block_ids"]
                if any(block in blocks for blocks in populations.values())
            ]
            scoped_members = {sid for cid in scope["reserved_author_ids"] for sid in clusters[cid]["signature_ids"]}
            reserved_blocks = set(scope["reserved_block_ids"])
            reserved_papers = set(scope["reserved_paper_ids"])
            scope["excluded_development_signatures"] = report["populations"]["reserved_incremental"]["signatures"]
            scope["scope_in_external_test_signatures"] = sum(
                block in reserved_blocks or sid in scoped_members or signatures[sid][0] in reserved_papers
                for block, members in populations["external_test"].items()
                for sid in members
            )
        original_digest = _development_digest(original)
        corrected_digest = _development_digest(populations)
        if prior_correction is not None and prior_correction["corrected_block_membership_sha256"] != original_digest:
            raise ValueError(f"Prepared development identities differ from prior correction: {name}")
        if original_digest != corrected_digest:
            correction = {
                "original_block_membership_sha256": original_digest,
                "corrected_block_membership_sha256": corrected_digest,
            }
    write(output / projection / "preparation_report.json", report)
    return correction


def _gate_augmentation(source: Path, output: Path, allowed: frozenset[str], abstract_allowed: frozenset[str]) -> None:
    allowed_variants: set[str] = set()
    abstract_allowed_variants: set[str] = set()
    with (source / "augmented_papers.json").open("rb") as stream:
        for paper_id, _ in ijson.kvitems(stream, "", use_float=True):
            dataset, signature_id, origin = paper_id.split("___", 2)
            if dataset not in DATASETS or not signature_id or not origin:
                raise ValueError(f"Invalid augmented paper origin: {paper_id!r}")
            if origin in allowed:
                allowed_variants.add(paper_id)
                if origin in abstract_allowed:
                    abstract_allowed_variants.add(paper_id)
    _gate_directory(source, output, allowed_variants, abstract_allowed_variants)


def gate_prepared_benchmarks(
    prepared_root: Path,
    output_root: Path,
    *,
    allowed_papers: Path,
    abstract_allowed_papers: Path,
) -> None:
    """Write the filtered benchmark populations and any finalized augmentation into a fresh root."""
    prepared = prepared_root.resolve()
    output = output_root.resolve()
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(prepared):
        raise ValueError("Gate output must remain outside the prepared root")
    summary = read(prepared / "population_summary.json")
    datasets = summary["datasets"]
    if not datasets or not set(datasets) <= set(DATASETS):
        raise ValueError(f"Invalid prepared benchmark datasets: {list(datasets)}")
    allowed = load_paper_id_set(allowed_papers)
    abstract_allowed = load_paper_id_set(abstract_allowed_papers)
    prior_corrections = load_population_corrections(prepared)
    corrections = {}
    sources = {}
    output.mkdir(parents=True, exist_ok=False)
    for name, report in datasets.items():
        if correction := _gate_benchmark(
            name, prepared, output, allowed, abstract_allowed, report, prior_corrections.get(name)
        ):
            corrections[name] = correction
        sources[name] = benchmark_source_digests(
            output / "benchmark_source" / name, output / "heldout" / name / "test_pairs.json"
        )
    if (prepared / "augmented").is_dir():
        augmented = output / "augmented"
        _gate_augmentation(prepared / "augmented", augmented, allowed, abstract_allowed)
        sources["augmented"] = benchmark_source_digests(augmented, augmented / "test_pairs.json")
    if corrections:
        write(output / POPULATION_CORRECTIONS_NAME, corrections)
    write(output / "population_summary.json", summary)
    # Request intake hashes the same sorted, normalized paper IDs.
    write(
        output / BENCHMARK_PERMISSIONS_NAME,
        {
            "permission_sha256": {
                "s2ag": canonical_json_digest(sorted(allowed)),
                "abstracts": canonical_json_digest(sorted(abstract_allowed)),
            },
            "dataset_source_sha256": sources,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the post-preparation gate on one pairwise input root."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("prepared-root", "allowed-papers", "abstract-allowed-papers", "output-root"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    gate_prepared_benchmarks(**vars(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
