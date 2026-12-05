"""Read and convert the frozen Python reference fixture in ``tests/fixtures/python_reference``.

The fixture holds pair features and hard-constraint values computed by the retired Python
implementation on public benchmark records plus one hand-built block of name-rule edge cases.
Tests rebuild its Arrow conversion with the production converter and compare the Rust values.

The values were generated at commit a11efe26, before the Python featurizer was removed, from
blocks of the 2026-09-24 qian, arnetminer, kisti, pubmed, medline and zbmath raw releases. Real
emails were dropped; embeddings are stored in half precision. Rust matched every value then. The
fixture cannot be regenerated without the removed code; extend it with new hand-built Rust cases.
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from s2and.arrow_tables import write_name_counts_index
from s2and.text import canonical_name_count_keys, canonicalize_name_parts
from scripts.intake.convert_to_arrow import benchmark_dataset_sources, convert_runtime_dataset_to_arrow

REFERENCE_DIR = Path(__file__).parent / "fixtures" / "python_reference"
DATASET_NAME = "ref"
# Distinct from the seed disallow value (1e4) so the source of a hard value stays visible.
LOW = 0.0
HIGH = 12345.0
CONSTRAINT_FLAGS = [
    {
        "dont_merge_cluster_seeds": dont_merge,
        "incremental_dont_use_cluster_seeds": ignore_seeds,
        "suppress_orcid": suppress_orcid,
    }
    for dont_merge in (True, False)
    for ignore_seeds in (False, True)
    for suppress_orcid in (False, True)
]
# (tag, use_orcid_id): ORCID on and off.
VARIANTS = [("orcid", True), ("no_orcid", False)]


def write_reference_name_counts(fixture_dir: Path, output_dir: Path) -> str:
    """Write a name-count index from the fixture's own names, so count features vary."""

    signatures = json.loads((fixture_dir / "signatures.json").read_text(encoding="utf-8"))
    counters: dict[str, Counter[str]] = {
        key: Counter() for key in ("first", "last", "first_last", "last_first_initial")
    }
    for signature in signatures.values():
        if not isinstance(signature, Mapping):
            raise TypeError("bounded signatures must contain object records")
        author_info = signature.get("author_info") or {}
        if not isinstance(author_info, Mapping):
            raise TypeError("bounded signature author_info must be an object")
        keys = canonical_name_count_keys(
            canonicalize_name_parts(
                author_info.get("first"),
                author_info.get("middle"),
                author_info.get("last"),
            )
        )
        for key, value in keys.items():
            if value is not None:
                counters[key][value] += 1
    index_path, _metrics = write_name_counts_index(
        output_dir,
        (
            dict(counters["first"]),
            dict(counters["last"]),
            dict(counters["first_last"]),
            dict(counters["last_first_initial"]),
        ),
    )
    return index_path


def write_reference_source(
    out: Path,
    signatures: dict[str, Any],
    papers: dict[str, Any],
    embeddings: dict[str, np.ndarray],
    seeds: dict[str, dict[str, str]],
    pairs: list[tuple[str, str]],
) -> None:
    """Write the fixture's source records, seeds and pair order."""

    out.mkdir(parents=True, exist_ok=True)
    (out / "signatures.json").write_text(json.dumps(signatures, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (out / "papers.json").write_text(json.dumps(papers, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (out / "seeds.json").write_text(json.dumps(seeds, sort_keys=True), encoding="utf-8")
    (out / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
    ids = sorted(embeddings)
    np.savez_compressed(
        out / "embeddings.npz",
        paper_ids=np.asarray(ids),
        vectors=np.stack([embeddings[paper_id] for paper_id in ids]).astype(np.float16),
    )


def read_reference_source(fixture_dir: Path = REFERENCE_DIR) -> dict[str, Any]:
    """Return the fixture's records, embeddings, seeds and pairs."""

    stored = np.load(fixture_dir / "embeddings.npz")
    return {
        "signatures": json.loads((fixture_dir / "signatures.json").read_text(encoding="utf-8")),
        "papers": json.loads((fixture_dir / "papers.json").read_text(encoding="utf-8")),
        "embeddings": {
            str(paper_id): vector.astype(np.float32)
            for paper_id, vector in zip(stored["paper_ids"], stored["vectors"], strict=True)
        },
        "seeds": json.loads((fixture_dir / "seeds.json").read_text(encoding="utf-8")),
        "pairs": [tuple(pair) for pair in json.loads((fixture_dir / "pairs.json").read_text(encoding="utf-8"))],
    }


def seed_constraints(seeds: dict[str, dict[str, str]]) -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Return (require component per signature, disallow pairs) from the fixture's seed records."""

    parents: dict[str, str] = {}

    def find(signature_id: str) -> str:
        while parents[signature_id] != signature_id:
            parents[signature_id] = parents[parents[signature_id]]
            signature_id = parents[signature_id]
        return signature_id

    disallow: set[tuple[str, str]] = set()
    for left, values in seeds.items():
        for right, kind in values.items():
            if kind == "disallow":
                disallow.add((left, right))
                continue
            for signature_id in (left, right):
                parents.setdefault(signature_id, signature_id)
            parents[find(right)] = find(left)
    roots: dict[str, int] = {}
    require = {signature_id: roots.setdefault(find(signature_id), len(roots)) for signature_id in parents}
    return require, disallow


def convert_reference_arrow(fixture_dir: Path, work_dir: Path, name_counts_path: str | Path) -> Path:
    """Convert the fixture records with the production benchmark converter and return the Arrow directory."""

    source = read_reference_source(fixture_dir)
    source_dir = work_dir / "source" / DATASET_NAME
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / f"{DATASET_NAME}_signatures.json").write_text(
        json.dumps(source["signatures"], ensure_ascii=False), encoding="utf-8"
    )
    (source_dir / f"{DATASET_NAME}_papers.json").write_text(
        json.dumps(source["papers"], ensure_ascii=False), encoding="utf-8"
    )
    with (source_dir / f"{DATASET_NAME}_specter2.pkl").open("wb") as output:
        pickle.dump(source["embeddings"], output, protocol=pickle.HIGHEST_PROTOCOL)
    arrow_root = work_dir / "arrow"
    convert_runtime_dataset_to_arrow(
        redact_emails=False,
        sources=benchmark_dataset_sources(work_dir / "source", DATASET_NAME),
        output_dir=arrow_root / DATASET_NAME,
        root_manifest_dir=arrow_root,
        name_counts_index_root=name_counts_path,
        n_jobs=1,
        overwrite=True,
        skip_name_counts_index=False,
        selected_embedding="specter2",
        validate=True,
    )
    return arrow_root / DATASET_NAME
