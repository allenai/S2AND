from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from s2and.consts import _PACKAGE_DATA_DIR
from s2and.name_tuple_artifact import load_name_tuple_artifact
from scripts.intake import generate_canonical_name_tuples

pytestmark = pytest.mark.tooling


def test_checked_in_source_reproduces_canonical_name_tuples_byte_exactly(tmp_path: Path) -> None:
    source_path = Path(_PACKAGE_DATA_DIR) / "s2and_unnormalized_filtered_name_tuples.txt"
    expected_path = Path(_PACKAGE_DATA_DIR) / "s2and_name_tuples_canonical.txt"
    regenerated_path = tmp_path / expected_path.name

    generate_canonical_name_tuples.regenerate(str(source_path), str(regenerated_path))

    assert regenerated_path.read_bytes() == expected_path.read_bytes()
    artifact = load_name_tuple_artifact(expected_path)
    assert len(artifact.pairs) == 5163
    assert artifact.data_sha256 == hashlib.sha256(expected_path.read_bytes()).hexdigest()


def test_checked_in_manual_adjudication_matches_promoted_aliases() -> None:
    evidence_path = Path(__file__).resolve().parent / "fixtures" / "name_tuples" / "legacy_adjudication_v1.jsonl.gz"
    records = [json.loads(line) for line in gzip.decompress(evidence_path.read_bytes()).decode("utf-8").splitlines()]
    accepted = {(record["left"], record["right"]) for record in records if record["label"] == "accept"}
    excluded = {(record["left"], record["right"]) for record in records if record["label"] != "accept"}
    artifact = load_name_tuple_artifact(Path(_PACKAGE_DATA_DIR) / "s2and_name_tuples_canonical.txt")

    assert len(records) == 2266
    assert len(accepted) == 1343
    assert len(excluded) == 923
    # The 2026-10-16 alias review removed this accepted pair: the syllables name different people.
    assert accepted - artifact.pairs == {("seong", "seung")}
    assert artifact.pairs.isdisjoint(excluded)


def test_gold_alias_additions_remove_real_first_name_vetoes(tmp_path: Path) -> None:
    """Preserve verified name variants without changes to the constraint policy."""
    from s2and.consts import LARGE_DISTANCE
    from tests.helpers import RustConstraints
    from tests.incremental_test_helpers import _dataset

    packaged = load_name_tuple_artifact(Path(_PACKAGE_DATA_DIR) / "s2and_name_tuples_canonical.txt").pairs
    evidence = Path(__file__).resolve().parent / "fixtures" / "name_tuples"
    cases = (
        ("gold_additions_20261012.csv", 27, [("jeremiah", "jerry"), ("hans juergen", "hans jurgen")]),
        ("model_additions_20261012.csv", 226, [("bernd", "bernhard")]),
    )
    pairs: list[tuple[str, str]] = []
    for filename, expected_count, examples in cases:
        with (evidence / filename).open(encoding="utf-8", newline="") as stream:
            rows = [(row["name_a"], row["name_b"]) for row in csv.DictReader(stream)]
        assert len(rows) == len(set(rows)) == expected_count
        assert set(examples) <= set(rows) <= packaged
        pairs.extend(examples)
    names = [(first.replace(" ", "-"), "", "Smith") for pair in pairs for first in pair]
    dataset = _dataset(names, {})
    dataset.name_tuples = set(packaged) - set(pairs)
    without_additions = RustConstraints(dataset, tmp_path / "without")
    dataset.name_tuples = set(packaged)
    with_additions = RustConstraints(dataset, tmp_path / "with")
    for index in range(len(pairs)):
        left, right = str(2 * index), str(2 * index + 1)
        assert without_additions.values([(left, right), (right, left)]) == [LARGE_DISTANCE, LARGE_DISTANCE]
        assert with_additions.values([(left, right), (right, left)]) == [None, None]


def test_generator_publishes_only_distinct_canonical_aliases(tmp_path: Path) -> None:
    source_path = tmp_path / "source.txt"
    output_path = tmp_path / "aliases.txt"
    source_path.write_text(
        "Alice,Ally\nally,alice\nALICE,ALLY\nAlice,Alice\nAnn,Anna\n',Alice\n",
        encoding="utf-8",
    )
    generate_canonical_name_tuples.regenerate(str(source_path), str(output_path))

    assert load_name_tuple_artifact(output_path).pairs == frozenset({("alice", "ally")})
