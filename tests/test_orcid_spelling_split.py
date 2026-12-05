"""Tests for the ORCID spelling split after the year-gap split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import s2and.corrections.block_corrections as block_corrections
from s2and.corrections.orcid_spelling_split import might_split, split_orcid_spellings
from s2and.data import ANDData
from s2and.featurizer import FeaturizationInfo
from s2and.model import Clusterer
from s2and.model_pairwise import FastCluster
from s2and.pair_codes import quantize_distances
from s2and.runtime import build_runtime_context
from tests.helpers import build_arrow_training_dataset, condensed_from_square
from tests.incremental_test_helpers import _dataset
from tests.model_helpers import constant_distance_classifier

ORCID_A = "0000-0001-2345-6789"
ORCID_B = "0000-0002-1825-0097"
ORCID_C = "0000-0003-1415-9269"

# Mentions 0-3 spell "jaeha", 4-7 "jaehak"; 8 is an initial-only mention.
SIGNATURES = [str(i) for i in range(9)]
NAMES = dict.fromkeys(SIGNATURES[:4], "jaeha") | dict.fromkeys(SIGNATURES[4:8], "jaehak")
ORCIDS = {"0": ORCID_A, "1": ORCID_A, "4": ORCID_B, "5": ORCID_B, "6": ORCID_B}
SHORT, LONG = frozenset(SIGNATURES[:4]), frozenset(SIGNATURES[4:8])


def _codes(loose_to_long: float = 0.1) -> np.ndarray:
    """Return codes of one tight cluster; the initial-only mention sits closer to "jaehak"."""
    square = np.full((9, 9), 0.2)
    square[8, 4:8] = square[4:8, 8] = loose_to_long
    np.fill_diagonal(square, 0.0)
    codes = quantize_distances(condensed_from_square(square), require_hard=False)
    assert codes is not None
    return codes


def _split(names: dict[str, str] = NAMES, orcids: dict[str, str] = ORCIDS, **kwargs: Any) -> set[frozenset[str]]:
    labels = split_orcid_spellings(SIGNATURES, [3] * 9, _codes(), names, orcids, **kwargs)
    groups: dict[int, set[str]] = {}
    for signature_id, label in zip(SIGNATURES, np.asarray(labels).tolist(), strict=True):
        groups.setdefault(label, set()).add(signature_id)
    return {frozenset(group) for group in groups.values()}


WHOLE = {frozenset(SIGNATURES)}
SPLIT = {SHORT, LONG | {"8"}}


def test_split_separates_the_spellings_and_places_other_mentions_by_code() -> None:
    assert _split() == SPLIT


def test_split_keeps_the_largest_part_on_the_original_label() -> None:
    labels = np.asarray(split_orcid_spellings(SIGNATURES, [3] * 9, _codes(), NAMES, ORCIDS)).tolist()
    assert labels[4:] == [3] * 5
    assert labels[:4] == [4] * 4


def test_other_mentions_follow_the_closest_mentions_not_the_part_mean() -> None:
    # Mention 8 is very close to three "jaehak" papers and far from the fourth, as a long,
    # varied career's paper is; it is moderately close to every "jaeha" paper. The whole-part
    # mean would pick "jaeha" (0.25 < 0.275); the closest mentions pick "jaehak".
    square = np.full((9, 9), 0.2)
    square[8, :4] = square[:4, 8] = 0.25
    square[8, 4:7] = square[4:7, 8] = 0.05
    square[8, 7] = square[7, 8] = 0.95
    np.fill_diagonal(square, 0.0)
    codes = quantize_distances(condensed_from_square(square), require_hard=False)
    assert codes is not None
    labels = np.asarray(split_orcid_spellings(SIGNATURES, [3] * 9, codes, NAMES, ORCIDS)).tolist()
    assert labels[8] == labels[4] != labels[0]


def test_a_mention_with_a_part_orcid_follows_that_part() -> None:
    # Codes put mention 8 with "jaehak", but its ORCID is the "jaeha" anchor.
    assert _split(orcids=ORCIDS | {"8": ORCID_A}) == {SHORT | {"8"}, LONG}


@pytest.mark.parametrize(
    "orcids",
    [
        # One ORCID on both spellings: one person who drops a letter.
        dict.fromkeys(["0", "1", "4", "5"], ORCID_A),
        # The short spelling's ORCID is on only one mention.
        {"0": ORCID_A, "4": ORCID_B, "5": ORCID_B},
        # The short spelling carries two ORCIDs.
        {"0": ORCID_A, "1": ORCID_A, "2": ORCID_C, "4": ORCID_B, "5": ORCID_B},
        # No ORCIDs at all.
        {},
    ],
    ids=["same-orcid", "single-mention-anchor", "two-orcids-on-a-spelling", "no-orcids"],
)
def test_split_needs_one_repeated_orcid_per_spelling(orcids: dict[str, str]) -> None:
    assert _split(orcids=orcids) == WHOLE


@pytest.mark.parametrize(
    ("short", "long"),
    [("jaeha", "jaehyun"), ("jaeha", "ajaeha"), ("li", "lin")],
    ids=["two-letters", "leading-letter", "too-short"],
)
def test_split_needs_one_trailing_letter_on_a_long_enough_name(short: str, long: str) -> None:
    names = dict.fromkeys(SIGNATURES[:4], short) | dict.fromkeys(SIGNATURES[4:8], long)
    assert _split(names=names) == WHOLE
    assert not might_split(names, ORCIDS, SIGNATURES)


def test_split_never_separates_a_required_seed_group() -> None:
    assert _split(seed_groups={"2": "P", "7": "P"}) == WHOLE
    # A seed group inside one spelling does not stop the split.
    assert _split(seed_groups={"2": "P", "3": "P"}) == SPLIT


def test_might_split_rules_out_blocks_before_linkage() -> None:
    assert might_split(NAMES, ORCIDS, SIGNATURES)
    # A block that holds only one spelling's mentions cannot split.
    assert not might_split(NAMES, ORCIDS, SIGNATURES[:4])
    same = dict.fromkeys(["0", "4"], ORCID_A)
    assert not might_split(NAMES, same, SIGNATURES)


def _model() -> Clusterer:
    return Clusterer(
        featurizer_info=FeaturizationInfo(features_to_use=["year_diff", "misc_features"]),
        classifier=constant_distance_classifier(0.3, features=6),
        cluster_model=FastCluster(eps=0.5),
        n_jobs=1,
        use_default_constraints_as_supervision=False,
    )


def _lee_dataset(tmp_path: Path) -> ANDData:
    """Four "Jae-Ha Lee", four "Jaehak Lee" and one "J. Lee", converted to Arrow with ORCIDs."""
    dataset = _dataset([("Jae-Ha", "", "Lee")] * 4 + [("Jaehak", "", "Lee")] * 4 + [("J.", "", "Lee")], {})
    for signature_id, orcid in ORCIDS.items():
        dataset.signatures[signature_id] = dataset.signatures[signature_id]._replace(author_info_orcid=orcid)
    return build_arrow_training_dataset(dataset, tmp_path / "arrow")


def _cluster(model: Clusterer, dataset: ANDData) -> set[frozenset[str]]:
    square = np.full((9, 9), 0.3)
    np.fill_diagonal(square, 0.0)
    corrections = block_corrections.corrections_from_dataset(model, {"b": SIGNATURES}, dataset)
    labels = model._cluster_one_block(
        SIGNATURES, condensed_from_square(square), None, dataset, {}, corrections=corrections
    )
    groups: dict[int, set[str]] = {}
    for signature_id, label in zip(SIGNATURES, np.asarray(labels).tolist(), strict=True):
        groups.setdefault(label, set()).add(signature_id)
    return {frozenset(group) for group in groups.values()}


def test_block_clustering_splits_hyphenated_and_joined_spellings(tmp_path: Path) -> None:
    dataset = _lee_dataset(tmp_path)
    corrections = block_corrections.corrections_from_dataset(_model(), {"b": SIGNATURES}, dataset)
    assert corrections is not None
    # "Jae-Ha" joins to "jaeha"; the initial-only mention has no plain given name.
    assert dict(corrections.given_names) == NAMES

    clusters = _cluster(_model(), dataset)
    assert len(clusters) == 2
    assert {cluster - {"8"} for cluster in clusters} == {SHORT, LONG}


def test_altered_profile_pre_split_separates_the_spellings(tmp_path: Path) -> None:
    """A claimed profile that pools both spellings is split before incremental linking."""
    dataset = _lee_dataset(tmp_path)
    dataset.cluster_seeds_require = dict.fromkeys(SIGNATURES, "claimed")
    dataset.cluster_seeds_disallow = set()
    dataset.altered_cluster_signatures = ["0"]

    setup = _model()._build_incremental_seed_setup(
        dataset, {}, runtime_context=build_runtime_context("altered_spelling"), arrow_dataset=dataset.arrow_dataset
    )

    parts = {frozenset(setup.split_members[split]) for split in setup.recluster_map}
    assert set(setup.recluster_map.values()) == {"claimed"}
    assert {part - {"8"} for part in parts} == {SHORT, LONG}


def test_json_dataset_skips_the_spelling_split_alone() -> None:
    """With the repair and the year-gap split off, a JSON-built dataset needs no Arrow facts."""
    model = _model()
    model.name_conflict_repair_max_distance = None
    model.year_gap_split = False
    dataset = _dataset([("Jae-Ha", "", "Lee")] * 4 + [("Jaehak", "", "Lee")] * 4 + [("J.", "", "Lee")], {})
    assert block_corrections.corrections_from_dataset(model, {"b": SIGNATURES}, dataset) is None


@pytest.mark.parametrize("setting", ["orcid_spelling_split", "suppress_orcid"])
def test_block_clustering_keeps_the_cluster_with_the_split_off(setting: str, tmp_path: Path) -> None:
    model = _model()
    setattr(model, setting, setting == "suppress_orcid")
    assert _cluster(model, _lee_dataset(tmp_path)) == WHOLE


def test_transliterated_cyrillic_given_names_follow_canonical_plain_name_contract(tmp_path: Path) -> None:
    """Transliterated multi-letter names (docs/production_inference.md) anchor the spelling split."""
    sids = ["0", "1", "2", "3"]
    dataset = _dataset([("Иван", "", "Petrov")] * 2 + [("Ивана", "", "Petrov")] * 2, {})
    for sid, orcid in (("0", ORCID_A), ("1", ORCID_A), ("2", ORCID_B), ("3", ORCID_B)):
        dataset.signatures[sid] = dataset.signatures[sid]._replace(author_info_orcid=orcid)
    arrow_dataset = build_arrow_training_dataset(dataset, tmp_path / "arrow")
    corrections = block_corrections.corrections_from_dataset(_model(), {"b": sids}, arrow_dataset)
    assert corrections is not None
    assert dict(corrections.given_names) == {"0": "ivan", "1": "ivan", "2": "ivana", "3": "ivana"}
