"""ORCID spelling split: separate two full given names that one trailing letter and two ORCIDs divide.

The name rules accept a full given name as a prefix of another, so "Jaeha" and "Jaehak" Lee
may share a cluster. In one field the pair model then often merges two people. The prefix
rule is right for most such pairs: a dropped letter is a common typo or romanization variant.
Two ORCIDs alone are not enough either, as one person may hold two. Together they are:
the step splits a cluster when two of its plain given names differ by one trailing letter
and each spelling's mentions carry their own ORCID, the same one on every mention of that
spelling that has one, seen on at least two of them.

Evidence (2026-12-02): on the production route (contract-4 model, subblocks of 15,000), 59
blocks with 1.6M mentions gave 25 splits, 18 of them in ``j lee``. Blind judges, shown papers
but not ORCIDs, found different people across the spellings in every one. Of 34,000 judged
same-person pairs, the split cuts 171 in one Klein cluster (one initial-only 1994 paper; 672
under whole-part-mean placement, before the closest-mentions rule below) and 36 in one Ren
cluster (a duplicate record). The labeled benchmarks carry no ORCIDs, so they cannot test it.
No reviewed split was a same-name variant such as Sara/Sarah.

A plain given name has no middle name and only words of two or more ASCII letters, joined:
"Jae-Ha" and "Jaeha" are both "jaeha" (``RustFeaturizer.plain_given_names``). Each spelling
of a qualifying pair becomes one part. Other mentions of the cluster (initials, middle names,
other spellings) move as groups: mentions that share an ORCID or a required seed group stay
together, a group that shares one with a part joins it, and any other group joins the part
whose three closest mentions have the lowest mean pair code. A group that ties two parts together, such as a required
seed group, keeps the cluster whole.

The step only splits, so no other cluster changes. It runs after the year-gap split
(``s2and.corrections.block_corrections``), so the name-conflict repair cannot undo it.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from s2and.pair_codes import code_tiles

logger = logging.getLogger("s2and")

# An ORCID anchors a spelling only when this many of the spelling's mentions carry it.
MIN_ANCHOR_MENTIONS = 2
# Other mentions join the part whose this-many closest mentions have the lowest mean code.
PLACEMENT_NEIGHBORS = 3
# Shortest plain given name the split reads; "li" and "lin" are too common to tell apart.
MIN_NAME_LENGTH = 3


def _anchor(mentions: Sequence[str], orcids: Mapping[str, str]) -> str | None:
    """Return the one ORCID on a spelling's mentions, when it is on at least two and no other is."""
    seen = Counter(orcids[s] for s in mentions if s in orcids)
    if len(seen) != 1:
        return None
    ((orcid, count),) = seen.items()
    return orcid if count >= MIN_ANCHOR_MENTIONS else None


def _split_spellings(by_name: Mapping[str, Sequence[str]], orcids: Mapping[str, str]) -> list[str]:
    """Return the spellings of qualifying pairs, sorted; empty when none qualifies."""
    anchors = {name: _anchor(mentions, orcids) for name, mentions in by_name.items()}
    split: set[str] = set()
    for long_name, long_anchor in anchors.items():
        short_name = long_name[:-1]
        short_anchor = anchors.get(short_name)
        if len(short_name) >= MIN_NAME_LENGTH and long_anchor and short_anchor and long_anchor != short_anchor:
            split.update((short_name, long_name))
    return sorted(split)


def might_split(given_names: Mapping[str, str], orcids: Mapping[str, str], block_signatures: Sequence[str]) -> bool:
    """Return whether some cluster of a block could split: a qualifying pair over the whole block.

    A cluster's spellings hold a subset of the block's mentions, so this only rules blocks out.
    It runs before linkage, to skip the pair-code copy for blocks that cannot split.
    """
    if not orcids or not given_names:
        return False
    names: dict[str, set[str]] = {}
    for signature_id in block_signatures:
        if signature_id in orcids and signature_id in given_names:
            names.setdefault(given_names[signature_id], set()).add(orcids[signature_id])
    for name, seen in names.items():
        other = names.get(name[:-1])
        if len(name) > MIN_NAME_LENGTH and other and (len(seen) > 1 or len(other) > 1 or seen != other):
            return True
    return False


def _closest_codes_mean(codes: np.ndarray, block_width: int, rows: np.ndarray, cols: np.ndarray) -> float:
    """Return the mean of the ``PLACEMENT_NEIGHBORS`` smallest codes between two disjoint groups.

    The mean over a whole part would favor a small, narrow part over a long, varied career: in
    a reviewed Klein cluster it sent 4 of Christian's general-relativity papers, signed with an
    initial, to Christiane's 17 GR papers instead of his own few GR papers among 168.
    """
    values = np.concatenate([tile.ravel() for _, tile in code_tiles(codes, block_width, rows, cols)])
    k = min(PLACEMENT_NEIGHBORS, len(values))
    return float(np.partition(values, k - 1)[:k].mean(dtype=np.float64))


def _parts(
    members: Sequence[int],
    block_signatures: Sequence[str],
    codes: np.ndarray,
    given_names: Mapping[str, str],
    orcids: Mapping[str, str],
    seed_groups: Mapping[str, object],
) -> list[list[int]] | None:
    """Return the parts of one cluster as block positions, or None when it stays whole."""
    by_name: dict[str, list[str]] = {}
    for m in members:
        signature_id = block_signatures[m]
        if signature_id in given_names:
            by_name.setdefault(given_names[signature_id], []).append(signature_id)
    spellings = _split_spellings(by_name, orcids)
    if not spellings:
        return None
    part_of = {name: index for index, name in enumerate(spellings)}
    # Nodes: parts first, then the other mentions. Two nodes that share a key are joined.
    seeded: list[list[int]] = [[] for _ in spellings]
    loose: list[int] = []
    for m in members:
        name = given_names.get(block_signatures[m])
        if name in part_of:
            seeded[part_of[name]].append(m)
        else:
            loose.append(m)
    node_mentions = [*seeded, *([m] for m in loose)]
    parent = list(range(len(node_mentions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_node: dict[tuple[str, object], int] = {}
    for node, mentions in enumerate(node_mentions):
        for m in mentions:
            signature_id = block_signatures[m]
            keys = []
            if signature_id in orcids:
                keys.append(("orcid", orcids[signature_id]))
            if signature_id in seed_groups:
                keys.append(("seed", seed_groups[signature_id]))
            for key in keys:
                other = first_node.setdefault(key, node)
                if find(other) != find(node):
                    parent[find(node)] = find(other)
    roots = {find(i) for i in range(len(spellings))}
    if len(roots) == 1:
        return None
    parts: dict[int, list[int]] = {root: [] for root in roots}
    groups: dict[int, list[int]] = {}
    for node, mentions in enumerate(node_mentions):
        root = find(node)
        (parts[root] if root in parts else groups.setdefault(root, [])).extend(mentions)
    # Largest part first, so a placement tie keeps a mention with the bigger part.
    new_parts = sorted(parts.values(), key=len, reverse=True)
    width = len(block_signatures)
    part_arrays = [np.asarray(part, dtype=np.int64) for part in new_parts]
    for group in groups.values():
        # Impossible pairs count as code 255, so a name conflict pushes the group away.
        rows = np.asarray(group, dtype=np.int64)
        closeness = [_closest_codes_mean(codes, width, rows, part) for part in part_arrays]
        new_parts[int(np.argmin(closeness))].extend(group)
    return new_parts


def split_orcid_spellings(
    block_signatures: Sequence[str],
    labels: np.ndarray | Sequence[int],
    codes: np.ndarray,
    given_names: Mapping[str, str],
    orcids: Mapping[str, str],
    *,
    seed_groups: Mapping[str, object] | None = None,
    block_key: str = "",
) -> np.ndarray | Sequence[int]:
    """Split each cluster whose plain given names one trailing letter and two ORCIDs divide.

    Args:
        block_signatures: Signature ids in matrix order.
        labels: Cluster label per signature.
        codes: One-byte condensed pair codes from ``s2and.pair_codes.quantize_distances``.
        given_names: Plain given name per signature id (``RustFeaturizer.plain_given_names``).
        orcids: ORCID per signature id.
        seed_groups: Required seed group per signature id; the split never separates one.
        block_key: Block name for the log.

    Returns:
        ``labels`` unchanged when nothing splits, else new labels. The largest part of a split
        cluster keeps its label; the other parts get new labels.
    """
    clusters: dict[int, list[int]] = {}
    for position, label in enumerate(np.asarray(labels).tolist()):
        clusters.setdefault(int(label), []).append(position)
    new_labels: np.ndarray | None = None
    next_label = max(clusters, default=-1) + 1
    for members in clusters.values():
        if sum(block_signatures[m] in orcids for m in members) < 2 * MIN_ANCHOR_MENTIONS:
            continue
        parts = _parts(members, block_signatures, codes, given_names, orcids, seed_groups or {})
        if parts is None:
            continue
        if new_labels is None:
            new_labels = np.array(labels, dtype=np.int64, copy=True)
        parts.sort(key=len, reverse=True)
        for part in parts[1:]:
            new_labels[part] = next_label
            next_label += 1
        names = [
            sorted({given_names[block_signatures[m]] for m in part if block_signatures[m] in given_names})
            for part in parts
        ]
        logger.info(
            "ORCID spelling split in block %s: cluster of %d split into parts of %s mentions (names %s)",
            block_key,
            len(members),
            [len(part) for part in parts],
            names,
        )
    return labels if new_labels is None else new_labels
