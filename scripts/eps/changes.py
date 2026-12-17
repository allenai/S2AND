"""Enumerate changed profiles and sample changed pairs without expanding their cross-products."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from random import Random
from typing import Any

from scripts.common.block_roles import BANDS, size_band

PAIR_LIMIT = 5000
MIN_FRAGMENT = 20
GOLD_JOIN_LIMIT = 100
# Draw key of the event review for each direction in which the cluster count can move.
EVENT_REVIEWS = {"join": "marginal_merges", "split": "marginal_splits"}
Assignments = dict[str, dict[str, str]]


@dataclass(frozen=True)
class Profile:
    """One changed cluster partitioned by the other arm's cluster IDs."""

    block: str
    cluster: str
    fragments: list[list[str]]
    pairs: int

    @property
    def flagged(self) -> bool:
        """A qualifying pair or snowball always has enough non-largest mass."""
        return self.pairs > PAIR_LIMIT and sum(map(len, self.fragments[1:])) >= MIN_FRAGMENT


def profiles(block: str, joined: Mapping[str, str], apart: Mapping[str, str]) -> Iterator[Profile]:
    """Partition by the arm that joined, then split into fragments from the other arm."""
    clusters: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sid in sorted(joined):
        clusters[joined[sid]][apart[sid]].append(sid)
    for cluster, parts in clusters.items():
        if len(parts) > 1:
            fragments = sorted(parts.values(), key=len, reverse=True)
            sizes = list(map(len, fragments))
            yield Profile(block, cluster, fragments, (sum(sizes) ** 2 - sum(n * n for n in sizes)) // 2)


def census(
    joined: Assignments,
    apart: Assignments,
    gold: Mapping[str, Mapping[str, str]],
    top: int,
    *,
    joins: bool,
    shareable_titles: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Keep the event census and group all flagged changes into whole-profile reviews."""
    largest: list[tuple[int, int, dict[str, Any]]] = []
    large: list[dict[str, Any]] = []
    snowballs: list[dict[str, Any]] = []
    reviews: dict[tuple[str, str], dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    sequence = 0
    for block in sorted(joined):
        labels = gold.get(block, {})
        for profile in profiles(block, joined[block], apart[block]):
            counts[block] += profile.pairs
            start = len(large)
            # At most 'top' of the first row can enter an initially empty heap
            # before the floor becomes useful. Never enumerate a giant singleton cross-product.
            for i, left in enumerate(profile.fragments):
                for j in range(i + 1, len(profile.fragments)):
                    right = profile.fragments[j]
                    pairs = len(left) * len(right)
                    flagged = pairs > PAIR_LIMIT and len(right) >= MIN_FRAGMENT
                    if not flagged and len(largest) == top and pairs <= largest[0][0]:
                        break
                    identities = [sorted({labels[s] for s in part if s in labels}) for part in (left, right)]
                    event = {
                        "block": block,
                        "profile": profile.cluster,
                        "fragments": [apart[block][left[0]], apart[block][right[0]]],
                        "fragment_sizes": [len(left), len(right)],
                        "new_pairs": pairs,
                        "flagged": flagged,
                        "distinct_gold_orcids": bool(all(identities) and len(set().union(*identities)) > 1),
                        "gold_orcids": identities,
                        "sample_signature_ids": [left[:3], right[:3]],
                    }
                    if flagged:
                        large.append(event)
                    sequence -= 1
                    item = (pairs, sequence, event)
                    if len(largest) < top:
                        heapq.heappush(largest, item)
                    elif pairs > largest[0][0]:
                        heapq.heapreplace(largest, item)
            # Reuse the ordinary pair counter on just the labeled mentions, including
            # the pieces that did not reach the individual event threshold.
            scored = _Cell()
            if labels:
                scored.add(profile, labels, labels.keys(), include_flagged=True)
            harm = scored.different if joins else scored.same
            # A join of distinct Gold authors needs the same review below the size threshold.
            if not profile.flagged and not (joins and harm >= GOLD_JOIN_LIMIT):
                continue
            pieces = [apart[block][part[0]] for part in profile.fragments]
            sizes = list(map(len, profile.fragments))
            events = large[start:]
            if profile.flagged and not events:
                identities_all = sorted({labels[sid] for part in profile.fragments for sid in part if sid in labels})
                snowballs.append(
                    {
                        "block": block,
                        "profile": profile.cluster,
                        "new_pairs": profile.pairs,
                        "cluster_size": sum(sizes),
                        "fragments": pieces,
                        "fragment_sizes": sizes,
                        "distinct_gold_orcids": len(identities_all) > 1,
                        "gold_orcids": identities_all,
                    }
                )
            listed = {piece for event in events for piece in event["fragments"]}
            reviews[block, profile.cluster] = {
                "block": block,
                "profile": profile.cluster,
                "fragments": pieces,
                "fragment_sizes": sizes,
                "new_pairs": profile.pairs,
                "events": [],
                "unlisted_fragments": len(pieces) - len(listed) if events else 0,
                "unlisted_pairs": profile.pairs - sum(e["new_pairs"] for e in events) if events else 0,
                "gold_harm_pairs": harm,
                "shareable_titles": (
                    [sum(s in shareable_titles[block] for s in part) for part in profile.fragments]
                    if shareable_titles is not None
                    else None
                ),
            }
    for key, rows in (
        ("large_joins" if joins else "large_splits", large),
        ("snowball_merges" if joins else "snowball_splits", snowballs),
    ):
        rows.sort(key=lambda event: -event["new_pairs"])
        for index, event in enumerate(rows):
            reviews[event["block"], event["profile"]]["events"].append(f"{key}/{index}")
    return {
        "top": [item[2] for item in sorted(largest, reverse=True)],
        "large": large,
        "snowballs": snowballs,
        "reviews": sorted(reviews.values(), key=lambda case: (-case["gold_harm_pairs"], -case["new_pairs"])),
        "counts": counts,
    }


@dataclass
class _Cell:
    """Store rectangles of changed pairs as slices of shared signature lists."""

    # Each rectangle is one new fragment times a prefix of preceding fragments.
    rectangles: list[tuple[str, list[str], list[str], int]] = field(default_factory=list)
    same: int = 0
    different: int = 0
    missing: int = 0
    excluded: int = 0
    flagged: int = 0

    def add(
        self, profile: Profile, labels: Mapping[str, str], eligible: Collection[str], *, include_flagged: bool
    ) -> None:
        if profile.flagged:
            self.flagged += profile.pairs
            if not include_flagged:
                return
        prior: list[str] = []
        unknown: list[str] = []
        authors: Counter[str] = Counter()
        included = 0
        for fragment in profile.fragments:
            known = [s for s in fragment if s in eligible and s in labels]
            missing = [s for s in fragment if s in eligible and s not in labels]
            included += len(prior) * (len(known) + len(missing))
            for left, right in ((missing, prior), (known, unknown)):
                if left and right:
                    self.rectangles.append((profile.block, left, right, len(right)))
                    self.missing += len(left) * len(right)
            for sid in known:
                same = authors[labels[sid]]
                self.same += same
                self.different += len(prior) - len(unknown) - same
            authors.update(labels[s] for s in known)
            prior.extend(known)
            prior.extend(missing)
            unknown.extend(missing)
        self.excluded += profile.pairs - included

    def sample(self, rng: Random, quota: int) -> Iterator[tuple[str, str, str]]:
        """Unrank a uniform draw without replacement in the union of disjoint rectangles."""
        ranks = sorted(rng.sample(range(self.missing), min(quota, self.missing)), reverse=True)
        start = 0
        for block, left, right, width in self.rectangles:
            stop = start + len(left) * width
            while ranks and ranks[-1] < stop:
                i, j = divmod(ranks.pop() - start, width)
                yield block, left[i], right[j]
            start = stop


def draw_changes(
    candidate: Assignments,
    incumbent: Assignments,
    gold: Assignments,
    eligible: dict[str, set[str]],
    *,
    seed: int,
    per_cell: int = 50,
    include_flagged: bool = False,
    event_reviews: Collection[str] = (),
) -> dict[str, Any]:
    """Sample missing-label pairs, then add the event review for each direction the cluster count moved."""
    rng = Random(seed)
    cells = {}
    decisions = []
    population: dict[str, dict[str, int]] = {}
    for direction, joined, apart in (("join", candidate, incumbent), ("split", incumbent, candidate)):
        by_band = {band: _Cell() for band in BANDS}
        population[direction] = {}
        for block in sorted(joined):
            cell = by_band[size_band(len(joined[block]))]
            before = cell.missing
            for profile in profiles(block, joined[block], apart[block]):
                cell.add(profile, gold[block], eligible[block], include_flagged=include_flagged)
            population[direction][block] = cell.missing - before
        for band, cell in by_band.items():
            stratum = f"{direction}/{band}"
            sample = list(cell.sample(rng, per_cell))
            probability = len(sample) / cell.missing if cell.missing else None
            sign = 1 if direction == "join" else -1
            cells[stratum] = {
                "same": cell.same,
                "different": cell.different,
                "gold_cost_delta": sign * (2 * cell.different - cell.same),
                "flagged": cell.flagged,
                "excluded": cell.excluded,
                "missing": cell.missing,
                "drawn": len(sample),
                "inclusion_probability": probability,
            }
            for block, left, right in sample:
                decisions.append(
                    {
                        "block": block,
                        "query_signature_id": left,
                        "targets": {"pair": [right]},
                        "direction": direction,
                        "stratum": stratum,
                        "inclusion_probability": probability,
                    }
                )
    draw = {
        "study": "clustering",
        "role": "dev_test",
        "seed": seed,
        "cells": cells,
        "population": population,
        "decisions": decisions,
    }
    for direction in sorted(event_reviews):
        add_event_review(draw, direction, candidate, incumbent, eligible)
    return draw


def add_event_review(
    draw: dict[str, Any],
    direction: str,
    candidate: Assignments,
    incumbent: Assignments,
    eligible: dict[str, set[str]],
) -> None:
    """Sample up to 60 candidate-only fragment joins or splits uniformly, independently of the pair draw.

    A join event is two incumbent pieces that the candidate puts in one cluster. A split event is two
    candidate pieces that the incumbent had in one cluster.
    """
    joined, apart = (candidate, incumbent) if direction == "join" else (incumbent, candidate)
    label = "marginal" if direction == "join" else "marginal_split"
    # Each row represents one smaller piece crossed with a prefix of earlier eligible larger pieces.
    # Count events, not pairs. A snowball of singletons must not materialize a quadratic list.
    rows: list[tuple[str, list[str], list[list[str]], int]] = []
    by_block = Counter()
    excluded = 0
    for block in sorted(joined):
        for profile in profiles(block, joined[block], apart[block]):
            larger: list[list[str]] = []
            for i, piece in enumerate(profile.fragments):
                queries = [s for s in piece if s in eligible[block]]
                width = len(larger) if queries else 0
                excluded += i - width
                if width:
                    rows.append((block, queries, larger, width))
                    by_block[block] += width
                if len(queries) == len(piece):
                    larger.append(piece)
    total = sum(by_block.values())
    n = min(60, total)
    probability = n / total if total else None
    rng = Random(f"{label}/{draw['seed']}")
    ranks = sorted(rng.sample(range(total), n), reverse=True)
    decisions = draw["decisions"]
    # A singleton event can be the very same blind question as an ordinary pair. Index
    # that answer twice, once with each study's denominator, without asking twice.
    ordinary = {
        (r["block"], r["query_signature_id"], r["targets"]["pair"][0]): i
        for i, r in enumerate(decisions)
        if r["direction"] == direction
    }
    indices = []
    start = 0
    for block, queries, targets, width in rows:
        while ranks and ranks[-1] < start + width:
            target = targets[ranks.pop() - start]
            query = rng.choice(queries)
            index = ordinary.get((block, query, target[0])) if len(target) == 1 else None
            if index is None:
                index = len(decisions)
                decisions.append(
                    {
                        "block": block,
                        "query_signature_id": query,
                        "targets": {"pair": target},
                        "shown": {"pair": rng.sample(target, min(len(target), 5))},
                        "direction": label,
                        "stratum": label,
                        "inclusion_probability": probability,
                    }
                )
            indices.append(index)
        start += width
    draw[EVENT_REVIEWS[direction]] = {
        "eligible": total,
        "by_block": by_block,
        "excluded": excluded,
        "inclusion_probability": probability,
        "decision_indices": indices,
    }
