"""Enumerate changed profiles and sample changed pairs without expanding their cross-products."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from random import Random
from typing import Any

from scripts.common.block_roles import BANDS, size_band

PAIR_LIMIT = 5000
MIN_FRAGMENT = 20
GOLD_JOIN_LIMIT = 100
GOLD_SPLIT_LIMIT = 1000
# Largest whole profiles per direction that always need an individual review.
MANDATORY_TOP_PROFILES = 10
# Draw key of the event review for the candidate's joins and for its splits.
EVENT_REVIEWS = {"join": "marginal_merges", "split": "marginal_splits"}
EVENTS_PER_BAND = 40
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
            # A join of distinct Gold authors or a large Gold career split needs review below the size threshold.
            gold_limit = GOLD_JOIN_LIMIT if joins else GOLD_SPLIT_LIMIT
            if not profile.flagged and harm < gold_limit:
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


def mandatory_profiles(cases: Sequence[Mapping[str, Any]], *, joins: bool) -> list[int]:
    """Return positions of the profiles a release needs reviewed one by one, in card order.

    These are the MANDATORY_TOP_PROFILES largest by new pairs plus every join profile that joins at
    least GOLD_JOIN_LIMIT pairs of mentions with different Gold ORCIDs and every split profile that
    splits at least GOLD_SPLIT_LIMIT pairs of mentions with the same Gold ORCID. The event review
    and the census cover the rest.
    """
    ranked = sorted(range(len(cases)), key=lambda i: (-cases[i]["new_pairs"], cases[i]["block"], cases[i]["profile"]))
    chosen = set(ranked[:MANDATORY_TOP_PROFILES])
    gold_limit = GOLD_JOIN_LIMIT if joins else GOLD_SPLIT_LIMIT
    chosen.update(i for i, case in enumerate(cases) if case["gold_harm_pairs"] >= gold_limit)
    return sorted(chosen)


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
    """Sample missing-label pairs, then add the event review for each requested direction."""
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
    """Sample up to 40 candidate-only joins or splits per size band, independently of the pair draw.

    An event is one piece set against the largest piece of its changed profile. A profile in k pieces
    gives k - 1 events, so the events count the pieces the candidate added or removed. For a join the
    pieces are the incumbent's and the candidate put them in one cluster. For a split they are the
    candidate's and the incumbent had them in one cluster.
    """
    joined, apart = (candidate, incumbent) if direction == "join" else (incumbent, candidate)
    label = "marginal" if direction == "join" else "marginal_split"
    # Each row is one piece that left or joined a largest piece, with the eligible mentions of both.
    rows: dict[str, list[tuple[str, list[str], list[str]]]] = {band: [] for band in BANDS}
    by_block: Counter[str] = Counter()
    excluded = 0
    for block in sorted(joined):
        band = size_band(len(joined[block]))
        for profile in profiles(block, joined[block], apart[block]):
            target = [s for s in profile.fragments[0] if s in eligible[block]]
            for piece in profile.fragments[1:]:
                queries = [s for s in piece if s in eligible[block]]
                if queries and target:
                    rows[band].append((block, queries, target))
                    by_block[block] += 1
                else:
                    excluded += 1
    rng = Random(f"{label}/{draw['seed']}")
    decisions = draw["decisions"]
    # An event between two single mentions can be the very same blind question as an ordinary pair.
    # Index that answer twice, once with each study's denominator, without asking twice.
    ordinary = {
        (r["block"], r["query_signature_id"], r["targets"]["pair"][0]): i
        for i, r in enumerate(decisions)
        if r["direction"] == direction
    }
    bands = {}
    events = []
    for band, candidates in rows.items():
        chosen = sorted(rng.sample(range(len(candidates)), min(EVENTS_PER_BAND, len(candidates))))
        probability = len(chosen) / len(candidates) if candidates else None
        bands[band] = {"eligible": len(candidates), "drawn": len(chosen), "inclusion_probability": probability}
        for rank in chosen:
            block, queries, target = candidates[rank]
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
                        "stratum": f"{label}/{band}",
                        "inclusion_probability": probability,
                    }
                )
            events.append({"decision": index, "band": band})
    draw[EVENT_REVIEWS[direction]] = {
        "eligible": sum(by_block.values()),
        "by_block": by_block,
        "excluded": excluded,
        "bands": bands,
        "events": events,
    }
