"""Draw and score the private anchor-mention benchmark (SPEC_v2).

Each block contributes up to six stratified anchors. An anchor's pool is the union of every
compared system's cluster without the anchor and its frozen 1.4 neighbors ``N_det``. A member
enters when its permanent hash uniform falls below its inclusion probability. Weighted anchor
precision, recall against that pool and unhappiness are averaged per block, then equally over
blocks within each size band and equally over bands. Inference is conditional on this design.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd

DRAW_SEED = 20261223
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_DRAWS = 10_000
ANCHORS_PER_BLOCK = 6
MEMBER_CAP = 15
STRATA = ("initial_only", "full_name_only", "full_name+affil")
BANDS = ("<=1000", "1001-6000", "6001-15000", ">15000")
METRICS = ("P", "R", "U")
SCENARIOS = ("primary", "all_same", "all_different")
VERDICTS = ("same", "different", "uncertain")
# Development pins exposed through policy/training14.parquet. Dev reports also exclude them by name.
TRAINING14_EXPOSED = frozenset({"h wang", "s lee", "s park", "j smith", "a khan", "s gupta", "s feldman"})
PairKey = tuple[str, str, str]


def hash_int(*parts: object) -> int:
    """Read SHA-256 of a compact UTF-8 JSON array as a big-endian integer."""
    text = json.dumps(list(parts), ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big")


def size_band(signatures: int) -> str:
    return BANDS[sum(signatures > n for n in (1000, 6000, 15000))]


def stratum(first: str | None, middle: str | None, affiliations: Iterable[str | None]) -> str:
    """Classify a mention: no two adjacent letters in its given names, else by any nonblank affiliation."""
    names = unicodedata.normalize("NFKC", f"{first or ''} {middle or ''}")
    if not any(a.isalpha() and b.isalpha() for a, b in zip(names, names[1:], strict=False)):
        return "initial_only"
    return "full_name+affil" if any(a and a.strip() for a in affiliations) else "full_name_only"


def allocate(sizes: Sequence[int], anchors: int = ANCHORS_PER_BLOCK) -> list[int]:
    """Largest-remainder quotas with at least one anchor per nonempty stratum and ties in stratum order."""
    total = sum(sizes)
    n = min(anchors, total)
    quota = [Fraction(n * size, total) if total else Fraction(0) for size in sizes]
    counts = [max(1, math.floor(q)) if size else 0 for q, size in zip(quota, sizes, strict=True)]
    while (gap := n - sum(counts)) != 0:
        if gap > 0:
            open_strata = [k for k, size in enumerate(sizes) if counts[k] < size]
            k = max(open_strata, key=lambda k: (quota[k] - counts[k], -k))
            counts[k] += 1
        else:
            k = max((k for k in range(len(sizes)) if counts[k] > 1), key=lambda k: (counts[k] - quota[k], -k))
            counts[k] -= 1
    return counts


def kish(sizes: Sequence[int], counts: Sequence[int]) -> float:
    """Kish effective anchor count N^2 / sum(H^2 / h) over nonempty strata."""
    return float(Fraction(sum(sizes) ** 2) / sum(Fraction(H * H, h) for H, h in zip(sizes, counts, strict=True) if H))


@dataclass(frozen=True, slots=True)
class Anchor:
    stratum: str
    stratum_size: int
    quota: int
    rank: int

    @property
    def p(self) -> Fraction:
        return Fraction(self.quota, self.stratum_size)


def draw_anchors(
    block: str, strata: Mapping[str, str], *, role: str, snapshot: str, seed: int = DRAW_SEED
) -> dict[str, Anchor]:
    """Draw each stratum's quota by ascending SHA-256 rank with signature-ID tie-break."""
    if not set(strata.values()) <= set(STRATA):
        raise ValueError(f"Unknown anchor stratum in {block!r}")
    members = {k: [sid for sid, s in strata.items() if s == k] for k in STRATA}
    anchors = {}
    for k, quota in zip(STRATA, allocate([len(members[k]) for k in STRATA]), strict=True):
        ranked = sorted((hash_int(seed, snapshot, "anchor", role, block, k, sid), sid) for sid in members[k])
        for rank, sid in ranked[:quota]:
            anchors[sid] = Anchor(k, len(members[k]), quota, rank)
    return anchors


@dataclass(frozen=True, eq=False)
class Block:
    """One block's frozen comparison set.

    Attributes:
        name: Normalized block key.
        origin: Surname-origin proxy.
        anchors: Drawn anchors by signature ID.
        partitions: Each system's cluster label for every eligible signature, 1.4 included.
        detected: ``N_det`` for each anchor, excluding the anchor.
        gold_orcid: Anchors with a Gold ORCID, for descriptive slices only.
    """

    name: str
    origin: str
    anchors: Mapping[str, Anchor]
    partitions: Mapping[str, Mapping[str, Any]]
    detected: Mapping[str, frozenset[str]]
    gold_orcid: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        universes = {frozenset(partition) for partition in self.partitions.values()}
        if len(universes) != 1:
            raise ValueError(f"Every prediction of {self.name!r} must cover the same signatures")
        universe = universes.pop()
        if not self.anchors.keys() <= universe or any(
            m not in self.anchors or m in pool or not pool <= universe for m, pool in self.detected.items()
        ):
            raise ValueError(f"Anchors and N_det of {self.name!r} must be eligible signatures")
        if sum((1 / a.p for a in self.anchors.values()), Fraction(0)) != len(universe):
            raise ValueError(f"Anchor probabilities of {self.name!r} do not sum to its {len(universe)} signatures")

    @property
    def size(self) -> int:
        return len(next(iter(self.partitions.values())))


def pair_key(block: str, a: str, b: str) -> PairKey:
    low, high = sorted((a, b))
    return block, low, high


def resolve_verdicts(answers: Iterable[tuple[str, str, str, str]]) -> dict[PairKey, str]:
    """Share one verdict per unordered pair. Conflicting decisive answers become uncertain."""
    seen: dict[PairKey, set[str]] = defaultdict(set)
    for block, a, b, answer in answers:
        if answer not in VERDICTS:
            raise ValueError(f"Unknown verdict {answer!r}")
        seen[pair_key(block, a, b)].add(answer)
    resolved = {}
    for key, given in seen.items():
        decisive = given - {"uncertain"}
        resolved[key] = decisive.pop() if len(decisive) == 1 else "uncertain"
    return resolved


def _clusters(block: Block) -> dict[str, dict[Any, set[str]]]:
    clusters: dict[str, dict[Any, set[str]]] = {}
    for system, partition in block.partitions.items():
        clusters[system] = defaultdict(set)
        for sid, label in partition.items():
            clusters[system][label].add(sid)
    return clusters


def inclusion(block: Block, anchor: str, clusters: Mapping[str, Mapping[Any, set[str]]]) -> dict[str, Fraction]:
    """pi(m, j): one on N_det(m), else the largest min(1, 15 / |P_s(m)|) over systems holding j."""
    pi = dict.fromkeys(block.detected.get(anchor, ()), Fraction(1))
    for system, partition in block.partitions.items():
        peers = clusters[system][partition[anchor]] - {anchor}
        cap = min(Fraction(1), Fraction(MEMBER_CAP, max(len(peers), 1)))
        for j in peers:
            pi[j] = max(pi.get(j, Fraction(0)), cap)
    return pi


def activated(block: str, anchor: str, member: str, pi: Fraction, *, snapshot: str, seed: int = DRAW_SEED) -> bool:
    """Compare the permanent uniform u(m, j) = hash / 2^256 with pi as exact rationals."""
    return hash_int(seed, snapshot, "member", block, anchor, member) * pi.denominator < pi.numerator << 256


def _sampled(
    block: Block, anchor: str, clusters: Mapping[str, Mapping[Any, set[str]]], *, snapshot: str, seed: int
) -> list[tuple[str, float]]:
    return [
        (j, float(1 / pi))
        for j, pi in sorted(inclusion(block, anchor, clusters).items())
        if activated(block.name, anchor, j, pi, snapshot=snapshot, seed=seed)
    ]


def find_missing_judgments(
    blocks: Iterable[Block], verdicts: Mapping[PairKey, str], *, snapshot: str, seed: int = DRAW_SEED
) -> set[PairKey]:
    """Return the unordered pairs the current comparison set activates that have no shared verdict yet."""
    missing = set()
    for block in blocks:
        clusters = _clusters(block)
        for m in block.anchors:
            for j, _ in _sampled(block, m, clusters, snapshot=snapshot, seed=seed):
                if (key := pair_key(block.name, m, j)) not in verdicts:
                    missing.add(key)
    return missing


def score_systems(
    blocks: Iterable[Block], verdicts: Mapping[PairKey, str], *, snapshot: str, seed: int = DRAW_SEED
) -> pd.DataFrame:
    """Score every anchor for every system under the primary analysis and both uncertainty scenarios.

    The primary analysis drops uncertain pairs for all systems. Each scenario sets every uncertain
    pair to the same truth for all systems and directions. Self counts once in T, A and D.

    Raises:
        ValueError: An activated pair has no verdict. Judge it before scoring.
    """
    block_list = list(blocks)
    system_sets = {frozenset(block.partitions) for block in block_list}
    if len(system_sets) > 1:
        raise ValueError("Every block must carry predictions for the exact same set of systems")
    rows = []
    for block in block_list:
        clusters = _clusters(block)
        for m, anchor in sorted(block.anchors.items()):
            judged = []
            for j, w in _sampled(block, m, clusters, snapshot=snapshot, seed=seed):
                if (verdict := verdicts.get(pair_key(block.name, m, j))) not in VERDICTS:
                    raise ValueError(f"Missing judgment for {block.name!r} ({m}, {j}). Complete the draw first")
                judged.append((j, w, verdict))
            context = {
                "block": block.name,
                "band": size_band(block.size),
                "origin": block.origin,
                "anchor": m,
                "stratum": anchor.stratum,
                "gold_orcid": m in block.gold_orcid,
                "p": float(anchor.p),
                "size": block.size,
                "pairs": len(judged),
                "uncertain": sum(v == "uncertain" for _, _, v in judged),
                "mass": sum(w for _, w, _ in judged),
                "uncertain_mass": sum(w for _, w, v in judged if v == "uncertain"),
            }
            for scenario in SCENARIOS:
                for system, partition in block.partitions.items():
                    t = a = d = 1.0
                    for j, w, verdict in judged:
                        if verdict == "uncertain" and scenario == "primary":
                            continue
                        same = scenario == "all_same" if verdict == "uncertain" else verdict == "same"
                        member = partition[j] == partition[m]
                        t += w * same
                        a += w * (same and member)
                        d += w * member
                    precision, recall = a / d, a / t
                    rows.append(
                        {
                            **context,
                            "scenario": scenario,
                            "system": system,
                            "P": precision,
                            "R": recall,
                            "U": 1.5 * (1 - precision) + (1 - recall),
                        }
                    )
    return pd.DataFrame(rows)


def _block_means(scores: pd.DataFrame, *, domain: bool = False) -> pd.DataFrame:
    """Per scenario, system and block: sum X/p over N_block, or over sum 1/p within an anchor domain."""
    weighted = scores[list(METRICS)].div(scores["p"], axis=0).assign(inverse_p=1 / scores["p"])
    keys = [scores["scenario"], scores["system"], scores["block"]]
    sums = weighted.groupby(keys).sum()
    denominator = sums.pop("inverse_p") if domain else scores.groupby(keys)["size"].first()
    return sums.div(denominator, axis=0)


def _bands(scores: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(zip(scores["block"], scores["band"], strict=True)))


def _overall(values: pd.Series, bands: pd.Series) -> float:
    """Weight blocks equally within each size band and the bands equally."""
    return float(values.groupby(bands.reindex(values.index)).mean().mean())


def _bootstrap(deltas: pd.DataFrame, bands: pd.Series, *, draws: int, seed: int) -> np.ndarray:
    """Resample each band's blocks with replacement to its own count, keeping all columns paired."""
    rng = np.random.default_rng(seed)
    band_of = bands.reindex(deltas.index)
    replicates = []
    for band in BANDS:
        values = deltas[band_of == band].sort_index().to_numpy()
        if len(values):
            replicates.append(values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1))
    return np.mean(replicates, axis=0)


def _paired(
    means: pd.DataFrame, bands: pd.Series, contender: str, incumbent: str, *, draws: int, seed: int
) -> dict[str, Any]:
    """Contender minus incumbent: point, bootstrap SD and percentile 95% interval for P, R and U."""

    def delta(scenario: str) -> pd.DataFrame:
        return means.loc[(scenario, contender)] - means.loc[(scenario, incumbent)]

    primary = delta("primary")[list(METRICS)]
    if primary.isna().any(axis=None):
        raise ValueError(f"Mismatched or missing blocks between {contender!r} and {incumbent!r}")
    replicates = _bootstrap(primary, bands, draws=draws, seed=seed)
    report: dict[str, Any] = {
        metric: {
            "delta": _overall(primary[metric], bands),
            "bootstrap_sd": float(replicates[:, k].std(ddof=1)),
            "ci95": [float(v) for v in np.percentile(replicates[:, k], [2.5, 97.5])],
        }
        for k, metric in enumerate(METRICS)
    }
    report["scenario_delta_u"] = {s: _overall(delta(s)["U"], bands) for s in SCENARIOS[1:]}
    loo = {block: _overall(primary["U"].drop(block), bands) for block in primary.index} if len(primary) > 1 else {}
    report["leave_one_block_out_delta_u"] = loo
    report["blocks"] = len(primary)
    return report


def _abstention(scores: pd.DataFrame) -> dict[str, Any]:
    rows = scores[(scores["scenario"] == "primary") & (scores["system"] == scores["system"].iloc[0])]
    mass = float((rows["mass"] / rows["p"]).sum())
    return {
        "directed_pairs": int(rows["pairs"].sum()),
        "uncertain_pairs": int(rows["uncertain"].sum()),
        "uncertain_weight_share": float((rows["uncertain_mass"] / rows["p"]).sum()) / mass if mass else 0.0,
    }


def cal_select(
    scores: pd.DataFrame,
    *,
    grid: Sequence[str],
    incumbent: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pick the minimum point U on a preregistered (arm, EPS) grid, retaining the incumbent when unsupported.

    Exact ties go to the incumbent, then to grid order. Retain the incumbent when its gap from the
    minimum is within one bootstrap SE of that paired gap or either scenario delta is not negative.
    """
    if incumbent not in grid or len(set(grid)) != len(grid) or not set(grid) <= set(scores["system"]):
        raise ValueError("Use a unique scored grid that includes the incumbent")
    means, bands = _block_means(scores), _bands(scores)
    all_blocks = set(bands.index)
    for system in grid:
        if set(means.loc[("primary", system)].index) != all_blocks:
            raise ValueError(f"System {system!r} is missing from one or more blocks")
    points_metrics = {
        system: {m: _overall(means.loc[("primary", system)][m], bands) for m in METRICS} for system in grid
    }
    points = {system: points_metrics[system]["U"] for system in grid}
    best = min(grid, key=lambda s: (points[s], s != incumbent, grid.index(s)))
    report: dict[str, Any] = {
        "role": "cal_select",
        "incumbent": incumbent,
        "minimum": best,
        "points_u": points,
        "points": points_metrics,
        "abstention": _abstention(scores),
    }
    if best == incumbent:
        return {**report, "selected": incumbent, "retained_incumbent": True}
    comparison = _paired(means, bands, best, incumbent, draws=draws, seed=seed)
    retain = -comparison["U"]["delta"] <= comparison["U"]["bootstrap_sd"] or any(
        d >= 0 for d in comparison["scenario_delta_u"].values()
    )
    return {**report, "comparison": comparison, "selected": incumbent if retain else best, "retained_incumbent": retain}


def profile_counts(blocks: Iterable[Block]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for block in blocks:
        for system, partition in block.partitions.items():
            counts[system] += len(set(partition.values()))
    return dict(counts)


def _slices(scores: pd.DataFrame, column: str, systems: Sequence[str]) -> dict[str, Any]:
    """Descriptive point estimates. Anchor attributes use ratio means within each block."""
    primary = scores[scores["scenario"] == "primary"]
    result = {}
    for value, part in primary.groupby(column):
        means, bands = _block_means(part, domain=column in {"stratum", "gold_orcid"}), _bands(part)
        points = {s: {m: _overall(means.loc[("primary", s)][m], bands) for m in METRICS} for s in systems}
        result[str(value)] = {"blocks": int(part["block"].nunique()), **points}
    return result


def dev_eval(
    scores: pd.DataFrame,
    blocks: Iterable[Block],
    *,
    contender: str,
    incumbent: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run the single confirmatory comparison of the locked contender against the incumbent.

    Claim improvement only if the overall paired delta U upper 95% endpoint is below zero and both
    scenario deltas stay negative. The exposure exclusion, slices and profile counts are descriptive.
    """
    means, bands = _block_means(scores), _bands(scores)
    overall = _paired(means, bands, contender, incumbent, draws=draws, seed=seed)
    kept = bands[~bands.index.isin(TRAINING14_EXPOSED)]
    unexposed_means = means[means.index.get_level_values("block").isin(kept.index)]
    unexposed = _paired(unexposed_means, kept, contender, incumbent, draws=draws, seed=seed)
    claim = overall["U"]["ci95"][1] < 0 and all(d < 0 for d in overall["scenario_delta_u"].values())
    points_metrics = {
        system: {m: _overall(means.loc[("primary", system)][m], bands) for m in METRICS}
        for system in (contender, incumbent)
    }
    return {
        "role": "dev_eval",
        "contender": contender,
        "incumbent": incumbent,
        "points": points_metrics,
        "overall": overall,
        "excluding_training14": unexposed,
        "reversal": (overall["U"]["delta"] < 0) != (unexposed["U"]["delta"] < 0),
        "improvement": claim,
        "selected": contender if claim else incumbent,
        "slices": {c: _slices(scores, c, (contender, incumbent)) for c in ("origin", "band", "stratum", "gold_orcid")},
        "profiles": profile_counts(blocks),
        "abstention": _abstention(scores),
    }
