"""Score blinded, quality-checked decisions with their original sampling weights."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from math import fsum
from typing import Any

import numpy as np

VIEWS = ("full", "initial_only")
POLICIES = ("primary", "wrong", "excluded")
DRAWS = 2000
_MIN_USABLE = 0.975 * DRAWS
# A link costs four times a missed link, so linking pays above 80% correctness.
_TARGET_LOGIT = float(np.log(4))
# Judged support is counted within this score distance of the fitted crossing.
NEAR = 0.10
_SCORE_FLOOR = 1e-6
_MAX_SLOPE = 100.0
Row = dict[str, Any]


def _probability(verdict: str, policy: str) -> float:
    return {"same": 1.0, "different": 0.0, "undecided": 0.5 if policy == "primary" else 0.0}[verdict]


def paired_cost(votes: Mapping[str, str], direction: str, policy: str) -> float | None:
    """Charge one cost per changed decision, including a switch with two targets."""
    if policy == "excluded" and "undecided" in votes.values():
        return None
    p = {arm: _probability(v, policy) for arm, v in votes.items()}
    if direction in {"join", "split"}:
        return (1 if direction == "join" else -1) * (2 - 3 * p["pair"])
    if direction == "candidate":
        return 1 - 1.25 * p["candidate"]
    if direction == "incumbent":
        return 1.25 * p["incumbent"] - 1
    if direction == "switch":
        return p["incumbent"] - p["candidate"]
    raise ValueError(f"Unknown disagreement {direction!r}")


def _resample(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=DRAWS)


def _block_support(weights: np.ndarray, by_block: dict[str, int], rows: list[Row]) -> tuple[int, int]:
    contributing = sorted({by_block[r["block"]] for r in rows})
    return len(contributing), int(np.count_nonzero(weights[:, contributing].sum(axis=1)))


def warn_linker_support(draw: Row) -> None:
    """Check attainable support before dispatch, assuming every sampled change can be resolved."""
    logger = logging.getLogger(__name__)
    for view in VIEWS:
        blocks = sorted(b for b, counts in draw["population"][view].items() if counts.get("decisions"))
        if not blocks:
            logger.warning("The %s linker view has no paired decisions. It cannot establish parity.", view)
            continue
        sample = [row for row in draw["decisions"] if row["view"] == view]
        if not sample:
            if len(blocks) == 1:
                logger.warning("The %s linker view establishes parity on only one block. Check coverage.", view)
            continue
        contributing, usable = _block_support(
            _resample(len(blocks), draw["seed"]), {b: i for i, b in enumerate(blocks)}, sample
        )
        if contributing < 2 or usable < _MIN_USABLE:
            logger.warning(
                "The %s linker sample cannot meet decisive support even if every change is resolved. "
                "Changes occur in %d/%d blocks and %d/%d resamples. Require at least 2 blocks and %d resamples.",
                view,
                contributing,
                len(blocks),
                usable,
                DRAWS,
                _MIN_USABLE,
            )


def _paired(
    counts: dict[str, int],
    rows: list[Row],
    seed: int,
    *,
    agreements: dict[str, int] | None = None,
    binding: tuple[str, ...] = POLICIES,
) -> Row:
    """Estimate cost per 100 decisions. Agreements contribute to the denominator only."""
    blocks = sorted(b for b, n in counts.items() if n)
    by_block = {name: i for i, name in enumerate(blocks)}
    report: Row = {
        "blocks": len(blocks),
        "population": sum(counts.values()),
        "drawn": len(rows),
        "undecided": sum("undecided" in r["votes"].values() for r in rows),
    }
    if not rows:
        parity = agreements is not None and bool(blocks) and all(agreements[b] == counts[b] for b in blocks)
        report.update(outcome="parity" if parity else "unmeasured", supported=parity)
        return report
    weights = _resample(len(blocks), seed)
    # Agreements count toward cost per opportunity, never toward evidence about changes.
    decisive = [r for r in rows if "undecided" not in r["votes"].values()]
    contributing, usable = _block_support(weights, by_block, decisive)
    share = fsum(1 / r["inclusion_probability"] for r in decisive) / fsum(1 / r["inclusion_probability"] for r in rows)
    supported = len(decisive) >= 0.5 * len(rows) and share >= 0.5 and contributing >= 2 and usable >= _MIN_USABLE
    report.update(
        decisive=len(decisive),
        decisive_weight_share=share,
        decisive_blocks=contributing,
        decisive_draws=usable,
        supported=supported,
    )
    estimates: dict[str, Row] = {}
    for policy in POLICIES:
        # A stratum can span blocks. Expand sampled numerator and denominator together
        # so a high-weight undecided decision cannot subtract more than its block contains.
        totals = np.array([[0.0, (agreements or {}).get(b, 0)] for b in blocks])
        excluded = 0
        for row in rows:
            delta = paired_cost(row["votes"], row["direction"], policy)
            i = by_block[row["block"]]
            weight = 1 / row["inclusion_probability"]
            if delta is None:
                excluded += 1
            else:
                totals[i, 0] += weight * delta
                totals[i, 1] += weight
        numerator, denominator = totals.sum(axis=0)
        num, den = (weights @ totals).T
        valid = den > 1e-8
        interval = None
        if supported:
            interval = np.quantile(100 * num[valid] / den[valid], [0.025, 0.975]).tolist()
        estimates[policy] = {
            "delta_per_100": float(100 * numerator / denominator) if denominator > 1e-8 else None,
            "interval95": interval,
            "valid_draws": int(valid.sum()),
            "excluded": excluded,
        }
    primary = estimates["primary"]["interval95"]
    outcome = "unresolved"
    if primary and primary[0] > 0:
        outcome = "worse"
    elif all((bounds := estimates[k]["interval95"]) and bounds[1] < 0 for k in binding):
        outcome = "better"
    return {**report, "outcome": outcome, "estimates": estimates}


# Wrong verdict, largest wrong share and largest 95% upper bound for each event review. The pair cost
# charges a wrong join twice a wrong split, so split events get twice the room.
_EVENT_LIMITS = {"marginal_merges": ("different", 0.15, 0.25), "marginal_splits": ("same", 0.30, 0.50)}
# A size band's own wrong share is held to the looser bound once this many of its events are decided.
# A band has at most 40 events, so the first limit would stop a sound candidate by chance too often.
_MIN_BAND_EVENTS = 20


def _event_review(name: str, design: Row, rows: list[Row], seed: int) -> Row:
    """Estimate the wrong share of all eligible events from the verdicts with a committed, unopposed judge.

    Each event counts once, never by its pairs. Bands are sampled at different rates, so events expand
    by inverse inclusion probability. Whole blocks are resampled for the interval, because the events
    of one block share its mistakes. Too few decided events leave the review inconclusive. A band with
    enough decided events must also keep its own wrong share within the looser bound. A direction with
    no events has nothing to judge and passes.
    """
    wrong_verdict, rate_limit, bound_limit = _EVENT_LIMITS[name]
    blocks = sorted(design["by_block"])
    by_block = {block: i for i, block in enumerate(blocks)}
    totals = np.zeros((len(blocks), 2))
    bands: dict[str, Row] = {
        band: {**cell, "decisive": 0, "wrong": 0, "undecided": 0} for band, cell in design["bands"].items()
    }
    decided: list[Row] = []
    weight_drawn = 0.0
    for event in design["events"]:
        row = rows[event["decision"]]
        band = bands[event["band"]]
        weight = 1 / band["inclusion_probability"]
        weight_drawn += weight
        verdict = row["committed"]["pair"]
        if verdict not in ("same", "different"):
            band["undecided"] += 1
            continue
        wrong = verdict == wrong_verdict
        band["decisive"] += 1
        band["wrong"] += wrong
        totals[by_block[row["block"]]] += weight * wrong, weight
        decided.append(row)
    for band in bands.values():
        band["wrong_rate"] = band["wrong"] / band["decisive"] if band["decisive"] else None
    drawn = len(design["events"])
    numerator, denominator = map(float, totals.sum(axis=0))
    rate = numerator / denominator if denominator else None
    report: Row = {
        "eligible": design["eligible"],
        "drawn": drawn,
        "decisive": len(decided),
        "wrong": sum(band["wrong"] for band in bands.values()),
        "undecided": drawn - len(decided),
        "wrong_rate": rate,
        "interval95": None,
        "bands": bands,
        "supported": False,
        "passed": False,
    }
    if not drawn:
        return {**report, "supported": True, "passed": True}
    if rate is None:
        return report
    resamples = _resample(len(blocks), seed)
    contributing, usable = _block_support(resamples, by_block, decided)
    supported = (
        2 * len(decided) >= drawn and 2 * denominator >= weight_drawn and contributing >= 2 and usable >= _MIN_USABLE
    )
    report.update(decisive_blocks=contributing, decisive_draws=usable, supported=supported)
    if not supported:
        return report
    num, den = (resamples @ totals).T
    valid = den > 1e-8
    interval = np.quantile(num[valid] / den[valid], [0.025, 0.975]).tolist()
    # Giants hold most events, so the pooled share alone could hide a band that fails badly.
    over = sorted(
        name
        for name, band in bands.items()
        if band["decisive"] >= _MIN_BAND_EVENTS and band["wrong_rate"] > bound_limit
    )
    report.update(
        interval95=interval,
        bands_over_limit=over,
        passed=rate <= rate_limit and interval[1] <= bound_limit and not over,
    )
    return report


def _upgrade_comparison(frame: Row, rows: list[Row]) -> Row:
    """Score one independently sampled comparison. Only the two registered 2:1 bounds bind."""
    sample = [{**rows[r["decision"]], **r} for r in frame["sample"]]
    population = frame["population"]
    counts = Counter(population["join"]) + Counter(population["split"])
    result = _paired(dict(counts), sample, frame["seed"], binding=("primary", "excluded"))
    directions = {}
    for direction, win in (("join", "same"), ("split", "different")):
        cases = [r for r in sample if r["direction"] == direction]
        n = sum(population[direction].values())
        if not np.isclose(fsum(1 / r["inclusion_probability"] for r in cases), n):
            raise ValueError("Sample does not expand to the upgrade disagreement population")
        votes = Counter(r["votes"]["pair"] for r in cases)
        decisive = len(cases) - votes["undecided"]
        directions[direction] = {
            "population": n,
            "votes": votes,
            "raw_win_rate": votes[win] / len(cases) if cases else None,
            "decisive_win_rate": votes[win] / decisive if decisive else None,
        }
        if n and not decisive:
            result["outcome"] = "unresolved"
            result["supported"] = False
    largest = max(sorted(counts), key=counts.__getitem__)
    p = np.array([_probability(r["votes"]["pair"], "primary") for r in sample])
    sign = np.array([1 if r["direction"] == "join" else -1 for r in sample])
    weights = np.array([1 / r["inclusion_probability"] for r in sample])

    def mean(w: np.ndarray, cost: int = 2) -> float | None:
        return float(100 * np.average(sign * (cost - (cost + 1) * p), weights=w)) if w.any() else None

    return {
        **result,
        "directions": directions,
        "largest_block": largest,
        "sensitivity_per_100": {
            "block_balanced": mean(weights / [counts[r["block"]] for r in sample]),
            "event_balanced": mean(weights / [r["event_pairs"] for r in sample]),
            "without_largest": mean(weights * [r["block"] != largest for r in sample]),
            "3:1": mean(weights, 3),
            "4:1": mean(weights, 4),
        },
    }


def paired_report(draw: Row, rows: list[Row]) -> Row:
    """Score ordinary diagnostics, upgrade confirmation or paired linker opportunities."""
    if draw["study"] == "upgrade":
        comparisons = {k: _upgrade_comparison(frame, rows) for k, frame in draw["comparisons"].items()}
        outcomes = {r["outcome"] for r in comparisons.values()}
        status = "stop" if "worse" in outcomes else "clear" if outcomes == {"better"} else "hold"
        return {
            "status": status,
            "comparisons": comparisons,
            "shared_reference": draw["shared_reference"],
            "draws": DRAWS,
        }
    population, seed = draw["population"], draw["seed"]
    if draw["study"] == "linker":
        if draw["unpaired"]:
            raise ValueError("Reconcile one-sided captures before scoring")
        output = {}
        for view in VIEWS:
            counts = {b: r["decisions"] for b, r in population[view].items() if r.get("decisions")}
            sample = [r for r in rows if r["view"] == view]
            changed = sum(r.get("decisions", 0) - r.get("agreement", 0) for r in population[view].values())
            if not np.isclose(sum(1 / r["inclusion_probability"] for r in sample), changed):
                raise ValueError("Sample does not expand to the paired disagreement population")
            agreements = {b: r.get("agreement", 0) for b, r in population[view].items()}
            output[view] = _paired(counts, sample, seed, agreements=agreements)
        outcomes = {r["outcome"] for r in output.values()}
        status = "stop" if "worse" in outcomes else "hold" if outcomes & {"unresolved", "unmeasured"} else "clear"
        return {
            "status": status,
            "views": output,
            "draws": DRAWS,
            "linker_supported": all(r["supported"] for r in output.values()),
        }
    events = {name: _event_review(name, draw[name], rows, seed) for name in _EVENT_LIMITS if name in draw}
    rows = [r for r in rows if not r["direction"].startswith("marginal")]
    sections = {}
    for direction in ("join", "split", "overall"):
        sample = [r for r in rows if direction == "overall" or r["direction"] == direction]
        counts = (
            population[direction]
            if direction != "overall"
            else dict(Counter(population["join"]) + Counter(population["split"]))
        )
        if not np.isclose(sum(1 / r["inclusion_probability"] for r in sample), sum(counts.values())):
            raise ValueError("Sample does not expand to the missing-label population")
        sections[direction] = _paired(counts, sample, seed)
    return {
        "status": "investigate" if any(r["outcome"] == "worse" for r in sections.values()) else "diagnostic",
        "missing_gold": sections,
        **events,
        "cells": draw["cells"],
        "draws": DRAWS,
    }


def _platt(x: np.ndarray, y: np.ndarray, freq: np.ndarray) -> tuple[float, float] | None:
    """Fit P(same) = sigmoid(a + b * x) by damped Newton steps. Return None without a finite fit."""
    if not (freq[y == 1].any() and freq[y == 0].any()):
        return None
    design = np.column_stack([np.ones_like(x), x])

    def loss(beta: np.ndarray) -> float:
        z = design @ beta
        return float(freq @ (np.logaddexp(0, z) - y * z))

    beta = np.zeros(2)
    value = loss(beta)
    for _ in range(100):
        p = 0.5 * (1 + np.tanh(0.5 * (design @ beta)))
        curvature = (design * (freq * p * (1 - p))[:, None]).T @ design
        if abs(np.linalg.det(curvature)) < 1e-12:
            return None
        step = np.linalg.solve(curvature, design.T @ (freq * (y - p)))
        while loss(beta + step) > value and np.abs(step).max() > 1e-12:
            step = step / 2
        beta = beta + step
        value = loss(beta)
        # Separated labels have no finite maximum. The slope then grows at every step.
        if not np.isfinite(beta).all() or abs(beta[1]) > _MAX_SLOPE:
            return None
        if np.abs(step).max() < 1e-9:
            return float(beta[0]), float(beta[1])
    return None


def _crossing(fit: tuple[float, float] | None) -> float | None:
    """Return the score at which fitted correctness reaches the 4:1 target."""
    if fit is None or fit[1] <= 0:
        return None
    return float(1 / (1 + np.exp(-(_TARGET_LOGIT - fit[0]) / fit[1])))


def _cutoff(rows: list[Row], design: Row) -> Row:
    """Fit unweighted Platt correctness on every answer with a committed, unopposed judge."""
    verdicts = Counter(r["votes"]["choice"] for r in rows)
    labelled = [r for r in rows if r["votes"]["choice"] in ("same", "different")]
    result: Row = {
        "sampled": len(rows),
        **{k: verdicts[k] for k in ("same", "different", "undecided", "conflict")},
        "cutoff": None,
    }
    if not labelled:
        return {**result, "hold": "no_labels"}
    scores = np.clip([r["score"] for r in labelled], _SCORE_FLOOR, 1 - _SCORE_FLOOR)
    x = np.log(scores / (1 - scores))
    y = np.array([r["votes"]["choice"] == "same" for r in labelled], dtype=float)
    blocks = sorted({r["block"] for r in labelled})
    block_ids = np.array([blocks.index(r["block"]) for r in labelled])
    ones = np.ones(len(labelled))
    fit = _platt(x, y, ones)
    cutoff = _crossing(fit)
    if fit is not None:
        result.update(intercept=fit[0], slope=fit[1])
    if cutoff is None:
        return {**result, "hold": "no_rising_fit"}
    near = np.abs(scores - cutoff) <= NEAR
    result.update(
        estimate=cutoff,
        near_labels=int(near.sum()),
        near_blocks=len(set(block_ids[near].tolist())),
    )
    if not scores.min() <= cutoff <= scores.max():
        return {**result, "hold": "outside_judged_scores"}
    if result["near_labels"] < design["min_near"] or result["near_blocks"] < design["min_blocks"]:
        return {**result, "hold": "thin_support"}
    # These describe how far the estimate could move. None of them selects the cutoff.
    draws = [_crossing(_platt(x, y, freq[block_ids].astype(float))) for freq in _resample(len(blocks), design["seed"])]
    usable = sorted(d for d in draws if d is not None)
    largest = int(np.bincount(block_ids).argmax())
    missing = np.clip(
        [r["score"] for r in rows if r["votes"]["choice"] not in ("same", "different")], _SCORE_FLOOR, 1 - _SCORE_FLOOR
    )
    every_x = np.concatenate([x, np.log(missing / (1 - missing))])
    bounds = {
        name: _crossing(_platt(every_x, np.concatenate([y, np.full(len(missing), value)]), np.ones(len(every_x))))
        for name, value in (("all_same", 1.0), ("all_different", 0.0))
    }
    result.update(
        cutoff=round(cutoff, 3),
        blocks=len(blocks),
        interval95=[usable[int(q * (len(usable) - 1))] for q in (0.025, 0.975)] if usable else None,
        failed_draws=len(draws) - len(usable),
        missing_bounds=bounds,
        largest_block_share=float((block_ids == largest).mean()),
        without_largest_block=_crossing(_platt(x, y, (block_ids != largest).astype(float))),
    )
    return result


def cutoff_report(draw: Row, rows: list[Row]) -> Row:
    """Hold unless both views have a supported correctness crossing."""
    views = {view: _cutoff([r for r in rows if r["view"] == view], draw["design"]) for view in VIEWS}
    cutoffs = {view: fit["cutoff"] for view, fit in views.items()}
    return {
        "status": "ready" if all(v is not None for v in cutoffs.values()) else "hold",
        "views": views,
        "cutoffs": cutoffs,
        "draws": DRAWS,
    }
