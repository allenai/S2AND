"""Block-local scores, pooled EPS selection and paired development comparisons."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from s2and.metrics import author_b3_metrics, author_b3_sums
from s2and.text import canonicalize_name_parts
from scripts.common.block_roles import BANDS, size_band

Score = dict[str, float]
Panel = dict[str, Score]
Fits = dict[int, Panel]
MIXED_WEIGHT = 1.5
UPGRADE_COHORTS = ("<=6000", "6001-15000", ">15000")
UPGRADE_SLICES = ("<=1000", "1001-6000", "6001-15000/East Asian", "6001-15000/Slavic", ">15000")


def first_names(dataset_dir: Path, gold: Mapping[str, str]) -> dict[str, str]:
    """Return canonical, non-initial first names for the same-name false join diagnostic."""
    if not gold:
        return {}
    with pa.memory_map(str(dataset_dir / "signatures.arrow"), "r") as source:
        table = (
            ipc.open_file(source).read_all().select(["signature_id", "author_first", "author_middle", "author_last"])
        )
        names = {}
        for sid, first, middle, last in zip(*(col.to_pylist() for col in table.columns), strict=True):
            if sid in gold:
                name = canonicalize_name_parts(first, middle, last).first
                if any(len(token) > 1 for token in name.split()):
                    names[sid] = name
    return names


def block_score(gold: Mapping[str, str], assignments: Mapping[str, str], names: Mapping[str, str]) -> Score:
    """Count distinct-ORCID collisions in linear time, retaining unlabeled clustering context."""
    sums = author_b3_sums(gold, assignments)
    clusters = Counter(assignments.values())
    sizes: Counter[str] = Counter()
    identities: Counter[tuple[str, str]] = Counter()
    by_name: Counter[tuple[str, str]] = Counter()
    by_author_name: Counter[tuple[str, str, str]] = Counter()
    false_joins = same_name = 0
    for sid, author in gold.items():
        cluster = assignments[sid]
        false_joins += sizes[cluster] - identities[cluster, author]
        sizes[cluster] += 1
        identities[cluster, author] += 1
        if name := names.get(sid):
            same_name += by_name[cluster, name] - by_author_name[cluster, name, author]
            by_name[cluster, name] += 1
            by_author_name[cluster, name, author] += 1
    return sums | {
        "signatures": len(assignments),
        "total_clusters": len(clusters),
        "within_cluster_pairs": sum(n * (n - 1) // 2 for n in clusters.values()),
        "false_joins": false_joins,
        "same_name_false_joins": same_name,
    }


def _loss(score: Score) -> float:
    """Unnormalized contribution in points. An unlabeled block has zero weight."""
    return 100 * (MIXED_WEIGHT * score["log1p_mixed"] + score["log1p_split"])


def pool_scores(scores: Iterable[Score]) -> tuple[Counter[str], Score | None]:
    """Pool block-local contributions before taking rates. Unlabeled blocks still count."""
    sums: Counter[str] = Counter()
    for score in scores:
        sums.update(score)
    metrics = author_b3_metrics(sums, mixed_weight=2.0, log1p_mixed_weight=MIXED_WEIGHT) if sums["authors"] else None
    return sums, metrics


def _levels(scores: Iterable[Score]) -> dict[str, Any]:
    sums, metrics = pool_scores(scores)
    counts = {
        key: int(sums[key])
        for key in (
            "signatures",
            "total_clusters",
            "within_cluster_pairs",
            "mentions",
            "authors",
            "singleton_authors",
            "singleton_swallowed_authors",
            "false_joins",
            "same_name_false_joins",
        )
    }
    if metrics is None:
        return counts | {"u_pts": None}
    return counts | {
        "u_pts": 100 * metrics["log1p_author_unhappiness"],
        "mixing_cost_pts": 100 * MIXED_WEIGHT * metrics["log1p_author_mixed"],
        "splitting_cost_pts": 100 * metrics["log1p_author_split"],
        "singleton_swallowed_rate": metrics["singleton_swallowed_rate"] if sums["singleton_authors"] else None,
        "author_unhappiness_pts": 100 * metrics["author_unhappiness"],
        "b3_with_singletons_f1": metrics["b3_f1"],
    }


def _coverage(panel: Panel) -> dict[str, Any]:
    weights = {key: row["log1p_weight"] for key, row in panel.items() if row["log1p_weight"]}
    total = sum(weights.values())
    return {
        "blocks": len(panel),
        "scored_blocks": len(weights),
        "effective_blocks": total**2 / sum(w**2 for w in weights.values()) if weights else 0,
        "max_weight_share": max(weights.values()) / total if weights else None,
    }


def select_eps(grid: dict[float, Panel], *, draws: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Minimize pooled singleton-inclusive unhappiness, breaking exact ties toward smaller EPS."""
    if draws < 1 or seed < 0:
        raise ValueError("Bootstrap draws must be positive and the seed nonnegative")
    cuts = sorted(grid)
    if len(cuts) < 2:
        raise ValueError("Calibration needs at least two deployable EPS values")
    panel = grid[cuts[0]]
    blocks = sorted(panel)
    weights = np.array([panel[key]["log1p_weight"] for key in blocks])
    if not blocks or np.any(weights <= 0):
        raise ValueError("Every calibration block must have eligible labels")
    losses = np.array([[_loss(grid[eps][block]) for block in blocks] for eps in cuts])
    totals = losses.sum(axis=1)
    best = int(totals.argmin())
    # O(cuts x blocks) re-selections without reclustering. The denominator is common to all cuts.
    omitted = {}
    held_out = None
    stability = None
    if len(blocks) > 1:
        winners = (totals[:, None] - losses).argmin(axis=0)
        omitted = {block: cuts[index] for block, index in zip(blocks, winners, strict=True)}
        held_out = float(losses[winners, np.arange(len(blocks))].sum() / weights.sum())
        # Each draw uses the same blocks at every cut. Resampling only diagnoses the chosen minimum.
        rng = np.random.default_rng(seed)
        n = len(blocks)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        choices = (counts @ losses.T).argmin(axis=1)
        frequencies = np.bincount(choices, minlength=len(cuts))
        stability = {
            "seed": seed,
            "draws": draws,
            "selections": [{"eps": eps, "wins": int(wins)} for eps, wins in zip(cuts, frequencies, strict=True)],
        }
    curve = [{"eps": eps, **_levels(grid[eps].values())} for eps in cuts]
    return {
        **_coverage(panel),
        "selected_eps": cuts[best],
        "boundary_minimum": best in {0, len(cuts) - 1},
        "curve": curve,
        "neighbors": curve[max(0, best - 1) : best + 2],
        "block_weight_share": dict(zip(blocks, (weights / weights.sum()).tolist(), strict=True)),
        "eps_bootstrap": stability,
        "leave_one_block_out_u_pts": held_out,
        "leave_one_block_out_eps": omitted,
        "changed_when_omitted": [block for block, eps in omitted.items() if eps != cuts[best]],
    }


def _paired_estimate(candidate: Fits, reference: Fits, blocks: list[str], *, draws: int, seed: int) -> dict[str, Any]:
    """Bootstrap whole blocks jointly across fit seeds at the frozen cuts."""
    seeds = sorted(candidate)
    weights = np.array([candidate[seeds[0]][block]["log1p_weight"] for block in blocks])
    scored = weights > 0
    if not scored.any():
        return {"delta_u_pts": None, "ci95_pts": None}
    # Keep the block and all its paired fits together, even when one fit reverses direction.
    deltas = np.array([[_loss(candidate[s][b]) - _loss(reference[s][b]) for b in blocks] for s in seeds])
    average = deltas.mean(axis=0)
    fit_effects = deltas.sum(axis=1) / weights.sum()
    result: dict[str, Any] = {
        "delta_u_pts": float(average.sum() / weights.sum()),
        "per_seed_pts": {str(s): float(value) for s, value in zip(seeds, fit_effects, strict=True)},
        "fit_sd_pts": float(fit_effects.std(ddof=1)) if len(seeds) > 1 else None,
        "helped_blocks": int((average < 0).sum()),
        "hurt_blocks": int((average > 0).sum()),
        "sign_reversals": [b for b, col in zip(blocks, deltas.T, strict=True) if col.min() < 0 < col.max()],
        "ci95_pts": None,
    }
    n = int(scored.sum())
    if n >= 2:
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        samples = (counts @ deltas[:, scored].T) / (counts @ weights[scored])[:, None]
        effects = samples.mean(axis=1)
        result["ci95_pts"] = np.quantile(effects, [0.025, 0.975]).tolist()
        result["block_se_pts"] = float(effects.std(ddof=1)) if draws > 1 else None
        result["per_seed_ci95_pts"] = {
            str(s): np.quantile(col, [0.025, 0.975]).tolist() for s, col in zip(seeds, samples.T, strict=True)
        }
        if len(seeds) > 1:
            # Sensitivity only with few fits. Draw each seed for the entire panel, never per block.
            selected = rng.integers(len(seeds), size=samples.shape)
            crossed = np.take_along_axis(samples, selected, axis=1).mean(axis=1)
            result["block_and_seed_sensitivity95_pts"] = np.quantile(crossed, [0.025, 0.975]).tolist()
        loo = (average.sum() - average[scored]) / (weights.sum() - weights[scored])
        result["leave_one_block_out_range_pts"] = [float(loo.min()), float(loo.max())]
    return result


def scope_blocks(panel: Panel, strata: Mapping[str, str] | None = None) -> dict[str, list[str]]:
    """Use full request sizes for cohorts and the frozen surname origin for bulk intersections."""
    scopes = {"pooled": sorted(panel)}
    for block in scopes["pooled"]:
        count = int(panel[block]["signatures"])
        band = size_band(count)
        scopes.setdefault(band, []).append(block)
        if count <= 6000:
            scopes.setdefault("<=6000", []).append(block)
        if band == BANDS[1]:
            scopes.setdefault("1001-6000" if count <= 6000 else "6001-15000", []).append(block)
        if strata and (stratum := strata.get(block)):
            scopes.setdefault(f"stratum/{stratum}", []).append(block)
            if 6000 < count <= 15000:
                origin = stratum.replace("|", "/").rsplit("/", 1)[-1].casefold()
                key = "".join(origin.replace("_", " ").replace("-", " ").split())
                if name := {"eastasian": "East Asian", "slavic": "Slavic"}.get(key):
                    scopes.setdefault(f"6001-15000/{name}", []).append(block)
    return scopes


def compare_fits(
    candidate: Fits,
    reference: Fits,
    *,
    draws: int,
    seed: int,
    strata: Mapping[str, str] | None = None,
    frozen: bool = False,
) -> dict[str, Any]:
    """Report paired effects and per-fit regressions without choosing a winning fit seed."""
    example = next(iter(candidate.values()))
    report = {}
    scopes = scope_blocks(example, strata)
    for scope, blocks in scopes.items():
        by_seed = {}
        for s in sorted(candidate):
            new, old = (_levels(fits[s][b] for b in blocks) for fits in (candidate, reference))
            by_seed[str(s)] = {
                "candidate": new,
                "reference": old,
                "cluster_drift_pct": 100 * (new["total_clusters"] / old["total_clusters"] - 1),
                "over_3pct_drift": abs(new["total_clusters"] - old["total_clusters"]) * 100 > 3 * old["total_clusters"],
                "over_10pct_increase": [
                    key for key in ("false_joins", "same_name_false_joins") if new[key] * 10 > old[key] * 11
                ],
            }
        report[scope] = {
            **_coverage({b: example[b] for b in blocks}),
            **_paired_estimate(candidate, reference, blocks, draws=draws, seed=seed),
            "by_seed": by_seed,
        }
        if frozen:
            section = report[scope]
            section.update(section.pop("by_seed").popitem()[1])
            for key in ("per_seed_pts", "per_seed_ci95_pts", "fit_sd_pts", "sign_reversals"):
                section.pop(key, None)
    spikes = []
    for s, panel in candidate.items():
        for block, row in panel.items():
            prior = reference[s][block]["false_joins"]
            if row["false_joins"] - prior > max(100, prior / 4):
                spikes.append(
                    {"block": block, **({} if frozen else {"seed": s}), "before": prior, "after": row["false_joins"]}
                )
    # Show where apparent improvements come from, even when one block accounts for most of them.
    weight = sum(row["log1p_weight"] for row in example.values())
    contributions = {}
    for block in sorted(example):
        pairs = [(candidate[s][block], reference[s][block]) for s in sorted(candidate)]
        contributions[block] = {
            "signatures": example[block]["signatures"],
            "mentions": example[block]["mentions"],
            "pooled_delta_u_pts": (
                sum(_loss(new) - _loss(old) for new, old in pairs) / (len(pairs) * weight) if weight else None
            ),
            "mean_delta_false_joins": sum(new["false_joins"] - old["false_joins"] for new, old in pairs) / len(pairs),
        }
    required = set(UPGRADE_COHORTS + UPGRADE_SLICES)
    return {
        "scopes": report,
        "unmeasured_upgrade_scopes": sorted(k for k in required if k not in report or not report[k]["scored_blocks"]),
        "false_join_spikes": spikes,
        "block_contributions": contributions,
    }
