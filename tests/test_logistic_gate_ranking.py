"""Compare native candidate ranking against Python's stable ordering."""

from __future__ import annotations

import numpy as np
import pytest

from s2and.incremental_linking.logistic_gate import ranked_query_rows


@pytest.mark.parametrize("seed", [0, 1, 2, 4])
def test_native_ranking_matches_the_runtime_sort(seed: int) -> None:
    rng = np.random.default_rng(seed)
    row_count = int(rng.integers(1, 400))
    queries = rng.integers(0, max(1, row_count // 3), size=row_count)
    if seed == 4:
        queries = np.asarray([f"query-{q}" for q in queries], dtype=object)
    scores = np.round(rng.random(row_count), int(rng.integers(1, 4)))
    scores[rng.random(row_count) < 0.05] = 0.0
    ranks = rng.integers(-5, 30, size=row_count) + np.round(rng.random(row_count), 1)
    keys = tuple(f"p_{value}" for value in rng.integers(0, 50, size=row_count))
    if seed == 0:
        ranks = None
        keys = None

    grouped: dict[object, list[int]] = {}
    for row, query in enumerate(queries):
        grouped.setdefault(query, []).append(row)
    expected = [
        sorted(
            group,
            key=lambda row: (-scores[row], 0 if ranks is None else int(ranks[row]), "" if keys is None else keys[row]),
        )
        for group in grouped.values()
    ]
    rows = ranked_query_rows(queries, scores, retrieval_ranks=ranks, component_keys=keys)
    assert [group.tolist() for group in rows.groups] == list(grouped.values())
    assert [group.tolist() for group in rows.ranked_groups] == expected
    assert all(group.dtype == np.int64 for group in (*rows.groups, *rows.ranked_groups))
