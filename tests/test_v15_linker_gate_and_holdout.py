from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from s2and.incremental_linking.logistic_gate import load_logistic_gate_config
from s2and.incremental_linking_training.evaluate import (
    _evaluate_logistic_manual_holdout,
    _evaluate_logistic_scored_windows,
)
from s2and.incremental_linking_training.gate import (
    _apply_logistic_gate_predictions,
    _summarize_predictions,
    cutoff_gate_config,
)
from s2and.incremental_linking_training.ranker import _score_query_choices

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize("group_ids,choice_count", [(["g", "g"], 2), ([np.nan, np.nan], 0), ([1, "1"], 2)])
def test_logistic_evaluation_rejects_ambiguous_or_missing_query_ids(group_ids, choice_count) -> None:
    rows = pd.DataFrame(
        {
            "query_group_id": group_ids,
            "dataset": "d",
            "query_view": "full",
            "label": [0, 1],
            "retrieval_rank": [1, 2],
            "candidate_component_key": ["a", "b"],
        }
    )
    scores = np.array([0.85, 0.8])
    gate = load_logistic_gate_config(cutoff_gate_config(0.5, 0.5))
    with pytest.raises(ValueError, match=f"logistic gate query matrix mismatch: 1 != {choice_count}"):
        if group_ids == ["g", "g"]:
            manual = rows.assign(query_case_id=["one", "two"], review_bucket="test").rename(
                columns={"label": "binary_safe_link_target"}
            )
            _evaluate_logistic_manual_holdout(manual, scores, gate)
        else:
            _evaluate_logistic_scored_windows(rows, scores, gate, limits=(2,))


def test_gate_metrics_skip_choices_without_a_judged_candidate() -> None:
    # Frozen production windows label only judged candidates. A query whose chosen candidate
    # was never judged must not count as an abstention error or a correct decision.
    rows = pd.DataFrame(
        {
            "query_group_id": ["unjudged", "unjudged", "positive", "positive", "negative", "negative"],
            "dataset": ["gate"] * 6,
            "query_view": ["full"] * 6,
            "candidate_component_key": ["first", "second"] * 3,
            "retrieval_rank": [1, 2] * 3,
            "label": [0, 0, 0, 1, 0, 0],
            "candidate_gold_scored": [False, True, True, True, True, True],
        }
    )
    choices = _score_query_choices(
        rows, np.array([0.5, 0.4] * 3), query_id_column="query_group_id", include_margin=True
    )
    assert choices["chosen_candidate_gold_scored"].tolist() == [False, True, True]
    metrics = _summarize_predictions(_apply_logistic_gate_predictions(choices, np.array([False, False, False])))
    assert metrics["n_queries"] == 2
    assert metrics["n_negative_queries"] == 1
    assert metrics["accuracy"] == 0.5
