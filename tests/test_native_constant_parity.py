"""Check that Python planner limits match the Rust source."""

import re
from pathlib import Path

from s2and.arrow_inputs import RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS
from s2and.incremental_linking_training.tune import MIN_BATCH_PLAN_LEAVES, MIN_BATCH_PLAN_TREES
from s2and.model_pairwise import MAX_BATCH_PLAN_TOTAL_THRESHOLDS, MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE

REPO_ROOT = Path(__file__).resolve().parents[1]
RUST_SRC = REPO_ROOT / "s2and_rust" / "src"


def _search(pattern: str, source: str) -> re.Match[str]:
    match = re.search(pattern, source)
    assert match is not None, f"Missing Rust source pattern: {pattern}"
    return match


def test_lightgbm_plan_limits_match_rust() -> None:
    batch = (RUST_SRC / "lightgbm_booster" / "fast" / "batch.rs").read_text(encoding="utf-8")
    fast = (RUST_SRC / "lightgbm_booster" / "fast.rs").read_text(encoding="utf-8")
    lanes = int(_search(r"const LANES: usize = ([\d_]+);", batch)[1])
    predicates = _search(r"const MAX_PREDICATES: usize = ([\d_]+)\s*\*\s*([\d_]+)\s*/\s*LANES;", batch)
    max_predicates = int(predicates[1]) * int(predicates[2]) // lanes

    assert MAX_BATCH_PLAN_TOTAL_THRESHOLDS == max_predicates // 2
    assert MAX_FAST_PLAN_THRESHOLDS_PER_FEATURE == int(_search(r"const MAX_KEY_THRESHOLDS: usize = ([\d_]+);", fast)[1])
    assert MIN_BATCH_PLAN_TREES == int(_search(r"model\.trees\.len\(\)\s*<\s*([\d_]+)", batch)[1])
    assert MIN_BATCH_PLAN_LEAVES == int(_search(r"\bmax_leaves\s*<\s*([\d_]+)", batch)[1])


def test_arrow_record_batch_row_limits_match_rust() -> None:
    source = (RUST_SRC / "arrow_dataset.rs").read_text(encoding="utf-8")
    required = _search(r"const REQUIRED_TABLES: [^=]+=\s*\[([^]]*)\];", source)[1]
    specter = _search(r"const SPECTER_TABLE: [^=]+=\s*([^;]+);", source)[1]
    tables = re.findall(r'\(\s*"([^"]+)",\s*"[^"]+",\s*([\d_]+)\s*,?\s*\)', required + specter)

    assert len(tables) == len(RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS)
    assert {name: int(max_rows) for name, max_rows in tables} == RAW_PLANNER_ARROW_MAX_RECORD_BATCH_ROWS
