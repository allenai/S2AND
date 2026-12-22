"""The paper-year rule has one definition, in the extension; Python forwards keep their contract."""

from __future__ import annotations

import numpy as np
import pytest

from s2and import consts


def test_placeholder_years_and_known_years() -> None:
    assert consts.PLACEHOLDER_YEARS == frozenset({1601, 1800})
    assert isinstance(consts.PLACEHOLDER_YEARS, frozenset)
    for year in (None, 0, -3, 1601, 1800, 1800.0, np.int64(1800), float("nan"), -float("inf"), -(2**80)):
        assert consts.normalize_paper_year(year) is None, year
    for year in (1, 1600, 1602, 2005, 2005.5, 0.5, True, np.int64(2005), 2**80, float("inf")):
        result = consts.normalize_paper_year(year)
        assert result is year or result == year, year
        assert type(result) is type(year)
    with pytest.raises(TypeError):
        consts.normalize_paper_year("2005")  # type: ignore[arg-type]
