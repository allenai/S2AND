from collections.abc import Callable

import numpy as np
import pytest

from s2and.incremental_linking.array_validation import (
    as_retrieval_rank_uint16_1d,
    as_uint16_1d,
    as_uint32_1d,
)


@pytest.mark.parametrize(("validate", "width"), [(as_uint16_1d, 16), (as_uint32_1d, 32)])
def test_unsigned_arrays_preserve_width_and_validate_before_casting(
    validate: Callable[[str, np.ndarray], np.ndarray], width: int
) -> None:
    maximum = 2**width - 1
    valid_range = f"uint{width} range [0, {maximum}]"
    for values, expected in (
        (np.array([], dtype=bool), []),
        (np.array([], dtype=object), []),
        (np.array([0, -1, maximum], dtype=np.int64)[::2], [0, maximum]),
        (np.array([0, np.int32(1), np.uint64(maximum)], dtype=object), [0, 1, maximum]),
    ):
        result = validate("ids", values)
        assert result.dtype == np.dtype(f"uint{width}")
        assert result.flags.c_contiguous
        assert result.tolist() == expected

    for values, message in (
        (np.zeros((0, 1)), "ids must be a 1D array, got shape=(0, 1)"),
        (np.array([True]), f"ids values must be integers in {valid_range}"),
        (np.array([-1], dtype=np.int64), f"ids values must be in {valid_range}"),
        (np.array([maximum + 1], dtype=np.uint64), f"ids values must be in {valid_range}"),
        (np.array([0, True], dtype=object), f"ids[1] must be an integer in {valid_range}"),
        (np.array([0, 1.0], dtype=object), f"ids[1] must be an integer in {valid_range}"),
        (np.array([0, maximum + 1], dtype=object), f"ids[1]={maximum + 1} is outside {valid_range}"),
    ):
        with pytest.raises(ValueError) as caught:
            validate("ids", values)
        assert str(caught.value) == message


def test_retrieval_ranks_have_a_separate_one_based_minimum() -> None:
    assert as_retrieval_rank_uint16_1d("ranks", [1, 65_535]).tolist() == [1, 65_535]
    with pytest.raises(ValueError) as caught:
        as_retrieval_rank_uint16_1d("ranks", [0])
    assert str(caught.value) == "ranks values must be in uint16 range [1, 65535]"
