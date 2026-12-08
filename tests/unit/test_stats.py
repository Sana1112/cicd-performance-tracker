import numpy as np
import pytest

from samplelib import stats


def test_mean():
    assert stats.mean([1, 2, 3, 4]) == 2.5


def test_median():
    assert stats.median([5, 1, 3]) == 3.0


def test_zscore_has_mean_zero():
    assert abs(stats.zscore([1, 2, 3, 4, 5]).mean()) < 1e-12


def test_normalize_range():
    result = stats.normalize([10, 20, 30])
    assert result.min() == 0.0 and result.max() == 1.0


def test_normalize_constant_values():
    assert list(stats.normalize([4, 4, 4])) == [0.0, 0.0, 0.0]


def test_correlation_perfect():
    assert stats.correlation([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)


def test_moving_average():
    assert list(stats.moving_average([1, 2, 3, 4], 2)) == [1.5, 2.5, 3.5]


def test_moving_average_invalid_window():
    with pytest.raises(ValueError):
        stats.moving_average([1, 2, 3], 5)


def test_confidence_interval_contains_mean():
    low, high = stats.confidence_interval(np.arange(1, 31))
    assert low < 15.5 < high
