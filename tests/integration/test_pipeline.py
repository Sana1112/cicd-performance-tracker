import random

import numpy as np
import pytest

from samplelib import frames, stats


def test_full_pipeline(data):
    result = frames.drop_outliers(frames.add_zscore(data, "x"), "x")
    assert 0 < len(result) <= len(data)


def test_correlation_on_generated_data(data):
    assert stats.correlation(data["x"], data["y"]) > 0.9


def test_confidence_interval_on_large_sample(data):
    low, high = stats.confidence_interval(data["x"])
    assert low < 50 < high


def test_group_means_close_to_overall(data):
    means = frames.group_means(data, "group", "x")
    assert np.allclose(means.values, 50, atol=0.5)


def test_moving_average_on_column(data):
    assert len(stats.moving_average(data["x"].head(1000), 10)) == 991


def test_normalize_keeps_correlation(data):
    a = stats.correlation(stats.normalize(data["x"]), data["y"])
    assert a == pytest.approx(stats.correlation(data["x"], data["y"]))


def test_summary_of_large_table(data):
    assert frames.summarize(data, "y")["count"] == len(data)


def test_simulated_random_failure():
    """Fails in about 10% of all runs. Same probability in every pipeline variant."""
    if random.random() < 0.10:
        pytest.fail("Simulated random failure (10% probability)")
