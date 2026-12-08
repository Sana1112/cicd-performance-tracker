import pandas as pd

from samplelib import frames


def make_df():
    return pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1.0, 3.0, 10.0, 20.0]})


def test_summarize_count():
    assert frames.summarize(make_df(), "value")["count"] == 4


def test_group_means():
    assert frames.group_means(make_df(), "group", "value")["b"] == 15.0


def test_add_zscore_adds_column():
    assert "value_z" in frames.add_zscore(make_df(), "value").columns
