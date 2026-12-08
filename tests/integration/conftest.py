import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 200_000
    x = rng.normal(50, 10, n)
    return pd.DataFrame(
        {
            "group": rng.choice(["a", "b", "c"], n),
            "x": x,
            "y": 2 * x + rng.normal(0, 5, n),
        }
    )
