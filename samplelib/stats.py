"""Statistical helpers based on numpy and scipy."""
import numpy as np
from scipy import stats


def mean(values):
    return float(np.mean(values))


def median(values):
    return float(np.median(values))


def zscore(values):
    return stats.zscore(np.asarray(values, dtype=float))


def normalize(values):
    arr = np.asarray(values, dtype=float)
    span = arr.max() - arr.min()
    if span == 0:
        return np.zeros_like(arr)
    return (arr - arr.min()) / span


def correlation(x, y):
    return float(stats.pearsonr(x, y)[0])


def moving_average(values, window):
    if window < 1 or window > len(values):
        raise ValueError("window must be between 1 and len(values)")
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def confidence_interval(values, level=0.95):
    arr = np.asarray(values, dtype=float)
    low, high = stats.t.interval(level, len(arr) - 1, loc=arr.mean(), scale=stats.sem(arr))
    return float(low), float(high)
