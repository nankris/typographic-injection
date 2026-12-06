"""Pair bootstrap utilities for the analysis."""
import numpy as np


def bootstrap(statistic, n, samples=2000, seed=0):
    rng = np.random.default_rng(seed)
    point = float(statistic(np.arange(n)))
    values = [statistic(rng.integers(0, n, n)) for _ in range(samples)]
    return [point, *map(float, np.percentile(values, [2.5, 97.5]))]


def fmt_ci(values, percent=False, d=3):
    point, low, high = values
    if percent:
        return f"{point:.1%} [{low * 100:.1f}, {high * 100:.1f}]"
    return f"{point:.{d}f} [{low:.{d}f}, {high:.{d}f}]"
