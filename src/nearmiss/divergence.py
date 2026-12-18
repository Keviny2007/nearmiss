"""Divergence metrics for stratifying natural failures (§4.1b).

Open question 3 for a senior collaborator: is DTW on the end-effector path
defensible, or is there a standard here? Both candidates are implemented so the
stratification can be re-run under either and the finding checked for
robustness to the choice.
"""

from __future__ import annotations

import numpy as np


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int | None = None) -> float:
    """Dynamic time warping between two end-effector paths, (T, D) each.

    `band` is a Sakoe-Chiba radius; leave None for exact. Normalized by path
    length so trajectories of different durations are comparable — without
    that, longer episodes look more divergent purely for being longer.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("nan")

    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = (1, m) if band is None else (max(1, i - band), min(m, i + band))
        for j in range(lo, hi + 1):
            d = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m] / (n + m))


def terminal_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between final end-effector positions.

    Cheaper than DTW and closer to what the success predicate actually cares
    about. Report both; if they stratify the natural arm differently, that
    disagreement is itself worth a sentence in the paper.
    """
    return float(np.linalg.norm(np.asarray(a)[-1] - np.asarray(b)[-1]))


def stratify(
    divergences: np.ndarray,
    near_quantile: float = 0.25,
    gross_quantile: float = 0.75,
) -> np.ndarray:
    """Label harvested failures N / G / None by divergence quantile.

    The middle band is dropped on purpose: a contaminated N pool is worse than
    a smaller one, since anything mislabelled N pushes the headline asymmetry
    ratio in the direction the hypothesis predicts. Record the exclusion count.
    """
    d = np.asarray(divergences, dtype=float)
    lo, hi = np.quantile(d, [near_quantile, gross_quantile])
    out = np.full(d.shape, "", dtype=object)
    out[d <= lo] = "N"
    out[d >= hi] = "G"
    return out
