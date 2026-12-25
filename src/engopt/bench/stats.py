"""Interval estimates and profiles used to compare solvers."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wilson(successes, trials, level=0.95):
    z = norm.ppf(0.5 + level / 2)
    p = successes / trials
    c = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    h = z / (1 + z * z / trials) * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2))
    return max(0.0, c - h), min(1.0, c + h)


def bootstrap_ratio(a, b, level=0.95, reps=10_000, seed=0):
    """Geometric mean of a/b over shared starts, percentile interval, two-sided p for ratio 1.

    Conditional on both solvers succeeding: report it together with their success rates.
    """
    d = np.log(np.asarray(a, float) / np.asarray(b, float))
    if d.size < 2:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    rng = np.random.default_rng(seed)
    m = np.array([rng.choice(d, d.size).mean() for _ in range(reps)])
    lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2])
    p = min(1.0, 2 * min((m <= 0).sum() + 1, (m >= 0).sum() + 1) / (reps + 1))
    return float(np.exp(d.mean())), (float(np.exp(lo)), float(np.exp(hi))), float(p)


def holm(p):
    """Holm-adjusted p-values, controlling the chance of any false finding."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (p.size - np.arange(p.size)))
    out = np.empty_like(p)
    out[order] = np.minimum(1.0, adj)
    return out


def data_profile(work, n, grid):
    """Share of runs solved within `grid` * (n + 1) evaluations (More and Wild)."""
    w = np.asarray(work, float) / (np.asarray(n, float) + 1)
    return np.array([(w <= a).mean() for a in grid])


def performance_profile(cost, grid):
    """Dolan and More: share of runs whose cost is within a factor of the best solver on the same run.

    cost: (runs, solvers), inf where a solver failed. Returns (len(grid), solvers). The order of two solvers can
    change when a third one is removed, so claims about pairs need a paired comparison.
    """
    cost = np.asarray(cost, float)
    best = cost.min(axis=1, keepdims=True)
    ratio = np.where(np.isfinite(cost), cost / np.where(np.isfinite(best), best, 1.0), np.inf)
    return np.array([(ratio <= a).mean(axis=0) for a in grid])
