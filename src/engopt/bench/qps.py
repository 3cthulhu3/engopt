"""Random convex QPs, some infeasible by construction."""

from __future__ import annotations

import numpy as np


def random_qp(rng, infeasible=False):
    """(G, c, C, d, E, e). Feasible ones contain a known point. In infeasible ones the last row is a
    negative combination of the others with a right-hand side that contradicts them."""
    n = rng.integers(2, 13)
    mi = rng.integers(1, 2 * n + 1)
    me = rng.integers(0, max(1, n // 2))
    B = rng.standard_normal((n, n))
    G, c = B @ B.T + 0.1 * np.eye(n), rng.standard_normal(n) * 3
    C, E, xf = rng.standard_normal((mi, n)), rng.standard_normal((me, n)), rng.standard_normal(n)
    d = C @ xf + rng.uniform(0, 1, mi)
    if infeasible and mi > 1:
        w = rng.uniform(0.2, 1, mi - 1)
        C[-1] = -(w @ C[:-1])
        d[-1] = -(w @ d[:-1]) - rng.uniform(0.1, 1)
    return G, c, C, d, E, E @ xf
