"""Which targets to visit: maximize the collected priority of a round trip within an energy budget.

Node 0 is the base. E[i, j] is the energy from i to j including the work done at j.
"""

from __future__ import annotations

import itertools

import numpy as np


def exhaustive(E, priority, budget):
    """Dynamic programming over all subsets (Held and Karp). Exact, for up to about 15 targets."""
    n = len(priority)
    cost = np.full((1 << n, n), np.inf)
    last = np.full((1 << n, n), -1)
    for j in range(n):
        cost[1 << j, j] = E[0, j + 1]
    for S in range(1, 1 << n):
        for j in range(n):
            if not S >> j & 1 or not np.isfinite(cost[S, j]):
                continue
            for k in range(n):
                if not S >> k & 1:
                    T = S | 1 << k
                    c = cost[S, j] + E[j + 1, k + 1]
                    if c < cost[T, k]:
                        cost[T, k], last[T, k] = c, j
    best = (0.0, 0.0, [])
    for S in range(1, 1 << n):
        total = cost[S] + E[1:, 0]
        j = int(np.argmin(total))
        if total[j] <= budget:
            value = float(sum(priority[k] for k in range(n) if S >> k & 1))
            if value > best[0] + 1e-9 or (abs(value - best[0]) <= 1e-9 and total[j] < best[1]):
                tour, T, k = [], S, j
                while k >= 0:
                    tour.append(k + 1)
                    T, k = T ^ 1 << k, int(last[T, k])
                best = (value, float(total[j]), tour[::-1])
    return best


def program(E, priority, budget):
    """The mission as a mixed-integer linear program with ordering variables (Miller, Tucker, Zemlin).
    Returns arcs, gain, fuel, rows, lower, upper: maximize gain x with lower <= rows x <= upper. The columns are one
    binary per arc, then the position of each node. The row with the energy budget is `fuel`."""
    n = len(priority) + 1
    arcs = [(i, j) for i, j in itertools.permutations(range(n), 2)]
    A = len(arcs)
    N = A + n                                                 # arcs, then order of each node
    gain = np.zeros(N)
    for a, (i, j) in enumerate(arcs):
        gain[a] = priority[j - 1] if j else 0.0
    rows, lo, up = [], [], []

    def add(row, a, b):
        rows.append(row)
        lo.append(a)
        up.append(b)
    for k in range(n):                                        # what enters also leaves, at most once
        flow, enter = np.zeros(N), np.zeros(N)
        for a, (i, j) in enumerate(arcs):
            flow[a] += (j == k) - (i == k)
            enter[a] += j == k
        add(flow, 0, 0)
        add(enter, 0, 1)
    fuel = np.zeros(N)
    fuel[:A] = [E[i, j] / budget for i, j in arcs]
    add(fuel, 0, 1)
    for a, (i, j) in enumerate(arcs):
        if i and j:
            r = np.zeros(N)
            r[A + i], r[A + j], r[a] = 1, -1, n - 1
            add(r, -np.inf, n - 2)
    return arcs, gain, fuel, np.array(rows), np.array(lo, float), np.array(up, float)


def milp(E, priority, budget):
    """Solves `program` with HiGHS, twice: first the largest priority, then the least energy among the plans that reach it."""
    from scipy.optimize import Bounds, LinearConstraint
    from scipy.optimize import milp as solve
    arcs, gain, fuel, rows, lo, up = program(E, priority, budget)
    n, A = len(priority) + 1, len(arcs)
    integer, box = np.r_[np.ones(A), np.zeros(n)], Bounds(np.zeros(A + n), np.r_[np.ones(A), np.full(n, n - 1)])

    def run(cost):
        r = solve(cost, constraints=LinearConstraint(rows, lo, up), integrality=integer, bounds=box, options=dict(mip_rel_gap=0.0))
        if r.x is None:
            raise RuntimeError(r.message)
        return r
    value = -run(-gain).fun
    rows, lo, up = np.vstack([rows, gain]), np.r_[lo, value - 1e-6 * max(1.0, value)], np.r_[up, np.inf]
    r = run(fuel)
    after = {arcs[a][0]: arcs[a][1] for a in np.flatnonzero(r.x[:A] > 0.5)}
    tour, k = [], after.get(0, 0)
    while k:
        tour.append(k)
        k = after[k]
    stops = [0, *tour, 0]
    return float(sum(priority[k - 1] for k in tour)), float(sum(E[i, j] for i, j in zip(stops[:-1], stops[1:]))) if tour else 0.0, tour


def greedy(E, priority, budget):
    """Repeatedly fly to the target with the most priority per joule from which the return is still possible."""
    here, used, tour, left = 0, 0.0, [], set(range(1, len(priority) + 1))
    while True:
        ok = [j for j in left if used + E[here, j] + E[j, 0] <= budget]
        if not ok:
            return float(sum(priority[j - 1] for j in tour)), used + (E[here, 0] if tour else 0.0), tour
        j = max(ok, key=lambda j: priority[j - 1] / E[here, j])
        used += E[here, j]
        here = j
        tour.append(j)
        left.remove(j)
