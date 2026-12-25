"""Proven lower bounds for truss sizing with one load case, by branch and bound.

Idea. With s = 1/a the elongation of a bar is v = (L/E) q s. For fixed bar forces q the design
problem is convex in (u, s). Equilibrium leaves only the redundant forces r free, q = q0 + N r,
so the search branches on r alone: two dimensions for the ten-bar truss instead of ten.
On a box for r each product q s is replaced by its McCormick envelope, which gives a convex
problem whose value is a lower bound. Its multipliers are stored. `verify_bound` recomputes the
bound from them without a solver.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from .models.truss import tube_factor


@dataclass
class BoundResult:
    lower: float                   # kg, proven for every design not heavier than `upper`
    upper: float                   # kg, the known design
    nodes: int
    seconds: float
    status: str
    certificate: dict = field(repr=False)
    history: list = field(repr=False, default_factory=list)     # (seconds, nodes, lower)


def _redundant_bars(B):
    """Bars whose forces determine all others: the rest must have an invertible equilibrium matrix."""
    dof, m = B.shape
    best = max(itertools.combinations(range(m), m - dof),
               key=lambda R: 1 / np.linalg.cond(B[:, np.setdiff1d(range(m), R)]))
    return list(best)


def truss_lower_bound(truss, upper, stress, displacement=None, a_min=0.0, tube_ratio=None, gap=1e-3, max_seconds=600.0,
                      max_nodes=1_000_000, log=None) -> BoundResult:
    """`upper`: mass of a known feasible design in kg. Stops when lower >= (1 - gap) upper."""
    import clarabel
    from scipy import sparse
    if truss.f.shape[1] != 1:
        raise ValueError("one load case only")
    if a_min <= 0:
        raise ValueError("a positive minimum area is needed, otherwise 1/a is unbounded")
    B, L, E, f = truss.B, truss.lengths, truss.E, truss.f[:, 0]
    dof, m = B.shape
    A0, Q = 1e-2, np.abs(f).max()                       # units: area, force
    w = truss.density * L * A0                          # kg per unit of area
    lo_a = a_min / A0
    hi_a = lo_a + (upper - w.sum() * lo_a) / w          # no lighter design can exceed this
    sig = stress * A0 / Q                               # stress limit in units of Q / A0
    k = L * Q / (E * A0)                                # elongation (m) per unit of q s
    red = _redundant_bars(B)
    rest = np.setdiff1d(range(m), red)
    inv = np.linalg.inv(B[:, rest])
    q0, N = np.zeros(m), np.zeros((m, len(red)))
    q0[rest], N[rest], N[red] = inv @ f / Q, -inv @ B[:, red], np.eye(len(red))
    nr = len(red)
    P = np.linalg.pinv(B.T)
    ub = np.abs(P) @ (k * sig)                          # displacements are bounded by the stress limits
    if displacement:
        ub = np.minimum(ub, displacement)
    euler = None if tube_ratio is None else np.pi**2 * E * tube_factor(tube_ratio) / L**2 * A0**2 / Q      # q >= -euler a^2
    V = B.T * ub / k[:, None]                           # z = q s = V (u / ub)
    sl = 1 / hi_a

    def relax(box):
        """Rows A y <= b in y = (r, u/ub, s) and the bounds of s, for this box of r."""
        mid, half = N @ box.mean(axis=1), np.abs(N) @ (box[:, 1] - box[:, 0]) / 2
        ql, qu = q0 + mid - half, q0 + mid + half
        least = np.where((ql <= 0) & (qu >= 0), 0.0, np.minimum(np.abs(ql), np.abs(qu)))
        su = np.minimum(1 / lo_a, sig / np.maximum(least, 1e-300))
        rows, rhs = [], []

        def add(cr, cu, cs, b):                         # cr, cu dense blocks, cs diagonal
            rows.append(np.hstack([cr, cu, np.diag(cs)]))
            rhs.append(b)
        col = lambda v: v[:, None]
        add(col(sl) * N, -V, ql, ql * sl - sl * q0)
        add(col(su) * N, -V, qu, qu * su - su * q0)
        add(-col(sl) * N, V, -qu, sl * q0 - qu * sl)
        add(-col(su) * N, V, -ql, su * q0 - ql * su)
        zero = np.zeros(m)
        add(0 * N, V, zero, np.full(m, sig))
        add(0 * N, -V, zero, np.full(m, sig))
        if euler is not None:
            # s <= sqrt(euler / -q) for q < 0. The right side is convex, so a chord lies above it.
            q_end = np.minimum(qu, -euler / su**2)
            for e in np.flatnonzero(ql < -euler / su**2 * (1 + 1e-12)):
                top = np.sqrt(euler[e] / -ql[e])
                if q_end[e] <= ql[e] * (1 - 1e-12):     # interval too short for a chord
                    slope, c = 0.0, np.sqrt(euler[e] / -min(qu[e], -1e-300)) if qu[e] < 0 else su[e]
                else:
                    slope = (np.sqrt(euler[e] / -q_end[e]) - top) / (q_end[e] - ql[e])
                    c = top - slope * ql[e]
                row = np.zeros((1, nr + dof + m))
                row[0, :nr] = -slope * N[e]
                row[0, nr + dof + e] = 1.0
                rows.append(row)
                rhs.append(np.array([c + slope * q0[e]]))
        return np.vstack(rows), np.concatenate(rhs), su

    def dual_value(A, b, su, box, lam, w):
        """Lower bound from any multipliers lam >= 0, in closed form."""
        c = A.T @ lam
        cr, cu, cs = c[:nr], c[nr:nr + dof], c[nr + dof:]
        with np.errstate(divide="ignore"):
            s = np.where(cs > 0, np.sqrt(w / np.maximum(cs, 1e-300)), np.inf)
        s = np.clip(s, sl, su)
        return float(-lam @ b + np.minimum(cr * box[:, 0], cr * box[:, 1]).sum() - np.abs(cu).sum() + (w / s + cs * s).sum())
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    n = nr + dof + 2 * m
    cones_soc = [clarabel.SecondOrderConeT(3)] * m
    soc_A = np.zeros((3 * m, n))                        # t s >= 1:  |(2, s - t)| <= s + t
    soc_b = np.tile([0.0, 2.0, 0.0], m)
    for e in range(m):
        i, j = nr + dof + e, nr + dof + m + e
        soc_A[3 * e, [i, j]] = -1
        soc_A[3 * e + 2, [i, j]] = -1, 1
    cost = np.r_[np.zeros(nr + dof + m), w / upper]
    Zero = sparse.csc_matrix((n, n))

    def solve(box):
        A, b, su = relax(box)
        if np.any(su < sl):
            return np.inf, None, None
        p = nr + dof + m
        I = np.eye(p)
        lo, hi = np.r_[box[:, 0], -np.ones(dof), sl], np.r_[box[:, 1], np.ones(dof), su]
        full = np.vstack([np.hstack([np.vstack([A, I, -I]), np.zeros((len(b) + 2 * p, m))]), soc_A])
        sol = clarabel.DefaultSolver(Zero, cost, sparse.csc_matrix(full), np.r_[b, hi, -lo, soc_b],
                                     [clarabel.NonnegativeConeT(len(b) + 2 * p), *cones_soc], settings).solve()
        lam = np.maximum(np.array(sol.z[: len(b)]), 0)
        x = np.array(sol.x)
        if "Infeasible" in str(sol.status):
            value = dual_value(A, b, su, box, lam, 0 * w)       # positive: a proof that the box is empty
            if value <= 0:
                return -np.inf, lam, None
            lam = lam * (2 * upper / value)
            return dual_value(A, b, su, box, lam, w), lam, None
        lam = lam * upper
        return dual_value(A, b, su, box, lam, w), lam, x[: p]

    def split(box, x):
        """Halve the direction that contributes most to the relaxation error."""
        A, b, su = relax(box)
        err = np.abs(N) * (box[:, 1] - box[:, 0]) * (su - sl)[:, None] * k[:, None]
        if x is not None:                               # weigh by how wrong the product is at the solution
            r, u, s = x[:nr], x[nr:nr + dof], x[nr + dof:]
            err = err * np.abs((q0 + N @ r) * s - V @ u)[:, None]
        j = int(np.argmax(err.sum(axis=0)))
        if box[j, 1] - box[j, 0] < 1e-3 * (box[:, 1] - box[:, 0]).max():
            j = int(np.argmax(box[:, 1] - box[:, 0]))
        return j, float(box[j].mean())
    start = time.perf_counter()
    root = np.stack([-sig * hi_a[red], sig * hi_a[red]], axis=1)
    tree = {0: dict(box=root)}                          # id -> split and children, or multipliers
    value, lam, x = solve(root)
    tree[0].update(value=value, lam=lam, x=x)
    heap, count, history, status = [(value, 0)], 1, [], "gap reached"
    floor = lambda: min(heap[0][0], upper) if heap else upper
    closed = np.inf                                     # least bound among nodes set aside
    while heap:
        value, i = heap[0]
        history.append((time.perf_counter() - start, count, min(value, closed, upper)))
        if value >= (1 - gap) * upper:
            break
        if time.perf_counter() - start > max_seconds or count >= max_nodes:
            status = "budget spent"
            break
        heapq.heappop(heap)
        node = tree[i]
        j, at = split(node["box"], node["x"])
        ids = (count, count + 1)
        for side, c in enumerate(ids):
            box = node["box"].copy()
            box[j, 1 - side] = at
            v, lam, x = solve(box)
            if v < value and np.isfinite(value):        # the parent's bound still holds and is better
                v_heap = value
            else:
                v_heap = v
            tree[c] = dict(box=box, value=v, lam=lam, x=x)
            heapq.heappush(heap, (v_heap, c))
        node.clear()
        node.update(split=(j, at), children=ids)
        count += 2
        if log and count % 1000 == 1:
            log(f"{count} nodes, lower bound {floor():.2f} kg")
    leaves = [i for i, v in tree.items() if "children" not in v]
    lower = min(min(tree[i]["value"] for i in leaves), upper)
    history.append((time.perf_counter() - start, count, lower))
    cert = dict(redundant=[int(e) for e in red], upper=float(upper), stress=stress, displacement=displacement, a_min=a_min,
                tube_ratio=tube_ratio, tree=[
                    dict(split=[int(v["split"][0]), v["split"][1]], children=list(v["children"])) if "children" in v
                    else dict(lam=None if v["lam"] is None else v["lam"].tolist()) for _, v in sorted(tree.items())])
    return BoundResult(float(lower), float(upper), count, time.perf_counter() - start, status, cert, history)
