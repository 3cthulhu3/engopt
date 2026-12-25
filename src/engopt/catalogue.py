"""Trusses whose bars come from a list of available areas: a mixed-integer problem.

For a fixed section the bar force q = (E a / L) v is linear in the elongation v. With one binary x[e, s]
per bar and section, and v split into parts v[e, s] that vanish unless x[e, s] = 1, everything is linear.
The model is exact: no product is approximated, and the limits on v come from the design limits.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from .models.truss import INCH2, Truss

# 42 areas used for the ten-bar truss in the literature, square inches (arXiv 2309.06045, table 4, there in mm2)
SIZES = np.array([1.62, 1.80, 1.99, 2.13, 2.38, 2.62, 2.63, 2.88, 2.93, 3.09, 3.13, 3.38, 3.47, 3.55, 3.63, 3.84, 3.87, 3.88, 4.18, 4.22, 4.49,
                  4.59, 4.80, 4.97, 5.12, 5.74, 7.22, 7.97, 11.5, 13.5, 13.9, 14.2, 15.5, 16.0, 16.9, 18.8, 19.9, 22.0, 22.9, 26.5, 30.0, 33.5]) * INCH2


@dataclass
class CatalogueResult:
    index: np.ndarray              # chosen section of each bar
    mass: float                    # kg
    lower: float                   # kg, no catalogue design is lighter
    nodes: int
    seconds: float
    status: str
    history: list = field(repr=False, default_factory=list)


def elongation_limit(t: Truss, stress, displacement):
    """Largest |v| of each bar allowed by the stress limit and by the displacements of its ends."""
    v = stress * t.lengths / t.E
    return np.minimum(v, np.abs(t.B).sum(axis=0) * displacement) if displacement else v


def within_limits(t: Truss, a, stress, displacement, tol=1e-9):
    """Feasible? One design (m,) or many (n, m)."""
    a = np.atleast_2d(a)
    k = t.E * a / t.lengths
    K = np.einsum("ie,ne,je->nij", t.B, k, t.B)
    u = np.linalg.solve(K, np.broadcast_to(t.f, (len(a), *t.f.shape)))
    s = (t.E / t.lengths)[:, None] * np.einsum("ie,nic->nec", t.B, u)
    ok = np.abs(s).max(axis=(1, 2)) <= stress * (1 + tol)
    return ok & (np.abs(u).max(axis=(1, 2)) <= displacement * (1 + tol)) if displacement else ok


class ForceSpace:
    """All forces in equilibrium with the load: q = q0 + N r, with r the forces of the redundant bars.
    Limits on r give limits on every bar force, and those cut the binary model down."""

    def __init__(self, t: Truss):
        dof, m = t.B.shape
        best = max(itertools.combinations(range(m), m - dof), key=lambda R: 1 / np.linalg.cond(t.B[:, np.setdiff1d(range(m), R)]))
        self.red = np.array(best, int)
        rest = np.setdiff1d(range(m), self.red)
        inv = np.linalg.inv(t.B[:, rest])
        self.q0, self.N = np.zeros(m), np.zeros((m, m - dof))
        self.q0[rest], self.N[rest], self.N[self.red] = inv @ t.f[:, 0], -inv @ t.B[:, self.red], np.eye(m - dof)

    def forces(self, box):
        mid, half = self.N @ box.mean(axis=1), np.abs(self.N) @ (box[:, 1] - box[:, 0]) / 2
        return self.q0 + mid - half, self.q0 + mid + half


class Model:
    """The mixed-integer linear program, for the part of the design space where r lies in `box`."""

    def __init__(self, t, sizes, stress, displacement, cutoff=None):
        if t.f.shape[1] != 1:
            raise ValueError("one load case only")
        self.t, self.sizes, self.cutoff = t, np.asarray(sizes, float), cutoff
        self.space = ForceSpace(t)
        self.big = elongation_limit(t, stress, displacement)
        self.F, self.U = np.abs(t.f).max(), displacement or self.big.sum()
        self.w = t.density * t.lengths[:, None] * self.sizes[None]                     # kg
        self.unit = self.w.max()
        self.k = t.E * self.sizes[None] / t.lengths[:, None]                           # N/m of bar e with section s
        top = self.k[:, -1] * self.big
        self.root = np.stack([-top, top], axis=1)[self.space.red]

    def allowed(self, box):
        """Interval of the elongation for every bar and section; empty where lo > hi."""
        ql, qu = self.space.forces(box)
        lo, hi = np.maximum(ql[:, None] / self.k, -self.big[:, None]), np.minimum(qu[:, None] / self.k, self.big[:, None])
        if self.cutoff:                                       # too heavy even with every other bar at its lightest
            ok = lo <= hi
            light = np.where(ok, self.w, np.inf).min(axis=1)
            hi = np.where(self.w + light.sum() - light[:, None] > self.cutoff * (1 + 1e-9), -np.inf, hi)
        return lo, hi

    def program(self, box, integer=True, sections=None):
        """The linear program in HiGHS form. `sections` (m, 2): first and last section still allowed for each bar."""
        import highspy
        from scipy import sparse
        t, m, dof = self.t, self.t.m, self.t.B.shape[0]
        lo, hi = self.allowed(box)
        if sections is not None:
            s = np.arange(len(self.sizes))
            hi = np.where((s >= sections[:, :1]) & (s <= sections[:, 1:]), hi, -np.inf)
        bar, sec = np.nonzero(lo <= hi)
        if len(np.unique(bar)) < m:
            return None
        c = len(bar)
        big = self.big[bar]
        k = self.k[bar, sec]
        I = np.arange(c)
        # columns: x (c), parts of the elongation in units of the bar's limit (c), displacements in units of U (dof)
        one = sparse.csr_matrix((np.ones(c), (bar, I)), (m, c))
        Z = sparse.csr_matrix
        A = sparse.vstack([
            sparse.hstack([one, Z((m, c)), Z((m, dof))]),                                                              # one section per bar
            sparse.hstack([Z((m, c)), one, Z(-t.B.T * self.U / self.big[:, None])]),                                   # compatibility
            sparse.hstack([Z((dof, c)), Z(t.B[:, bar] * (k * big / self.F)), Z((dof, dof))]),                          # equilibrium
            sparse.hstack([sparse.diags(-hi[bar, sec] / big), sparse.eye(c), Z((c, dof))]),
            sparse.hstack([sparse.diags(-lo[bar, sec] / big), sparse.eye(c), Z((c, dof))])]).tocsr()
        f = t.f[:, 0] / self.F
        lp = highspy.HighsLp()
        n = 2 * c + dof
        lp.num_col_, lp.num_row_ = n, A.shape[0]
        lp.col_cost_ = np.r_[self.w[bar, sec] / self.unit, np.zeros(c + dof)]
        lp.col_lower_, lp.col_upper_ = np.r_[np.zeros(c), -np.ones(c + dof)], np.ones(n)
        lp.row_lower_ = np.r_[np.ones(m), np.zeros(m), f, np.full(c, -np.inf), np.zeros(c)]
        lp.row_upper_ = np.r_[np.ones(m), np.zeros(m), f, np.zeros(c), np.full(c, np.inf)]
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        if integer:
            lp.integrality_ = [highspy.HighsVarType.kInteger] * c + [highspy.HighsVarType.kContinuous] * (c + dof)
        return lp, bar, sec, lo, hi


def _highs(log=False, **options):
    import highspy
    h = highspy.Highs()
    for k, v in dict(output_flag=log, primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9, **options).items():
        h.setOptionValue(k, v)
    return h


def shrink(model: Model, box, rounds=20, drop=0.95):
    """Smallest box for r that keeps every design not heavier than the cutoff, by linear programs."""
    import highspy
    box = np.array(box, float)
    for _ in range(rounds):
        old = box.copy()
        p = model.program(box, integer=False)
        if p is None:
            return None
        lp, bar, sec, _, _ = p
        c, mass = len(bar), np.array(lp.col_cost_)
        h = _highs()
        h.passModel(lp)
        if model.cutoff:
            i = np.arange(c, dtype=np.int32)
            h.addRow(-np.inf, model.cutoff / model.unit * (1 + 1e-9), c, i, mass[:c])
        for j, e in enumerate(model.space.red):
            on = np.flatnonzero(bar == e)
            for side, sign in ((0, 1.0), (1, -1.0)):
                cost = np.zeros(len(mass))
                cost[c + on] = sign * model.k[e, sec[on]] * model.big[e] / model.F
                h.changeColsCost(len(cost), np.arange(len(cost), dtype=np.int32), cost)
                h.run()
                if h.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
                    return None
                if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                    v = sign * _safe_bound(h.getLp(), np.array(h.getSolution().row_dual)) * model.F
                    box[j, side] = max(box[j, 0], v) if side == 0 else min(box[j, 1], v)
        if np.all(box[:, 1] - box[:, 0] > drop * (old[:, 1] - old[:, 0])):
            break
    return box


def solve_milp(t: Truss, sizes=SIZES, stress=None, displacement=None, max_seconds=3600.0, cutoff=None, box=None, log=False) -> CatalogueResult:
    """HiGHS on the exact mixed-integer linear program. `cutoff`: mass of a known design, optional.
    `box`: limits on the redundant bar forces, if only that part is to be searched."""
    model = Model(t, sizes, stress, displacement, cutoff)
    start = time.perf_counter()
    p = model.program(model.root if box is None else np.asarray(box, float))
    none = np.full(t.m, -1)
    if p is None:
        return CatalogueResult(none, np.inf, np.inf, 0, 0.0, "Infeasible")
    lp, bar, sec, _, _ = p
    h = _highs(True, log_to_console=log, mip_rel_gap=0.0, mip_abs_gap=0.0, time_limit=float(max_seconds), mip_feasibility_tolerance=1e-9)
    if cutoff:
        h.setOptionValue("objective_bound", cutoff / model.unit * (1 + 1e-9))
    history = []

    def note(e):
        d = e.data_out
        history.append((float(d.running_time), int(d.mip_node_count), float(d.mip_dual_bound) * model.unit, float(d.mip_primal_bound) * model.unit))
    h.cbMipLogging += note
    h.passModel(lp)
    h.run()
    info, status = h.getInfo(), h.modelStatusToString(h.getModelStatus())
    seconds, bound = time.perf_counter() - start, float(info.mip_dual_bound * model.unit)
    if info.primal_solution_status != 2:
        return CatalogueResult(none, np.inf, np.inf if status == "Infeasible" else bound, int(info.mip_node_count), seconds, status, history)
    x, pick = np.array(h.getSolution().col_value)[: len(bar)], none.copy()
    on = x > 0.5
    pick[bar[on]] = sec[on]
    return CatalogueResult(pick, float(model.w[np.arange(t.m), pick].sum()), bound, int(info.mip_node_count), seconds, status, history)


def solve_by_cells(t: Truss, sizes=SIZES, stress=None, displacement=None, cutoff=None, cells=8, max_seconds=3600.0) -> CatalogueResult:
    """The same program, but HiGHS gets the space of redundant forces in pieces. Small pieces make its relaxation tight."""
    model, start = Model(t, sizes, stress, displacement, cutoff), time.perf_counter()
    box = shrink(model, model.root)
    best = CatalogueResult(np.full(t.m, -1), np.inf, np.inf, 0, 0.0, "Infeasible")
    if box is None:
        return best
    edges = [np.linspace(*b, cells + 1) for b in box]
    lower, nodes, status = np.inf, 0, "Optimal"
    for cell in itertools.product(range(cells), repeat=len(box)):
        left = max_seconds - (time.perf_counter() - start)
        if left <= 0:
            return CatalogueResult(best.index, best.mass, -np.inf, nodes, time.perf_counter() - start, "Time limit reached")
        r = solve_milp(t, sizes, stress, displacement, left, min(best.mass, cutoff or np.inf) if best.mass < np.inf or cutoff else None,
                       np.array([[e[i], e[i + 1]] for e, i in zip(edges, cell)]))
        nodes += r.nodes
        lower = min(lower, r.lower)
        if r.status not in ("Optimal", "Infeasible") and "bound" not in r.status.lower():
            status = r.status
        if r.mass < best.mass:
            best = r
    return CatalogueResult(best.index, best.mass, float(min(lower, best.mass)), nodes, time.perf_counter() - start, status)


def _safe_bound(lp, y):
    """Value that no point of the linear program can undercut, for ANY row multipliers y (weak duality).
    Every column is bounded, so the rest is minimized term by term and solver tolerances do not matter."""
    import highspy
    from scipy import sparse
    kind = sparse.csr_matrix if lp.a_matrix_.format_ == highspy.MatrixFormat.kRowwise else sparse.csc_matrix
    A = kind((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_), shape=(lp.num_row_, lp.num_col_))
    lo, up = np.array(lp.row_lower_), np.array(lp.row_upper_)
    y = np.where((y > 0) & np.isinf(lo) | (y < 0) & np.isinf(up), 0.0, y)
    c = np.array(lp.col_cost_) - A.T @ y
    rows = np.where(y > 0, y * np.where(np.isinf(lo), 0, lo), y * np.where(np.isinf(up), 0, up)).sum()
    return float(rows + np.minimum(c * np.array(lp.col_lower_), c * np.array(lp.col_upper_)).sum())


def tree_search(t: Truss, sizes=SIZES, stress=None, displacement=None, start_design=None, max_seconds=3600.0, max_nodes=10**6, narrow=1 / 64) -> CatalogueResult:
    """Own branch and bound. A node is a box for the redundant forces and a range of sections for each bar.
    It is split first in the forces, until the box is narrow, then in the sections of the least decided bar.
    HiGHS only supplies multipliers of the linear programs; the bounds are computed from them here."""
    sizes, clock = np.asarray(sizes, float), time.perf_counter()
    best, mass = np.full(t.m, -1), np.inf
    if start_design is not None and within_limits(t, sizes[start_design], stress, displacement)[0]:
        best, mass = np.array(start_design), float(t.mass(sizes[start_design]))
    model = Model(t, sizes, stress, displacement, mass if np.isfinite(mass) else None)
    box = shrink(model, model.root)
    if box is None:
        return CatalogueResult(best, mass, mass, 0, time.perf_counter() - clock, "Optimal")
    width, m, dof = box[:, 1] - box[:, 0], t.m, t.B.shape[0]
    h = _highs()

    def evaluate(box, ranges):
        nonlocal best, mass
        p = model.program(box, False, ranges)
        if p is None:
            return np.inf, None, None
        lp, bar, sec, lo, hi = p
        # slack with a price in compatibility and equilibrium keeps the program feasible, so multipliers always exist
        k, n = m + dof, lp.num_col_
        from scipy import sparse
        A = sparse.csr_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_), shape=(lp.num_row_, n))
        S = sparse.csr_matrix((np.ones(k), (np.arange(m, m + k), np.arange(k))), (lp.num_row_, k))
        A = sparse.hstack([A, S, -S]).tocsr()
        lp.num_col_ = n + 2 * k
        lp.col_cost_ = np.r_[lp.col_cost_, np.full(2 * k, 20.0)]
        lp.col_lower_, lp.col_upper_ = np.r_[lp.col_lower_, np.zeros(2 * k)], np.r_[lp.col_upper_, np.full(2 * k, 1e3)]
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        h.passModel(lp)
        h.run()
        sol = h.getSolution()
        value = _safe_bound(lp, np.array(sol.row_dual)) * model.unit
        x = np.array(sol.col_value)[: len(bar)]
        share = np.zeros((m, len(sizes)))
        share[bar, sec] = x
        pick = share.argmax(axis=1)
        for d in (pick, np.array([sec[bar == e][np.searchsorted(np.cumsum(x[bar == e]), 0.999).clip(max=(bar == e).sum() - 1)] for e in range(m)])):
            w = float(t.mass(sizes[d]))
            if w < mass and within_limits(t, sizes[d], stress, displacement)[0]:
                best, mass = d, w
                model.cutoff = mass
        return value, share, (lo <= hi)
    all_sections = np.tile([0, len(sizes) - 1], (m, 1))
    v, share, _ = evaluate(box, all_sections)
    heap, count, done, tick, history = [(v, 0, box, all_sections, share)], 1, np.inf, 1, []
    status = "Optimal"
    while heap:
        v, _, box, ranges, share = heapq.heappop(heap)
        history.append((time.perf_counter() - clock, count, min(v, mass), mass))
        if v >= mass * (1 - 1e-9):
            heapq.heappush(heap, (v, 0, box, ranges, share))
            break
        if time.perf_counter() - clock > max_seconds or count >= max_nodes:
            heapq.heappush(heap, (v, 0, box, ranges, share))
            status = "budget spent"
            break
        rel = (box[:, 1] - box[:, 0]) / width
        open_bars = ranges[:, 1] > ranges[:, 0]
        j = int(rel.argmax())
        if rel[j] > narrow or not open_bars.any():
            if not open_bars.any():                          # a single design: decided by analysis
                done = min(done, float(t.mass(sizes[ranges[:, 0]])) if within_limits(t, sizes[ranges[:, 0]], stress, displacement)[0] else np.inf)
                continue
            mid = box[j].mean()
            a, b = box.copy(), box.copy()
            a[j, 1], b[j, 0] = mid, mid
            kids = ((a, ranges), (b, ranges))
        else:
            s = np.arange(len(sizes))
            mean = share @ s
            spread = np.where(open_bars, share @ s**2.0 - mean**2, -1.0)
            e = int(spread.argmax())
            cut = int(np.clip(np.floor(mean[e]), ranges[e, 0], ranges[e, 1] - 1))
            a, b = ranges.copy(), ranges.copy()
            a[e, 1], b[e, 0] = cut, cut + 1
            kids = ((box, a), (box, b))
        for bx, rg in kids:
            w, share, _ = evaluate(bx, rg)
            count += 1
            w = max(w, v)                                     # the parent's bound still holds
            if w < mass * (1 - 1e-9):
                heapq.heappush(heap, (w, tick, bx, rg, share))
                tick += 1
            else:
                done = min(done, max(w, mass * (1 - 1e-9)))
    lower = min(done, mass, heap[0][0] if heap else np.inf)
    return CatalogueResult(best, mass, float(lower), count, time.perf_counter() - clock, status, history)


def neighbours(index, S, pairs=True):
    """All designs that differ in one bar by any amount, and (pairs) in two bars by up to three sizes each."""
    m, out = len(index), []
    for e in range(m):
        for s in range(S):
            if s != index[e]:
                d = np.array(index)
                d[e] = s
                out.append(d)
    if pairs:
        steps = [i for i in range(-3, 4) if i]
        for e, f in itertools.combinations(range(m), 2):
            for i, j in itertools.product(steps, steps):
                if 0 <= index[e] + i < S and 0 <= index[f] + j < S:
                    d = np.array(index)
                    d[e] += i
                    d[f] += j
                    out.append(d)
    return np.array(out)


def local_search(t: Truss, index, sizes=SIZES, stress=None, displacement=None):
    """Steepest descent in mass over feasible neighbours. Returns (design, mass, steps)."""
    index, steps = np.array(index), 0
    if not within_limits(t, sizes[index], stress, displacement)[0]:
        raise ValueError("start with a feasible design")
    while True:
        N = neighbours(index, len(sizes))
        mass = sizes[N] @ (t.density * t.lengths)
        N, mass = N[mass < t.mass(sizes[index]) * (1 - 1e-12)], mass[mass < t.mass(sizes[index]) * (1 - 1e-12)]
        order = np.argsort(mass, kind="stable")
        for i in range(0, len(order), 200):                  # lightest first, until one is feasible
            ok = within_limits(t, sizes[N[order[i: i + 200]]], stress, displacement)
            if ok.any():
                index = N[order[i + int(ok.argmax())]]
                steps += 1
                break
        else:
            return index, float(t.mass(sizes[index])), steps


def round_up(areas, sizes=SIZES):
    """Next larger section for each area."""
    i = np.searchsorted(sizes, np.asarray(areas) * (1 - 1e-9))
    if np.any(i >= len(sizes)):
        raise ValueError("an area exceeds the largest section")
    return i
