"""Phase 6 experiments: catalogue truss, uncertain insulation data, differentiable optimization.
Writes one JSON per experiment to results/phase6/.

    python experiments/phase6/run.py            # everything except the two one-hour runs
    python experiments/phase6/run.py e2 e6_three e6 follow_progress      # two one-hour runs, their comparison, and half an hour
    python experiments/phase6/run.py f1 l3      # selected ones

Thresholds are those of PREDICTIONS_PHASE6.md. Experiments named follow_* were added afterwards.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.optimize import minimize, minimize_scalar

from engopt import get_solver, truss_lower_bound, verify_bound
from engopt.bench import wilson
from engopt.catalogue import SIZES, Model, local_search, round_up, shrink, solve_by_cells, solve_milp, tree_search, within_limits
from engopt.learning import Controller, training_problem, two_masses, unpack
from engopt.models import Insulation, bay_truss, insulation_problem, ten_bar, truss_problem
from engopt.models.truss import DISPLACEMENT, INCH2, STRESS
from engopt.record import environment
from engopt.robust import WORST, DataBox, cheapest_safe, hottest, interface, least_wool, price_regret
from engopt.sensitivity import NoDerivative, solution_derivative
from engopt.verify_heat import pipe_by_volumes
from engopt.verify_structures import check_truss

OUT = Path(__file__).resolve().parents[2] / "results" / "phase6"
SEED, LB = 2026, 0.45359237
LIMITS = dict(stress=STRESS, displacement=DISPLACEMENT)
PUBLISHED = np.array([33.5, 1.62, 22.9, 14.2, 1.62, 1.62, 7.97, 22.9, 22.0, 1.62])      # in2, 5490.74 lb


def load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- E: catalogue truss

def continuous(t, a_min, a_max=SIZES[-1]):
    """Best continuous areas between a_min and a_max: 20 starts, with the lower bound of Phase 3."""
    p = truss_problem(t, a_min=a_min)
    p = replace(p, upper=np.full(t.m, a_max / 1e-2))
    best = None
    for a0 in np.exp(np.random.default_rng(SEED).uniform(np.log(5), np.log(33), (20, t.m))) * INCH2:
        r = get_solver("scipy-c").solve(p, a0 / 1e-2)
        if r.violation <= 1e-7 and (best is None or r.f < best.f - 1e-12):
            best = r
    a = p.meta["area"](best.x)
    return a, p.meta["mass"](best.x)


def uses(t, a):
    c = check_truss(t, a, STRESS, DISPLACEMENT)
    return dict(worst=c["worst"], **c["use"])


def e1():
    """E1, E3, E4, E5: the ten-bar truss."""
    t = ten_bar()
    a, m = continuous(t, SIZES[0])
    b = truss_lower_bound(t, m, **LIMITS, a_min=SIZES[0], gap=1e-4, max_seconds=900)
    free_a, free_m = continuous(t, 0.1 * INCH2)
    up = round_up(a)
    near = np.array([np.abs(SIZES - v).argmin() for v in a])
    polished, pm, steps = local_search(t, up, **LIMITS)
    r = tree_search(t, start_design=up, **LIMITS)
    cells = solve_by_cells(t, cutoff=float(t.mass(SIZES[up])), **LIMITS)
    rng, starts, tries = np.random.default_rng(SEED), [], 0
    while len(starts) < 100:
        x = rng.integers(0, len(SIZES), t.m)
        tries += 1
        if within_limits(t, SIZES[x], **LIMITS)[0]:
            starts.append(x)
    ends = [local_search(t, x, **LIMITS) for x in starts]
    hit = sum(abs(e[1] / r.mass - 1) < 1e-9 for e in ends)
    round_mass = float(t.mass(SIZES[up]))
    return dict(continuous=dict(areas=(a / INCH2).tolist(), mass=m, lower=b.lower, checked=verify_bound(t, b.certificate), nodes=b.nodes, use=uses(t, a)),
                free=dict(areas=(free_a / INCH2).tolist(), mass=free_m),
                rounded=dict(areas=(SIZES[up] / INCH2).tolist(), mass=round_mass, use=uses(t, SIZES[up]), feasible=bool(within_limits(t, SIZES[up], **LIMITS)[0])),
                nearest=dict(areas=(SIZES[near] / INCH2).tolist(), mass=float(t.mass(SIZES[near])), use=uses(t, SIZES[near])),
                polished=dict(areas=(SIZES[polished] / INCH2).tolist(), mass=pm, steps=steps),
                best=dict(areas=(SIZES[r.index] / INCH2).tolist(), mass=r.mass, pounds=r.mass / LB, lower=r.lower, nodes=r.nodes, seconds=r.seconds, status=r.status, use=uses(t, SIZES[r.index]), history=r.history),
                cells=dict(mass=cells.mass, lower=cells.lower, nodes=cells.nodes, seconds=cells.seconds, status=cells.status, same=bool(np.array_equal(cells.index, r.index))),
                published=dict(mass=float(t.mass(PUBLISHED * INCH2)), same=bool(np.allclose(PUBLISHED, SIZES[r.index] / INCH2))),
                local=dict(masses=[e[1] for e in ends], starts=[float(t.mass(SIZES[x])) for x in starts], hit=hit, interval=wilson(hit, 100), tries=tries),
                e1=bool(within_limits(t, SIZES[up], **LIMITS)[0]) and round_mass / r.mass - 1 >= 0.03,
                e3=r.status == "Optimal" and r.lower >= r.mass * (1 - 1e-6), e4=0.03 <= r.mass / m - 1 <= 0.08, e5=hit < 50)


def bays(n):
    """Loads such that equal areas of 20 in2 just meet the limits."""
    t = bay_truss(n)
    w = check_truss(t, np.full(t.m, 20 * INCH2), STRESS, DISPLACEMENT)["worst"]
    return bay_truss(n, load=-444822.1615260500 / w)


def plain(t, hours=1.0):
    r = solve_milp(t, **LIMITS, max_seconds=3600 * hours)
    keep = r.history[:: max(1, len(r.history) // 400)] + r.history[-1:]
    return dict(mass=r.mass, lower=r.lower, nodes=r.nodes, seconds=r.seconds, status=r.status, index=r.index.tolist(), history=keep)


def follow_progress():
    """The program of E2 for the 30 minutes of the prediction, with its progress recorded."""
    return plain(ten_bar(), 0.5)


def e2():
    """E2: HiGHS on the plain program, one hour, twice the time of the prediction."""
    r = plain(ten_bar())
    return dict(r, e2=r["status"] == "Optimal" and r["seconds"] <= 1800 and abs(r["mass"] / 2490.56 - 1) <= 1e-4)


def e6_three():
    """Three bays, plain program, one hour."""
    return dict(bays=3, bars=15, load=float(-bays(3).f.min()), **plain(bays(3)))


def e6():
    """E6: one, two and three bays, plain program. Two bays is the ten-bar truss of E2 with its published load."""
    one = dict(bays=1, bars=5, load=float(-bays(1).f.min()), **plain(bays(1)))
    two, three = dict(bays=2, bars=10, load=float(-ten_bar().f.min()), **load("e2")), load("e6_three")
    s = [r["seconds"] for r in (one, two, three)]
    return dict(rows=[one, two, three], e6=s[1] >= 5 * s[0] and (three["status"] != "Optimal" or s[2] >= 10 * s[1]))


def follow_bays():
    """The own search in force space on one to four bays."""
    rows = []
    for n in (1, 2, 3, 4):
        t = bays(n)
        d, m, _ = local_search(t, np.full(t.m, len(SIZES) - 1), **LIMITS)
        r = tree_search(t, start_design=d, **LIMITS, max_seconds=900)
        rows.append(dict(bays=n, bars=t.m, redundant=t.redundancy, start=m, mass=r.mass, lower=r.lower, nodes=r.nodes, seconds=r.seconds, status=r.status, use=uses(t, SIZES[r.index])["worst"]))
    return dict(rows=rows)


def follow_relaxation():
    """Why force space helps: value of the linear relaxation when the redundant forces are known more closely."""
    from engopt.catalogue import _highs
    t = ten_bar()
    best = float(t.mass(PUBLISHED * INCH2))
    M = Model(t, SIZES, cutoff=best, **LIMITS)
    box, rows = shrink(M, M.root), []

    def value(b):
        p = M.program(b, integer=False)
        if p is None:
            return np.inf
        h = _highs()
        h.passModel(p[0])
        h.run()
        return h.getInfo().objective_function_value * M.unit if h.modelStatusToString(h.getModelStatus()) == "Optimal" else np.inf
    rows.append(dict(cells=0, lower=value(M.root)))
    for n in (1, 2, 4, 8, 16, 32, 64):
        E = [np.linspace(*b, n + 1) for b in box]
        v = [value(np.array([[E[0][i], E[0][i + 1]], [E[1][j], E[1][j + 1]]])) for i in range(n) for j in range(n)]
        rows.append(dict(cells=n, lower=min(v), left=int(np.sum(np.array(v) < best))))
    return dict(rows=rows, root=(M.root / M.F).tolist(), box=(box / M.F).tolist(), best=best)


# ---------------------------------------------------------------- F: uncertain insulation data

C, BOX = Insulation(), DataBox()
GRID = dict(t2_max=0.12, grid=9)


def volumes(c, t1, t2):
    v = pipe_by_volumes(c.radius, [(t1, lambda T: P.polyval(T, c.wool)), (t2, lambda T: P.polyval(T, c.foam))], float(c.hot), float(c.air), c.h, c.emissivity)
    Ti, _, q = (float(s) for s in c.state(t1, t2))
    return dict(interface=Ti, heat=q, interface_error=abs(v["interfaces"][0] - Ti), heat_error=abs(v["heat_in"] / q - 1))


def describe(t1, t2, z):
    T = hottest(C, BOX, t1, t2, z)
    bad = float((T > C.limit).mean())
    W = BOX.case(C, WORST)
    return dict(wool_mm=t1 * 1e3, foam_mm=t2 * 1e3, cost=float(C.cost(t1, t2)), violations=bad, hottest=float(interface(W, t1, t2)), nominal=volumes(C, t1, t2), worst=volumes(W, t1, t2), quantiles=np.quantile(T, np.linspace(0, 1, 101)).tolist(),
                mean_cost=float(np.mean(BOX.case(C, z).cost(t1, t2))))


def useful(z):
    """Drop cases that another case beats in every respect: they can never be the hottest."""
    s = z * WORST
    return z[[not np.any(np.all(s >= r, axis=1) & np.any(s > r, axis=1)) for r in s]]


def f1():
    """F1 to F5."""
    rng = np.random.default_rng(SEED)
    fresh, tune = rng.uniform(-1, 1, (20000, 4)), rng.uniform(-1, 1, (20000, 4))
    W = BOX.case(C, WORST)
    a = cheapest_safe(C, lambda t1, t2: float(interface(C, t1, t2)), **GRID)
    b = cheapest_safe(C, lambda t1, t2: float(interface(W, t1, t2)), **GRID)
    rare = tune[(tune * WORST).sum(axis=1) > 0]                # the hottest cases lie in this half; checked by `chance_level`
    k = len(tune) - int(0.01 * len(tune))                      # rank that leaves one per cent above

    def quantile(t1, t2, z=rare):
        return float(np.sort(hottest(C, BOX, t1, t2, z))[k - len(tune) + len(z) - 1])
    d = cheapest_safe(C, quantile, **GRID)
    full = float(np.sort(hottest(C, BOX, d[0], d[1], tune))[k - 1])
    # wool alone, no limit needed
    r = minimize_scalar(lambda t: float(C.cost(t, 0.0)), bounds=(0.05, 0.5), method="bounded", options=dict(xatol=1e-8))
    designs = dict(nominal=describe(*a[:2], fresh), robust=describe(*b[:2], fresh), chance=describe(*d[:2], fresh))
    # F2: search for something hotter than the corner
    worst_gap, rows = -np.inf, []
    for t1, t2 in zip(rng.uniform(0.02, 0.25, 20), rng.uniform(0.005, 0.15, 20)):
        corner = float(interface(W, t1, t2))
        found = float(hottest(C, BOX, t1, t2, fresh[:5000]).max())
        for z0 in rng.uniform(-1, 1, (5, 4)):
            s = minimize(lambda z: -float(interface(BOX.case(C, z), t1, t2)), z0, bounds=[(-1, 1)] * 4, method="L-BFGS-B")
            found = max(found, -float(s.fun))
        rows.append(dict(wool=t1, foam=t2, corner=corner, found=found))
        worst_gap = max(worst_gap, found - corner)
    # F5: designs from 100 random cases
    share, thick = [], []
    for _ in range(200):
        z = useful(rng.uniform(-1, 1, (100, 4)))
        s = cheapest_safe(C, lambda t1, t2: float(hottest(C, BOX, t1, t2, z).max()), **GRID)
        share.append(float((hottest(C, BOX, s[0], s[1], fresh) > C.limit).mean()))
        thick.append([s[0] * 1e3, s[1] * 1e3, s[2]])
    share = np.array(share)
    A, B, D = (designs[k]["cost"] for k in ("nominal", "robust", "chance"))
    checks = [x[s] for x in designs.values() for s in ("nominal", "worst")]
    return dict(designs=designs, wool_only=dict(wool_mm=r.x * 1e3, cost=float(r.fun)), chance_level=full, search=rows, search_gap=worst_gap, scenario=dict(share=share.tolist(), designs=thick),
                scenario_mean=float(share.mean()), scenario_above=float((share > 0.01).mean()), robust_extra=B / A - 1, chance_extra=D / A - 1, chance_saving=1 - D / B,
                f1=0.4 <= designs["nominal"]["violations"] <= 0.6, f2=worst_gap <= 0.01, f3=B / A - 1 < 0.03 and B < r.fun, f4=0 <= 1 - D / B < 0.01,
                f5=0.005 <= share.mean() <= 0.015 and 0.30 <= (share > 0.01).mean() <= 0.45,
                g2=max(c["interface_error"] for c in checks) <= 0.1 and max(c["heat_error"] for c in checks) <= 1e-3)


def f6():
    """F6: uncertain heat price, with the data certain."""
    lo, hi = 0.04, 0.16
    at = lambda p: cheapest_safe(replace(C, heat_price=p), lambda t1, t2: float(interface(C, t1, t2)), **GRID)
    rng = np.random.default_rng(SEED)
    prices = rng.uniform(lo, hi, 20000)
    mean = at(float(prices.mean()))
    # expected cost by brute force over the sample, not by its mean
    unit = C.watt / C.heat_price
    q = lambda t1, t2: float(C.state(t1, t2)[2])

    def expected(t2):
        t1 = least_wool(C, t2, lambda a, b: float(interface(C, a, b)))
        s = minimize_scalar(lambda x: C.material(x, t2) + np.mean(unit * prices * q(x, t2)), bounds=(t1, t1 + 0.3), method="bounded", options=dict(xatol=1e-7))
        e = C.material(t1, t2) + np.mean(unit * prices * q(t1, t2))
        return (float(e), t1) if e <= s.fun else (float(s.fun), float(s.x))
    s = minimize_scalar(lambda t: expected(t)[0], bounds=(0.03, 0.12), method="bounded", options=dict(xatol=1e-7))
    sto = (expected(s.x)[1], float(s.x))
    ends = [at(p) for p in (lo, hi)]
    best = [e[2] for e in ends]
    # the regret is convex in the price, so its largest value lies at an end
    a, b = lo, hi
    for _ in range(30):
        m = (a + b) / 2
        r = price_regret(C, [at(m)[:2]], (lo, hi), best)[0]
        a, b = (m, b) if r[1] > r[0] else (a, m)
    mm = at((a + b) / 2)
    grid = [least_wool(C, t, lambda x, y: float(interface(C, x, y))) for t in np.linspace(0.02, 0.12, 41)]
    D = np.array([[g + d, t] for g, t in zip(grid, np.linspace(0.02, 0.12, 41)) for d in np.linspace(0, 0.1, 41)])
    G = price_regret(C, D, (lo, hi), best).max(axis=1)
    grid_p = np.linspace(lo, hi, 25)
    opt = [at(p) for p in grid_p]
    cost = lambda d, p: float(C.material(*d) + unit * p * q(*d))
    table = {k: [cost(d[:2], p) / o[2] - 1 for p, o in zip(grid_p, opt)] for k, d in dict(nominal=at(0.08), mean=mean, minimax=mm).items()}
    reg = max(price_regret(C, [mm[:2]], (lo, hi), best)[0] / np.array(best))
    return dict(mean=mean, stochastic=sto, minimax=dict(price=(a + b) / 2, design=mm, largest=float(price_regret(C, [mm[:2]], (lo, hi), best)[0].max()), relative=float(reg)), grid_largest=float(G.min()),
                prices=grid_p.tolist(), optima=opt, regret=table, f6=max(abs(mean[0] - sto[0]), abs(mean[1] - sto[1])) <= 1e-4 and reg < 0.02)


# ---------------------------------------------------------------- L: differentiating through an optimizer

NAMES = ["wool conductivity", "foam conductivity", "pipe temperature", "air temperature", "foam limit", "wool price", "foam price", "heat price"]
THETA = np.array([1.0, 1.0, C.hot, C.air, C.limit, C.wool_price, C.foam_price, C.heat_price])


def design_with(theta):
    s, r, hot, air, limit, pw, pf, ph = theta
    return replace(C, wool=tuple(k * s for k in C.wool), foam=tuple(k * r for k in C.foam), hot=hot, air=air, limit=limit, wool_price=pw, foam_price=pf, heat_price=ph)


def insulation_kkt(x, theta):
    """The scaled insulation problem as a function of design and data together."""
    c = design_with(theta)
    t1, t2, Ti, Ts, q = x[0] * 0.1, x[1] * 0.1, x[2] * 100, x[3] * 100, x[4] * 100
    return (c.material(t1, t2) + c.watt * q) / 100, [(Ti - c.limit) / 100, -x[0], -x[1]], [r / 100 for r in c.balances(t1, t2, Ti, Ts, q)]


def resolve(theta):
    return get_solver("sqp", gtol=1e-12, ctol=1e-13).solve(insulation_problem(design_with(theta))).x


def l1():
    """L1 and L2."""
    x = resolve(THETA)
    t = time.perf_counter()
    d = solution_derivative(insulation_kkt, x, THETA)
    seconds = time.perf_counter() - t
    t, rows, worst = time.perf_counter(), [], 0.0
    for i, name in enumerate(NAMES):
        h = 1e-3 * THETA[i]
        e = np.eye(8)[i] * h
        fd = (resolve(THETA + e) - resolve(THETA - e)) / (2 * h)
        fd2 = (resolve(THETA + e / 2) - resolve(THETA - e / 2)) / h
        fd = (4 * fd2 - fd) / 3                                # Richardson: removes the h^2 error
        err = np.abs(fd - d.dx[:, i]).max() / np.abs(d.dx[:, i]).max()
        worst = max(worst, float(err))
        # per 1 % of the value, for a table
        rows.append(dict(data=name, value=THETA[i], wool_mm=float(d.dx[0, i] * THETA[i]), foam_mm=float(d.dx[1, i] * THETA[i]), cost=float(d.df[i] * THETA[i]), error=float(err)))
    fd_seconds = time.perf_counter() - t
    # L2: raise the limit until it no longer matters
    free = resolve(np.r_[THETA[:4], 400.0, THETA[5:]])
    kink = float(free[2] * 100)
    at = lambda L: resolve(np.r_[THETA[:4], L, THETA[5:]])
    h = 0.05
    left = (at(kink)[0] - at(kink - h)[0]) / h * 100           # mm per K
    right = (at(kink + h)[0] - at(kink)[0]) / h * 100
    inside = solution_derivative(insulation_kkt, at(kink - h), np.r_[THETA[:4], kink - h, THETA[5:]]).dx[0, 4] * 100
    try:
        y = free.copy()
        solution_derivative(insulation_kkt, y, np.r_[THETA[:4], kink, THETA[5:]])
        refused = False
    except NoDerivative:
        refused = True
    L = np.linspace(110, kink + 15, 40)
    X = np.array([at(v) for v in L])
    return dict(design=x.tolist(), rows=rows, worst=worst, residual=d.residual, seconds=seconds, resolve_seconds=fd_seconds, kink=dict(limit=kink, left=left, right=right, implicit=float(inside), refused=refused),
                curve=dict(limit=L.tolist(), wool_mm=(X[:, 0] * 100).tolist(), foam_mm=(X[:, 1] * 100).tolist()),
                l1=worst <= 1e-4, l2=abs(left - right) > 0.1 * max(abs(left), abs(right)))


A, B = two_masses()
CONTROL = dict(Q=np.eye(4), R=0.1, horizon=3, limit=1.0)
START = np.eye(4)[np.tril_indices(4)]


def controller(horizon=3):
    return Controller(A, B, CONTROL["Q"], CONTROL["R"], horizon, CONTROL["limit"])


def train(c, X, record=None):
    _, both = training_problem(c, X)

    def fun(theta):
        f, g = both(theta)
        if record is not None:
            record.append(f)
        return f, g
    r = minimize(fun, START, jac=True, method="L-BFGS-B", options=dict(maxiter=300, ftol=1e-12, gtol=1e-7))
    L = unpack(r.x, 4)
    return L @ L.T, r


def l3():
    """L3 to L6: learning a terminal cost."""
    c, rng = controller(), np.random.default_rng(SEED)
    X, Y = rng.uniform(-2, 2, (100, 4)), rng.uniform(-2, 2, (1000, 4))
    Z = 2 * rng.uniform(-2, 2, (1000, 4))
    trace = []
    P1, r = train(c, X, trace)
    value, _ = training_problem(c, X)
    calls = []

    def counted(theta):
        calls.append(value(theta))
        return calls[-1]
    minimize(counted, START, method="Nelder-Mead", options=dict(maxfev=6000, maxiter=6000, adaptive=True))
    goal = 1.01 * min(min(trace), min(calls))
    # one call with gradient is counted as two closed loops, forwards and backwards
    grad_runs = 2 * (int(np.argmax(np.array(trace) <= goal)) + 1) if min(trace) <= goal else None
    nm_runs = int(np.argmax(np.array(calls) <= goal)) + 1 if min(calls) <= goal else None
    laws = {"none": np.zeros((4, 4)), "Riccati": c.riccati, "learned": P1}
    out = {}
    for name, S, steps, N in (("training", X, 80, 60), ("held out", Y, 80, 60), ("twice as large", Z, 160, 100)):
        ref, gap = c.best_possible(S, N)
        costs = {k: c.run(P, S, steps)[2] for k, P in laws.items()}
        out[name] = dict(reference=float(ref.mean()), largest_gap=float((gap / ref).max()), mean={k: float(v.mean()) for k, v in costs.items()},
                         excess={k: float(v.mean() / ref.mean() - 1) for k, v in costs.items()}, worst={k: float((v / ref - 1).max()) for k, v in costs.items()},
                         better=float((costs["learned"] < costs["Riccati"]).mean()))
        if name == "held out":
            d = costs["Riccati"] - costs["learned"]
            boot = np.random.default_rng(SEED).integers(0, len(d), (10000, len(d)))
            lead = d[boot].sum(axis=1) / costs["Riccati"][boot].sum(axis=1)
            out[name]["lead"] = [float(d.sum() / costs["Riccati"].sum()), *map(float, np.quantile(lead, [0.025, 0.975]))]
            i = np.random.default_rng(0).choice(1000, 200, replace=False)
            out[name]["points"] = dict(reference=ref[i].tolist(), **{k: v[i].tolist() for k, v in costs.items()})
    h, far = out["held out"], out["twice as large"]
    _, _, K, _, _ = c.table(P1)
    free = K[len(c.patterns) // 2][0]
    limited = float(np.mean([abs(c.solve(P1, Y)[0][:, 0]) >= 1 - 1e-12]))
    # the same gradient by the general routine, on one state
    x0 = Y[0] / 20
    U, _ = c.solve(P1, x0[None])
    H, Lx, *_ = c.table(P1)

    def qp(u, th):
        P = [[th[0], 0, 0, 0], [0, th[1], 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        xN = [sum(c.FN[i, j] * x0[j] for j in range(4)) + sum(c.GN[i, j] * u[j] for j in range(3)) for i in range(2)]
        f = sum(H[i, j] * u[i] * u[j] for i in range(3) for j in range(3)) * 0.5 + sum(float(Lx[i] @ x0) * u[i] for i in range(3))
        f = f + sum((P[i][i] - P1[i, i]) * xN[i] * xN[i] for i in range(2)) * 0.5
        return f, [u[i] - 1 for i in range(3)] + [-u[i] - 1 for i in range(3)], []
    general = solution_derivative(qp, U[0], np.diag(P1)[:2]).dx[0]
    Z0 = c.table(P1)[4][len(c.patterns) // 2]
    xN = c.FN @ x0 + c.GN @ U[0]
    special = np.array([-(Z0[0] @ c.GN[i]) * xN[i] for i in range(2)])
    return dict(P=P1.tolist(), riccati=c.riccati.tolist(), sets=out, trace=trace, simplex=np.minimum.accumulate(calls)[:: 5].tolist(), goal=goal, grad_runs=grad_runs, simplex_runs=nm_runs, simplex_best=min(calls), gradient_best=min(trace),
                message=str(r.message), radius=float(np.abs(np.linalg.eigvals(A + B @ free[None])).max()), at_limit=limited, cross_check=float(np.abs(general - special).max() / np.abs(special).max()),
                removed=1 - (h["mean"]["learned"] - h["reference"]) / (h["mean"]["none"] - h["reference"]),
                l3=(h["mean"]["learned"] - h["reference"]) <= 0.2 * (h["mean"]["none"] - h["reference"]), l4=1 - h["mean"]["learned"] / h["mean"]["Riccati"] >= 0.005,
                l5=grad_runs is not None and (nm_runs is None or nm_runs >= 3 * grad_runs), l6=far["excess"]["learned"] >= 2 * h["excess"]["learned"])


def follow_horizon():
    """Is learning worth it? The plain alternative is a longer horizon with the Riccati cost."""
    Y = np.random.default_rng(SEED + 1).uniform(-2, 2, (1000, 4))
    ref = controller().best_possible(Y)[0].mean()
    rows = []
    for N in range(1, 8):
        c = controller(N)
        rows.append(dict(horizon=N, pieces=3**N, riccati=c.run(c.riccati, Y)[0] / ref - 1, none=c.run(np.zeros((4, 4)), Y)[0] / ref - 1))
    P = np.array(load("l3")["P"])
    return dict(rows=rows, learned=controller().run(P, Y)[0] / ref - 1)


def follow_who():
    """For which starts is the learned cost better than the Riccati cost? Held-out starts of L3."""
    c, rng = controller(), np.random.default_rng(SEED)
    P1, _, Y = np.array(load("l3")["P"]), rng.uniform(-2, 2, (100, 4)), rng.uniform(-2, 2, (1000, 4))
    ref, a, b = c.best_possible(Y)[0], c.run(P1, Y)[2], c.run(c.riccati, Y)[2]
    d = (a - b) / ref
    quarters = [dict(reference=float(ref[i].mean()), better=float((d[i] < 0).mean()), learned=float(a[i].sum() / ref[i].sum() - 1), riccati=float(b[i].sum() / ref[i].sum() - 1)) for i in np.array_split(np.argsort(ref), 4)]
    small = c.run(P1, Y / 40)[2].mean() / c.run(c.riccati, Y / 40)[2].mean() - 1
    return dict(quarters=quarters, gain=float(np.median(-d[d < 0])), loss=float(np.median(d[d > 0])), small=float(small))


def follow_training():
    """How many training starts are needed? Five training sets of each size."""
    c = controller()
    Y = np.random.default_rng(SEED + 1).uniform(-2, 2, (1000, 4))
    ref = c.best_possible(Y)[0].mean()
    rows = []
    for n in (3, 10, 30, 100):
        ex, tr = [], []
        for s in range(5):
            X = np.random.default_rng([SEED, n, s]).uniform(-2, 2, (n, 4))
            P1, r = train(c, X)
            ex.append(c.run(P1, Y)[0] / ref - 1)
            tr.append(float(r.fun / c.best_possible(X)[0].mean() - 1))
        rows.append(dict(starts=n, held_out=ex, training=tr))
    return dict(rows=rows, riccati=c.run(c.riccati, Y)[0] / ref - 1)


EXPERIMENTS = dict(e1=e1, e2=e2, e6_three=e6_three, e6=e6, f1=f1, f6=f6, l1=l1, l3=l3, follow_bays=follow_bays, follow_relaxation=follow_relaxation, follow_horizon=follow_horizon, follow_training=follow_training, follow_progress=follow_progress, follow_who=follow_who)
LONG = ("e2", "e6_three", "e6", "follow_progress")


def main(names=None, out=None):
    global OUT
    OUT = Path(out or OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assumptions.json").write_text(json.dumps(dict(box=asdict(BOX), heat_price=[0.04, 0.16], catalogue_in2=(SIZES / INCH2).tolist()), indent=1), encoding="utf-8")
    for name in names or [k for k in EXPERIMENTS if k not in LONG]:
        t = time.time()
        res = EXPERIMENTS[name]()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") and np.ndim(o) == 0 else o.tolist()), encoding="utf-8")
        print(f"{name}: {time.time() - t:.1f} s", {k: v for k, v in res.items() if isinstance(v, (bool, np.bool_))}, flush=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
