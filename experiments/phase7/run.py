"""Phase 7 experiments: open items of the specification, benchmark on the engineering cases, sensitivities, libraries.
Writes one JSON per experiment to results/phase7/.

    python experiments/phase7/run.py            # everything
    python experiments/phase7/run.py n1 n4      # selected ones

Thresholds are those of PREDICTIONS_PHASE7.md. Experiments named follow_* were added afterwards.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from engopt import Budget, Problem, ProblemClass, get_solver, verify_kkt
from engopt.bench import holm, performance_profile, wilson
from engopt.bench.constrained import perturbed_starts, solved
from engopt.models import Cantilever, Insulation, beam_problem, insulation_problem, ten_bar, truss_problem
from engopt.models.drone import Quadrotor
from engopt.models.truss import A_MIN, DISPLACEMENT, INCH2, STRESS
from engopt.problems.constrained import CONSTRAINED
from engopt.problems.unconstrained import extended_rosenbrock
from engopt.record import Stop, environment
from engopt.routing import exhaustive, program
from engopt.solvers import ProblemMismatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase7"
SEED, KIP = 2026, 4448.2216152605


def stored(phase, name):
    return json.loads((ROOT / "results" / f"phase{phase}" / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- N1, N2: open items

def diagonal_quadratic(n, kappa=1e4):
    ev = np.logspace(0, np.log10(kappa), n)
    return Problem(f"diagonal quadratic n={n}", n, lambda x: 0.5 * float(ev @ (x * x)), ProblemClass.CONVEX_QP, np.ones(n), lambda x: ev * x)


def chained_rosenbrock(n):
    def f(x):
        return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

    def grad(x):
        r, g = x[1:] - x[:-1] ** 2, np.zeros(n)
        g[:-1] = -400 * x[:-1] * r - 2 * (1 - x[:-1])
        g[1:] += 200 * r
        return g
    return Problem(f"chained Rosenbrock n={n}", n, f, ProblemClass.NLP, np.ones(n) * 0.5, grad)


def n1():
    """N1: BFGS against L-BFGS as the dimension grows. 30 random starts, one timed run each, one thread."""
    from threadpoolctl import threadpool_limits
    rows, makers = [], {"quadratic": (diagonal_quadratic, lambda r, n: r.uniform(-1, 1, n)), "Rosenbrock": (chained_rosenbrock, lambda r, n: r.uniform(0.5, 1.5, n))}
    solvers = {"BFGS": lambda: get_solver("bfgs", gtol=1e-5), "L-BFGS": lambda: get_solver("lbfgs", gtol=1e-5),
               "SciPy BFGS": lambda: get_solver("scipy", method="BFGS", gtol=1e-5), "SciPy L-BFGS-B": lambda: get_solver("scipy", method="L-BFGS-B", gtol=1e-5)}
    with threadpool_limits(1):
        for name, (make, draw) in makers.items():
            for n in (10, 30, 100, 300, 1000):
                rng, p = np.random.default_rng(SEED), make(n)
                X = [draw(rng, n) for _ in range(30)]
                for s, new in solvers.items():
                    if s == "SciPy BFGS" and n > 300:           # about a minute per run; not part of the prediction
                        continue
                    R = [new().solve(p, x, Budget(work=1e6, max_iter=50000)) for x in X]
                    g = [float(np.abs(p.grad(r.x)).max()) for r in R]
                    rows.append(dict(problem=name, n=n, solver=s, reached=sum(v <= 1e-5 for v in g), iterations=float(np.median([r.iterations for r in R])),
                                     seconds=float(np.median([r.seconds for r in R])), seconds_q25=float(np.quantile([r.seconds for r in R], 0.25)), seconds_q75=float(np.quantile([r.seconds for r in R], 0.75))))
    T = {(r["problem"], r["n"], r["solver"]): r for r in rows}
    more = {k: all(T[k, n, "L-BFGS"]["iterations"] >= T[k, n, "BFGS"]["iterations"] for n in (30, 100, 300, 1000)) for k in makers}
    faster = {k: T[k, 1000, "L-BFGS"]["seconds"] < T[k, 1000, "BFGS"]["seconds"] for k in makers}
    return dict(rows=rows, more_iterations=more, faster=faster, n1=all(more.values()) and all(faster.values()))


def follow_scaling():
    """Why BFGS needed more iterations than L-BFGS in N1: its first matrix is scaled once, L-BFGS rescales in every step."""
    rows = []
    for name, make, lo, hi in (("quadratic", diagonal_quadratic, -1, 1), ("Rosenbrock", chained_rosenbrock, 0.5, 1.5)):
        for n in (30, 100, 300):
            p, rng = make(n), np.random.default_rng(SEED)
            X = [rng.uniform(lo, hi, n) for _ in range(30)]
            row = dict(problem=name, n=n)
            for label, new in (("scaled once", lambda: get_solver("bfgs", gtol=1e-5)), ("not scaled", lambda: get_solver("bfgs", gtol=1e-5, scale_first=False)), ("L-BFGS", lambda: get_solver("lbfgs", gtol=1e-5))):
                row[label] = float(np.median([new().solve(p, x, Budget(work=1e6, max_iter=50000)).iterations for x in X]))
            rows.append(row)
    return dict(rows=rows)


def single(p):
    """The same problem, but f and its gradient are evaluated in 32 bits."""
    f32 = lambda x: float(np.float32(p.f(np.asarray(x, np.float32))))
    return replace(p, name=p.name + " (32 bit)", f=f32, grad=lambda x: np.asarray(p.grad(np.asarray(x, np.float32)), np.float32).astype(float), hess=None)


def n2():
    """N2: what 32-bit evaluation does to BFGS on Rosenbrock's function."""
    p, X = extended_rosenbrock(2), np.random.default_rng(SEED).uniform(-2, 2, (100, 2))
    rows = {}
    for k, q in (("64 bit", p), ("32 bit", single(p))):
        R = [get_solver("bfgs").solve(q, x, Budget(work=1e4)) for x in X]
        last = [np.abs(r.x - 1).max() for r in R]
        rows[k] = dict(tolerance=sum(r.stop is Stop.GRADIENT for r in R), error=float(np.median(last)), worst=float(max(last)), gradient=float(np.median([r.grad_norm for r in R])),
                       stops={s.name: sum(r.stop is s for r in R) for s in {r.stop for r in R}})
    kind = str(np.asarray(p.f(np.ones(2, np.float32) * 0.3)).dtype)
    return dict(rows=rows, dtype=kind, n2=rows["32 bit"]["tolerance"] < 5 and rows["64 bit"]["tolerance"] >= 95 and rows["32 bit"]["error"] < 1e-2 and kind == "float32")


def follow_precision():
    """N2 again without the luck of Rosenbrock's function: its minimizer (1, 1) and its value 0 are exact in 32 bits.
    Here the minimizer is (1/3, 1/3) and the minimum is 1."""
    base = extended_rosenbrock(2)
    p = replace(base, name="shifted Rosenbrock", f=lambda x: base.f(x + np.asarray(2 / 3, x.dtype)) + np.asarray(1, x.dtype), grad=lambda x: base.grad(x + np.asarray(2 / 3, x.dtype)))
    X, rows = np.random.default_rng(SEED).uniform(-2, 2, (100, 2)) - 2 / 3, []
    for k, q in (("64 bit", p), ("32 bit", single(p))):
        for solver, new in (("own BFGS", lambda: get_solver("bfgs")), ("SciPy BFGS", lambda: get_solver("scipy", method="BFGS"))):
            R = [new().solve(q, x, Budget(work=1e4)) for x in X]
            e, g = [np.abs(r.x - 1 / 3).max() for r in R], [np.abs(p.grad(r.x)).max() for r in R]
            rows.append(dict(precision=k, solver=solver, tolerance=sum(v <= 1e-8 for v in g), gradient=float(np.median(g)), error=float(np.median(e)), worst=float(max(e))))
    return dict(rows=rows)


# ---------------------------------------------------------------- N3: benchmark on the engineering cases

CASES = ("beam", "beam, buckling formula", "truss", "truss, loads 150/50", "insulation")
MAKE = {"SQP": partial(get_solver, "sqp"), "SQP, BFGS": partial(get_solver, "sqp", hessian="bfgs"), "augmented Lagrangian": partial(get_solver, "auglag"),
        "barrier": partial(get_solver, "barrier"), "SLSQP": partial(get_solver, "scipy-c"), "trust-constr": partial(get_solver, "scipy-c", method="trust-constr"), "IPOPT": partial(get_solver, "ipopt")}
OWN = ("SQP", "SQP, BFGS", "augmented Lagrangian", "barrier")


def truss_case(name):
    return ten_bar(((2, -150 * KIP), (4, -150 * KIP), (1, 50 * KIP), (3, 50 * KIP))) if "150" in name else ten_bar()


def case_starts(name, m=100):
    rng = np.random.default_rng(SEED)
    if name.startswith("beam"):
        box = np.log([[0.005, 0.2], [0.005, 0.4]])
        X = rng.uniform(box[:, 0], box[:, 1], (m, 2))
        return np.sort(X, axis=1)                           # the buckling formula has no meaning for flat sections
    if name.startswith("truss"):
        return np.exp(rng.uniform(0, np.log(35), (m, 10))) * INCH2
    return np.exp(rng.uniform(np.log(0.005), np.log(0.4), (m, 2)))


def case_problem(name, start, solver):
    """The problem in the form suited to the solver, and how to read a design from its variables."""
    if name.startswith("beam"):
        c = Cantilever(max_ratio=None, buckling_safety=2.0) if "buckling" in name else Cantilever()
        return beam_problem(c, start=np.exp(start))
    if name.startswith("truss"):
        return truss_problem(truss_case(name), form="simultaneous" if solver in ("IPOPT", "SQP") else "nested", a0=start, displacement=DISPLACEMENT)
    return insulation_problem(Insulation(), start=tuple(start))


def value_and_violation(name, p, x):
    """Objective and largest violation, for the truss judged on the areas alone."""
    if name.startswith("truss"):
        a = p.meta["area"](x)
        if not np.all(np.isfinite(a)) or np.any(a <= 0):
            return np.nan, np.inf
        judge = truss_problem(truss_case(name), displacement=DISPLACEMENT)
        return float(truss_case(name).mass(a)), float(max(np.append(judge.g(a / 1e-2), judge.lower - a / 1e-2).max(), 0))
    parts = [np.max(p.g(x), initial=0) if p.g else 0, np.max(np.abs(p.h(x)), initial=0) if p.h else 0]
    parts += [np.max(p.lower - x, initial=0)] if p.lower is not None else []
    parts += [np.max(x - p.upper, initial=0)] if p.upper is not None else []
    return float(p.f(x)) * (100 if name == "insulation" else 1), float(max(parts))


def targets(name):
    """Values of the verified local minima, best first, from Phases 3 and 4 and from SQP for the convex beams."""
    if name.startswith("truss"):
        return [d["mass"] for d in stored(3, "t1")["designs"]["loads 150/50" if "150" in name else "classical"]]
    if name == "insulation":
        b = stored(4, "b1")
        return [b["designs"]["full"]["cost"], b["wool_only"]["cost"]]
    p = case_problem(name, np.log([0.04, 0.12]), "SQP")
    r = get_solver("sqp", gtol=1e-10, ctol=1e-11).solve(p)
    assert verify_kkt(p, r.x).kind == "local minimum"
    return [r.f]


def _case(job):
    name, solver = job
    rows = []
    for s in case_starts(name):
        p = case_problem(name, s, solver)
        t = time.perf_counter()
        try:
            r = MAKE[solver]().solve(p, budget=Budget(work=2e4, max_iter=1000))
        except ProblemMismatch:                             # no equality constraints for the barrier, no Hessian in the nested truss
            return None
        dt = time.perf_counter() - t
        f, v = value_and_violation(name, p, r.x) if np.all(np.isfinite(r.x)) else (np.nan, np.inf)
        rows.append(dict(f=f, violation=v, stop=r.stop.name, iterations=r.iterations, work=r.work, nf=r.nf, ng=r.ng, nh=r.nh, nc=r.nc, nj=r.nj, seconds=dt))
    return rows


def n3():
    """N3: seven solvers on five engineering problems, 100 shared starts."""
    jobs = [(c, s) for c in CASES for s in MAKE]
    with ProcessPoolExecutor(max_workers=2) as ex:
        runs = dict(zip(jobs, ex.map(_case, jobs)))
    goal, table = {c: targets(c) for c in CASES}, []
    ok = {}
    for (c, s), rows in runs.items():
        if rows is None:
            continue
        hit = np.array([[r["violation"] <= 1e-6 and abs(r["f"] / g - 1) <= 1e-5 for g in goal[c]] for r in rows])
        good = hit.any(axis=1)
        ok[c, s] = good
        w = [r["work"] for r, g in zip(rows, good) if g]
        table.append(dict(case=c, solver=s, solved=int(good.sum()), interval=wilson(int(good.sum()), 100), best=int(hit[:, 0].sum()), claimed=sum(r["stop"] == "KKT" for r in rows),
                          wrong_claims=sum(r["stop"] == "KKT" and not g for r, g in zip(rows, good)), median_work=float(np.median(w)) if w else None,
                          median_iterations=float(np.median([r["iterations"] for r, g in zip(rows, good) if g])) if w else None,
                          median_ms=float(np.median([r["seconds"] for r, g in zip(rows, good) if g])) * 1e3 if w else None,
                          median_violation=float(np.median([r["violation"] for r in rows]))))
    # paired tests of every own solver against the two libraries that pass, with Holm's correction
    paired = []
    for c in CASES:
        for own in OWN:
            for lib in ("SLSQP", "IPOPT"):
                if (c, own) in ok:
                    a, b = int((ok[c, own] & ~ok[c, lib]).sum()), int((ok[c, lib] & ~ok[c, own]).sum())
                    paired.append(dict(case=c, own=own, library=lib, only_own=a, only_library=b, p=float(binomtest(a, a + b).pvalue) if a + b else 1.0))
    for r, q in zip(paired, holm([r["p"] for r in paired])):
        r["p_holm"] = float(q)
    # performance profile over the solvers that accept all cases
    names = [s for s in MAKE if all((c, s) in ok for c in CASES)]
    cost = np.array([[runs[c, s][i]["work"] if ok[c, s][i] else np.inf for s in names] for c in CASES for i in range(100)])
    grid = np.geomspace(1, 100, 61)
    T = {(r["case"], r["solver"]): r["solved"] for r in table}
    return dict(table=table, targets=goal, paired=paired, profile=dict(solvers=names, factor=grid.tolist(), share=performance_profile(cost, grid).tolist()),
                runs={f"{c}|{s}": [{k: r[k] for k in ("f", "violation", "stop", "iterations", "work")} for r in rows] for (c, s), rows in runs.items() if rows},
                n3=all(T[c, s] >= 95 for c in CASES for s in ("SLSQP", "IPOPT")) and min(T[k] for k in T if k[1] in OWN) < 80)


# ---------------------------------------------------------------- N4, N5: sensitivity

def elasticity(value, x, h=1e-3):
    """d log value / d log x by central differences with one step of Richardson's extrapolation."""
    d = lambda h: (np.log(value(x * (1 + h))) - np.log(value(x * (1 - h)))) / (np.log1p(h) - np.log1p(-h))
    return float((4 * d(h / 2) - d(h)) / 3)


def beam_value(**kw):
    p = beam_problem(replace(Cantilever(), **kw), start=(0.036, 0.107))
    return get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(p).f


TRUSS0 = ten_bar()
AREAS = {"best": 0, "second": 1}


def truss_value(which="best", **kw):
    d = dict(load=1.0, E=TRUSS0.E, density=TRUSS0.density, stress=STRESS, displacement=DISPLACEMENT, a_min=A_MIN, size=1.0) | kw
    t = replace(TRUSS0, nodes=np.asarray(TRUSS0.nodes) * d["size"], loads=np.asarray(TRUSS0.loads) * d["load"], E=d["E"], density=d["density"])
    a = np.array(stored(3, "t1")["designs"]["classical"][AREAS[which]]["areas"])
    p = truss_problem(t, displacement=d["displacement"], stress=d["stress"], a_min=d["a_min"], a0=a, form="simultaneous")
    r = get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(p)
    return float(t.mass(p.meta["area"](r.x)))


def insulation_value(**kw):
    c = Insulation()
    kw = dict(kw)
    for layer in ("wool", "foam"):
        if layer in kw:
            kw[layer] = tuple(k * kw[layer] for k in getattr(c, layer))
    return get_solver("sqp", gtol=1e-11, ctol=1e-12).solve(insulation_problem(replace(c, **kw))).f * 100


def drone_value(distance=400.0, **kw):
    return replace(Quadrotor(), **kw).leg(distance)


# exponents of kilogram, metre, second (or euro) in each datum; what is left out has no unit
UNITS = {
    "beam": dict(value=(1, 0, 0), load=(1, 1, -2), length=(0, 1, 0), E=(1, -1, -2), density=(1, -3, 0), stress=(1, -1, -2), deflection=(0, 1, 0), gravity=(0, 1, -2)),
    "truss": dict(value=(1, 0, 0), load=(1, 1, -2), size=(0, 1, 0), E=(1, -1, -2), density=(1, -3, 0), stress=(1, -1, -2), displacement=(0, 1, 0), a_min=(0, 2, 0)),
    "insulation": dict(value=(1,), wool_price=(1,), foam_price=(1,), jacket_price=(1,), heat_price=(1,)),
    "drone leg": dict(value=(1, 2, -2), distance=(0, 1, 0), mass=(1, 0, 0), gravity=(0, 1, -2), air=(1, -3, 0), rotor_radius=(0, 1, 0), profile=(1, 2, -3), tip_speed=(0, 1, -1),
                      drag_area=(0, 2, 0), electronics=(1, 2, -3), thrust=(0, 1, -2), speed=(0, 1, -1)),
}
EXTRA = {"insulation": ["wool", "foam", "hot", "air", "limit", "radius", "emissivity"], "drone leg": ["efficiency", "induced_factor"], "beam": ["max_ratio"], "truss": []}


def data_of(case):
    if case == "beam":
        return beam_value, vars(Cantilever())
    if case == "truss":
        return truss_value, dict(load=1.0, size=1.0, E=TRUSS0.E, density=TRUSS0.density, stress=STRESS, displacement=DISPLACEMENT, a_min=A_MIN)
    if case == "insulation":
        return insulation_value, vars(Insulation()) | dict(wool=1.0, foam=1.0)
    return drone_value, vars(Quadrotor()) | dict(distance=400.0)


def n4():
    """N4 and N5: elasticities of the optimal value, the sums that units demand, and the effect of 10 %."""
    out = {}
    for case, units in UNITS.items():
        value, data = data_of(case)
        names = [k for k in units if k != "value"] + EXTRA[case]
        el = {k: elasticity(lambda v: value(**{k: v}), data[k], 1e-2 if case == "drone leg" else 1e-3) for k in names}
        sums = [sum(el[k] * units[k][i] for k in units if k != "value") for i in range(len(units["value"]))]
        base = value()
        ten = {k: [value(**{k: data[k] * f}) / base - 1 for f in (0.9, 1.1)] for k in names}
        out[case] = dict(value=base, elasticity=el, sums=sums, expected=list(units["value"]), error=max(abs(a - b) for a, b in zip(sums, units["value"])), ten=ten)
    d4, t1, b1 = stored(5, "d4"), stored(3, "t1"), stored(4, "b1")
    m = [d["mass"] for d in t1["designs"]["classical"]]
    second = {"beam": 0.0, "truss": m[1] / m[0] - 1, "insulation": b1["wool_only"]["cost"] / b1["designs"]["full"]["cost"] - 1, "drone leg": d4["left"]["energy"] / d4["right"]["energy"] - 1}
    for c, v in second.items():
        k = max(out[c]["ten"], key=lambda k: max(map(abs, out[c]["ten"][k])))
        out[c] |= dict(second=v, most=k, most_effect=max(map(abs, out[c]["ten"][k])))
    return dict(cases=out, n4=all(r["error"] <= 1e-5 for r in out.values()), n5=all(r["most_effect"] > r["second"] for r in out.values()))


# ---------------------------------------------------------------- N6: libraries

def n6():
    """N6: one integer program through three interfaces, one gradient through six tools."""
    import casadi as ca
    import cvxpy as cp
    import jax
    import jax.numpy as jnp
    import mpmath
    import pyomo.environ as pyo
    from scipy.optimize import Bounds, LinearConstraint, milp
    rng, q = np.random.default_rng(SEED), Quadrotor()
    rows = []
    for _ in range(20):
        P, pr = np.vstack([[0, 0], rng.uniform(-3000, 3000, (8, 2))]), rng.integers(1, 11, 8).astype(float)
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        E = q.leg(D.ravel()).reshape(D.shape)
        E[:, 1:] += 60 * q.cruise(0.0)
        np.fill_diagonal(E, 0.0)
        budget, row = q.usable, dict(exact=exhaustive(E, pr, q.usable)[0])
        t = time.perf_counter()
        arcs, gain, _, M, lo, up = program(E, pr, budget)
        N, A = len(gain), len(arcs)
        top = np.r_[np.ones(A), np.full(N - A, 8.0)]
        row["direct_build"] = time.perf_counter() - t
        t = time.perf_counter()
        r = milp(-gain, constraints=LinearConstraint(M, lo, up), integrality=np.arange(N) < A, bounds=Bounds(0, top), options=dict(mip_rel_gap=0.0))
        row["direct"], row["direct_solve"] = -r.fun, time.perf_counter() - t
        t = time.perf_counter()
        z, y = cp.Variable(A, boolean=True), cp.Variable(N - A)
        both, fin = cp.hstack([z, y]), np.isfinite(lo)
        prob = cp.Problem(cp.Maximize(gain[:A] @ z), [M @ both <= up, M[fin] @ both >= lo[fin], y >= 0, y <= 8])
        prob.get_problem_data(cp.HIGHS)
        row["cvxpy_build"] = time.perf_counter() - t
        prob.solve(solver=cp.HIGHS)
        row["cvxpy"] = float(prob.value)
        t = time.perf_counter()
        m, nodes = pyo.ConcreteModel(), range(9)
        m.x = pyo.Var(arcs, domain=pyo.Binary)
        m.y = pyo.Var(nodes, bounds=(0, 8))
        m.flow = pyo.Constraint(nodes, rule=lambda m, k: sum(m.x[i, k] for i in nodes if i != k) == sum(m.x[k, j] for j in nodes if j != k))
        m.once = pyo.Constraint(nodes, rule=lambda m, k: sum(m.x[i, k] for i in nodes if i != k) <= 1)
        m.fuel = pyo.Constraint(expr=sum(E[i, j] / budget * m.x[i, j] for i, j in arcs) <= 1)
        m.order = pyo.Constraint([a for a in arcs if a[0] and a[1]], rule=lambda m, i, j: m.y[i] - m.y[j] + 8 * m.x[i, j] <= 7)
        m.goal = pyo.Objective(expr=sum(pr[j - 1] * m.x[i, j] for i, j in arcs if j), sense=pyo.maximize)
        row["pyomo_build"] = time.perf_counter() - t
        pyo.SolverFactory("appsi_highs").solve(m)
        row["pyomo"] = float(pyo.value(m.goal))
        rows.append(row)
    same = all(abs(r[k] - r["exact"]) <= 1e-6 for r in rows for k in ("direct", "cvxpy", "pyomo"))
    med = {k: float(np.median([r[k] for r in rows])) for k in ("direct_build", "cvxpy_build", "pyomo_build", "direct_solve")}

    # gradient of the energy of a sampled flight with respect to its 20 speed components
    n, v0 = 10, np.random.default_rng(SEED).uniform(2, 14, 20)

    def energy(v, root=np.sqrt):
        vx, vy = [v[i] for i in range(n)], [v[n + i] for i in range(n)]
        total = 0.0
        for i in range(n - 1):
            ux, uy = vx[i + 1] - vx[i], vy[i + 1] - vy[i]          # one second per step
            total = total + q.power((vx[i] + vx[i + 1]) / 2, (vy[i] + vy[i + 1]) / 2, ux, uy)
        return total
    with mpmath.workdps(60):                                        # central differences with 60 digits: exact to double precision
        h, exact = mpmath.mpf(10) ** -20, []
        for i in range(20):
            up_, dn = [mpmath.mpf(float(x)) for x in v0], [mpmath.mpf(float(x)) for x in v0]
            up_[i] += h
            dn[i] -= h
            exact.append(float((energy(up_) - energy(dn)) / (2 * h)))
    exact = np.array(exact)

    def timed(call, k=30):
        call()
        t = []
        for _ in range(k):
            s = time.perf_counter()
            call()
            t.append(time.perf_counter() - s)
        return float(np.median(t))
    from engopt.derivatives import difference_gradient
    s = ca.SX.sym("v", 20)
    build, grads = {}, {}
    t = time.perf_counter()
    cg = ca.Function("g", [s], [ca.gradient(energy(s), s)])
    build["CasADi"], grads["CasADi"] = time.perf_counter() - t, lambda: np.array(cg(v0)).ravel()
    from engopt.autodiff import derivatives
    grads["own, forward, with Hessian"] = lambda: derivatives(lambda z: energy(z), v0)[1]
    grads["complex step"] = lambda: difference_gradient(lambda x: energy(x), v0, "complex")
    grads["central differences"] = lambda: difference_gradient(lambda x: float(energy(x)), v0, "central")
    default = not jax.config.jax_enable_x64
    t = time.perf_counter()
    j32 = jax.jit(jax.grad(energy))
    j32(jnp.asarray(v0, jnp.float32)).block_until_ready()
    build["JAX, 32 bit (default)"] = time.perf_counter() - t
    g32 = np.asarray(j32(jnp.asarray(v0, jnp.float32)), float)
    t32 = timed(lambda: j32(jnp.asarray(v0, jnp.float32)).block_until_ready())
    jax.config.update("jax_enable_x64", True)
    t = time.perf_counter()
    j64 = jax.jit(jax.grad(energy))
    j64(jnp.asarray(v0)).block_until_ready()
    build["JAX, 64 bit"], grads["JAX, 64 bit"] = time.perf_counter() - t, lambda: np.asarray(j64(jnp.asarray(v0)).block_until_ready())
    import sympy as sp
    t = time.perf_counter()
    S = sp.symbols("v0:20")
    sg = sp.lambdify([S], [sp.diff(energy(S), a) for a in S], "numpy", cse=True)
    build["SymPy, compiled to NumPy"], grads["SymPy, compiled to NumPy"] = time.perf_counter() - t, lambda: np.array(sg(v0), float)
    err = lambda g: float(np.abs(g - exact).max() / np.abs(exact).max())
    tools = [dict(tool=k, error=err(g()), seconds=timed(g), build=build.get(k)) for k, g in grads.items()]
    tools.append(dict(tool="JAX, 32 bit (default)", error=err(g32), seconds=t32, build=build["JAX, 32 bit (default)"]))
    T = {r["tool"]: r["error"] for r in tools}
    import importlib.metadata as md
    return dict(rows=rows, same=same, median=med, tools=tools, jax_default_is_32_bit=default, versions={k: md.version(k) for k in ("casadi", "cvxpy", "jax", "pyomo", "sympy", "highspy")},
                n6=same and med["pyomo_build"] >= 5 * med["direct_build"] and default and T["JAX, 32 bit (default)"] > 1e-9
                and max(T[k] for k in ("JAX, 64 bit", "CasADi", "own, forward, with Hessian")) < 1e-12)


# ---------------------------------------------------------------- follow-up: the open failure of Phase 2

def follow_barrier():
    """Why the own barrier method solved only 20 of 100 starts on HS100, and what cures it."""
    rows = []
    for name, make in CONSTRAINED.items():
        p = make()
        if p.h is not None or name == "hs13":
            continue
        for label, m0 in (("start at 1", 1.0), ("balanced start", None)):
            S = [get_solver("barrier", m0=m0) for _ in range(100)]
            R = [s.solve(p, x, Budget(work=1e4, max_iter=1000)) for s, x in zip(S, perturbed_starts(p, 100, SEED))]
            k = sum(solved(r, p.reference) for r in R)
            rows.append(dict(problem=name, start=label, solved=k, interval=wilson(k, 100), median_work=float(np.median([r.work for r in R])),
                             condition=float(np.median([s.log[0]["condition"] if s.log else np.inf for s in S]))))
    return dict(rows=rows)


EXPERIMENTS = dict(n1=n1, n2=n2, follow_scaling=follow_scaling, n3=n3, n4=n4, n6=n6, follow_precision=follow_precision, follow_barrier=follow_barrier)


def main(names=None, out=None):
    global OUT
    OUT = Path(out or OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or EXPERIMENTS:
        t = time.time()
        res = EXPERIMENTS[name]()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") and np.ndim(o) == 0 else o.tolist()), encoding="utf-8")
        print(f"{name}: {time.time() - t:.1f} s", {k: v for k, v in res.items() if isinstance(v, (bool, np.bool_))}, flush=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
