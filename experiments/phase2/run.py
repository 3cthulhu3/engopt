"""Phase 2 experiments. Writes one JSON per experiment to results/phase2/.

    python experiments/phase2/run.py            # everything
    python experiments/phase2/run.py p5 p6      # selected ones

Thresholds are those of PREDICTIONS_PHASE2.md. The seeds used here differ from those used while
the solvers were being written.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from engopt import Budget, Problem, ProblemClass, from_functions, get_solver, verify_infeasibility, verify_kkt
from engopt.bench import holm, wilson
from engopt.bench.constrained import run_pair, solved
from engopt.bench.qps import random_qp
from engopt.problems import CONSTRAINED, INFEASIBLE, trap
from engopt.record import environment
from engopt.solvers import dual_active_set, primal_dual

OUT = Path(__file__).resolve().parents[2] / "results" / "phase2"
SEED = 2026


def slope(x, y):
    return float(np.polyfit(np.log10(x), np.log10(y), 1)[0])


def exact_solution(p):
    """The known minimizer polished to rounding level."""
    m = np.array(p.reference.minimizers[0])
    r = get_solver("sqp", gtol=1e-13, ctol=1e-13).solve(p, m, Budget(max_iter=30))
    return r.x if np.abs(r.x - m).max() < 1e-4 else m


def multipliers(p):
    return verify_kkt(p, exact_solution(p))


def p5():
    """Conditioning on the barrier path."""
    out, ok = {}, True
    for key, want in (("hs12", -1), ("hs43", -1), ("hs22", 0)):
        p = CONSTRAINED[key]()
        s = get_solver("barrier", m0=1e-2, shrink=0.1, gtol=1e-12)
        s.solve(p, budget=Budget(work=1e6))
        rows = [d for d in s.log if d["m"] > 0.9e-7]
        last = [d for d in rows if d["m"] < 1.1e-3]
        k = slope([d["m"] for d in last], [d["condition"] for d in last])
        good = abs(k - want) <= 0.05
        ok &= good
        out[key] = dict(rows=rows, slope=k, expected=want, active=len(multipliers(p).active), n=p.n, ok=bool(good))
    return dict(problems=out, holds=bool(ok))


def penalty_problem(p, r):
    def f(x):
        h = p.h(x)
        return p.f(x) + 0.5 * r * h @ h

    def grad(x): return p.grad(x) + r * p.jac_h(x).T @ p.h(x)

    def hess(x):
        J = p.jac_h(x)
        return p.hess(x) + r * (J.T @ J + np.tensordot(p.h(x), p.hess_h(x), 1))
    return Problem(f"{p.name} penalty", p.n, f, ProblemClass.NLP, p.x0, grad, hess)


def p6():
    """Quadratic penalty and augmented Lagrangian."""
    out, ok = {}, True
    for key in ("hs7", "hs40"):
        p = CONSTRAINED[key]()
        nu, x, rows = np.array(multipliers(p).eq_multipliers), exact_solution(p) + 0.01, []
        for r in 10.0 ** np.arange(2, 8):
            q = penalty_problem(p, r)
            x = get_solver("tr-newton", gtol=1e-9).solve(q, x, Budget(work=1e6, max_iter=500)).x
            h = p.h(x)
            rows.append(dict(r=r, violation=float(np.abs(h).max()), condition=float(np.linalg.cond(q.hess(x))),
                             multiplier_error=float(np.abs(r * h - nu).max() / np.abs(nu).max()), x=x.tolist()))
        sv, sc = slope([d["r"] for d in rows], [d["violation"] for d in rows]), slope([d["r"] for d in rows], [d["condition"] for d in rows])
        s = get_solver("auglag")
        a = s.solve(p, budget=Budget(work=1e6))
        r_al = max(d["r"] for d in s.log)
        good = abs(sv + 1) <= 0.05 and abs(sc - 1) <= 0.05 and rows[-1]["multiplier_error"] <= 1e-3 and a.violation <= 1e-8 and r_al <= 1e4
        ok &= good
        out[key] = dict(rows=rows, slope_violation=sv, slope_condition=sc, al_r=r_al, al_violation=a.violation,
                        al_log=[{k: d[k] for k in ("r", "violation")} for d in s.log], ok=bool(good))
    return dict(problems=out, holds=bool(ok))


def l1_problem(p, r):
    """min f + r (sum t + sum(a + b)),  g <= t,  h = a - b,  t, a, b >= 0: smooth and equivalent."""
    g, h, n = p.meta["g"], p.meta["h"], p.n
    mg, me = (len(g(p.x0)) if g else 0), (len(h(p.x0)) if h else 0)
    N = n + mg + 2 * me

    def f(z): return p.f(z[:n]) + r * sum(z[n + i] for i in range(mg + 2 * me))
    G = (lambda z: [gi - z[n + i] for i, gi in enumerate(g(z[:n]))]) if g else None
    H = (lambda z: [hi - z[n + mg + i] + z[n + mg + me + i] for i, hi in enumerate(h(z[:n]))]) if h else None
    return from_functions(f"{p.name} l1", f, np.append(p.x0, np.ones(N - n)), ProblemClass.NLP, G, H,
                          lower=np.append(np.full(n, -np.inf), np.zeros(N - n)))


def p7():
    """Exact penalty threshold."""
    out, ok = {}, True
    for key in ("hs12", "hs43", "hs7"):
        p = CONSTRAINED[key]()
        x, v = exact_solution(p), multipliers(p)
        big = float(np.abs(np.concatenate([v.multipliers, v.eq_multipliers])).max())
        row = dict(largest_multiplier=big)
        for name, t in (("above", 1.1), ("below", 0.9)):
            q = l1_problem(p, t * big)
            z0 = np.append(x + 0.01, np.full(q.n - p.n, 0.1))
            d = {s: float(np.abs(get_solver(s).solve(q, z0).x[: p.n] - x).max()) for s in ("sqp", "ipopt")}
            row[name] = d
        good = max(row["above"].values()) < 1e-5 and min(row["below"].values()) > 1e-3
        ok &= good
        out[key] = dict(**row, ok=bool(good))
    return dict(problems=out, holds=bool(ok))


def p8():
    """Multipliers against re-solved perturbed problems."""
    rows, e = [], 1e-4
    for key in ("hs12", "hs22", "hs35", "hs43", "hs71", "hs100"):
        p = CONSTRAINED[key]()
        x, v = exact_solution(p), multipliers(p)

        def value(kind, i, t):
            g, h, lower = p.meta["g"], p.meta["h"], p.lower
            if kind == "g":
                g0 = p.meta["g"]
                g = lambda z: [c - t if j == i else c for j, c in enumerate(g0(z))]
            elif kind == "h":
                h0 = p.meta["h"]
                h = lambda z: [c - t if j == i else c for j, c in enumerate(h0(z))]
            else:
                lower = p.lower.copy()
                lower[i] -= t
            q = from_functions("perturbed", p.f, x, ProblemClass.NLP, g, h, lower=lower, upper=p.upper)
            return get_solver("sqp", gtol=1e-10, ctol=1e-11).solve(q, x).f
        items = [("g", int(a[1:]) - 1, l, a) if a.startswith("g") else ("lower", int(a.split("x")[1]) - 1, l, a)
                 for a, l in zip(v.active, v.multipliers)]
        items += [("h", i, l, f"h{i + 1}") for i, l in enumerate(v.eq_multipliers)]
        for kind, i, l, label in items:
            s = -(value(kind, i, e) - value(kind, i, -e)) / (2 * e)
            rows.append(dict(problem=key, constraint=label, multiplier=l, slope=float(s), relative_error=float(abs(s - l) / abs(l))))
    return dict(rows=rows, holds=bool(max(r["relative_error"] for r in rows) <= 1e-3))


def p9():
    """Convergence order of SQP and the Maratos effect."""
    out, ok = {}, True
    for key in ("hs7", "hs12", "hs43", "hs71", "hs100"):
        p = CONSTRAINED[key]()
        x = exact_solution(p)
        r = get_solver("sqp", gtol=1e-13, ctol=1e-13).solve(p, budget=Budget(max_iter=60))
        e = [float(np.linalg.norm(z - x)) for z in r.path_x]
        ratio = [e[k + 1] / e[k] ** 2 for k in range(len(e) - 1) if e[k] < 0.1 and e[k + 1] > 1e-12]
        good = len(ratio) < 2 or ratio[-1] <= 100 * np.median(ratio[:-1])
        ok &= good
        b = get_solver("sqp", hessian="bfgs", gtol=1e-13, ctol=1e-13).solve(p, budget=Budget(max_iter=60))
        out[key] = dict(errors=e, ratios=ratio, bfgs_errors=[float(np.linalg.norm(z - x)) for z in b.path_x],
                        ok=bool(good), testable=len(ratio) >= 2)
    p, rng, rows = CONSTRAINED["maratos"](), np.random.default_rng(SEED), []
    for t in rng.uniform(-0.5, 0.5, 100):
        x0, row = np.array([np.cos(t), np.sin(t)]), dict(angle=float(t))
        for h in ("exact", "bfgs"):
            for c in (True, False):
                r = get_solver("sqp", hessian=h, correction=c).solve(p, x0)
                row[f"{h} {'with' if c else 'without'}"] = r.iterations if r.stop.name == "KKT" else None
        rows.append(row)
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "angle"}
    quot = float(np.median([r["exact without"] / r["exact with"] for r in rows]))
    return dict(problems=out, maratos=rows, medians=med, ratio=quot, p9a_holds=bool(ok), p9b_holds=bool(med["exact without"] >= 1.5 * med["exact with"]))


INFEASIBLE_SOLVERS = ["sqp", "sqp-bfgs", "auglag", "barrier", "slsqp", "trust-constr", "ipopt"]


def make(key):
    return {"sqp-bfgs": lambda: get_solver("sqp", hessian="bfgs"), "slsqp": lambda: get_solver("scipy-c"),
            "trust-constr": lambda: get_solver("scipy-c", method="trust-constr")}.get(key, lambda: get_solver(key))()


def p10():
    """Infeasible problems, and a feasible one with a trap."""
    table, ok = [], True
    for pk, mk in INFEASIBLE.items():
        for s in INFEASIBLE_SOLVERS:
            rows = run_pair(mk(), lambda s=s: make(s), seed=SEED)
            said = sum(r["stop"] == "INFEASIBLE" for r in rows)
            table.append(dict(problem=pk, solver=s, said_infeasible=said, said_success=sum(r["stop"] == "KKT" for r in rows),
                              proven=sum(r["claim"] == "infeasible by convexity" for r in rows)))
            ok &= s != "sqp" or said >= 95
    p, rows = trap(), []
    for x1 in np.linspace(-4, 4, 161):
        r = get_solver("sqp").solve(p, np.array([x1, 1.0]))
        i = get_solver("ipopt").solve(p, np.array([x1, 1.0]))
        rows.append(dict(x1=float(x1), sqp=r.stop.name, sqp_solved=solved(r, p.reference), end=float(r.x[0]),
                         ipopt=i.stop.name, ipopt_solved=solved(i, p.reference)))
    local = any(r["sqp"] == "INFEASIBLE" for r in rows) and any(r["sqp_solved"] for r in rows)
    return dict(table=table, trap=rows, first_part_holds=bool(ok), second_part_holds=bool(local))


def qps():
    """G1, the cycling of Mehrotra's method, and iteration counts against size."""
    import cvxpy as cp
    rng, worst, wrong, cert, inf = np.random.default_rng(SEED), 0.0, [], 0, 0
    for k in range(300):
        G, c, C, d, E, e = qp = random_qp(rng, k % 3 == 0)
        x = cp.Variable(c.size)
        ref = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(G)) / 2 + c @ x), [C @ x <= d] + ([E @ x == e] if e.size else []))
        ref.solve(solver=cp.CLARABEL)
        bad = ref.status.startswith("infeasible")
        a, b = dual_active_set(*qp), primal_dual(*qp)
        if (a.status == "infeasible") != bad or (b.status == "infeasible") != bad:
            wrong.append(k)
        elif bad:
            inf += 1
            cert += verify_infeasibility(qp, a.certificate)
        else:
            worst = max(worst, *(abs(r.x @ G @ r.x / 2 + c @ r.x - ref.value) / max(1, abs(ref.value)) for r in (a, b)))
    cycles, rng = {True: 0, False: 0}, np.random.default_rng(0)
    for k in range(12000):
        qp = random_qp(rng, k % 3 == 0)
        for s in cycles:
            cycles[s] += primal_dual(*qp, safeguard=s).status == "iteration limit"
    size, rng = [], np.random.default_rng(SEED)
    for n in (5, 10, 20, 40, 80, 160):
        its = []
        for _ in range(10):
            B, C, xf = rng.standard_normal((n, n)), rng.standard_normal((2 * n, n)), rng.standard_normal(n)
            qp = (B @ B.T / n + 0.1 * np.eye(n), 3 * rng.standard_normal(n), C, C @ xf + rng.uniform(0, 1, 2 * n), np.zeros((0, n)), np.zeros(0))
            a, b = dual_active_set(*qp), primal_dual(*qp)
            its.append((a.iterations, b.iterations, int((a.lam > 0).sum())))
        m = np.median(its, axis=0)
        size.append(dict(n=n, active_set=float(m[0]), interior_point=float(m[1]), active_constraints=float(m[2])))
    return dict(problems=300, infeasible=inf, wrong=wrong, worst_gap=float(worst), certificates=int(cert),
                holds=not wrong and worst <= 1e-6 and cert == inf, cycled_without_safeguard=cycles[False],
                cycled_with_safeguard=cycles[True], cycle_problems=12000, size=size)


SOLVERS = ["sqp", "sqp-bfgs", "auglag", "barrier", "slsqp", "trust-constr", "ipopt"]


def _one(pair):
    pk, s = pair
    p = CONSTRAINED[pk]()
    if s == "barrier" and p.h is not None:
        return None
    return run_pair(p, lambda: make(s), seed=SEED)


def benchmark():
    """G2 and G3."""
    standard = []
    for pk, mk in CONSTRAINED.items():
        p = mk()
        for s in SOLVERS:
            if s == "barrier" and p.h is not None:
                continue
            r = make(s).solve(p, budget=Budget(work=1e4, max_iter=1000))
            v = verify_kkt(p, r.x)
            standard.append(dict(problem=pk, solver=s, solved=solved(r, p.reference), stop=r.stop.name, f=r.f, gap=v.gap_to_reference,
                                 violation=v.violation, distance=v.distance_to_reference, kind=v.kind, work=r.work, iterations=r.iterations,
                                 largest_multiplier=max(map(abs, v.multipliers + v.eq_multipliers), default=0.0)))
    pairs = [(pk, s) for pk in CONSTRAINED for s in SOLVERS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        runs = dict(zip(pairs, ex.map(_one, pairs)))
    table = []
    for (pk, s), rows in runs.items():
        if rows is None:
            continue
        k = sum(r["solved"] for r in rows)
        kinds = {}
        for r in rows:
            if not r["solved"]:
                t = f"{r['stop']}: {r['kind']}"
                kinds[t] = kinds.get(t, 0) + 1
        w = [r["work"] for r in rows if r["solved"]]
        table.append(dict(problem=pk, solver=s, solved=k, interval=wilson(k, len(rows)), median_work=float(np.median(w)) if w else None,
                          failures=kinds))
    paired = []
    for pk in CONSTRAINED:
        if pk == "hs13":
            continue
        for lib in ("slsqp", "ipopt"):
            a, b = (np.array([r["solved"] for r in runs[pk, s]]) for s in ("sqp", lib))
            own, other = int((a & ~b).sum()), int((b & ~a).sum())
            paired.append(dict(problem=pk, library=lib, only_own=own, only_library=other,
                               p=float(binomtest(own, own + other).pvalue) if own + other else 1.0))
    for r, q in zip(paired, holm([r["p"] for r in paired])):
        r["p_holm"] = float(q)
    g2 = all(r["solved"] for r in standard if r["solver"] == "sqp" and r["problem"] != "hs13")
    g3 = not any(r["p_holm"] < 0.05 and r["only_library"] > r["only_own"] for r in paired)
    return dict(standard=standard, table=table, paired=paired, g2=bool(g2), g3=bool(g3),
                runs={f"{pk}|{s}": rows for (pk, s), rows in runs.items() if rows})


def paths():
    """Barrier and penalty minimizers on HS12, for the figure."""
    p = CONSTRAINED["hs12"]()
    s = get_solver("barrier", m0=300.0, shrink=0.4)
    s.solve(p, budget=Budget(work=1e6))
    pen, x = [], np.array([3.0, 5.0])
    for r in np.geomspace(1e-2, 1e3, 26):
        g = lambda z: max(0.0, float(p.g(z)[0]))
        q = Problem("penalty", 2, lambda z: p.f(z) + 0.5 * r * g(z) ** 2, ProblemClass.CONVEX_NLP, x,
                    lambda z: p.grad(z) + r * g(z) * p.jac_g(z)[0])
        x = get_solver("bfgs", gtol=1e-7).solve(q, x).x
        pen.append(dict(r=float(r), x=x.tolist()))
    sq = get_solver("sqp").solve(p)
    return dict(barrier=[dict(m=d["m"], x=d["x"]) for d in s.log], penalty=pen, sqp=[z.tolist() for z in sq.path_x])


EXPERIMENTS = dict(p5=p5, p6=p6, p7=p7, p8=p8, p9=p9, p10=p10, qps=qps, paths=paths, benchmark=benchmark)


def main(names=None, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names or EXPERIMENTS:
        t = time.time()
        res = EXPERIMENTS[name]()
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item()), encoding="utf-8")
        print(f"{name}: {time.time() - t:.1f} s", flush=True)
    (out / "environment.json").write_text(json.dumps(environment(), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
