"""Phase 1 experiments. Writes one JSON per experiment to results/phase1/.

    python experiments/phase1/run.py            # everything, about ten minutes on two cores
    python experiments/phase1/run.py p1 p3      # selected ones

Thresholds are those of PREDICTIONS.md.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from engopt import Budget, get_solver, verify
from engopt.bench import bootstrap_ratio, holm, sobol_starts, sweep, wilson
from engopt.derivatives import U, difference_gradient
from engopt.linalg import cho_solve, cholesky, spd_with_condition
from engopt.problems import (REGISTRY, extended_rosenbrock, get_problem, himmelblau, powell_singular,
                             quadratic, worst_case_quadratic)
from engopt.record import environment

OUT = Path(__file__).resolve().parents[2] / "results" / "phase1"


def slope(x, y):
    return float(np.polyfit(np.log10(x), np.log10(y), 1)[0])


def p1():
    """Steepest descent rate against ((k-1)/(k+1))^2."""
    rows, ok = [], True
    for k in (1e1, 1e2, 1e3, 1e4, 1e6):
        r = ((k - 1) / (k + 1)) ** 2
        f = np.array(get_solver("sd", gtol=0.0).solve(worst_case_quadratic(k), budget=Budget(max_iter=200)).path_f)
        dev = float(np.max(np.abs(f[1:] / f[:-1] / r - 1)))
        p, rng, worst, rates = quadratic(20, k, seed=1), np.random.default_rng(1), 0.0, []
        for _ in range(100):
            f = np.array(get_solver("sd", gtol=0.0).solve(p, rng.standard_normal(20), Budget(max_iter=200)).path_f)
            f = f[f > 1e-200]
            q = f[1:] / f[:-1]
            worst = max(worst, float(q.max() / r))
            rates.append(float((f[-1] / f[0]) ** (1 / (f.size - 1))))
        good = dev <= 1e-8 and worst <= 1 + 1e-10
        ok &= good
        rows.append(dict(kappa=k, predicted=r, max_relative_deviation=dev, worst_random_ratio_over_bound=worst,
                         random_mean_rates=rates, steps_per_decade_predicted=float(np.log(0.1) / np.log(r)), ok=good))
    return dict(rows=rows, holds=bool(ok))


def p2():
    """Rescaling: Newton against gradient descent."""
    keys, tau, svals = ["rosenbrock-2", "rosenbrock-10", "beale", "himmelblau", "powell", "rastrigin"], 1e-10, [0, 2, 4, 6, 8]

    def scale(n, s):
        return np.logspace(-s / 2, s / 2, n)

    def newton_count(p, x0, s):
        q = p.rescaled(scale(p.n, s))
        z0 = q.meta["scaling"].to_z(x0)
        solver = get_solver("newton", gtol=0.0)
        last = []

        def stalled(x, f, g):
            last.append(f)
            return len(last) > 4 and last[-5] - f <= 1e-15 * (last[0] - f)
        r = solver.solve(q, z0, Budget(max_iter=500), stalled)
        f = np.array(r.path_f)
        fstar = r.f                      # limit of this very run: starts may reach different minima
        k = int(np.argmax(f - fstar <= tau * (f[0] - fstar)))
        return k, bool(np.any(np.array(solver.shifts[:k]) > 0))
    table = []
    for key in keys:
        p = get_problem(key)
        for i, x0 in enumerate(sobol_starts(p, 100, seed=2)):
            counts = [newton_count(p, x0, s) for s in svals]
            table.append(dict(problem=key, start=i, counts=[c for c, _ in counts], shifted=any(h for _, h in counts[:1])))
    pd = [t for t in table if not t["shifted"]]
    ind = [t for t in table if t["shifted"]]
    changed = {s: sum(t["counts"][j] != t["counts"][0] for t in pd) for j, s in enumerate(svals)}
    changed_ind = {s: sum(t["counts"][j] != t["counts"][0] for t in ind) for j, s in enumerate(svals)}
    gd = []
    q0 = quadratic(10, 10, seed=3)
    for s in (0, 0.5, 1, 1.5, 2):
        q = q0.rescaled(scale(10, s))
        z0 = q.meta["scaling"].to_z(q0.x0)
        target = tau * q0.f(q0.x0)
        row = dict(s=s, condition_number=float(np.linalg.cond(q.hess(z0))))
        for name, kw in (("gd", {}), ("bfgs", {}), ("newton", {})):
            r = get_solver(name, gtol=0.0, **kw).solve(q, z0, Budget(work=2e6, max_iter=1_000_000),
                                                             lambda x, f, g: f <= target)
            row[name] = r.iterations_to(target)
        gd.append(row)
    newton_ok = changed[2] == 0 and changed[4] == 0
    gd_ok = gd[-1]["gd"] >= 10 * gd[0]["gd"]
    return dict(n_positive_definite=len(pd), n_indefinite=len(ind), changed_positive_definite=changed,
                changed_indefinite=changed_ind, gradient_descent=gd, starts=table,
                newton_holds=bool(newton_ok), gd_holds=bool(gd_ok), p2b_holds=bool(changed_ind[2] + changed_ind[4] > 0),
                holds=bool(newton_ok and gd_ok))


def p3():
    """Difference error against step size."""
    import casadi as ca
    steps = np.logspace(-15, -1, 57)
    theory = dict(forward=(U ** 0.5, U ** 0.5), central=(U ** (1 / 3), U ** (2 / 3)))
    out, ok = {}, True
    for key in ("rosenbrock-2", "beale", "himmelblau", "powell"):
        p, rng = get_problem(key), np.random.default_rng(4)
        X = rng.uniform(*p.start_box, (100, p.n))
        s = [ca.SX.sym(f"x{i}") for i in range(p.n)]
        v = ca.vertcat(*s)
        ad = ca.Function("g", [v], [ca.gradient(p.f(np.array(s, dtype=object)), v)])
        rel = lambda g, x: float(np.linalg.norm(g - p.grad(x)) / np.linalg.norm(p.grad(x)))
        d = {}
        for m in ("forward", "central", "complex"):
            E = np.array([[rel(difference_gradient(p.f, x, m, h), x) for h in steps] for x in X])
            best_h, best_e = float(np.median(steps[E.argmin(1)])), float(np.median(E.min(1)))
            d[m] = dict(median=np.median(E, 0).tolist(), q25=np.quantile(E, .25, 0).tolist(),
                        q75=np.quantile(E, .75, 0).tolist(), best_step=best_h, best_error=best_e)
            if m in theory:
                th, te = theory[m]
                d[m]["ok"] = bool(1 / 100 <= best_h / th <= 100 and 1 / 100 <= best_e / te <= 100)
                ok &= d[m]["ok"]
        d["automatic_max_error"] = max(rel(np.array(ad(x)).ravel(), x) for x in X)
        d["complex_max_error_at_1e-20"] = max(rel(difference_gradient(p.f, x, "complex"), x) for x in X)
        out[key] = d
    return dict(steps=steps.tolist(), functions=out, holds=bool(ok))


def orders():
    """A1 and A2: observed convergence orders."""
    p = powell_singular()
    r = get_solver("newton", globalize=False, gtol=0.0).solve(p, budget=Budget(max_iter=40))
    e = np.array([np.linalg.norm(x) for x in r.path_x])
    q = e[1:] / e[:-1]
    a1 = dict(errors=e.tolist(), ratios=q.tolist(), ratio_last=float(q[-1]), holds=bool(abs(q[-1] - 2 / 3) <= 0.01))
    p, one = extended_rosenbrock(2), np.ones(2)
    res = {}
    for name in ("newton", "bfgs", "sd"):
        r = get_solver(name, gtol=0.0).solve(p, budget=Budget(work=2e4, max_iter=2000))
        res[name] = [float(np.linalg.norm(x - one)) for x in r.path_x]
    e = np.array([v for v in res["newton"] if v > 1e-14])
    order = np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])
    b = np.array([v for v in res["bfgs"] if v > 1e-10])
    return dict(powell=a1, rosenbrock=res, newton_order_last=float(order[-1]), newton_orders=order.tolist(),
                bfgs_min_ratio=float((b[1:] / b[:-1]).min()), bfgs_last_ratios=(b[1:] / b[:-1])[-4:].tolist(),
                a1_holds=a1["holds"], a2_holds=bool(order[-1] >= 1.8 and (b[1:] / b[:-1]).min() < 0.1))


def noise():
    """A3: gradient errors of bounded norm; plus what difference gradients do to BFGS."""
    p = quadratic(10, 100, seed=5)
    A, a = p.meta["A"], 1 / p.smoothness
    w, V = np.linalg.eigh(A)
    ds, rows, rng = np.logspace(-8, -1, 8), [], np.random.default_rng(5)
    for d in ds:
        floor = {}
        for kind in ("random", "worst"):
            x, tail = np.ones(10), 0.0
            for k in range(6000):
                e = rng.standard_normal(10) if kind == "random" else V[:, 0]
                x = x - a * (A @ x + d * e / np.linalg.norm(e))
                if k >= 5000:
                    tail = max(tail, float(np.linalg.norm(x)))
            floor[kind] = tail
        rows.append(dict(delta=float(d), **floor, bound=float(d / w[0])))
    s = {k: slope(ds, [r[k] for r in rows]) for k in ("random", "worst")}
    holds = all(r[k] <= r["bound"] * (1 + 1e-6) for r in rows for k in ("random", "worst")) and all(0.9 <= v <= 1.1 for v in s.values())
    fd = []
    for n in (2, 10):
        q = extended_rosenbrock(n)
        for g in ("analytic", "complex", "central", "forward"):
            for solver in ("bfgs",):
                r = get_solver(solver, gradient=g, gtol=1e-10).solve(q, budget=Budget(work=2e4))
                fd.append(dict(n=n, gradient=g, stop=r.stop.name, iterations=r.iterations, work=r.work,
                               true_gradient=float(np.linalg.norm(q.grad(r.x), np.inf)),
                               distance=float(np.linalg.norm(r.x - 1, np.inf))))
    return dict(rows=rows, slopes=s, holds=bool(holds), difference_gradients=fd)


def solve_error():
    """A4: forward error of a Cholesky solve against the condition number."""
    out, ok = {}, True
    for name, dt, kmax in (("float32", np.float32, 7), ("float64", np.float64, 15)):
        rows = []
        for lk in range(1, kmax + 1):
            errs, fails = [], 0
            for s in range(30):
                rng = np.random.default_rng(1000 * lk + s)
                A, _, _ = spd_with_condition(20, 10.0**lk, rng, dt)
                x = rng.standard_normal(20)
                b = (A.astype(np.longdouble) @ x.astype(np.longdouble)).astype(dt)
                try:
                    errs.append(float(np.linalg.norm(cho_solve(cholesky(A), b) - x) / np.linalg.norm(x)))
                except ValueError:
                    fails += 1
            rows.append(dict(kappa=10.0**lk, median=float(np.median(errs)) if errs else None,
                             low=float(np.min(errs)) if errs else None, high=float(np.max(errs)) if errs else None,
                             not_positive_definite=fails))
        use = [r for r in rows if r["median"] is not None and r["median"] < 0.1]
        s = slope([r["kappa"] for r in use], [r["median"] for r in use])
        ok &= 0.8 <= s <= 1.2
        out[name] = dict(rows=rows, slope=s)
    return dict(**out, holds=bool(ok))


def endpoints():
    """Where Newton's method ends on Himmelblau's function, judged by the verifier."""
    p, out = himmelblau(), {}
    for name, kw in (("newton-pure", dict(globalize=False)), ("newton", {}), ("tr-newton", {})):
        key = "newton" if name.startswith("newton") else name
        kinds, claimed = {}, 0
        for x0 in sobol_starts(p, 1000, seed=6):
            r = get_solver(key, **kw).solve(p, x0, Budget(max_iter=500))
            k = verify(p, r.x).kind
            kinds[k] = kinds.get(k, 0) + 1
            claimed += r.stop.name == "GRADIENT"
        out[name] = dict(kinds=kinds, solver_reported_success=claimed,
                         minimum_share_interval=wilson(kinds.get("local minimum", 0), 1000))
    return out


def followup():
    """Added after the first run. Not predictions: explanations of two surprises.

    order: why the three-point order estimate failed for Newton on Rosenbrock (A2).
    bfgs_variants: why own BFGS needs more work than SciPy's on the quadratics.
    """
    import mpmath as mp
    import sympy as sp
    mp.mp.dps = 600
    s = sp.symbols("x:2")
    out = {}
    for key, start in (("rosenbrock-2", ("-1.2", "1")), ("beale", ("2.5", "0.3")), ("himmelblau", ("3.5", "2.5"))):
        p = get_problem(key)
        f = sp.nsimplify(p.f(np.array(s, dtype=object)), rational=True)
        G, H = [sp.diff(f, a) for a in s], sp.hessian(f, s)
        g, h = sp.lambdify(s, G, "mpmath"), sp.lambdify(s, H, "mpmath")
        star = {"rosenbrock-2": (1, 1), "beale": (3, sp.Rational(1, 2)), "himmelblau": (3, 2)}[key]
        at = dict(zip(s, star))
        T = np.array([[[float(sp.diff(f, a, b, c).subs(at)) for c in s] for b in s] for a in s])
        Hinv = np.linalg.inv(np.array(H.subs(at), float))
        ang = np.linspace(0, np.pi, 20001)
        D = np.array([np.cos(ang), np.sin(ang)])
        sharp = float(np.linalg.norm(0.5 * Hinv @ np.einsum("abc,bk,ck->ak", T, D, D), axis=0).max())
        x, xs = mp.matrix(start), mp.matrix([mp.mpf(sp.Rational(v).p) / sp.Rational(v).q for v in star])
        e = []
        for _ in range(16):
            e.append(mp.norm(x - xs))
            if e[-1] < mp.mpf(10) ** -250:
                break
            x = x - mp.lu_solve(mp.matrix(h(*x)), mp.matrix(g(*x)))
        lg = [float(mp.log10(v)) if v > 0 else -np.inf for v in e]
        order = [(lg[i + 2] - lg[i + 1]) / (lg[i + 1] - lg[i]) for i in range(len(lg) - 2) if np.isfinite(lg[i + 2])]
        ratio = [float(e[i + 1] / e[i] ** 2) for i in range(len(e) - 1)]
        out[key] = dict(log10_errors=lg, three_point_orders=order, error_over_square=ratio, sharp_constant=sharp)
    variants = {"textbook": {}, "identity start": dict(scale_first=False), "capped trial step": dict(trial="decrease"),
                "both": dict(scale_first=False, trial="decrease")}
    cases = [("quadratic-1e4", c) for c in (1e-2, 1.0, 1e2)] + [("rosenbrock-10", 1.0), ("powell", 1.0)]
    rows = []
    for key, c in cases:                        # c multiplies all curvatures through x = sqrt(c) z
        p = get_problem(key)
        q = p.rescaled(np.sqrt(c))
        row = dict(problem=key, curvature_factor=c)
        for name, kw in [*variants.items(), ("SciPy", None)]:
            w = []
            for x0 in sobol_starts(p, 100, 0):
                z0 = q.meta["scaling"].to_z(x0)
                solver = get_solver("scipy", gtol=0.0) if kw is None else get_solver("bfgs", gtol=0.0, **kw)
                w.append(solver.solve(q, z0, Budget(work=5000)).work_to(1e-8 * q.f(z0)))
            row[name] = dict(median=float(np.median(w)), solved=int(np.isfinite(w).sum()))
        rows.append(row)
    return dict(order=out, bfgs_variants=rows)


COUNTERPARTS = {"bfgs": "scipy-BFGS", "newton": "scipy-Newton-CG", "lbfgs": "scipy-L-BFGS-B", "cg": "scipy-CG",
                "tr-newton": "scipy-trust-exact"}


def _make(key):
    return get_solver("scipy", method=key[6:]) if key.startswith("scipy-") else get_solver(key)


def _one_pair(pair):
    pk, sk = pair
    return sweep({pk: get_problem(pk)}, {sk: lambda: _make(sk)}, m=100, budget=Budget(work=2e4))


def benchmark():
    """100 shared starts per problem, own solvers and SciPy."""
    solvers = ["gd", "sd", "cg", "lbfgs", "bfgs", "sr1", "newton", "tr-newton"]
    solvers += [f"scipy-{m}" for m in ("CG", "L-BFGS-B", "BFGS", "Newton-CG", "trust-exact")]
    problems = {k: get_problem(k) for k in REGISTRY}
    with ProcessPoolExecutor(max_workers=2) as ex:       # one task per pair; order is preserved
        parts = ex.map(_one_pair, [(pk, sk) for pk in problems for sk in solvers])
        rows = [r for part in parts for r in part]
    table, cell = [], {}
    for pk in problems:
        for s in solvers:
            c = [r for r in rows if r["problem"] == pk and r["solver"] == s]
            cell[pk, s] = c
            k = sum(r["solved"] for r in c)
            w = [r["work_to_solve"] for r in c if r["solved"]]
            kinds = {}
            for r in c:
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            claimed = [r for r in c if r["stop"] == "GRADIENT"]
            table.append(dict(problem=pk, solver=s, solved=k, interval=wilson(k, 100),
                              median_work=float(np.median(w)) if w else None, kinds=kinds, claimed_success=len(claimed),
                              claimed_but_unsolved=sum(not r["solved"] for r in claimed)))
    # G1: agreement of minimizers
    g1, worst = [], 0.0
    for pk, p in problems.items():
        if not p.reference.unique:
            continue
        n = 0
        for a, b, c in zip(cell[pk, "bfgs"], cell[pk, "newton"], cell[pk, "scipy-BFGS"]):
            if p.name.startswith("Rastrigin") or any(r["kind"] != "local minimum" for r in (a, b, c)):
                continue
            n += 1
            xs = [np.array(r["x"]) for r in (a, b, c)]
            d = max(np.max(np.abs(xs[i] - xs[2])) / (1 + np.max(np.abs(xs[2]))) for i in (0, 1))
            worst = max(worst, float(d))
        g1.append(dict(problem=pk, compared=n))
    # G2: reliability against the SciPy counterpart; work ratios on shared successes
    g2, ratios = [], []
    get = lambda pk, s: next(t for t in table if t["problem"] == pk and t["solver"] == s)
    for own, lib in COUNTERPARTS.items():
        for pk in problems:
            a, b = get(pk, own), get(pk, lib)
            g2.append(dict(problem=pk, own=own, library=lib, own_solved=a["solved"], library_solved=b["solved"],
                           ok=bool(a["interval"][1] >= b["interval"][0])))
            # follow-up: the starts are shared, so a paired test is sharper than interval overlap
            x = np.array([r["solved"] for r in cell[pk, own]])
            y = np.array([r["solved"] for r in cell[pk, lib]])
            only_own, only_lib = int((x & ~y).sum()), int((y & ~x).sum())
            g2[-1] |= dict(only_own=only_own, only_library=only_lib,
                           p_paired=float(binomtest(only_own, only_own + only_lib).pvalue) if only_own + only_lib else 1.0)
            both = [(x["work_to_solve"], y["work_to_solve"]) for x, y in zip(cell[pk, own], cell[pk, lib])
                    if x["solved"] and y["solved"]]
            if len(both) >= 20:
                m, ci, pv = bootstrap_ratio(*zip(*both))
                ratios.append(dict(problem=pk, own=own, library=lib, shared=len(both), ratio=m, interval=ci, p=pv))
    for r, q in zip(g2, holm([r["p_paired"] for r in g2])):
        r["p_paired_holm"] = float(q)
    for r, q in zip(ratios, holm([r["p"] for r in ratios])):
        r["p_holm"] = float(q)
    return dict(table=table, runs=[{k: v for k, v in r.items() if k != "x"} for r in rows],
                g1=dict(rows=g1, largest_difference=worst, holds=bool(worst <= 1e-6)),
                g2=dict(rows=g2, holds=bool(all(r["ok"] for r in g2 if r["own"] in ("bfgs", "newton")))),
                work_ratios=ratios)


EXPERIMENTS = dict(p1=p1, p2=p2, p3=p3, orders=orders, noise=noise, solve_error=solve_error,
                   endpoints=endpoints, benchmark=benchmark, followup=followup)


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
