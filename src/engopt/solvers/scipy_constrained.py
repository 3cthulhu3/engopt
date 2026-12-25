"""Production tier for constrained problems: SciPy's SLSQP and trust-constr, and IPOPT via CasADi."""

from __future__ import annotations

import contextlib
import io
import time
import warnings
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import BFGS, Bounds, NonlinearConstraint, minimize

from ..constraints import Constraints, violation
from ..record import Budget, BudgetSpent, Evaluator, RunRecord, Stop
from .base import Solver


def _record(solver, name, p, x0, x, stop, msg, dt, ev=None, its=0, counts=None, lam=None, nu=None):
    rows = Constraints(p)
    with np.errstate(all="ignore"):                    # reporting only, not charged to the solver
        c, h = rows.values(x)
        f = float(p.f(x))
    nf, ng, nh, nc, nj, work = counts or (ev.nf, ev.ng, ev.nh, ev.nc, ev.nj, ev.work)
    return RunRecord(name, solver.tier, p.name, p.n, x0, np.asarray(x, float), f, float("nan"), stop, its, nf, ng, nh, work,
                     asdict(solver), msg, lam, nu, violation(c, h), nc, nj, seconds=dt)


@dataclass
class SciPyConstrained(Solver):
    method: str = "SLSQP"
    name: ClassVar[str] = "SciPy constrained"
    tier: ClassVar[str] = "production"
    handles_constraints: ClassVar[bool] = True

    def solve(self, problem, x0=None, budget=None, callback=None) -> RunRecord:
        self.refuse_mismatch(problem)
        p, budget = problem, budget or Budget()
        x0 = np.array(p.x0 if x0 is None else x0, float)
        ev = Evaluator(p, budget, self.gradient)
        mg, last = ev.rows.mg, {}

        def cached(kind, F, x):                        # SciPy asks for g and h separately
            if kind not in last or not np.array_equal(last[kind][0], x):
                last[kind] = (x.copy(), F(x))
            return last[kind][1]
        G, H = (lambda x: cached("c", ev.c, x)[0][:mg]), (lambda x: cached("c", ev.c, x)[1])
        JG, JH = (lambda x: cached("j", ev.jac, x)[0][:mg]), (lambda x: cached("j", ev.jac, x)[1])
        n = p.n
        full = lambda b, v: np.full(n, v) if b is None else np.broadcast_to(b, (n,)).astype(float)
        bounds = None if p.lower is None and p.upper is None else Bounds(full(p.lower, -np.inf), full(p.upper, np.inf))
        kw, cons = {}, []
        if self.method == "SLSQP":
            if mg:
                cons.append(dict(type="ineq", fun=lambda x: -G(x), jac=lambda x: -JG(x)))
            if ev.rows.p_eq:
                cons.append(dict(type="eq", fun=H, jac=JH))
            # Below about 1e-9 SLSQP can stand at the exact solution and still not stop.
            opts = dict(ftol=1e-8, maxiter=min(budget.max_iter, 1000))
        else:
            hg = BFGS() if p.hess_g is None else lambda x, v: np.tensordot(v, p.hess_g(x), 1)
            hh = BFGS() if p.hess_h is None else lambda x, v: np.tensordot(v, p.hess_h(x), 1)
            if mg:
                cons.append(NonlinearConstraint(G, -np.inf, 0, jac=JG, hess=hg))
            if ev.rows.p_eq:
                cons.append(NonlinearConstraint(H, 0, 0, jac=JH, hess=hh))
            kw["hess"] = ev.hess
            # Its gtol test ignores complementarity: with inequalities it can stop far down the
            # barrier path and call that success. So gtol is disabled and the other tests decide.
            opts = dict(gtol=1e-30 if ev.rows.m else 1e-9, xtol=1e-10, barrier_tol=1e-9, maxiter=min(budget.max_iter, 2000))
        path = [x0]

        def seen(xk, *_):
            path.append(np.array(xk))
        t = time.perf_counter()
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = minimize(ev.f, x0, jac=ev.grad, method=self.method, bounds=bounds, constraints=cons,
                             options=opts, callback=seen, **kw)
            x, msg, its = r.x, str(r.message), int(r.nit)
            stop = Stop.KKT if r.success else Stop.LIBRARY
        except BudgetSpent:
            x, msg, stop, its = path[-1], "", Stop.BUDGET, len(path) - 1
        return _record(self, f"SciPy {self.method}", p, x0, x, stop, msg, time.perf_counter() - t, ev, its)


@dataclass
class IPOPT(Solver):
    """IPOPT with exact derivatives. The problem's functions are called with CasADi symbols."""
    name: ClassVar[str] = "IPOPT"
    tier: ClassVar[str] = "production"
    handles_constraints: ClassVar[bool] = True

    def solve(self, problem, x0=None, budget=None, callback=None) -> RunRecord:
        import casadi as ca
        self.refuse_mismatch(problem)
        p, budget = problem, budget or Budget()
        x0 = np.array(p.x0 if x0 is None else x0, float)
        rows, n = Constraints(p), p.n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)   # np.log on a symbol is what we want
            return self._solve(ca, p, budget, x0, rows, n)

    def _solve(self, ca, p, budget, x0, rows, n):
        s = np.array([ca.SX.sym(f"x{i}") for i in range(n)], dtype=object)
        # call the untouched functions: the wrapped ones convert to float arrays
        g = list(p.meta["g"](s)) if rows.mg else []
        h = list(p.meta["h"](s)) if rows.p_eq else []
        full = lambda b, v: np.full(n, v) if b is None else np.broadcast_to(b, (n,)).astype(float)
        nlp = dict(x=ca.vertcat(*s), f=p.f(s), g=ca.vertcat(*g, *h))
        opts = {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.tol": 1e-9,
                "ipopt.max_iter": min(budget.max_iter, 3000), "error_on_fail": False, "show_eval_warnings": False}
        solver = ca.nlpsol("s", "ipopt", nlp, opts)
        t = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            r = solver(x0=x0, lbx=full(p.lower, -np.inf), ubx=full(p.upper, np.inf),
                       lbg=[-np.inf] * len(g) + [0] * len(h), ubg=[0] * (len(g) + len(h)))
        dt, st = time.perf_counter() - t, solver.stats()
        x, y, z = (np.array(r[k]).ravel() for k in ("x", "lam_g", "lam_x"))
        status = st["return_status"]
        stop = {"Solve_Succeeded": Stop.KKT, "Infeasible_Problem_Detected": Stop.INFEASIBLE,
                "Diverging_Iterates": Stop.UNBOUNDED}.get(status, Stop.LIBRARY)
        k = lambda name: int(st.get(f"n_call_{name}", 0))
        nf, ng, nc, nj, nh = k("nlp_f"), k("nlp_grad_f"), k("nlp_g"), k("nlp_jac_g"), k("nlp_hess_l")
        work = nf + ng + (nc + min(rows.general, n) * nj if rows.general else 0) + n * nh
        lam = np.concatenate([y[: rows.mg], np.maximum(-z[rows.lo], 0), np.maximum(z[rows.up], 0)])
        return _record(self, "IPOPT", p, x0, x, stop, status, dt, its=int(st["iter_count"]),
                       counts=(nf, ng, nh, nc, nj, float(work)), lam=lam, nu=y[rows.mg:])
