"""Production tier: SciPy's minimizers behind the same interface and the same counters."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import minimize

from ..record import Budget, BudgetSpent, Evaluator, RunRecord, Stop
from .base import Solver

_HESS = {"Newton-CG", "trust-exact"}
_OPTS = {"BFGS": lambda t, m: {"gtol": t, "maxiter": m},
         "L-BFGS-B": lambda t, m: {"gtol": t, "ftol": 0.0, "maxiter": m, "maxfun": 10**9},
         "CG": lambda t, m: {"gtol": t, "maxiter": m},
         "Newton-CG": lambda t, m: {"xtol": 1e-12, "maxiter": m},
         "trust-exact": lambda t, m: {"gtol": t, "maxiter": m}}


@dataclass
class SciPy(Solver):
    method: str = "BFGS"
    name: ClassVar[str] = "SciPy"
    tier: ClassVar[str] = "production"

    def solve(self, problem, x0=None, budget=None, callback=None) -> RunRecord:
        self.refuse_mismatch(problem)
        budget = budget or Budget()
        x0 = np.array(problem.x0 if x0 is None else x0, float)
        ev = Evaluator(problem, budget, self.gradient)
        path = [x0.copy()]

        def cb(xk):
            path.append(np.array(xk))
            if callback:
                callback(xk, None, None)
        kw = {"hess": ev.hess} if self.method in _HESS else {}
        t = time.perf_counter()
        try:
            with np.errstate(all="ignore"):
                r = minimize(ev.f, x0, jac=ev.grad, method=self.method, callback=cb,
                             options=_OPTS[self.method](self.gtol, budget.max_iter), **kw)
            x, msg = r.x, str(r.message)
            stop = Stop.GRADIENT if r.success else Stop.LIBRARY
        except BudgetSpent:
            x, msg, stop = (ev.best_x if ev.best_x is not None else x0), "", Stop.BUDGET
        dt = time.perf_counter() - t
        with np.errstate(all="ignore"):              # reporting only, not charged to the solver
            f = float(problem.f(x))
            gn = float(np.linalg.norm(problem.grad(x), np.inf)) if problem.grad else float("nan")
            pf = [float(problem.f(z)) for z in path]
        return RunRecord(f"SciPy {self.method}", self.tier, problem.name, problem.n, x0, np.asarray(x), f, gn,
                         stop, len(path) - 1, ev.nf, ev.ng, ev.nh, ev.work, asdict(self), msg, seconds=dt,
                         path_x=path, path_f=pf, trace=ev.trace)
