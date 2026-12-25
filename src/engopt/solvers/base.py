"""Shared driver for the educational solvers: bookkeeping, stopping and refusal of mismatches."""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np

from ..linalg import NotPositiveDefinite
from ..linesearch import LineSearchFailed
from ..problem import Problem, ProblemClass
from ..record import Budget, BudgetSpent, Evaluator, RunRecord, Stop


class ProblemMismatch(TypeError):
    """The solver has no business with this problem."""


class EducationalSolverWarning(UserWarning):
    pass


class _Stop(Exception):
    def __init__(self, reason, message=""):
        self.reason, self.message = reason, message


@dataclass
class Solver:
    gtol: float = 1e-8             # on the infinity norm of the gradient
    gradient: str = "analytic"     # or "forward", "central", "complex"

    name: ClassVar[str] = "abstract"
    tier: ClassVar[str] = "educational"
    accepts: ClassVar[frozenset] = frozenset(ProblemClass)
    needs_hessian: ClassVar[bool] = False
    handles_constraints: ClassVar[bool] = False

    def _extra(self, ev) -> dict:
        """Fields of the run record that only constrained solvers fill in."""
        return {}

    def refuse_mismatch(self, p: Problem):
        if p.problem_class not in self.accepts:
            raise ProblemMismatch(f"{self.name} does not accept a {p.problem_class.value} problem")
        if not self.handles_constraints and not p.is_unconstrained:
            raise ProblemMismatch(f"{self.name} ignores constraints, so it refuses {p.name!r}")
        if self.needs_hessian and p.hess is None:
            raise ProblemMismatch(f"{self.name} needs a Hessian")
        if self.gradient == "analytic" and p.grad is None:
            raise ProblemMismatch(f"{p.name!r} has no gradient; choose gradient='central'")
        if self.tier == "educational" and p.meta.get("case_study"):
            warnings.warn(f"{self.name} is an educational solver; use a library adapter for "
                          "design results", EducationalSolverWarning, stacklevel=3)

    def solve(self, problem: Problem, x0=None, budget: Budget | None = None, callback=None) -> RunRecord:
        """`callback(x, f, g)` sees every iterate; returning True stops the run."""
        self.refuse_mismatch(problem)
        budget = budget or Budget()
        x0 = np.array(problem.x0 if x0 is None else x0, float)
        ev = Evaluator(problem, budget, self.gradient)
        self._xs, self._fs, self._gs, self._callback = [], [], [], callback
        t = time.perf_counter()
        try:
            self._run(ev, x0.copy(), budget)
            reason, msg = Stop.MAX_ITER, ""
        except _Stop as s:
            reason, msg = s.reason, s.message
        except BudgetSpent:
            reason, msg = Stop.BUDGET, ""
        except LineSearchFailed as e:
            reason, msg = Stop.LINE_SEARCH, str(e)
        except NotPositiveDefinite as e:
            reason, msg = Stop.NOT_FINITE, str(e)
        dt = time.perf_counter() - t
        x = self._xs[-1] if self._xs else x0
        return RunRecord(
            self.name, self.tier, problem.name, problem.n, x0, x,
            self._fs[-1] if self._fs else float("nan"),
            self._gs[-1] if self._gs else float("nan"),
            reason, max(len(self._xs) - 1, 0), ev.nf, ev.ng, ev.nh, ev.work, asdict(self), msg, seconds=dt,
            path_x=self._xs, path_f=self._fs, path_g=self._gs, trace=ev.trace, **self._extra(ev))

    def _accept(self, x, f, g):
        """Record an iterate, then test whether to stop."""
        gn = float(np.linalg.norm(g, np.inf))
        if not (np.isfinite(f) and np.isfinite(gn)):
            raise _Stop(Stop.NOT_FINITE, "previous iterate kept")
        self._xs.append(x.copy())
        self._fs.append(f)
        self._gs.append(gn)
        if self._callback and bool(self._callback(x, f, g)):
            raise _Stop(Stop.CALLBACK)
        if gn <= self.gtol:
            raise _Stop(Stop.GRADIENT)
        if np.linalg.norm(x, np.inf) > 1e12 or f < -1e30:
            raise _Stop(Stop.UNBOUNDED)

    def _run(self, ev: Evaluator, x, budget: Budget):
        raise NotImplementedError
