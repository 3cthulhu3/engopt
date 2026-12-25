"""Run records and the counting evaluator that sits between a problem and a solver."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from enum import Enum

import numpy as np
import scipy

from .constraints import Constraints
from .derivatives import difference_gradient
from .problem import Problem


class Stop(Enum):
    """Why a solver stopped. None of these says that the point is a minimum; see `verify`."""
    GRADIENT = "gradient tolerance reached"
    KKT = "KKT residual below tolerance"
    INFEASIBLE = "no feasible point found: the violation is stationary here"
    MAX_ITER = "iteration limit"
    BUDGET = "evaluation budget spent"
    LINE_SEARCH = "line search found no acceptable step"
    SMALL_STEP = "step below rounding level"
    NOT_FINITE = "non-finite value"
    UNBOUNDED = "iterates or objective diverged"
    CALLBACK = "stopped by the caller"
    LIBRARY = "library-specific stop"


@dataclass(frozen=True)
class Budget:
    """`work` is counted in function-evaluation equivalents, see `Evaluator.work`."""
    work: float = 1e5
    max_iter: int = 100_000


class BudgetSpent(Exception):
    pass


class Evaluator:
    """Counts evaluations outside the solver and keeps the best value found at each cost.

    Cost convention: f = 1, gradient = 1, Hessian = n. This is the reverse-mode view (a gradient
    costs a small multiple of f, a Hessian about n gradients). A gradient by differences instead
    calls `f` through this evaluator, so it is charged its true n or 2n evaluations.
    """

    def __init__(self, problem: Problem, budget: Budget, gradient: str = "analytic"):
        self.p, self.budget, self.gradient = problem, budget, gradient
        self.nf = self.ng = self.nh = 0
        self.work = 0.0
        self.trace: list[tuple[float, float]] = []   # (work, best f so far)
        self.best_f, self.best_x = np.inf, None
        self.nc = self.nj = 0
        self.rows = Constraints(problem)

    def _charge(self, cost):
        if self.work + cost > self.budget.work:
            raise BudgetSpent
        self.work += cost

    def f(self, x):
        self._charge(1)
        self.nf += 1
        with np.errstate(over="ignore", invalid="ignore"):
            v = self.p.f(x)
        if np.iscomplexobj(x):          # a complex-step probe: keep the imaginary part, log nothing
            return complex(v)
        v = float(v)
        if v < self.best_f:
            self.best_f, self.best_x = v, np.array(x, float)
            self.trace.append((self.work, v))
        return v

    def grad(self, x):
        if self.gradient != "analytic":
            self.ng += 1
            return difference_gradient(self.f, x, self.gradient)
        self._charge(1)
        self.ng += 1
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(self.p.grad(x), float)

    def hess(self, x):
        self._charge(self.p.n)
        self.nh += 1
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(self.p.hess(x), float)

    # Constraints. All of g and h together cost 1, their Jacobian min(rows, n). Bounds are free.
    def c(self, x):
        if self.rows.general:
            self._charge(1)
            self.nc += 1
        with np.errstate(all="ignore"):
            return self.rows.values(x)

    def jac(self, x):
        if self.rows.general:
            self._charge(min(self.rows.general, self.p.n))
            self.nj += 1
        return self.rows.jacobians(x)

    def hess_lagrangian(self, x, lam, nu):
        """Hessian of f + lam'c + nu'h. Costs n like a Hessian of f: the sum is one function."""
        self._charge(self.p.n)
        self.nh += 1
        return self.rows.hess_lagrangian(x, lam, nu)


@dataclass
class RunRecord:
    solver: str
    tier: str
    problem: str
    n: int
    x0: np.ndarray
    x: np.ndarray
    f: float
    grad_norm: float               # as the solver saw it, infinity norm
    stop: Stop
    iterations: int
    nf: int
    ng: int
    nh: int
    work: float
    options: dict
    message: str = ""
    lam: np.ndarray | None = None  # multipliers of the inequality rows: g, then lower, then upper bounds
    nu: np.ndarray | None = None   # multipliers of h
    violation: float = 0.0         # largest constraint violation, as the solver saw it
    nc: int = 0
    nj: int = 0
    certificate: tuple | None = None   # (lam, nu) proving that a convex QP is infeasible
    seconds: float = float("nan")
    path_x: list = field(default_factory=list, repr=False)
    path_f: list = field(default_factory=list, repr=False)
    path_g: list = field(default_factory=list, repr=False)
    trace: list = field(default_factory=list, repr=False)
    path_v: list = field(default_factory=list, repr=False)

    def work_to(self, target: float) -> float:
        """Cost at which some evaluated point first had f <= target (inf if never)."""
        return next((w for w, v in self.trace if v <= target), float("inf"))

    def iterations_to(self, target: float) -> float:
        return next((k for k, v in enumerate(self.path_f) if v <= target), float("inf"))

    def to_dict(self, paths=False) -> dict:
        d = asdict(self)
        d["stop"] = self.stop.name
        if not paths:
            for k in ("path_x", "path_f", "path_g", "trace", "path_v"):
                d.pop(k)
        return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "machine": platform.machine(), "system": platform.system()}
