"""Methods that use only the current gradient, plus nonlinear conjugate gradients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ..linesearch import F_NOISE, backtracking, exact, strong_wolfe
from ..problem import ProblemClass
from .base import ProblemMismatch, Solver


@dataclass
class GradientDescent(Solver):
    """x+ = x - a grad f(x).

    step="fixed": a = `alpha`, or 1/L when the problem states L. step="backtracking": Armijo,
    starting from twice the last accepted step.
    """
    step: str = "backtracking"
    alpha: float | None = None
    name: ClassVar[str] = "gradient descent"

    def _run(self, ev, x, budget):
        if self.step == "fixed":
            a = self.alpha if self.alpha is not None else (1 / ev.p.smoothness if ev.p.smoothness else None)
            if a is None:
                raise ProblemMismatch("a fixed step needs `alpha` or a problem with known L")
        else:
            a = 1.0
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        for _ in range(budget.max_iter):
            if self.step == "fixed":
                x = x - a * g
                f = ev.f(x)
            else:
                # Close to a minimum the decrease a |g|^2 is below the noise of f, so Armijo cannot
                # reject an overlong step and the iterates would hover. There, keep half of the
                # last step that was properly tested.
                testable = a * (g @ g) > 100 * F_NOISE * max(1.0, abs(f))
                if testable:
                    a, f = backtracking(lambda t: ev.f(x - t * g), f, -g @ g, a0=2 * a)
                    step = a
                else:
                    step = 0.5 * a
                    f = ev.f(x - step * g)
                x = x - step * g
            g = ev.grad(x)
            self._accept(x, f, g)


@dataclass
class SteepestDescent(Solver):
    """Exact line search along -M^-1 grad f, the steepest direction in the norm sqrt(d^T M d).

    metric=None is the Euclidean norm. For a quadratic the exact step is computed in closed form.
    """
    metric: np.ndarray | None = field(default=None, repr=False)
    name: ClassVar[str] = "steepest descent"

    def _run(self, ev, x, budget):
        Minv = None if self.metric is None else np.linalg.inv(self.metric)
        quad = ev.p.problem_class is ProblemClass.CONVEX_QP
        H = ev.hess(x) if quad else None
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        a = 1.0 / max(1.0, np.linalg.norm(g))
        for _ in range(budget.max_iter):
            p = -g if Minv is None else -Minv @ g
            if quad:
                a = -(g @ p) / (p @ H @ p)
            else:
                a = exact(lambda t: ev.grad(x + t * p) @ p, a0=a)
            x = x + a * p
            f, g = ev.f(x), ev.grad(x)
            self._accept(x, f, g)


@dataclass
class ConjugateGradient(Solver):
    """Nonlinear CG. variant "PR+" (Polak-Ribiere, clipped at zero) or "FR" (Fletcher-Reeves)."""
    variant: str = "PR+"
    c2: float = 0.1
    name: ClassVar[str] = "nonlinear CG"

    def _run(self, ev, x, budget):
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        p = -g
        a = 1.0 / max(1.0, np.linalg.norm(g))
        for _ in range(budget.max_iter):
            if g @ p >= -1e-10 * np.linalg.norm(g) * np.linalg.norm(p):
                p = -g                                         # restart: lost descent
            d0 = g @ p
            cache = {}

            def dphi(t):
                cache[t] = ev.grad(x + t * p)
                return cache[t] @ p
            a, f = strong_wolfe(lambda t: ev.f(x + t * p), dphi, f, d0, a0=a, c2=self.c2)
            x = x + a * p
            g_new = cache[a]
            self._accept(x, f, g_new)
            if self.variant == "FR":
                beta = (g_new @ g_new) / (g @ g)
            else:
                beta = max(0.0, g_new @ (g_new - g) / (g @ g))
            p = -g_new + beta * p
            g = g_new
            a = min(1e3, a * d0 / (g @ p)) if g @ p < 0 else a   # same first-order change as last step
