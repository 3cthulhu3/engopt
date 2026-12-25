"""Newton, quasi-Newton and trust-region methods (theory module T6)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..linalg import cho_solve, modified_cholesky
from ..linesearch import backtracking, strong_wolfe
from ..record import Stop
from .base import Solver, _Stop


@dataclass
class Newton(Solver):
    """Newton's method.

    globalize=True: Hessian shifted until positive definite, then an Armijo step.
    globalize=False: the textbook iteration, which may diverge or stop at a saddle or maximum.
    """
    globalize: bool = True
    name: ClassVar[str] = "Newton"
    needs_hessian: ClassVar[bool] = True

    def _run(self, ev, x, budget):
        self.shifts = []
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        for _ in range(budget.max_iter):
            H = ev.hess(x)
            if self.globalize:
                L, tau = modified_cholesky(H)
                self.shifts.append(tau)
                p = -cho_solve(L, g)
                a, f = backtracking(lambda t: ev.f(x + t * p), f, g @ p)
                x = x + a * p
            else:
                try:
                    x = x - np.linalg.solve(H, g)
                except np.linalg.LinAlgError:
                    raise _Stop(Stop.NOT_FINITE, "singular Hessian") from None
                f = ev.f(x)
            g = ev.grad(x)
            self._accept(x, f, g)


@dataclass
class _WolfeQuasiNewton(Solver):
    """Common loop: direction from the subclass, strong Wolfe step, curvature pair (s, y).

    trial: first step tried by the line search. "unit" is the textbook choice, needed in the long
    run for superlinear convergence. "decrease" caps it by the step at which a quadratic would
    repeat the previous decrease in f, which is the rule in SciPy's BFGS.
    """
    c2: float = 0.9
    trial: str = "unit"

    def _run(self, ev, x, budget):
        self._reset(ev.p.n)
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        first, f_old = True, None
        for _ in range(budget.max_iter):
            p = self._direction(g)
            if g @ p >= 0:                       # rounding destroyed positive definiteness
                self._reset(ev.p.n)
                p, first = -g, True
            cache = {}

            def dphi(t):
                cache[t] = ev.grad(x + t * p)
                return cache[t] @ p
            a0 = 1.0 / max(1.0, np.linalg.norm(g)) if first else 1.0
            if self.trial == "decrease" and f_old is not None and f < f_old and g @ p < 0:
                a0 = min(1.0, 2.02 * (f - f_old) / (g @ p))      # expect the last decrease again
            f_old = f
            a, f = strong_wolfe(lambda t: ev.f(x + t * p), dphi, f, g @ p, a0=a0, c2=self.c2)
            s = a * p
            x = x + s
            y = cache[a] - g
            g = cache[a]
            self._accept(x, f, g)
            # the Wolfe condition gives s'y > 0 in exact arithmetic; skip the pair if rounding says no
            # or if s'y is so small that 1 / s'y would overflow
            if s @ y > max(1e-14 * np.linalg.norm(s) * np.linalg.norm(y), 1e-200):
                self._update(s, y, first)
                first = False


@dataclass
class BFGS(_WolfeQuasiNewton):
    """Dense BFGS on the inverse Hessian.

    scale_first: multiply the initial identity by s'y / y'y before the first update. This removes
    the dependence on the units of f and x. SciPy keeps the plain identity (scale_first=False).
    """
    scale_first: bool = True
    name: ClassVar[str] = "BFGS"

    def _reset(self, n):
        self.H = np.eye(n)

    def _direction(self, g):
        return -self.H @ g

    def _update(self, s, y, first):
        rho = 1 / (s @ y)
        if first and self.scale_first:
            self.H = np.eye(s.size) * (s @ y) / (y @ y)
        Hy = self.H @ y
        self.H += rho * (1 + rho * (y @ Hy)) * np.outer(s, s) - rho * (np.outer(s, Hy) + np.outer(Hy, s))


@dataclass
class LBFGS(_WolfeQuasiNewton):
    """Limited-memory BFGS: two-loop recursion over the last `memory` pairs."""
    memory: int = 10
    name: ClassVar[str] = "L-BFGS"

    def _reset(self, n):
        self.pairs = deque(maxlen=self.memory)

    def _direction(self, g):
        q, alphas = g.copy(), []
        for s, y, rho in reversed(self.pairs):
            a = rho * (s @ q)
            q -= a * y
            alphas.append(a)
        if self.pairs:
            s, y, _ = self.pairs[-1]
            q *= (s @ y) / (y @ y)
        for (s, y, rho), a in zip(self.pairs, reversed(alphas)):
            q += (a - rho * (y @ q)) * s
        return -q

    def _update(self, s, y, first):
        self.pairs.append((s, y, 1 / (s @ y)))


def trust_region_step(B, g, radius):
    """Global minimizer of g'p + p'Bp/2 over |p| <= radius, by eigendecomposition.

    p solves (B + lam I) p = -g with lam >= 0, B + lam I >= 0 and lam (radius - |p|) = 0
    (More and Sorensen). Includes the "hard case", where g has no component along the lowest
    eigenvector. Costs O(n^3), so it suits small dense problems.
    """
    w, V = np.linalg.eigh(B)
    c = V.T @ g
    gn = np.linalg.norm(g)
    if w[0] > 0:
        p = -c / w
        if np.linalg.norm(p) <= radius:
            return V @ p, 0.0
    size = max(np.abs(w).max(), gn / radius, np.finfo(float).tiny)
    lo = max(0.0, -w[0])
    low = w - w[0] <= 1e-12 * size
    if np.linalg.norm(c[low]) <= 1e-14 * max(gn, np.finfo(float).tiny):   # hard case possible
        p = np.where(low, 0.0, -c / np.where(low, 1.0, w + lo))
        r = np.linalg.norm(p)
        if r <= radius:
            p[0] += np.sqrt(radius**2 - r**2)
            return V @ p, lo
    hi = lo + gn / radius + 1e-12 * size                                 # |p(hi)| <= radius
    a, b = lo, hi
    lam = 0.5 * (a + b)
    for _ in range(200):
        d = np.maximum(w + lam, 1e-300)      # lam sits above -w[0] up to rounding
        p = -c / d
        r = np.linalg.norm(p)
        if not np.isfinite(r):
            a, lam = lam, 0.5 * (lam + b)
            continue
        if abs(r - radius) <= 1e-12 * radius or b - a <= 1e-16 * max(size, b):
            break
        a, b = (lam, b) if r > radius else (a, lam)
        # Newton on 1/|p| - 1/radius, nearly linear in lam
        with np.errstate(over="ignore", invalid="ignore"):
            step = (r / radius - 1) * r**2 / np.sum(c**2 / d**3)
        lam = lam + step if a < lam + step < b else 0.5 * (a + b)
    return V @ p, lam


@dataclass
class _TrustRegion(Solver):
    radius: float = 1.0
    radius_max: float = 1e3
    eta: float = 1e-4            # accept a step when actual/predicted decrease exceeds this

    def _run(self, ev, x, budget):
        f, g = ev.f(x), ev.grad(x)
        self._accept(x, f, g)
        B, r = self._start(ev, x), self.radius
        for _ in range(budget.max_iter):
            if not np.all(np.isfinite(B)):
                raise _Stop(Stop.NOT_FINITE, "model Hessian not finite")
            p, lam = trust_region_step(B, g, r)
            with np.errstate(over="ignore", invalid="ignore"):
                pred = -(g @ p + 0.5 * p @ B @ p)
            f_new = ev.f(x + p)
            noise = 1e-14 * max(1.0, abs(f))
            tiny = pred < 10 * noise             # decrease no longer measurable: trust the model
            ratio = 1.0 if tiny and f_new <= f + 10 * noise else ((f - f_new) / pred if np.isfinite(f_new) else -1.0)
            pn = np.linalg.norm(p)
            if ratio < 0.25:
                r = 0.25 * pn
            elif ratio > 0.75 and pn > 0.99 * r:
                r = min(2 * r, self.radius_max)
            if r < 1e-16 * max(1.0, np.linalg.norm(x)):
                raise _Stop(Stop.SMALL_STEP)
            take = ratio > self.eta
            B, g_new = self._model(ev, B, x, p, g, take)
            if take:
                x, f, g = x + p, f_new, g_new
                self._accept(x, f, g)


@dataclass
class TrustRegionNewton(_TrustRegion):
    """Exact Hessian, exact subproblem. Can leave saddles and maxima along negative curvature."""
    name: ClassVar[str] = "trust-region Newton"
    needs_hessian: ClassVar[bool] = True

    def _start(self, ev, x):
        return ev.hess(x)

    def _model(self, ev, B, x, p, g, take):
        return (ev.hess(x + p), ev.grad(x + p)) if take else (B, g)


@dataclass
class SR1(_TrustRegion):
    """Symmetric rank-one updates, which may be indefinite, inside a trust region."""
    name: ClassVar[str] = "SR1 trust region"

    def _start(self, ev, x):
        return np.eye(x.size)

    def _model(self, ev, B, x, p, g, take):
        g_new = ev.grad(x + p)
        if np.all(np.isfinite(g_new)):
            v = g_new - g - B @ p
            if abs(v @ p) >= 1e-8 * np.linalg.norm(v) * np.linalg.norm(p) and v @ p != 0:
                B = B + np.outer(v, v) / (v @ p)
        return B, g_new
