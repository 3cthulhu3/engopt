"""All constraints of a problem in one shape: c(x) <= 0 (g, then lower, then upper bounds), h(x) = 0."""

from __future__ import annotations

import numpy as np


class Constraints:
    def __init__(self, p):
        self.p, n = p, p.n
        finite = lambda b: np.array([], int) if b is None else np.flatnonzero(np.isfinite(np.broadcast_to(b, (n,))))
        self.lo, self.up = finite(p.lower), finite(p.upper)
        self.mg = 0 if p.g is None else len(p.g(p.x0))
        self.p_eq = 0 if p.h is None else len(p.h(p.x0))
        self.m = self.mg + self.lo.size + self.up.size
        self.general = self.mg + self.p_eq
        I = np.eye(n)
        self._Jb = np.vstack([-I[self.lo], I[self.up]])
        self._l = np.broadcast_to(p.lower, (n,))[self.lo] if self.lo.size else np.zeros(0)
        self._u = np.broadcast_to(p.upper, (n,))[self.up] if self.up.size else np.zeros(0)

    @property
    def labels(self):
        return [f"g{i + 1}" for i in range(self.mg)] + [f"lower x{i + 1}" for i in self.lo] + [f"upper x{i + 1}" for i in self.up]

    def values(self, x):
        g = np.asarray(self.p.g(x), float) if self.mg else np.zeros(0)
        h = np.asarray(self.p.h(x), float) if self.p_eq else np.zeros(0)
        return np.concatenate([g, self._l - x[self.lo], x[self.up] - self._u]), h

    def jacobians(self, x):
        n = self.p.n
        G = np.asarray(self.p.jac_g(x), float).reshape(-1, n) if self.mg else np.zeros((0, n))
        H = np.asarray(self.p.jac_h(x), float).reshape(-1, n) if self.p_eq else np.zeros((0, n))
        return np.vstack([G, self._Jb]), H

    def hess_lagrangian(self, x, lam, nu):
        W = np.array(self.p.hess(x), float)
        if self.mg:
            W = W + np.tensordot(lam[: self.mg], self.p.hess_g(x), 1)
        if self.p_eq:
            W = W + np.tensordot(nu, self.p.hess_h(x), 1)
        return W


def violation(c, h):
    """Largest violation. Zero exactly when the point is feasible."""
    return float(max(np.max(c, initial=0.0), np.max(np.abs(h), initial=0.0)))
