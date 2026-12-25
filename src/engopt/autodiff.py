"""Forward-mode automatic differentiation to second order (theory module T4).

A Jet carries a value, its gradient and its Hessian through ordinary arithmetic:
    (a b)'' = a b'' + b a'' + a' b'^T + b' a'^T,     phi(a)'' = phi'(a) a'' + phi''(a) a' a'^T.
Exact up to rounding. The cost is about n^2 per operation, so it suits small dense problems.
"""

from __future__ import annotations

import numpy as np


class Jet:
    __slots__ = ("v", "g", "H")
    __array_priority__ = 1000

    def __init__(self, v, g, H):
        self.v, self.g, self.H = v, g, H

    def _chain(self, p0, p1, p2):
        return Jet(p0, p1 * self.g, p1 * self.H + p2 * np.outer(self.g, self.g))

    def __add__(self, o):
        return Jet(self.v + o.v, self.g + o.g, self.H + o.H) if isinstance(o, Jet) else Jet(self.v + o, self.g, self.H)
    __radd__ = __add__

    def __neg__(self): return Jet(-self.v, -self.g, -self.H)
    def __sub__(self, o): return self + (-o)
    def __rsub__(self, o): return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.v * o, self.g * o, self.H * o)
        c = np.outer(self.g, o.g)
        return Jet(self.v * o.v, self.v * o.g + o.v * self.g, self.v * o.H + o.v * self.H + c + c.T)
    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * o._chain(1 / o.v, -1 / o.v**2, 2 / o.v**3) if isinstance(o, Jet) else self * (1 / o)

    def __rtruediv__(self, o): return self._chain(1 / self.v, -1 / self.v**2, 2 / self.v**3) * o

    def __pow__(self, k):
        if isinstance(k, Jet):
            raise TypeError("only constant exponents are supported")
        v = self.v
        with np.errstate(divide="ignore", invalid="ignore"):          # a root at zero has an infinite slope: say so, do not raise
            v = np.float64(v) if isinstance(v, float) else v
            return self._chain(v**k, k * v ** (k - 1) if k != 0 else 0.0, k * (k - 1) * v ** (k - 2) if k not in (0, 1) else 0.0)

    # NumPy calls these for np.log(jet), np.exp(jet), ...
    def log(self): return self._chain(np.log(self.v), 1 / self.v, -1 / self.v**2)
    def sqrt(self): return self**0.5

    def exp(self):
        e = np.exp(self.v)
        return self._chain(e, e, e)

    def sin(self): return self._chain(np.sin(self.v), np.cos(self.v), -np.sin(self.v))
    def cos(self): return self._chain(np.cos(self.v), -np.sin(self.v), -np.cos(self.v))


def seed(x):
    """The independent variables as jets."""
    x = np.asarray(x, float)
    I, Z = np.eye(x.size), np.zeros((x.size, x.size))
    out = np.empty(x.size, dtype=object)
    for i, v in enumerate(x):
        out[i] = Jet(float(v), I[i], Z)
    return out


def _lift(y, n):
    return y if isinstance(y, Jet) else Jet(float(y), np.zeros(n), np.zeros((n, n)))


def derivatives(F, x):
    """Values, Jacobian and Hessians of a scalar or a sequence of scalars F(x)."""
    y = F(seed(x))
    n = np.size(x)
    if isinstance(y, Jet) or np.ndim(y) == 0:
        y = _lift(y, n)
        return y.v, y.g, y.H
    y = [_lift(v, n) for v in y]
    return np.array([v.v for v in y]), np.array([v.g for v in y]).reshape(len(y), n), np.array([v.H for v in y]).reshape(len(y), n, n)
