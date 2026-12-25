"""Problem definition: what is minimized, what kind of problem it is, what is known about it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum

import numpy as np

Array = np.ndarray


class ProblemClass(Enum):
    CONVEX_QP = "convex quadratic"
    CONVEX_NLP = "convex, smooth"
    NLP = "non-convex, smooth"


@dataclass(frozen=True)
class Reference:
    """Known answer. `minimizers` lists all global minimizers when they are known."""
    f: float
    minimizers: tuple[tuple[float, ...], ...]
    source: str
    unique: bool = True


@dataclass(frozen=True)
class Scaling:
    """x = scale * z + shift. Solvers see z, the physics sees x."""
    scale: Array
    shift: Array

    def to_x(self, z): return self.scale * z + self.shift
    def to_z(self, x): return (np.asarray(x) - self.shift) / self.scale


@dataclass(frozen=True)
class Problem:
    """minimize f(x)  s.t.  g(x) <= 0,  h(x) = 0,  lower <= x <= upper.

    g and h return sequences. Their Jacobians have one row per constraint, their Hessians one
    n-by-n matrix per constraint. `from_functions` fills in all derivatives automatically.
    Solvers for unconstrained problems refuse the others.
    The functions must accept complex input if complex-step derivatives are to be used on them.
    """
    name: str
    n: int
    f: Callable[[Array], float]
    problem_class: ProblemClass
    x0: Array
    grad: Callable[[Array], Array] | None = None
    hess: Callable[[Array], Array] | None = None
    g: Callable[[Array], Array] | None = None
    h: Callable[[Array], Array] | None = None
    jac_g: Callable[[Array], Array] | None = None
    jac_h: Callable[[Array], Array] | None = None
    hess_g: Callable[[Array], Array] | None = None
    hess_h: Callable[[Array], Array] | None = None
    lower: Array | None = None
    upper: Array | None = None
    start_box: tuple[float, float] = (-2.0, 2.0)
    reference: Reference | None = None
    smoothness: float | None = None        # L: largest Hessian eigenvalue, if known everywhere
    strong_convexity: float | None = None  # mu: smallest one, if known everywhere
    notes: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def is_unconstrained(self) -> bool:
        free = lambda b: b is None or not np.any(np.isfinite(b))
        return self.g is None and self.h is None and free(self.lower) and free(self.upper)

    def rescaled(self, scale, shift=None) -> Problem:
        """The same problem in z, where x = scale * z + shift."""
        s = np.broadcast_to(np.asarray(scale, float), (self.n,)).copy()
        if np.any(s <= 0):
            raise ValueError("scale factors must be positive")
        t = np.zeros(self.n) if shift is None else np.asarray(shift, float)
        sc = Scaling(s, t)
        ref = self.reference
        if ref is not None:
            ref = replace(ref, minimizers=tuple(tuple(sc.to_z(m)) for m in ref.minimizers))
        def wrap(F, k):                  # k counts how many derivatives F has taken
            if F is None:
                return None
            if k == 0:
                return lambda z: F(sc.to_x(z))
            if k == 1:
                return lambda z: np.asarray(F(sc.to_x(z))) * s
            return lambda z: np.asarray(F(sc.to_x(z))) * np.outer(s, s)
        meta = {k: v for k, v in self.meta.items() if k != "qp"}
        return replace(
            self, name=f"{self.name} (rescaled)", x0=sc.to_z(self.x0),
            g=wrap(self.g, 0), h=wrap(self.h, 0), jac_g=wrap(self.jac_g, 1), jac_h=wrap(self.jac_h, 1),
            hess_g=wrap(self.hess_g, 2), hess_h=wrap(self.hess_h, 2),
            lower=None if self.lower is None else sc.to_z(self.lower),
            upper=None if self.upper is None else sc.to_z(self.upper),
            f=lambda z: self.f(sc.to_x(z)),
            grad=None if self.grad is None else (lambda z: s * self.grad(sc.to_x(z))),
            hess=None if self.hess is None else (lambda z: s[:, None] * self.hess(sc.to_x(z)) * s),
            reference=ref, smoothness=None, strong_convexity=None, meta={**meta, "scaling": sc})



def from_functions(name, f, x0, problem_class=ProblemClass.NLP, g=None, h=None, **kw) -> Problem:
    """Problem whose derivatives come from forward-mode automatic differentiation of f, g and h."""
    from .autodiff import derivatives
    x0 = np.asarray(x0, float)

    def part(F, k):
        return None if F is None else (lambda x: derivatives(F, x)[k])
    vec = lambda F: None if F is None else (lambda x: np.array(F(x)))
    meta = {**kw.pop("meta", {}), "g": g, "h": h}      # the untouched functions, for symbolic tools
    return Problem(name, x0.size, f, problem_class, x0, part(f, 1), part(f, 2), meta=meta, g=vec(g), h=vec(h),
                   jac_g=part(g, 1), jac_h=part(h, 1), hess_g=part(g, 2), hess_h=part(h, 2), **kw)
