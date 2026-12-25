"""Numerical differentiation and the derivative checker (theory module T4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

U = np.finfo(float).eps
# Steps that balance truncation against rounding, up to problem-dependent constants (report, T4).
DEFAULT_STEP = {"forward": U ** (1 / 2), "central": U ** (1 / 3), "complex": 1e-20}


def difference_gradient(f, x, method="central", step=None):
    """Gradient of f at x. `step` is relative to max(1, |x_i|).

    forward: n extra calls, error O(h).   central: 2n calls, error O(h^2).
    complex: n calls, no subtraction, so no rounding penalty for small h; f must be analytic
    and written so that it accepts complex numbers (no abs, max, comparisons or norms).
    """
    x = np.asarray(x, float)
    h = (DEFAULT_STEP[method] if step is None else step) * np.maximum(1.0, np.abs(x))
    out = np.empty(x.size)
    if method == "complex":
        for i in range(x.size):
            z = x.astype(complex)
            z[i] += 1j * h[i]
            out[i] = np.imag(f(z)) / h[i]
        return out
    f0 = f(x) if method == "forward" else None
    for i in range(x.size):
        up = x.copy()
        up[i] += h[i]
        if method == "forward":
            out[i] = (f(up) - f0) / (up[i] - x[i])     # the step actually taken, after rounding
        elif method == "central":
            dn = x.copy()
            dn[i] -= h[i]
            out[i] = (f(up) - f(dn)) / (up[i] - dn[i])
        else:
            raise ValueError(f"unknown method {method!r}")
    return out


def difference_jacobian(F, x, step=None):
    """Central-difference Jacobian of a vector function."""
    x = np.asarray(x, float)
    h = (DEFAULT_STEP["central"] if step is None else step) * np.maximum(1.0, np.abs(x))
    cols = []
    for i in range(x.size):
        up, dn = x.copy(), x.copy()
        up[i] += h[i]
        dn[i] -= h[i]
        cols.append((np.asarray(F(up)) - np.asarray(F(dn))) / (up[i] - dn[i]))
    return np.array(cols).T


class DerivativeError(ValueError):
    pass


@dataclass(frozen=True)
class DerivativeReport:
    gradient_error: float
    hessian_error: float | None
    asymmetry: float | None
    ok: bool
    worst_gradient_index: int


def check_constraint_derivatives(problem, x=None, tol=1e-6) -> float:
    """Largest relative error of the constraint Jacobians and Hessians against differences."""
    if x is None:
        x = problem.x0 + 0.1 * np.sin(1.0 + np.arange(problem.n)) * np.maximum(1.0, np.abs(problem.x0))
    worst = 0.0
    for F, J, H in ((problem.g, problem.jac_g, problem.hess_g), (problem.h, problem.jac_h, problem.hess_h)):
        if F is None:
            continue
        Jd = difference_jacobian(F, x)
        worst = max(worst, np.abs(J(x) - Jd).max() / max(1.0, np.abs(Jd).max()))
        if H is not None:
            Hd = difference_jacobian(lambda z: np.asarray(J(z)).ravel(), x).reshape(np.shape(H(x)))
            worst = max(worst, np.abs(H(x) - Hd).max() / max(1.0, np.abs(Hd).max()))
    if worst > tol:
        raise DerivativeError(f"{problem.name}: constraint derivatives off by {worst:.1e}")
    return float(worst)


def check_derivatives(problem, x=None, tol=1e-5, raise_on_error=True) -> DerivativeReport:
    """Compare coded derivatives with central differences at x (default: a point near x0).

    The point is shifted off x0 because coded errors often vanish at special points.
    """
    if x is None:
        x = problem.x0 + 0.1 * np.sin(1.0 + np.arange(problem.n)) * np.maximum(1.0, np.abs(problem.x0))
    if problem.grad is None:
        raise DerivativeError(f"{problem.name}: no gradient to check")
    g, gd = problem.grad(x), difference_gradient(problem.f, x)
    # scale includes |f| because differences of f cannot resolve gradients below about |f| u^(2/3)
    scale = max(1.0, np.linalg.norm(gd, np.inf), abs(float(problem.f(x))))
    diff = np.abs(g - gd)
    ge, he, asym = float(diff.max() / scale), None, None
    if problem.hess is not None:
        H, Hd = problem.hess(x), difference_jacobian(problem.grad, x)
        s = max(1.0, np.abs(Hd).max())
        he, asym = float(np.abs(H - Hd).max() / s), float(np.abs(H - H.T).max() / s)
    ok = ge <= tol and (he is None or (he <= tol and asym <= 1e-12))
    rep = DerivativeReport(ge, he, asym, bool(ok), int(diff.argmax()))
    if raise_on_error and not ok:
        raise DerivativeError(f"{problem.name}: derivatives disagree with differences: {rep}")
    return rep
