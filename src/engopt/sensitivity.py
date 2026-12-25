"""How an optimal solution moves with its data, without solving again (theory module T11).

At a regular solution the KKT equations define x and the multipliers as smooth functions of the data theta.
Differentiating them gives one linear system for all data at once. It fails, and says so, where a constraint
is on the point of switching: there the solution has a kink and no derivative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autodiff import derivatives


class NoDerivative(ValueError):
    """The solution is not a differentiable function of the data at this point."""


@dataclass
class SolutionDerivative:
    dx: np.ndarray                 # (n, p)
    df: np.ndarray                 # (p,), slope of the optimal value
    active: np.ndarray             # indices of the active inequalities
    multipliers: np.ndarray        # of the active inequalities, then of the equalities
    dmultipliers: np.ndarray
    residual: float                # of the KKT equations at x: how exact the starting point is


def solution_derivative(fun, x, theta, tol=1e-6) -> SolutionDerivative:
    """`fun(x, theta)` returns f, [g...], [h...] built from ordinary arithmetic. x must solve
    min f s.t. g <= 0, h = 0 for this theta; bounds belong into g."""
    x, theta = np.asarray(x, float), np.asarray(theta, float)
    n, p = x.size, theta.size

    def joint(z):
        f, g, h = fun(z[:n], z[n:])
        joint.sizes = len(g), len(h)
        return [f, *g, *h]
    v, J, H = derivatives(joint, np.r_[x, theta])
    ng, nh = joint.sizes
    active = np.flatnonzero(v[1: 1 + ng] >= -tol)
    rows = np.r_[1 + active, 1 + ng + np.arange(nh)].astype(int)
    C, grad = J[rows, :n], J[0, :n]
    if len(rows) and (len(rows) > n or np.linalg.svd(C, compute_uv=False)[-1] <= 1e-10 * max(1.0, np.abs(C).max())):
        raise NoDerivative("the active constraints are linearly dependent")
    y = np.linalg.lstsq(C.T, -grad, rcond=None)[0] if len(rows) else np.zeros(0)
    residual = float(max(np.abs(grad + C.T @ y).max(), np.abs(v[rows]).max(initial=0), v[1: 1 + ng].max(initial=0)))
    if len(active) and y[: len(active)].min() <= tol:
        raise NoDerivative("a constraint is active without force: the solution has a kink here")
    L = H[0] + np.tensordot(y, H[rows], 1)
    K = np.block([[L[:n, :n], C.T], [C, np.zeros((len(rows), len(rows)))]])
    d = np.linalg.solve(K, -np.vstack([L[:n, n:], J[rows, n:]]))
    return SolutionDerivative(d[:n], J[0, n:] + y @ J[rows, n:], active, y, d[n:], residual)
