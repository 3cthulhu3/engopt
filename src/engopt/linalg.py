"""Cholesky factorization, its modified form, and conditioning (theory module T1)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


class NotPositiveDefinite(ValueError):
    pass


def cholesky(A):
    """Lower L with L L^T = A, column by column. Works in the precision of A.

    Raises NotPositiveDefinite when a pivot is not positive: this is the cheapest reliable
    test of positive definiteness.
    """
    L = np.tril(np.array(A))
    n = L.shape[0]
    for j in range(n):
        if j:
            L[j:, j] -= L[j:, :j] @ L[j, :j]
        if not L[j, j] > 0:
            raise NotPositiveDefinite(f"pivot {j} is {L[j, j]:.3e}")
        L[j:, j] /= np.sqrt(L[j, j])
    return L


def cho_solve(L, b):
    return solve_triangular(L, solve_triangular(L, b, lower=True), lower=True, trans="T")


def modified_cholesky(A, beta=1e-3):
    """Factor A + tau I with the smallest tau on the ladder 0, beta |A|, 2 beta |A|, ...

    Returns (L, tau). tau = 0 whenever A is already positive definite, so a Newton step near a
    strict minimum is never altered.
    """
    A = np.asarray(A, float)
    if not np.all(np.isfinite(A)):
        raise NotPositiveDefinite("matrix has non-finite entries")
    norm = max(np.linalg.norm(A, "fro"), np.finfo(float).tiny)
    dmin = float(np.min(np.diag(A)))
    tau = 0.0 if dmin > 0 else -dmin + beta * norm
    while True:
        try:
            return cholesky(A + tau * np.eye(A.shape[0])), tau
        except NotPositiveDefinite:
            tau = max(2 * tau, beta * norm)


def spd_with_condition(n, kappa, rng, dtype=float):
    """Random symmetric positive definite matrix, log-spaced eigenvalues from 1/kappa to 1."""
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    Q = Q * np.sign(np.diag(R))
    ev = np.logspace(-np.log10(kappa), 0, n)
    A = (Q * ev) @ Q.T
    return ((A + A.T) / 2).astype(dtype), Q, ev
