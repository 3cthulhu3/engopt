"""Independent verification for constrained problems. Imports no solver and uses no coded
derivative and no multiplier from a solver: it differentiates f, g and h itself and computes its
own multipliers. A solver's multipliers can be passed in for comparison only."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog, nnls

from .constraints import Constraints, violation
from .derivatives import DEFAULT_STEP
from .problem import Problem, ProblemClass
from .verify import _gradient


@dataclass(frozen=True)
class KKTReport:
    f: float
    violation: float
    complementarity: float         # sum of l |g| over the active rows; bounds f - f* if convex
    residual: float                # smallest |grad f + J'l + J'v| over all l >= 0 and v on active rows
    active: tuple[str, ...]
    multipliers: tuple[float, ...]       # own, for the active inequality rows
    eq_multipliers: tuple[float, ...]
    licq: bool                     # active gradients linearly independent
    mfcq: bool                     # Mangasarian-Fromovitz
    kind: str
    lowest_curvature: float        # of the Lagrangian on the critical directions (nan if none)
    multiplier_error: float | None       # against the solver's, relative, if those were given
    distance_to_reference: float | None
    gap_to_reference: float | None
    global_claim: str

    def to_dict(self):
        return asdict(self)


def _rows(F, k, x):
    """Jacobian of a vector function, one independent gradient per component."""
    return np.array([_gradient(lambda z, i=i: F(z)[i], x)[0] for i in range(k)]).reshape(k, x.size)


def _mfcq(A, H):
    """Is there d with H d = 0 and A d < 0, and is H of full rank? Solved as a small LP."""
    n = (A if A.size else H).shape[1]
    if H.shape[0] and np.linalg.matrix_rank(H, tol=1e-8 * max(1, np.abs(H).max())) < H.shape[0]:
        return False
    if not A.shape[0]:
        return True
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    r = linprog(np.append(np.zeros(n), -1.0), A_ub=np.hstack([A, np.ones((A.shape[0], 1))]), b_ub=np.zeros(A.shape[0]),
                A_eq=np.hstack([H, np.zeros((H.shape[0], 1))]) if H.shape[0] else None,
                b_eq=np.zeros(H.shape[0]) if H.shape[0] else None, bounds=[(-1, 1)] * n + [(None, 1)], method="highs")
    return bool(r.status == 0 and -r.fun > 1e-6)


def verify_kkt(problem: Problem, x, ctol=1e-6, gtol=1e-5, active_tol=1e-5, ftol=1e-6, lam=None, nu=None) -> KKTReport:
    """Kinds of point:

    infeasible                          violation above ctol
    infeasible stationary point         the same, and no first-order step reduces the violation
    local minimum                       KKT and curvature positive on all critical directions
    KKT with a complementarity gap      a constraint counted as active is not quite, and its multiplier
                                        is large enough for that to matter in f
    KKT only with huge multipliers      they exceed 1000 |grad f|: typical near a point where no
                                        qualification holds, and x may be far off
    KKT, second order undecided         curvature zero to rounding, or multipliers not unique
    KKT, not a minimum                  a critical direction with negative curvature
    no multipliers, no qualification    KKT fails, but so does its assumption: nothing follows
    not stationary                      KKT fails although a qualification holds: not a minimum
    """
    x = np.asarray(x, float)
    raw_g, raw_h = problem.meta.get("g", problem.g), problem.meta.get("h", problem.h)   # these accept complex x
    if "scaling" in problem.meta:
        raw_g, raw_h = problem.g, problem.h
    rows = Constraints(problem)
    with np.errstate(all="ignore"):
        f = float(problem.f(x))
        c, h = rows.values(x)
        v = violation(c, h)
        n = x.size
        gf = _gradient(problem.f, x)[0]
        Jg = _rows(raw_g, rows.mg, x) if rows.mg else np.zeros((0, n))
        Jh = _rows(raw_h, rows.p_eq, x) if rows.p_eq else np.zeros((0, n))
    Jc = np.vstack([Jg, rows._Jb])
    ref, dist, gap = problem.reference, None, None
    if ref is not None:
        gap = f - ref.f
        dist = float(min(np.linalg.norm(x - np.array(m), np.inf) for m in ref.minimizers))
    act = np.flatnonzero(c >= -active_tol)
    A = Jc[act]

    # own multipliers: least squares with l >= 0, v = v+ - v-
    M = np.hstack([A.T, Jh.T, -Jh.T])
    if M.shape[1]:
        y, _ = nnls(M, -gf, maxiter=100 * M.shape[1])
        l_own, n_own = y[: act.size], y[act.size: act.size + rows.p_eq] - y[act.size + rows.p_eq:]
    else:
        l_own, n_own = np.zeros(0), np.zeros(0)
    residual = float(np.linalg.norm(gf + A.T @ l_own + Jh.T @ n_own, np.inf))
    comp = float(np.sum(l_own * np.abs(c[act])))
    both = np.vstack([A, Jh])
    sizes = np.linalg.norm(both, axis=1, keepdims=True)
    licq = not both.shape[0] or (sizes.min() > 1e-8 and np.linalg.svd(both / sizes, compute_uv=False).min() > 1e-6
                                 and both.shape[0] <= n)
    mfcq = bool(licq) or _mfcq(A, Jh)

    err = None
    if lam is not None and nu is not None and licq and rows.m + rows.p_eq:
        given, own = np.concatenate([lam, nu]), np.concatenate([np.zeros(rows.m), n_own])
        own[act] = l_own
        err = float(np.abs(given - own).max() / max(1.0, np.abs(own).max()))

    low, claim = float("nan"), "none"
    if v > ctol:
        r = np.concatenate([np.maximum(c, 0), h])
        stuck = np.linalg.norm(np.vstack([Jc, Jh]).T @ r, np.inf) <= 1e-4 * np.linalg.norm(r)
        kind = "infeasible stationary point" if stuck else "infeasible"
        if stuck and problem.problem_class is not ProblemClass.NLP and np.linalg.norm(h) == 0:
            claim = "infeasible by convexity"
    elif residual > gtol * max(1.0, np.linalg.norm(gf, np.inf)):
        kind = "not stationary" if mfcq else "no multipliers, no qualification"
    else:
        def lagrangian(z):
            s = problem.f(z)
            if rows.mg:
                gz = raw_g(z)
                s = s + sum(l_own[k] * gz[j] for k, j in enumerate(act) if j < rows.mg)
            if rows.p_eq:
                hz = raw_h(z)
                s = s + sum(n_own[k] * hz[k] for k in range(rows.p_eq))
            return s
        step = DEFAULT_STEP["central"] * np.maximum(1, np.abs(x))
        W = np.empty((n, n))
        with np.errstate(all="ignore"):
            for i in range(n):
                e = np.zeros(n)
                e[i] = step[i]
                W[i] = (_gradient(lagrangian, x + e)[0] - _gradient(lagrangian, x - e)[0]) / (2 * step[i])
        W = (W + W.T) / 2
        strong = l_own > 1e-6 * max(1.0, l_own.max(initial=0.0))
        wide = null_space(np.vstack([Jh, A[strong]])) if Jh.shape[0] + strong.sum() else np.eye(n)
        tight = null_space(both) if both.shape[0] else np.eye(n)
        tol = 1e-6 * max(1.0, np.abs(W).max())
        low = float(np.linalg.eigvalsh(wide.T @ W @ wide)[0]) if wide.shape[1] else float("inf")
        low_tight = float(np.linalg.eigvalsh(tight.T @ W @ tight)[0]) if tight.shape[1] else float("inf")
        largest = max(l_own.max(initial=0.0), np.abs(n_own).max(initial=0.0))
        huge = largest > 1e3 * max(1.0, np.linalg.norm(gf, np.inf))
        if huge:
            kind = "KKT only with huge multipliers"
        elif comp > 1e-4 * max(1.0, abs(f)):
            kind = "KKT with a complementarity gap"
        elif low > tol:
            kind = "local minimum"
        elif low_tight < -tol and licq:
            kind = "KKT, not a minimum"
        else:
            kind = "KKT, second order undecided"
        if problem.problem_class is not ProblemClass.NLP and kind != "KKT with a complementarity gap" and not huge:
            claim = "proven by convexity"
    if claim == "none" and v <= ctol and gap is not None and abs(gap) <= ftol * max(1.0, abs(ref.f)):
        claim = "matches known minimum"
    return KKTReport(f, v, comp, residual, tuple(rows.labels[i] for i in act), tuple(map(float, l_own)), tuple(map(float, n_own)),
                     bool(licq), bool(mfcq), kind, low, err, dist, gap, claim)


def verify_infeasibility(qp, certificate, tol=1e-7) -> bool:
    """Check Farkas' certificate for C x <= d, E x = e.

    If l >= 0 and C'l + E'v = 0 but d'l + e'v < 0, any feasible x would give
    0 = (C'l + E'v)'x <= d'l + e'v < 0. The first equation holds only to rounding, so the proof
    covers all points with |x|_1 below (-d'l - e'v) / |C'l + E'v|; at least 1 / tol is required.
    """
    _, _, C, d, E, e = qp
    lam, nu = certificate
    s = max(np.abs(lam).max(initial=0.0), np.abs(nu).max(initial=0.0))
    if s == 0 or np.any(lam < 0):
        return False
    lam, nu = lam / s, nu / s
    return bool(d @ lam + e @ nu < 0 and np.abs(C.T @ lam + E.T @ nu).max() <= tol * -(d @ lam + e @ nu))
