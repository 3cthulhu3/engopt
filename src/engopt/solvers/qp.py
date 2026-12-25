"""Convex quadratic programs:  min x'Gx/2 + c'x   s.t.  C x <= d,  E x = e.

Two methods with opposite characters. The dual active-set method walks along faces, ends exactly
and proves infeasibility. The interior-point method follows the central path and needs a nearly
constant number of iterations.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
from scipy.linalg import solve_triangular

from ..constraints import violation
from ..linalg import NotPositiveDefinite, cho_solve, cholesky
from ..problem import Problem, ProblemClass, Reference
from ..record import RunRecord, Stop
from .base import ProblemMismatch, Solver


@dataclass
class QPResult:
    status: str                 # optimal | infeasible | iteration limit | inaccurate
    x: np.ndarray
    lam: np.ndarray             # for C x <= d
    nu: np.ndarray              # for E x = e
    iterations: int
    certificate: tuple | None = None    # Farkas multipliers (lam >= 0, nu) when infeasible


def dual_active_set(G, c, C, d, E, e, tol=1e-11, max_iter=None) -> QPResult:
    """Goldfarb and Idnani's method. G must be positive definite.

    Start at the unconstrained minimizer, which is optimal for the empty set of constraints. Add
    violated constraints one at a time, keeping the multipliers nonnegative and dropping those that
    would turn negative. If a violated constraint cannot be added, its normal is a combination of
    active normals that proves infeasibility. For clarity each step solves small dense systems
    afresh instead of updating a factorization.
    """
    n, me, mi = c.size, e.size, d.size
    L = cholesky(G)                      # raises NotPositiveDefinite otherwise
    N = np.vstack([-E, -C])              # rows n_i with n_i'x >= b_i
    b = -np.concatenate([e, d])
    size = np.maximum(1.0, np.linalg.norm(N, axis=1))
    x = -cho_solve(L, c)
    active, u, sign = [], np.zeros(0), np.ones(me)
    max_iter = max_iter or 50 * (n + mi + me + 1)
    it = 0

    def finish(status, cert=None):
        lam, nu = np.zeros(mi), np.zeros(me)
        for j, v in zip(active, u):
            if j < me:
                nu[j] = sign[j] * v
            else:
                lam[j - me] = v
        return QPResult(status, x, lam, nu, it, cert)

    while True:
        s = (N @ x - b) / size
        scale = max(1.0, np.linalg.norm(x))
        waiting = [j for j in range(me) if j not in active]
        if waiting:
            p = waiting[0]
            sign[p] = -1.0 if s[p] > 0 else 1.0        # orient the equality so that it is violated
        else:
            drift = max(np.abs(s[:me]).max(initial=0.0), np.abs(s[[j for j in active if j >= me]]).max(initial=0.0))
            s[active] = 0.0
            s[:me] = 0.0
            p = int(np.argmin(s)) if s.size else 0
            if s.size == 0 or s[p] >= -tol * scale:
                return finish("optimal" if drift <= 1e-7 * scale else "inaccurate")
        sg = sign[p] if p < me else 1.0
        np_, bp = sg * N[p], sg * b[p]
        u_p = 0.0
        while True:
            it += 1
            if it > max_iter:
                return finish("iteration limit")
            A = np.array([(sign[j] if j < me else 1.0) * N[j] for j in active]).reshape(-1, n)
            # project in the coordinates L^-1, which avoids squaring the conditioning of A
            v = solve_triangular(L, np_, lower=True)
            if active:
                M = solve_triangular(L, A.T, lower=True)
                r = np.linalg.lstsq(M, v, rcond=None)[0]
                w = v - M @ r
            else:
                r, w = np.zeros(0), v
            curvature = w @ w
            dependent = np.sqrt(curvature) <= 1e-10 * np.linalg.norm(v)
            z = solve_triangular(L, w, lower=True, trans="T")
            t1, drop = np.inf, None
            for k, j in enumerate(active):
                if j >= me and r[k] > 1e-13 and u[k] / r[k] < t1:
                    t1, drop = u[k] / r[k], k
            t2 = np.inf if dependent else max(0.0, (bp - np_ @ x) / curvature)
            if dependent and p < me and abs(bp - np_ @ x) <= 1e-9 * size[p] * scale:
                active.append(p)                      # redundant but consistent equality
                u = np.append(u, 0.0)
                break
            t = min(t1, t2)
            if not np.isfinite(t):
                # np_ = A'r with r <= 0 on inequalities, while np_'x >= bp is violated: Farkas
                lam, nu = np.zeros(mi), np.zeros(me)
                for j, v in [*zip(active, -r), (p, 1.0)]:
                    if j < me:
                        nu[j] += sign[j] * v
                    else:
                        lam[j - me] += max(v, 0.0)
                return finish("infeasible", (lam, nu))
            u = u - t * r
            u_p += t
            if np.isfinite(t2):
                x = x + t * z
            if t == t2:
                active.append(p)
                u = np.append(u, u_p)
                break
            active.pop(drop)
            u = np.delete(u, drop)


def primal_dual(G, c, C, d, E, e, tol=1e-9, max_iter=100, safeguard=True) -> QPResult:
    """Mehrotra's predictor-corrector method. G may be singular (a linear program has G = 0).

    safeguard=False removes the protection against cycling, for experiments only.
    """
    n, mi, me = c.size, d.size, e.size
    x = np.zeros(n)
    s = np.maximum(1.0, d - C @ x)
    lam, nu = np.ones(mi), np.zeros(me)
    size = 1 + max(np.abs(a).max(initial=0.0) for a in (G, c, d, e))
    gaps, plain = [], 0
    for k in range(max_iter + 1):
        rd = G @ x + c + C.T @ lam + E.T @ nu
        rp, re = C @ x + s - d, E @ x - e
        mu = s @ lam / mi if mi else 0.0
        if max(np.abs(rd).max(), violation(np.abs(rp), re), mu) <= tol * size:
            return QPResult("optimal", x, lam, nu, k)
        big = max(lam.max(initial=0.0), np.abs(nu).max(initial=0.0))
        if big > 1e6 * size:                          # diverging multipliers point to a certificate
            y, w = lam / big, nu / big
            if np.abs(C.T @ y + E.T @ w).max() <= 1e-6 * size and d @ y + e @ w < -1e-7:
                return QPResult("infeasible", x, lam, nu, k, (y, w))
        if k == max_iter or not np.isfinite(big):
            break
        K = np.block([[G + (C.T * (lam / s)) @ C, E.T], [E, np.zeros((me, me))]])
        K[np.arange(n), np.arange(n)] += 1e-13 * size
        if me:
            K[np.arange(n, n + me), np.arange(n, n + me)] -= 1e-13 * size

        def direction(rc):                             # rc: right-hand side of S dlam + Lam ds
            rhs = np.concatenate([-rd - C.T @ ((rc + lam * rp) / s), -re])
            try:
                q = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                q = np.linalg.lstsq(K, rhs, rcond=None)[0]
            dx = q[:n]
            ds = -rp - C @ dx
            return dx, ds, (rc - lam * ds) / s, q[n:]

        def longest(v, dv):
            neg = dv < 0                               # slightly above 1 when the full step is free
            return min(1.0 / 0.995, float(np.min(-v[neg] / dv[neg], initial=1.0)))
        dx, ds, dl, dn = direction(-lam * s)
        if mi:
            a = min(longest(s, ds), longest(lam, dl))
            sigma = ((s + a * ds) @ (lam + a * dl) / mi / mu) ** 3
            # The corrector is a heuristic and can cycle: mu then repeats without shrinking. When five
            # iterations have not halved mu, take plain path-following steps, which provably reduce
            # it. Only once the constraints hold: on infeasible problems the multipliers must diverge.
            gaps.append(mu)
            if safeguard and len(gaps) > 5 and mu > 0.5 * gaps[-6] and violation(np.abs(rp), re) <= 1e-6 * size:
                plain = 5
            if plain:
                plain -= 1
                dx, ds, dl, dn = direction(-lam * s + 0.3 * mu)
            else:
                dx, ds, dl, dn = direction(-lam * s - ds * dl + sigma * mu)
            a = 0.995 * min(longest(s, ds), longest(lam, dl))
        else:
            a = 1.0
        if k == 0 and mi:                              # Mehrotra's start: far from every face
            dx, ds, dl, dn = direction(-lam * s)
            s, lam = np.maximum(1.0, np.abs(s + ds)), np.maximum(1.0, np.abs(lam + dl))
            continue
        x, s, lam, nu = x + a * dx, s + a * ds, lam + a * dl, nu + a * dn
    return QPResult("iteration limit", x, lam, nu, k)


def quadratic_program(G, c, C=None, d=None, E=None, e=None, name="QP", reference: Reference | None = None) -> Problem:
    """A convex QP as a Problem, with its matrices kept in meta["qp"] for the QP solvers."""
    G, c = np.atleast_2d(np.asarray(G, float)), np.asarray(c, float)
    n = c.size
    if np.linalg.eigvalsh((G + G.T) / 2)[0] < -1e-10 * max(1, np.abs(G).max()):
        raise ValueError("G is not positive semidefinite: this is not a convex QP")
    C, d = (np.zeros((0, n)), np.zeros(0)) if C is None else (np.atleast_2d(np.asarray(C, float)), np.asarray(d, float))
    E, e = (np.zeros((0, n)), np.zeros(0)) if E is None else (np.atleast_2d(np.asarray(E, float)), np.asarray(e, float))
    has_c, has_e = d.size > 0, e.size > 0
    return Problem(name, n, lambda x: 0.5 * (x @ G @ x) + c @ x, ProblemClass.CONVEX_QP, np.zeros(n),
                   lambda x: G @ x + c, lambda x: G,
                   g=(lambda x: C @ x - d) if has_c else None, h=(lambda x: E @ x - e) if has_e else None,
                   jac_g=(lambda x: C) if has_c else None, jac_h=(lambda x: E) if has_e else None,
                   hess_g=(lambda x: np.zeros((d.size, n, n))) if has_c else None,
                   hess_h=(lambda x: np.zeros((e.size, n, n))) if has_e else None,
                   reference=reference, meta={"qp": (G, c, C, d, E, e)})


class _QPSolver(Solver):
    accepts: ClassVar[frozenset] = frozenset({ProblemClass.CONVEX_QP})
    handles_constraints: ClassVar[bool] = True

    def solve(self, problem, x0=None, budget=None, callback=None) -> RunRecord:
        """x0 is ignored: neither method needs a starting point."""
        self.refuse_mismatch(problem)
        if "qp" not in problem.meta:
            raise ProblemMismatch(f"{self.name} needs the matrices; build the problem with quadratic_program")
        t = time.perf_counter()
        try:
            r = self._method(*problem.meta["qp"])
        except NotPositiveDefinite:
            raise ProblemMismatch(f"{self.name} needs a positive definite G; use qp-interior") from None
        dt = time.perf_counter() - t
        G, c, C, d, E, e = problem.meta["qp"]
        res = np.linalg.norm(G @ r.x + c + C.T @ r.lam + E.T @ r.nu, np.inf)
        stop = {"optimal": Stop.KKT, "infeasible": Stop.INFEASIBLE}.get(r.status, Stop.MAX_ITER)
        return RunRecord(self.name, self.tier, problem.name, problem.n, problem.x0, r.x, float(problem.f(r.x)), float(res),
                         stop, r.iterations, 0, 0, 0, 0.0, asdict(self), r.status, r.lam, r.nu,
                         violation(C @ r.x - d, E @ r.x - e), certificate=r.certificate, seconds=dt)


@dataclass
class ActiveSetQP(_QPSolver):
    name: ClassVar[str] = "dual active-set QP"

    def _method(self, *qp):
        return dual_active_set(*qp)


@dataclass
class InteriorPointQP(_QPSolver):
    name: ClassVar[str] = "primal-dual interior-point QP"

    def _method(self, *qp):
        return primal_dual(*qp)
