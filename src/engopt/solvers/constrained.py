"""Methods for nonlinear constraints (theory modules T7 and T8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..constraints import violation
from ..linalg import NotPositiveDefinite, cho_solve, cholesky, modified_cholesky
from ..linesearch import LineSearchFailed, backtracking
from ..problem import Problem, ProblemClass
from ..record import Budget, BudgetSpent, Evaluator, Stop
from .base import ProblemMismatch, Solver, _Stop
from .qp import dual_active_set
from .second_order import BFGS


def measure(ev: Evaluator):
    """v(x) = (|max(0, c)|^2 + |h|^2) / 2 as an unconstrained problem. Its stationary points with
    v > 0 are the points where no first-order step reduces the violation."""
    def f(x):
        c, h = ev.c(x)
        return 0.5 * (np.sum(np.maximum(c, 0) ** 2) + h @ h)

    def grad(x):
        (c, h), (Jc, Jh) = ev.c(x), ev.jac(x)
        return Jc.T @ np.maximum(c, 0) + Jh.T @ h
    return Problem("violation", ev.p.n, f, ProblemClass.NLP, ev.p.x0, grad)


def cannot_reduce_violation(c, h, Jc, Jh, tol=1e-6):
    """Is |J' r| tiny compared with the violation r itself?"""
    r = np.concatenate([np.maximum(c, 0), h])
    return bool(np.linalg.norm(np.vstack([Jc, Jh]).T @ r, np.inf) <= tol * np.linalg.norm(r))


@dataclass
class ConstrainedSolver(Solver):
    ctol: float = 1e-8             # largest accepted violation
    handles_constraints: ClassVar[bool] = True
    handles_equalities: ClassVar[bool] = True

    def refuse_mismatch(self, p):
        super().refuse_mismatch(p)
        if p.h is not None and not self.handles_equalities:
            raise ProblemMismatch(f"{self.name} needs an interior, which equality constraints remove")
        if (p.g is not None and p.jac_g is None) or (p.h is not None and p.jac_h is None):
            raise ProblemMismatch(f"{p.name!r} has no constraint Jacobian; build it with from_functions")
        if self.needs_hessian and ((p.g is not None and p.hess_g is None) or (p.h is not None and p.hess_h is None)):
            raise ProblemMismatch(f"{self.name} needs the Hessians of the constraints")

    def solve(self, problem, x0=None, budget=None, callback=None):
        self._vs, self._mult = [], (None, None)
        self.log = []                                  # method-specific diagnostics, one dict per outer step
        return super().solve(problem, x0, budget, callback)

    def _extra(self, ev):
        lam, nu = self._mult
        return dict(lam=lam, nu=nu, violation=self._vs[-1] if self._vs else float("nan"), nc=ev.nc, nj=ev.nj,
                    path_v=self._vs)

    def _accept_kkt(self, x, f, g, c, h, Jc, Jh, lam, nu, test=True):
        """Record an iterate with its multipliers; stop when all four KKT conditions hold.

        The stationarity test is relative to the multipliers, since rounding in J'lam grows with them.
        """
        r = g + Jc.T @ lam + Jh.T @ nu
        rn, v = float(np.linalg.norm(r, np.inf)), violation(c, h)
        if not (np.isfinite(f) and np.isfinite(rn) and np.isfinite(v)):
            raise _Stop(Stop.NOT_FINITE, "previous iterate kept")
        self._xs.append(x.copy())
        self._fs.append(f)
        self._gs.append(rn)
        self._vs.append(v)
        self._mult = (lam.copy(), nu.copy())
        if self._callback and bool(self._callback(x, f, g)):
            raise _Stop(Stop.CALLBACK)
        size = max(1.0, np.abs(lam).max(initial=0.0) / 100, np.abs(nu).max(initial=0.0) / 100)
        slack = float(np.max(np.abs(lam * c), initial=0.0))
        if test and rn <= self.gtol * size and v <= self.ctol and slack <= max(self.gtol, self.ctol) * size:
            raise _Stop(Stop.KKT)
        if np.linalg.norm(x, np.inf) > 1e12 or f < -1e30:
            raise _Stop(Stop.UNBOUNDED)


@dataclass
class AugmentedLagrangian(ConstrainedSolver):
    """Minimize f + penalty with shifted constraints, then update the shifts (the multipliers).

    update=False keeps the multipliers at zero: the classical quadratic penalty method, which must
    drive r to infinity. Inner problems are solved by own BFGS.
    """
    r0: float = 10.0
    r_max: float = 1e12
    grow: float = 10.0
    update: bool = True
    name: ClassVar[str] = "augmented Lagrangian"

    def _run(self, ev, x, budget):
        rows, r = ev.rows, self.r0
        lam, nu = np.zeros(rows.m), np.zeros(rows.p_eq)
        v_old, tol = np.inf, 1e-2
        for _ in range(200):
            def merit(z):
                c, h = ev.c(z)
                return ev.f(z) + (np.sum(np.maximum(0, lam + r * c) ** 2 - lam**2) / 2 + r * nu @ h + r * r * (h @ h) / 2) / r

            def grad(z):
                (c, h), (Jc, Jh) = ev.c(z), ev.jac(z)
                return ev.grad(z) + Jc.T @ np.maximum(0, lam + r * c) + Jh.T @ (nu + r * h)
            inner = Problem("subproblem", ev.p.n, merit, ProblemClass.NLP, x, grad)
            run = BFGS(gtol=tol).solve(inner, x, Budget(work=np.inf, max_iter=2000))
            if run.stop is Stop.BUDGET:
                raise BudgetSpent
            if run.stop in (Stop.UNBOUNDED, Stop.NOT_FINITE):
                r *= self.grow                         # the penalty is too weak to hold f back
                if r > self.r_max:
                    raise _Stop(run.stop)
                continue
            x = run.x
            f, g, (c, h), (Jc, Jh) = ev.f(x), ev.grad(x), ev.c(x), ev.jac(x)
            new_lam, new_nu = np.maximum(0, lam + r * c), nu + r * h
            v = float(max(np.max(np.maximum(c, -lam / r), initial=0.0), np.abs(h).max(initial=0.0)))
            self.log.append(dict(r=r, x=x.tolist(), violation=violation(c, h), lam=new_lam.tolist(), nu=new_nu.tolist(),
                                 inner=run.iterations))
            self._accept_kkt(x, f, g, c, h, Jc, Jh, new_lam, new_nu)
            if violation(c, h) > 1e-4 and r >= 1e6 and cannot_reduce_violation(c, h, Jc, Jh, 1e-4):
                raise _Stop(Stop.INFEASIBLE)
            if self.update:
                lam, nu = new_lam, new_nu
            if not self.update or v > 0.25 * v_old:
                r *= self.grow
            if r > self.r_max:
                raise _Stop(Stop.SMALL_STEP, "penalty parameter at its limit")
            v_old, tol = v, max(0.1 * tol, 0.5 * self.gtol)


@dataclass
class LogBarrier(ConstrainedSolver):
    """Primal log-barrier method with Newton steps. Inequalities only.

    If the start is not strictly feasible, a first phase minimizes the largest constraint value
    with the same method. When that minimum is positive the problem is reported infeasible; for a
    convex problem the barrier gap turns this into a proof.
    """
    gtol: float = 1e-7             # lam = m / -c loses digits as c -> 0, so 1e-8 is out of reach
    m0: float | None = 1.0         # None: as large as needed to balance the pull of f at the start (see Phase 7)
    shrink: float = 0.2
    name: ClassVar[str] = "log barrier"
    needs_hessian: ClassVar[bool] = True
    handles_equalities: ClassVar[bool] = False

    def _centre(self, x, m, value, rows_at, derivs, tol, stop_early=None):
        """Newton's method on value(x) - m sum log(-c(x)). derivs(x, lam) -> gradient, J, Hessian."""
        def phi(z):
            c = rows_at(z)
            if np.any(~(c < 0)):
                return np.inf
            return value(z) - m * np.sum(np.log(-c))
        fx = phi(x)
        cond, done, last = np.nan, False, np.inf
        for _ in range(500):
            c = rows_at(x)
            lam = m / -c
            g0, J, W = derivs(x, lam)
            g = g0 + J.T @ lam
            H = W + (J.T * (lam**2 / m)) @ J
            cond = np.linalg.cond(H)
            if np.linalg.norm(g, np.inf) <= tol * max(1.0, lam.max() / 100) or (stop_early and stop_early(x)):
                done = True
                break
            L, _ = modified_cholesky(H)
            p = -cho_solve(L, g)
            if -(g @ p) <= 1e-12 * max(1.0, abs(fx)):
                # The decrease is below the noise of phi, so a line search is blind here. Take full
                # Newton steps as long as they stay inside and shrink the gradient.
                gn = np.linalg.norm(g, np.inf)
                if gn < last and np.all(rows_at(x + p) < 0):
                    last, x = gn, x + p
                    fx = phi(x)
                    continue
                done = True
                break
            try:
                a, fx = backtracking(lambda t: phi(x + t * p), fx, g @ p)
            except LineSearchFailed:
                break
            x = x + a * p
        return x, cond, done

    def _interior(self, ev, x):
        c, _ = ev.c(x)
        if np.all(c < 0):
            return x
        n = x.size
        size = max(1.0, float(np.max(c)))
        y, m = np.append(x, np.max(c) + size), size

        def derivs(y, lam):
            W = np.zeros((n + 1, n + 1))
            W[:n, :n] = ev.hess_lagrangian(y[:n], lam, np.zeros(0)) - ev.hess(y[:n])
            J = np.hstack([ev.jac(y[:n])[0], -np.ones((lam.size, 1))])
            W[:n, :n] += 1e-8 * np.eye(n)              # x may be undetermined when only s matters
            return np.append(1e-8 * (y[:n] - x), 1.0), J, W
        margin = 1e-6 * size
        while True:
            y, _, done = self._centre(y, m, lambda y: y[-1] + 0.5e-8 * np.sum((y[:n] - x) ** 2),
                                lambda y: ev.c(y[:n])[0] - y[-1], derivs, 1e-6, lambda y: np.max(ev.c(y[:n])[0]) < -margin)
            worst = float(np.max(ev.c(y[:n])[0]))
            if worst < 0:
                return y[:n]
            if not done:
                raise _Stop(Stop.LINE_SEARCH, "first phase did not reach the central path")
            gap = ev.rows.m * m                        # duality gap at a centred point
            if worst > 2 * gap or gap < 1e-9:
                x = y[:n]
                c, h = ev.c(x)
                self._xs.append(x)
                self._fs.append(ev.f(x))
                self._gs.append(np.nan)
                self._vs.append(violation(c, h))
                raise _Stop(Stop.INFEASIBLE, f"smallest reachable largest constraint value is about {worst:.3g}")
            m *= 0.2

    def _run(self, ev, x, budget):
        if ev.rows.m == 0:
            raise ProblemMismatch("no inequality constraints: use an unconstrained solver")
        x, no = self._interior(ev, x), np.zeros(0)
        m = self.m0
        if m is None:
            push = ev.jac(x)[0].T @ (1 / -ev.c(x)[0])
            m = max(1.0, float(np.linalg.norm(ev.grad(x)) / max(np.linalg.norm(push), 1e-300)))
        while True:
            x, cond, _ = self._centre(x, m, ev.f, lambda z: ev.c(z)[0],
                                   lambda z, lam: (ev.grad(z), ev.jac(z)[0], ev.hess_lagrangian(z, lam, no)),
                                   max(0.1 * min(m, 1e-2), 0.5 * self.gtol))
            f, g, (c, h), (Jc, Jh) = ev.f(x), ev.grad(x), ev.c(x), ev.jac(x)
            self.log.append(dict(m=m, condition=float(cond), x=x.tolist(), lam=(m / -c).tolist()))
            self._accept_kkt(x, f, g, c, h, Jc, Jh, m / -c, no)
            if m < 0.01 * self.gtol:
                raise _Stop(Stop.SMALL_STEP, "barrier parameter at its limit")
            m *= self.shrink


@dataclass
class SQP(ConstrainedSolver):
    """Sequential quadratic programming with an l1 merit function.

    Each step solves a QP with own dual active-set method. hessian="exact" uses the Hessian of the
    Lagrangian, made positive definite where needed; "bfgs" uses Powell's damped update.
    correction=True adds a second-order step when the merit function rejects a full step (Maratos).
    If the linearized constraints contradict each other, a restoration phase minimizes the violation.
    """
    hessian: str = "exact"
    correction: bool = True
    name: ClassVar[str] = "SQP"

    def refuse_mismatch(self, p):
        super().refuse_mismatch(p)
        if self.hessian == "exact" and (p.hess is None or (p.g is not None and p.hess_g is None)
                                        or (p.h is not None and p.hess_h is None)):
            raise ProblemMismatch("exact Hessians are missing; use hessian='bfgs'")

    def _convexify(self, W, Jh, Jc, working, natural):
        """Positive definite B that gives the same step as W whenever the working set is right.

        On J p = -c the term p'J'Jp is constant, so adding q J'J changes only the multipliers, which
        are corrected afterwards. Only if that fails are the eigenvalues themselves changed, which
        does change the step. `natural` = |g| / |x| sets the curvature assumed where W has none, for
        example for a linear objective before the multipliers are known.
        """
        A = np.vstack([Jh, Jc[working]])
        size = max(np.linalg.norm(W), 1e-8)
        q = 0.0
        for q in (0.0, *(10.0**k * size / max(np.linalg.norm(A) ** 2, 1e-30) for k in range(5))):
            B = W + q * A.T @ A
            try:
                L = cholesky(B)
                if np.diag(L).min() ** 2 > 1e-6 * size:
                    return B, q
            except NotPositiveDefinite:
                pass
            if not A.size:
                break
        w, V = np.linalg.eigh((W + W.T) / 2)
        return (V * np.maximum(np.abs(w), 0.1 * max(natural, 1e-3 * size))) @ V.T, 0.0

    def _restore(self, ev, x):
        c, h = ev.c(x)
        v0 = violation(c, h)
        state = {}

        def enough(z, f, g):
            c, h = ev.rows.values(z)
            state["v"] = violation(c, h)
            r = np.linalg.norm(np.concatenate([np.maximum(c, 0), h]))
            state["stuck"] = np.linalg.norm(g, np.inf) <= 1e-7 * r and r > self.ctol
            return state["v"] <= max(0.1 * v0, 0.1 * self.ctol) or state["stuck"]
        run = BFGS(gtol=1e-14).solve(measure(ev), x, Budget(work=np.inf, max_iter=1000), enough)
        if run.stop is Stop.BUDGET:
            raise BudgetSpent
        if state.get("stuck") or state["v"] > 0.9 * v0:
            c, h = ev.c(run.x)
            self._xs.append(run.x)
            self._fs.append(ev.f(run.x))
            self._gs.append(float("nan"))
            self._vs.append(state["v"])
            stuck = state.get("stuck") or cannot_reduce_violation(c, h, *ev.jac(run.x), 1e-5)
            raise _Stop(Stop.INFEASIBLE if stuck else Stop.LINE_SEARCH, "restoration phase")
        self.log.append(dict(restoration=run.iterations))
        return run.x

    def _run(self, ev, x, budget):
        n, rows = x.size, ev.rows
        lam, nu, sigma, B = np.zeros(rows.m), np.zeros(rows.p_eq), 0.0, np.eye(n)
        working = np.zeros(rows.m, bool)
        f, g, (c, h), (Jc, Jh) = ev.f(x), ev.grad(x), ev.c(x), ev.jac(x)
        l1 = lambda c, h: float(np.sum(np.maximum(c, 0)) + np.sum(np.abs(h)))
        restored = 0

        def restart():
            nonlocal x, f, g, c, h, Jc, Jh, lam, nu, sigma, B, restored
            restored += 1
            if restored > 10:
                raise _Stop(Stop.LINE_SEARCH, "too many restorations")
            x = self._restore(ev, x)
            f, g, (c, h), (Jc, Jh) = ev.f(x), ev.grad(x), ev.c(x), ev.jac(x)
            lam, nu, sigma, B = np.zeros(rows.m), np.zeros(rows.p_eq), 0.0, np.eye(n)
        self._accept_kkt(x, f, g, c, h, Jc, Jh, lam, nu, test=False)
        for _ in range(budget.max_iter):
            q = 0.0
            if self.hessian == "exact":
                B, q = self._convexify(ev.hess_lagrangian(x, lam, nu), Jh, Jc, working,
                                       max(np.linalg.norm(g), 1e-8) / max(1.0, np.linalg.norm(x)))
            sub = dual_active_set(B, g, Jc, -c, Jh, -h)
            if sub.status != "optimal" or max(np.abs(sub.lam).max(initial=0), np.abs(sub.nu).max(initial=0)) > 1e10:
                if violation(c, h) <= self.ctol:
                    raise _Stop(Stop.LINE_SEARCH, "subproblem failed at a feasible point")
                restart()
                continue
            p, lam_q, nu_q = sub.x, sub.lam.copy(), sub.nu.copy()
            if q:                                      # undo the shift that q J'J put into the multipliers
                nu_q -= q * h
                kept = working & (sub.lam > 0)
                lam_q[kept] = np.maximum(0, lam_q[kept] - q * c[kept])
            self._accept_kkt_here(x, f, g, c, h, Jc, Jh, lam_q, nu_q)
            viol = l1(c, h)
            need = max(np.abs(lam_q).max(initial=0.0), np.abs(nu_q).max(initial=0.0))
            sigma = max(1.1 * need, 0.5 * (sigma + 1.1 * need))
            slope = g @ p - sigma * viol
            if viol > 0 and slope > -0.1 * sigma * viol:   # curvature hides the decrease: weigh violation more
                sigma = max(sigma, (g @ p) / (0.9 * viol))
                slope = g @ p - sigma * viol
            merit, noise = f + sigma * viol, 1e-14 * max(1.0, abs(f), sigma * viol)

            def trial(z):
                cz, hz = ev.c(z)
                fz = ev.f(z)
                v = fz + sigma * l1(cz, hz)
                return (v if np.isfinite(v) else np.inf), fz, cz, hz
            a, s, soc = 1.0, p, False
            best = trial(x + s)
            good = lambda v, a: v <= merit + 1e-4 * a * min(slope, 0.0) + (10 * noise if abs(slope) < 1e3 * noise else 0.0)
            if not good(best[0], 1.0) and self.correction and np.isfinite(best[0]):
                ct, ht = best[2], best[3]
                fix = dual_active_set(B, g, Jc, -(ct - Jc @ p), Jh, -(ht - Jh @ p))
                if fix.status == "optimal" and np.linalg.norm(fix.x - p) <= np.linalg.norm(p):
                    second = trial(x + fix.x)
                    if good(second[0], 1.0):
                        s, best, soc = fix.x, second, True
            while not good(best[0], a):
                a *= 0.5
                if a < 1e-10:
                    if violation(c, h) > self.ctol:
                        break
                    raise _Stop(Stop.LINE_SEARCH, "merit function cannot be reduced")
                best = trial(x + a * p)
                s = a * p
            if a < 1e-10:
                restart()
                continue
            _, f_new, c_new, h_new = best
            x_new = x + s
            g_new, (Jc_new, Jh_new) = ev.grad(x_new), ev.jac(x_new)
            lam, nu = lam + a * (lam_q - lam), nu + a * (nu_q - nu)
            if self.hessian == "bfgs":
                y = (g_new + Jc_new.T @ lam + Jh_new.T @ nu) - (g + Jc.T @ lam + Jh.T @ nu)
                Bs = B @ s
                sBs = s @ Bs
                if sBs > 1e-30:
                    t = 1.0 if s @ y >= 0.2 * sBs else 0.8 * sBs / (sBs - s @ y)
                    w = t * y + (1 - t) * Bs           # Powell's damping keeps s'w > 0
                    B = B - np.outer(Bs, Bs) / sBs + np.outer(w, w) / (s @ w)
            working = sub.lam > 0
            self.log.append(dict(step=a, corrected=soc, sigma=float(sigma), active=int(working.sum())))
            x, f, g, c, h, Jc, Jh = x_new, f_new, g_new, c_new, h_new, Jc_new, Jh_new
            self._accept_kkt(x, f, g, c, h, Jc, Jh, lam, nu, test=False)

    def _accept_kkt_here(self, x, f, g, c, h, Jc, Jh, lam, nu):
        """Test the current iterate again with the fresh multipliers of the QP."""
        for lst in (self._xs, self._fs, self._gs, self._vs):
            lst.pop()
        cb, self._callback = self._callback, None      # the caller has seen this iterate already
        try:
            self._accept_kkt(x, f, g, c, h, Jc, Jh, lam, nu)
        finally:
            self._callback = cb
