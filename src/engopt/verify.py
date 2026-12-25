"""Independent verification. This module never imports a solver and never calls the coded
derivatives: it differentiates f itself, so an error in `problem.grad` cannot hide here."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .derivatives import DEFAULT_STEP, difference_gradient
from .problem import Problem, ProblemClass


@dataclass(frozen=True)
class VerificationReport:
    f: float
    gradient_norm: float           # infinity norm, own differentiation
    lowest_curvature: float        # smallest Hessian eigenvalue, own differentiation
    highest_curvature: float
    stationary: bool
    kind: str                      # local minimum | degenerate | saddle | local maximum | not stationary
    distance_to_reference: float | None
    gap_to_reference: float | None
    global_claim: str              # proven by convexity | matches known minimum | none
    method: str

    def to_dict(self):
        return asdict(self)


def _gradient(f, x):
    """Complex step when f accepts complex input and central differences do not contradict it.

    Differences are taken with three step sizes. The change from one size to the next estimates
    their own error, and the complex step must agree within that error. Far from the origin a
    single relative step can be so long that the differences are the wrong ones.
    """
    central = [difference_gradient(f, x, "central", DEFAULT_STEP["central"] * s) for s in (1.0, 1e-2, 1e-4)]
    try:
        with np.errstate(all="ignore"):
            c = difference_gradient(f, x, "complex")
        tol = 1e-4 * np.maximum(np.abs(c), max(1, abs(f(x))))
        if np.all(np.isfinite(c)) and any(
                np.all(np.abs(c - b) <= tol + np.abs(a - b)) for a, b in zip(central, central[1:])):
            return c, "complex step"
    except (TypeError, ValueError):
        pass
    return central[0], "central differences"


def verify(problem: Problem, x, gtol=1e-5, ftol=1e-8) -> VerificationReport:
    x = np.asarray(x, float)
    with np.errstate(all="ignore"):
        f = float(problem.f(x))
        if not np.isfinite(f):
            nan = float("nan")
            return VerificationReport(f, nan, nan, nan, False, "not stationary", None, None, "none", "none")
        g, method = _gradient(problem.f, x)
        h = DEFAULT_STEP["central"] * np.maximum(1, np.abs(x))
        H = np.empty((x.size, x.size))
        for i in range(x.size):
            e = np.zeros(x.size)
            e[i] = h[i]
            H[i] = (_gradient(problem.f, x + e)[0] - _gradient(problem.f, x - e)[0]) / (2 * h[i])
    w = np.linalg.eigvalsh((H + H.T) / 2) if np.all(np.isfinite(H)) else np.full(x.size, np.nan)
    gn = float(np.linalg.norm(g, np.inf))
    stationary = gn <= gtol
    tol = 1e-6 * max(1.0, np.abs(w).max())
    if not stationary:
        kind = "not stationary"
    elif w[0] > tol:
        kind = "local minimum"                     # second-order sufficient condition
    elif w[0] >= -tol:
        kind = "degenerate"                        # second-order test is silent
    elif w[-1] < -tol:
        kind = "local maximum"
    else:
        kind = "saddle"
    dist = gap = None
    claim = "none"
    if problem.reference is not None:
        ref = problem.reference
        gap = f - ref.f
        dist = float(min(np.linalg.norm(x - np.array(m), np.inf) for m in ref.minimizers))
        if stationary and gap <= ftol * max(1.0, abs(ref.f)):
            claim = "matches known minimum"
    if stationary and problem.problem_class in (ProblemClass.CONVEX_QP, ProblemClass.CONVEX_NLP):
        claim = "proven by convexity"
    return VerificationReport(f, gn, float(w[0]), float(w[-1]), bool(stationary), kind, dist, gap, claim, method)
