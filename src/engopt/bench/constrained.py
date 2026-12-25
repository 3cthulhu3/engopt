"""Shared-start comparison for constrained problems. Success is judged on the returned point."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..record import Budget
from ..verify_kkt import verify_kkt
from .harness import sobol_starts


def perturbed_starts(problem, m, seed):
    """x0 plus quasi-random shifts of up to max(1, |x0_i|). Bounds may be violated at the start."""
    unit = dataclasses.replace(problem, start_box=(-1.0, 1.0))
    return problem.x0 + np.maximum(1.0, np.abs(problem.x0)) * sobol_starts(unit, m, seed)


def solved(record, reference, tol=1e-6):
    """Feasible to tol and within tol of the known optimal value, relative to max(1, |f*|)."""
    return bool(record.violation <= tol and abs(record.f - reference.f) <= tol * max(1.0, abs(reference.f)))


def run_pair(problem, make, m=100, seed=0, budget=Budget(work=1e4, max_iter=1000)):
    rows = []
    for i, x0 in enumerate(perturbed_starts(problem, m, seed)):
        r = make().solve(problem, x0, budget)
        v = verify_kkt(problem, r.x) if np.all(np.isfinite(r.x)) else None
        rows.append(dict(start=i, solved=problem.reference is not None and solved(r, problem.reference), stop=r.stop.name,
                         f=r.f, violation=r.violation, iterations=r.iterations, work=r.work,
                         kind=v.kind if v else "not finite", claim=v.global_claim if v else "none"))
    return rows
