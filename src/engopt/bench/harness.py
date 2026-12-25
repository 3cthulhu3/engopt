"""Same starts, same budget, same external success test for every solver."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import qmc

from ..record import Budget
from ..verify import verify


def sobol_starts(problem, m, seed=0):
    lo, hi = problem.start_box
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)       # m need not be a power of two
        u = qmc.Sobol(problem.n, seed=seed).random(m)
    return lo + (hi - lo) * u


def sweep(problems, solvers, m=100, budget=Budget(work=2e4), tau=1e-8, seed=0):
    """One row per (problem, solver, start).

    solved: some evaluated point reached f <= f* + tau (f(x0) - f*), the More-Wild test with the
    known minimum. `kind` is the independent verifier's verdict on the final point.
    """
    rows = []
    for key, p in problems.items():
        starts = sobol_starts(p, m, seed)
        for name, make in solvers.items():
            for i, x0 in enumerate(starts):
                r = make().solve(p, x0, budget)
                target = p.reference.f + tau * (float(p.f(x0)) - p.reference.f)
                v = verify(p, r.x)
                w = r.work_to(target)
                rows.append(dict(problem=key, solver=name, tier=r.tier, start=i, n=p.n, solved=bool(np.isfinite(w)),
                                 work_to_solve=w, iterations=r.iterations, nf=r.nf, ng=r.ng, nh=r.nh, work=r.work,
                                 stop=r.stop.name, f=r.f, gap=v.gap_to_reference, distance=v.distance_to_reference,
                                 gradient_norm=v.gradient_norm, kind=v.kind, claim=v.global_claim, x=r.x.tolist()))
    return rows
