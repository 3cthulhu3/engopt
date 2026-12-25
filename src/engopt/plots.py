"""Two standard pictures of solver runs. Needs matplotlib, which the rest of the package does not."""

from __future__ import annotations

import numpy as np


def convergence(records, reference=None, ax=None):
    """Objective gap (or gradient norm, if no reference value is given) against evaluations, one line per run."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(5, 3.2), layout="constrained")[1]
    for r in records:
        if reference is None:
            y = np.array(r.path_g, float)
            x = np.linspace(0, r.work, len(y)) if len(y) else y
            ax.set_ylabel("Size of the gradient")
        else:
            x, y = (np.array(v, float) for v in zip(*r.trace)) if r.trace else (np.zeros(0),) * 2
            y = y - reference
            ax.set_ylabel("Objective above the reference")
        keep = y > 0                                         # a gap of zero has no place on a logarithmic axis
        ax.step(x[keep], y[keep], where="post", label=f"{r.solver}: {r.stop.name.lower().replace('_', ' ')}")
    ax.set(yscale="log", xlabel="Evaluations")
    ax.legend(frameon=False, fontsize=8)
    return ax


def profile(cost, names, ax=None, limit=100):
    """Performance profile (Dolan and More) of `cost` (runs, solvers), inf where a solver failed."""
    import matplotlib.pyplot as plt

    from .bench import performance_profile
    ax = ax or plt.subplots(figsize=(5, 3.2), layout="constrained")[1]
    grid = np.geomspace(1, limit, 200)
    for name, y in zip(names, performance_profile(cost, grid).T):
        ax.plot(grid, y * 100, label=name)
    ax.set(xscale="log", xlabel="Factor over the cheapest solver on the same run", ylabel="Runs solved (%)", ylim=(0, 102))
    ax.legend(frameon=False, fontsize=8)
    return ax
