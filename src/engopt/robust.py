"""Insulation design when conductivities, temperatures and the heat price are not known exactly.

The foam is hottest when the wool conducts well, the foam conducts badly, and pipe and air are hot. This holds
for every design (theory module T10), so safety in a whole box of data is safety in one corner of it.
More wool always cools the foam. For a given foam thickness the least safe wool thickness is therefore a
root in one variable, and one variable is left for the cost.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .models.insulation import Insulation


@dataclass(frozen=True)
class DataBox:
    """Half-widths of the uncertain data around the nominal values. ASSUMED, not measured."""
    wool: float = 0.10             # relative
    foam: float = 0.10             # relative
    hot: float = 5.0               # K
    air: float = 10.0              # K

    def case(self, c: Insulation, z) -> Insulation:
        """Data for z in [-1, 1]^4 (wool, foam, pipe, air). z may be (4,) or (n, 4)."""
        z = np.moveaxis(np.asarray(z, float), -1, 0)
        return replace(c, wool=tuple(k * (1 + self.wool * z[0]) for k in c.wool), foam=tuple(k * (1 + self.foam * z[1]) for k in c.foam),
                       hot=c.hot + self.hot * z[2], air=c.air + self.air * z[3])


WORST = np.array([1.0, -1.0, 1.0, 1.0])


def interface(c: Insulation, t1, t2):
    return c.state(t1, t2)[0]


def least_wool(c: Insulation, t2, measure, t_max=1.0):
    """Smallest wool thickness with measure(t1, t2) <= limit, where measure falls with t1."""
    gap = lambda t1: measure(t1, t2) - c.limit
    if gap(t_max) > 0:
        return np.inf
    if gap(0.0) <= 0:
        return 0.0
    t = brentq(gap, 0.0, t_max, xtol=1e-10, rtol=1e-12)
    while gap(t) > 0:                                        # end on the safe side of the root
        t += 1e-10
    return t


def cheapest_safe(c: Insulation, measure, t2_max=0.25, grid=26):
    """Least cost at the nominal data of `c` among designs with measure(t1, t2) <= limit. Returns (t1, t2, cost).
    A grid over the foam thickness, then a bounded search around its best point."""
    def best(t2, thorough=False):
        low = least_wool(c, t2, measure)
        if not np.isfinite(low):
            return np.inf, np.inf
        edge = float(c.cost(low, t2))
        if not thorough and edge <= float(c.cost(low + 1e-4, t2)):    # more wool than needed only adds cost
            return edge, low
        r = minimize_scalar(lambda t1: float(c.cost(t1, t2)), bounds=(low, low + 0.3), method="bounded", options=dict(xatol=1e-7))
        return (edge, low) if edge <= r.fun else (float(r.fun), float(r.x))
    T = np.linspace(0, t2_max, grid)
    i = int(np.argmin([best(t)[0] for t in T]))
    r = minimize_scalar(lambda t: best(t)[0], bounds=(T[max(i - 1, 0)], T[min(i + 1, grid - 1)]), method="bounded", options=dict(xatol=1e-7))
    t2 = float(r.x) if r.fun <= best(T[i])[0] else float(T[i])
    cost, t1 = best(t2, thorough=True)
    return t1, t2, cost


def hottest(c: Insulation, box: DataBox, t1, t2, z):
    """Interface temperatures of one design for many data cases z (n, 4)."""
    return interface(box.case(c, z), t1, t2)


def price_regret(c: Insulation, designs, prices, best):
    """Regret of designs (n, 2) at the heat prices, given the least cost at each price: (n, len(prices))."""
    t1, t2 = np.asarray(designs, float).T
    q, m = c.state(t1, t2)[2], c.material(t1, t2)
    unit = c.watt / c.heat_price
    return m[:, None] + unit * np.asarray(prices) * q[:, None] - np.asarray(best)
