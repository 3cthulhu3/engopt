"""Cheapest two-layer insulation of a hot pipe: mineral wool inside, polyurethane foam outside.

Steady radial conduction, per metre of pipe. With Theta(T) = integral of k dT the heat flow q obeys
    q ln(r1/r0) / (2 pi) = Theta_wool(Tp) - Theta_wool(Ti)          wool
    q ln(r2/r1) / (2 pi) = Theta_foam(Ti) - Theta_foam(Ts)          foam
    q = 2 pi r2 h(Ts, r2) (Ts - Ta)                                 surface
Temperatures in Celsius unless a name ends in K. Prices are PLACEHOLDERS, not quotes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial import polynomial as P

from ..problem import Problem, ProblemClass, from_functions

# ROCKWOOL ProRox PS 960, PDS 017/EN_UK, issued 2023-12-01, EN ISO 8497, by mean temperature
WOOL_T = np.array([50, 100, 150, 200, 250, 300, 350.0])
WOOL_K = np.array([0.040, 0.046, 0.054, 0.064, 0.077, 0.092, 0.112])
# Kingspan LOGSTOR, Pre-insulated pipes for industrial applications, 11/2024: 0.022 at -20 C, 0.027 at 50 C
FOAM = (0.022 + 0.005 * 20 / 70, 0.005 / 70)
FOAM_LIMIT = 120.0                 # C, continuous, same brochure
WOOL = tuple(P.polyfit(WOOL_T, WOOL_K, 3))        # W/mK, polynomial in C, lowest order first
SIGMA, G0 = 5.670374419e-8, 9.80665


def integral(coeff, T):
    """Theta(T) up to a constant. Works for floats, arrays, jets and CasADi symbols."""
    s = 0.0
    for i in reversed(range(len(coeff))):
        s = (s + coeff[i] / (i + 1)) * T
    return s


@dataclass(frozen=True)
class Insulation:
    radius: float = 0.11430 / 2    # m
    hot: float = 250.0
    air: float = 20.0
    wool: tuple = WOOL             # conductivity polynomials
    foam: tuple = FOAM
    limit: float = FOAM_LIMIT
    h: float | None = None         # fixed surface coefficient; None: natural convection and radiation
    emissivity: float = 0.9        # painted or plastic jacket (assumed)
    wool_price: float = 250.0      # EUR/m3, placeholder
    foam_price: float = 400.0      # EUR/m3, placeholder
    jacket_price: float = 25.0     # EUR/m2, placeholder
    heat_price: float = 0.08       # EUR/kWh, placeholder
    hours: float = 8000.0
    years: int = 10
    rate: float = 0.05

    @property
    def watt(self):
        """Present value of losing one watt, EUR."""
        return self.heat_price * self.hours / 1000 * sum((1 + self.rate) ** -k for k in range(1, self.years + 1))

    def material(self, t1, t2):
        r0, r1 = self.radius, self.radius + t1
        r2 = r1 + t2
        return np.pi * (self.wool_price * t1 * (r0 + r1) + self.foam_price * t2 * (r1 + r2)) + 2 * np.pi * r2 * self.jacket_price

    def surface(self, Ts, r2):
        """Heat given off per metre at surface temperature Ts."""
        if self.h is not None:
            return 2 * np.pi * r2 * self.h * (Ts - self.air)
        TsK, TaK = Ts + 273.15, self.air + 273.15
        film = (TsK + TaK) / 2
        k, nu, pr = 0.0263 * (film / 300) ** 0.854, 15.89e-6 * (film / 300) ** 1.784, 0.707     # dry air, fitted at 300 and 350 K
        ra = G0 / film * (Ts - self.air) * (2 * r2) ** 3 * pr / nu**2
        c = 0.387 / (1 + (0.559 / pr) ** (9 / 16)) ** (8 / 27)
        nusselt = (0.60 + c * ra ** (1 / 6)) ** 2                                   # Churchill and Chu 1975
        return np.pi * k * nusselt * (Ts - self.air) + 2 * np.pi * r2 * self.emissivity * SIGMA * (TsK**4 - TaK**4)

    def balances(self, t1, t2, Ti, Ts, q):
        """Three residuals in W/m, zero in the steady state."""
        r1 = self.radius + t1
        two = 2 * np.pi
        return [q * np.log(r1 / self.radius) - two * (integral(self.wool, self.hot) - integral(self.wool, Ti)),
                q * np.log((r1 + t2) / r1) - two * (integral(self.foam, Ti) - integral(self.foam, Ts)),
                q - self.surface(Ts, r1 + t2)]

    def state(self, t1, t2):
        """(Ti, Ts, q) for given thicknesses. Arrays are fine."""
        t1, t2 = np.broadcast_arrays(np.asarray(t1, float), np.asarray(t2, float))
        r1 = self.radius + t1
        return self.network(np.log(r1 / self.radius), np.log((r1 + t2) / r1), r1 + t2)

    def network(self, x, y, r2):
        """State from the three resistances separately: x = ln(r1/r0), y = ln(r2/r1), and the outer radius
        that the surface law sees. q falls when x or y rises or r2 shrinks, whatever the others are."""
        x, y, r2, air, hot = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, y, r2, self.air, self.hot)))
        lo, hi = air.copy(), hot.copy()
        two, top = 2 * np.pi, integral(self.wool, self.hot)
        scale = 1 / top

        def gap(Ts):
            """Heat arriving at the pipe side that would be needed, minus what the wool offers."""
            q = self.surface(Ts, r2)
            Ti = invert(self.foam, integral(self.foam, Ts) + q * y / two, self.hot + 1.0)
            return integral(self.wool, Ti) + q * x / two - top, Ti, q
        for _ in range(60):
            mid = (lo + hi) / 2
            above = gap(mid)[0] * scale > 0
            hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
        Ts = (lo + hi) / 2
        _, Ti, q = gap(Ts)
        return Ti, Ts, q

    def cost(self, t1, t2):
        return self.material(t1, t2) + self.watt * self.state(t1, t2)[2]


def invert(coeff, value, cap):
    """T with integral(coeff, T) = value, for k(T) of degree at most one. Capped, since only signs matter there."""
    a, b = (*coeff, 0.0)[:2]
    if len(coeff) > 2:
        raise ValueError("the foam law must be constant or linear")
    T = value / a if np.all(b == 0) else (np.sqrt(np.maximum(a * a + 2 * b * value, 0)) - a) / b
    return np.minimum(T, cap)


def baseline(c: Insulation = Insulation(), h=10.0) -> Insulation:
    """Both conductivities as printed for 50 C, 0.040 and 0.027, and a fixed surface coefficient."""
    return replace(c, wool=(0.040,), foam=(0.027,), h=h)


L0, T0, Q0, C0 = 0.1, 100.0, 100.0, 100.0        # units of the scaled problem: m, K, W/m, EUR


def insulation_problem(c: Insulation = Insulation(), start=(0.1, 0.05), t_min=0.0, foam=True) -> Problem:
    """Variables (t1, t2, Ti, Ts, q) in units of 0.1 m, 100 C, 100 W/m; objective in 100 EUR per metre.

    foam=False leaves the foam out: variables (t1, Ts, q) and no temperature limit.
    """
    pick = (lambda x: (x[0] * L0, x[1] * L0, x[2] * T0, x[3] * T0, x[4] * Q0)) if foam else (lambda x: (x[0] * L0, 0.0, x[1] * T0, x[1] * T0, x[2] * Q0))

    def f(x):
        t1, t2, _, _, q = pick(x)
        return (c.material(t1, t2) + c.watt * q) / C0

    def h(x):
        r = c.balances(*pick(x))
        return [v / Q0 for v in (r if foam else (r[0], r[2]))]
    t1, t2 = start if foam else (start[0], 0.0)
    Ti, Ts, q = (float(v) for v in c.state(t1, t2))
    # a hair above the air temperature, where the convection law has an infinite slope
    cold = (c.air + 0.1) / T0
    if foam:
        x0 = [t1 / L0, t2 / L0, Ti / T0, Ts / T0, q / Q0]
        low, up = [t_min / L0, t_min / L0, cold, cold, 0], [np.inf, np.inf, c.limit / T0, c.hot / T0, np.inf]
        labels = ["wool", "foam", "interface", "surface", "heat"]
    else:
        x0, low, up, labels = [t1 / L0, Ts / T0, q / Q0], [t_min / L0, cold, 0], [np.inf, c.hot / T0, np.inf], ["wool", "surface", "heat"]
    return from_functions("pipe insulation" + ("" if foam else ", wool only"), f, x0, ProblemClass.NLP, h=h, lower=np.array(low, float), upper=np.array(up, float),
                          meta=dict(model=c, labels=labels))


@dataclass
class BoxBound:
    lower: float
    upper: float
    boxes: int
    status: str


def insulation_lower_bound(c: Insulation, upper, gap=1e-3, t_max=1.5, max_boxes=2_000_000) -> BoxBound:
    """Branch and bound over (t1, t2). On a box, cost >= material(lower corner) + price * smallest heat
    flow, and the smallest heat flow follows from the largest value of each resistance on its own.
    A box is dropped if even its coolest interface is above the limit, or its bound exceeds `upper`."""
    if min(c.material(t_max, 0.0), c.material(0.0, t_max)) < upper:
        raise ValueError("t_max too small to exclude thicker designs")
    goal, r0 = (1 - gap) * upper, c.radius
    boxes, count, lowest = np.array([[0.0, t_max, 0.0, t_max]]), 0, np.inf
    while len(boxes):
        a, b, u, v = boxes.T
        count += len(boxes)
        q = c.network(np.log1p(b / r0), np.log1p(v / (r0 + a)), r0 + a + u)[2]
        low = c.material(a, u) + c.watt * q
        cool = c.network(np.log1p(b / r0), np.log1p(u / (r0 + b)), r0 + b + v)[0]
        keep = (low < goal) & (cool <= c.limit + 1e-6)
        done = (cool <= c.limit + 1e-6) & ~keep
        lowest = min(lowest, low[done].min(initial=np.inf))
        boxes = boxes[keep]
        if count > max_boxes:
            return BoxBound(float(min(lowest, low[keep].min(initial=np.inf))), upper, count, "budget spent")
        a, b, u, v = boxes.T
        wide = (b - a) >= (v - u)
        m, n = (a + b) / 2, (u + v) / 2
        first = np.stack([a, np.where(wide, m, b), u, np.where(wide, v, n)], 1)
        second = np.stack([np.where(wide, m, a), b, np.where(wide, u, n), v], 1)
        boxes = np.vstack([first, second])
    return BoxBound(float(min(lowest, upper)), upper, count, "gap reached")


def thin_tube_problem(radius=0.003, hot=90.0, air=20.0, k=0.040, h=5.0, price=250.0, watt=4.94) -> Problem:
    """One layer on a tube thinner than the critical radius k/h, no jacket. Variable: thickness in 0.01 m.
    Insulation first raises the heat loss, so zero thickness is a local minimum."""
    def f(x):
        t = x[0] * 0.01
        r = radius + t
        loss = 2 * np.pi * (hot - air) / (np.log(r / radius) / k + 1 / (h * r))
        return (np.pi * price * t * (radius + r) + watt * loss) / 10
    return from_functions("thin tube", f, [0.0], ProblemClass.NLP, lower=np.zeros(1), upper=np.array([50.0]), meta=dict(radius=radius, critical=k / h))
