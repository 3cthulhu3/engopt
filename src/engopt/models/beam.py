"""Lightest rectangular cantilever with a tip load and its own weight. SI units.

In u = log b, v = log h every quantity below is a sum of terms c exp(alpha u + beta v) with c > 0.
Such sums are convex, so a KKT point is a global minimum. This also holds with the buckling
constraint, because (1 - 0.63 b/h)^(-1/2) is a power series in b/h with positive coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..problem import Problem, ProblemClass, from_functions

G0 = 9.80665
# critical load times L^2 / sqrt(E Iy G J), load on the centroid axis: at the tip, and spread evenly
TIP, SPREAD = 4.0126, 12.85


@dataclass(frozen=True)
class Cantilever:
    load: float = 2000.0           # N at the tip
    length: float = 1.5            # m
    E: float = 210e9               # Pa
    nu: float = 0.3
    density: float = 7850.0        # kg/m^3
    stress: float = 160e6          # Pa, allowed
    deflection: float = 6e-3       # m, allowed at the tip
    gravity: float = G0            # 0 switches self-weight off
    max_ratio: float | None = 3.0  # h <= max_ratio b, the usual stand-in for lateral buckling
    buckling_safety: float | None = None   # instead: safety factor on lateral-torsional buckling

    def mass(self, b, h): return self.density * b * h * self.length

    def tip_deflection(self, b, h):
        P, L, w = self.load, self.length, self.density * self.gravity
        return 4 * P * L**3 / (self.E * b * h**3) + 1.5 * w * L**4 / (self.E * h**2)

    def root_stress(self, b, h):
        P, L, w = self.load, self.length, self.density * self.gravity
        return 6 * P * L / (b * h**2) + 3 * w * L**2 / h

    def buckling_use(self, b, h):
        """P/Pcr + W/Wcr. Dunkerley's rule: buckling cannot occur below 1, so this is cautious."""
        L, S = self.length, self.E / (2 * (1 + self.nu)) ** 0.5
        root = S * h * b**3 / 6 * (1 - 0.63 * b / h) ** 0.5            # sqrt(E Iy G J)
        W = self.density * self.gravity * b * h * L
        return (self.load / TIP + W / SPREAD) * L**2 / root


def beam_problem(beam: Cantilever = Cantilever(), start=(0.05, 0.1)) -> Problem:
    """Variables: log b, log h (b and h in metres). Constraints are divided by their limits."""
    c = beam

    def sizes(x): return np.exp(x[0]), np.exp(x[1])

    def g(x):
        b, h = sizes(x)
        out = [c.root_stress(b, h) / c.stress - 1, c.tip_deflection(b, h) / c.deflection - 1]
        if c.max_ratio is not None:
            out.append(h / b / c.max_ratio - 1)
        if c.buckling_safety is not None:
            out.append(c.buckling_safety * c.buckling_use(b, h) - 1)
        return out
    labels = ["stress", "deflection"] + ["h/b"] * (c.max_ratio is not None) + ["buckling"] * (c.buckling_safety is not None)
    return from_functions("cantilever", lambda x: c.mass(*sizes(x)), np.log(start), ProblemClass.CONVEX_NLP, g,
                          meta=dict(beam=c, labels=labels))
