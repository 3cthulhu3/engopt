"""Constrained test problems with known solutions, mostly from Hock and Schittkowski (HS).

Constraints are written as g(x) <= 0, so signs are flipped against the collection. Derivatives
come from automatic differentiation. Reference values are exact where a closed form exists;
otherwise the test suite recomputes them with IPOPT.
"""

from __future__ import annotations

import numpy as np

from ..problem import Problem, ProblemClass, Reference, from_functions

INF = np.inf


def _p(name, f, x0, sol, fs, g=None, h=None, cls=ProblemClass.NLP, source="exact", **kw) -> Problem:
    sols = tuple(tuple(float(v) for v in s) for s in (sol if isinstance(sol[0], (tuple, list)) else (sol,)))
    return from_functions(name, f, x0, cls, g, h, reference=Reference(float(fs), sols, source, len(sols) == 1), **kw)


def hs6(): return _p("HS6", lambda x: (1 - x[0]) ** 2, [-1.2, 1], (1, 1), 0, h=lambda x: [10 * (x[1] - x[0] ** 2)])


def hs7():
    return _p("HS7", lambda x: np.log(1 + x[0] ** 2) - x[1], [2, 2], (0, 3**0.5), -(3**0.5),
              h=lambda x: [(1 + x[0] ** 2) ** 2 + x[1] ** 2 - 4])


def hs10():
    return _p("HS10", lambda x: x[0] - x[1], [-10, 10], (0, 1), -1, cls=ProblemClass.CONVEX_NLP,
              g=lambda x: [3 * x[0] ** 2 - 2 * x[0] * x[1] + x[1] ** 2 - 1])


def hs11():
    return _p("HS11", lambda x: (x[0] - 5) ** 2 + x[1] ** 2 - 25, [4.9, 0.1], (1.2347728250533, 1.5246639294894),
              -8.498464223154, g=lambda x: [x[0] ** 2 - x[1]], cls=ProblemClass.CONVEX_NLP, source="numerical")


def hs12():
    return _p("HS12", lambda x: 0.5 * x[0] ** 2 + x[1] ** 2 - x[0] * x[1] - 7 * x[0] - 7 * x[1], [0, 0], (2, 3), -30,
              g=lambda x: [4 * x[0] ** 2 + x[1] ** 2 - 25], cls=ProblemClass.CONVEX_NLP)


def hs13():
    """No constraint qualification holds at the solution (1, 0): it is a cusp, without multipliers."""
    return _p("HS13", lambda x: (x[0] - 2) ** 2 + x[1] ** 2, [-2, -2], (1, 0), 1,
              g=lambda x: [x[1] - (1 - x[0]) ** 3], lower=np.zeros(2))


def hs22():
    return _p("HS22", lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2, [2, 2], (1, 1), 1,
              g=lambda x: [x[0] + x[1] - 2, x[0] ** 2 - x[1]], cls=ProblemClass.CONVEX_NLP)


def hs28():
    return _p("HS28", lambda x: (x[0] + x[1]) ** 2 + (x[1] + x[2]) ** 2, [-4, 1, 1], (0.5, -0.5, 0.5), 0,
              h=lambda x: [x[0] + 2 * x[1] + 3 * x[2] - 1], cls=ProblemClass.CONVEX_QP)


def hs35():
    return _p("HS35", lambda x: 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 2 * x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2
              + 2 * x[0] * x[1] + 2 * x[0] * x[2], [0.5, 0.5, 0.5], (4 / 3, 7 / 9, 4 / 9), 1 / 9,
              g=lambda x: [x[0] + x[1] + 2 * x[2] - 3], lower=np.zeros(3), cls=ProblemClass.CONVEX_QP)


def hs39():
    return _p("HS39", lambda x: -x[0], [2, 2, 2, 2], (1, 1, 0, 0), -1,
              h=lambda x: [x[1] - x[0] ** 3 - x[2] ** 2, x[0] ** 2 - x[1] - x[3] ** 2])


def hs40():
    a, b, c = 2 ** (-1 / 3), 2 ** (-1 / 2), 2 ** (-11 / 12)
    return _p("HS40", lambda x: -x[0] * x[1] * x[2] * x[3], [0.8] * 4, ((a, b, c, 2 ** (-1 / 4)), (a, b, -c, -(2 ** (-1 / 4)))),
              -0.25, h=lambda x: [x[0] ** 3 + x[1] ** 2 - 1, x[0] ** 2 * x[3] - x[2], x[3] ** 2 - x[1]])


def hs43():
    return _p("HS43", lambda x: x[0] ** 2 + x[1] ** 2 + 2 * x[2] ** 2 + x[3] ** 2 - 5 * x[0] - 5 * x[1] - 21 * x[2] + 7 * x[3],
              [0, 0, 0, 0], (0, 1, 2, -1), -44, cls=ProblemClass.CONVEX_NLP,
              g=lambda x: [x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 + x[0] - x[1] + x[2] - x[3] - 8,
                           x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2 + 2 * x[3] ** 2 - x[0] - x[3] - 10,
                           2 * x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + 2 * x[0] - x[1] - x[3] - 5])


def hs71():
    return _p("HS71", lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2], [1, 5, 5, 1],
              (1, 4.7429996418092, 3.8211499788370, 1.3794082897556), 17.014017289156, source="numerical",
              g=lambda x: [25 - x[0] * x[1] * x[2] * x[3]],
              h=lambda x: [x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2 - 40], lower=np.ones(4), upper=np.full(4, 5.0))


def hs100():
    return _p("HS100", lambda x: (x[0] - 10) ** 2 + 5 * (x[1] - 12) ** 2 + x[2] ** 4 + 3 * (x[3] - 11) ** 2 + 10 * x[4] ** 6
              + 7 * x[5] ** 2 + x[6] ** 4 - 4 * x[5] * x[6] - 10 * x[5] - 8 * x[6], [1, 2, 0, 4, 0, 1, 1],
              (2.330499372, 1.951372367, -0.4775413939, 4.365726233, -0.624486970, 1.038131018, 1.594226701), 680.6300573744,
              source="numerical", cls=ProblemClass.CONVEX_NLP,
              g=lambda x: [2 * x[0] ** 2 + 3 * x[1] ** 4 + x[2] + 4 * x[3] ** 2 + 5 * x[4] - 127,
                           7 * x[0] + 3 * x[1] + 10 * x[2] ** 2 + x[3] - x[4] - 282,
                           23 * x[0] + x[1] ** 2 + 6 * x[5] ** 2 - 8 * x[6] - 196,
                           4 * x[0] ** 2 + x[1] ** 2 - 3 * x[0] * x[1] + 2 * x[2] ** 2 + 5 * x[5] - 11 * x[6]])


def maratos():
    """Every full step from a feasible point raises both f and the violation, however close it is."""
    return _p("Maratos", lambda x: 2 * (x[0] ** 2 + x[1] ** 2 - 1) - x[0], [0.8, 0.6], (1, 0), -1,
              h=lambda x: [x[0] ** 2 + x[1] ** 2 - 1])


def half_spaces():
    return from_functions("two half-spaces", lambda x: x[0] ** 2 + x[1] ** 2, [0.0, 0.0], ProblemClass.CONVEX_NLP,
                          g=lambda x: [x[0] + x[1] + 1, 1 - x[0] - x[1]])


def disc_and_half_plane():
    return from_functions("disc and half-plane", lambda x: x[0] + x[1], [0.0, 0.0], ProblemClass.CONVEX_NLP,
                          g=lambda x: [x[0] ** 2 + x[1] ** 2 - 1, 3 - x[0] - x[1]])


def two_discs():
    return from_functions("two discs", lambda x: x[1], [0.0, 1.0], ProblemClass.CONVEX_NLP,
                          g=lambda x: [(x[0] + 2) ** 2 + x[1] ** 2 - 1, (x[0] - 2) ** 2 + x[1] ** 2 - 1])


def trap():
    """Feasible for x1 <= -2.1038, but the violation also has a local minimum at x1 = 1."""
    root = float(np.min(np.roots([1, 0, -3, 3]).real))
    return _p("trap", lambda x: x[0] ** 2 + x[1] ** 2, [2.0, 1.0], (root, 0.0), root**2,
              g=lambda x: [x[0] ** 3 - 3 * x[0] + 3], start_box=(-4, 4))


CONSTRAINED = {f.__name__: f for f in (hs6, hs7, hs10, hs11, hs12, hs13, hs22, hs28, hs35, hs39, hs40, hs43, hs71, hs100, maratos)}
INFEASIBLE = {f.__name__: f for f in (half_spaces, disc_and_half_plane, two_discs)}
