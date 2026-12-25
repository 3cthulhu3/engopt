"""Sizing of pin-jointed trusses: choose bar areas for least mass. SI units.

Two formulations of the same design problem:
  nested        variables a. The displacements come from K(a) u = f inside every evaluation.
  simultaneous  variables a and u. K(a) u = f is a constraint, every function is a polynomial.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..problem import Problem, ProblemClass, from_functions

G0 = 9.80665


@dataclass(frozen=True)
class Truss:
    nodes: np.ndarray              # (N, d)
    bars: np.ndarray               # (m, 2) node indices
    loads: np.ndarray              # (cases, N, d) in N
    supports: tuple                # nodes held in all directions
    E: float
    density: float
    B: np.ndarray = field(init=False, repr=False)      # equilibrium matrix on the free directions: B q = f
    lengths: np.ndarray = field(init=False, repr=False)
    f: np.ndarray = field(init=False, repr=False)      # (dof, cases)
    free: np.ndarray = field(init=False, repr=False)   # indices into the flattened (N, d) array
    down: np.ndarray = field(init=False, repr=False)   # (dof, m): nodal load per bar volume from gravity

    def __post_init__(self):
        X, bars = np.asarray(self.nodes, float), np.asarray(self.bars, int)
        N, d = X.shape
        t = X[bars[:, 1]] - X[bars[:, 0]]
        L = np.linalg.norm(t, axis=1)
        t = t / L[:, None]
        B, down = np.zeros((N * d, len(L))), np.zeros((N * d, len(L)))
        for e, (i, j) in enumerate(bars):
            B[i * d: i * d + d, e] = -t[e]             # a positive (tensile) force pulls the ends together
            B[j * d: j * d + d, e] = t[e]
            down[[i * d + d - 1, j * d + d - 1], e] = -0.5 * self.density * G0      # half the weight to each end
        held = np.zeros((N, d), bool)
        held[list(self.supports)] = True
        free = np.flatnonzero(~held.ravel())
        loads = np.asarray(self.loads, float).reshape(-1, N * d)
        for k, v in dict(B=B[free], lengths=L, f=loads[:, free].T, free=free, down=down[free]).items():
            object.__setattr__(self, k, v)

    @property
    def m(self): return self.lengths.size

    @property
    def redundancy(self): return self.m - np.linalg.matrix_rank(self.B)

    def mass(self, a): return self.density * (self.lengths @ a)

    def rhs(self, a, gravity=False):
        f = self.f.astype(np.result_type(a, float))
        return f + ((self.down * self.lengths) @ a)[:, None] if gravity else f

    def analyse(self, a, gravity=False):
        """Displacements (dof, cases) and stresses (m, cases) by the displacement method."""
        k = self.E * a / self.lengths
        u = np.linalg.solve((self.B * k) @ self.B.T, self.rhs(a, gravity))
        return u, (self.E / self.lengths)[:, None] * (self.B.T @ u)

    def sensitivities(self, a, gravity=False):
        """u, stresses and their derivatives: du (dof, cases, m), ds (m, cases, m)."""
        c = self.E / self.lengths
        K = (self.B * (c * a)) @ self.B.T
        u = np.linalg.solve(K, self.rhs(a, gravity))
        v = self.B.T @ u                                                # elongations
        R = -self.B[:, None, :] * (c * v.T)[None]                       # -(dK/da_e) u for each case
        if gravity:
            R = R + (self.down * self.lengths)[:, None, :]
        du = np.linalg.solve(K, R.reshape(K.shape[0], -1)).reshape(R.shape)
        return u, c[:, None] * v, du, c[:, None, None] * np.einsum("ie,icm->ecm", self.B, du)


def bay_truss(bays, load=-444822.1615260500, size=360 * 0.0254, E=1e7 * 4.4482216152605 / 0.0254**2,
              density=0.1 * 0.45359237 / 0.0254**3) -> Truss:
    """Cantilever of square bays with crossed diagonals, held at x = 0, loaded at every lower free node.

    Each bay adds five bars and four displacements, so the number of redundant forces equals `bays`.
    """
    nodes = size * np.array([[i, j] for i in range(bays + 1) for j in (0, 1)], float)
    bars = []
    for i in range(bays):
        b, t = 2 * i, 2 * i + 1
        bars += [(b, b + 2), (t, t + 2), (b, t + 2), (t, b + 2), (b + 2, t + 2)]
    F = np.zeros((1, len(nodes), 2))
    F[0, 2::2, 1] = load
    return Truss(nodes, np.array(bars), F, (0, 1), E, density)


def ten_bar(loads=((2, -444822.1615260500), (4, -444822.1615260500))) -> Truss:
    """The ten-bar truss. `loads`: (node 1..6, vertical force in N). Default: 100 000 lbf down at 2 and 4."""
    inch, psi = 0.0254, 4.4482216152605 / 0.0254**2
    L = 360 * inch
    nodes = L * np.array([[2, 1], [2, 0], [1, 1], [1, 0], [0, 1], [0, 0]], float)
    bars = np.array([[5, 3], [3, 1], [6, 4], [4, 2], [3, 4], [1, 2], [5, 4], [6, 3], [3, 2], [4, 1]]) - 1
    F = np.zeros((1, 6, 2))
    for n, v in loads:
        F[0, n - 1, 1] += v
    return Truss(nodes, bars, F, (4, 5), 1e7 * psi, 0.1 * 0.45359237 / inch**3)


INCH2 = 0.0254**2
STRESS, DISPLACEMENT, A_MIN = 25e3 * 4.4482216152605 / INCH2, 2 * 0.0254, 0.1 * INCH2


def tube_factor(ratio):
    """k in I = k a^2 for a thin tube, ratio = mean radius / wall thickness."""
    return ratio / (4 * np.pi)


def truss_problem(t: Truss, stress=STRESS, displacement: float | None = DISPLACEMENT, a_min=A_MIN, gravity=False,
                  tube_ratio: float | None = None, form="nested", scaled=True, a0=None) -> Problem:
    """Least mass with |stress| <= `stress`, |displacement| <= `displacement` at every free node,
    and, with `tube_ratio`, Euler buckling of pinned thin tubes: sigma >= -pi^2 E k a / L^2.

    scaled=True: areas in 0.01 m^2, displacements in units of the limit, constraints divided by
    their limits, mass in tonnes. scaled=False keeps raw SI numbers (nested form only).
    """
    m, dof, nc = t.m, t.B.shape[0], t.f.shape[1]
    A = 1e-2 if scaled else 1.0
    M = 1e3 if scaled else 1.0
    U = displacement or 0.05
    w = t.density * t.lengths * A / M
    S = stress if scaled else 1.0
    D = U if scaled else 1.0
    bk = None if tube_ratio is None else np.pi**2 * t.E * tube_factor(tube_ratio) / t.lengths**2
    a0 = np.full(m, 1e-2) if a0 is None else np.asarray(a0, float)
    labels = [f"{s} bar {e + 1}" + (f" case {c + 1}" if nc > 1 else "") for s in ("tension", "compression") for e in range(m) for c in range(nc)]
    if displacement:
        N, d = np.divmod(t.free, np.shape(t.nodes)[1])
        name = [f"node {i + 1} {'xyz'[k]}" for i, k in zip(N, d)]
        labels += [f"displacement {s}{n}" + (f" case {c + 1}" if nc > 1 else "") for s in ("+", "-") for n in name for c in range(nc)]
    if bk is not None:
        labels += [f"buckling bar {e + 1}" + (f" case {c + 1}" if nc > 1 else "") for e in range(m) for c in range(nc)]

    def rows(a, u, s):
        out = [(s / S).ravel() - stress / S, -(s / S).ravel() - stress / S]
        if displacement:
            out += [(u / D).ravel() - displacement / D, -(u / D).ravel() - displacement / D]
        if bk is not None:
            out.append((-s / S - (bk * a)[:, None] / S).ravel())
        return np.concatenate(out)
    meta = dict(truss=t, labels=labels, area=lambda x: np.asarray(x)[:m] * A, form=form,
                mass=lambda x: float(t.mass(np.asarray(x)[:m] * A)), gravity=gravity, tube_ratio=tube_ratio,
                stress=stress, displacement=displacement, a_min=a_min, mass_unit=M)

    if form == "nested":
        def g(x):
            a = np.asarray(x) * A
            return rows(a, *t.analyse(a, gravity))

        def jac(x):
            _, _, du, ds = t.sensitivities(np.asarray(x) * A, gravity)
            ds, du = ds.reshape(-1, m) * A / S, du.reshape(-1, m) * A / D
            out = [ds, -ds] + ([du, -du] if displacement else [])
            if bk is not None:
                out.append(-ds - np.repeat(np.diag(bk * A / S), nc, axis=0))
            return np.vstack(out)
        return Problem("truss, nested", m, lambda x: w @ x, ProblemClass.NLP, a0 / A, lambda x: w.copy(), lambda x: np.zeros((m, m)),
                       g=g, jac_g=jac, lower=np.full(m, a_min / A), meta={**meta, "g": g})
    if form != "simultaneous" or not scaled:
        raise ValueError("form is 'nested' or 'simultaneous'; the latter is always scaled")

    Fr = np.abs(t.f).max()
    c = t.E / t.lengths
    split = lambda x: (x[:m] * A, x[m:].reshape(dof, nc) * U)

    def g(x):
        a, u = split(x)
        s = c[:, None] * (t.B.T @ u)
        out = [(s / S).ravel() - 1, (-s / S).ravel() - 1]
        if bk is not None:
            out.append((-s / S - (bk * a)[:, None] / S).ravel())
        return np.concatenate(out)

    def h(x):
        a, u = split(x)
        q = (c * a)[:, None] * (t.B.T @ u)
        r = t.B @ q - t.f
        if gravity:
            r = r - ((t.down * t.lengths) @ a)[:, None]
        return (r / Fr).ravel()
    n = m + dof * nc
    lim = np.full(n - m, 1.0 if displacement else np.inf)
    u0 = t.analyse(a0, gravity)[0] / U
    return from_functions("truss, simultaneous", lambda x: sum(w[i] * x[i] for i in range(m)), np.append(a0 / A, u0.ravel()),
                          ProblemClass.NLP, g, h, lower=np.append(np.full(m, a_min / A), -lim), upper=np.append(np.full(m, np.inf), lim), meta=meta)
