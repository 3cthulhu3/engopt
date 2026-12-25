"""Independent re-analysis of structural designs. Shares no code with `models`.

Trusses: the force method. Bar forces are the unknowns, the redundant ones follow from least
complementary energy, displacements from the bar elongations. No stiffness matrix is formed.
Beams: Euler-Bernoulli finite elements, and lateral buckling as an eigenvalue problem.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eig


def truss_by_forces(nodes, bars, loads, supports, E, areas, density=0.0, g0=9.80665):
    """Bar forces (m,) and displacements (N, d) for one load case. density > 0 adds the bars' weight."""
    X, F, a = np.asarray(nodes, float), np.array(loads, float), np.asarray(areas, float)
    N, d = X.shape
    H = np.zeros((N, d, len(a)))
    L = np.empty(len(a))
    for e, (i, j) in enumerate(np.asarray(bars, int)):
        r = X[j] - X[i]
        L[e] = np.sqrt((r**2).sum())
        H[i, :, e], H[j, :, e] = r / L[e], -r / L[e]          # tension pulls each joint towards the other
        F[[i, j], -1] -= density * g0 * a[e] * L[e] / 2
    keep = [n for n in range(N) if n not in set(supports)]
    A, p = H[keep].reshape(-1, len(a)), -F[keep].ravel()      # joint equilibrium: A q + load = 0
    flex = L / (E * a)
    # weighted variables y = sqrt(flex) q: the least-energy solution is the minimum-norm one
    W = np.sqrt(flex)
    y, *_ = np.linalg.lstsq(A / W, p, rcond=None)
    q = y / W
    u, *_ = np.linalg.lstsq(-A.T, flex * q, rcond=None)       # elongation = -A' u
    out = np.zeros((N, d))
    out[keep] = u.reshape(-1, d)
    return q, out


def check_truss(truss, areas, stress, displacement=None, a_min=0.0, tube_ratio=None, gravity=False) -> dict:
    """Largest use of each limit (1 = at the limit) in the worst load case."""
    a = np.asarray(areas, float)
    d = np.shape(truss.nodes)[1]
    use = dict(stress=0.0, displacement=0.0, buckling=0.0, minimum_area=float(a_min / a.min()))
    forces, moves, residual = [], [], 0.0
    for F in np.asarray(truss.loads, float).reshape(-1, len(truss.nodes), d):
        q, u = truss_by_forces(truss.nodes, truss.bars, F, truss.supports, truss.E, a, truss.density if gravity else 0.0)
        X = np.asarray(truss.nodes, float)
        L = np.array([np.linalg.norm(X[j] - X[i]) for i, j in truss.bars])
        lengthening = np.array([(u[j] - u[i]) @ (X[j] - X[i]) / l for (i, j), l in zip(truss.bars, L)])
        residual = max(residual, float(np.abs(q * L / (truss.E * a) - lengthening).max() / np.abs(lengthening).max()))
        use["stress"] = max(use["stress"], float(np.abs(q / a).max() / stress))
        if displacement:
            use["displacement"] = max(use["displacement"], float(np.abs(u).max() / displacement))
        if tube_ratio is not None:
            euler = np.pi**2 * truss.E * tube_ratio * a**2 / (4 * np.pi) / L**2
            use["buckling"] = max(use["buckling"], float((-q / euler).max()))
        forces.append(q)
        moves.append(u)
    return dict(use=use, worst=max(use.values()), compatibility_error=residual, forces=np.array(forces), displacements=np.array(moves))


def beam_by_elements(load, length, E, I, line_load=0.0, elements=4, shear_stiffness=None):
    """Tip deflection and root moment of a cantilever. `shear_stiffness` = kappa G A adds shear deformation."""
    n, le = elements, length / elements
    phi = 0.0 if shear_stiffness is None else 12 * E * I / (shear_stiffness * le**2)
    k = E * I / (le**3 * (1 + phi)) * np.array([
        [12, 6 * le, -12, 6 * le], [6 * le, (4 + phi) * le**2, -6 * le, (2 - phi) * le**2],
        [-12, -6 * le, 12, -6 * le], [6 * le, (2 - phi) * le**2, -6 * le, (4 + phi) * le**2]])
    p = line_load * le * np.array([0.5, le / 12, 0.5, -le / 12])
    K, F = np.zeros((2 * n + 2, 2 * n + 2)), np.zeros(2 * n + 2)
    for e in range(n):
        s = slice(2 * e, 2 * e + 4)
        K[s, s] += k
        F[s] += p
    F[2 * n] += load
    x = np.zeros(2 * n + 2)
    x[2:] = np.linalg.solve(K[2:, 2:], F[2:])
    return float(x[2 * n]), float(-(K[1] @ x - F[1]))


def lateral_buckling_factor(tip, total, length, EIy, GJ, points=40):
    """Factor on both loads at which a cantilever twists sideways. Loads act on the centroid axis.

    With s measured from the tip and M(s) = tip s + total s^2 / (2 L), the twist b satisfies
    GJ b'' + (factor M)^2 / EIy b = 0, b'(tip) = 0, b(root) = 0. Chebyshev collocation.
    """
    n = points
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2, np.ones(n - 1), 2] * (-1) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    s, D = length * (1 - x) / 2, -D * 2 / length              # s runs from 0 (tip) to length (root)
    M = tip * s + total * s**2 / (2 * length)
    A, C = -(D @ D), np.diag(M**2 / (EIy * GJ))
    A[0], C[0] = D[0], 0                                      # no torque at the tip
    A[-1], C[-1] = np.eye(n + 1)[-1], 0                       # held at the root
    lam = eig(A, C, right=False)
    lam = lam[np.isfinite(lam) & (np.abs(lam.imag) < 1e-6 * np.abs(lam)) & (lam.real > 1e-9)].real
    return float(np.sqrt(lam.min()))
