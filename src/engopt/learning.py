"""Learning the terminal cost of a model predictive controller by differentiating through its optimizer.

The controller solves  min sum (x'Qx + u'Ru)/2 + x_N' P x_N / 2,  x+ = Ax + Bu,  |u| <= limit,  one force u.
Its first control is a piecewise linear function of the state. For a horizon of N steps there are 3^N pieces,
one for each choice of controls at the lower limit, free, or at the upper limit, so a small horizon can be
tabulated and solved for thousands of states at once.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import expm

from .optimal_control import riccati
from .solvers.qp import dual_active_set


def two_masses(step=0.5, stiffness=1.0):
    """Two unit masses joined by a spring, the force acts on the first. State: p1, v1, p2, v2."""
    k = stiffness
    M = np.zeros((5, 5))
    M[:4, :4] = [[0, 1, 0, 0], [-k, 0, k, 0], [0, 0, 0, 1], [k, 0, -k, 0]]
    M[1, 4] = 1
    E = expm(M * step)
    return E[:4, :4], E[:4, 4:]


class Controller:
    def __init__(self, A, B, Q, R, horizon=3, limit=1.0):
        self.A, self.B, self.Q, self.R, self.N, self.limit = A, B, Q, float(np.squeeze(R)), horizon, limit
        n, N = len(A), horizon
        F = np.vstack([np.linalg.matrix_power(A, k + 1) for k in range(N)])
        G = np.zeros((N * n, N))
        for i in range(N):
            for j in range(i + 1):
                G[i * n: i * n + n, j: j + 1] = np.linalg.matrix_power(A, i - j) @ B
        W = np.kron(np.diag(np.r_[np.ones(N - 1), 0]), Q)
        self.H0, self.L0 = G.T @ W @ G + self.R * np.eye(N), G.T @ W @ F
        self.GN, self.FN = G[-n:], F[-n:]                        # x_N = FN x + GN u
        self.patterns = np.array(list(itertools.product((-1, 0, 1), repeat=N)))
        self.riccati = riccati(A, B, Q, np.array([[self.R]]))[0]

    def table(self, P):
        """For every pattern the law U = K x + k, and the multipliers' law."""
        H, L = self.H0 + self.GN.T @ P @ self.GN, self.L0 + self.GN.T @ P @ self.FN
        K, k, Z = [], [], []
        for s in self.patterns:
            f = s == 0
            Ki, ki, Zi = np.zeros((self.N, len(P))), s * self.limit, np.zeros((self.N, self.N))
            if f.any():
                inv = np.linalg.inv(H[np.ix_(f, f)])
                Ki[f], Zi[np.ix_(f, f)] = -inv @ L[f], inv
                ki = np.where(f, 0.0, ki)
                ki[f] = -inv @ H[np.ix_(f, ~f)] @ ki[~f]
            K.append(Ki)
            k.append(ki)
            Z.append(Zi)
        return H, L, np.array(K), np.array(k), np.array(Z)

    def solve(self, P, X, table=None):
        """Optimal control sequences (len(X), N) and the pattern of each."""
        H, L, K, k, _ = table or self.table(P)
        U = np.einsum("pij,xj->xpi", K, X) + k                   # candidates of all patterns
        g = U @ H + (X @ L.T)[:, None]
        s = self.patterns
        # how far each candidate is from being optimal: outside the limits, or pushed off a limit
        bad = np.where(s == 0, np.maximum(np.abs(U) - self.limit, 0), np.maximum(s * g, 0)).max(axis=2)
        i = bad.argmin(axis=1)
        return U[np.arange(len(X)), i], i

    def run(self, P, X, steps=80, gradient=False):
        """Closed loop from the starts X: mean cost, its gradient with respect to P if asked, and the cost of each start.
        The cost after the last step is the exact cost-to-go without force limit."""
        table = self.table(P)
        x, path, cost = np.array(X, float), [], np.zeros(len(X))
        for _ in range(steps):
            U, i = self.solve(P, x, table)
            u = U[:, 0]
            path.append((x, U, i))
            cost += (np.einsum("xi,ij,xj->x", x, self.Q, x) + self.R * u * u) / 2
            x = x @ self.A.T + u[:, None] * self.B[:, 0]
        cost += np.einsum("xi,ij,xj->x", x, self.riccati, x) / 2
        if not gradient:
            return float(cost.mean()), None, cost
        _, _, K, _, Z = table
        lam, dP = x @ self.riccati, np.zeros_like(P)              # backwards in time
        for x, U, i in reversed(path):
            mu = self.R * U[:, 0] + lam @ self.B[:, 0]            # effect of the control on the remaining cost
            xN = x @ self.FN.T + U @ self.GN.T
            dP -= np.einsum("x,xi,xj->ij", mu, Z[i][:, 0] @ self.GN.T, xN)
            lam = x @ self.Q + lam @ self.A + mu[:, None] * K[i][:, 0]
        return float(cost.mean()), (dP + dP.T) / 2 / len(X), cost

    def best_possible(self, X, horizon=60):
        """Least cost with the force limit, over all control sequences: a quadratic program per start with a long
        horizon and the Riccati cost at its end. Returns costs and duality gaps."""
        c = Controller(self.A, self.B, self.Q, self.R, 1, self.limit)
        n, N = len(self.A), horizon
        F = np.vstack([np.linalg.matrix_power(self.A, k + 1) for k in range(N)])
        G = np.zeros((N * n, N))
        for i in range(N):
            for j in range(i + 1):
                G[i * n: i * n + n, j] = F[(i - j - 1) * n: (i - j) * n] @ self.B[:, 0] if i > j else self.B[:, 0]
        W = np.kron(np.eye(N), self.Q)
        W[-n:, -n:] = c.riccati
        H, L, C = G.T @ W @ G + self.R * np.eye(N), G.T @ W @ F, self.Q + F.T @ W @ F
        H = (H + H.T) / 2
        I, limits = np.vstack([np.eye(N), -np.eye(N)]), np.full(2 * N, self.limit)
        out, gap = [], []
        for x in np.asarray(X, float):
            q = L @ x
            u = np.clip(dual_active_set(H, q, I, limits, np.zeros((0, N)), np.zeros(0)).x, -self.limit, self.limit)
            g = H @ u + q
            out.append(x @ C @ x / 2 + q @ u + u @ H @ u / 2)
            gap.append(g @ u + self.limit * np.abs(g).sum())      # no sequence can cost less than out - gap
        return np.array(out), np.array(gap)


def unpack(theta, n):
    """Positive semidefinite P = L L' from the entries of a lower triangle."""
    L = np.zeros((n, n))
    L[np.tril_indices(n)] = theta
    return L


def training_problem(c: Controller, X, steps=80):
    """Mean closed-loop cost as a function of the 10 numbers in L, with gradient."""
    n = len(c.A)
    I = np.tril_indices(n)

    def value(theta):
        L = unpack(theta, n)
        return c.run(L @ L.T, X, steps)[0]

    def both(theta):
        L = unpack(theta, n)
        f, g, _ = c.run(L @ L.T, X, steps, gradient=True)
        return f, (2 * g @ L)[I]
    return value, both
