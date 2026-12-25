"""Linear-quadratic control and transcription (theory module T9). Educational, small and dense.

A transcription turns a control problem into an ordinary optimization problem: the states and controls
at the grid points are the variables, the dynamics are equality constraints.
"""

from __future__ import annotations

import numpy as np

from .solvers.qp import dual_active_set, primal_dual


def riccati(A, B, Q, R, P=None, steps=None, tol=1e-13):
    """Backward recursion of the cost-to-go x'P x / 2. Without `steps` it runs to the fixed point.
    Returns P and the gain K of u = -K x."""
    P = np.array(Q if P is None else P, float)
    for _ in range(steps or 100_000):
        S = R + B.T @ P @ B
        K = np.linalg.solve(S, B.T @ P @ A)
        new = Q + A.T @ P @ (A - B @ K)
        new = (new + new.T) / 2
        done = steps is None and np.abs(new - P).max() <= tol * np.abs(new).max()
        P = new
        if done:
            break
    return P, np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class LinearMPC:
    """min sum (x'Qx + u'Ru)/2 + x_N'P x_N/2 with x+ = Ax + Bu and |u| <= limit, solved over u alone."""

    def __init__(self, A, B, Q, R, P, horizon, limit=None):
        n, m, N = A.shape[0], B.shape[1], horizon
        F = np.vstack([np.linalg.matrix_power(A, k + 1) for k in range(N)])
        G = np.zeros((N * n, N * m))
        for i in range(N):
            for j in range(i + 1):
                G[i * n: i * n + n, j * m: j * m + m] = np.linalg.matrix_power(A, i - j) @ B
        W = np.kron(np.eye(N), Q)
        W[-n:, -n:] = P
        self.H = G.T @ W @ G + np.kron(np.eye(N), R)
        self.H = (self.H + self.H.T) / 2
        self.L, self.m, self.N, self.limit = G.T @ W @ F, m, N, limit

    def __call__(self, x):
        """First control of the optimal sequence."""
        q, k = self.L @ x, self.m * self.N
        if self.limit is None:
            return np.linalg.solve(self.H, -q)[: self.m]
        C = np.vstack([np.eye(k), -np.eye(k)])
        r = dual_active_set(self.H, q, C, np.full(2 * k, float(self.limit)), np.zeros((0, k)), np.zeros(0))
        return r.x[: self.m]


def least_effort(distance, time, steps, rule="hold"):
    """min integral of a^2, rest to rest. Exact value of the continuous problem: 12 d^2/T^3.

    rule="hold": acceleration constant on each step, motion integrated exactly.
    rule="trapezoid": accelerations at the grid points, trapezoidal rule for motion and cost.
    Solved with the own interior-point QP method."""
    if rule == "hold":
        N, h = steps, 1 / steps
        P = h * h * (N - np.arange(N) - 0.5)                  # share of each step in the final position
        r = primal_dual(2 * h * np.eye(N), np.zeros(N), np.zeros((0, N)), np.zeros(0), np.vstack([np.full(N, h), P]), np.array([0.0, 1.0]))
        a = r.x * distance / time**2
        return float(a @ a * time / N), a
    if rule != "trapezoid":
        raise ValueError(rule)
    N, h = steps, time / steps
    w = np.full(N + 1, h)
    w[[0, -1]] = h / 2
    # v_k and p_k are linear in a
    V = np.zeros((N + 1, N + 1))
    for k in range(N):
        V[k + 1] = V[k]
        V[k + 1, [k, k + 1]] += h / 2
    P = np.zeros((N + 1, N + 1))
    for k in range(N):
        P[k + 1] = P[k] + h / 2 * (V[k] + V[k + 1])
    s = distance / time**2                                    # scale of the acceleration
    r = primal_dual(2 * np.diag(w) / time, np.zeros(N + 1), np.zeros((0, N + 1)), np.zeros(0),
                    np.vstack([V[-1] / time, P[-1] / time**2]), np.array([0.0, 1.0]))
    a = r.x * s
    return float(w @ a**2), a


def fastest_transfer(distance, speed, accel, steps):
    """Least time for a rest-to-rest move with |v| <= speed, |a| <= accel: a sequence of linear programs in
    the grid values, bisection on T. Exact: d/speed + speed/accel if the top speed is reached."""
    from scipy.optimize import linprog
    N = steps

    def reach(T):
        """Largest distance covered in time T with piecewise linear velocity."""
        h = T / N
        c = np.full(N + 1, -h)
        c[[0, -1]] = -h / 2
        A = np.zeros((2 * N, N + 1))
        for k in range(N):
            A[k, [k, k + 1]] = -1, 1
            A[N + k, [k, k + 1]] = 1, -1
        b = [(0, 0)] + [(0, speed)] * (N - 1) + [(0, 0)]
        return -linprog(c, A_ub=A, b_ub=np.full(2 * N, accel * h), bounds=b, method="highs").fun
    lo, hi = 0.0, 4 * (distance / speed + speed / accel)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if reach(mid) >= distance else (mid, hi)
    return hi
