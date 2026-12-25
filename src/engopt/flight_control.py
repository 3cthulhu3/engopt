"""Controllers for the drone in wind, and the closed loop they are tested in.

Tracker       follows a trajectory planned in advance, linear-quadratic feedback, wind drag compensated
EnergyMPC     re-optimizes the next `horizon` seconds every step; energy plus an estimate of the cost to go
Replanner     re-optimizes the whole remaining flight every step, with free flight time

All of them measure position, velocity and the present wind, and assume that this wind stays.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .models.drone import Mission, Quadrotor, Trajectory, shortest_around
from .optimal_control import riccati


def _solver(q: Quadrotor, zones, steps, free_time, arrive, dt, margin):
    """One parametric nonlinear program, built once. Controls are held over each step, motion by RK4."""
    import casadi as ca
    X, U, H = ca.SX.sym("X", 4, steps + 1), ca.SX.sym("U", 2, steps), ca.SX.sym("h")
    slack = ca.SX.sym("s")
    par = ca.SX.sym("p", 13)               # state 4, wind 2, goal 2, cost per metre, direction 2, speed, side
    x0, w, goal, price, along, pace, side = par[:4], par[4:6], par[6:8], par[8], par[9:11], par[11], par[12]
    h = H if free_time else dt

    def rate(x, u):
        ax, ay = x[2] - w[0], x[3] - w[1]
        dx, dy = q.drag(ax, ay)
        return ca.vertcat(x[2], x[3], u[0] - dx, u[1] - dy), q.power(ax, ay, u[0], u[1])
    J, g, lo, up = 0, [X[:, 0] - x0], [0] * 4, [0] * 4
    for k in range(steps):
        x, u = X[:, k], U[:, k]
        k1, p1 = rate(x, u)
        k2, p2 = rate(x + h / 2 * k1, u)
        k3, p3 = rate(x + h / 2 * k2, u)
        k4, p4 = rate(x + h * k3, u)
        g.append((X[:, k + 1] - x - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)) / 10)
        lo += [0] * 4
        up += [0] * 4
        J += h / 6 * (p1 + 2 * p2 + 2 * p3 + p4)
        g.append(ca.sumsqr(u) / q.thrust**2)
        lo.append(0)
        up.append(1)
        g.append(ca.sumsqr(X[2:, k + 1]) / q.speed**2)
        lo.append(0)
        up.append(1.0)
        for a, b, R in zones:
            r = R + margin
            for z in ((X[:2, k] + X[:2, k + 1]) / 2, X[:2, k + 1]):
                g.append(((z[0] - a) ** 2 + (z[1] - b) ** 2) / r**2 + slack)
                lo.append(1)
                up.append(np.inf)
    end = X[:, steps]
    if arrive:
        miss = ca.vertcat(end[:2] - goal, end[2:])
        J += 2e3 * ca.sumsqr(miss)
    else:
        to_go = ca.sqrt(ca.sumsqr(goal - end[:2]) + 1)
        for a, b, R in zones[:1]:                             # shortest way around the first zone, if it is in the way
            c, r = ca.vertcat(a, b), R + margin
            u1, u2 = end[:2] - c, goal - c
            d1, d2 = ca.fmax(ca.sqrt(ca.sumsqr(u1) + 1e-9), r * (1 + 1e-6)), ca.sqrt(ca.sumsqr(u2))
            turn = -side * ca.atan2(u1[0] * u2[1] - u1[1] * u2[0], ca.dot(u1, u2))
            arc = turn - ca.acos(r / d1) - ca.acos(r / d2)
            round_ = ca.sqrt(d1**2 - r * r + 1e-6) + ca.sqrt(d2**2 - r * r) + r * arc
            to_go = ca.if_else(ca.logic_and(arc > 0, side != 0), round_, to_go)
        J += price * to_go + 0.5 * q.mass / q.efficiency * ca.sumsqr(end[2:] - pace * along) * (price > 0)
    J += 1e6 * slack + 1e6 * slack**2
    nlp = dict(x=ca.veccat(X, U, H, slack), p=par, f=J / 1e3, g=ca.vertcat(*g))
    opts = {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.tol": 1e-6, "ipopt.max_iter": 200, "error_on_fail": False, "show_eval_warnings": False,
            "ipopt.acceptable_tol": 1e-4, "ipopt.mu_init": 1e-2}
    return ca.nlpsol("mpc", "ipopt", nlp, opts), np.array(lo, float), np.array(up, float)


class _Optimizing:
    """Shared by both re-optimizing controllers: warm start, bounds, bookkeeping."""

    def __init__(self, q, mission, steps, dt, free_time, arrive, margin=0.5):
        self.q, self.m, self.steps, self.dt = q, mission, steps, dt
        self.goal = np.array(mission.goal, float)
        self.nlp, self.lo, self.up = _solver(q, mission.zones, steps, free_time, arrive, dt, margin)
        self.free = free_time
        n = 4 * (steps + 1) + 2 * steps + 2
        self.lx, self.ux = np.full(n, -np.inf), np.full(n, np.inf)
        self.lx[-2:], self.ux[-2:] = (0.02, 0.0), (10.0, np.inf)
        self.z, self.fails = None, 0

    def guess(self, x, side=0.0):
        """Straight ahead at a moderate speed, bent around a zone in the way."""
        S = np.linspace(0, 1, self.steps + 1)
        d = self.goal - x[:2]
        D = np.linalg.norm(d) + 1e-9
        reach = 1.0 if self.free else min(1.0, 12 * self.dt * self.steps / D)
        P = x[:2] + np.outer(S, d) * reach
        # start on the side of the zone where the drone already is
        for a, b, R in self.m.zones:
            c = np.array([a, b], float)
            near = np.linalg.norm(P - c, axis=1) < R + 5
            n = np.array([-d[1], d[0]]) / D
            s = side or (1.0 if (x[:2] - c) @ n > 0 else -1.0)
            along = (P[near] - c) @ (d / D)
            P[near] = c + np.outer(along, d / D) + np.outer(np.sqrt(np.maximum((R + 5) ** 2 - along**2, 0)), s * n)
        V = np.tile(d / D * min(12.0, D / 3 + 1), (self.steps + 1, 1))
        V[0] = x[2:]
        h = max(D / 12 / self.steps, 0.05)
        return np.r_[np.c_[P, V].ravel(), np.zeros(2 * self.steps), h, 0.0]

    def solve(self, x, wind, price=0.0, along=(0.0, 0.0), pace=0.0, side=0.0):
        z0, par = self.guess(x, side) if self.z is None else self.z, np.r_[x, wind, self.goal, price, along, pace, side]
        r = self.nlp(x0=z0, p=par, lbx=self.lx, ubx=self.ux, lbg=self.lo, ubg=self.up)
        ok = self.nlp.stats()["success"]
        z = np.array(r["x"]).ravel()
        if not ok:                                            # once more from a fresh guess
            r = self.nlp(x0=self.guess(x, side), p=par, lbx=self.lx, ubx=self.ux, lbg=self.lo, ubg=self.up)
            ok, z = self.nlp.stats()["success"], np.array(r["x"]).ravel()
        self.fails += not ok
        self.z = z if ok else None
        n = 4 * (self.steps + 1)
        return z[:n].reshape(-1, 4), z[n: n + 2 * self.steps].reshape(-1, 2), z[-2]


class Replanner(_Optimizing):
    def __init__(self, q=Quadrotor(), mission=Mission(), steps=30, dt=0.5):
        super().__init__(q, mission, steps, dt, free_time=True, arrive=True)

    def __call__(self, t, x, wind):
        _, U, h = self.solve(x, wind)
        # average the plan over the next control interval
        k = np.minimum((np.linspace(0, self.dt, 11)[:-1] + self.dt / 20) / h, self.steps - 1).astype(int)
        return U[k].mean(axis=0)


class EnergyMPC(_Optimizing):
    """`horizon` in seconds. cost_to_go: "around" charges the shortest way around the no-fly zone, "straight" the
    straight line to the goal, None nothing at all."""

    def __init__(self, q=Quadrotor(), mission=Mission(), horizon=8.0, dt=0.5, cost_to_go="around"):
        super().__init__(q, mission, max(1, round(horizon / dt)), dt, free_time=False, arrive=False)
        self.horizon, self.cost_to_go = horizon, cost_to_go
        self.last = Replanner(q, mission, steps=12, dt=dt)     # the arrival: few steps, free time
        self.landing, self.side = False, 0.0

    def __call__(self, t, x, wind):
        d = self.goal - x[:2]
        D = float(np.linalg.norm(d))
        if self.cost_to_go is None:
            _, U, _ = self.solve(x, wind)
            return U[0]
        price, pace = self.q.ground_cost(wind[0], wind[1], *(d / D))
        stop = pace**2 / (2 * 0.6 * self.q.thrust) + 5
        self.landing = self.landing or D < max(stop, 0.6 * pace * self.horizon)
        if self.landing:
            return self.last(t, x, wind)
        if self.cost_to_go == "around" and self.m.zones:
            zone = self.m.zones[0]
            try:
                left, right = (shortest_around(x[:2], self.goal, zone, s) for s in (1, -1))
                # change sides only for a clear gain
                if self.side == 0.0 or abs(left - right) > 10:
                    self.side = 1.0 if left < right else -1.0
            except ValueError:                                 # inside the zone: keep the side
                pass
        _, U, _ = self.solve(x, wind, price, d / D, pace, self.side)
        self.z = None if self.z is None else self._shift(self.z)
        return U[0]

    def _shift(self, z):
        n = 4 * (self.steps + 1)
        X, U = z[:n].reshape(-1, 4), z[n: n + 2 * self.steps].reshape(-1, 2)
        ahead = X[-1] + np.r_[X[-1, 2:] * self.dt, 0, 0]
        return np.r_[np.vstack([X[1:], ahead]).ravel(), np.vstack([U[1:], U[-1:]]).ravel(), z[-2:]]


class Tracker:
    def __init__(self, plan: Trajectory, q=Quadrotor(), mission=Mission(), dt=0.5):
        self.plan, self.q, self.dt, self.fails = plan, q, dt, 0
        A, B = np.array([[1, dt], [0, 1]]), np.array([[dt * dt / 2], [dt]])
        self.K = riccati(A, B, np.diag([1.0, 1.0]), np.array([[2.0]]))[1][0]

    def __call__(self, t, x, wind):
        p = self.plan
        at = lambda M, s: np.array([np.interp(s, p.t, M[:, 0]), np.interp(s, p.t, M[:, 1])])
        ref = at(p.v, t + self.dt) - at(p.v, t) if t < p.t[-1] else np.zeros(2)
        u = ref / self.dt + self.K[0] * (at(p.p, t) - x[:2]) + self.K[1] * (at(p.v, t) - x[2:] if t < p.t[-1] else -x[2:])
        u = u + np.array(self.q.drag(x[2] - wind[0], x[3] - wind[1]))      # cancel the drag at the measured wind
        size = np.linalg.norm(u)
        return u if size <= self.q.thrust else u * self.q.thrust / size


def gusts(seconds, mean, sigma, rng, step=0.05, memory=3.0):
    """Mean wind plus an Ornstein-Uhlenbeck process: standard deviation sigma, correlation time `memory`."""
    n = int(seconds / step) + 2
    a = math.exp(-step / memory)
    noise = rng.standard_normal((n, 2)) * sigma * math.sqrt(1 - a * a)
    w = np.empty((n, 2))
    w[0] = rng.standard_normal(2) * sigma
    for k in range(1, n):
        w[k] = a * w[k - 1] + noise[k]
    return w + np.asarray(mean, float)


def closed_loop(controller, q=Quadrotor(), mission=Mission(), wind=None, dt=0.5, limit=120.0, near=2.0, slow=1.0, step=0.05):
    """Fly with `controller` in a wind record. The motion uses the separate simulator's power and drag."""
    from .verify_flight import air_power
    x = np.array([*mission.start, 0.0, 0.0], float)
    wind = np.zeros((int(limit / step) + 2, 2)) if wind is None else wind
    each, energy, path, busy, t, arrived = round(dt / step), 0.0, [x.copy()], [], 0.0, False
    k0, goal = 0.5 * q.air * q.drag_area / q.mass, np.array(mission.goal, float)
    while t < limit - 1e-9:
        i = round(t / step)
        clock = time.perf_counter()
        u = np.asarray(controller(t, x.copy(), wind[i]), float)
        busy.append(time.perf_counter() - clock)
        size = float(np.hypot(*u))
        if size > q.thrust:
            u = u * q.thrust / size
        for j in range(each):                                 # midpoint rule with 50 ms steps
            w = (wind[i + j] + wind[i + j + 1]) / 2

            def rate(s):
                a = s[2:] - w
                return np.r_[s[2:], u - k0 * np.hypot(*a) * a]
            half = x + step / 2 * rate(x)
            energy += step * air_power(q, half[2:] - w, u)
            x = x + step * rate(half)
            path.append(x.copy())
            t += step
            arrived = np.linalg.norm(x[:2] - goal) < near and np.linalg.norm(x[2:]) < slow
            if arrived:
                break
        if arrived:
            break
    path = np.array(path)
    clear = min((float(np.min(np.hypot(path[:, 0] - a, path[:, 1] - b))) - R for a, b, R in mission.zones), default=float("inf"))
    return dict(arrived=arrived, energy=float(energy), time=float(t), clearance=clear, solve_ms=float(np.median(busy) * 1e3), worst_ms=float(np.max(busy[1:] or busy) * 1e3),
                fails=int(getattr(controller, "fails", 0)), path=path, length=float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()), top_speed=float(np.hypot(path[:, 2], path[:, 3]).max()))
