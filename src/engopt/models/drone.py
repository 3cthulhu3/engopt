"""Energy of a small quadrotor in level flight, as a point mass. SI units.

Every vehicle number is an ASSUMPTION for a generic 2.5 kg machine. Nothing here was measured.
    p' = v,   v' = u - D(v - wind)/m,   u = horizontal thrust per mass
Electric power = (induced + profile + propulsive) / efficiency + electronics, with Glauert's induced
velocity for the thrust m sqrt(g^2 + |u|^2) at airspeed |v - wind|. Braking feeds kinetic energy back
into the rotors in this model; `recovery=0` switches that off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..problem import Problem, ProblemClass, from_functions


@dataclass(frozen=True)
class Quadrotor:
    mass: float = 2.5
    gravity: float = 9.80665
    air: float = 1.225
    rotor_radius: float = 0.19
    rotors: int = 4
    induced_factor: float = 1.15
    profile: float = 72.0          # W at hover
    tip_speed: float = 120.0
    drag_area: float = 0.03        # m2
    efficiency: float = 0.75
    electronics: float = 10.0      # W
    thrust: float = 4.0            # m/s2, largest horizontal thrust per mass
    speed: float = 20.0
    battery: float = 400e3         # J
    reserve: float = 0.20
    recovery: float = 1.0          # share of braking power that relieves the rotors

    @property
    def usable(self): return self.battery * (1 - self.reserve)

    @property
    def disc(self): return self.rotors * np.pi * self.rotor_radius**2

    def drag(self, ax, ay):
        """Specific drag force (m/s2) for air velocity (ax, ay)."""
        V = (ax * ax + ay * ay + 1e-8) ** 0.5
        k = 0.5 * self.air * self.drag_area / self.mass * V
        return k * ax, k * ay

    def power(self, ax, ay, ux, uy):
        """Electric power in W. Works for floats, arrays, jets and CasADi symbols."""
        V2 = ax * ax + ay * ay
        T = self.mass * (self.gravity**2 + ux * ux + uy * uy) ** 0.5
        c = T / (2 * self.air * self.disc)
        # sqrt(sqrt(V^4/4 + c^2) - V^2/2), written without cancellation at high speed
        vi = c / ((V2 * V2 / 4 + c * c) ** 0.5 + V2 / 2) ** 0.5
        push = self.mass * (ux * ax + uy * ay)
        if self.recovery < 1:
            up = (push + (push * push + 1.0) ** 0.5) / 2     # smooth positive part, 0.5 W off at zero
            push = up + self.recovery * (push - up)
        return (self.induced_factor * T * vi + self.profile * (1 + 3 * V2 / self.tip_speed**2) + push) / self.efficiency + self.electronics

    def cruise(self, V):
        """Power in steady flight at airspeed V: the thrust balances the drag."""
        return self.power(V, 0.0, self.drag(V, 0.0)[0], 0.0)

    def floor(self, V, u=None):
        """Power at airspeed V with thrust u along the path, minus the rate of change of kinetic energy.
        Default: steady flight, where the thrust balances the drag. Any thrust across the path only adds."""
        from dataclasses import replace
        still = replace(self, recovery=1.0)
        d = self.drag(V, 0.0)[0]
        u = d if u is None else u
        return still.power(V, 0.0, u, 0.0) + self.mass * (d - u) * V / self.efficiency

    def best_speeds(self):
        """(endurance speed, range speed, least energy per metre)."""
        V = np.linspace(0.5, self.speed, 20001)
        P = self.cruise(V)
        i, j = int(np.argmin(P)), int(np.argmin(P / V))
        return float(V[i]), float(V[j]), float((P / V)[j])

    def ground_cost(self, wx, wy, dx, dy):
        """Least steady energy per metre of ground track in direction (dx, dy), and the ground speed."""
        g = np.linspace(1.0, self.speed, 400)
        ax, ay = g * dx - wx, g * dy - wy
        ux, uy = self.drag(ax, ay)
        c = self.power(ax, ay, ux, uy) / g
        i = int(np.argmin(c))
        return float(c[i]), float(g[i])

    # ---- one leg, rest to rest, calm air: exact solution, and a lower bound for every other path

    def leg(self, distance, points=80):
        """Least energy (J) of any calm-air flight, rest to rest, whose path is at least `distance` long.

        Argument (report, theory of the drone case): along the path only the speed v and the thrust along it
        matter, the rest can only cost more. Kinetic energy cancels between start and end. If the top speed
        is w, then for every price c <= floor(w)/w per metre
            energy >= c distance + sum over all speeds v < w of the cheapest way to pass v, up and down,
        where floor(w) is the power of steady flight.
        The best price makes this exact for a straight flight, and the least value over w is the answer.
        Any price gives a valid bound, so the grids of w and c can only make the result slightly wrong in w.
        Array input is allowed.
        """
        d = np.atleast_1d(np.asarray(distance, float))
        price, ramp = self._ramp_table(points)               # (tops, prices)
        out = np.array([(price * x + ramp).max(axis=1).min() for x in d])
        out = np.where(d <= 0, 0.0, out)
        return out if np.ndim(distance) else float(out[0])

    def _ramp_table(self, points):
        key = (self, points)
        if key not in _RAMPS:
            V = np.linspace(0.5, self.speed, 20001)
            top = float(V[np.argmin(self.floor(V) / V)])
            tops = np.linspace(top / points, top, points)
            share = np.r_[np.linspace(0.02, 0.9, 45), 1 - np.geomspace(0.1, 1e-6, 45)[1:], 1.0]
            price = (self.floor(tops) / tops)[:, None] * share
            x, weight = np.polynomial.legendre.leggauss(48)
            ramp = np.stack([self._ramp(w, c, w * (x + 1) / 2, w * weight / 2) for w, c in zip(tops, price)])
            _RAMPS[key] = price, ramp
        return _RAMPS[key]

    def _ramp(self, w, price, v, weight):
        """Integral over v from 0 to w of min over the thrust of (power - price v) / |dv/dt|, both directions,
        for an array of prices."""
        D, c = self.drag(v, 0.0)[0], np.asarray(price)[:, None]
        total = np.zeros(len(price))
        for sign in (1, -1):
            top = self.thrust - sign * D                      # largest |dv/dt|
            lo, hi = np.full((len(price), v.size), np.log(1e-5)), np.broadcast_to(np.log(top), (len(price), v.size))

            def cost(z):
                a = np.exp(z)
                return (self.floor(v, D + sign * a) - c * v) / a
            g = (5**0.5 - 1) / 2                               # golden section in log |dv/dt|
            for _ in range(45):
                m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
                left = cost(m1) <= cost(m2)
                hi, lo = np.where(left, m2, hi), np.where(left, lo, m1)
            best = np.minimum(cost((lo + hi) / 2), cost(np.log(top)))
            total += best @ weight
        return total


_RAMPS: dict = {}


@dataclass(frozen=True)
class Mission:
    """One leg. `zones`: no-fly circles (x, y, radius)."""
    start: tuple = (0.0, 0.0)
    goal: tuple = (400.0, 0.0)
    zones: tuple = ((200.0, 15.0, 60.0),)
    wind: tuple = (0.0, 0.0)
    margin: float = 0.3            # m added to the radius, since the zone is checked at grid points only


def shortest_around(start, goal, zone, side):
    """Length of the shortest path that passes a circle on the given side (+1: left of start -> goal, seen
    from above). Tangent, arc, tangent; the straight line if it already passes there."""
    s, g, c, R = np.array(start, float), np.array(goal, float), np.array(zone[:2], float), zone[2]
    e = (g - s) / np.linalg.norm(g - s)
    n = np.array([-e[1], e[0]]) * side                        # towards the chosen side
    a, b = s - c, g - c
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    if min(da, db) < R:
        raise ValueError("start or goal inside the zone")
    foot = (c - s) @ n                                        # how far the centre lies on that side
    if foot <= -R:
        return float(np.linalg.norm(g - s))
    full = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)       # signed angle from a to b
    full = -full * side                                       # passing on the left means turning clockwise
    if full < 0:
        full += 2 * np.pi
    arc = full - np.arccos(R / da) - np.arccos(R / db)
    if arc <= 0:
        return float(np.linalg.norm(g - s))
    return float(np.sqrt(da**2 - R**2) + np.sqrt(db**2 - R**2) + R * arc)


LEN, VEL, TIME, EN = 100.0, 10.0, 10.0, 1e4                   # units of the scaled problem


def trajectory_problem(q: Quadrotor = Quadrotor(), mission: Mission = Mission(), steps=60, time=None, bend=0.0, v0=(0.0, 0.0)) -> Problem:
    """Least-energy flight as a nonlinear program, trapezoidal transcription.

    Variables: T, then x, y, vx, vy, ux, uy at the grid points (each block steps + 1 long).
    time=None leaves the flight time free. `bend` shifts the starting path sideways by that many metres.
    """
    N, M = steps, steps + 1
    s, g, w = (np.array(v, float) for v in (mission.start, mission.goal, mission.wind))
    dist = np.linalg.norm(g - s)
    guess = time or dist / 12 + 6

    def split(z):
        T = z[0] * TIME
        b = [z[1 + i * M: 1 + (i + 1) * M] for i in range(6)]
        return T, b[0] * LEN, b[1] * LEN, b[2] * VEL, b[3] * VEL, b[4], b[5]

    def f(z):
        T, _, _, vx, vy, ux, uy = split(z)
        P = [q.power(vx[k] - w[0], vy[k] - w[1], ux[k], uy[k]) for k in range(M)]
        return (sum(P[1:-1]) + (P[0] + P[-1]) / 2) * T / N / EN

    def h(z):
        T, x, y, vx, vy, ux, uy = split(z)
        dt, out = T / N, []
        acc = []
        for k in range(M):
            dx, dy = q.drag(vx[k] - w[0], vy[k] - w[1])
            acc.append((ux[k] - dx, uy[k] - dy))
        for k in range(N):
            out += [(x[k + 1] - x[k] - dt / 2 * (vx[k] + vx[k + 1])) / LEN, (y[k + 1] - y[k] - dt / 2 * (vy[k] + vy[k + 1])) / LEN,
                    (vx[k + 1] - vx[k] - dt / 2 * (acc[k][0] + acc[k + 1][0])) / VEL, (vy[k + 1] - vy[k] - dt / 2 * (acc[k][1] + acc[k + 1][1])) / VEL]
        return out

    def c(z):
        _, x, y, vx, vy, ux, uy = split(z)
        out = [(ux[k] ** 2 + uy[k] ** 2) / q.thrust**2 - 1 for k in range(M)] + [(vx[k] ** 2 + vy[k] ** 2) / q.speed**2 - 1 for k in range(1, N)]
        for a, b, R in mission.zones:
            r = R + mission.margin
            out += [1 - ((x[k] - a) ** 2 + (y[k] - b) ** 2) / r**2 for k in range(1, N)]
        return out
    t = np.linspace(0, 1, M)
    e = (g - s) / dist
    line = s[:, None] + np.outer(g - s, 3 * t**2 - 2 * t**3) + np.outer([-e[1], e[0]], bend * np.sin(np.pi * t))
    vel = np.gradient(line, guess * t, axis=1)
    z0 = np.r_[guess / TIME, line[0] / LEN, line[1] / LEN, vel[0] / VEL, vel[1] / VEL, np.zeros(2 * M)]
    lo, up = np.full(z0.size, -np.inf), np.full(z0.size, np.inf)
    lo[0], up[0] = (0.1, 100.0) if time is None else (time / TIME, time / TIME)
    ends = {0: (s[0], g[0], LEN), 1: (s[1], g[1], LEN), 2: (v0[0], 0.0, VEL), 3: (v0[1], 0.0, VEL)}
    for i, (a, b, unit) in ends.items():
        for k, v in ((0, a), (N, b)):
            j = 1 + i * M + k
            lo[j] = up[j] = z0[j] = v / unit
    return from_functions("drone trajectory", f, z0, ProblemClass.NLP, c, h, lower=lo, upper=up,
                          meta=dict(split=split, quadrotor=q, mission=mission, steps=N))


@dataclass
class Trajectory:
    t: np.ndarray
    p: np.ndarray                  # (N+1, 2)
    v: np.ndarray
    u: np.ndarray
    energy: float
    status: str
    record: object = None

    @property
    def length(self): return float(np.linalg.norm(np.diff(self.p, axis=0), axis=1).sum())


def plan(q=Quadrotor(), mission=Mission(), steps=60, time=None, bends=(0.0,), **kw) -> Trajectory:
    """Best local solution of IPOPT over several starting paths."""
    from ..solvers import get_solver
    best = None
    for b in bends:
        pr = trajectory_problem(q, mission, steps, time, b, **kw)
        r = get_solver("ipopt").solve(pr)
        if r.violation <= 1e-6 and (best is None or r.f < best[1].f):
            best = pr, r
    if best is None:
        raise RuntimeError("no feasible trajectory found")
    pr, r = best
    T, x, y, vx, vy, ux, uy = pr.meta["split"](r.x)
    return Trajectory(np.linspace(0, T, steps + 1), np.c_[x, y], np.c_[vx, vy], np.c_[ux, uy], r.f * EN, r.stop.name, r)
