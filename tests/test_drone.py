from dataclasses import replace

import numpy as np
import pytest

from engopt.derivatives import check_constraint_derivatives
from engopt.flight_control import EnergyMPC, Replanner, Tracker, closed_loop, gusts
from engopt.models import Mission, Quadrotor, plan, shortest_around, trajectory_problem
from engopt.optimal_control import LinearMPC, fastest_transfer, least_effort, riccati
from engopt.routing import exhaustive, greedy, milp
from engopt.verify_flight import air_power, fly

Q, FREE, LEG = Quadrotor(), Mission(zones=()), Mission()


# ---- optimal control

def test_least_effort_and_fastest_transfer():
    for rule in ("hold", "trapezoid"):
        e = [least_effort(100, 20, n, rule)[0] - 15 for n in (20, 40)]
        assert e[0] / e[1] == pytest.approx(4, rel=0.05)
    assert least_effort(100, 20, 40)[0] == pytest.approx(15 / (1 - 1 / 40**2), rel=1e-7)
    assert fastest_transfer(200, 12, 3, 160) == pytest.approx(200 / 12 + 4, rel=1e-4)
    assert fastest_transfer(12, 12, 3, 160) == pytest.approx(4, rel=1e-3)            # top speed never reached: 2 sqrt(d/a)


def test_riccati_and_linear_mpc():
    from scipy.linalg import solve_discrete_are
    A, B, W, R = np.array([[1, 0.5], [0, 1]]), np.array([[0.125], [0.5]]), np.eye(2), np.eye(1)
    P, K = riccati(A, B, W, R)
    assert P == pytest.approx(solve_discrete_are(A, B, W, R), rel=1e-9)
    x = np.array([5.0, -2.0])
    assert LinearMPC(A, B, W, R, P, 7)(x) == pytest.approx(-K @ x, rel=1e-10)
    assert abs(LinearMPC(A, B, W, R, W, 3)(x) + K @ x)[0] > 1e-3
    assert np.abs(LinearMPC(A, B, W, R, P, 7, limit=0.5)(x)).max() <= 0.5 + 1e-9


# ---- vehicle

def test_power_against_the_separate_formula():
    rng = np.random.default_rng(0)
    for q in (Q, replace(Q, mass=3.1, drag_area=0.05)):
        for _ in range(50):
            a, u = rng.uniform(-20, 20, 2), rng.uniform(-3, 3, 2)
            assert q.power(*a, *u) == pytest.approx(air_power(q, a, u), rel=1e-9)
    # hover by hand: ideal induced power is W^1.5 / sqrt(2 rho A)
    W = Q.mass * Q.gravity
    assert Q.cruise(0.0) == pytest.approx((1.15 * W**1.5 / (2 * 1.225 * 4 * np.pi * 0.19**2) ** 0.5 + 72) / 0.75 + 10, rel=1e-6)
    turned = Q.power(3.0, 4.0, 1.0, 0.0)
    c, s = np.cos(0.7), np.sin(0.7)
    assert Q.power(3 * c - 4 * s, 3 * s + 4 * c, c, s) == pytest.approx(turned)


def test_steady_cost_falls_up_to_the_range_speed():
    """The proof of the leg formula needs this."""
    V = np.linspace(0.05, Q.speed, 4000)
    e = Q.floor(V) / V
    assert np.all(np.diff(e[: int(e.argmin()) + 1]) < 0)


def test_leg_formula_is_a_bound_and_is_reached():
    d = np.array([20.0, 100.0, 400.0])
    low = Q.leg(d)
    assert np.all(np.diff(low) > 0)
    for L, b in zip(d, low):
        t = plan(Q, Mission(goal=(float(L), 0.0), zones=()), steps=100)
        assert b <= t.energy * (1 + 2e-4) and t.energy <= b * 1.002
    # simple flights: full thrust, cruise at some speed, full braking; none may beat the bound
    for top in (6.0, 10.0, 14.0, 16.0, 18.0):
        v = np.linspace(0, top, 4001)
        D, E, S = Q.drag(v, 0.0)[0], 0.0, 0.0
        for sign in (1, -1):
            a = Q.thrust - sign * D
            E += np.trapezoid(Q.power(v, 0.0, sign * Q.thrust, 0.0) / a, v)
            S += np.trapezoid(v / a, v)
        L = S + 300.0
        assert Q.leg(L) <= E + Q.cruise(top) / top * 300.0


def test_shortest_way_around():
    assert shortest_around((0, 0), (400, 0), (200, 100, 60), -1) == pytest.approx(400)
    # symmetric case by hand
    a = np.arccos(60 / 200)
    want = 2 * np.sqrt(200**2 - 60**2) + 60 * (np.pi - 2 * a)
    for side in (1, -1):
        assert shortest_around((0, 0), (400, 0), (200, 0, 60), side) == pytest.approx(want)
    # against a string of points pulled tight
    from scipy.optimize import minimize
    y = lambda z: np.r_[0, z, 0]
    x = np.linspace(0, 400, 41)
    f = lambda z: np.hypot(np.diff(x), np.diff(y(z))).sum()
    r = minimize(f, 100 * np.sin(np.pi * x[1:-1] / 400), method="SLSQP", constraints=dict(type="ineq", fun=lambda z: (np.hypot(x[1:-1] - 200, z - 15) - 60) / 60), options=dict(maxiter=500))
    assert shortest_around((0, 0), (400, 0), (200, 15, 60), 1) == pytest.approx(r.fun, rel=2e-3)


def test_planned_flight_survives_the_simulator():
    pr = trajectory_problem(Q, LEG, steps=8, bend=-80)
    check_constraint_derivatives(pr, pr.x0)
    t = plan(Q, LEG, steps=60, bends=(-90, 90))
    z = fly(Q, LEG.start, t.t, t.u, zones=LEG.zones)
    assert z["energy"] == pytest.approx(t.energy, rel=5e-3)
    assert np.hypot(z["end"][0] - 400, z["end"][1]) < 0.5 and z["clearance"] > -0.1
    assert t.energy >= Q.leg(shortest_around(LEG.start, LEG.goal, LEG.zones[0], -1))
    w = replace(LEG, wind=(-4.0, 2.0))
    t = plan(Q, w, steps=60, bends=(-90,))
    assert fly(Q, w.start, t.t, t.u, w.wind)["energy"] == pytest.approx(t.energy, rel=5e-3)


# ---- routing

def test_routing_methods():
    rng = np.random.default_rng(5)
    for n in (1, 5, 7):
        for _ in range(6):
            P = np.vstack([[0, 0], rng.uniform(-1, 1, (n, 2))])
            E, pr = np.linalg.norm(P[:, None] - P[None], axis=2), rng.integers(1, 10, n).astype(float)
            a, b, c = exhaustive(E, pr, 3.0), milp(E, pr, 3.0), greedy(E, pr, 3.0)
            assert a[:2] == pytest.approx(b[:2]) and c[0] <= a[0]
            for value, used, tour in (a, b, c):
                s = [0, *tour, 0]
                assert used <= 3.0 + 1e-6 and len(set(tour)) == len(tour)
                if tour:
                    assert sum(E[i, j] for i, j in zip(s[:-1], s[1:])) == pytest.approx(used)
                assert sum(pr[j - 1] for j in tour) == pytest.approx(value)
    assert milp(np.array([[0, 9.0], [9.0, 0]]), [5.0], 3.0)[2] == []


# ---- control in the loop

def test_controllers_reach_the_goal():
    calm = plan(Q, LEG, steps=60, bends=(-90,))
    wind = gusts(60, (-3.0, 2.0), 1.0, np.random.default_rng(0))
    for c in (Tracker(calm, Q, LEG), EnergyMPC(Q, LEG, 4.0), Replanner(Q, LEG)):
        r = closed_loop(c, Q, LEG, wind, limit=59)
        assert r["arrived"] and r["fails"] == 0 and r["clearance"] > -2
    assert not closed_loop(EnergyMPC(Q, LEG, 4.0, cost_to_go=None), Q, LEG, limit=45)["arrived"]


def test_gust_statistics():
    w = gusts(4000, (2.0, 0.0), 1.5, np.random.default_rng(1))
    assert w.mean(axis=0) == pytest.approx([2, 0], abs=0.15) and w.std(axis=0) == pytest.approx([1.5, 1.5], rel=0.1)
