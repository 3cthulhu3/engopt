"""Derivatives of optimal solutions, and the controller trained with them."""

import numpy as np
import pytest

from engopt.learning import Controller, training_problem, two_masses, unpack
from engopt.optimal_control import LinearMPC
from engopt.sensitivity import NoDerivative, solution_derivative

A, B = two_masses()
CTRL = Controller(A, B, np.eye(4), 0.1)
RNG = np.random.default_rng(0)
L0 = np.tril(RNG.normal(size=(4, 4)))
P0 = L0 @ L0.T + np.eye(4)


def test_projection_has_the_known_derivative():
    """Nearest point to theta on the unit circle: x = theta / |theta|."""
    fun = lambda x, t: ((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2, [], [x[0] ** 2 + x[1] ** 2 - 1])
    t = np.array([3.0, 4.0])
    d = solution_derivative(fun, t / 5, t)
    assert np.allclose(d.dx, (np.eye(2) - np.outer(t, t) / 25) / 5)
    assert np.allclose(d.df, 2 * (t - t / 5))                 # envelope theorem


def test_active_bound_freezes_the_variable_and_a_kink_is_refused():
    fun = lambda x, t: ((x[0] - t[0]) ** 2, [x[0] - 1], [])
    assert solution_derivative(fun, [0.5], [0.5]).dx[0, 0] == pytest.approx(1)
    assert solution_derivative(fun, [1.0], [2.0]).dx[0, 0] == pytest.approx(0)
    with pytest.raises(NoDerivative):
        solution_derivative(fun, [1.0], [1.0])


def test_dependent_constraints_are_refused():
    fun = lambda x, t: (x[0] ** 2 + x[1] * t[0], [], [x[0] - 1, 2 * x[0] - 2])
    with pytest.raises(NoDerivative):
        solution_derivative(fun, [1.0, 0.0], [1.0])


def test_table_equals_the_general_mpc():
    mpc = LinearMPC(A, B, np.eye(4), np.array([[0.1]]), P0, 3, 1.0)
    X = RNG.uniform(-3, 3, (50, 4))
    U, i = CTRL.solve(P0, X)
    assert np.allclose(U[:, 0], [mpc(x)[0] for x in X], atol=1e-9)
    assert len(np.unique(i)) >= 4                             # several pieces were visited


def test_riccati_cost_is_exact_without_active_limits():
    X = RNG.uniform(-0.02, 0.02, (10, 4))
    f, _, cost = CTRL.run(CTRL.riccati, X)
    assert np.allclose(cost, np.einsum("xi,ij,xj->x", X, CTRL.riccati, X) / 2)


def test_training_gradient_equals_differences():
    value, both = training_problem(CTRL, RNG.uniform(-2, 2, (20, 4)), 40)
    th = L0[np.tril_indices(4)]
    f, g = both(th)
    h = 1e-6
    fd = np.array([(value(th + h * e) - value(th - h * e)) / (2 * h) for e in np.eye(10)])
    assert f == value(th) and np.allclose(g, fd, atol=1e-5 * np.abs(g).max())
    assert np.allclose(np.triu(unpack(th, 4), 1), 0)


def test_reference_is_a_lower_bound_with_a_small_gap():
    X = RNG.uniform(-2, 2, (30, 4))
    ref, gap = CTRL.best_possible(X)
    assert gap.max() <= 1e-6 * ref.max() and gap.min() >= -1e-9 * ref.max()
    for P in (np.zeros((4, 4)), CTRL.riccati, P0):
        assert np.all(CTRL.run(P, X, 120)[2] >= ref * (1 - 1e-9))
    assert np.allclose(CTRL.best_possible(X, 90)[0], ref, rtol=1e-6)
