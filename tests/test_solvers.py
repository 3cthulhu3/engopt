import dataclasses
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engopt import Budget, Stop, get_solver, verify
from engopt.problems import (beale, extended_rosenbrock, himmelblau, powell_singular, quadratic,
                             worst_case_quadratic)
from engopt.solvers import EducationalSolverWarning, ProblemMismatch

FAST = ["cg", "newton", "bfgs", "lbfgs", "sr1", "tr-newton"]
ALL = FAST + ["gd", "sd"]


@pytest.mark.parametrize("key", ALL)
def test_quadratic_closed_form(key):
    """Closed-form answer: the minimizer of a shifted quadratic is the shift."""
    c = np.arange(6.0)
    p = quadratic(6, 50).rescaled(1.0, shift=-c)
    r = get_solver(key).solve(p, np.zeros(6))
    np.testing.assert_allclose(r.x, c, atol=1e-7)
    assert r.stop is Stop.GRADIENT and verify(p, r.x).kind == "local minimum"


@pytest.mark.parametrize("key", FAST)
@pytest.mark.parametrize("make", [beale, lambda: extended_rosenbrock(2), lambda: extended_rosenbrock(10)],
                         ids=["beale", "rosen2", "rosen10"])
def test_standard_starts(key, make):
    p = make()
    r = get_solver(key).solve(p)
    v = verify(p, r.x)
    assert v.kind == "local minimum" and v.distance_to_reference < 1e-6


@pytest.mark.parametrize("key", ALL)
def test_shift_invariance(key):
    p = extended_rosenbrock(2)
    b = Budget(max_iter=15)
    r = get_solver(key).solve(p, budget=b)
    q = p.rescaled(1.0, shift=[4.0, -8.0])            # exact in binary, so rounding stays small
    s = get_solver(key).solve(q, budget=b)
    np.testing.assert_allclose(q.meta["scaling"].to_x(s.x), r.x, atol=1e-6)


@given(st.integers(0, 10**6))
@settings(max_examples=25, deadline=None)
def test_newton_affine_invariance(seed):
    """Newton in z = x / s visits the same points, whatever the scaling s."""
    s = 10 ** np.random.default_rng(seed).uniform(-2, 2, 2)
    p = extended_rosenbrock(2)
    q = p.rescaled(s)
    solver = dict(gtol=0.0)
    a = get_solver("newton", **solver).solve(p, budget=Budget(max_iter=8))
    b = get_solver("newton", **solver).solve(q, budget=Budget(max_iter=8))
    for u, v in zip(a.path_x, b.path_x):
        np.testing.assert_allclose(s * v, u, rtol=1e-6, atol=1e-6)


def test_cg_and_bfgs_finish_a_quadratic_quickly():
    p = quadratic(8, 100)
    assert get_solver("bfgs", gtol=1e-6).solve(p).iterations <= 40
    assert get_solver("cg", c2=0.01, gtol=1e-6).solve(p).iterations <= 40


def test_lbfgs_with_full_memory_equals_bfgs():
    p = extended_rosenbrock(2)
    b = Budget(max_iter=8)
    # BFGS fixes its initial scaling once, L-BFGS renews it, so they agree on the first two steps only
    x, y = (get_solver(k).solve(p, budget=b).path_x for k in ("bfgs", "lbfgs"))
    np.testing.assert_allclose(x[2], y[2], rtol=1e-9)


@pytest.mark.parametrize("kappa", [10, 1000])
def test_steepest_descent_attains_kantorovich_bound(kappa):
    p = worst_case_quadratic(kappa)
    f = np.array(get_solver("sd", gtol=0.0).solve(p, budget=Budget(max_iter=20)).path_f)
    np.testing.assert_allclose(f[1:] / f[:-1], ((kappa - 1) / (kappa + 1)) ** 2, rtol=1e-10)


def test_steepest_descent_in_hessian_metric_is_newton():
    p = quadratic(5, 1e4)
    r = get_solver("sd", metric=p.meta["A"]).solve(p)
    assert r.iterations <= 2


def test_gradient_descent_fixed_step_rate():
    p = quadratic(10, 100)
    f = np.array(get_solver("gd", step="fixed", gtol=0.0).solve(p, budget=Budget(max_iter=200)).path_f)
    assert np.all(f[1:] <= (1 - 1 / 100) * f[:-1] * (1 + 1e-12))


def test_pure_newton_can_stop_at_a_maximum_and_the_verifier_says_so():
    p = himmelblau()
    r = get_solver("newton", globalize=False).solve(p, np.array([-0.3, -0.9]))
    assert r.stop is Stop.GRADIENT                      # the solver reports success
    assert verify(p, r.x).kind == "local maximum"       # the verifier disagrees


@pytest.mark.parametrize("key", ["newton", "tr-newton", "bfgs"])
def test_globalized_methods_avoid_that_maximum(key):
    p = himmelblau()
    assert verify(p, get_solver(key).solve(p, np.array([-0.3, -0.9])).x).kind == "local minimum"


def test_singular_minimum_is_not_called_strict():
    p = powell_singular()
    r = get_solver("newton").solve(p)
    assert verify(p, r.x).kind == "degenerate"


def test_counts_are_taken_outside_the_solver():
    calls = dict(f=0, g=0)
    p = extended_rosenbrock(2)

    def f(x):
        calls["f"] += 1
        return p.f(x)

    def g(x):
        calls["g"] += 1
        return p.grad(x)
    q = dataclasses.replace(p, f=f, grad=g)
    for key in ("bfgs", "cg", "sr1"):
        calls.update(f=0, g=0)
        r = get_solver(key).solve(q)
        assert (r.nf, r.ng) == (calls["f"], calls["g"])


def test_difference_gradients_are_charged():
    p = dataclasses.replace(extended_rosenbrock(2), grad=None, hess=None)
    r = get_solver("bfgs", gradient="central", gtol=1e-6).solve(p)
    assert r.work == r.nf and r.nf > 4 * r.ng - 1
    with pytest.raises(ProblemMismatch):
        get_solver("bfgs").solve(p)


@pytest.mark.parametrize("key", ["bfgs", "cg", "sr1", "gd"])
def test_complex_step_gradient_survives_the_counter(key):
    """Regression: the counter once dropped the imaginary part, so every gradient was zero and
    the solver reported success at its starting point."""
    p = quadratic(4, 10)
    r = get_solver(key, gradient="complex").solve(p)
    assert r.iterations > 0 and verify(p, r.x).distance_to_reference < 1e-6


def test_budget_is_respected():
    r = get_solver("gd").solve(extended_rosenbrock(2), budget=Budget(work=200))
    assert r.stop is Stop.BUDGET and r.work <= 200


def test_refuses_constraints_and_missing_hessian():
    p = extended_rosenbrock(2)
    with pytest.raises(ProblemMismatch):
        get_solver("bfgs").solve(dataclasses.replace(p, g=lambda x: x))
    with pytest.raises(ProblemMismatch):
        get_solver("scipy").solve(dataclasses.replace(p, lower=np.zeros(2)))
    with pytest.raises(ProblemMismatch):
        get_solver("newton").solve(dataclasses.replace(p, hess=None))


def test_educational_tier_warns_on_case_studies():
    p = dataclasses.replace(quadratic(2, 10), meta={"case_study": True})
    with pytest.warns(EducationalSolverWarning):
        get_solver("bfgs").solve(p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_solver("scipy").solve(p)


def test_unbounded_problem_is_reported():
    p = dataclasses.replace(quadratic(2, 10), f=lambda x: -np.sum(x), grad=lambda x: -np.ones(2), hess=None,
                            reference=None)
    assert get_solver("bfgs").solve(p).stop in (Stop.LINE_SEARCH, Stop.UNBOUNDED)
    assert get_solver("gd").solve(p).stop is Stop.UNBOUNDED


@pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B", "CG", "Newton-CG", "trust-exact"])
def test_scipy_adapter(method):
    p = extended_rosenbrock(2)
    r = get_solver("scipy", method=method, gtol=1e-6).solve(p)
    assert r.tier == "production" and verify(p, r.x).distance_to_reference < 1e-4


def test_callback_can_stop_a_run():
    """A NumPy boolean must work too, not only the Python constant True."""
    r = get_solver("bfgs", gtol=0.0).solve(extended_rosenbrock(2), callback=lambda x, f, g: np.float64(f) < 1e-3)
    assert r.stop is Stop.CALLBACK and r.f < 1e-3
