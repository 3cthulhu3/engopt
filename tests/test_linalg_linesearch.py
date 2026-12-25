import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engopt.linalg import NotPositiveDefinite, cho_solve, cholesky, modified_cholesky, spd_with_condition
from engopt.linesearch import LineSearchFailed, backtracking, exact, strong_wolfe
from engopt.solvers import trust_region_step

seeds = st.integers(0, 10**6)


@given(seeds, st.integers(1, 12))
@settings(max_examples=60, deadline=None)
def test_cholesky_matches_numpy(seed, n):
    rng = np.random.default_rng(seed)
    A, _, _ = spd_with_condition(n, 1e3, rng)
    np.testing.assert_allclose(cholesky(A), np.linalg.cholesky(A), atol=1e-12)
    b = rng.standard_normal(n)
    np.testing.assert_allclose(A @ cho_solve(cholesky(A), b), b, atol=1e-9)


def test_cholesky_rejects_indefinite():
    with pytest.raises(NotPositiveDefinite):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))


@given(seeds, st.integers(1, 8))
@settings(max_examples=60, deadline=None)
def test_modified_cholesky(seed, n):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n))
    A = B + B.T
    L, tau = modified_cholesky(A)
    np.testing.assert_allclose(L @ L.T, A + tau * np.eye(n), atol=1e-8 * (1 + tau))
    spd = B @ B.T + 1e-3 * np.eye(n)
    assert modified_cholesky(spd)[1] == 0


@given(st.floats(-0.9, 5), st.floats(0.1, 50), st.floats(1e-3, 1e3))
@settings(max_examples=100, deadline=None)
def test_strong_wolfe_conditions(skew, curv, a0):
    phi = lambda a: 0.5 * curv * a * a - a + 0.1 * np.sin(skew * a)
    d = lambda a: curv * a - 1 + 0.1 * skew * np.cos(skew * a)
    if d(0) >= 0:
        return
    a, v = strong_wolfe(phi, d, phi(0), d(0), a0)
    assert a > 0 and v == phi(a)
    assert v <= phi(0) + 1e-4 * a * d(0) + 1e-13
    assert abs(d(a)) <= 0.9 * abs(d(0))


def test_line_searches_refuse_ascent_and_unbounded():
    with pytest.raises(LineSearchFailed):
        strong_wolfe(lambda a: a, lambda a: 1.0, 0.0, 1.0)
    with pytest.raises(LineSearchFailed):
        strong_wolfe(lambda a: -a, lambda a: -1.0, 0.0, -1.0)


def test_exact_and_backtracking():
    assert exact(lambda a: 4 * (a - 0.3), 1.0) == pytest.approx(0.3, rel=1e-9)
    assert exact(lambda a: np.tanh(a - 50), 1.0) == pytest.approx(50, rel=1e-8)
    a, v = backtracking(lambda a: (10 * a - 1) ** 2, 1.0, -20.0)
    assert v <= 1 - 1e-4 * a * 20


@given(seeds, st.integers(1, 6), st.floats(1e-3, 1e2))
@settings(max_examples=150, deadline=None)
def test_trust_region_step_is_global(seed, n, radius):
    """Optimality conditions of More and Sorensen, plus a random search that must not win."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n)) * 3
    B, g = B + B.T, rng.standard_normal(n)
    p, lam = trust_region_step(B, g, radius)
    m = lambda q: g @ q + 0.5 * q @ B @ q
    assert np.linalg.norm(p) <= radius * (1 + 1e-9)
    assert lam >= 0 and np.linalg.eigvalsh(B)[0] + lam >= -1e-9
    np.testing.assert_allclose((B + lam * np.eye(n)) @ p, -g, atol=1e-6 * (1 + lam * radius))
    for _ in range(50):
        q = rng.standard_normal(n)
        q *= radius * rng.random() ** (1 / n) / np.linalg.norm(q)
        assert m(p) <= m(q) + 1e-8 * (1 + abs(m(q)))


def test_trust_region_hard_case():
    B, g = np.diag([-2.0, 1.0, 3.0]), np.array([0.0, 1.0, 1.0])
    p, lam = trust_region_step(B, g, 5.0)
    assert lam == pytest.approx(2) and np.linalg.norm(p) == pytest.approx(5)


def test_wolfe_is_not_fooled_by_a_lucky_last_bit():
    # Every change of phi is below rounding noise, and phi seems to fall only far beyond the minimum at 1e-3.
    phi0, slope = -30.0, -1e-16
    a, _ = strong_wolfe(lambda t: phi0 + (-1e-14 if t > 0.05 else 1e-14), lambda t: slope * (1 - t / 1e-3), phi0, slope)
    assert abs(slope * (1 - a / 1e-3)) <= 0.9 * abs(slope)
