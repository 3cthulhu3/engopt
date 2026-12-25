import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engopt import Stop, get_solver, verify_infeasibility, verify_kkt
from engopt.bench.qps import random_qp
from engopt.solvers import ProblemMismatch, dual_active_set, primal_dual, quadratic_program

METHODS = [dual_active_set, primal_dual]
NONE = (np.zeros((0, 2)), np.zeros(0))


@pytest.mark.parametrize("solve", METHODS)
def test_projection_by_hand(solve):
    """Nearest point to (2, 1) with x + y <= 1: (1, 0), multiplier 1. The bound y <= 5 is idle."""
    r = solve(np.eye(2), np.array([-2.0, -1.0]), np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([1.0, 5.0]), *NONE)
    np.testing.assert_allclose(r.x, [1, 0], atol=1e-7)
    np.testing.assert_allclose(r.lam, [1, 0], atol=1e-7)


@given(st.integers(0, 10**9), st.booleans())
@settings(max_examples=150, deadline=None)
def test_kkt_or_certificate(seed, infeasible):
    """Every answer is checked by substitution: KKT if optimal, Farkas if infeasible."""
    qp = random_qp(np.random.default_rng(seed), infeasible)
    G, c, C, d, E, e = qp
    status = set()
    for solve in METHODS:
        r = solve(*qp)
        status.add(r.status)
        if r.status == "optimal":
            assert np.abs(G @ r.x + c + C.T @ r.lam + E.T @ r.nu).max() < 1e-5
            assert (C @ r.x - d).max() < 1e-6 and np.abs(E @ r.x - e).max(initial=0) < 1e-6
            assert r.lam.min() >= 0 and np.abs(r.lam * (C @ r.x - d)).max() < 1e-5
        else:
            assert r.status == "infeasible" and verify_infeasibility(qp, r.certificate, 1e-4)
    assert len(status) == 1


def test_against_cvxpy():
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(11)
    for k in range(40):
        G, c, C, d, E, e = qp = random_qp(rng, k % 3 == 0)
        x = cp.Variable(c.size)
        cons = [C @ x <= d] + ([E @ x == e] if e.size else [])
        ref = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(G)) / 2 + c @ x), cons)
        ref.solve(solver=cp.CLARABEL)
        for solve in METHODS:
            r = solve(*qp)
            assert (r.status == "infeasible") == ref.status.startswith("infeasible")
            if r.status == "optimal":
                assert r.x @ G @ r.x / 2 + c @ r.x == pytest.approx(ref.value, rel=1e-6, abs=1e-6)


def test_interior_point_does_not_cycle():
    """Regression: on this problem the predictor-corrector method repeated the same gaps forever."""
    rng = np.random.default_rng(0)
    for k in range(2238):
        qp = random_qp(rng, k % 3 == 0)
    r = primal_dual(*qp)
    assert r.status == "optimal" and r.iterations < 40
    np.testing.assert_allclose(r.x, dual_active_set(*qp).x, atol=1e-5)


def test_equalities():
    G, c, no = np.eye(2), np.zeros(2), (np.zeros((0, 2)), np.zeros(0))
    twice = np.array([[1.0, 1.0], [2.0, 2.0]])
    r = dual_active_set(G, c, *no, twice, np.array([2.0, 4.0]))          # redundant but consistent
    np.testing.assert_allclose(r.x, [1, 1], atol=1e-12)
    bad = (G, c, *no, twice, np.array([2.0, 5.0]))                       # contradictory
    r = dual_active_set(*bad)
    assert r.status == "infeasible" and verify_infeasibility(bad, r.certificate)


def test_linear_program_needs_the_interior_method():
    """min -x - 2y over the triangle x, y >= 0, x + y <= 1: vertex (0, 1)."""
    C, d = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]), np.array([1.0, 0.0, 0.0])
    p = quadratic_program(np.zeros((2, 2)), [-1.0, -2.0], C, d)
    np.testing.assert_allclose(get_solver("qp-interior").solve(p).x, [0, 1], atol=1e-6)
    with pytest.raises(ProblemMismatch):
        get_solver("qp-active").solve(p)


def test_solver_wrapper_and_refusals():
    p = quadratic_program(np.eye(2), [-2.0, -1.0], [[1.0, 1.0]], [1.0])
    for key in ("qp-active", "qp-interior"):
        r = get_solver(key).solve(p)
        v = verify_kkt(p, r.x, lam=r.lam, nu=r.nu)
        assert r.stop is Stop.KKT and v.kind == "local minimum" and v.multiplier_error < 1e-6
        assert v.global_claim == "proven by convexity"
    with pytest.raises(ValueError):
        quadratic_program(np.diag([1.0, -1.0]), [0.0, 0.0])
    from engopt.problems import CONSTRAINED
    with pytest.raises(ProblemMismatch):
        get_solver("qp-active").solve(CONSTRAINED["hs12"]())


def test_forged_certificates_are_rejected():
    qp = (np.eye(2), np.zeros(2), np.eye(2), np.ones(2), np.zeros((0, 2)), np.zeros(0))
    for lam in ([1.0, 1.0], [-1.0, -1.0], [0.0, 0.0]):
        assert not verify_infeasibility(qp, (np.array(lam), np.zeros(0)))
