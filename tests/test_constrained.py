import ast
import pathlib

import numpy as np
import pytest
import sympy as sp

import engopt
from engopt import Budget, Stop, from_functions, get_solver, verify_kkt
from engopt.autodiff import derivatives
from engopt.derivatives import check_constraint_derivatives, check_derivatives
from engopt.problems import CONSTRAINED, INFEASIBLE, trap
from engopt.solvers import ProblemMismatch

REGULAR = [k for k in CONSTRAINED if k != "hs13"]
INEQUALITY_ONLY = ["hs10", "hs11", "hs12", "hs22", "hs35", "hs43", "hs100"]


def test_autodiff_against_sympy():
    s = sp.symbols("a b", positive=True)
    ours = lambda x: np.exp(x[0] * x[1]) / (1 + x[0] ** 2) - np.log(x[1]) * np.sin(x[0]) + np.sqrt(x[1]) * 3 - (2 - x[0]) / x[1] + np.cos(x[0]) ** 3
    a, b = s
    f = sp.exp(a * b) / (1 + a**2) - sp.log(b) * sp.sin(a) + sp.sqrt(b) * 3 - (2 - a) / b + sp.cos(a) ** 3
    at = {a: 0.7, b: 1.3}
    v, g, H = derivatives(ours, np.array([0.7, 1.3]))
    assert v == pytest.approx(float(f.subs(at)), rel=1e-14)
    np.testing.assert_allclose(g, [float(sp.diff(f, z).subs(at)) for z in s], rtol=1e-12)
    np.testing.assert_allclose(H, np.array(sp.hessian(f, s).subs(at), float), rtol=1e-12)


@pytest.mark.parametrize("key", CONSTRAINED)
def test_derivatives(key):
    p = CONSTRAINED[key]()
    check_derivatives(p)
    check_constraint_derivatives(p)


@pytest.mark.parametrize("key", REGULAR)
def test_references_are_verified_minima(key):
    p = CONSTRAINED[key]()
    for m in p.reference.minimizers:
        v = verify_kkt(p, np.array(m))
        assert v.kind == "local minimum" and v.licq and abs(v.gap_to_reference) < 1e-6


@pytest.mark.parametrize("key", ["hs11", "hs71", "hs100"])
def test_numerical_references_against_ipopt(key):
    pytest.importorskip("casadi")
    p = CONSTRAINED[key]()
    assert get_solver("ipopt").solve(p).f == pytest.approx(p.reference.f, rel=1e-7)


@pytest.mark.parametrize("options", [("sqp", {}), ("sqp", {"hessian": "bfgs"}), ("auglag", {})], ids=["exact", "bfgs", "auglag"])
@pytest.mark.parametrize("key", REGULAR)
def test_standard_starts(key, options):
    name, kw = options
    p = CONSTRAINED[key]()
    r = get_solver(name, **kw).solve(p)
    v = verify_kkt(p, r.x, lam=r.lam, nu=r.nu)
    assert r.stop is Stop.KKT and v.kind == "local minimum" and v.multiplier_error < 1e-5
    assert v.violation < 1e-6 and abs(v.gap_to_reference) < 1e-6 * max(1, abs(p.reference.f))


@pytest.mark.parametrize("key", INEQUALITY_ONLY)
def test_barrier(key):
    p = CONSTRAINED[key]()
    r = get_solver("barrier").solve(p)
    v = verify_kkt(p, r.x)
    assert v.violation == 0 and abs(v.gap_to_reference) < 2e-6 * max(1, abs(p.reference.f))   # from inside


def test_penalty_method_is_less_accurate_than_augmented_lagrangian():
    p = CONSTRAINED["hs7"]()
    q, a = get_solver("auglag", update=False).solve(p), get_solver("auglag").solve(p)
    assert max(d["r"] for d in get_log("auglag", p)) <= 1e4
    assert max(d["r"] for d in get_log("auglag", p, update=False)) >= 1e6
    assert a.violation <= 1e-8 and q.violation < 1e-6


def get_log(key, p, **kw):
    s = get_solver(key, **kw)
    s.solve(p)
    return s.log


@pytest.mark.parametrize("solver", ["sqp", "auglag", "barrier"])
@pytest.mark.parametrize("key", INFEASIBLE)
def test_infeasible_problems_are_reported(key, solver):
    p = INFEASIBLE[key]()
    r = get_solver(solver).solve(p)
    assert r.stop is Stop.INFEASIBLE and r.violation > 0.5
    if solver == "sqp":
        assert verify_kkt(p, r.x).global_claim == "infeasible by convexity"


def test_infeasible_message_is_local():
    """The trap has feasible points. From x1 = 2 the solver says infeasible, from x1 = -3 it solves it."""
    p = trap()
    r = get_solver("sqp").solve(p)
    v = verify_kkt(p, r.x)
    assert r.stop is Stop.INFEASIBLE and v.kind == "infeasible stationary point" and v.global_claim == "none"
    assert abs(verify_kkt(p, get_solver("sqp").solve(p, np.array([-3.0, 1.0])).x).gap_to_reference) < 1e-6


def test_missing_multipliers_at_a_cusp():
    p = CONSTRAINED["hs13"]()
    v = verify_kkt(p, np.array([1.0, 0.0]))
    assert v.kind == "no multipliers, no qualification" and not v.mfcq
    near = verify_kkt(p, np.array([1 + 1e-8 ** (1 / 3), 0.0]))
    assert near.kind != "local minimum"


def test_kkt_points_that_are_not_minima():
    p = CONSTRAINED["maratos"]()
    assert verify_kkt(p, np.array([-1.0, 0.0])).kind == "KKT, not a minimum"
    assert verify_kkt(p, np.array([0.0, 1.0])).kind == "not stationary"
    assert verify_kkt(p, np.array([2.0, 0.0])).kind.startswith("infeasible")


def test_dependent_constraints_keep_mfcq_but_lose_licq():
    p = from_functions("doubled", lambda x: x[0] ** 2 + x[1] ** 2, [2.0, 2.0], g=lambda x: [1 - x[0], 2 - 2 * x[0]])
    v = verify_kkt(p, np.array([1.0, 0.0]))
    assert v.mfcq and not v.licq
    r = get_solver("sqp").solve(p)
    assert r.stop is Stop.KKT
    np.testing.assert_allclose(r.x, [1, 0], atol=1e-7)


def test_rescaling_constrained_problems():
    p = CONSTRAINED["hs71"]()
    q = p.rescaled(np.array([0.1, 10.0, 1.0, 5.0]))
    check_constraint_derivatives(q)
    r = get_solver("sqp").solve(q)
    np.testing.assert_allclose(q.meta["scaling"].to_x(r.x), p.reference.minimizers[0], atol=1e-5)
    assert verify_kkt(q, r.x).kind == "local minimum"


def test_second_order_correction_gives_full_steps():
    p = CONSTRAINED["maratos"]()
    x0 = np.array([np.cos(0.1), np.sin(0.1)])
    s1, s2 = get_solver("sqp", hessian="bfgs"), get_solver("sqp", hessian="bfgs", correction=False)
    s1.solve(p, x0)
    s2.solve(p, x0)
    assert s1.log[0]["step"] == 1.0 and s1.log[0]["corrected"]
    assert s2.log[0]["step"] < 1.0


def test_refusals():
    p = CONSTRAINED["hs7"]()
    for key in ("barrier", "bfgs", "newton", "scipy"):
        with pytest.raises(ProblemMismatch):
            get_solver(key).solve(p)


def test_budget_and_counts():
    p = CONSTRAINED["hs100"]()
    for key in ("sqp", "auglag", "barrier", "scipy-c"):
        r = get_solver(key).solve(p, budget=Budget(work=60))
        assert r.stop is Stop.BUDGET and r.work <= 60


def test_kkt_verifier_does_not_import_solvers():
    src = pathlib.Path(engopt.__file__).with_name("verify_kkt.py").read_text(encoding="utf-8")
    names = [getattr(n, "module", "") or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)]
    assert not any("solver" in n for n in names)


def test_library_adapters_are_treated_fairly():
    """Regression: a tolerance of 1e-12 once made SLSQP circle at the exact solution until the budget
    ran out, and the adapter then returned the starting point."""
    p = CONSTRAINED["hs7"]()
    r = get_solver("scipy-c").solve(p)
    assert r.stop is Stop.KKT and verify_kkt(p, r.x).kind == "local minimum"
    cut = get_solver("scipy-c").solve(p, budget=Budget(work=40))
    assert cut.stop is Stop.BUDGET and np.abs(cut.x - p.x0).max() > 0.1      # last iterate, not the start


@pytest.mark.parametrize("key", INEQUALITY_ONLY)
def test_trust_constr_reaches_the_end_of_the_barrier_path(key):
    """Regression: with SciPy's gtol test it stopped at a barrier parameter of 1.6e-4 and claimed success."""
    p = CONSTRAINED[key]()
    r = get_solver("scipy-c", method="trust-constr").solve(p)
    assert abs(r.f - p.reference.f) < 1e-6 * max(1, abs(p.reference.f))


def test_verifier_sees_a_complementarity_gap():
    """Close to HS13's cusp a constraint within the active tolerance can carry a large multiplier."""
    p = CONSTRAINED["hs13"]()
    v = verify_kkt(p, np.array([0.982, 0.0]))
    assert v.kind not in ("local minimum",) and v.global_claim != "proven by convexity"
