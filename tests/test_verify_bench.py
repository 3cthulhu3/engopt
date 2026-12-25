import ast
import dataclasses
import pathlib

import numpy as np
import pytest

import engopt
from engopt import Budget, get_solver, verify
from engopt.bench import bootstrap_ratio, data_profile, holm, sweep, wilson
from engopt.problems import beale, extended_rosenbrock, himmelblau, quadratic


def test_verifier_does_not_import_solvers():
    src = pathlib.Path(engopt.__file__).with_name("verify.py").read_text(encoding="utf-8")
    names = [getattr(n, "module", "") or "" for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)]
    assert not any("solver" in n for n in names)


def test_verifier_catches_a_wrong_gradient():
    """With a wrong gradient the solver converges happily to a wrong point."""
    p = extended_rosenbrock(2)
    bad = dataclasses.replace(p, grad=lambda x: 2 * (x - 0.5), f=p.f)
    r = get_solver("gd", step="fixed", alpha=0.5).solve(bad)
    assert r.stop.name == "GRADIENT" and not verify(bad, r.x).stationary


@pytest.mark.parametrize("x,kind", [((3, 2), "local minimum"), ((-0.270845, -0.923039), "local maximum"),
                                    ((0.086678, 2.884255), "saddle"), ((1, 1), "not stationary")])
def test_kinds(x, kind):
    assert verify(himmelblau(), np.array(x, float), gtol=1e-3).kind == kind


def test_verifier_is_accurate_far_from_the_origin():
    """Regression: far out on Beale's plateau the verifier once trusted differences taken with an
    overlong step and reported a gradient of 17 where the true one is about 1e-9."""
    p = beale()
    for x in ([-1002.78, 1.00098744], [-146635.7, 1.0000071], [-6.06578222e5, 1.00000163]):
        v = verify(p, np.array(x))
        assert v.method == "complex step"
        assert v.gradient_norm == pytest.approx(np.abs(p.grad(np.array(x))).max(), rel=1e-4)


def test_verifier_rejects_the_complex_step_for_non_analytic_functions():
    p = dataclasses.replace(quadratic(2, 10), f=lambda x: abs(x[0] - 1) ** 1.5 + x[1] ** 2, grad=None, hess=None)
    v = verify(p, np.array([2.0, 0.0]))
    assert v.method == "central differences" and v.gradient_norm == pytest.approx(1.5, rel=1e-6)


def test_global_claims():
    assert verify(quadratic(3, 10), np.zeros(3)).global_claim == "proven by convexity"
    assert verify(himmelblau(), np.array([3.0, 2.0])).global_claim == "matches known minimum"
    assert verify(dataclasses.replace(himmelblau(), reference=None), np.array([3.0, 2.0])).global_claim == "none"


def test_statistics():
    lo, hi = wilson(95, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.888, 0.978)
    assert wilson(0, 10)[0] == 0
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    r, (a, b), pv = bootstrap_ratio(np.full(20, 2.0) * np.linspace(0.9, 1.1, 20), np.ones(20))
    assert a < r < b and pv < 0.01 and r == pytest.approx(2, rel=0.02)
    np.testing.assert_allclose(data_profile([3, 6, np.inf], [2, 2, 2], [1, 2]), [1 / 3, 2 / 3])


def test_sweep_is_reproducible():
    args = ({"h": himmelblau()}, {"bfgs": lambda: get_solver("bfgs")})
    a, b = (sweep(*args, m=5, budget=Budget(work=500)) for _ in range(2))
    assert a == b and all(r["solved"] for r in a)
