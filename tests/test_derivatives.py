import dataclasses

import numpy as np
import pytest
import sympy as sp

from engopt.derivatives import DerivativeError, check_derivatives, difference_gradient
from engopt.problems import REGISTRY, beale, extended_rosenbrock, get_problem, himmelblau, powell_singular


@pytest.mark.parametrize("key", REGISTRY)
def test_coded_derivatives(key):
    assert check_derivatives(get_problem(key)).ok


@pytest.mark.parametrize("p", [beale(), himmelblau(), powell_singular(), extended_rosenbrock(2)], ids=lambda p: p.name)
def test_against_symbolic(p):
    """Second, independent route: SymPy differentiates the very same Python expression."""
    s = sp.symbols(f"x:{p.n}", real=True)
    f = p.f(np.array(s, dtype=object))
    G = sp.lambdify(s, [sp.diff(f, a) for a in s])
    H = sp.lambdify(s, sp.hessian(f, s).tolist())
    for x in np.random.default_rng(3).uniform(-3, 3, (20, p.n)):
        np.testing.assert_allclose(p.grad(x), np.array(G(*x), float), rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(p.hess(x), np.array(H(*x), float), rtol=1e-10, atol=1e-8)


def test_checker_finds_planted_errors():
    p = extended_rosenbrock(4)

    def bad_grad(x):
        g = p.grad(x)
        g[2] *= 1.001
        return g
    with pytest.raises(DerivativeError):
        check_derivatives(dataclasses.replace(p, grad=bad_grad))
    with pytest.raises(DerivativeError):
        check_derivatives(dataclasses.replace(p, hess=lambda x: np.triu(p.hess(x))))


def test_complex_step_reaches_rounding_level():
    p = extended_rosenbrock(2)
    g = difference_gradient(p.f, p.x0, "complex")
    np.testing.assert_allclose(g, p.grad(p.x0), rtol=1e-15)


@pytest.mark.parametrize("method,order", [("forward", 1), ("central", 2)])
def test_truncation_order(method, order):
    f, x, d = (lambda x: np.exp(x[0])), np.array([0.3]), np.exp(0.3)
    e = [abs(difference_gradient(f, x, method, h)[0] - d) for h in (1e-2, 1e-3)]
    assert np.log10(e[0] / e[1]) == pytest.approx(order, abs=0.05)
