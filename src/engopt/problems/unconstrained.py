"""Test functions with known answers. Each f accepts complex input."""

from __future__ import annotations

import numpy as np

from ..problem import Problem, ProblemClass, Reference


def quadratic(n=10, kappa=100.0, seed=0, rotate=True) -> Problem:
    """x'Ax/2 with eigenvalues log-spaced in [1, kappa]. Isolates ill-conditioning."""
    ev = np.logspace(0, np.log10(kappa), n) if n > 1 else np.array([1.0])
    if rotate:
        Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
        A = (Q * ev) @ Q.T
        A = (A + A.T) / 2
    else:
        A = np.diag(ev)
    return Problem(f"quadratic k={kappa:g}", n, lambda x: 0.5 * (x @ A @ x), ProblemClass.CONVEX_QP,
                   np.ones(n), lambda x: A @ x, lambda x: A, start_box=(-1, 1),
                   reference=Reference(0.0, ((0.0,) * n,), "exact"),
                   smoothness=float(ev[-1]), strong_convexity=float(ev[0]), meta={"A": A})


def worst_case_quadratic(kappa) -> Problem:
    """Diagonal quadratic with the start for which exact line search attains Kantorovich's bound."""
    p = quadratic(2, kappa, rotate=False)
    return Problem(p.name + " worst start", 2, p.f, p.problem_class, np.array([kappa, 1.0]), p.grad, p.hess,
                   reference=p.reference, smoothness=p.smoothness, strong_convexity=p.strong_convexity, meta=p.meta)


def extended_rosenbrock(n=2) -> Problem:
    """Sum over pairs of 100 (x2 - x1^2)^2 + (1 - x1)^2: curved valley, unique minimizer (1,...,1)."""
    if n % 2:
        raise ValueError("n must be even")

    def f(x):
        a, b = x[::2], x[1::2]
        return np.sum(100 * (b - a * a) ** 2 + (1 - a) ** 2)

    def grad(x):
        a, b = x[::2], x[1::2]
        g = np.empty(n)
        g[::2] = -400 * a * (b - a * a) - 2 * (1 - a)
        g[1::2] = 200 * (b - a * a)
        return g

    def hess(x):
        a, b = x[::2], x[1::2]
        H, i = np.zeros((n, n)), np.arange(0, n, 2)
        H[i, i] = 1200 * a * a - 400 * b + 2
        H[i + 1, i + 1] = 200
        H[i, i + 1] = H[i + 1, i] = -400 * a
        return H
    return Problem(f"Rosenbrock n={n}", n, f, ProblemClass.NLP, np.tile([-1.2, 1.0], n // 2), grad, hess,
                   reference=Reference(0.0, ((1.0,) * n,), "exact, sum of squares"))


def beale() -> Problem:
    """Flat regions and uneven scaling. Minimizer (3, 1/2); f also levels off far from it."""
    c = (1.5, 2.25, 2.625)

    def f(x):
        return sum((ci - x[0] * (1 - x[1] ** (i + 1))) ** 2 for i, ci in enumerate(c))

    def grad(x):
        g = np.zeros(2)
        for i, ci in enumerate(c, 1):
            r = ci - x[0] * (1 - x[1] ** i)
            g += 2 * r * np.array([-(1 - x[1] ** i), i * x[0] * x[1] ** (i - 1)])
        return g

    def hess(x):
        H = np.zeros((2, 2))
        for i, ci in enumerate(c, 1):
            r = ci - x[0] * (1 - x[1] ** i)
            J = np.array([-(1 - x[1] ** i), i * x[0] * x[1] ** (i - 1)])
            off = i * x[1] ** (i - 1)
            d2 = i * (i - 1) * x[0] * x[1] ** (i - 2) if i > 1 else 0.0
            H += 2 * np.outer(J, J) + 2 * r * np.array([[0, off], [off, d2]])
        return H
    return Problem("Beale", 2, f, ProblemClass.NLP, np.array([1.0, 1.0]), grad, hess, start_box=(-4, 4),
                   reference=Reference(0.0, ((3.0, 0.5),), "exact, sum of squares"))


def himmelblau() -> Problem:
    """Four global minima with f = 0, four saddles and one local maximum."""
    def f(x):
        return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2

    def grad(x):
        a, b = x[0] ** 2 + x[1] - 11, x[0] + x[1] ** 2 - 7
        return np.array([4 * x[0] * a + 2 * b, 2 * a + 4 * x[1] * b])

    def hess(x):
        o = 4 * (x[0] + x[1])
        return np.array([[12 * x[0] ** 2 + 4 * x[1] - 42, o], [o, 12 * x[1] ** 2 + 4 * x[0] - 26]])
    mins = ((3.0, 2.0), (-2.805118086952745, 3.131312518250573),
            (-3.779310253377747, -3.283185991286170), (3.584428340330492, -1.848126526964404))
    return Problem("Himmelblau", 2, f, ProblemClass.NLP, np.array([0.5, 0.5]), grad, hess, start_box=(-5, 5),
                   reference=Reference(0.0, mins, "exact, sum of squares", unique=False))


def powell_singular() -> Problem:
    """Hessian has two zero eigenvalues at the minimizer 0, so Newton loses its quadratic rate."""
    def f(x):
        a, b, c, d = x
        return (a + 10 * b) ** 2 + 5 * (c - d) ** 2 + (b - 2 * c) ** 4 + 10 * (a - d) ** 4

    def grad(x):
        a, b, c, d = x
        p, q, r, s = a + 10 * b, c - d, b - 2 * c, a - d
        return np.array([2 * p + 40 * s**3, 20 * p + 4 * r**3, 10 * q - 8 * r**3, -10 * q - 40 * s**3])

    def hess(x):
        a, b, c, d = x
        r, s = 12 * (b - 2 * c) ** 2, 120 * (a - d) ** 2
        return np.array([[2 + s, 20, 0, -s], [20, 200 + r, -2 * r, 0],
                         [0, -2 * r, 10 + 4 * r, -10], [-s, 0, -10, 10 + s]], float)
    return Problem("Powell singular", 4, f, ProblemClass.CONVEX_NLP, np.array([3.0, -1.0, 0.0, 1.0]), grad, hess,
                   start_box=(-4, 4), reference=Reference(0.0, ((0.0,) * 4,), "exact, sum of even powers"))


def rastrigin(n=2) -> Problem:
    """Regular grid of local minima around the global one at 0."""
    w = 2 * np.pi
    return Problem(f"Rastrigin n={n}", n, lambda x: 10 * n + np.sum(x * x - 10 * np.cos(w * x)), ProblemClass.NLP,
                   np.full(n, 0.7), lambda x: 2 * x + 10 * w * np.sin(w * x),
                   lambda x: np.diag(2 + 10 * w * w * np.cos(w * x)), start_box=(-5.12, 5.12),
                   reference=Reference(0.0, ((0.0,) * n,), "exact"))


REGISTRY = {
    "quadratic-1e2": lambda: quadratic(10, 1e2), "quadratic-1e4": lambda: quadratic(10, 1e4),
    "rosenbrock-2": lambda: extended_rosenbrock(2), "rosenbrock-10": lambda: extended_rosenbrock(10),
    "beale": beale, "powell": powell_singular, "himmelblau": himmelblau, "rastrigin": rastrigin,
}


def get_problem(key: str) -> Problem:
    return REGISTRY[key]()
