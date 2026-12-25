# Getting started

## State a problem

Write the functions with ordinary arithmetic and NumPy's `exp`, `log`, `sin`, `cos`. Derivatives are generated.
Constraints have the form `g(x) <= 0` and `h(x) = 0`.

```python
import numpy as np
from engopt import from_functions, get_solver, verify_kkt

# lightest open cylindrical tank for one cubic metre, at most 0.8 radii high
def area(x):
    r, h = x
    return np.pi * r**2 + 2 * np.pi * r * h

p = from_functions("tank", area, [0.7, 0.7],
                   g=lambda x: [x[1] / (0.8 * x[0]) - 1],
                   h=lambda x: [np.pi * x[0] ** 2 * x[1] - 1],
                   lower=np.array([0.1, 0.1]))
```

## Solve it

```python
r = get_solver("scipy-c").solve(p)          # SLSQP
print(r.x, r.f, r.stop, r.violation)
```

`r.stop` says why the solver stopped. It is not a verdict.

## Check it

```python
v = verify_kkt(p, r.x)
print(v.kind)                               # local minimum
print(v.global_claim)                       # what may be said about the whole feasible set
print(dict(zip(v.active, v.multipliers)))   # active constraints and their prices
```

A multiplier is the price of a constraint: the drop of the optimal value per unit of slack added to it, for small changes.

## Try other starts

```python
rng = np.random.default_rng(0)
runs = [get_solver("scipy-c").solve(p, x) for x in rng.uniform(0.2, 2, (20, 2))]
good = [r.f for r in runs if r.violation < 1e-6]
print(len(good), min(good), max(good))      # different values would mean several local optima
```

## Look at a run

```python
from engopt.plots import convergence
from engopt.problems import himmelblau

q = himmelblau()
ax = convergence([get_solver(k).solve(q, [0.0, 0.0]) for k in ("gd", "cg", "bfgs")], reference=0.0)
ax.figure.savefig("convergence.png")
```

## Scale

Keep variables and constraints between about 0.1 and 10. In raw SI units SLSQP solved the ten-bar truss from none of 100 starts,
in scaled units from all. `p.rescaled(scale, shift)` returns the same problem in new variables.
