# Adding a problem

A new case needs a model, a start, and a check that does not use the model's own code. Nothing in the core changes.

## 1. Model

```python
from dataclasses import dataclass, replace

import numpy as np
from engopt import ProblemClass, from_functions, get_solver, verify_kkt


@dataclass(frozen=True)
class Column:
    """Lightest hollow round column under a central load. SI units."""
    load: float = 50e3
    length: float = 3.0
    E: float = 210e9
    stress: float = 160e6
    density: float = 7850.0
    safety: float = 2.0             # against Euler buckling, pinned ends

    def mass(self, d, t): return self.density * np.pi * d * t * self.length          # thin wall
    def squash(self, d, t): return self.load / (np.pi * d * t) / self.stress
    def buckling(self, d, t): return self.safety * self.load * self.length**2 * 8 / (np.pi**3 * self.E * d**3 * t)


def column_problem(c=Column()):
    """Variables: diameter in 0.1 m, wall in 1 mm. Every constraint is divided by its limit."""
    si = lambda x: (x[0] * 0.1, x[1] * 1e-3)
    return from_functions("column", lambda x: c.mass(*si(x)), [1.0, 4.0], ProblemClass.NLP,
                          g=lambda x: [c.squash(*si(x)) - 1, c.buckling(*si(x)) - 1, x[0] * 0.1 / (50 * x[1] * 1e-3) - 1],
                          lower=np.array([0.2, 1.0]), meta=dict(case_study=True))
```

Rules that saved time in this project:

- Divide variables and constraints by typical values.
- Let the data class accept arrays and jets: use `**` and NumPy functions, no `if` on variables.
- Set `meta=dict(case_study=True)`, so that educational solvers warn.

## 2. Solve and check the conditions

```python
p = column_problem()
r = get_solver("scipy-c").solve(p)
v = verify_kkt(p, r.x)
print(r.x, r.f, v.kind, v.active)
assert v.kind == "local minimum"
```

## 3. Check the physics separately

Evaluate the design with another method: the exact ring section instead of the thin wall, a finite-element model, a hand formula.

```python
d, t = r.x[0] * 0.1, r.x[1] * 1e-3
c = Column()
I = np.pi / 64 * ((d + t) ** 4 - (d - t) ** 4)              # exact, d is the mean diameter
print("buckling safety", np.pi**2 * c.E * I / c.length**2 / c.load)
```

## 4. Test for hidden units

The elasticities of the optimum must add up to its dimension. For the kilogram: load, `E`, stress and density each carry one.
The fixed lower bounds have a unit too, but they are not active here.

```python
def best(**change):
    return get_solver("sqp", gtol=1e-11).solve(column_problem(replace(c, **change))).f

def elasticity(name, h=1e-3):
    v = getattr(c, name)
    return (np.log(best(**{name: v * (1 + h)})) - np.log(best(**{name: v * (1 - h)}))) / (np.log1p(h) - np.log1p(-h))

print(sum(elasticity(k) for k in ("load", "E", "stress", "density")))       # 1.0000: one kilogram
```

## 5. Say what is proven

Look for a convex form (logarithms help with products), a relaxation or a monotone bound. Without one, write "best of n starts".
