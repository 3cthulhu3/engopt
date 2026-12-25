# engopt

Numerical optimization for engineering. State a problem, solve it, then check the answer without trusting the solver.

- **Library:** own educational solvers with full instrumentation, adapters to SciPy and IPOPT, independent verifiers.
- **Engineering cases:** beam and truss sizing, pipe insulation, drone flights, each with a separate physical check and, where possible, a proven bound.
- **Evidence:** 74 statements registered before the runs that could refute them. Failures are reported.
- **Report:** [report/main.pdf](report/main.pdf). **Documentation:** [docs](docs/index.md). **Data:** [data](data/README.md).

The main result: between good solvers there was no difference that matters. A 10 % error in one datum changed the four optimal
values by 10 to 30 %, and in three of the four cases a single modelling decision weighed more. An optimizer moves to the edge of what the model allows, so
an error of the model at that edge can make the "optimal" design unsafe.

> For study, not for construction, purchasing or flight. Many data are placeholders: see [Engineering cases](docs/cases.md).

## Install

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

Python 3.11 or later. The core needs only NumPy and SciPy.

## Use

```python
from engopt import from_functions, get_solver, verify_kkt

p = from_functions("demo", lambda x: (x[0] - 2) ** 2 + x[1] ** 2, [0, 0], g=lambda x: [x[0] ** 2 + x[1] ** 2 - 1])
r = get_solver("scipy-c").solve(p)
v = verify_kkt(p, r.x)
print(r.x, v.kind, v.active, v.multipliers)      # (1, 0), local minimum, ('g1',), a price of 1
```

A message of success is not a verdict:

```python
from engopt import verify
from engopt.problems import himmelblau

p = himmelblau()
r = get_solver("newton", globalize=False).solve(p, [-0.3, -0.9])
print(r.stop)                   # Stop.GRADIENT: the solver is satisfied
print(verify(p, r.x).kind)      # local maximum
```

## Engineering cases

Size a truss and prove that nothing is lighter. Needs `clarabel`, part of the `dev` extras.

```python
from engopt import truss_lower_bound, verify_bound
from engopt.models import ten_bar, truss_problem
from engopt.models.truss import A_MIN, DISPLACEMENT, STRESS
from engopt.verify_structures import check_truss

t = ten_bar()
p = truss_problem(t)                                 # areas in 0.01 m^2, mass in tonnes
r = get_solver("scipy-c").solve(p)
areas, mass = p.meta["area"](r.x), p.meta["mass"](r.x)
print(check_truss(t, areas, STRESS, DISPLACEMENT, A_MIN)["use"])   # separate force-method analysis
b = truss_lower_bound(t, mass, STRESS, DISPLACEMENT, A_MIN)
print(mass, verify_bound(t, b.certificate))          # 2295.56 kg, and no design can be lighter than 2293.4 kg
```

Choose the bars from a list. Needs `highspy`.

```python
from engopt.catalogue import SIZES, tree_search

r = tree_search(t, SIZES, STRESS, DISPLACEMENT)      # SIZES: replace by your own sorted areas in m^2
print(r.mass, r.lower)                               # 2490.56 kg, proven
```

Insulate a pipe, at nominal data and safely for uncertain data.

```python
from dataclasses import replace
from engopt.models import Insulation, insulation_lower_bound, insulation_problem
from engopt.robust import WORST, DataBox, cheapest_safe, interface

c = replace(Insulation(), foam_price=400.0, heat_price=0.08)       # all default prices are placeholders
r = get_solver("scipy-c").solve(insulation_problem(c))
print(r.x[:2] * 100, r.f * 100, insulation_lower_bound(c, r.f * 100).lower)     # mm, EUR per metre, proven bound
worst = DataBox(wool=0.10, foam=0.10, hot=5, air=10).case(c, WORST)             # ranges are assumptions
print(cheapest_safe(c, lambda t1, t2: float(interface(worst, t1, t2))))         # wool and foam in m, cost
```

Plan and fly a drone leg around a no-fly zone. Needs `casadi`.

```python
from engopt.flight_control import EnergyMPC, closed_loop
from engopt.models import Mission, Quadrotor, plan, shortest_around

q, m = Quadrotor(), Mission(goal=(400, 0), zones=((200, 15, 60),))   # vehicle numbers are assumptions
flight = plan(q, m, bends=(-90, 90))                     # one starting path on each side of the zone
best = min(q.leg(shortest_around(m.start, m.goal, m.zones[0], s)) for s in (1, -1))
print(flight.energy, best)                               # joules, and what no calm-air flight can beat
print(closed_loop(EnergyMPC(q, m, horizon=4.0), q, m)["energy"])
```

Differentiate a solution with respect to its data, without solving again.

```python
from engopt.sensitivity import solution_derivative

fun = lambda x, t: ((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2, [], [x[0] ** 2 + x[1] ** 2 - 1])   # nearest point on a circle
print(solution_derivative(fun, [0.6, 0.8], [3.0, 4.0]).dx)
```

## Reproduce

```
python reproduce.py          # every table and figure, about 45 minutes; --all includes three long runs
```

See [Reproducing the results](docs/reproducing.md).

## Licence

MIT, see [LICENSE](LICENSE).
