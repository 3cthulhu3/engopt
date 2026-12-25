# Theory map

Derivations are in [the report](../report/main.pdf). Each module has code, tests and an experiment that could have contradicted it.

| Module | Subject | Code | Tests | Experiment |
| --- | --- | --- | --- | --- |
| T1 | Conditioning, Cholesky | `linalg` | `test_linalg_linesearch.py` | phase 1: `solve_error` |
| T2 | Convexity, duality | `verify_kkt`, `solvers.qp` | `test_constrained.py`, `test_qp.py` | phase 1: `p1`; phase 2: `qps` |
| T3 | Optimality conditions, KKT | `verify`, `verify_kkt` | `test_verify_bench.py`, `test_constrained.py` | phase 2: `p8`, `p10` |
| T4 | Derivatives | `derivatives`, `autodiff` | `test_derivatives.py` | phase 1: `p3`, `noise` |
| T5 | Descent methods, line search | `linesearch`, `solvers.first_order` | `test_solvers.py` | phase 1: `p1`, `p2` |
| T6 | Newton, quasi-Newton, trust region | `solvers.second_order` | `test_solvers.py` | phase 1: `orders`; phase 7: `n1` |
| T7 | Penalty, barrier, SQP, active sets | `solvers.constrained`, `solvers.qp` | `test_constrained.py` | phase 2: `p5` to `p9` |
| T8 | Interior points, restoration | `solvers.qp`, `solvers.constrained` | `test_qp.py` | phase 2: `p10`, `qps` |
| T9 | Optimal control, MPC | `optimal_control`, `flight_control` | `test_drone.py` | phase 5: `d1` to `d12` |
| T10 | Hottest case of the insulation | `robust` | `test_robust.py` | phase 6: `f1` |
| T11 | Derivatives of optimal solutions | `sensitivity`, `learning` | `test_learning.py` | phase 6: `l1`, `l3` |
| | Bounds for trusses | `global_truss`, `verify_bound`, `catalogue` | `test_structures.py`, `test_catalogue.py` | phase 3: `t6`; phase 6: `e1` |
| | Units and elasticities | | `test_release.py` | phase 7: `n4` |
