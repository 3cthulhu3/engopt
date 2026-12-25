# Benchmark data

Plain CSV, UTF-8, written by `experiments/phase7/dataset.py` from the problem definitions and the stored results. MIT licence.

| File | One row per | Columns |
| --- | --- | --- |
| `problems.csv` | problem | group, numbers of variables and constraints, class, best known value, one minimizer, number of minimizers, source |
| `runs_unconstrained.csv` | run | `work_to_solve`: evaluations until the gap fell by 1e8 (`inf`: never); `verdict`: of the independent verifier |
| `runs_constrained.csv` | run | `solved`: feasible and within 1e-6 of the known value |
| `runs_engineering.csv` | run | `value` in kg or EUR per metre; `violation` relative to the limits |
| `truss_designs.csv` | local optimum | mass and the ten areas in square inches |
| `starts_engineering.csv` | start and variable | m for the beam (b, h) and the insulation (wool, foam), square inches for the truss |

Work counts evaluations: a function or a gradient counts 1, a Hessian n, a Jacobian the smaller of its two dimensions.
`stop` is what the solver said, not a verdict. Starts are numbered from 0 and shared by all solvers of a problem.

Data status: the truss is a published benchmark. Loads and limits of the beam and all prices of the insulation are assumed.
