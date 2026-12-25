# Choosing a solver

## Start here

| Problem | First choice | If it fails |
| --- | --- | --- |
| Smooth, no constraints, up to some hundred variables | `scipy` with `method="BFGS"` | `lbfgs`, then check the gradient with `check_derivatives` |
| Smooth, no constraints, many variables | `scipy` with `method="L-BFGS-B"` | rescale the variables |
| Smooth with constraints | `scipy-c` (SLSQP) | `ipopt` |
| Same, but many variables or equality constraints | `ipopt` | another start, other scaling |
| Convex quadratic | `qp-active` | `qp-interior` |
| Choices from a list | `catalogue.tree_search` for trusses; HiGHS or CVXPY otherwise | a tighter formulation |

`scipy`, `scipy-c` and `ipopt` are production solvers. All others are educational and warn when used on an engineering case.

## All solvers

| Key | Method | Options worth knowing |
| --- | --- | --- |
| `gd` | Gradient descent | `step="fixed"` or `"backtracking"` |
| `sd` | Steepest descent, exact line search | `metric` sets the norm |
| `cg` | Nonlinear conjugate gradients | `variant="PR+"` or `"FR"` |
| `newton` | Newton with modified Cholesky | `globalize=False` for the textbook iteration |
| `bfgs`, `lbfgs` | Quasi-Newton | `scale_first`, `trial`, `memory` |
| `sr1`, `tr-newton` | Trust region | `radius` |
| `scipy` | SciPy, production | `method` |
| `sqp` | SQP with restoration | `hessian="exact"` or `"bfgs"`, `correction` |
| `auglag` | Augmented Lagrangian | `update=False` gives the quadratic penalty method |
| `barrier` | Log barrier, inequalities only | `m0=None` balances the first step and is safer than the default |
| `qp-active`, `qp-interior` | Convex QPs from `quadratic_program` | |
| `scipy-c`, `ipopt` | SciPy and IPOPT with constraints, production | `method="SLSQP"` or `"trust-constr"` |

## What the messages mean

| `r.stop` | Meaning | Not a proof of |
| --- | --- | --- |
| `GRADIENT`, `KKT` | first-order conditions hold to the tolerance | a minimum |
| `INFEASIBLE` | the violation cannot be reduced from here | an empty feasible set, unless the constraints are convex |
| `LINE_SEARCH`, `SMALL_STEP` | no progress at rounding level | failure: check the point |
| `BUDGET`, `MAX_ITER` | the limit was reached | anything |

## What the benchmark showed

- On five engineering problems with 100 starts each, SLSQP and IPOPT solved every run.
- BFGS and L-BFGS differ in memory and in scaling. From some hundred variables L-BFGS is much faster.
- Exact Hessians did not make the own SQP more reliable.
- The own augmented Lagrangian ignores bounds inside its inner loop. Do not use it where a negative variable has no meaning.

These are few and small problems. Do not carry the ranking over to others.
