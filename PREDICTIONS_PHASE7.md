# Predictions for Phase 7: full benchmark, sensitivity, release

Written before any Phase 7 code. Thresholds are not edited afterwards.
Known in advance: all results of Phases 1 to 6. In particular the solver counts for the truss (85, 84, 69 and 18
of 100 at the best design for SLSQP, IPOPT, own SQP and trust-constr) and for the insulation.

## Open items from the specification
- N1 (prediction 4 of the specification, never run): on a quadratic with condition number 1e4 and on the chained
  Rosenbrock function, own L-BFGS needs at least as many iterations as own BFGS at every dimension from 30 to
  1000 (medians), but is faster at 1000. Time: median of 30 repeats on one thread. Refuted for a function if
  BFGS is still faster at 1000.
- N2 (numerical precision): with f and its gradient evaluated in 32 bits, own BFGS reaches the usual gradient
  tolerance of 1e-8 from fewer than 5 of 100 starts on Rosenbrock's function, against at least 95 in 64 bits.
  The median error of the minimizer is still below 1e-2.

## Full benchmark on the engineering cases
Beam with self-weight, beam with the buckling formula, truss, truss with loads 150/50, insulation. 100 shared
starts, equal budget, seven solvers (own SQP with exact and BFGS Hessian, own augmented Lagrangian, own barrier,
SLSQP, trust-constr, IPOPT). A run counts as solved if its design is feasible (1e-6) and has the
value of a verified local minimum (1e-5).
- N3: SLSQP and IPOPT solve at least 95 of 100 on each problem. At least one of the own solvers falls
  below 80 on at least one problem.

## Sensitivity
Elasticity: per cent change of the optimal value for one per cent more of a datum.
- N4: dimensional analysis fixes sums of the elasticities (kilogram, metre, second; euro for the insulation).
  The measured elasticities of beam, truss, insulation (euro only) and drone leg obey them to 1e-5. A violation
  would show a hidden unit in a model.
- N5: in each of the four cases an error of 10 % in the most influential datum changes the optimal value more
  than the choice between the best and the second local optimum does.

## Evaluation of libraries
- N6: Pyomo, CVXPY and the direct HiGHS interface find the same optimum of 20 orienteering missions. Pyomo needs at least
  five times as long as direct arrays to build the model. For one gradient, JAX in its default precision is off by more than
  1e-9 relative, in 64 bits by less than 1e-12, like CasADi and the own differentiation.

## Rebuild
- N7: one command rebuilds every result, table and figure in a new environment with another Python version. All
  verdicts are the same, and all numbers except times and the work of long runs agree to 1e-6 relative.

## Gate for Phase 7
- G1: N7 has been tried with everything included, also the hour-long runs. Deviations are listed.
- G2: the tests pass in both environments, and every code block of the documentation runs.
- G3: every table states where its data come from; assumed data are marked in the final summary.
- G4: N1 to N7 have been run and reported, whatever the outcome.
