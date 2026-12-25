# Predictions for Phase 2

Written before the Phase 2 experiments were run. Thresholds are not edited afterwards.
Numbering continues the specification: prediction 5 is the one stated there.

Notation: minimize f(x) subject to g(x) <= 0 and h(x) = 0, multipliers l >= 0 and v.

## P5. Conditioning on the barrier path
Condition number of the Hessian of f - m sum log(-g_i) at its minimizer, m from 1e-2 to 1e-7.
- With some but fewer than n active constraints (HS12: 1 of 2, HS43: 2 of 4) it grows like 1/m.
  Refuted if the log-log slope over the last four decades is outside -1 +- 0.05.
- With n active constraints and independent gradients (HS22: 2 of 2) it stays bounded.
  Refuted if the slope is outside 0 +- 0.05.

## P6. Quadratic penalty
Minimizer x(r) of f + (r/2) |h|^2 on HS7 and HS40 (equalities), r from 1e2 to 1e7.
- The violation falls like 1/r (slope -1 +- 0.05), and r h(x(r)) tends to v (relative 1e-3).
- The Hessian's condition number grows like r (slope 1 +- 0.05).
- The augmented Lagrangian reaches a violation of 1e-8 on both with r never above 1e4.

## P7. Exact penalty threshold
Minimizer of f + r (sum max(0, g) + sum |h|) near the solution, on HS12, HS43 and HS7.
- For r = 1.1 times the largest multiplier it is the constrained minimizer (distance below 1e-5).
- For r = 0.9 times it, it is not (distance above 1e-3).

## P8. Multipliers are sensitivities
On HS12, HS22, HS35, HS43, HS71 and HS100, loosening an active constraint by e changes the
optimal value by -l e. Refuted if the central-difference slope differs from the multiplier by
more than 1e-3 relative on any active constraint.

## P9. SQP
- P9a: with exact Hessians, the ratio e(k+1)/e(k)^2 stays below one constant per problem over the
  last steps before the rounding floor, on HS7, HS12, HS43, HS71, HS100. Refuted if the last usable
  ratio is more than 100 times the median of the earlier ones with e(k) < 0.1.
- P9b: on Maratos' problem, from 100 points on the constraint near the solution, SQP without the
  second-order correction needs at least 1.5 times the iterations (median) of SQP with it.

## P10. Infeasible problems
From 100 starts each:
- own SQP reports "infeasible" in at least 95 runs on each of three infeasible problems
  (two half-spaces; disc and half-plane; two disjoint discs);
- the same message also appears on a problem that has feasible points, when the start lies in the
  basin of a local minimum of the violation. This shows that the message is a local statement.

## Gate for Phase 2
- G1: on 300 random convex QPs (about a third infeasible), own active-set and own interior-point
  solver agree with CVXPY/Clarabel on feasibility in every case and on the optimal value to 1e-6
  relative. Every infeasibility claim of the active-set solver carries a certificate that the
  verifier confirms.
- G2: from the standard starts, own SQP reaches the known optimum (violation below 1e-6, value
  within 1e-6 relative) on every constrained test problem except HS13, whose solution has no
  multipliers. HS13 is reported, whatever happens.
- G3: from 100 shared perturbed starts per problem, own SQP is not significantly less reliable than
  SciPy SLSQP or IPOPT: exact paired test, Holm correction over all comparisons, level 5 %.
- G4: P10's first part holds.
- G5: P5 to P9 have been run and reported, whatever the outcome.
