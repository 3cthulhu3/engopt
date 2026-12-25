# Predictions for Phase 1

Written before the experiments were run. Thresholds are not edited afterwards;
outcomes go to `results/phase1/` and to the report.

"Gap" means f(x) - f*. All experiments are deterministic given the stored seed.

## P1. Steepest descent on a quadratic
With exact line search, a quadratic of condition number k and the worst start,
the gap shrinks by r = ((k-1)/(k+1))^2 per step.
- Refuted if the measured per-step rate differs from r by more than 1e-8 (relative)
  for any k in {10, 1e2, 1e3, 1e4, 1e6}.
- Also refuted if, from any of 100 random starts per k (n = 20), a single step
  shrinks the gap by less than r promises, beyond a relative 1e-10.

## P2. Rescaling the variables
Variables are replaced by x = S z, S = diag(10^(-s/2) ... 10^(s/2)).
- Newton: the number of iterations to reduce the gap by 1e-10 is the same for
  s = 0, 2, 4 from starts where every iterate has a positive definite Hessian.
  Refuted if it changes. For s = 6, 8 rounding may change it (not a refutation).
- Gradient descent with backtracking needs at least 10 times more iterations at
  s = 2 than at s = 0 on a well-conditioned quadratic. Refuted otherwise.
- P2b: where the Hessian is indefinite on the way, adding a multiple of the identity
  breaks the invariance, so Newton's count changes for at least one start.

## P3. Finite-difference error
Over 100 random points on each of 4 functions, with u = 2.2e-16:
- forward: median best step within a factor 100 of u^(1/2), median best relative
  error within a factor 100 of u^(1/2);
- central: same with step u^(1/3) and error u^(2/3).
Refuted if any of these fails on any function.

## Further checks (convergence theory)
- A1: pure Newton on Powell's singular function converges linearly with ratio 2/3
  (tolerance 0.01), not quadratically.
- A2: Newton on Rosenbrock shows order at least 1.8 in its last usable steps, and
  BFGS step ratios e(k+1)/e(k) fall below 0.1 before the rounding floor.
- A3: gradient descent with gradient errors of norm at most d stalls at
  a distance from the minimizer of at most d/mu, and the floor scales with d
  (log-log slope 0.9 to 1.1).
- A4: the forward error of a Cholesky solve grows in proportion to the condition
  number (log-log slope 0.8 to 1.2), in 32- and 64-bit, for errors below 0.1.

## Gate for Phase 1
- G1: on problems with a unique minimizer, whenever own BFGS, own Newton and SciPy
  BFGS all end at a verified minimum from the same start, the minimizers agree to
  1e-6 (infinity norm, relative to 1 + |x|).
- G2: the reliability of own BFGS and own Newton is not below SciPy's counterpart
  beyond overlapping 95 % Wilson intervals, on every test problem.
- G3: P1, P2 and P3 have been run and reported, whatever the outcome.
