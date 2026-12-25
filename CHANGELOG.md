# Changelog

## 1.0.1, 25 December 2026

- **Fixed:** the Wolfe line search could fail close to a minimum, where every change of the objective is below its rounding noise.
  A trial step far beyond the minimum passed the decrease test by a lucky last bit, and the search then looked on the wrong side.
  On processors with AVX-512, `auglag` therefore reached the solution of problem HS12 but stopped at its iteration limit. A search
  that fails in this way is now repeated with the slope alone.
- **Effect on the results:** `results/` and the report still come from 1.0.0. The experiments of Phases 1 and 2 and the comparison
  of solvers in Phase 7 (N3) were repeated with both versions on one computer. All verdicts are the same.
- The automatic tests finish on every system and name the test that failed.

## 1.0.0, 24 December 2026

- First release.
