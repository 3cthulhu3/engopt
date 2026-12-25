# Known limits

**Scope**
- Small and dense problems, up to a few hundred variables. No sparse linear algebra in the own code.
- Tested on Linux with Python 3.12 and 3.13. A workflow for Windows is included but has never been run.

**Own solvers**
- They were developed on the test problems they are compared on. Use the library adapters for results that matter.
- `barrier` with its default start failed on problem HS100 from 80 of 100 starts. `m0=None` cures it.
- `auglag` ignores bounds in its inner loop and failed on the truss from every start.
- `sqp` with exact Hessians failed from a third of the starts on the truss with displacements as variables.
- `bfgs` scales its first matrix once. That can cost many iterations on stiff quadratics.

**Bounds**
- `truss_lower_bound` and `tree_search` need one load case, and their cost grows steeply with each redundant bar.
- Their proofs hold up to floating-point rounding. No interval arithmetic is used.

**Models**
- See [Engineering cases](cases.md) for each model and its assumed data.
- An optimizer moves to the edge of what the model allows. Add a margin for uncertain data, for example with `engopt.robust`.

**Open**
- The brief asks for a comparison with a separate MPC project. Its code was not available, so the MPC here is a small one of its own.
