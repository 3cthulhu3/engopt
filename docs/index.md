# engopt documentation

| Page | Read it when |
| --- | --- |
| [Getting started](getting-started.md) | you want to state a problem, solve it and check the answer |
| [Choosing a solver](choosing-a-solver.md) | a run fails, or two solvers disagree |
| [Adding a problem](adding-a-problem.md) | you have your own engineering problem |
| [Engineering cases](cases.md) | you want to use or change the beam, truss, insulation or drone models |
| [Theory map](theory-map.md) | you look for a derivation, its code and its experiment |
| [Reproducing the results](reproducing.md) | you want every number again |
| [Known limits](limits.md) | before you rely on anything here |
| [API overview](api.md) | you look for a function |

The research report is [report/main.pdf](../report/main.pdf). The benchmark is available as CSV files in [data](../data/README.md).

## The idea in one paragraph

A solver reports that it has stopped, not that it has found the best design. This package therefore keeps three things apart:
stating a problem (`Problem`), solving it (`get_solver`) and checking the answer (`verify`, `verify_kkt` and the checks of the
engineering cases). The checks share no code with the solvers. "Proven" is written only where a lower bound or convexity supports it.
