from .base import EducationalSolverWarning, ProblemMismatch, Solver
from .first_order import ConjugateGradient, GradientDescent, SteepestDescent
from .constrained import SQP, AugmentedLagrangian, LogBarrier
from .qp import ActiveSetQP, InteriorPointQP, dual_active_set, primal_dual, quadratic_program
from .scipy_adapter import SciPy
from .scipy_constrained import IPOPT, SciPyConstrained
from .second_order import BFGS, LBFGS, SR1, Newton, TrustRegionNewton, trust_region_step

SOLVERS = {
    "gd": GradientDescent, "sd": SteepestDescent, "cg": ConjugateGradient, "newton": Newton,
    "bfgs": BFGS, "lbfgs": LBFGS, "sr1": SR1, "tr-newton": TrustRegionNewton, "scipy": SciPy,
    "qp-active": ActiveSetQP, "qp-interior": InteriorPointQP, "auglag": AugmentedLagrangian, "barrier": LogBarrier,
    "sqp": SQP, "scipy-c": SciPyConstrained, "ipopt": IPOPT,
}


def get_solver(key: str, **options) -> Solver:
    try:
        return SOLVERS[key](**options)
    except KeyError:
        raise KeyError(f"unknown solver {key!r}; available: {', '.join(SOLVERS)}") from None


__all__ = ["SOLVERS", "get_solver", "Solver", "ProblemMismatch", "EducationalSolverWarning",
           "GradientDescent", "SteepestDescent", "ConjugateGradient", "Newton", "BFGS", "LBFGS",
           "SR1", "TrustRegionNewton", "trust_region_step", "SciPy",
           "ActiveSetQP", "InteriorPointQP", "dual_active_set", "primal_dual", "quadratic_program", "AugmentedLagrangian",
           "LogBarrier", "SQP", "SciPyConstrained", "IPOPT"]
