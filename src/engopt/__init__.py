"""engopt: state a problem, solve it, then check the answer without trusting the solver."""

from .problem import Problem, ProblemClass, Reference, Scaling, from_functions
from .record import Budget, RunRecord, Stop
from .solvers import SOLVERS, get_solver
from .global_truss import truss_lower_bound
from .verify import VerificationReport, verify
from .verify_bound import verify_bound
from .verify_kkt import KKTReport, verify_infeasibility, verify_kkt

__version__ = "1.0.0"
__all__ = ["Problem", "ProblemClass", "Reference", "Scaling", "Budget", "RunRecord", "Stop",
           "SOLVERS", "get_solver", "verify", "VerificationReport", "from_functions",
           "verify_kkt", "KKTReport", "verify_infeasibility", "truss_lower_bound", "verify_bound", "__version__"]
