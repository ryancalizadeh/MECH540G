from .common import SolveResult
from .ipm import HandmadeIPM
from .sqp import HandmadeSQP
from .ipopt_solver import IpoptSolver, TEXTBOOK_OPTIONS
from .opensqp_solver import OpenSQPSolver


def default_solvers(tol=1e-6):
    """The four solvers compared in the paper, in plotting order."""
    return [IpoptSolver(tol=tol), HandmadeIPM(tol=tol), OpenSQPSolver(tol=tol), HandmadeSQP(tol=tol)]
