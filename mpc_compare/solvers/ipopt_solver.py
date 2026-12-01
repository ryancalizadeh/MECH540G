"""IPOPT (through CasADi's nlpsol interface, exact Hessian, MUMPS).

By default, a handful of IPOPT's heuristics are switched off (TEXTBOOK_OPTIONS) so that
IPOPT behaves like the basic primal-dual IP method of Sec. II-B and Proposition 2.
Pass textbook=False to use IPOPT's defaults.
"""
import casadi as ca
import numpy as np

from .common import SolveResult, Timer

# IPOPT features disabled/changed to match the textbook method of the paper.
TEXTBOOK_OPTIONS = {
    # Prop. 2 assumes at least one Newton step per barrier value.  IPOPT's default lets
    # mu drop several times in one iteration when the barrier problem is already solved,
    # which lets a primal-dual warm start skip most of the mu schedule.
    "mu_allow_fast_monotone_decrease": "no",
    # No second-order corrections and no watchdog: plain backtracking, as in Sec. II-B
    # and in the handmade solvers.
    "max_soc": 0,
    "watchdog_shortened_iter_trigger": 0,
    # No automatic NLP rescaling (the handmade solvers see the unscaled problem).
    "nlp_scaling_method": "none",
    # Do not relax the bounds by 1e-8: the iterates stay strictly inside the boxes,
    # which is the property Prop. 3 relies on.
    "bound_relax_factor": 0.0,
    # Do not terminate on the looser 'acceptable' tolerance.
    "acceptable_iter": 0,
}


class IpoptSolver:
    family = "IPM"

    def __init__(self, tol=1e-6, textbook=True, extra_options=None):
        self.tol = tol
        self.textbook = textbook
        self.extra = dict(extra_options or {})
        self.name = "IPOPT" if textbook else "IPOPT (defaults)"
        self._cache = {}

    def _solver(self, ocp, max_iter, warm_duals):
        key = (id(ocp), max_iter, warm_duals)
        if key not in self._cache:
            sym = ocp._sym
            nlp = {"x": sym["z"], "p": sym["p"], "f": sym["J"], "g": sym["g"]}
            ipopt = {
                "tol": self.tol,
                "constr_viol_tol": self.tol,
                "dual_inf_tol": self.tol,
                "compl_inf_tol": self.tol,
                "max_iter": int(max_iter),
                "print_level": 0,
                "sb": "yes",
                "mu_strategy": "monotone",
                "mu_init": 0.1,
                "warm_start_init_point": "yes" if warm_duals else "no",
            }
            if self.textbook:
                ipopt.update(TEXTBOOK_OPTIONS)
            ipopt.update(self.extra)
            opts = {"ipopt": ipopt, "print_time": False, "error_on_fail": False}
            self._cache[key] = ca.nlpsol("ipopt", "ipopt", nlp, opts)
        return self._cache[key]

    def solve(self, ocp, x0, warm=None, max_iter=100):
        warm = warm or ocp.cold_start(x0)
        warm_duals = warm.y is not None and warm.lam is not None
        solver = self._solver(ocp, max_iter, warm_duals)
        args = dict(x0=warm.z, p=x0, lbx=ocp.lb, ubx=ocp.ub, lbg=0.0, ubg=0.0)
        if warm_duals:
            args.update(lam_x0=warm.y, lam_g0=warm.lam)
        with Timer() as timer:
            sol = solver(**args)
        st = solver.stats()
        return SolveResult(
            z=np.asarray(sol["x"]).ravel(),
            lam=np.asarray(sol["lam_g"]).ravel(),
            y=np.asarray(sol["lam_x"]).ravel(),
            iters=int(st["iter_count"]),
            converged=bool(st["success"]),
            time=timer.elapsed,
            status=st["return_status"],
        )
