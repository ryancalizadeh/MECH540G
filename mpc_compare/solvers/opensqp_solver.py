"""OpenSQP (modOpt, LSDO lab) applied to the cart-pole NLP.

OpenSQP is a quasi-Newton SQP method: damped BFGS Hessian, dense QP subproblems solved
with quadprog (Goldfarb-Idnani), augmented-Lagrangian merit function with a Wolfe line
search (falling back to an l1 line search), and an elastic mode for infeasible QPs.

Sign conventions: OpenSQP writes constraints as c_e(x) = 0, c_i(x) >= 0 with Lagrangian
L = f - pi^T c.  Hence lam = -pi_eq, nu_lb = pi_lb, nu_ub = pi_ub.
"""
import numpy as np

from .common import SolveResult, Timer, make_positive_definite


class OpenSQPSolver:
    family = "SQP"

    def __init__(self, tol=1e-6, tol_factor=1e-2, exact_init_hessian=True, **options):
        # OpenSQP scales its optimality tolerance by (1 + ||pi||_inf), and the multipliers
        # of this OCP are O(100-1000) (large LQR terminal cost).  tol_factor = 1e-2 makes
        # its final KKT residual comparable to the other solvers' (<= ~1e-6).
        self.tol = tol * tol_factor
        self.exact_init_hessian = exact_init_hessian
        self.options = options
        self.name = "OpenSQP" if exact_init_hessian else "OpenSQP (B0 = I)"

    def solve(self, ocp, x0, warm=None, max_iter=100):
        from modopt import OpenSQP, ProblemLite

        warm = warm or ocp.cold_start(x0)
        z0 = np.clip(np.asarray(warm.z, float), ocp.lb, ocp.ub)
        lam0 = np.zeros(ocp.ng) if warm.lam is None else np.asarray(warm.lam, float)
        if not (np.all(np.isfinite(lam0)) and (warm.y is None or np.all(np.isfinite(warm.y)))):
            # a previous OpenSQP failure can leave non-finite multipliers: drop the dual warm start
            from ..ocp import WarmStart
            warm = WarmStart(z=warm.z)
            lam0 = np.zeros(ocp.ng)

        prob = ProblemLite(
            z0, name="cartpole",
            obj=lambda z: ocp.objective(z, x0),
            grad=lambda z: ocp.gradient(z, x0),
            con=lambda z: ocp.constraints(z, x0),
            jac=lambda z: ocp.jacobian(z, x0),
            xl=ocp.lb, xu=ocp.ub,
            cl=np.zeros(ocp.ng), cu=np.zeros(ocp.ng),
        )
        opts = dict(maxiter=int(max_iter), opt_tol=self.tol, feas_tol=self.tol,
                    turn_off_outputs=True)
        opts.update(self.options)
        if warm.y is not None and warm.lam is not None:
            y = np.asarray(warm.y, float)
            opts["init_multipliers"] = {
                "cl": -lam0, "cu": np.zeros(ocp.ng),
                "xl": np.maximum(-y, 0.0), "xu": np.maximum(y, 0.0),
            }
        if self.exact_init_hessian:
            # Initial BFGS matrix = (damped) exact Hessian of the Lagrangian at the start point.
            # Fallbacks (huge multipliers after an infeasible OCP): cost Hessian, then identity.
            B0 = np.eye(ocp.nz)
            for lam_h in (lam0, np.zeros(ocp.ng)):
                try:
                    B0, _, _ = make_positive_definite(ocp.hessian(z0, x0, lam_h))
                    break
                except np.linalg.LinAlgError:
                    continue
            opts["bfgs_init_lag_hess"] = 0.5 * (B0 + B0.T)

        with Timer() as timer:
            opt = OpenSQP(prob, **opts)
            try:
                opt.solve()
                r = opt.results
            except Exception as exc:  # noqa: BLE001
                # OpenSQP 0.4.0 can crash inside its elastic mode when the HiGHS elastic QP
                # fails (infeasible OCP).  Return its last accepted iterate instead.
                last = getattr(opt, "out_dict", None) or {}
                r = {
                    "x": last.get("x", z0), "pi": last.get("lag_mult"),
                    "niter": last.get("major", 0), "success": False,
                    "exit_msg": f"crashed: {type(exc).__name__}: {exc}",
                }

        z = np.asarray(r["x"], float)
        pi = r["pi"]
        lam = np.zeros(ocp.ng)
        y = np.zeros(ocp.nz)
        if pi is not None:
            pi = np.asarray(pi, float)
            il = np.flatnonzero(np.isfinite(ocp.lb))
            iu = np.flatnonzero(np.isfinite(ocp.ub))
            lam = -pi[:ocp.ng]
            y[il] -= pi[ocp.ng:ocp.ng + il.size]
            y[iu] += pi[ocp.ng + il.size:ocp.ng + il.size + iu.size]
        return SolveResult(
            z=z, lam=lam, y=y, iters=int(r["niter"]), converged=bool(r["success"]),
            time=timer.elapsed, status=r["exit_msg"],
        )
