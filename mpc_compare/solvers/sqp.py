"""Handmade SQP method of Sec. II-C.

* QP subproblem (Eq. sqp_qp) with the exact Hessian of the Lagrangian, damped
  (H + delta*I) only if it is not positive definite on the null space of the
  linearized dynamics and the active bounds (inertia correction inside the QP solver).
* QP solved by a warm-started primal-dual active-set method (see qp.py); the active set
  is carried over between SQP iterations and initialized from the warm-start multipliers.
* Step length from a backtracking (Armijo) line search on the exact l1 penalty
  phi_rho(z) = J(z) + rho (||g(z)||_1 + ||max(c(z), 0)||_1),  rho > ||(lam, nu)||_inf.
* Multiplier update of Eq. (sqp_update).
* Terminates when the KKT residual (Eq. kkt) is below `tol`.

max_time (optional, seconds): wall-time budget.  The solver returns the last iterate that was
complete when the budget ran out; an iteration that finishes after the deadline is discarded.
"""
import time

import numpy as np

from .common import SolveResult, Timer
from .qp import solve_qp


def _l1_infeas(g, z, lb, ub):
    viol = np.maximum(0.0, np.maximum(z - ub, lb - z))
    return np.sum(np.abs(g)) + np.sum(viol)


class HandmadeSQP:
    family = "SQP"

    def __init__(self, tol=1e-6, eta=1e-4, rho0=1.0, rho_margin=1.0, ls_max=30,
                 alpha_min=1e-8, qp="pdas", hessian="exact"):
        """qp='pdas' (default): warm-started primal-dual active-set QP solver.
        qp='quadprog': Goldfarb-Idnani for every QP (classical active-set method, one
        constraint change at a time); info['qp_as_changes'] counts its bound changes.
        hessian='exact' (default) or 'gauss-newton' (Hessian of the cost only, which is
        constant and positive definite here, so the QPs are convex without damping)."""
        self.qp = qp
        self.hessian = hessian
        if qp == "pdas" and hessian == "exact":
            self.name = "SQP (handmade)"
        else:
            self.name = f"SQP ({'GN' if hessian == 'gauss-newton' else 'exact'}, {qp})"
        self.tol = tol
        self.eta = eta
        self.rho0 = rho0
        self.rho_margin = rho_margin
        self.ls_max = ls_max
        self.alpha_min = alpha_min

    def solve(self, ocp, x0, warm=None, max_iter=100, max_time=None):
        with Timer() as timer:
            deadline = None if max_time is None else timer.t0 + max_time
            res = self._solve(ocp, x0, warm, max_iter, deadline)
        res.time = timer.elapsed
        return res

    def _solve(self, ocp, x0, warm, max_iter, deadline=None):
        lb, ub = ocp.lb, ocp.ub
        warm = warm or ocp.cold_start(x0)
        z = np.array(warm.z, dtype=float)
        lam = np.zeros(ocp.ng) if warm.lam is None else np.array(warm.lam, dtype=float)
        y = np.zeros(ocp.nz) if warm.y is None else np.array(warm.y, dtype=float)

        # initial active-set guess from the warm-start multipliers
        active = np.zeros(ocp.nz, dtype=np.int8)
        active[(y > 0) & np.isfinite(ub)] = 1
        active[(y < 0) & np.isfinite(lb)] = -1

        rho = self.rho0
        n_factor = 0
        hist = dict(kkt=[], alpha=[], qp_method=[], delta=[], qp_as_changes=[])
        converged = False
        status = "max_iter"
        k = 0
        while True:
            J, gJ, g, A = ocp.first_order(z, x0)
            kkt = self._kkt(z, lam, y, gJ, g, A, lb, ub)
            hist["kkt"].append(kkt)
            if kkt <= self.tol:
                converged, status = True, "converged"
                break
            if k >= max_iter:
                break
            k += 1

            H = ocp.hessian(z, x0, lam if self.hessian == "exact" else np.zeros_like(lam))
            # The QP solver applies the inertia correction on its working set (qp.py).
            qp = solve_qp(H, gJ, A, -g, lb - z, ub - z, active, method=self.qp)
            n_factor += qp.n_factor
            hist["qp_method"].append(qp.method)
            hist["qp_as_changes"].append(qp.n_as)
            hist["delta"].append(qp.delta)
            if qp.method == "failed":
                status = "qp_failed"
                break
            p, lam_hat, y_hat = qp.p, qp.lam, qp.y
            active = qp.active

            # penalty parameter: rho > ||(lam_hat, nu_hat)||_inf  (Nocedal & Wright Thm 18.2)
            rho = max(rho, np.max(np.abs(np.concatenate([lam_hat, y_hat]))) + self.rho_margin)

            infeas0 = _l1_infeas(g, z, lb, ub)
            phi0 = J + rho * infeas0
            # predicted change of the l1 merit under the QP's linear model (<= directional derivative)
            infeas_lin = _l1_infeas(g + A @ p, z + p, lb, ub)
            D = gJ @ p + rho * (infeas_lin - infeas0)
            D = min(D, -1e-14)

            alpha = 1.0
            for _ in range(self.ls_max):
                z_try = z + alpha * p
                phi = ocp.objective(z_try, x0) + rho * _l1_infeas(ocp.constraints(z_try, x0), z_try, lb, ub)
                if phi <= phi0 + self.eta * alpha * D:
                    break
                alpha *= 0.5
                if alpha < self.alpha_min:
                    break
            hist["alpha"].append(alpha)

            if deadline is not None and time.perf_counter() > deadline:
                k -= 1                         # this iterate finished too late: keep the last one
                status = "max_time"
                break
            z = z + alpha * p
            lam = lam + alpha * (lam_hat - lam)
            y = y + alpha * (y_hat - y)

        return SolveResult(z=z, lam=lam, y=y, iters=k, converged=converged, time=0.0,
                           status=status, n_factor=n_factor, info=hist)

    @staticmethod
    def _kkt(z, lam, y, gJ, g, A, lb, ub):
        stat = gJ + A.T @ lam + y
        viol = np.maximum(0.0, np.maximum(z - ub, lb - z))
        y_up = np.maximum(y, 0.0)
        y_lo = np.maximum(-y, 0.0)
        with np.errstate(invalid="ignore"):
            comp_up = np.where(np.isfinite(ub), y_up * np.abs(ub - z), y_up)
            comp_lo = np.where(np.isfinite(lb), y_lo * np.abs(z - lb), y_lo)
        return max(np.max(np.abs(stat)), np.max(np.abs(g)), np.max(viol),
                   np.max(comp_up), np.max(comp_lo))
