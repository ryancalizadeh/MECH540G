"""Handmade primal-dual interior point method of Sec. II-B.

Implements, as literally as possible, the method described in the paper:

* slack reformulation c(z) + s = 0, s > 0 (Eq. barrier) of the box constraints,
* Newton step on F_mu(w) = 0 (Eqs. pkkt, ip_newton), solved in condensed form
      [ H + C^T S^{-1} V C   A^T ] [dz  ]   [ -(r_d + C^T (S^{-1} V r_p - S^{-1} r_c)) ]
      [ A                    0   ] [dlam] = [ -g                                       ]
  with H the exact Hessian of the Lagrangian, damped (H + delta I) only if the KKT
  matrix has the wrong inertia (i.e. the condensed Hessian is not positive definite on
  the null space of the dynamics Jacobian),
* fraction-to-the-boundary rule (Eq. ftb) with a single step length for all variables,
* backtracking (Armijo) line search on the merit function
      phi(z, s) = J(z) - mu sum(ln s) + rho (||g(z)||_1 + ||c(z) + s||_1),
* monotone barrier update mu <- sigma * mu once ||F_mu(w)||_inf <= kappa_eps * mu.
  At most one decrease per iteration, i.e. at least one Newton step per value of mu,
  which is the setting of Proposition 2.
* terminates once the KKT residual with mu = 0 is below `tol`.

Initialization follows IPOPT's defaults: the primal point is pushed into the interior of
the bounds (bound_push/bound_frac), s = -c(z), and nu = mu0 / s for a cold start.  For a
warm start, the supplied multipliers are used, pushed away from zero by `warm_mult_push`.
mu0 is NOT reduced for a warm start (Remark 1 / Proposition 2).

max_time (optional, seconds): wall-time budget.  The solver returns the last iterate that was
complete when the budget ran out; an iteration that finishes after the deadline is discarded.
"""
import time

import numpy as np
import scipy.linalg

from .common import SolveResult, Timer, regularize_kkt


class HandmadeIPM:
    name = "IPM (handmade)"
    family = "IPM"

    def __init__(self, tol=1e-6, mu0=0.1, sigma=0.2, kappa_eps=10.0, tau_min=0.99,
                 bound_push=1e-2, bound_frac=1e-2, warm_bound_push=1e-3,
                 warm_bound_frac=1e-3, warm_mult_push=1e-3, eta=1e-4,
                 kappa_sigma=1e10, ls_max=30):
        self.tol = tol
        self.mu0 = mu0
        self.sigma = sigma
        self.kappa_eps = kappa_eps
        self.tau_min = tau_min
        self.bound_push = bound_push
        self.bound_frac = bound_frac
        self.warm_bound_push = warm_bound_push
        self.warm_bound_frac = warm_bound_frac
        self.warm_mult_push = warm_mult_push
        self.eta = eta
        self.kappa_sigma = kappa_sigma
        self.ls_max = ls_max

    def solve(self, ocp, x0, warm=None, max_iter=100, max_time=None):
        with Timer() as timer:
            deadline = None if max_time is None else timer.t0 + max_time
            res = self._solve(ocp, x0, warm, max_iter, deadline)
        res.time = timer.elapsed
        return res

    @staticmethod
    def _push_interior(z, lb, ub, kappa1, kappa2):
        z = z.copy()
        both = np.isfinite(lb) & np.isfinite(ub)
        absl = np.where(np.isfinite(lb), np.abs(lb), 0.0)
        absu = np.where(np.isfinite(ub), np.abs(ub), 0.0)
        width = np.where(both, ub - lb, np.inf)
        pl = np.minimum(kappa1 * np.maximum(1.0, absl), kappa2 * width)
        pu = np.minimum(kappa1 * np.maximum(1.0, absu), kappa2 * width)
        lo = np.where(np.isfinite(lb), lb + pl, -np.inf)
        hi = np.where(np.isfinite(ub), ub - pu, np.inf)
        return np.minimum(np.maximum(z, lo), hi)

    def _solve(self, ocp, x0, warm, max_iter, deadline=None):
        n, m = ocp.nz, ocp.ng
        iu, il = ocp.idx_ub, ocp.idx_lb
        nu_, nl_ = iu.size, il.size
        ubB, lbB = ocp.ub[iu], ocp.lb[il]

        cold = warm is None or warm.y is None
        warm = warm or ocp.cold_start(x0)
        if cold:
            z = self._push_interior(np.asarray(warm.z, float), ocp.lb, ocp.ub,
                                    self.bound_push, self.bound_frac)
        else:
            z = self._push_interior(np.asarray(warm.z, float), ocp.lb, ocp.ub,
                                    self.warm_bound_push, self.warm_bound_frac)
        lam = np.zeros(m) if warm.lam is None else np.array(warm.lam, dtype=float)

        def cfun(z):
            return np.concatenate([z[iu] - ubB, lbB - z[il]])

        def C_T(v):        # C^T v, maps constraint space -> R^n
            out = np.zeros(n)
            out[iu] += v[:nu_]
            out[il] -= v[nu_:]
            return out

        def C_(dz):        # C dz
            return np.concatenate([dz[iu], -dz[il]])

        s = -cfun(z)
        mu = self.mu0
        if cold:
            nu = mu / s
        else:
            y = np.asarray(warm.y, float)
            nu = np.concatenate([np.maximum(y[iu], 0.0), np.maximum(-y[il], 0.0)])
            nu = np.maximum(nu, self.warm_mult_push)

        rho = 1.0
        n_factor = 0
        hist = dict(kkt=[], mu=[], alpha=[], alpha_max=[], delta=[])
        converged, status = False, "max_iter"
        k = 0
        while True:
            J, gJ, g, A = ocp.first_order(z, x0)
            c = cfun(z)
            r_d = gJ + A.T @ lam + C_T(nu)
            r_p = c + s
            comp = s * nu
            base = max(np.max(np.abs(r_d)), np.max(np.abs(g)), np.max(np.abs(r_p)))
            E0 = max(base, np.max(np.abs(comp)))
            hist["kkt"].append(E0)
            hist["mu"].append(mu)
            if E0 <= self.tol:
                converged, status = True, "converged"
                break
            if k >= max_iter:
                break
            k += 1

            # monotone barrier update: at most one decrease per iteration (Prop. 2)
            if max(base, np.max(np.abs(comp - mu))) <= self.kappa_eps * mu:
                mu = max(self.sigma * mu, self.tol / 10.0)
            r_c = comp - mu

            H = ocp.hessian(z, x0, lam)
            Sig = nu / s
            Haug = H + np.diag(C_T_abs(Sig, n, iu, il))
            K, delta = regularize_kkt(Haug, A)
            if delta > 0:
                Haug = K[:n, :n]
            hist["delta"].append(delta)

            rhs1 = -(r_d + C_T(Sig * r_p - r_c / s))
            rhs = np.concatenate([rhs1, -g])
            try:
                sol = scipy.linalg.solve(K, rhs, assume_a="sym")
            except np.linalg.LinAlgError:     # exactly singular (e.g. infeasible OCP)
                sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            n_factor += 1
            dz, dlam = sol[:n], sol[n:]
            dnu = Sig * (C_(dz) + r_p) - r_c / s
            ds = -(r_c + s * dnu) / nu

            # fraction to the boundary
            tau = max(self.tau_min, 1.0 - mu)
            alpha_max = min(_ftb(s, ds, tau), _ftb(nu, dnu, tau))
            hist["alpha_max"].append(alpha_max)

            # merit function line search
            infeas = np.sum(np.abs(g)) + np.sum(np.abs(r_p))
            dphi = gJ @ dz - mu * np.sum(ds / s)
            if infeas > 1e-12:
                rho_trial = (dphi + 0.5 * max(dz @ Haug @ dz, 0.0)) / (0.9 * infeas)
                rho = max(rho, rho_trial)
            D = min(dphi - rho * infeas, -1e-14)
            phi0 = J - mu * np.sum(np.log(s)) + rho * infeas
            alpha = alpha_max
            for _ in range(self.ls_max):
                z_t = z + alpha * dz
                s_t = s + alpha * ds
                phi = (ocp.objective(z_t, x0) - mu * np.sum(np.log(s_t))
                       + rho * (np.sum(np.abs(ocp.constraints(z_t, x0)))
                                + np.sum(np.abs(cfun(z_t) + s_t))))
                if phi <= phi0 + self.eta * alpha * D:
                    break
                alpha *= 0.5
            hist["alpha"].append(alpha)

            prev = (z, lam, s, nu)
            z = z + alpha * dz
            lam = lam + alpha * dlam
            s = s + alpha * ds
            nu = nu + alpha * dnu
            # keep the primal-dual Hessian bounded (IPOPT's kappa_Sigma safeguard)
            nu = np.clip(nu, mu / (self.kappa_sigma * s), self.kappa_sigma * mu / s)
            if deadline is not None and time.perf_counter() > deadline:
                z, lam, s, nu = prev           # this iterate finished too late
                k -= 1
                status = "max_time"
                break

        return SolveResult(z=z, lam=lam, y=C_T(nu), iters=k, converged=converged, time=0.0,
                           status=status, n_factor=n_factor,
                           info=dict(hist, s=s, nu=nu, mu_final=mu))


def C_T_abs(v, n, iu, il):
    """diag(C^T diag(v) C) for the +/- unit-row constraint matrix C."""
    out = np.zeros(n)
    out[iu] += v[:iu.size]
    out[il] += v[iu.size:]
    return out


def _ftb(v, dv, tau):
    """Largest alpha in (0, 1] with v + alpha dv >= (1 - tau) v."""
    neg = dv < 0
    if not np.any(neg):
        return 1.0
    return min(1.0, float(np.min(-tau * v[neg] / dv[neg])))
