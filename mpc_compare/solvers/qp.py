"""QP solver for the SQP subproblem (Eq. sqp_qp) of the cart-pole OCP.

    min_p  q^T p + 1/2 p^T H p   s.t.   A p = b,   l <= p <= u,

with H positive definite.  The inequality constraints of the OCP are boxes, so the
linearized constraints c(z) + dc^T p <= 0 are exactly l = lb - z <= p <= ub - z.

The main solver is a primal-dual active-set (PDAS) method (Hintermuller, Ito & Kunisch,
2002), i.e. a semismooth Newton method on the complementarity conditions of the bounds.
It is warm-started with an active-set guess, which is how SQP 'fully exploits' a good
initial guess (Theorem 1): with the correct active set the QP is solved with a single
KKT factorization.  Each PDAS iteration solves one equality-constrained QP.

If PDAS does not settle within `max_iter` (it may cycle on degenerate problems) or the
reduced KKT matrix is singular, we fall back to the Goldfarb-Idnani dual active-set
method (quadprog).  If the linearized constraints are inconsistent (e.g. the measured
state already violates a bound that the Euler model cannot correct in one step), an
elastic QP with an exact l1 penalty on the bound violations is solved instead
(the Sl1QP strategy of Nocedal & Wright, Sec. 18.5).
"""
from dataclasses import dataclass

import numpy as np
import quadprog
import scipy.linalg

from .common import kkt_inertia, make_positive_definite, regularize_kkt



def _convexify(H, A, rho0=1.0, rho_max=1e10):
    """Return (H + rho A^T A, rho), positive definite on all of R^n.

    If H is positive definite on null(A) this succeeds for rho large enough, and on the
    feasible set {A p = b} the extra term rho ||A p||^2 = rho ||b||^2 is constant, so the
    QP solution is unchanged; only the equality multipliers shift by rho * b.  This lets the
    dense fallback solvers (which need a strictly convex objective) solve *the same* QP.
    """
    H = 0.5 * (H + H.T)
    try:
        np.linalg.cholesky(H)
        return H, 0.0
    except np.linalg.LinAlgError:
        pass
    AtA = A.T @ A
    rho = rho0
    while rho <= rho_max:
        Hc = H + rho * AtA
        try:
            np.linalg.cholesky(Hc)
            return Hc, rho
        except np.linalg.LinAlgError:
            rho *= 10.0
    # Numerically hopeless (tiny reduced-Hessian eigenvalues): damp as a last resort.
    Hd, _, _ = make_positive_definite(H + AtA)
    return Hd, 1.0


class PDASFailure(RuntimeError):
    def __init__(self, msg, n_factor):
        super().__init__(msg)
        self.n_factor = n_factor


@dataclass
class QPResult:
    p: np.ndarray
    lam: np.ndarray        # multipliers of A p = b  (H p + q + A^T lam + y = 0)
    y: np.ndarray          # combined bound multipliers
    active: np.ndarray     # -1 lower, 0 free, +1 upper
    n_factor: int          # number of KKT factorizations
    method: str            # 'pdas', 'quadprog' or 'elastic'
    delta: float = 0.0     # Hessian regularization used
    n_as: int = 0          # quadprog only: active-set changes on the bounds (adds + drops)


def _active_from(p, y, l, u, tol=1e-9):
    act = np.zeros(p.size, dtype=np.int8)
    act[np.isfinite(u) & ((y > tol) | (p >= u - tol))] = 1
    act[np.isfinite(l) & ((y < -tol) | (p <= l + tol))] = -1
    return act


def solve_pdas(H, q, A, b, l, u, active0=None, max_iter=30, delta0=1e-4, delta_max=1e6):
    """Primal-dual active-set method with inertia correction on the working set.

    Each iteration solves the equality-constrained QP with the current active bounds fixed:
        [H_FF + delta I   A_F^T] [p_F]   [-(q_F + H_FB p_B)]
        [A_F              0    ] [lam] = [ b - A_B p_B     ]
    delta >= 0 is the smallest value giving this matrix the inertia (n_F, m, 0), i.e. H
    positive definite on the null space of the dynamics *and* the active bounds (what SOSC
    asks for).  Near a regular solution delta = 0 and the SQP step is a Newton step.
    delta never decreases within one QP solve, so the QP being solved does not change once
    the active set has settled.
    """
    n, m = q.size, b.size
    has_u = np.isfinite(u)
    has_l = np.isfinite(l)
    act = np.zeros(n, dtype=np.int8) if active0 is None else active0.astype(np.int8).copy()
    act[(act == 1) & ~has_u] = 0
    act[(act == -1) & ~has_l] = 0
    cscale = np.maximum(np.diag(H), 1e-8)
    ufin = np.where(has_u, u, 0.0)
    lfin = np.where(has_l, l, 0.0)
    delta = 0.0

    for it in range(1, max_iter + 1):
        F = act == 0
        fixed = ~F
        p = np.zeros(n)
        p[act == 1] = ufin[act == 1]
        p[act == -1] = lfin[act == -1]
        nf = int(F.sum())
        K = np.zeros((nf + m, nf + m))
        K[:nf, :nf] = H[np.ix_(F, F)]
        K[:nf, nf:] = A[:, F].T
        K[nf:, :nf] = A[:, F]
        diag = np.arange(nf)
        while True:
            Kd = K.copy()
            Kd[diag, diag] += delta
            inertia = kkt_inertia(Kd)
            if inertia == (nf, m, 0):
                break
            if inertia[2] > 0 and inertia[1] < m:
                # A_F has lost row rank: no delta can fix this working set
                raise PDASFailure("rank-deficient working set", it)
            delta = delta0 if delta == 0.0 else 10.0 * delta
            if delta > delta_max:
                raise PDASFailure("inertia correction failed", it)
        Hd = H + delta * np.eye(n) if delta > 0 else H
        rhs = np.concatenate([
            -(q[F] + Hd[np.ix_(F, fixed)] @ p[fixed]),
            b - A[:, fixed] @ p[fixed],
        ])
        try:
            sol = scipy.linalg.solve(Kd, rhs, assume_a="sym", check_finite=False)
        except np.linalg.LinAlgError:
            raise PDASFailure("singular reduced KKT matrix", it)
        if not np.all(np.isfinite(sol)):
            raise PDASFailure("non-finite PDAS solution", it)
        p[F] = sol[:nf]
        lam = sol[nf:]
        y = -(Hd @ p + q + A.T @ lam)
        y[F] = 0.0

        new = np.zeros(n, dtype=np.int8)
        with np.errstate(invalid="ignore"):
            new[has_u & (y + cscale * (p - ufin) > 0)] = 1
            new[has_l & (y + cscale * (p - lfin) < 0)] = -1
        if np.array_equal(new, act):
            return QPResult(p, lam, y, act, it, "pdas", delta)
        act = new
    raise PDASFailure("PDAS did not converge", max_iter)


def _quadprog(H, q, A, b, l, u, return_changes=False):
    """Dense Goldfarb-Idnani solve. Returns (p, lam, y) [, active-set changes on the bounds].

    quadprog's `iterations` output is (1 + constraints added, constraints dropped), where
    the additions include the m equality constraints; the bound changes are the rest.
    """
    n, m = q.size, b.size
    iu = np.flatnonzero(np.isfinite(u))
    il = np.flatnonzero(np.isfinite(l))
    C = np.hstack([A.T, np.eye(n)[:, il], -np.eye(n)[:, iu]])
    bb = np.concatenate([b, l[il], -u[iu]])
    Hs, rho = _convexify(H, A)    # quadprog needs a strictly convex objective
    x, _, _, its, mult, _ = quadprog.solve_qp(Hs, -q, C, bb, meq=m)
    lam = -mult[:m] + rho * b
    y = np.zeros(n)
    y[il] -= mult[m:m + il.size]
    y[iu] += mult[m + il.size:]
    if return_changes:
        return x, lam, y, int(its[0] - 1 - m + its[1])
    return x, lam, y


def _elastic(H, q, A, b, l, u, rho):
    """min q^T p + 1/2 p^T H p + rho * sum(t)   s.t.  A p = b,  l - t_l <= p <= u + t_u,  t >= 0."""
    n, m = q.size, b.size
    iu = np.flatnonzero(np.isfinite(u))
    il = np.flatnonzero(np.isfinite(l))
    nl, nu = il.size, iu.size
    nt = nl + nu
    N = n + nt
    G = np.zeros((N, N))
    G[:n, :n], rho_c = _convexify(H, A)
    G[n:, n:] = 1e-8 * np.eye(nt)      # quadprog needs a strictly convex objective
    a = np.concatenate([-q, -rho * np.ones(nt)])
    cols = []
    rhs = []
    # equalities  A p = b
    Ce = np.zeros((N, m)); Ce[:n] = A.T
    cols.append(Ce); rhs.append(b)
    # p_i + t_li >= l_i
    Cl = np.zeros((N, nl)); Cl[il, np.arange(nl)] = 1.0; Cl[n + np.arange(nl), np.arange(nl)] = 1.0
    cols.append(Cl); rhs.append(l[il])
    # -p_i + t_ui >= -u_i
    Cu = np.zeros((N, nu)); Cu[iu, np.arange(nu)] = -1.0; Cu[n + nl + np.arange(nu), np.arange(nu)] = 1.0
    cols.append(Cu); rhs.append(-u[iu])
    # t >= 0
    Ct = np.zeros((N, nt)); Ct[n:, :] = np.eye(nt)
    cols.append(Ct); rhs.append(np.zeros(nt))
    C = np.hstack(cols)
    bb = np.concatenate(rhs)
    x, _, _, _, mult, _ = quadprog.solve_qp(G, a, C, bb, meq=m)
    p = x[:n]
    lam = -mult[:m] + rho_c * b
    y = np.zeros(n)
    y[il] -= mult[m:m + nl]
    y[iu] += mult[m + nl:m + nl + nu]
    return p, lam, y


def _elastic_highs(H, q, A, b, l, u, rho):
    """Same elastic QP as _elastic, solved with HiGHS (more robust numerically)."""
    import qpsolvers

    n, m = q.size, b.size
    iu = np.flatnonzero(np.isfinite(u))
    il = np.flatnonzero(np.isfinite(l))
    nl, nu = il.size, iu.size
    nt = nl + nu
    P = np.zeros((n + nt, n + nt))
    P[:n, :n], _ = _convexify(H, A)
    c = np.concatenate([q, rho * np.ones(nt)])
    G = np.zeros((nt, n + nt))
    h = np.zeros(nt)
    G[np.arange(nl), il] = -1.0                       # -p_i - t_li <= -l_i
    G[np.arange(nl), n + np.arange(nl)] = -1.0
    h[:nl] = -l[il]
    G[nl + np.arange(nu), iu] = 1.0                   #  p_i - t_ui <= u_i
    G[nl + np.arange(nu), n + nl + np.arange(nu)] = -1.0
    h[nl:] = u[iu]
    Aeq = np.hstack([A, np.zeros((m, nt))])
    lb = np.concatenate([np.full(n, -np.inf), np.zeros(nt)])
    sol = qpsolvers.solve_problem(qpsolvers.Problem(P, c, G, h, Aeq, b, lb, None), "highs")
    if sol.x is None or sol.x.size == 0 or not np.all(np.isfinite(sol.x)):
        raise ValueError("HiGHS failed on the elastic QP")
    p = sol.x[:n]
    y = np.zeros(n)
    y[il] -= sol.z[:nl]
    y[iu] += sol.z[nl:]
    # stationarity of the convexified QP gives lam' with lam = lam' + rho_c * b; recover lam
    # from the original stationarity in the least-squares sense instead (robust to rho_c).
    r = H @ p + q + y
    lam = np.linalg.lstsq(A.T, -r, rcond=None)[0]
    return p, lam, y


def solve_qp(H, q, A, b, l, u, active0=None, rho_elastic=1e3, max_pdas_iter=30, method="pdas"):
    """Solve the SQP subproblem.  See module docstring for the strategy.

    method='pdas'    : PDAS first, Goldfarb-Idnani (quadprog) as the fallback.
    method='quadprog': Goldfarb-Idnani only (a classical active-set method that changes one
                       constraint at a time, cold-started at the unconstrained minimizer, so
                       it cannot use active0).  QPResult.n_as counts its bound changes.
    """
    n_factor = 0
    if method == "pdas":
        try:
            return solve_pdas(H, q, A, b, l, u, active0, max_pdas_iter)
        except PDASFailure as e:
            n_factor += e.n_factor
    elif method != "quadprog":
        raise ValueError(method)
    # Fallback: make H positive definite on null(A) (stricter than needed, but the dense
    # solvers need a convex QP), then solve the same QP with Goldfarb-Idnani.
    K, delta = regularize_kkt(H, A)
    Hr = H + delta * np.eye(H.shape[0]) if delta > 0 else H
    try:
        p, lam, y, n_as = _quadprog(Hr, q, A, b, l, u, return_changes=True)
        return QPResult(p, lam, y, _active_from(p, y, l, u), n_factor + 1, "quadprog", delta, n_as)
    except ValueError:
        pass   # "constraints are inconsistent, no solution": linearized OCP is infeasible
    for elastic in (_elastic, _elastic_highs):
        try:
            p, lam, y = elastic(Hr, q, A, b, l, u, rho_elastic)
            return QPResult(p, lam, y, _active_from(p, y, l, u), n_factor + 1, "elastic", delta)
        except ValueError:
            continue
    # Give up on this iteration: zero step (the SQP iterate is returned unchanged).
    n = q.size
    return QPResult(np.zeros(n), np.zeros(b.size), np.zeros(n), np.zeros(n, dtype=np.int8),
                    n_factor + 1, "failed", delta)
